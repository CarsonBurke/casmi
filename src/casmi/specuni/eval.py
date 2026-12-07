"""Evaluation, Early Kill Gate, paired 5,000-draw family-bootstrap CIs, and v8-unify parquet export for SpecUni v1.

NEVER touches sealed H2 (`data/splits/h2_frozen_20261127/`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, prepare_shared_chunk_gpu, run_unified_step_from_raw
from casmi.specuni.model import SpecUni, compute_bag_regime_id
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _maybe_compile_model, _move_to_dev


def mrr25_per_query(df: pl.DataFrame, q_col: str, t_col: str, sc_col: str) -> pl.DataFrame:
    """Return `(q_col, mrr25)` per query in `df` (exact tie-aware ordinal rank, 0 if >25, no truth, or non-finite truth).

    Fail-closed non-finite handling: any `null`, `NaN`, or `+/-inf` score is strictly ranked below all finite scores
    and a non-finite truth score always receives `RR = 0.0` (never beats a finite rival).
    """
    sc = pl.col(sc_col).cast(pl.Float64)
    is_fin = sc.is_not_null() & sc.is_finite()
    sc_safe = pl.when(is_fin).then(sc).otherwise(pl.lit(float("-inf")))
    r = df.with_columns(
        is_fin.alias("_is_fin"),
        sc_safe.rank(method="ordinal", descending=True).over(q_col).alias("_rk"),
    )
    t = (
        r.filter(pl.col(t_col) & pl.col("_is_fin"))
        .group_by(q_col)
        .agg(pl.col("_rk").min().alias("_rk"))
    )
    q_all = df.select(q_col).unique()
    out = q_all.join(t, on=q_col, how="left").with_columns(
        pl.when(pl.col("_rk").is_not_null() & (pl.col("_rk") <= 25))
        .then(1.0 / pl.col("_rk").cast(pl.Float64))
        .otherwise(0.0)
        .alias("mrr25")
    )
    return out.select(q_col, "mrr25")


def mrr25_denom(df: pl.DataFrame, q_col: str, t_col: str, sc_col: str, denom: int) -> float:
    pq = mrr25_per_query(df, q_col, t_col, sc_col)
    return float(pq["mrr25"].sum()) / float(max(1, denom))


def build_acquisition_matched_derangement(
    spectra_lists: list[list[int]],
    acq_sigs: list[tuple[int, int]],
    *,
    truth_keys: list[str] | None = None,
    seed: int = 20261205,
) -> tuple[list[list[int]], np.ndarray]:
    """Build a strict 1-to-1 per-stratum acquisition-matched disjoint-scan derangement (NEVER circular shift).

    Within each `(domain_id, adduct_id)` stratum of size >= 2, pairs queries via a strict 1-to-1 bijection
    (zero donor reuse, `donor != i`, disjoint scan sets, distinct `truth_key` when provided).
    Singletons or queries with no valid in-stratum 1-to-1 mate are NEVER swapped across strata; instead,
    `matched_mask[i] = False` so callers exclude unmatched queries cleanly.
    """
    n = len(spectra_lists)
    if n < 2:
        raise ValueError(f"Need >= 2 queries for a derangement, got {n}")
    scan_sets = [set(int(s) for s in sp) for sp in spectra_lists]
    rng = np.random.default_rng(seed)

    buckets: dict[tuple[int, int], list[int]] = {}
    for i, sig in enumerate(acq_sigs):
        buckets.setdefault(sig, []).append(i)

    def _valid_edge(i: int, j: int) -> bool:
        if i == j:
            return False
        if truth_keys is not None and truth_keys[i] == truth_keys[j]:
            return False
        return scan_sets[i].isdisjoint(scan_sets[j])

    def _dfs(u: int, visited: set[int], adj_map: dict[int, list[int]], m_right: dict[int, int]) -> bool:
        for v in adj_map[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in m_right or _dfs(m_right[v], visited, adj_map, m_right):
                m_right[v] = u
                return True
        return False

    donor_of = [-1] * n
    for _sig, idxs in buckets.items():
        active = list(idxs)
        rng.shuffle(active)
        # Iteratively prune dead ends and re-match until we obtain a closed 1-to-1 derangement (`set(donors[S]) == set(S)`)
        while len(active) >= 2:
            # Step A: prune vertices with 0 valid neighbors in `active` (cannot participate in any closed derangement)
            changed = True
            while changed and len(active) >= 2:
                adj: dict[int, list[int]] = {}
                in_deg: dict[int, int] = {i: 0 for i in active}
                for i in active:
                    nbrs = [j for j in active if _valid_edge(i, j)]
                    rng.shuffle(nbrs)
                    adj[i] = nbrs
                    for j in nbrs:
                        in_deg[j] += 1
                keep = [i for i in active if len(adj[i]) > 0 and in_deg[i] > 0]
                changed = len(keep) < len(active)
                active = keep
            if len(active) < 2:
                break

            match_right: dict[int, int] = {}
            for u in active:
                _dfs(u, set(), adj, match_right)

            left_matched = set(match_right.values())
            right_matched = set(match_right.keys())
            both = left_matched & right_matched
            if len(both) == len(active):
                for v, u in match_right.items():
                    donor_of[u] = v
                break
            # Drop only ONE unmatched vertex (lowest degree first) and re-run Kuhn matching so valid 2-/3-cycles survive!
            unmatched = [x for x in active if x not in both]
            unmatched.sort(key=lambda x: len(adj[x]))
            drop_v = unmatched[0]
            active = [x for x in active if x != drop_v]

    matched_mask = np.asarray([d >= 0 for d in donor_of], dtype=np.bool_)
    perm_spectra = [list(spectra_lists[d]) if d >= 0 else [] for d in donor_of]
    return perm_spectra, matched_mask


def paired_family_bootstrap(
    mrr_new: np.ndarray,
    mrr_ref: np.ndarray,
    families: np.ndarray,
    *,
    draws: int = 5000,
    seed: int = 20261129,
) -> dict:
    """Paired 5,000-draw family-cluster bootstrap 95% CI of `(mrr_new - mrr_ref)`."""
    diff = np.asarray(mrr_new, dtype=np.float64) - np.asarray(mrr_ref, dtype=np.float64)
    fams = np.asarray(families)
    uniq, inv = np.unique(fams, return_inverse=True)
    n_fam = len(uniq)
    n_q = len(diff)
    fam_sum = np.bincount(inv, weights=diff, minlength=n_fam)
    fam_cnt = np.bincount(inv, minlength=n_fam).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fam, size=(draws, n_fam))
    boot = fam_sum[idx].sum(axis=1) / np.maximum(fam_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(n_q),
        "n_families": int(n_fam),
        "new_mrr25": round(float(np.mean(mrr_new)), 5),
        "ref_mrr25": round(float(np.mean(mrr_ref)), 5),
        "delta": round(float(np.mean(diff)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0.0 or hi < 0.0),
    }


def _scan_ce_bucket(ce_val: object) -> tuple[int, ...]:
    arr = np.asarray(ce_val, dtype=np.float64).ravel()
    finite = [int(round(float(v))) for v in arr if np.isfinite(v)]
    return tuple(sorted(finite)) if finite else (-1,)


def select_diverse_scans(
    scan_ids: list[int] | tuple[int, ...],
    spectra: PackedSpectra,
    s_max: int,
) -> list[int]:
    """Select up to `s_max` valid kept scans maximizing `(adduct, CE)` coverage and peak count."""
    if s_max <= 0:
        return []
    n_kept = len(spectra.kept)
    valid = [int(s) for s in scan_ids if 0 <= int(s) < n_kept and bool(spectra.kept[int(s)])]
    if len(valid) <= s_max:
        return valid

    by_add: dict[int, dict[tuple[int, ...], list[tuple[int, int]]]] = {}
    for s in valid:
        aid = int(spectra.adduct_id[s]) if spectra.adduct_id is not None else 0
        ce_k = _scan_ce_bucket(spectra.ce[s]) if spectra.ce is not None else (-1,)
        npk = int(spectra.off[s + 1] - spectra.off[s]) if spectra.off is not None else 0
        by_add.setdefault(aid, {}).setdefault(ce_k, []).append((s, npk))

    add_bucket_lists: list[tuple[int, int, list[list[int]]]] = []
    for aid, ce_map in by_add.items():
        ce_buckets: list[tuple[int, tuple[int, ...], list[int]]] = []
        add_max_pk = 0
        for ce_k, items in ce_map.items():
            items.sort(key=lambda t: (-t[1], t[0]))
            max_pk = items[0][1]
            if max_pk > add_max_pk:
                add_max_pk = max_pk
            ce_buckets.append((max_pk, ce_k, [t[0] for t in items]))
        ce_buckets.sort(key=lambda t: (-t[0], t[1]))
        add_bucket_lists.append((add_max_pk, aid, [b[2] for b in ce_buckets]))
    add_bucket_lists.sort(key=lambda t: (-t[0], t[1]))

    ordered_buckets: list[list[int]] = []
    max_ce_per_add = max(len(x[2]) for x in add_bucket_lists)
    for round_i in range(max_ce_per_add):
        for _, _, b_list in add_bucket_lists:
            if round_i < len(b_list):
                ordered_buckets.append(b_list[round_i])

    selected: list[int] = []
    pos = [0] * len(ordered_buckets)
    while len(selected) < s_max:
        progressed = False
        for bi, bucket in enumerate(ordered_buckets):
            if pos[bi] < len(bucket):
                selected.append(bucket[pos[bi]])
                pos[bi] += 1
                progressed = True
                if len(selected) >= s_max:
                    break
        if not progressed:
            break
    return selected


def build_panel_bags_meta(
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra: PackedSpectra,
    *,
    id_col: str = "qid",
    s_max: int = 12,
) -> list[dict]:
    """Group candidate rows and query scans into per-bag metadata dicts (reusable across ensemble models)."""
    if "formula" in cdf.columns:
        f_vocab = cdf.select("formula").unique(maintain_order=True).with_row_index("_fid")
        c_work = cdf.join(f_vocab, on="formula", how="left")
    else:
        c_work = cdf.with_columns(pl.lit(0, dtype=pl.Int64).alias("_fid"))

    agg_exprs = [
        pl.col("row").alias("_rows"),
        pl.col("_fid").alias("_fids"),
        pl.col("ik14").alias("_ik14"),
    ]
    if "is_true" in c_work.columns:
        agg_exprs.append(pl.col("is_true").alias("_is_true"))
    if "qid" in c_work.columns and id_col != "qid":
        agg_exprs.append(pl.col("qid").first().alias("_qid"))

    cg = c_work.group_by(id_col, maintain_order=True).agg(agg_exprs)
    spec_col = "spectra" if "spectra" in qdf.columns else "scans"
    q_sub = qdf.select(id_col, pl.col(spec_col).alias("_spectra"))
    joined = cg.join(q_sub, on=id_col, how="inner")

    bags_meta = []
    for r in joined.iter_rows(named=True):
        scans = select_diverse_scans(r["_spectra"], spectra, s_max)
        if not scans:
            continue
        bags_meta.append(
            {
                "id": int(r[id_col]),
                "qid": int(r["_qid"]) if "_qid" in r else int(r[id_col]),
                "rows": [int(x) for x in r["_rows"]],
                "formula_ids": [int(x) for x in r["_fids"]],
                "ik14": list(r["_ik14"]),
                "is_true": list(r["_is_true"]) if "_is_true" in r else [False] * len(r["_rows"]),
                "spectra": scans,
            }
        )
    return bags_meta


def _estimate_prepacked_bytes(obj: object) -> int:
    """Return total tensor/ndarray bytes held by a prepacked chunk item."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_estimate_prepacked_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_estimate_prepacked_bytes(v) for v in obj)
    if hasattr(obj, "__dataclass_fields__"):
        return sum(_estimate_prepacked_bytes(getattr(obj, f)) for f in obj.__dataclass_fields__)
    return 0


def split_eval_bags_by_frags(
    bags: list[dict],
    frag_off: np.ndarray | None,
    *,
    max_bags: int,
    max_frags: int = 160_000,
) -> list[list[dict]]:
    """Group eval bags into chunks capped at `<= max_bags` AND `<= max_frags`, splitting oversized singleton bags too."""
    if frag_off is None:
        return [bags[i0 : i0 + max_bags] for i0 in range(0, len(bags), max_bags)]
    chunks: list[list[dict]] = []
    cur_ch: list[dict] = []
    cur_f = 0
    for b in bags:
        rows_l = b["rows"]
        r_arr = np.asarray(rows_l, dtype=np.int64)
        cand_f = (frag_off[r_arr + 1] - frag_off[r_arr]).astype(np.int64) if len(r_arr) else np.zeros(0, dtype=np.int64)
        bf = int(cand_f.sum())
        if bf > max_frags and len(rows_l) > 1:
            if cur_ch:
                chunks.append(cur_ch)
                cur_ch = []
                cur_f = 0
            fids_l = b["formula_ids"]
            ik_l = b.get("ik14")
            tr_l = b.get("is_true")
            sub_idx: list[int] = []
            sub_f = 0
            for ci in range(len(rows_l)):
                cf = int(cand_f[ci])
                if sub_idx and (sub_f + cf > max_frags):
                    sub_b = {
                        **b,
                        "rows": [rows_l[j] for j in sub_idx],
                        "formula_ids": [fids_l[j] for j in sub_idx],
                    }
                    if ik_l is not None:
                        sub_b["ik14"] = [ik_l[j] for j in sub_idx]
                    if tr_l is not None:
                        sub_b["is_true"] = [tr_l[j] for j in sub_idx]
                    chunks.append([sub_b])
                    sub_idx = [ci]
                    sub_f = cf
                else:
                    sub_idx.append(ci)
                    sub_f += cf
            if sub_idx:
                sub_b = {
                    **b,
                    "rows": [rows_l[j] for j in sub_idx],
                    "formula_ids": [fids_l[j] for j in sub_idx],
                }
                if ik_l is not None:
                    sub_b["ik14"] = [ik_l[j] for j in sub_idx]
                if tr_l is not None:
                    sub_b["is_true"] = [tr_l[j] for j in sub_idx]
                chunks.append([sub_b])
        elif cur_ch and (len(cur_ch) >= max_bags or (cur_f + bf > max_frags)):
            chunks.append(cur_ch)
            cur_ch = [b]
            cur_f = bf
        else:
            cur_ch.append(b)
            cur_f += bf
    if cur_ch:
        chunks.append(cur_ch)
    return chunks


def _load_c1_store_fail_closed(c1_cache_dir: Path | None, name: str, *, min_prob: float) -> C1CandidateStore | None:
    """Load offline C1 cache file; fail closed with FileNotFoundError if `c1_cache_dir` is set and file is missing."""
    if c1_cache_dir is None:
        return None
    fp = Path(c1_cache_dir) / name
    if not fp.is_file():
        raise FileNotFoundError(f"Required offline C1 cache missing (fail-closed): {fp}")
    return C1CandidateStore.load(fp, min_prob=min_prob)


def score_specuni_panel(
    model: SpecUni,
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    batch_queries: int = 4,
    chunk_k: int = 32,
    max_frags: int = 160_000,
    s_max: int = 12,
    library_sidecar: LibrarySidecar | None = None,
    c1_store: C1CandidateStore | None = None,
    c1_gate_exact_eligible: bool = False,
    use_tta: bool = False,
    denoise_mode: str = "raw",
    store: PackedStore | None = None,
    spectra_denoised: tuple[PackedSpectra, np.ndarray | None] | None = None,
    bags_meta: list[dict] | None = None,
    prepacked_chunks: list[tuple] | None = None,
    prepacked_complete: bool = True,
    collect_prepacked: list[tuple] | None = None,
    max_prepack_bytes: int | None = None,
    prepack_stats: dict | None = None,
    sort_by_cands: bool = True,
    mask_zero_ce: bool = False,
    overflow_stats: dict[str, int] | None = None,
) -> pl.DataFrame:
    """Score a panel in FP16 with `K_chunk=32`, returning per-candidate unified & component scores."""
    from concurrent.futures import ThreadPoolExecutor

    from casmi.specuni.data import FastBagPacker
    from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
    from casmi.specuni.tta import run_specuni_tta_from_raw
    from casmi.treecross.rag import assemble_sidecar_for_treecross

    model.eval()
    has_rag_cap = (model.lib_readout is not None) or bool(model.cfg.use_in_context_library)
    want_rag = bool(library_sidecar is not None and has_rag_cap)

    out_rows: dict[str, list] = {
        id_col: [],
        "qid": [],
        "ik14": [],
        "row": [],
        "is_true": [],
        "specuni_score": [],
        "specuni_ll_fwd": [],
        "specuni_ll_ion": [],
        "specuni_r_cross": [],
        "specuni_s_duel": [],
        "specuni_p_absent": [],
        "specuni_gate": [],
        "specuni_regime_id": [],
    }
    if want_rag:
        out_rows["specuni_rag"] = []
        out_rows["specuni_p_absent_norag"] = []
    if use_tta:
        out_rows["specuni_tta_score"] = []
        out_rows["specuni_tta_ll_fwd"] = []
        out_rows["specuni_tta_p_absent"] = []
        if want_rag:
            out_rows["specuni_tta_rag"] = []

    use_fp16 = device.type == "cuda"
    use_pin = use_fp16 and (collect_prepacked is None)

    need_packer = (prepacked_chunks is None) or (not prepacked_complete)
    packer: FastBagPacker | None = None
    chunks: list[list[dict]] = []
    if need_packer:
        if store is None:
            store = PackedStore(packed_dir)
        if spectra_denoised is not None:
            spectra, orig_local_idx = spectra_denoised
        else:
            spectra_raw = PackedSpectra.load(spectra_dir)
            denoise_cfg = DenoiseConfig.from_mode(denoise_mode)
            spectra, orig_local_idx, _ = denoise_packed_spectra(spectra_raw, denoise_cfg)
        adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
        if bags_meta is None:
            bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col=id_col, s_max=s_max)
        if sort_by_cands and batch_queries > 1 and len(bags_meta) > batch_queries:
            ordered_bags = sorted(bags_meta, key=lambda b: len(b["rows"]))
        else:
            ordered_bags = bags_meta
        packer = FastBagPacker(
            store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max, orig_local_idx=orig_local_idx
        )
        chunks = split_eval_bags_by_frags(
            ordered_bags,
            store.frag_off if hasattr(store, "frag_off") else None,
            max_bags=batch_queries,
            max_frags=int(max_frags),
        )

    def _pack_chunk(ch: list[dict]):
        assert packer is not None
        c_max = max(len(b["rows"]) for b in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_pin)
        lib_base_cpu = None
        if library_sidecar is not None and (has_rag_cap or collect_prepacked is not None):
            b_ids = np.asarray([b["id"] for b in ch], dtype=np.int64)
            lib_base_cpu = assemble_sidecar_for_treecross(
                library_sidecar,
                b_ids,
                meta_cpu["cand_row_global"],
                meta_cpu["peak_sid"],
                meta_cpu["peak_orig_local"],
                meta_cpu["sb_peak_valid"].numpy(),
            )
        return ch, raw_cpu, shape, meta_cpu, lib_base_cpu

    def _eval_chunk_on_dev(
        chunk: list[dict],
        raw_cpu: dict,
        shape,
        meta_cpu: dict,
        lib_base_cpu,
        *,
        fp16_flag: bool,
        non_blocking: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = _move_to_dev(raw_cpu, device)
        meta = _move_to_dev(meta_cpu, device)
        if mask_zero_ce:
            raw = dict(raw)
            if "s_ce" in raw:
                raw["s_ce"] = torch.full_like(raw["s_ce"], float("nan"))
            meta = dict(meta)
            for _ce_k in ("sb_s_ce", "sb_ce"):
                if _ce_k in meta:
                    meta[_ce_k] = torch.full_like(meta[_ce_k], float("nan"))

        lib_ev = None
        eff_c1_gate = bool(c1_gate_exact_eligible or getattr(model.cfg, "c1_gate_exact_eligible", False))
        if want_rag and lib_base_cpu is not None:
            lib_cpu = lib_base_cpu
            if c1_store is not None:
                b_ids = np.asarray([b["id"] for b in chunk], dtype=np.int64)
                lib_cpu = attach_c1_features(lib_cpu, c1_store.assemble(b_ids, meta_cpu["cand_row_global"]))
            if eff_c1_gate:
                from casmi.specuni.train import _apply_c1_gate_exact_eligible

                lib_cpu = _apply_c1_gate_exact_eligible(lib_cpu)
            lib_ev = move_library(lib_cpu, device)

        bag_scans_clamped = meta["bag_scans"].long().clamp(0, max(int(raw["s_ce"].shape[0]) - 1, 0))
        bag_regime_id = compute_bag_regime_id(raw["s_ce"][bag_scans_clamped], meta["bag_s_valid"]).float()

        try:
            if use_tta:
                with torch.autocast(device.type, dtype=torch.float16, enabled=fp16_flag):
                    tta_out = run_specuni_tta_from_raw(
                        model, raw, shape, meta, library=lib_ev, chunk_k=chunk_k, overflow_stats=overflow_stats
                    )
                cand_tensors = [
                    tta_out.score_stock_norag.float(),
                    tta_out.ll_fwd_stock.float(),
                    tta_out.ll_ion.float(),
                    tta_out.r_cross_stock.float(),
                    tta_out.s_duel.float(),
                ]
                if want_rag:
                    cand_tensors.append(
                        tta_out.score_stock_rag.float() if tta_out.score_stock_rag is not None else tta_out.score_stock_norag.float()
                    )
                cand_tensors.append(tta_out.score_tta_norag.float())
                cand_tensors.append(tta_out.ll_fwd_tta.float())
                if want_rag:
                    cand_tensors.append(
                        tta_out.score_tta_rag.float() if tta_out.score_tta_rag is not None else tta_out.score_tta_norag.float()
                    )
                bag_tensors = [
                    tta_out.p_absent_stock.float(),
                    tta_out.bag_spec_gate.float(),
                    bag_regime_id,
                ]
                if want_rag:
                    bag_tensors.append(tta_out.p_absent_stock.float())
                bag_tensors.append(tta_out.p_absent_tta.float())
                cand_cpu = torch.stack(cand_tensors, dim=0).to("cpu", non_blocking=non_blocking)
                bag_cpu = torch.stack(bag_tensors, dim=0).to("cpu", non_blocking=non_blocking)
                del tta_out
                return cand_cpu, bag_cpu

            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16_flag):
                out_nr, out_rg = run_unified_step_from_raw(
                    model,
                    raw,
                    shape,
                    meta,
                    chunk_k=chunk_k,
                    library=None,
                    rag_library=lib_ev,
                    compute_perm=False,
                    overflow_stats=overflow_stats,
                )
            c_list = [
                out_nr.score.float(),
                out_nr.ll_fwd.float(),
                out_nr.ll_ion.float(),
                out_nr.r_cross.float(),
                out_nr.s_duel.float(),
            ]
            if want_rag:
                c_list.append(out_rg.score.float() if out_rg is not None else out_nr.score.float())
            pa_nr_t = (
                out_nr.p_absent.float()
                if out_nr.p_absent is not None
                else torch.zeros(len(chunk), dtype=torch.float32, device=device)
            )
            pa_t = out_rg.p_absent.float() if (out_rg is not None and out_rg.p_absent is not None) else pa_nr_t
            b_list = [pa_t, out_nr.bag_spec_gate.float(), bag_regime_id]
            if want_rag:
                b_list.append(pa_nr_t)
            cand_cpu = torch.stack(c_list, dim=0).to("cpu", non_blocking=non_blocking)
            bag_cpu = torch.stack(b_list, dim=0).to("cpu", non_blocking=non_blocking)
            del out_nr, out_rg
            return cand_cpu, bag_cpu
        finally:
            if lib_ev is not None:
                del lib_ev

    def _flush_pending(pending_item: tuple | None) -> None:
        if pending_item is None:
            return
        (
            p_chunk,
            cand_cpu,
            bag_cpu,
            done_ev,
            has_rg_item,
            is_tta_item,
            retry_payload,
        ) = pending_item
        if done_ev is not None:
            done_ev.synchronize()
        cand_np = cand_cpu.numpy()
        bag_np = bag_cpu.numpy()
        # Off-GPU finite check (zero GPU sync stall!): retry only the rare non-finite chunk in FP32.
        if use_fp16 and retry_payload is not None:
            has_nonfinite = not bool(np.isfinite(bag_np).all())
            if not has_nonfinite:
                for b_i, b in enumerate(p_chunk):
                    if not bool(np.isfinite(cand_np[:, b_i, : len(b["rows"])]).all()):
                        has_nonfinite = True
                        break
            if has_nonfinite:
                p_raw_cpu, p_shape, p_meta_cpu, p_lib_base_cpu = retry_payload
                qids_bad = [b["id"] for b in p_chunk]
                cand_32, bag_32 = _eval_chunk_on_dev(
                    p_chunk,
                    p_raw_cpu,
                    p_shape,
                    p_meta_cpu,
                    p_lib_base_cpu,
                    fp16_flag=False,
                    non_blocking=False,
                )
                cand_np = cand_32.numpy()
                bag_np = bag_32.numpy()
                ok_fp32 = bool(np.isfinite(bag_np).all()) and all(
                    bool(np.isfinite(cand_np[:, b_i, : len(b["rows"])]).all())
                    for b_i, b in enumerate(p_chunk)
                )
                print(
                    f"[SpecUni][FP16-fallback] qids={qids_bad} denoise={denoise_mode} retried in FP32 -> finite={ok_fp32}",
                    flush=True,
                )

        for b_i, b in enumerate(p_chunk):
            n_c = len(b["rows"])
            out_rows[id_col].extend([b["id"]] * n_c)
            if id_col != "qid":
                out_rows["qid"].extend([b["qid"]] * n_c)
            out_rows["ik14"].extend(b["ik14"])
            out_rows["row"].extend(b["rows"])
            out_rows["is_true"].extend(b["is_true"])
            out_rows["specuni_score"].extend(cand_np[0, b_i, :n_c].tolist())
            out_rows["specuni_ll_fwd"].extend(cand_np[1, b_i, :n_c].tolist())
            out_rows["specuni_ll_ion"].extend(cand_np[2, b_i, :n_c].tolist())
            out_rows["specuni_r_cross"].extend(cand_np[3, b_i, :n_c].tolist())
            out_rows["specuni_s_duel"].extend(cand_np[4, b_i, :n_c].tolist())
            out_rows["specuni_p_absent"].extend([float(bag_np[0, b_i])] * n_c)
            out_rows["specuni_gate"].extend([float(bag_np[1, b_i])] * n_c)
            out_rows["specuni_regime_id"].extend([int(round(float(bag_np[2, b_i])))] * n_c)
            c_idx = 5
            b_idx = 3
            if has_rg_item:
                out_rows["specuni_rag"].extend(cand_np[c_idx, b_i, :n_c].tolist())
                out_rows["specuni_p_absent_norag"].extend([float(bag_np[b_idx, b_i])] * n_c)
                c_idx += 1
                b_idx += 1
            if is_tta_item:
                out_rows["specuni_tta_score"].extend(cand_np[c_idx, b_i, :n_c].tolist())
                out_rows["specuni_tta_ll_fwd"].extend(cand_np[c_idx + 1, b_i, :n_c].tolist())
                out_rows["specuni_tta_p_absent"].extend([float(bag_np[b_idx, b_i])] * n_c)
                if has_rg_item:
                    out_rows["specuni_tta_rag"].extend(cand_np[c_idx + 2, b_i, :n_c].tolist())

    def _run_one_chunk(
        chunk: list[dict],
        raw_cpu: dict,
        shape,
        meta_cpu: dict,
        lib_base_cpu,
    ) -> tuple:
        cand_cpu, bag_cpu = _eval_chunk_on_dev(
            chunk,
            raw_cpu,
            shape,
            meta_cpu,
            lib_base_cpu,
            fp16_flag=use_fp16,
            non_blocking=use_fp16,
        )
        done_ev = None
        if use_fp16:
            done_ev = torch.cuda.Event()
            done_ev.record()
        retry_payload = (raw_cpu, shape, meta_cpu, lib_base_cpu) if use_fp16 else None
        return (chunk, cand_cpu, bag_cpu, done_ev, want_rag, use_tta, retry_payload)

    collected_bytes = 0
    cache_capped = False
    with torch.inference_mode():
        pending = None
        start_idx = 0
        if prepacked_chunks is not None:
            for item in prepacked_chunks:
                chunk, raw_cpu, shape, meta_cpu, lib_base_cpu = item
                next_pending = _run_one_chunk(chunk, raw_cpu, shape, meta_cpu, lib_base_cpu)
                _flush_pending(pending)
                pending = next_pending
            start_idx = len(prepacked_chunks)
        if need_packer and start_idx < len(chunks):
            with ThreadPoolExecutor(max_workers=2) as pack_pool:
                next_fut = pack_pool.submit(_pack_chunk, chunks[start_idx])
                for step_idx in range(start_idx, len(chunks)):
                    chunk, raw_cpu, shape, meta_cpu, lib_base_cpu = next_fut.result()
                    if step_idx + 1 < len(chunks):
                        next_fut = pack_pool.submit(_pack_chunk, chunks[step_idx + 1])
                    if collect_prepacked is not None and not cache_capped:
                        item_tuple = (chunk, raw_cpu, shape, meta_cpu, lib_base_cpu)
                        item_bytes = _estimate_prepacked_bytes((raw_cpu, meta_cpu, lib_base_cpu))
                        if max_prepack_bytes is None or (collected_bytes + item_bytes <= max_prepack_bytes):
                            collect_prepacked.append(item_tuple)
                            collected_bytes += item_bytes
                        else:
                            cache_capped = True
                    next_pending = _run_one_chunk(chunk, raw_cpu, shape, meta_cpu, lib_base_cpu)
                    _flush_pending(pending)
                    pending = next_pending
        _flush_pending(pending)

    if prepack_stats is not None:
        prepack_stats["bytes"] = int(collected_bytes)
        prepack_stats["complete"] = not cache_capped
        prepack_stats["cached_chunks"] = len(collect_prepacked) if collect_prepacked is not None else 0
        prepack_stats["total_chunks"] = len(chunks)

    return pl.DataFrame(out_rows)


def _record_tensor_stream(obj: object, stream: torch.cuda.Stream) -> None:
    if isinstance(obj, torch.Tensor):
        obj.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                v.record_stream(stream)


def score_specuni_panel_multi(
    models: Sequence[SpecUni],
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    batch_queries: int = 4,
    chunk_k: int = 32,
    max_frags: int = 160_000,
    s_max: int = 12,
    library_sidecar: LibrarySidecar | None = None,
    c1_stores: Sequence[C1CandidateStore | None] | None = None,
    use_tta: bool = False,
    denoise_mode: str = "raw",
    store: PackedStore | None = None,
    spectra_denoised: tuple[PackedSpectra, np.ndarray | None] | None = None,
    bags_meta: list[dict] | None = None,
    sort_by_cands: bool = True,
    mask_zero_ce: bool = False,
    overflow_stats: dict[str, int] | None = None,
) -> list[pl.DataFrame]:
    """Chunk-outer, models-inner FP16 scoring for `M` models sharing `(denoise_mode, p_max, a_max, adducts)`.

    Packs each chunk ONCE on a background thread with pinned memory, prefetches H2D on a dedicated
    CUDA transfer stream, runs all model-independent GPU prep (`expand`, `peak_feat`, `mol_graph_aux`,
    `WL`, exact fp64 `compact_match`, bag/group alignment, `form_atoms`, `MolGraphormer` SPD/arom,
    and `LibrarySidecar` H2D) ONCE via `prepare_shared_chunk_gpu`, and evaluates each model sequentially
    on that resident chunk (0.0 ULP parity, zero 900 MB CPU prepacked cache, T4-safe VRAM).
    """
    from concurrent.futures import ThreadPoolExecutor

    from casmi.specuni.data import FastBagPacker
    from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
    from casmi.specuni.tta import run_specuni_tta_from_raw
    from casmi.treecross.rag import assemble_sidecar_for_treecross

    n_models = len(models)
    if n_models == 0:
        return []
    if n_models == 1:
        c1_0 = c1_stores[0] if (c1_stores is not None and len(c1_stores) > 0) else None
        return [
            score_specuni_panel(
                models[0],
                qdf,
                cdf,
                spectra_dir,
                packed_dir,
                device,
                id_col=id_col,
                batch_queries=batch_queries,
                chunk_k=chunk_k,
                s_max=s_max,
                library_sidecar=library_sidecar,
                c1_store=c1_0,
                use_tta=use_tta,
                denoise_mode=denoise_mode,
                store=store,
                spectra_denoised=spectra_denoised,
                bags_meta=bags_meta,
                sort_by_cands=sort_by_cands,
                mask_zero_ce=mask_zero_ce,
                overflow_stats=overflow_stats,
            )
        ]

    for m in models:
        m.eval()

    p_max = int(models[0].cfg.p_max)
    a_max = int(models[0].cfg.a_max)
    adducts = tuple(models[0].cfg.adducts)
    for m in models[1:]:
        if int(m.cfg.p_max) != p_max or int(m.cfg.a_max) != a_max or tuple(m.cfg.adducts) != adducts:
            raise ValueError("score_specuni_panel_multi requires all models to share (p_max, a_max, adducts)")

    if c1_stores is not None and len(c1_stores) != n_models:
        raise ValueError(f"c1_stores length ({len(c1_stores)}) must match models length ({n_models})")
    c1_list: list[C1CandidateStore | None] = (
        list(c1_stores) if c1_stores is not None else [None] * n_models
    )
    has_rag_caps = [(m.lib_readout is not None) or bool(m.cfg.use_in_context_library) for m in models]
    want_rags = [bool(library_sidecar is not None and cap) for cap in has_rag_caps]
    any_want_rag = any(want_rags)
    any_real_frag_atoms = any(bool(m.cfg.use_real_frag_atoms) for m in models)
    any_mol_graphormer = any(m.mol_graphormer is not None for m in models)
    any_nl_bias = any((m.spec.nl_bias is not None) or (m.cross_nl_bias is not None) for m in models)

    def _empty_rows(want_rag_m: bool) -> dict[str, list]:
        r: dict[str, list] = {
            id_col: [],
            "qid": [],
            "ik14": [],
            "row": [],
            "is_true": [],
            "specuni_score": [],
            "specuni_ll_fwd": [],
            "specuni_ll_ion": [],
            "specuni_r_cross": [],
            "specuni_s_duel": [],
            "specuni_p_absent": [],
            "specuni_gate": [],
        }
        if want_rag_m:
            r["specuni_rag"] = []
            r["specuni_p_absent_norag"] = []
        if use_tta:
            r["specuni_tta_score"] = []
            r["specuni_tta_ll_fwd"] = []
            r["specuni_tta_p_absent"] = []
            if want_rag_m:
                r["specuni_tta_rag"] = []
        return r

    out_rows_list = [_empty_rows(wr) for wr in want_rags]

    if store is None:
        store = PackedStore(packed_dir)
    if spectra_denoised is not None:
        spectra, orig_local_idx = spectra_denoised
    else:
        spectra_raw = PackedSpectra.load(spectra_dir)
        denoise_cfg = DenoiseConfig.from_mode(denoise_mode)
        spectra, orig_local_idx, _ = denoise_packed_spectra(spectra_raw, denoise_cfg)
    adduct_map = _build_adduct_map(spectra, adducts)
    if bags_meta is None:
        bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col=id_col, s_max=s_max)
    if sort_by_cands and batch_queries > 1 and len(bags_meta) > batch_queries:
        ordered_bags = sorted(bags_meta, key=lambda b: len(b["rows"]))
    else:
        ordered_bags = bags_meta
    if not ordered_bags:
        return [pl.DataFrame(r) for r in out_rows_list]

    packer = FastBagPacker(
        store, spectra, adduct_map=adduct_map, p_max=p_max, orig_local_idx=orig_local_idx
    )
    chunks = [ordered_bags[i0 : i0 + batch_queries] for i0 in range(0, len(ordered_bags), batch_queries)]
    use_fp16 = device.type == "cuda"
    use_pin = use_fp16

    def _pack_chunk(ch: list[dict]):
        c_max = max(len(b["rows"]) for b in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_pin)
        lib_base_cpu = None
        if any_want_rag and library_sidecar is not None:
            b_ids = np.asarray([b["id"] for b in ch], dtype=np.int64)
            lib_base_cpu = assemble_sidecar_for_treecross(
                library_sidecar,
                b_ids,
                meta_cpu["cand_row_global"],
                meta_cpu["peak_sid"],
                meta_cpu["peak_orig_local"],
                meta_cpu["sb_peak_valid"].numpy(),
            )
        return ch, raw_cpu, shape, meta_cpu, lib_base_cpu

    def _eval_one_model_from_shared(
        model_i: SpecUni,
        want_rag_i: bool,
        chunk: list[dict],
        raw: dict,
        shape,
        meta: dict,
        shared_ctx,
        lib_ev,
        *,
        fp16_flag: bool,
        non_blocking: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_tta:
            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16_flag):
                tta_out = run_specuni_tta_from_raw(
                    model_i, raw, shape, meta, library=lib_ev, chunk_k=chunk_k, shared_ctx=shared_ctx
                )
            cand_tensors = [
                tta_out.score_stock_norag.float(),
                tta_out.ll_fwd_stock.float(),
                tta_out.ll_ion.float(),
                tta_out.r_cross_stock.float(),
                tta_out.s_duel.float(),
            ]
            if want_rag_i:
                cand_tensors.append(
                    tta_out.score_stock_rag.float()
                    if tta_out.score_stock_rag is not None
                    else tta_out.score_stock_norag.float()
                )
            cand_tensors.append(tta_out.score_tta_norag.float())
            cand_tensors.append(tta_out.ll_fwd_tta.float())
            if want_rag_i:
                cand_tensors.append(
                    tta_out.score_tta_rag.float()
                    if tta_out.score_tta_rag is not None
                    else tta_out.score_tta_norag.float()
                )
            bag_tensors = [
                tta_out.p_absent_stock.float(),
                tta_out.bag_spec_gate.float(),
            ]
            if want_rag_i:
                bag_tensors.append(tta_out.p_absent_stock.float())
            bag_tensors.append(tta_out.p_absent_tta.float())
            cand_cpu = torch.stack(cand_tensors, dim=0).to("cpu", non_blocking=non_blocking)
            bag_cpu = torch.stack(bag_tensors, dim=0).to("cpu", non_blocking=non_blocking)
            del tta_out
            return cand_cpu, bag_cpu

        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16_flag):
            out_nr, out_rg = run_unified_step_from_raw(
                model_i,
                raw,
                shape,
                meta,
                chunk_k=chunk_k,
                library=None,
                rag_library=lib_ev,
                compute_perm=False,
                shared_ctx=shared_ctx,
            )
        c_list = [
            out_nr.score.float(),
            out_nr.ll_fwd.float(),
            out_nr.ll_ion.float(),
            out_nr.r_cross.float(),
            out_nr.s_duel.float(),
        ]
        if want_rag_i:
            c_list.append(out_rg.score.float() if out_rg is not None else out_nr.score.float())
        pa_nr_t = (
            out_nr.p_absent.float()
            if out_nr.p_absent is not None
            else torch.zeros(len(chunk), dtype=torch.float32, device=device)
        )
        pa_t = out_rg.p_absent.float() if (out_rg is not None and out_rg.p_absent is not None) else pa_nr_t
        b_list = [pa_t, out_nr.bag_spec_gate.float()]
        if want_rag_i:
            b_list.append(pa_nr_t)
        cand_cpu = torch.stack(c_list, dim=0).to("cpu", non_blocking=non_blocking)
        bag_cpu = torch.stack(b_list, dim=0).to("cpu", non_blocking=non_blocking)
        del out_nr, out_rg
        return cand_cpu, bag_cpu

    def _build_lib_evs(chunk: list[dict], meta_cpu: dict, lib_base_cpu) -> dict[int, object]:
        """Move `LibraryEvidence` ONCE per distinct `c1_store` identity used by models in this group."""
        if lib_base_cpu is None or not any_want_rag:
            return {}
        by_c1: dict[int, object] = {}
        b_ids: np.ndarray | None = None
        for mi in range(n_models):
            if not want_rags[mi]:
                continue
            c1_st = c1_list[mi]
            key = 0 if c1_st is None else id(c1_st)
            if key not in by_c1:
                lib_cpu = lib_base_cpu
                if c1_st is not None:
                    if b_ids is None:
                        b_ids = np.asarray([b["id"] for b in chunk], dtype=np.int64)
                    lib_cpu = attach_c1_features(lib_cpu, c1_st.assemble(b_ids, meta_cpu["cand_row_global"]))
                by_c1[key] = move_library(lib_cpu, device)
        return by_c1

    def _apply_zero_ce(raw: dict, meta: dict) -> tuple[dict, dict]:
        if not mask_zero_ce:
            return raw, meta
        raw = dict(raw)
        if "s_ce" in raw:
            raw["s_ce"] = torch.full_like(raw["s_ce"], float("nan"))
        meta = dict(meta)
        for _ce_k in ("sb_s_ce", "sb_ce"):
            if _ce_k in meta:
                meta[_ce_k] = torch.full_like(meta[_ce_k], float("nan"))
        return raw, meta

    def _flush_pending(pending_item: tuple | None) -> None:
        if pending_item is None:
            return
        p_chunk, per_m_cpu, done_ev, retry_payload = pending_item
        if done_ev is not None:
            done_ev.synchronize()

        # Check each model for rare FP16 non-finite outputs; retry ONLY affected model(s) in FP32
        retry_shared = None
        retry_raw = retry_meta = retry_libs = None
        try:
            for mi in range(n_models):
                cand_cpu, bag_cpu = per_m_cpu[mi]
                cand_np = cand_cpu.numpy()
                bag_np = bag_cpu.numpy()
                if use_fp16 and retry_payload is not None:
                    has_nonfinite = not bool(np.isfinite(bag_np).all())
                    if not has_nonfinite:
                        for b_i, b in enumerate(p_chunk):
                            if not bool(np.isfinite(cand_np[:, b_i, : len(b["rows"])]).all()):
                                has_nonfinite = True
                                break
                    if has_nonfinite:
                        if device.type == "cuda":
                            torch.cuda.current_stream(device).synchronize()
                        p_raw_cpu, p_shape, p_meta_cpu, p_lib_base_cpu = retry_payload
                        if retry_shared is None:
                            retry_raw, retry_meta = _apply_zero_ce(
                                _move_to_dev(p_raw_cpu, device), _move_to_dev(p_meta_cpu, device)
                            )
                            retry_shared = prepare_shared_chunk_gpu(
                                retry_raw,
                                p_shape,
                                retry_meta,
                                a_max=a_max,
                                p_max=p_max,
                                s_max=s_max,
                                need_form_atoms=any_real_frag_atoms,
                                need_mol_spd_arom=any_mol_graphormer,
                                need_nl_static=any_nl_bias,
                                overflow_stats=overflow_stats,
                            )
                            retry_libs = _build_lib_evs(p_chunk, p_meta_cpu, p_lib_base_cpu)
                        c1_st = c1_list[mi]
                        lib_key = 0 if c1_st is None else id(c1_st)
                        lib_ev_i = retry_libs.get(lib_key) if (want_rags[mi] and retry_libs is not None) else None
                        cand_32, bag_32 = _eval_one_model_from_shared(
                            models[mi],
                            want_rags[mi],
                            p_chunk,
                            retry_raw,
                            p_shape,
                            retry_meta,
                            retry_shared,
                            lib_ev_i,
                            fp16_flag=False,
                            non_blocking=False,
                        )
                        cand_np = cand_32.numpy()
                        bag_np = bag_32.numpy()
                        ok_fp32 = bool(np.isfinite(bag_np).all()) and all(
                            bool(np.isfinite(cand_np[:, b_i, : len(b["rows"])]).all())
                            for b_i, b in enumerate(p_chunk)
                        )
                        print(
                            f"[SpecUni][FP16-fallback] m={mi} qids={[b['id'] for b in p_chunk]} "
                            f"denoise={denoise_mode} retried in FP32 -> finite={ok_fp32}",
                            flush=True,
                        )

                out_rows = out_rows_list[mi]
                has_rg_item = want_rags[mi]
                for b_i, b in enumerate(p_chunk):
                    n_c = len(b["rows"])
                    out_rows[id_col].extend([b["id"]] * n_c)
                    if id_col != "qid":
                        out_rows["qid"].extend([b["qid"]] * n_c)
                    out_rows["ik14"].extend(b["ik14"])
                    out_rows["row"].extend(b["rows"])
                    out_rows["is_true"].extend(b["is_true"])
                    out_rows["specuni_score"].extend(cand_np[0, b_i, :n_c].tolist())
                    out_rows["specuni_ll_fwd"].extend(cand_np[1, b_i, :n_c].tolist())
                    out_rows["specuni_ll_ion"].extend(cand_np[2, b_i, :n_c].tolist())
                    out_rows["specuni_r_cross"].extend(cand_np[3, b_i, :n_c].tolist())
                    out_rows["specuni_s_duel"].extend(cand_np[4, b_i, :n_c].tolist())
                    out_rows["specuni_p_absent"].extend([float(bag_np[0, b_i])] * n_c)
                    out_rows["specuni_gate"].extend([float(bag_np[1, b_i])] * n_c)
                    c_idx = 5
                    b_idx = 2
                    if has_rg_item:
                        out_rows["specuni_rag"].extend(cand_np[c_idx, b_i, :n_c].tolist())
                        out_rows["specuni_p_absent_norag"].extend([float(bag_np[b_idx, b_i])] * n_c)
                        c_idx += 1
                        b_idx += 1
                    if use_tta:
                        out_rows["specuni_tta_score"].extend(cand_np[c_idx, b_i, :n_c].tolist())
                        out_rows["specuni_tta_ll_fwd"].extend(cand_np[c_idx + 1, b_i, :n_c].tolist())
                        out_rows["specuni_tta_p_absent"].extend([float(bag_np[b_idx, b_i])] * n_c)
                        if has_rg_item:
                            out_rows["specuni_tta_rag"].extend(cand_np[c_idx + 2, b_i, :n_c].tolist())
        finally:
            del retry_shared, retry_raw, retry_meta, retry_libs

    h2d_stream = torch.cuda.Stream(device=device) if use_fp16 else None

    def _enqueue_h2d(item):
        ch_i, raw_cpu_i, shape_i, meta_cpu_i, lib_base_cpu_i = item
        if h2d_stream is not None:
            with torch.cuda.stream(h2d_stream):
                raw_dev = _move_to_dev(raw_cpu_i, device)
                meta_dev = _move_to_dev(meta_cpu_i, device)
            return (ch_i, raw_cpu_i, shape_i, meta_cpu_i, lib_base_cpu_i, raw_dev, meta_dev)
        return (
            ch_i,
            raw_cpu_i,
            shape_i,
            meta_cpu_i,
            lib_base_cpu_i,
            _move_to_dev(raw_cpu_i, device),
            _move_to_dev(meta_cpu_i, device),
        )

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pack_pool:
        pending = None
        next_fut = pack_pool.submit(_pack_chunk, chunks[0])
        cur_item = next_fut.result()
        next_fut = pack_pool.submit(_pack_chunk, chunks[1]) if len(chunks) > 1 else None
        cur_prefetched = _enqueue_h2d(cur_item)

        try:
            for step_idx in range(len(chunks)):
                chunk, raw_cpu, shape, meta_cpu, lib_base_cpu, raw, meta = cur_prefetched
                if h2d_stream is not None:
                    cur_stream = torch.cuda.current_stream(device)
                    cur_stream.wait_stream(h2d_stream)
                    _record_tensor_stream(raw, cur_stream)
                    _record_tensor_stream(meta, cur_stream)

                # Prefetch next chunk on CPU + H2D stream while GPU runs all M models on current chunk
                if next_fut is not None:
                    nxt_item = next_fut.result()
                    if step_idx + 2 < len(chunks):
                        next_fut = pack_pool.submit(_pack_chunk, chunks[step_idx + 2])
                    else:
                        next_fut = None
                    cur_prefetched = _enqueue_h2d(nxt_item)
                else:
                    cur_prefetched = None

                raw, meta = _apply_zero_ce(raw, meta)
                shared_ctx = prepare_shared_chunk_gpu(
                    raw,
                    shape,
                    meta,
                    a_max=a_max,
                    p_max=p_max,
                    s_max=s_max,
                    need_form_atoms=any_real_frag_atoms,
                    need_mol_spd_arom=any_mol_graphormer,
                    need_nl_static=any_nl_bias,
                    overflow_stats=overflow_stats,
                )
                lib_evs = _build_lib_evs(chunk, meta_cpu, lib_base_cpu)

                per_m_cpu: list[tuple[torch.Tensor, torch.Tensor]] = []
                try:
                    for mi in range(n_models):
                        c1_st = c1_list[mi]
                        lib_key = 0 if c1_st is None else id(c1_st)
                        lib_ev_i = lib_evs.get(lib_key) if want_rags[mi] else None
                        per_m_cpu.append(
                            _eval_one_model_from_shared(
                                models[mi],
                                want_rags[mi],
                                chunk,
                                raw,
                                shape,
                                meta,
                                shared_ctx,
                                lib_ev_i,
                                fp16_flag=use_fp16,
                                non_blocking=use_fp16,
                            )
                        )
                finally:
                    del shared_ctx, lib_evs, raw, meta

                done_ev = None
                if use_fp16:
                    done_ev = torch.cuda.Event()
                    done_ev.record()
                retry_payload = (raw_cpu, shape, meta_cpu, lib_base_cpu) if use_fp16 else None
                next_pending = (chunk, per_m_cpu, done_ev, retry_payload)
                _flush_pending(pending)
                pending = next_pending

            _flush_pending(pending)
        finally:
            # Ensure any in-flight async H2D DMA from pinned CPU tensors finishes before unwind drops them
            if h2d_stream is not None:
                h2d_stream.synchronize()

    return [pl.DataFrame(r) for r in out_rows_list]


def _eval_swapguard(
    model: SpecUni,
    out_dir: Path,
    device: torch.device,
    *,
    batch_queries: int = 4,
    chunk_k: int = 32,
    use_tta: bool = False,
    denoise_mode: str = "raw",
) -> dict:
    """Official NP500-table & NP500-table_perm (kin2 top-64) SwapGuard gate."""
    arch = ROOT / "data/tmp/verifier_20261122/np500"
    scored = {}
    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        sc = score_specuni_panel(
            model, qdf, sub, tdir / "spectra", tdir / "packed", device, id_col="qid",
            batch_queries=batch_queries, chunk_k=chunk_k, use_tta=use_tta, denoise_mode=denoise_mode,
        )
        sc.write_parquet(out_dir / f"np500_{name}_k64.parquet")
        scored[name] = sc

    rt = scored["table"]
    pm = scored["table_perm"]

    def _sg_metrics(col: str) -> dict:
        rp = rt.select("qid", "ik14", "is_true", pl.col(col).alias("sc_r")).join(
            pm.select("qid", "ik14", pl.col(col).alias("sc_p")), on=["qid", "ik14"], how="inner"
        )
        rhos = []
        for _q, g in rp.group_by("qid"):
            if g.height >= 10:
                a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                if np.isfinite(a).all() and np.isfinite(b).all() and np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos.append(float(spearmanr(a, b).statistic))
        med_rho = float(np.median(rhos)) if rhos else float("nan")
        mrr_r = mrr25_denom(rt, "qid", "is_true", col, 500)
        mrr_p = mrr25_denom(pm, "qid", "is_true", col, 500)
        return {
            "right": round(mrr_r, 5),
            "perm": round(mrr_p, 5),
            "median_rho": round(med_rho, 5) if np.isfinite(med_rho) else float("nan"),
            "gate_pass": bool(np.isfinite(mrr_p) and np.isfinite(med_rho) and mrr_p <= 0.100 and med_rho <= 0.250),
        }

    base_m = _sg_metrics("specuni_score")
    res = {
        **base_m,
        "head1_fwd_right": round(mrr25_denom(rt, "qid", "is_true", "specuni_ll_fwd", 500), 5),
        "head1_fwd_perm": round(mrr25_denom(pm, "qid", "is_true", "specuni_ll_fwd", 500), 5),
        "right_df": rt,
        "perm_df": pm,
    }
    if use_tta and "specuni_tta_score" in rt.columns:
        res["tta"] = _sg_metrics("specuni_tta_score")
        res["head1_fwd_tta_right"] = round(mrr25_denom(rt, "qid", "is_true", "specuni_tta_ll_fwd", 500), 5)
        res["head1_fwd_tta_perm"] = round(mrr25_denom(pm, "qid", "is_true", "specuni_tta_ll_fwd", 500), 5)
    return res


def _resolve_panel_sidecar(sidecar_root: Path, panel: str, sc_suffix: str) -> Path:
    """Resolve panel sidecar path supporting both flat (`{np500,h1,w1}`) and v4-flash (`{np500-k128,h1-k128,w1}-{r25,r4}`) layouts."""
    flat_dir = sidecar_root / panel
    if (flat_dir / "manifest.json").is_file():
        return flat_dir
    legacy_map = {"np500": f"np500-k128-{sc_suffix}", "h1": f"h1-k128-{sc_suffix}", "w1": f"w1-{sc_suffix}"}
    return sidecar_root / legacy_map[panel]


def _eval_rag_swapguard(
    model: SpecUni,
    out_dir: Path,
    device: torch.device,
    *,
    batch_queries: int = 4,
    c1_store: C1CandidateStore | None = None,
    c1_gate_exact_eligible: bool = False,
    denoise_mode: str = "raw",
    sidecar_root: Path | None = None,
    perm_sidecar_dir: Path | None = None,
    perm_c1_store: C1CandidateStore | None = None,
) -> dict:
    """RAG SwapGuard stress-test on NP500-k128 with REAL candidate-by-shifted-donor `pair` AND real `C1` on BOTH arms.

    Fail-closed: requires a real shifted-spectrum `perm_sidecar_dir` (and `perm_c1_store` when `c1_store` is active)
    built on the exact circularly shifted spectra `ch_p` so candidate-by-donor structural `pair` features AND `C1`
    probabilities are authentically computed for both arms (never grafting right-arm `pair` onto shifted donors).
    """
    from casmi.specuni.data import FastBagPacker
    from casmi.specuni.denoise import DenoiseConfig
    from casmi.specuni.train import _apply_c1_gate_exact_eligible
    from casmi.treecross.rag import assemble_sidecar_for_treecross

    if perm_sidecar_dir is None:
        raise ValueError(
            "_eval_rag_swapguard requires `perm_sidecar_dir` built on the shifted NP500 spectra "
            "(fail-closed: never graft right-arm pair features onto shifted donors)."
        )
    eff_c1_gate = bool(c1_gate_exact_eligible or getattr(model.cfg, "c1_gate_exact_eligible", False))
    if c1_store is not None and perm_c1_store is None:
        raise ValueError("_eval_rag_swapguard requires `perm_c1_store` whenever `c1_store` is provided.")

    flash_root = Path(sidecar_root) if sidecar_root is not None else (ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars")
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    qdf = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids)).sort("bag_id")
    cdf = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    sc_suffix = "r4" if model.lib_readout is None else "r25"
    lib_sc = LibrarySidecar.open(
        _resolve_panel_sidecar(flash_root, "np500", sc_suffix),
        np_in,
        np_in / "read-table/spectra",
        np_in / "read-table/packed",
        donor_readout=True,
        flash_analog=True,
    )
    perm_bags_dir = Path(perm_sidecar_dir).parent / "np500_perm_bags"
    if not (perm_bags_dir / "bags.parquet").is_file():
        perm_bags_dir = np_in
    lib_sc_perm = LibrarySidecar.open(
        Path(perm_sidecar_dir),
        perm_bags_dir,
        np_in / "read-table/spectra",
        np_in / "read-table/packed",
        donor_readout=True,
        flash_analog=True,
    )
    store = PackedStore(np_in / "read-table/packed")
    spectra = PackedSpectra.load(np_in / "read-table/spectra")
    adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
    denoise_cfg = DenoiseConfig.from_mode(denoise_mode)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max, denoise_cfg=denoise_cfg)
    model.eval()

    f_vocab = cdf.select("formula").unique(maintain_order=True).with_row_index("_fid")
    c_work = cdf.join(f_vocab, on="formula", how="left")
    cg = c_work.group_by("bag_id", maintain_order=True).agg(
        pl.col("row").alias("_rows"),
        pl.col("_fid").alias("_fids"),
        pl.col("ik14").alias("_ik14"),
        pl.col("is_true").alias("_is_true"),
        pl.col("qid").first().alias("_qid"),
    )
    joined = cg.join(qdf.select("bag_id", pl.col("spectra").alias("_spectra")), on="bag_id", how="inner").sort("bag_id")
    bags_meta = []
    for r in joined.iter_rows(named=True):
        scans = [int(s) for s in r["_spectra"] if 0 <= int(s) < len(spectra.kept) and spectra.kept[int(s)]][:12]
        if not scans:
            continue
        bags_meta.append(
            {
                "bag_id": int(r["bag_id"]),
                "qid": int(r["_qid"]),
                "rows": [int(x) for x in r["_rows"]],
                "formula_ids": [int(x) for x in r["_fids"]],
                "ik14": list(r["_ik14"]),
                "is_true": list(r["_is_true"]),
                "spectra": scans,
            }
        )

    N = len(bags_meta)
    use_fp16 = device.type == "cuda"
    right_rows: dict[str, list] = {"bag_id": [], "ik14": [], "is_true": [], "rag": [], "norag": []}
    perm_rows: dict[str, list] = {"bag_id": [], "ik14": [], "is_true": [], "rag": [], "norag": []}

    with torch.inference_mode():
        for i0 in range(0, N, batch_queries):
            ch_r = bags_meta[i0 : i0 + batch_queries]
            b_len = len(ch_r)
            ch_p = []
            for k in range(b_len):
                src = bags_meta[(i0 + k + 1) % N]
                ch_p.append({**ch_r[k], "spectra": src["spectra"]})

            c_max = max(len(b["rows"]) for b in ch_r)
            # 1. Right pass
            raw_r_cpu, shape_r, meta_r_cpu = packer.pack(ch_r, c_max=c_max, s_max=12, perm_b=0, pin=use_fp16)
            raw_r = _move_to_dev(raw_r_cpu, device)
            meta_r = _move_to_dev(meta_r_cpu, device)
            bids_r = np.asarray([b["bag_id"] for b in ch_r], dtype=np.int64)
            lib_r_cpu = assemble_sidecar_for_treecross(
                lib_sc,
                bids_r,
                meta_r_cpu["cand_row_global"],
                meta_r_cpu["peak_sid"],
                meta_r_cpu["peak_orig_local"],
                meta_r_cpu["sb_peak_valid"].numpy(),
            )
            if c1_store is not None:
                lib_r_cpu = attach_c1_features(lib_r_cpu, c1_store.assemble(bids_r, meta_r_cpu["cand_row_global"]))
            if eff_c1_gate:
                lib_r_cpu = _apply_c1_gate_exact_eligible(lib_r_cpu)
            lib_r = move_library(lib_r_cpu, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                out_r_nr, out_r_rg = run_unified_step_from_raw(
                    model, raw_r, shape_r, meta_r, chunk_k=32, library=None, rag_library=lib_r
                )
            r_scores_cpu = torch.stack([out_r_nr.score.float(), out_r_rg.score.float()], dim=0).cpu()
            del out_r_nr, out_r_rg, raw_r, meta_r, lib_r

            # 2. Perm pass (real shifted-spectrum sidecar with authentic candidate-by-shifted-donor pair & C1!)
            raw_p_cpu, shape_p, meta_p_cpu = packer.pack(ch_p, c_max=c_max, s_max=12, perm_b=0, pin=use_fp16)
            raw_p = _move_to_dev(raw_p_cpu, device)
            meta_p = _move_to_dev(meta_p_cpu, device)
            lib_p_cpu = assemble_sidecar_for_treecross(
                lib_sc_perm,
                bids_r,
                meta_p_cpu["cand_row_global"],
                meta_p_cpu["peak_sid"],
                meta_p_cpu["peak_orig_local"],
                meta_p_cpu["sb_peak_valid"].numpy(),
            )
            if perm_c1_store is not None:
                lib_p_cpu = attach_c1_features(lib_p_cpu, perm_c1_store.assemble(bids_r, meta_p_cpu["cand_row_global"]))
            if eff_c1_gate:
                lib_p_cpu = _apply_c1_gate_exact_eligible(lib_p_cpu)
            lib_p = move_library(lib_p_cpu, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                out_p_nr, out_p_rg = run_unified_step_from_raw(
                    model, raw_p, shape_p, meta_p, chunk_k=32, library=None, rag_library=lib_p
                )
            p_scores_cpu = torch.stack([out_p_nr.score.float(), out_p_rg.score.float()], dim=0).cpu().numpy()
            r_scores_np = r_scores_cpu.numpy()
            r_nr_np, r_rg_np = r_scores_np[0], r_scores_np[1]
            p_nr_np, p_rg_np = p_scores_cpu[0], p_scores_cpu[1]
            del out_p_nr, out_p_rg, raw_p, meta_p, lib_p

            for b_i, b in enumerate(ch_r):
                n_c = len(b["rows"])
                right_rows["bag_id"].extend([b["bag_id"]] * n_c)
                right_rows["ik14"].extend(b["ik14"])
                right_rows["is_true"].extend(b["is_true"])
                right_rows["rag"].extend(r_rg_np[b_i, :n_c].tolist())
                right_rows["norag"].extend(r_nr_np[b_i, :n_c].tolist())
                perm_rows["bag_id"].extend([b["bag_id"]] * n_c)
                perm_rows["ik14"].extend(b["ik14"])
                perm_rows["is_true"].extend(b["is_true"])
                perm_rows["rag"].extend(p_rg_np[b_i, :n_c].tolist())
                perm_rows["norag"].extend(p_nr_np[b_i, :n_c].tolist())

    rt = pl.DataFrame(right_rows)
    pm = pl.DataFrame(perm_rows)

    def _metrics(col: str) -> dict:
        rp = rt.select("bag_id", "ik14", pl.col(col).alias("sc_r")).join(
            pm.select("bag_id", "ik14", pl.col(col).alias("sc_p")), on=["bag_id", "ik14"], how="inner"
        )
        rhos = []
        for _q, g in rp.group_by("bag_id"):
            if g.height >= 10:
                a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos.append(float(spearmanr(a, b).statistic))
        med_rho = float(np.median(rhos)) if rhos else 0.0
        mrr_r = mrr25_denom(rt, "bag_id", "is_true", col, np_lbl_b.height)
        mrr_p = mrr25_denom(pm, "bag_id", "is_true", col, np_lbl_b.height)
        return {
            "right": round(mrr_r, 5),
            "perm": round(mrr_p, 5),
            "median_rho": round(med_rho, 5),
            "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
        }

    return {"rag": _metrics("rag"), "norag": _metrics("norag")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni v1 evaluation & v8-unify export CLI")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("kill_gate", "fast", "full"), default="kill_gate")
    p.add_argument("--batch-queries", type=int, default=4)
    p.add_argument("--rag-eval", action="store_true")
    p.add_argument("--sidecar-root", type=Path, default=None, help="Override directory containing panel LibrarySidecars")
    p.add_argument("--perm-sidecar-dir", type=Path, default=None, help="Real shifted-spectrum NP500 sidecar for RAG SwapGuard")
    p.add_argument("--c1-cache-dir", type=Path, default=None, help="Directory with V4-clean C1Matcher v3/v4 score parquets")
    p.add_argument("--c1-min-prob", type=float, default=0.0, help="Minimum calibrated C1 probability threshold")
    p.add_argument("--c1-gate-exact-eligible", action=argparse.BooleanOptionalAction, default=False, help="Gate same_key by confirmed C1 evidence")
    p.add_argument("--tta", action="store_true", help="Enable zero-retraining shared-trunk SpecUni-TTA")
    p.add_argument("--eval-p-max", type=int, default=0, help="Override model.cfg.p_max during eval (0 = use checkpoint p_max)")
    p.add_argument("--denoise-mode", type=str, default="", help="Override denoise mode (empty = use checkpoint cfg.denoise_mode)")
    p.add_argument("--compile", action="store_true", help="Opt-in torch.compile on CUDA during eval (default eager to avoid dynamic-shape recompile storms)")
    p.add_argument("--no-compile", action="store_true", help="Deprecated alias (eager is already default)")
    p.add_argument("--export-dir", type=Path, default=None)
    args = p.parse_args(argv)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    if int(args.eval_p_max) > 0:
        cfg.p_max = int(args.eval_p_max)
    denoise_mode = args.denoise_mode.strip() if args.denoise_mode.strip() else str(getattr(cfg, "denoise_mode", "raw"))
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    _maybe_compile_model(model, enable=(bool(args.compile) and not bool(args.no_compile)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "ckpt": str(args.ckpt),
        "step": ck.get("step"),
        "mode": args.mode,
        "tta": bool(args.tta),
        "denoise_mode": denoise_mode,
    }

    # 1. Official SwapGuard (mandatory in both kill_gate & full!)
    sg = _eval_swapguard(model, out_dir, device, batch_queries=args.batch_queries, use_tta=args.tta, denoise_mode=denoise_mode)
    results["swapguard_k64"] = {k: v for k, v in sg.items() if not k.endswith("_df")}
    print("SWAPGUARD:", json.dumps(results["swapguard_k64"], indent=2), flush=True)

    if model.cfg.use_in_context_library and args.perm_sidecar_dir is not None:
        sg_rag = _eval_rag_swapguard(
            model,
            out_dir,
            device,
            batch_queries=args.batch_queries,
            denoise_mode=denoise_mode,
            sidecar_root=args.sidecar_root,
            perm_sidecar_dir=args.perm_sidecar_dir,
        )
        results["swapguard_rag_np500_k128"] = sg_rag
        print("SWAPGUARD_RAG:", json.dumps(sg_rag, indent=2), flush=True)

    if args.mode in ("fast", "full"):
        flash_root = Path(args.sidecar_root) if args.sidecar_root is not None else (ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars")
        use_rag = bool(args.rag_eval and (model.lib_readout is not None or model.cfg.use_in_context_library))
        sc_suffix = "r4" if (model.lib_readout is None and model.cfg.use_in_context_library) else "r25"
        c1_min_prob = float(args.c1_min_prob)
        eff_c1_gate = bool(
            args.c1_gate_exact_eligible
            or getattr(cfg, "c1_gate_exact_eligible", False)
            or ck.get("c1_gate_exact_eligible", False)
        )
        results["c1_gate_exact_eligible"] = eff_c1_gate

        def _load_c1(name: str) -> C1CandidateStore | None:
            return _load_c1_store_fail_closed(args.c1_cache_dir, name, min_prob=c1_min_prob)

        # 2. NP500-k128 (also timed for Kaggle 2xT4 FP16 serving cost projection)
        np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
        np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = np_lbl_b["bag_id"].implode()
        np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        np_c = (
            pl.read_parquet(np_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        np_lib = (
            LibrarySidecar.open(_resolve_panel_sidecar(flash_root, "np500", sc_suffix), np_in, np_in / "read-table/spectra", np_in / "read-table/packed", donor_readout=True, flash_analog=True)
            if use_rag
            else None
        )
        np_c1 = _load_c1("np500_c1_scores.parquet") if use_rag else None
        t_np0 = time.monotonic()
        np_sc = score_specuni_panel(
            model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=args.batch_queries, library_sidecar=np_lib, c1_store=np_c1,
            c1_gate_exact_eligible=eff_c1_gate,
            use_tta=args.tta, denoise_mode=denoise_mode,
        )
        np_wall_s = time.monotonic() - t_np0
        np_sc.write_parquet(out_dir / "np500_k128.parquet")
        results["np500_k128"] = {
            "norag": round(mrr25_denom(np_sc, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
            "head1_fwd": round(mrr25_denom(np_sc, "bag_id", "is_true", "specuni_ll_fwd", np_lbl_b.height), 5),
            "rag": round(mrr25_denom(np_sc, "bag_id", "is_true", "specuni_rag", np_lbl_b.height), 5) if "specuni_rag" in np_sc.columns else None,
            "tta_norag": round(mrr25_denom(np_sc, "bag_id", "is_true", "specuni_tta_score", np_lbl_b.height), 5) if "specuni_tta_score" in np_sc.columns else None,
            "tta_rag": round(mrr25_denom(np_sc, "bag_id", "is_true", "specuni_tta_rag", np_lbl_b.height), 5) if "specuni_tta_rag" in np_sc.columns else None,
            "wall_s_5090": round(np_wall_s, 2),
            "ms_per_query_5090": round(1000.0 * np_wall_s / max(1, np_lbl_b.height), 1),
        }

        # 3. H1-k128 (154 primary bags)
        h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
        h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        h1_ids = h1_lbl_b["bag_id"].implode()
        h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_c = (
            pl.read_parquet(h1_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(h1_ids))
            .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        h1_lib = (
            LibrarySidecar.open(_resolve_panel_sidecar(flash_root, "h1", sc_suffix), h1_in, h1_in / "read-table/spectra", h1_in / "read-table/packed", donor_readout=True, flash_analog=True)
            if use_rag
            else None
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        h1_c1 = _load_c1("h1_c1_scores.parquet") if use_rag else None
        t_h10 = time.monotonic()
        h1_sc = score_specuni_panel(
            model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=1, library_sidecar=h1_lib, c1_store=h1_c1,
            c1_gate_exact_eligible=eff_c1_gate,
            use_tta=args.tta, denoise_mode=denoise_mode,
        )
        h1_wall_s = time.monotonic() - t_h10
        h1_b1_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
        h1_sc.write_parquet(out_dir / "h1_k128.parquet")
        results["h1_k128"] = {
            "norag": round(mrr25_denom(h1_sc, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
            "head1_fwd": round(mrr25_denom(h1_sc, "bag_id", "is_true", "specuni_ll_fwd", h1_lbl_b.height), 5),
            "rag": round(mrr25_denom(h1_sc, "bag_id", "is_true", "specuni_rag", h1_lbl_b.height), 5) if "specuni_rag" in h1_sc.columns else None,
            "tta_norag": round(mrr25_denom(h1_sc, "bag_id", "is_true", "specuni_tta_score", h1_lbl_b.height), 5) if "specuni_tta_score" in h1_sc.columns else None,
            "tta_rag": round(mrr25_denom(h1_sc, "bag_id", "is_true", "specuni_tta_rag", h1_lbl_b.height), 5) if "specuni_tta_rag" in h1_sc.columns else None,
        }

        # 4. W1 (2,736 strict + 1,713 disjoint + enveda-np-examples)
        if args.mode == "full":
            w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
            w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
            w1_b = pl.read_parquet(w1_in / "bags.parquet")
            w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
            w1_lib = (
                LibrarySidecar.open(_resolve_panel_sidecar(flash_root, "w1", sc_suffix), w1_in, w1_pk / "spectra", w1_pk / "packed", donor_readout=True, flash_analog=True)
                if use_rag
                else None
            )
            w1_c1 = _load_c1("w1_c1_scores.parquet") if use_rag else None
            w1_sc = score_specuni_panel(
                model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
                device, id_col="bag_id", batch_queries=args.batch_queries, library_sidecar=w1_lib, c1_store=w1_c1,
                c1_gate_exact_eligible=eff_c1_gate,
                use_tta=args.tta, denoise_mode=denoise_mode,
            )
            w1_sc.write_parquet(out_dir / "w1.parquet")

            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.w1_autopsy.inputs import load
            from scripts.w1_autopsy.report import rank

            pack = load(ROOT / "data", include_v3=True)
            truth_in_ca_bags: set[int] = set()
            if args.c1_cache_dir is not None and (Path(args.c1_cache_dir) / "w1_c1_scores.parquet").is_file():
                w1_c1_df = pl.read_parquet(Path(args.c1_cache_dir) / "w1_c1_scores.parquet")
                strict_q = pack.queries.filter("guarded")
                truth_in_ca_bags = set(
                    w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
                    .select("bag_id")
                    .unique()["bag_id"]
                    .to_list()
                )
            for col in [c for c in ("specuni_score", "specuni_ll_fwd", "specuni_rag", "specuni_tta_score", "specuni_tta_rag") if c in w1_sc.columns]:
                agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
                df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
                per = rank(pack.queries, df, ("_sc",))
                strict = per.filter("guarded")
                disj = strict.filter(~pl.col("any_candidate_identity_donor"))
                np_sub = strict.filter(pl.col("pool") == "np")
                e180_sub = strict.filter(pl.col("pool") == "e180")
                c1_sub = strict.filter(pl.col("cls") == "C1")
                c2_sub = strict.filter(pl.col("cls") == "C2")
                c3_sub = strict.filter(pl.col("cls") == "C3")
                row_m = {
                    "strict_2736": round(float(strict["_sc"].mean()), 5),
                    "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
                    "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                    "C1_175": round(float(c1_sub["_sc"].mean()), 5) if c1_sub.height else None,
                    "C1_top1": round(float((c1_sub["_sc"] == 1.0).mean()), 5) if c1_sub.height else None,
                    "C2_1420": round(float(c2_sub["_sc"].mean()), 5) if c2_sub.height else None,
                    "C3_1141": round(float(c3_sub["_sc"].mean()), 5) if c3_sub.height else None,
                    "e180": round(float(e180_sub["_sc"].mean()), 5) if e180_sub.height else None,
                    "w1_pool_np": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
                }
                if truth_in_ca_bags:
                    tca = strict.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags)))
                    row_m["truth_IN_ca"] = round(float(tca["_sc"].mean()), 5)
                    row_m["truth_IN_ca_top1"] = round(float((tca["_sc"] == 1.0).mean()), 5)
                results[f"w1_{col}"] = row_m

            # 5. Export v8-unify parquets if requested (stock + optional tta subdir)
            if args.export_dir is not None:
                exp = Path(args.export_dir)
                exp.mkdir(parents=True, exist_ok=True)

                def _export_one(df: pl.DataFrame, path: Path, has_rag: bool, *, tta_cols: bool = False) -> None:
                    sc_c = "specuni_tta_score" if tta_cols else "specuni_score"
                    fw_c = "specuni_tta_ll_fwd" if tta_cols else "specuni_ll_fwd"
                    pa_c = "specuni_tta_p_absent" if tta_cols else "specuni_p_absent"
                    rg_c = "specuni_tta_rag" if tta_cols else "specuni_rag"
                    aggs = [
                        pl.col(sc_c).max().alias("specuni_v2_norag"),
                        pl.col(fw_c).max().alias("specuni_v2_fwd"),
                        pl.col(pa_c).first().alias("specuni_v2_p_absent"),
                    ]
                    if has_rag and rg_c in df.columns:
                        aggs.append(pl.col(rg_c).max().alias("specuni_v2_rag"))
                    df.group_by(["qid", "ik14"]).agg(aggs).write_parquet(path)

                _export_one(w1_sc, exp / "w1.parquet", use_rag, tta_cols=False)
                _export_one(h1_sc, exp / "h1.parquet", use_rag, tta_cols=False)
                _export_one(np_sc, exp / "np500.parquet", use_rag, tta_cols=False)
                _export_one(sg["right_df"], exp / "sg_right.parquet", False, tta_cols=False)
                _export_one(sg["perm_df"], exp / "sg_perm.parquet", False, tta_cols=False)
                results["v8_export_dir"] = str(exp)

                if args.tta:
                    exp_tta = exp.parent / f"{exp.name}_tta"
                    exp_tta.mkdir(parents=True, exist_ok=True)
                    _export_one(w1_sc, exp_tta / "w1.parquet", use_rag, tta_cols=True)
                    _export_one(h1_sc, exp_tta / "h1.parquet", use_rag, tta_cols=True)
                    _export_one(np_sc, exp_tta / "np500.parquet", use_rag, tta_cols=True)
                    _export_one(sg["right_df"], exp_tta / "sg_right.parquet", False, tta_cols=True)
                    _export_one(sg["perm_df"], exp_tta / "sg_perm.parquet", False, tta_cols=True)
                    results["v8_export_tta_dir"] = str(exp_tta)

        if device.type == "cuda":
            # Conservative 5090 -> 2xT4 FP16 throughput scaling: ~6.0x single-T4 / 2 GPUs = 3.0x wall
            proj_2xt4_400q_min = (results["np500_k128"]["ms_per_query_5090"] / 1000.0) * 400.0 * 3.0 / 60.0
            h1_ms_per_q = 1000.0 * h1_wall_s / max(1, h1_lbl_b.height)
            results["serving_cost_fp16"] = {
                "h1_b1_k128_s12_peak_vram_gib": round(h1_b1_peak_gib, 3),
                "np500_k128_ms_per_q_5090": results["np500_k128"]["ms_per_query_5090"],
                "h1_k128_b1_ms_per_q_5090": round(h1_ms_per_q, 1),
                "proj_kaggle_2xt4_400q_min": round(proj_2xt4_400q_min, 2),
                "proj_kaggle_2xt4_400q_h1_heavy_min": round((h1_ms_per_q / 1000.0) * 400.0 * 3.0 / 60.0, 2),
            }

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / "eval_report.json").write_text(json.dumps(results, indent=2) + "\n")
    print("EVAL REPORT:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
