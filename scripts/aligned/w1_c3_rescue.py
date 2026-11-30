"""Ceiling Rewrite #1 Falsifier: `analog_v4_24k` C3 Rescue, Blind Top-K Formula Allocation & Net Issued Delta on W1.

Measures on W1 strict (`n = 2,736`, `error_budget_w1.parquet`):
  1. All 642 W1 coverage misses (`531` parent-absent = `0.19408` MRR, `111` K128-pruned = `0.04057` MRR)
  2. Matched 250-query present-truth displacement control (stratified across `e180/pub/np` & `C1/C2/C3`)

Runs at resident-bf16 Q32 (`grouped_cross=True`, `T=1.00`, single CUDA graph) comparing equal-512-draw arms with ZERO
truth-formula leakage:
  - `blind_top1` (`slices 0..7`): 512 draws on top-1 blind K128 formula (`full_analog_mixed` max score)
  - `blind_top3` (`slices 0..4 + 8..10`): 512 draws allocated 320 / 128 / 64 across top-3 blind K128 formulas
  - `oracle_top1`: 512 draws on observed truth formula (only decodes the ~56 misses where `blind_top1 != truth_formula`)

Stages:
  --stage decode  : GPU resident-bf16 Q32 generation (also supports `--selftest` on CPU)
  --stage prep    : CPU (`cpujob --threads 4`) RDKit `metric_key` canonicalization, reach tables & rescore store
  --stage rescore : GPU `analog_v4_24k` (`slot_kind=0` `clean_lib`) canonical rescoring on exact W1 footing
  --stage eval    : CPU exact net issued W1 MRR delta (rescue on 642 misses minus C1/C2/present displacement)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates, ListReader, _cuda, plan, write_candidates  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_INDEX, ELEMENTS, hill, metric_key  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from casmi.e2s.evaluate import SPLIT_QUERIES  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from scripts.aligned.build_synth_v4_clean import DEFAULT_CKPT as DEFAULT_TEACHER_CKPT  # noqa: E402
from scripts.aligned.c3_portfolio_decode import (  # noqa: E402
    _cast_decoder_bf16,
    _fill_hybrid_context_chunk,
    _simulate_db_seed_bank,
)
from scripts.aligned.stage1_guided_decode import CHUNK, ENCODE, _load_analog_list  # noqa: E402

DEFAULT_RUN = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v4_24k"
DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_EB_W1 = ROOT / "data/tmp/lead_ideas_20261126/error_budget_w1.parquet"
DEFAULT_FR_W1 = ROOT / "data/tmp/lead_ideas_20261126/frontier_w1_rows.parquet"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/w1_c3_rescue_v4_24k"

# 11 x 64 = 704 draws per query:
#   blind_top1 = slices 0..7 (8 x 64 = 512 draws, all on blind Formula #1)
#   blind_top3 = slices 0..4 + 8..10 (8 x 64 = 512 draws: 320 F#1 + 128 F#2 + 64 F#3)
SLICE_SPEC: tuple[tuple[str, int, str], ...] = (
    ("f1_lib_a", 0, "lib"),
    ("f1_lib_b", 0, "lib"),
    ("f1_db1", 0, "db1"),
    ("f1_db2", 0, "db2"),
    ("f1_dball4", 0, "db_all4"),
    ("f1_lib_c", 0, "lib"),
    ("f1_db3", 0, "db3"),
    ("f1_db4", 0, "db4"),
    ("f2_lib", 1, "lib"),
    ("f2_db1", 1, "db1"),
    ("f3_db1", 2, "db1"),
)
TOP1_SLICES = (0, 1, 2, 3, 4, 5, 6, 7)
TOP3_SLICES = (0, 1, 2, 3, 4, 8, 9, 10)
ORACLE_SLICE_KINDS = ("lib", "lib", "lib", "db1", "db2", "db3", "db4", "db_all4")


def _select_w1_cohort(eb_path: Path, fr_path: Path, n_ctrl: int = 250, seed: int = 0) -> tuple[pl.DataFrame, dict]:
    """Select all 642 W1 strict coverage misses + `n_ctrl` stratified present-truth displacement controls,
    and extract strictly blind top-3 formulas + top-4 DB seeds per formula from `frontier_w1_rows.parquet`."""
    eb = pl.read_parquet(eb_path)
    pa = eb.filter(pl.col("full_loss_parent_absent") > 0).with_columns(cohort=pl.lit("parent_absent"))
    pr = eb.filter((pl.col("full_loss_parent_absent") == 0) & (pl.col("full_loss_pruned") > 0)).with_columns(
        cohort=pl.lit("k128_pruned")
    )
    pres = eb.filter((pl.col("full_loss_parent_absent") == 0) & (pl.col("full_loss_pruned") == 0))
    # Stratified deterministic sample across (pool, cls) for displacement control
    rng = np.random.default_rng(seed)
    pres_qids = pres["qid"].to_numpy()
    strata = (pres["pool"].cast(pl.String) + "/" + pres["cls"].cast(pl.String)).to_numpy()
    ctrl_idx = []
    for st_val in np.unique(strata):
        m = np.flatnonzero(strata == st_val)
        take = max(1, int(round(n_ctrl * len(m) / len(pres_qids))))
        take = min(take, len(m))
        ctrl_idx.append(rng.choice(m, size=take, replace=False))
    ctrl_sel = np.sort(np.concatenate(ctrl_idx))
    if len(ctrl_sel) > n_ctrl:
        ctrl_sel = np.sort(rng.choice(ctrl_sel, size=n_ctrl, replace=False))
    ctrl = pres[ctrl_sel.tolist()].with_columns(cohort=pl.lit("present_ctrl"))

    cols = ["qid", "cohort", "pool", "cls", "family", "truth_key", "truth_formula", "truth_smiles", "mass", "full_analog_mixed", "writer_analog_mixed"]
    cohort_df = pl.concat([pa.select(cols), pr.select(cols), ctrl.select(cols)]).sort("qid")
    qset = set(cohort_df["qid"].to_list())

    # Blind formula ranking strictly from archived K128 slate (`full_analog_mixed`, zero `is_true` peeking!)
    fr = (
        pl.read_parquet(fr_path, columns=["qid", "ik14", "formula", "full_analog_mixed", "p_absent"])
        .filter(pl.col("qid").is_in(list(qset)) & pl.col("formula").is_not_null())
    )
    f_rank = (
        fr.group_by("qid", "formula")
        .agg(max_sc=pl.col("full_analog_mixed").max())
        .sort(["qid", "max_sc", "formula"], descending=[False, True, False], nulls_last=True)
    )
    top3_f: dict[int, list[str]] = {}
    for qid, fm in f_rank.select("qid", "formula").iter_rows():
        lst = top3_f.setdefault(int(qid), [])
        if len(lst) < 3:
            lst.append(str(fm))

    # Top-4 DB seeds per (qid, formula) ranked strictly blindly by `full_analog_mixed`
    seed_rank = (
        fr.filter(pl.col("full_analog_mixed").is_not_null())
        .sort(["qid", "formula", "full_analog_mixed", "ik14"], descending=[False, False, True, False], nulls_last=True)
        .group_by("qid", "formula", maintain_order=True)
        .head(4)
    )
    seeds_by_qf: dict[tuple[int, str], list[str]] = {}
    for qid, fm, ik in seed_rank.select("qid", "formula", "ik14").iter_rows():
        seeds_by_qf.setdefault((int(qid), str(fm)), []).append(str(ik))

    p_abs_map = dict(fr.group_by("qid").agg(p_absent=pl.col("p_absent").first()).iter_rows())
    cohort_df = cohort_df.with_columns(
        p_absent=pl.Series([float(p_abs_map.get(int(q), 0.5)) for q in cohort_df["qid"].to_list()], dtype=pl.Float64),
        blind_f1=pl.Series([top3_f.get(int(q), [""])[0] if top3_f.get(int(q)) else "" for q in cohort_df["qid"].to_list()]),
        blind_f2=pl.Series([top3_f[int(q)][1] if len(top3_f.get(int(q), [])) > 1 else "" for q in cohort_df["qid"].to_list()]),
        blind_f3=pl.Series([top3_f[int(q)][2] if len(top3_f.get(int(q), [])) > 2 else "" for q in cohort_df["qid"].to_list()]),
    )
    return cohort_df, {"top3_f": top3_f, "seeds_by_qf": seeds_by_qf}


def _decode_slices(
    model,
    vocab,
    pack: WriterPack,
    qids: np.ndarray,
    spectra: list[np.ndarray],
    an_store: AnalogStore,
    an_list: list[tuple[np.ndarray, np.ndarray]],
    slice_formulas: list[np.ndarray],  # per slice: (N, E) int16 formula counts
    slice_kinds: list[str],
    slice_db_ids: list[list[list[int]]],  # per slice: list[N] of list[<=4] db_bank ids
    db_bank: dict[str, np.ndarray],
    cand_store: Candidates,
    draws_per_slice: int,
    q_batch: int,
    tag: str,
    *,
    slice_indices: tuple[int, ...] | None = None,
    strict_smiles: bool | str = False,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    device = next(model.parameters()).device
    dtype = inference_autocast_dtype(device, fp32=False)
    n = len(qids)
    slices = tuple(range(len(slice_kinds))) if slice_indices is None else slice_indices
    n_slices = len(slices)
    total_draws = n_slices * draws_per_slice
    L = model.config.max_len
    fields = evidence_fields(model.config)
    peaks_start = 1 + model.config.spectra

    ids_out = np.empty((n, total_draws, L), dtype=np.uint8)
    sc_out = np.empty((n, total_draws), dtype=np.float32)
    done_out = np.empty((n, total_draws), dtype=bool)

    t0 = time.monotonic()
    gws: GuidedDecodeWorkspace | None = None
    timings: dict[str, float] = {}
    # Cache hypothesis_rows per distinct formula matrix id so slices sharing F#1 reuse peak annotation!
    hyp_cache: dict[bytes, list[tuple[int, int, dict[str, np.ndarray]]]] = {}

    for index, sid in enumerate(slices):
        ts = time.monotonic()
        f_mat = slice_formulas[sid]
        fkey = f_mat.tobytes()
        if fkey not in hyp_cache:
            chunks = []
            for a in range(0, n, ENCODE):
                z = min(a + ENCODE, n)
                chunks.append((a, z, hypothesis_rows(pack, model.config, spectra[a:z], f_mat[a:z])))
            hyp_cache[fkey] = chunks
        chunks = hyp_cache[fkey]
        counts = torch.as_tensor(f_mat, device=device)
        heavy = model.heavy(counts)
        use_grammar = strict_smiles not in (False, "none", None)
        hydrogens = counts[:, ELEMENT_INDEX["H"]] if use_grammar else None

        mem_c_all, msk_c_all, cm_all, cmk_all = [], [], [], []
        for a, z, rows in chunks:
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
            ctx_np = _fill_hybrid_context_chunk(
                rows, model.config, f_mat[a:z], slice_kinds[sid], an_store, an_list[a:z], pack,
                slice_db_ids[sid][a:z], db_bank, cand_store,
            )
            c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
            c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
            c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
            p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
            c_present = (c_tok != model.config.pad).any(-1)
            with cuda_autocast(device, dtype):
                mc, mkc = model.encode(counts[a:z], **ev_t, p_analog=p_an, c_present=c_present)
                cm, cmk = model.encode_context(counts[a:z], mc[:, peaks_start:], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"])
            mem_c_all.append(mc.clone())
            msk_c_all.append(mkc.clone())
            cm_all.append(cm.clone())
            cmk_all.append(cmk.clone())
        mem_cond = torch.cat(mem_c_all, 0)
        mask_cond = torch.cat(msk_c_all, 0)
        ctx_mem = torch.cat(cm_all, 0)
        ctx_mask = torch.cat(cmk_all, 0)

        if gws is not None:
            gws.rng.manual_seed(sid * 10007 + 13)

        dst = slice(index * draws_per_slice, (index + 1) * draws_per_slice)
        for a in range(0, n, q_batch):
            z = min(a + q_batch, n)
            bs = z - a
            idx = torch.arange(a, z, device=device)
            if bs < q_batch:
                idx = torch.cat([idx, torch.full((q_batch - bs,), z - 1, device=device, dtype=torch.long)], 0)
            mc_b, mkc_b, cm_b, cmk_b, hv_b = mem_cond[idx], mask_cond[idx], ctx_mem[idx], ctx_mask[idx], heavy[idx]
            if gws is None:
                gws = GuidedDecodeWorkspace(
                    model, vocab, mc_b, mkc_b, None, None, model.token_atoms,
                    width=draws_per_slice, length=L, guidance=0.0, temperature=temperature, graph_chunk=CHUNK,
                    ctx_mem=cm_b, ctx_mask=cmk_b, use_prior=False,
                    compact_cross=(q_batch > 1), grouped_cross=(q_batch > 1),
                    strict_smiles=strict_smiles,
                )
                gws.rng.manual_seed(sid * 10007 + 13)
            else:
                gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)
            ids_b, sc_b, _, dn_b = gws.sample_rounds(
                hv_b, 1, hydrogens=hydrogens[idx] if use_grammar else None,
            )
            ids_out[a:z, dst] = ids_b[:bs].numpy()
            sc_out[a:z, dst] = sc_b[:bs].numpy()
            done_out[a:z, dst] = dn_b[:bs].numpy()
        dt_s = time.monotonic() - ts
        timings[f"s{sid}_{slice_kinds[sid]}"] = dt_s
        print(f"[{tag} s{sid:02d}/{n_slices} {slice_kinds[sid]:7s}] n={n} x {draws_per_slice} in {dt_s:.1f}s (complete={done_out[:, dst].mean():.4f})", flush=True)

    if gws is not None:
        gws.close()
    return ids_out, sc_out, done_out, {"seconds": time.monotonic() - t0, "slices": timings}


def _norm_hill(f_str: str) -> str:
    if not f_str:
        return ""
    cnt = formula_counts([f_str])[0]
    return hill(dict(zip(ELEMENTS, map(int, cnt.tolist()), strict=True)))


def _apply_formula_routing(
    cohort_df: pl.DataFrame,
    top3_f: dict[int, list[str]],
    routing_path: Path,
    mode: str,
) -> tuple[pl.DataFrame, dict[int, list[str]]]:
    """Override blind top-3 formulas using zero-leak `FormulaHead` routing (`w1_misses_formula_routing.parquet`)."""
    rdf = pl.read_parquet(routing_path)
    out_top3 = {k: list(v) for k, v in top3_f.items()}
    for row in rdf.iter_rows(named=True):
        q = int(row["qid"])
        kf = [x for x in (row["k128_f1"], row["k128_f2"], row["k128_f3"]) if x]
        ff = [x for x in (row["fh_f1"], row["fh_f2"], row["fh_f3"]) if x]
        if mode == "k128_plus_fh_slot3":
            picked = list(kf[:2])
            for cand in ff:
                if cand not in picked:
                    picked.append(cand)
                    break
            for cand in kf[2:] + ff:
                if len(picked) >= 3:
                    break
                if cand not in picked:
                    picked.append(cand)
        elif mode == "fused_logp":
            picked = [x for x in (row["fused_logp_f1"], row["fused_logp_f2"], row["fused_logp_f3"]) if x]
        elif mode == "fused_rrf":
            picked = [x for x in (row["fused_rrf_f1"], row["fused_rrf_f2"], row["fused_rrf_f3"]) if x]
        elif mode == "fh_only":
            picked = ff[:3]
        else:
            raise ValueError(f"unknown routing mode {mode}")
        if picked:
            out_top3[q] = picked[:3]
    qlist = cohort_df["qid"].to_list()
    cohort_df = cohort_df.with_columns(
        blind_f1=pl.Series([out_top3.get(int(q), [""])[0] if out_top3.get(int(q)) else "" for q in qlist]),
        blind_f2=pl.Series([out_top3[int(q)][1] if len(out_top3.get(int(q), [])) > 1 else "" for q in qlist]),
        blind_f3=pl.Series([out_top3[int(q)][2] if len(out_top3.get(int(q), [])) > 2 else "" for q in qlist]),
    )
    return cohort_df, out_top3


def stage_decode(args: argparse.Namespace) -> None:
    top3_only = getattr(args, "top3_only", False)
    if top3_only and not args.blind_only:
        raise ValueError("--top3-only requires --blind-only")
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    cand_store = Candidates(CANDS["w1_all"])
    cohort_df, blind_info = _select_w1_cohort(args.eb_w1, args.fr_w1, n_ctrl=args.n_ctrl, seed=0)
    top3_f = blind_info["top3_f"]
    seeds_by_qf = blind_info["seeds_by_qf"]
    # Also index seeds_by_qf under neutral Hill string so neutral FormulaHead formulas find charged K128 DB seeds!
    for (q, fm), iks in list(seeds_by_qf.items()):
        nf = _norm_hill(fm)
        if nf and (q, nf) not in seeds_by_qf:
            seeds_by_qf[(q, nf)] = iks
    if args.formula_routing is not None and args.routing_mode != "k128":
        cohort_df, top3_f = _apply_formula_routing(cohort_df, top3_f, args.formula_routing, args.routing_mode)
        print(f"[routing] applied {args.routing_mode} from {args.formula_routing}", flush=True)

    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_sp = {int(m): np.asarray(rows, np.int64)[:9] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}

    if args.selftest:
        cohort_df = cohort_df.head(8)

    qids = cohort_df["qid"].to_numpy().astype(np.int64)
    spectra = [by_mol_sp[int(mol_id_map[int(q)])] for q in qids.tolist()]
    pack_qids = np.array([by_mol_pq[int(mol_id_map[int(q)])] for q in qids.tolist()], dtype=np.int64)
    an_list = _load_analog_list(args.analog_store, "eval", "mixed", pack_qids)
    assert an_list is not None

    # Build per-slice formula strings + DB seed ik14 lists (strictly blind!)
    n = len(qids)
    uniq_iks_set: set[str] = set()
    slice_f_strs: list[list[str]] = []
    slice_kinds: list[str] = []
    slice_seed_iks: list[list[list[str]]] = []

    for _, f_rank_idx, skind in SLICE_SPEC:
        f_list: list[str] = []
        s_list: list[list[str]] = []
        for q in qids.tolist():
            fs = top3_f.get(int(q), [])
            if not fs:
                # Strictly blind: never peek at truth_formula if K128 has 0 rows; emit dummy minimal formula (scores 0)
                f_list.append("CH4")
                s_list.append([])
                continue
            use_idx = min(f_rank_idx, len(fs) - 1)
            f_str = fs[use_idx]
            f_list.append(f_str)
            iks = seeds_by_qf.get((int(q), f_str), [])[:4]
            s_list.append(iks)
            uniq_iks_set.update(iks)
        slice_f_strs.append(f_list)
        slice_kinds.append(skind)
        slice_seed_iks.append(s_list)

    # Oracle extra cohort: only misses where neutral(blind_f1) != neutral(truth_formula) (for exact oracle upper bound!)
    oracle_idx = np.empty(0, dtype=np.int64)
    if not args.blind_only:
        bf1_norm = [_norm_hill(str(s)) for s in cohort_df["blind_f1"].to_list()]
        tf_norm = [_norm_hill(str(s)) for s in cohort_df["truth_formula"].to_list()]
        oracle_mask = (cohort_df["cohort"].to_numpy() != "present_ctrl") & np.array(
            [a != b for a, b in zip(bf1_norm, tf_norm, strict=True)], dtype=bool
        )
        oracle_idx = np.flatnonzero(oracle_mask)
    oracle_seed_iks: list[list[str]] = []
    for qi in oracle_idx.tolist():
        q = int(qids[qi])
        tf = str(cohort_df["truth_formula"][qi])
        iks = seeds_by_qf.get((q, tf), [])[:4]
        oracle_seed_iks.append(iks)
        uniq_iks_set.update(iks)

    uniq_iks = sorted(uniq_iks_set)
    ik_to_id = {ik: i for i, ik in enumerate(uniq_iks)}
    # Collect formula counts for all unique DB seeds (w1_all has cand_store.formula!)
    slice_formulas = [formula_counts(fl) for fl in slice_f_strs]
    slice_db_ids = [[[ik_to_id[ik] for ik in iks] for iks in s_list] for s_list in slice_seed_iks]

    if args.selftest:
        from casmi.aligned.writer import WriterConfig
        db_bank = _simulate_db_seed_bank(uniq_iks, {}, cand_store, args.teacher_ckpt, torch.device("cpu"))
        cfg = WriterConfig(vocab=len(pack.vocab.tokens), pad=pack.vocab.pad, adducts=len(pack.adduct_deltas),
                           sources=2, lossless=True, context=4, context_v2=True)
        for sid in (0, 2, 8, 10):
            rows = hypothesis_rows(pack, cfg, spectra, slice_formulas[sid])
            ctx = _fill_hybrid_context_chunk(rows, cfg, slice_formulas[sid], slice_kinds[sid],
                                             an_store, an_list, pack, slice_db_ids[sid], db_bank, cand_store)
            assert not np.isnan(ctx["c_feat"]).any() and not np.isnan(ctx["p_analog"]).any()
            print(f"[selftest] s{sid:02d}:{SLICE_SPEC[sid][0]:9s} active={(ctx['c_tok']!=cfg.pad).any(-1).sum(-1).tolist()} fd={ctx['c_feat'][:,0,2].mean():.3f} kind={ctx['c_feat'][:,0,5].mean():.1f}")
        print(f"[selftest] PASS (cohort={n}, oracle_extra={len(oracle_idx)}, uniq_seeds={len(uniq_iks)})")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    from casmi.cuda_graph import use_expandable_segments
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    with usage.Scope() as scope, torch.inference_mode():
        t0 = time.monotonic()
        db_bank = _simulate_db_seed_bank(uniq_iks, {}, cand_store, args.teacher_ckpt, torch.device("cuda"))
        model, state, device = _cuda(args.run)
        dtype = inference_autocast_dtype(device, fp32=False)
        if dtype is not None:
            _cast_decoder_bf16(model, dtype)

        ids_all, sc_all, dn_all, rep_main = _decode_slices(
            model, pack.vocab, pack, qids, spectra, an_store, an_list,
            slice_formulas, slice_kinds, slice_db_ids, db_bank, cand_store,
            args.draws_per_slice, args.q_batch, "w1_blind",
            slice_indices=TOP3_SLICES if top3_only else None,
        )
        # Also decode oracle_extra (only the ~56 misses where blind_f1 != truth_formula)
        rep_oracle = None
        if len(oracle_idx) > 0:
            o_qids = qids[oracle_idx]
            o_sp = [spectra[i] for i in oracle_idx.tolist()]
            o_an = [an_list[i] for i in oracle_idx.tolist()]
            o_f = formula_counts([str(cohort_df["truth_formula"][i]) for i in oracle_idx.tolist()])
            o_db_ids = [[ik_to_id[ik] for ik in iks] for iks in oracle_seed_iks]
            o_ids, o_sc, o_dn, rep_oracle = _decode_slices(
                model, pack.vocab, pack, o_qids, o_sp, an_store, o_an,
                [o_f] * len(ORACLE_SLICE_KINDS), list(ORACLE_SLICE_KINDS), [o_db_ids] * len(ORACLE_SLICE_KINDS),
                db_bank, cand_store, args.draws_per_slice, min(args.q_batch, max(2, len(oracle_idx))), "w1_oracle_extra",
            )
            np.savez(args.out / "w1_oracle_extra.npz", qids=o_qids, ids=o_ids, score_cond=o_sc, done=o_dn)

        cohort_df.write_parquet(args.out / "w1_rescue_meta.parquet")
        np.savez(
            args.out / "w1_rescue_draws.npz",
            qids=qids,
            ids=ids_all,
            score_cond=sc_all,
            done=dn_all,
            draws_per_slice=np.int32(args.draws_per_slice),
            slice_formula_strs=np.array(slice_f_strs, dtype=object),
        )
        summary = {
            "run": str(args.run),
            "step": int(state["step"]),
            "queries": n,
            "oracle_extra_queries": len(oracle_idx),
            "unique_db_seeds": len(uniq_iks),
            "draws_per_slice": args.draws_per_slice,
            "q_batch": args.q_batch,
            "main": rep_main,
            "oracle_extra": rep_oracle,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "total_seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        (args.out / "decode_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({k: summary[k] for k in ("queries", "oracle_extra_queries", "unique_db_seeds", "gpu_peak_gb", "total_seconds")}, indent=1), flush=True)


_PREP_VOCAB = None


def _init_prep(tokens):
    from rdkit import RDLogger

    from casmi.denovo.tokens import Vocab
    global _PREP_VOCAB
    RDLogger.DisableLog("rdApp.*")
    _PREP_VOCAB = Vocab(tuple(tokens))


def _parse_token_chunk(rows_u8: np.ndarray) -> list[tuple[str, str] | None]:
    """Fast Stage A: decode unique token rows -> `(stereo_free_canon_smiles, formula)` or `None`."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    vocab = _PREP_VOCAB
    out: list[tuple[str, str] | None] = []
    for i in range(rows_u8.shape[0]):
        smi = vocab.decode(rows_u8[i])
        if not smi:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        Chem.RemoveStereochemistry(mol)
        csmi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        fm = rdMolDescriptors.CalcMolFormula(mol)
        out.append((csmi, fm))
    return out


def _metric_key_chunk(csmis: list[str]) -> list[str | None]:
    """Stage B: compute competition `metric_key` ONCE per unique stereo-free canonical SMILES."""
    out: list[str | None] = []
    for csmi in csmis:
        mk = metric_key(csmi)
        out.append(mk[:14] if mk else None)
    return out


def _assemble_arm(
    aq: np.ndarray,
    atk: list[str],
    auid: np.ndarray,
    asc: np.ndarray,
    resolved: list[tuple[str, str, str] | None],
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, str, str, str, float, int]]]:
    """Assemble per-query reach & top-48 rows from pre-resolved global `uid -> (ik14, csmi, fm)` table."""
    reach_rows: list[tuple[int, int, int, int]] = []
    cand_rows: list[tuple[int, str, str, str, float, int]] = []
    n_draws = auid.shape[1]
    for qi in range(len(aq)):
        q = int(aq[qi])
        tk = str(atk[qi])[:14]
        by_ik: dict[str, tuple[float, str, str, int]] = {}
        n_valid = 0
        row_u = auid[qi]
        row_s = asc[qi]
        for d in range(n_draws):
            res = resolved[int(row_u[d])]
            if res is None:
                continue
            n_valid += 1
            ik14, csmi, fm = res
            sc = float(row_s[d])
            prev = by_ik.get(ik14)
            if prev is None:
                by_ik[ik14] = (sc, csmi, fm, 1)
            else:
                by_ik[ik14] = (max(prev[0], sc), prev[1], prev[2], prev[3] + 1)

        ranked = sorted(by_ik.items(), key=lambda kv: -kv[1][0])
        rank_t = 0
        for r_i, (ik14, _) in enumerate(ranked, 1):
            if ik14 == tk:
                rank_t = r_i
                break
        reach_rows.append((q, rank_t, n_valid, len(ranked)))
        for ik14, (sc, csmi, fm, cnt) in ranked[:48]:
            cand_rows.append((q, ik14, csmi, fm, sc, cnt))
    return reach_rows, cand_rows


def _resolve_unique_draws(
    ids_list: list[np.ndarray],
    tokens: tuple[str, ...],
    workers: int,
) -> tuple[list[np.ndarray], list[tuple[str, str, str] | None], dict]:
    """Globally deduplicate token rows -> stereo-free `csmi` -> `metric_key` ONCE across all slices/arms."""
    t0 = time.monotonic()
    shapes = [a.shape[:-1] for a in ids_list]
    seq_len = ids_list[0].shape[-1]
    flat = np.concatenate([a.reshape(-1, seq_len) for a in ids_list], axis=0)
    row_bytes = np.ascontiguousarray(flat).view(np.dtype((np.void, seq_len * flat.dtype.itemsize))).ravel()
    _, uniq_idx, inv = np.unique(row_bytes, return_index=True, return_inverse=True)
    uniq_rows = np.ascontiguousarray(flat[uniq_idx])
    t_dedup = time.monotonic() - t0

    import multiprocessing as mp

    # Stage A: fast parallel parse + stereo-free canonical SMILES + formula (forkserver safe post-CUDA)
    t1 = time.monotonic()
    parse_chunks = [uniq_rows[i : i + 2048] for i in range(0, len(uniq_rows), 2048)]
    parsed: list[tuple[str, str] | None] = []
    if workers <= 1:
        _init_prep(tokens)
        for ch in parse_chunks:
            parsed.extend(_parse_token_chunk(ch))
    else:
        with ProcessPoolExecutor(
            workers, mp_context=mp.get_context("forkserver"), initializer=_init_prep, initargs=(tokens,)
        ) as ex:
            for out in ex.map(_parse_token_chunk, parse_chunks):
                parsed.extend(out)
    t_parse = time.monotonic() - t1

    # Stage B: deduplicate unique stereo-free `csmi` -> dynamic chunked `metric_key` ONCE
    t2 = time.monotonic()
    uniq_csmis: list[str] = []
    csmi_to_id: dict[str, int] = {}
    uid_to_cid = np.full(len(parsed), -1, dtype=np.int32)
    for uid, item in enumerate(parsed):
        if item is None:
            continue
        csmi = item[0]
        cid = csmi_to_id.get(csmi)
        if cid is None:
            cid = len(uniq_csmis)
            csmi_to_id[csmi] = cid
            uniq_csmis.append(csmi)
        uid_to_cid[uid] = cid

    mk_chunks = [uniq_csmis[i : i + 128] for i in range(0, len(uniq_csmis), 128)]
    mk_out: list[str | None] = []
    if workers <= 1:
        for ch in mk_chunks:
            mk_out.extend(_metric_key_chunk(ch))
    else:
        with ProcessPoolExecutor(
            workers, mp_context=mp.get_context("forkserver"), initializer=_init_prep, initargs=(tokens,)
        ) as ex:
            for out in ex.map(_metric_key_chunk, mk_chunks, chunksize=1):
                mk_out.extend(out)
    t_mk = time.monotonic() - t2

    resolved: list[tuple[str, str, str] | None] = [None] * len(parsed)
    for uid, item in enumerate(parsed):
        cid = int(uid_to_cid[uid])
        if cid >= 0:
            ik14 = mk_out[cid]
            if ik14:
                resolved[uid] = (ik14, item[0], item[1])

    inv_arrays: list[np.ndarray] = []
    off = 0
    for shp in shapes:
        sz = int(np.prod(shp))
        inv_arrays.append(inv[off : off + sz].reshape(shp))
        off += sz
    stats = {
        "total_draws": int(flat.shape[0]),
        "unique_token_rows": int(len(uniq_rows)),
        "unique_csmi": int(len(uniq_csmis)),
        "dedup_s": t_dedup,
        "parse_s": t_parse,
        "metric_key_s": t_mk,
    }
    return inv_arrays, resolved, stats


def stage_prep(args: argparse.Namespace) -> None:
    pack = WriterPack(args.pack)
    meta = pl.read_parquet(args.out / "w1_rescue_meta.parquet")
    z = np.load(args.out / "w1_rescue_draws.npz", allow_pickle=True)
    dps = int(z["draws_per_slice"])
    qids = z["qids"]
    ids_all = z["ids"]
    sc_all = z["score_cond"]
    tks = meta["truth_key"].to_list()

    if ids_all.shape[1] != dps * len(SLICE_SPEC):
        raise ValueError("the standard prep requires all W1 slices")
    oracle_p = args.out / "w1_oracle_extra.npz"
    oz = np.load(oracle_p) if oracle_p.exists() else None

    def slice_arr(arr, sids):
        return np.concatenate([arr[:, s * dps : (s + 1) * dps] for s in sids], axis=1)

    report: dict = {}
    with usage.Scope() as scope:
        ids_inputs = [ids_all] + ([oz["ids"]] if oz is not None else [])
        inv_list, resolved, dedup_stats = _resolve_unique_draws(ids_inputs, pack.vocab.tokens, args.workers)
        uid_all = inv_list[0]
        print(
            f"[prep/global] draws={dedup_stats['total_draws']:,} -> uniq_rows={dedup_stats['unique_token_rows']:,} "
            f"-> uniq_csmi={dedup_stats['unique_csmi']:,} "
            f"(dedup={dedup_stats['dedup_s']:.1f}s parse={dedup_stats['parse_s']:.1f}s mk={dedup_stats['metric_key_s']:.1f}s)",
            flush=True,
        )
        report["global_dedup"] = dedup_stats

        arms = {
            "blind_top1": (qids, tks, slice_arr(uid_all, TOP1_SLICES), slice_arr(sc_all, TOP1_SLICES)),
            "blind_top3": (qids, tks, slice_arr(uid_all, TOP3_SLICES), slice_arr(sc_all, TOP3_SLICES)),
        }
        if oz is not None:
            o_uid_extra = inv_list[1]
            o_map = {int(q): i for i, q in enumerate(oz["qids"].tolist())}
            o_uid = slice_arr(uid_all, TOP1_SLICES).copy()
            o_sc = slice_arr(sc_all, TOP1_SLICES).copy()
            for qi, q in enumerate(qids.tolist()):
                if int(q) in o_map:
                    oi = o_map[int(q)]
                    o_uid[qi] = o_uid_extra[oi]
                    o_sc[qi] = oz["score_cond"][oi]
            arms["oracle_top1"] = (qids, tks, o_uid, o_sc)

        for arm_name, (aq, atk, auid, asc) in arms.items():
            t0 = time.monotonic()
            r_rows, c_rows = _assemble_arm(aq, atk, auid, asc, resolved)
            rdf = pl.DataFrame(r_rows, schema=["qid", "rank_cond", "valid_draws", "distinct_keys"], orient="row").join(
                meta.select("qid", "cohort", "pool", "cls"), on="qid", how="left"
            )
            cdf = pl.DataFrame(c_rows, schema=["qid", "ik14", "smiles", "formula", "gen_score", "draw_count"], orient="row")
            rdf.write_parquet(args.out / f"{arm_name}_reach.parquet")
            cdf.write_parquet(args.out / f"{arm_name}_top48.parquet")

            # Build rescore Candidates store for blind arms
            if arm_name in ("blind_top1", "blind_top3"):
                store_dir = args.out / "rescore_cands" / arm_name
                written = write_candidates(store_dir, cdf.select("qid", "ik14", "smiles", "formula"),
                                           pack.vocab.tokens, random=0, workers=args.workers, formulas=True)
                (store_dir / "build.json").write_text(json.dumps(written, indent=1) + "\n")

            arm_rep = {}
            for coh in ("parent_absent", "k128_pruned", "present_ctrl"):
                sub = rdf.filter(pl.col("cohort") == coh)
                rc = sub["rank_cond"].to_numpy()
                arm_rep[coh] = {
                    "n": sub.height,
                    "@1": float(((rc > 0) & (rc <= 1)).mean()),
                    "@10": float(((rc > 0) & (rc <= 10)).mean()),
                    "@25": float(((rc > 0) & (rc <= 25)).mean()),
                    "@48": float(((rc > 0) & (rc <= 48)).mean()),
                    "@100": float(((rc > 0) & (rc <= 100)).mean()),
                    "@512": float((rc > 0).mean()),
                    "hits_512": int((rc > 0).sum()),
                    "hits_48": int(((rc > 0) & (rc <= 48)).sum()),
                    "distinct_mean": float(sub["distinct_keys"].mean()),
                    "valid_share": float(sub["valid_draws"].mean() / 512.0),
                }
            pa_c3 = rdf.filter((pl.col("cohort") == "parent_absent") & (pl.col("cls") == "C3"))
            rc3 = pa_c3["rank_cond"].to_numpy()
            arm_rep["parent_absent_C3"] = {
                "n": pa_c3.height,
                "@25": float(((rc3 > 0) & (rc3 <= 25)).mean()),
                "@48": float(((rc3 > 0) & (rc3 <= 48)).mean()),
                "@512": float((rc3 > 0).mean()),
                "hits_512": int((rc3 > 0).sum()),
            }
            arm_rep["seconds"] = time.monotonic() - t0
            report[arm_name] = arm_rep
            print(f"[{arm_name}] parent_absent(531): @25={arm_rep['parent_absent']['@25']:.4f} @48={arm_rep['parent_absent']['@48']:.4f} @512={arm_rep['parent_absent']['@512']:.4f} ({arm_rep['parent_absent']['hits_512']}/531) | pruned(111): @48={arm_rep['k128_pruned']['@48']:.4f} @512={arm_rep['k128_pruned']['@512']:.4f} ({arm_rep['k128_pruned']['hits_512']}/111)", flush=True)
        report["scope"] = scope.report()
        (args.out / "prep_summary.json").write_text(json.dumps(report, indent=1) + "\n")


def stage_rescore(args: argparse.Namespace) -> None:
    """Rescore `blind_top1` & `blind_top3` top-48 canonical proposals with `analog_v4_24k` (`slot_kind=0` `clean_lib`)."""
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    model, state, device = _cuda(args.run)
    pool = torch.cuda.graph_pool_handle()
    reader = ListReader(model, device, lambda: pool, prior=True)

    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_sp = {int(m): np.asarray(rows, np.int64)[:9] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}

    res = {}
    with usage.Scope() as scope, torch.inference_mode():
        for arm in ("blind_top1", "blind_top3"):
            t0 = time.monotonic()
            t = pl.read_parquet(args.out / f"{arm}_top48.parquet").sort("qid", maintain_order=True)
            store = Candidates(args.out / "rescore_cands" / arm)
            cand = store.rows(t["ik14"])
            qid = t["qid"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
            qids_ord = qid[bounds[:-1]]
            spectra = [by_mol_sp[int(mol_id_map[int(q)])] for q in qids_ord.tolist()]
            pack_qids = np.array([by_mol_pq[int(mol_id_map[int(q)])] for q in qids_ord.tolist()], dtype=np.int64)
            an_list = _load_analog_list(args.analog_store, "eval", "mixed", pack_qids)
            scores = reader.read(
                plan(pack, model.config, store, cand, bounds, spectra, store.formula[cand],
                     random=False, analogs=(an_store, an_list, pack)),
                log=lambda m, arm=arm: print(f"[rescore/{arm}] {m}", flush=True),
            )
            t.with_columns(
                writer_canon=pl.Series(scores["writer_canon"]).fill_nan(None),
                writer_prior=pl.Series(scores["writer_prior"]).fill_nan(None),
                writer_pmi=pl.Series(scores["writer_pmi"]).fill_nan(None),
            ).write_parquet(args.out / f"{arm}_canon.parquet")
            res[arm] = {"rows": t.height, "scored": int(np.isfinite(scores["writer_canon"]).sum()), "seconds": time.monotonic() - t0}
    res["step"] = int(state["step"])
    res["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    res["scope"] = scope.report()
    (args.out / "rescore_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


def stage_eval(args: argparse.Namespace) -> None:
    """Compute exact net issued W1 MRR delta (rescue on 642 misses minus extrapolated displacement on 250 present controls)."""
    eb = pl.read_parquet(args.eb_w1)
    fr = pl.read_parquet(args.fr_w1, columns=["qid", "ik14", "key", "is_true", "writer_analog_mixed", "full_analog_mixed", "p_absent"])
    meta = pl.read_parquet(args.out / "w1_rescue_meta.parquet")
    N_W1 = eb.height  # 2,736
    N_PRES = int(((eb["full_loss_parent_absent"] == 0) & (eb["full_loss_pruned"] == 0)).sum())  # 2,094

    # Map existing K128 rows by qid (deduplicated by metric_key[:14] max score)
    fr_m = fr.with_columns(mk14=pl.col("key").str.slice(0, 14))
    by_q_k128: dict[int, dict[str, tuple[bool, float, float]]] = {}
    for qid, mk, it, wsc, fsc in fr_m.select("qid", "mk14", "is_true", "writer_analog_mixed", "full_analog_mixed").iter_rows():
        d = by_q_k128.setdefault(int(qid), {})
        ws = float(wsc) if wsc is not None and np.isfinite(wsc) else -1e9
        fs = float(fsc) if fsc is not None and np.isfinite(fsc) else -1e9
        prev = d.get(str(mk))
        if prev is None:
            d[str(mk)] = (bool(it), ws, fs)
        else:
            d[str(mk)] = (prev[0] or bool(it), max(prev[1], ws), max(prev[2], fs))

    def rr_from_scores(sc_map: dict[str, tuple[bool, float]], truth_mk: str) -> float:
        if truth_mk not in sc_map:
            return 0.0
        st = sc_map[truth_mk][1]
        if st <= -1e8:
            return 0.0
        better = sum(1 for k, (_, s) in sc_map.items() if k != truth_mk and s > st)
        tied = sum(1 for k, (_, s) in sc_map.items() if k != truth_mk and s == st)
        # Expected tie rank
        if better >= 25:
            return 0.0
        ranks_t = [1.0 / (better + 1 + j) for j in range(tied + 1) if better + 1 + j <= 25]
        return float(np.mean(ranks_t)) if ranks_t else 0.0

    out_rep = {"N_W1": N_W1, "N_PRES": N_PRES, "arms": {}}
    for arm in ("blind_top1", "blind_top3"):
        canon = pl.read_parquet(args.out / f"{arm}_canon.parquet")
        gen_by_q: dict[int, list[tuple[str, float]]] = {}
        for qid, ik, wc in canon.filter(pl.col("writer_canon").is_not_null()).select("qid", "ik14", "writer_canon").iter_rows():
            gen_by_q.setdefault(int(qid), []).append((str(ik)[:14], float(wc)))

        # Evaluate exact writer-slate insertion AND margin-gated insertion (only insert if gen_sc > max_k128_w + margin)
        arm_res = {}
        for gate_name, p_thr, w_margin in [
            ("writer_slate_unconditional", 0.0, -1e9),
            ("writer_slate_pabs_0.45", 0.45, -1e9),
            ("writer_slate_margin_0.0", 0.0, 0.0),
            ("writer_slate_pabs_0.45_margin_0", 0.45, 0.0),
        ]:
            sum_pa = sum_pr = sum_ctrl_delta = 0.0
            n_ctrl = n_ctrl_hurt = 0
            pa_rrs, pr_rrs = [], []
            for qid, coh, tk, p_abs in meta.select("qid", "cohort", "truth_key", "p_absent").iter_rows():
                q = int(qid)
                tmk = str(tk)[:14]
                base_d = by_q_k128.get(q, {})
                base_w = {k: (v[0], v[1]) for k, v in base_d.items()}
                base_rr = rr_from_scores(base_w, tmk)

                merged = dict(base_w)
                if float(p_abs) >= p_thr:
                    max_k128 = max((v[1] for v in base_w.values()), default=-1e9)
                    for mk, gsc in gen_by_q.get(q, []):
                        if gsc > max_k128 + w_margin:
                            if mk in merged:
                                merged[mk] = (merged[mk][0], max(merged[mk][1], gsc))
                            else:
                                merged[mk] = (mk == tmk, gsc)
                new_rr = rr_from_scores(merged, tmk)
                delta = new_rr - base_rr
                if coh == "parent_absent":
                    sum_pa += delta
                    pa_rrs.append(new_rr)
                elif coh == "k128_pruned":
                    sum_pr += delta
                    pr_rrs.append(new_rr)
                else:
                    n_ctrl += 1
                    sum_ctrl_delta += delta
                    if delta < -1e-9:
                        n_ctrl_hurt += 1

            # Exact net W1 MRR delta: exact gain on ALL 642 misses + extrapolated displacement across 2,094 present bags
            w1_rescue_pa = sum_pa / N_W1
            w1_rescue_pr = sum_pr / N_W1
            ctrl_mean_delta = sum_ctrl_delta / max(1, n_ctrl)
            w1_disp_est = ctrl_mean_delta * (N_PRES / N_W1)
            net_w1 = w1_rescue_pa + w1_rescue_pr + w1_disp_est
            arm_res[gate_name] = {
                "pa_mean_rr": float(np.mean(pa_rrs)),
                "pr_mean_rr": float(np.mean(pr_rrs)),
                "w1_gain_parent_absent": w1_rescue_pa,
                "w1_gain_k128_pruned": w1_rescue_pr,
                "ctrl_mean_delta": ctrl_mean_delta,
                "ctrl_hurt_frac": n_ctrl_hurt / max(1, n_ctrl),
                "w1_disp_est": w1_disp_est,
                "net_w1_mrr_delta": net_w1,
            }
        # Also compute oracle-verifier upper bound on rescued misses (if independent verifier picks truth among top-48 + K128)
        pa_o = pr_o = 0
        for qid, coh, tk in meta.select("qid", "cohort", "truth_key").iter_rows():
            tmk = str(tk)[:14]
            if any(mk == tmk for mk, _ in gen_by_q.get(int(qid), [])):
                if coh == "parent_absent":
                    pa_o += 1
                elif coh == "k128_pruned":
                    pr_o += 1
        arm_res["oracle_top48_w1_ceiling"] = {
            "pa_hits": pa_o,
            "pr_hits": pr_o,
            "w1_mrr_ceiling": (pa_o + pr_o) / N_W1,
        }
        out_rep["arms"][arm] = arm_res

    (args.out / "eval_summary.json").write_text(json.dumps(out_rep, indent=1) + "\n")
    print(json.dumps(out_rep, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("decode", "prep", "rescore", "eval"), required=True)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--eb-w1", type=Path, default=DEFAULT_EB_W1)
    ap.add_argument("--fr-w1", type=Path, default=DEFAULT_FR_W1)
    ap.add_argument("--formula-routing", type=Path, default=None, help="Optional FormulaHead routing parquet (w1_misses_formula_routing.parquet)")
    ap.add_argument("--routing-mode", choices=("k128", "k128_plus_fh_slot3", "fused_logp", "fused_rrf", "fh_only"), default="k128")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--draws-per-slice", type=int, default=64)
    ap.add_argument("--q-batch", type=int, default=32)
    ap.add_argument("--n-ctrl", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--blind-only", action="store_true")
    ap.add_argument("--top3-only", action="store_true", help="Decode only the eight blind top-3 slices")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    {"decode": stage_decode, "prep": stage_prep, "rescore": stage_rescore, "eval": stage_eval}[args.stage](args)


if __name__ == "__main__":
    main()
