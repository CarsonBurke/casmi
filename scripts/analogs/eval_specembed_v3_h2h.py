"""Unified Head-to-Head Evaluation of `SpecEmbed` (`v2` vs `v3`) on `data/library_open_v2` (406,198 HR keys).

Strictly unsealed panels ONLY (`W1` 2,736q / `EnvNP` 250q / `C3/np` 97q / `C1` 175q, `H1` 154q,
`NP500` 500q, `z_np` 204q). NEVER touches sealed `H2`, ZERO NIST, ZERO `pc_sids`.

Enforces:
  - Strict V4 zero-exposure (`exclude_keys = v4_blocked | panel_truth`, asserts `v4_leak_check == 0`)
    for all pure-analog metrics and zero-C1 FP cosine audits.
  - Strict cross-library (`r_lib != q_lib`, re-encoding any candidate key that shares a library with
    the query using ONLY its `r_lib not in q_libs` scans!) for `W1 C1 (175q)` within `max(20ppm, 0.01 Da)`.
  - SHA-256 encoder <-> index verification via `validate_specembed_index_compatibility`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    search_specembed_ann,
    validate_specembed_index_compatibility,
)
from casmi.chem import tanimoto  # noqa: E402
from casmi.spectra import LIB_ALIASES, SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import _adduct_neutral_offsets  # noqa: E402
from casmi.writer.specgen import DEFAULT_WPACK  # noqa: E402
from scripts.analogs.train_eval_specembed_ann import _lookup_morgan_packed  # noqa: E402
from scripts.w1_autopsy.inputs import load as load_w1_pack  # noqa: E402


def _load_strict_v4_blocked(data_root: Path) -> set[str]:
    """Union of `_build_strict_v4_blocked` + `omni_np_v4` blocked-keys + `z_np` truths (ZERO sealed H2)."""
    repo_root = data_root.parent
    b_keys, _, _, _, _ = _build_strict_v4_blocked(repo_root)
    v4_bk_p = check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet")
    v4_bk = set(pl.read_parquet(v4_bk_p, columns=["metric_key"])["metric_key"].to_list())
    znp_meta_p = check_unsealed(data_root / "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet")
    znp_k = set(pl.read_parquet(znp_meta_p, columns=["key"])["key"].cast(pl.String).str.slice(0, 14).to_list())
    return b_keys | v4_bk | znp_k


def _query_neutral_masses_and_libs(
    qdf: pl.DataFrame,
    q_store: SpectrumStore,
) -> tuple[dict[int, list[float]], dict[int, set[str]], dict[int, bool], dict[int, bool]]:
    """Compute per-query adduct-corrected neutral masses, normalized libs, dual-pol flag, and [M+Na]+ flag."""
    qmeta = q_store.meta
    q_adducts = qmeta["adduct"].cast(pl.String).to_list()
    q_modes = qmeta["mode"].cast(pl.String).to_list()
    q_pmz = np.asarray(q_store.precursor_mz, dtype=np.float64)
    q_libs = (
        qmeta["lib"].cast(pl.String).replace(LIB_ALIASES).to_list()
        if "lib" in qmeta.columns
        else [None] * len(q_store)
    )
    ad_offsets = _adduct_neutral_offsets(qmeta["adduct"].cast(pl.String))
    n_store = len(q_store)

    q_neus: dict[int, list[float]] = {}
    q_lib_sets: dict[int, set[str]] = {}
    q_dualpol: dict[int, bool] = {}
    q_has_mna: dict[int, bool] = {}

    for q_val, sps in qdf.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows():
        qi = int(q_val)
        neus: list[float] = []
        libs: set[str] = set()
        modes: set[str] = set()
        has_na = False
        for r in sps or []:
            if r is None:
                continue
            ri = int(r)
            if not (0 <= ri < n_store):
                continue
            pm = float(q_pmz[ri])
            ad = str(q_adducts[ri] or "")
            if ad == "[M+Na]+":
                has_na = True
            md = str(q_modes[ri] or "")
            if md:
                modes.add(md)
            off = ad_offsets.get(ad)
            if np.isfinite(pm) and pm > 0.0 and off is not None:
                nm = pm + off
                if nm > 0.0 and not any(abs(nm - prev) <= 1e-3 for prev in neus):
                    neus.append(nm)
            lv = q_libs[ri]
            if lv is not None and str(lv):
                libs.add(str(lv))
        q_neus[qi] = neus
        q_lib_sets[qi] = libs
        q_dualpol[qi] = ("positive" in modes) and ("negative" in modes)
        q_has_mna[qi] = has_na

    return q_neus, q_lib_sets, q_dualpol, q_has_mna


def _score_pure_analog_slices(
    qids: np.ndarray,
    truth_smis: list[str],
    q_masses: np.ndarray,
    se_idx: np.ndarray,
    se_sims: np.ndarray,
    lib_keys: list[str],
    lib_smis: list[str],
    lib_masses: np.ndarray,
    exclude_keys: set[str],
    slice_masks: dict[str, np.ndarray],
    repo_root: Path,
) -> tuple[dict[str, dict], int]:
    """Compute exact pure-analog `@16` and `@25` metrics across all `slice_masks` with strict V4 leak check."""
    n_q = len(qids)
    q_fp, q_pop = _lookup_morgan_packed(truth_smis, repo_root)

    top_keys: list[list[str]] = []
    top_sims: list[list[float]] = []
    sm_fracs: list[float] = []
    donor_smis: dict[str, str] = {}
    v4_leaks = 0

    for i in range(n_q):
        qm = float(q_masses[i])
        ks: list[str] = []
        ss: list[float] = []
        sm_flags: list[bool] = []
        for idx_l, sv in zip(se_idx[i].tolist(), se_sims[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if lk in exclude_keys:
                continue
            lsmi = lib_smis[idx_l]
            if not lsmi:
                continue
            if lk in exclude_keys:
                v4_leaks += 1
            ks.append(lk)
            ss.append(float(sv))
            donor_smis[lk] = lsmi
            if np.isfinite(qm):
                sm_flags.append(abs(float(lib_masses[idx_l]) - qm) <= 1.5)
            if len(ks) >= 25:
                break
        top_keys.append(ks)
        top_sims.append(ss)
        sm_fracs.append(float(np.mean(sm_flags)) if sm_flags else 0.0)

    # Hard embargo invariant assertion
    for ks in top_keys:
        for k in ks:
            if k in exclude_keys:
                v4_leaks += 1
    if v4_leaks > 0:
        raise RuntimeError(f"Pure-analog V4 embargo violation: {v4_leaks} excluded keys leaked!")

    uniq_k = list(donor_smis.keys())
    uniq_fp, _ = _lookup_morgan_packed([donor_smis[k] for k in uniq_k], repo_root)
    k_to_fp = {k: uniq_fp[j] for j, k in enumerate(uniq_k)}

    mt16 = np.zeros(n_q, dtype=np.float64)
    mt25 = np.zeros(n_q, dtype=np.float64)
    s1 = np.zeros(n_q, dtype=np.float64)
    for i in range(n_q):
        ks = top_keys[i]
        ss = top_sims[i]
        s1[i] = ss[0] if ss else 0.0
        if not ks or q_pop[i] <= 0:
            continue
        fps = [k_to_fp[k] for k in ks if k in k_to_fp]
        if not fps:
            continue
        dfp = np.stack(fps, axis=0)
        ts = tanimoto(q_fp[i : i + 1], dfp)[0]
        mt16[i] = float(ts[:16].max())
        mt25[i] = float(ts[:25].max())

    sm_arr = np.asarray(sm_fracs, dtype=np.float64)
    out: dict[str, dict] = {}
    for sname, mask in slice_masks.items():
        m = np.asarray(mask, dtype=np.bool_)
        cnt = int(m.sum())
        if cnt == 0:
            out[sname] = {"n_q": 0}
            continue
        out[sname] = {
            "n_q": cnt,
            "mean_max_tan_16": round(float(mt16[m].mean()), 4),
            "t70_16": round(100.0 * float((mt16[m] >= 0.70).mean()), 2),
            "t85_16": round(100.0 * float((mt16[m] >= 0.85).mean()), 2),
            "mean_max_tan_25": round(float(mt25[m].mean()), 4),
            "t70_25": round(100.0 * float((mt25[m] >= 0.70).mean()), 2),
            "t85_25": round(100.0 * float((mt25[m] >= 0.85).mean()), 2),
            "s1_p50": round(float(np.median(s1[m])), 4),
            "s1_p90": round(float(np.percentile(s1[m], 90)), 4),
            "same_mass_frac": round(float(sm_arr[m].mean()), 4),
        }
    return out, v4_leaks


def _eval_zero_c1_fp_cosines(
    qids: np.ndarray,
    z_q_np: np.ndarray,
    q_neus: dict[int, list[float]],
    lib_masses_sorted: np.ndarray,
    lib_emb_idx_sorted: np.ndarray,
    lib_keys_sorted: list[str],
    emb_mm: np.ndarray,
    exclude_keys: set[str],
    *,
    mass_ppm: float = 20.0,
    mass_min_da: float = 0.01,
) -> dict:
    """Measure zero-C1 mass-window FP cosine distribution on H1 / NP500 (`exclude_keys` strictly removed)."""
    ppm_frac = float(mass_ppm) * 1e-6
    min_da_f = float(mass_min_da)

    max_fp_all: list[float] = []
    max_fp_with_cand: list[float] = []
    v4_leaks = 0

    for i, qv in enumerate(qids.tolist()):
        qi = int(qv)
        zq = z_q_np[i]
        neus = q_neus.get(qi, [])
        if not neus or not np.isfinite(zq).all() or float(np.dot(zq, zq)) <= 1e-12:
            max_fp_all.append(0.0)
            continue
        pos_chunks: list[np.ndarray] = []
        for nm in neus:
            tol = max(ppm_frac * nm, min_da_f)
            lo = int(np.searchsorted(lib_masses_sorted, nm - tol, side="left"))
            hi = int(np.searchsorted(lib_masses_sorted, nm + tol, side="right"))
            if hi > lo:
                pos_chunks.append(np.arange(lo, hi, dtype=np.int64))
        if not pos_chunks:
            max_fp_all.append(0.0)
            continue
        pos = pos_chunks[0] if len(pos_chunks) == 1 else np.unique(np.concatenate(pos_chunks))
        keep_pos = [p_i for p_i in pos.tolist() if lib_keys_sorted[p_i] not in exclude_keys]
        if not keep_pos:
            max_fp_all.append(0.0)
            continue
        for p_i in keep_pos:
            if lib_keys_sorted[p_i] in exclude_keys:
                v4_leaks += 1
        kp_arr = np.asarray(keep_pos, dtype=np.int64)
        z_sub = np.asarray(emb_mm[lib_emb_idx_sorted[kp_arr]], dtype=np.float32)
        sims = z_sub @ zq
        best = float(np.max(sims))
        max_fp_all.append(best)
        max_fp_with_cand.append(best)

    if v4_leaks > 0:
        raise RuntimeError(f"Zero-C1 FP audit V4 leak: {v4_leaks}")

    a_all = np.asarray(max_fp_all, dtype=np.float64)
    a_c = np.asarray(max_fp_with_cand, dtype=np.float64) if max_fp_with_cand else np.zeros(1, dtype=np.float64)
    return {
        "n_q": int(len(qids)),
        "n_with_mass_cand": int(len(max_fp_with_cand)),
        "v4_leak_check": 0,
        "all_p50": round(float(np.median(a_all)), 4),
        "all_p90": round(float(np.percentile(a_all, 90)), 4),
        "all_p95": round(float(np.percentile(a_all, 95)), 4),
        "all_mean": round(float(a_all.mean()), 4),
        "all_ge_055": round(100.0 * float((a_all >= 0.55).mean()), 2),
        "all_ge_070": round(100.0 * float((a_all >= 0.70).mean()), 2),
        "all_ge_080": round(100.0 * float((a_all >= 0.80).mean()), 2),
        "cand_p50": round(float(np.median(a_c)), 4),
        "cand_p90": round(float(np.percentile(a_c, 90)), 4),
        "cand_ge_080": round(100.0 * float((a_c >= 0.80).mean()), 2),
    }


@torch.no_grad()
def _eval_w1_c1_strict_crosslib(
    model: torch.nn.Module,
    w1_c1_qdf: pl.DataFrame,
    w1_c1_tkeys: list[str],
    z_q_c1: np.ndarray,
    q_neus: dict[int, list[float]],
    q_lib_sets: dict[int, set[str]],
    lib_store: SpectrumStore,
    lib_structures: pl.DataFrame,
    lib_masses_sorted: np.ndarray,
    lib_emb_idx_sorted: np.ndarray,
    lib_keys_sorted: list[str],
    emb_mm: np.ndarray,
    device: torch.device,
    *,
    mass_ppm: float = 20.0,
    mass_min_da: float = 0.01,
    max_scans_per_key: int = 8,
) -> dict:
    """Strict cross-library (`r_lib != q_lib`) C1 retrieval on `W1 C1 (175q)` within `max(20ppm, 0.01 Da)`.

    For every candidate key in a query's neutral-mass window:
      - If ALL its `library_open_v2` scans come from `q_libs`, it is EXCLUDED.
      - If it has BOTH `q_libs` and non-`q_libs` scans, we re-encode ONLY its `r_lib not in q_libs`
        scans on the fly so ZERO same-library scans ever leak into the reference embedding!
    """
    ppm_frac = float(mass_ppm) * 1e-6
    min_da_f = float(mass_min_da)

    # Pre-index library_open_v2 scans by key -> list of (lib_row, norm_lib, mode, adduct, n_peaks)
    struct_k = (
        lib_structures.select(pl.col("mol_id").cast(pl.Int64), pl.col("key").cast(pl.String))
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
    )
    meta_hr = (
        lib_store.meta.with_row_index("lib_row")
        .with_columns(
            pl.col("lib_row").cast(pl.Int64),
            pl.col("mol_id").cast(pl.Int64),
            pl.col("lib").cast(pl.String).replace(LIB_ALIASES).alias("norm_lib"),
        )
        .filter(
            pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
        .join(struct_k, on="mol_id", how="inner")
    )

    # Collect all mass-window candidate keys across the 175 C1 queries first
    qids_c1 = w1_c1_qdf["qid"].cast(pl.Int64).to_list()
    per_q_pos: list[np.ndarray] = []
    needed_keys: set[str] = set()
    for qi in qids_c1:
        neus = q_neus.get(int(qi), [])
        pos_chunks: list[np.ndarray] = []
        for nm in neus:
            tol = max(ppm_frac * nm, min_da_f)
            lo = int(np.searchsorted(lib_masses_sorted, nm - tol, side="left"))
            hi = int(np.searchsorted(lib_masses_sorted, nm + tol, side="right"))
            if hi > lo:
                pos_chunks.append(np.arange(lo, hi, dtype=np.int64))
        pos = (
            np.empty(0, dtype=np.int64)
            if not pos_chunks
            else (pos_chunks[0] if len(pos_chunks) == 1 else np.unique(np.concatenate(pos_chunks)))
        )
        per_q_pos.append(pos)
        for p_i in pos.tolist():
            needed_keys.add(lib_keys_sorted[p_i])

    # Filter library metadata ONLY to candidate keys touched by the 175 C1 queries (fast!)
    sub_meta = meta_hr.filter(pl.col("key").is_in(sorted(needed_keys))).sort(
        ["key", "mode", "adduct", "n_peaks"], descending=[False, False, False, True]
    )
    key_to_libs: dict[str, set[str]] = {}
    key_to_rows: dict[str, list[tuple[int, str]]] = {}
    for k_v, r_v, nl_v in sub_meta.select("key", "lib_row", "norm_lib").iter_rows():
        ks = str(k_v)
        nls = str(nl_v or "")
        key_to_libs.setdefault(ks, set()).add(nls)
        key_to_rows.setdefault(ks, []).append((int(r_v), nls))

    # Identify (key, frozenset(qlibs)) pairs that need clean cross-lib re-encoding
    reenc_pairs: dict[tuple[str, frozenset[str]], list[int]] = {}
    for i, qi in enumerate(qids_c1):
        ql = frozenset(q_lib_sets.get(int(qi), set()))
        if not ql:
            continue
        for p_i in per_q_pos[i].tolist():
            lk = lib_keys_sorted[p_i]
            rlibs = key_to_libs.get(lk, set())
            if not rlibs or rlibs.issubset(ql):
                continue
            if rlibs & ql:
                pair_key = (lk, ql)
                if pair_key not in reenc_pairs:
                    clean_rows = [r for r, nl in key_to_rows[lk] if nl not in ql][:max_scans_per_key]
                    if clean_rows:
                        reenc_pairs[pair_key] = clean_rows

    # Batch-encode all clean cross-lib scans once via canonical `encode_query_bags_specembed`!
    reenc_embs: dict[tuple[str, frozenset[str]], np.ndarray] = {}
    if reenc_pairs:
        pair_keys = list(reenc_pairs.keys())
        re_df = pl.DataFrame(
            {
                "qid": list(range(len(pair_keys))),
                "spectra": [reenc_pairs[pk] for pk in pair_keys],
            }
        )
        z_p_t, _, _ = encode_query_bags_specembed(
            model, re_df, lib_store, device, use_fp16=(device.type == "cuda")
        )
        z_p = z_p_t.float().cpu().numpy()
        for bi, pk in enumerate(pair_keys):
            reenc_embs[pk] = z_p[bi]

    # Score strict cross-lib C1 ranking on all 175 queries
    n_q = len(qids_c1)
    r1 = r5 = r10 = 0
    rr_sum = 0.0
    n_reachable = 0
    truth_cos: list[float] = []
    top_fp_cos: list[float] = []

    for i, qi in enumerate(qids_c1):
        tk = w1_c1_tkeys[i]
        ql = frozenset(q_lib_sets.get(int(qi), set()))
        zq = z_q_c1[i]
        cands: list[tuple[float, str]] = []
        for p_i in per_q_pos[i].tolist():
            lk = lib_keys_sorted[p_i]
            rlibs = key_to_libs.get(lk, set())
            if not rlibs or (ql and rlibs.issubset(ql)):
                continue
            if ql and (rlibs & ql):
                zv = reenc_embs.get((lk, ql))
                if zv is None:
                    continue
            else:
                zv = np.asarray(emb_mm[lib_emb_idx_sorted[p_i]], dtype=np.float32)
            cands.append((float(np.dot(zv, zq)), lk))

        cands.sort(key=lambda t: (-t[0], t[1]))
        rank_t = -1
        t_sim = float("nan")
        best_fp = 0.0
        for rk, (sv, lk) in enumerate(cands, start=1):
            if lk == tk and rank_t < 0:
                rank_t = rk
                t_sim = sv
            elif lk != tk and best_fp == 0.0:
                best_fp = sv
        if best_fp > 0.0:
            top_fp_cos.append(best_fp)
        if rank_t > 0:
            n_reachable += 1
            truth_cos.append(t_sim)
            rr_sum += 1.0 / rank_t
            if rank_t <= 1:
                r1 += 1
            if rank_t <= 5:
                r5 += 1
            if rank_t <= 10:
                r10 += 1

    tc = np.asarray(truth_cos, dtype=np.float64) if truth_cos else np.zeros(1, dtype=np.float64)
    fc = np.asarray(top_fp_cos, dtype=np.float64) if top_fp_cos else np.zeros(1, dtype=np.float64)
    return {
        "n_q": n_q,
        "n_reachable_xlib": n_reachable,
        "n_reencoded_xlib_pairs": len(reenc_pairs),
        "r1": round(100.0 * r1 / max(1, n_q), 2),
        "r5": round(100.0 * r5 / max(1, n_q), 2),
        "r10": round(100.0 * r10 / max(1, n_q), 2),
        "r1_of_reach": round(100.0 * r1 / max(1, n_reachable), 2),
        "r5_of_reach": round(100.0 * r5 / max(1, n_reachable), 2),
        "r10_of_reach": round(100.0 * r10 / max(1, n_reachable), 2),
        "mrr": round(rr_sum / max(1, n_q), 4),
        "truth_cos_p50": round(float(np.median(tc)), 4),
        "truth_cos_p10": round(float(np.percentile(tc, 10)), 4),
        "top_fp_cos_p50": round(float(np.median(fc)), 4),
        "top_fp_cos_p90": round(float(np.percentile(fc, 90)), 4),
        "top_fp_ge_080": round(100.0 * float((fc >= 0.80).mean()), 2),
    }


def _print_h2h_table(cur: dict, base: dict) -> None:
    print("\n================ HEAD-TO-HEAD SUMMARY (v3 vs v2) ================", flush=True)
    print("\n### Pure-Analog Retrieval (`@16`, strict `v4_blocked | panel_truth`, `v4_leak_check == 0`)")
    print("| Panel / Slice | N | v2 MaxTan@16 | v3 MaxTan@16 | Δ MaxTan | v2 T70@16 | v3 T70@16 | v2 T85@16 | v3 T85@16 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    order = [
        ("w1", "w1_envnp", "W1 EnvNP (250q)"),
        ("w1", "w1_c3_np", "W1 C3/np (97q)"),
        ("w1", "w1_all", "W1 ALL (2,736q)"),
        ("w1", "w1_heavy", "W1 heavy >=500 Da"),
        ("h1", "h1_all", "H1 (154q, 0%-CE)"),
        ("h1", "h1_heavy", "H1 heavy >=500 Da"),
        ("np500", "np500_all", "NP500 ALL (500q)"),
        ("np500", "np500_dualpol", "NP500 Dual-Pol"),
        ("np500", "np500_mna", "NP500 [M+Na]+"),
        ("np500", "np500_heavy", "NP500 heavy >=500 Da"),
        ("z_np", "z_np_all", "z_np ALL (204q)"),
        ("z_np", "z_np_heavy", "z_np heavy >=500 Da"),
    ]
    for grp, key, label in order:
        b = base["pure_analog"].get(grp, {}).get(key, {})
        c = cur["pure_analog"].get(grp, {}).get(key, {})
        if not b or not c or c.get("n_q", 0) == 0:
            continue
        dm = c["mean_max_tan_16"] - b["mean_max_tan_16"]
        print(
            f"| {label} | {c['n_q']} | {b['mean_max_tan_16']:.4f} | **{c['mean_max_tan_16']:.4f}** | "
            f"{dm:+.4f} | {b['t70_16']:.2f}% | {c['t70_16']:.2f}% | {b['t85_16']:.2f}% | {c['t85_16']:.2f}% |"
        )

    print("\n### Cross-Library C1 Retrieval (`W1 C1 175q`, `max(20ppm, 0.01 Da)`, strict `r_lib != q_lib`)")
    bc1, cc1 = base["c1"]["w1_c1_175"], cur["c1"]["w1_c1_175"]
    print(
        f"- R@1: {bc1['r1']:.2f}% -> **{cc1['r1']:.2f}%** ({cc1['r1'] - bc1['r1']:+.2f} pp) | "
        f"R@5: {bc1['r5']:.2f}% -> **{cc1['r5']:.2f}%** ({cc1['r5'] - bc1['r5']:+.2f} pp) | "
        f"R@10: {bc1['r10']:.2f}% -> **{cc1['r10']:.2f}%** ({cc1['r10'] - bc1['r10']:+.2f} pp) | "
        f"MRR: {bc1['mrr']:.4f} -> **{cc1['mrr']:.4f}** | "
        f"Truth cos p50: {bc1['truth_cos_p50']:.4f} -> **{cc1['truth_cos_p50']:.4f}**"
    )
    for pn in ("h1_zero_c1_fp", "np500_zero_c1_fp"):
        bf, cf = base["c1"][pn], cur["c1"][pn]
        print(
            f"- {pn}: p50 {bf['all_p50']:.4f} -> **{cf['all_p50']:.4f}** | "
            f"p90 {bf['all_p90']:.4f} -> **{cf['all_p90']:.4f}** | "
            f">=0.80: {bf['all_ge_080']:.2f}% -> **{cf['all_ge_080']:.2f}%** "
            f"(cond on cand: p50 {bf['cand_p50']:.4f}->{cf['cand_p50']:.4f}, p90 {bf['cand_p90']:.4f}->{cf['cand_p90']:.4f}, >=0.80 {bf['cand_ge_080']:.2f}%->{cf['cand_ge_080']:.2f}%)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--index-dir", type=Path, required=True)
    ap.add_argument("--lib-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/library_open_v2"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--compare-json", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    t0 = time.monotonic()
    data = check_unsealed(args.data_root.resolve())
    repo_root = data.parent
    se_ckpt = check_unsealed(args.ckpt.resolve())
    se_idx = check_unsealed(args.index_dir.resolve())
    lib_dir = check_unsealed(args.lib_dir.resolve())

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_fp16 = device.type == "cuda"

    v4_blocked = _load_strict_v4_blocked(data)

    with usage.Scope() as scope:
        # Load & verify encoder + library index
        model, model_meta = load_specembed_checkpoint(se_ckpt, device)
        verified = validate_specembed_index_compatibility(se_idx, se_ckpt_path=se_ckpt, se_model_meta=model_meta)

        keys_df = pl.read_parquet(se_idx / "keys.parquet", columns=["key", "mol_id"]).with_columns(
            pl.col("key").cast(pl.String), pl.col("mol_id").cast(pl.Int64)
        ).with_row_index("__emb_idx")
        lib_struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "mass"]).with_columns(
            pl.col("mol_id").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            pl.col("smiles").cast(pl.String),
            pl.col("mass").cast(pl.Float64),
        )
        lib_df = keys_df.join(lib_struct.select("mol_id", "smiles", "mass"), on="mol_id", how="left", maintain_order="left")
        lib_keys = lib_df["key"].to_list()
        lib_smis = lib_df["smiles"].to_list()
        lib_masses = lib_df["mass"].fill_null(-1e9).to_numpy().astype(np.float64)

        # Mass-sorted view for fast O(log N) C1 mass-window search
        lib_sorted = lib_df.filter(pl.col("mass").is_finite() & (pl.col("mass") > 0.0)).sort("mass")
        lib_masses_sorted = lib_sorted["mass"].to_numpy().astype(np.float64)
        lib_emb_idx_sorted = lib_sorted["__emb_idx"].to_numpy().astype(np.int64)
        lib_keys_sorted = lib_sorted["key"].to_list()

        emb_mm = np.load(se_idx / "embeddings.npy", mmap_mode="r")
        search_dtype = torch.float16 if use_fp16 else torch.float32
        z_lib_t = torch.from_numpy(np.array(emb_mm, dtype=np.float16, copy=True)).to(device=device, dtype=search_dtype)

        results: dict = {
            "ckpt": str(se_ckpt),
            "index_dir": str(se_idx),
            "verified": verified,
            "n_lib_keys": len(lib_keys),
            "n_v4_blocked": len(v4_blocked),
            "device": str(device),
            "pure_analog": {},
            "c1": {},
            "v4_leak_check": 0,
        }

        # ======================================================================
        # 1. W1 (2,736q guarded: ALL, heavy >=500, EnvNP 250q, C3/np 97q) + W1 C1 (175q)
        # ======================================================================
        w1_pack = load_w1_pack(data, include_v3=False)
        w1_q_meta = w1_pack.queries.filter("guarded").select("bag_id", "pool", "cls")
        w1_bags = (
            pl.read_parquet(check_unsealed(data / "tmp/iso_unified_20261124/eval/w1/bags.parquet"))
            .join(w1_q_meta, on="bag_id", how="inner", suffix="_meta")
            .sort("qid")
        )
        w1_q_smi = pl.read_parquet(check_unsealed(data / "splits/queries.parquet"), columns=["key", "smiles", "mass"]).unique("key")
        if "truth_smiles" not in w1_bags.columns:
            w1_bags = w1_bags.join(w1_q_smi.rename({"key": "truth_key", "smiles": "truth_smiles"}), on="truth_key", how="left")
        corp_store = SpectrumStore(check_unsealed(data / "corpus/spectra_store"))
        z_w1_t, w1_qids, _ = encode_query_bags_specembed(
            model, w1_bags.select("qid", "spectra"), corp_store, device, use_fp16=use_fp16
        )
        w1_idx, w1_sims = search_specembed_ann(z_w1_t.to(device, dtype=search_dtype), z_lib_t, top_k=96)
        w1_truths = set(w1_bags["truth_key"].cast(pl.String).to_list())
        w1_masses = w1_bags["mass"].to_numpy().astype(np.float64)
        w1_pools = np.asarray(w1_bags["pool"].to_list())
        w1_cls = np.asarray(w1_bags["cls"].to_list())

        w1_slices = {
            "w1_all": np.ones(w1_bags.height, dtype=np.bool_),
            "w1_heavy": w1_masses >= 500.0,
            "w1_envnp": w1_pools == "np",
            "w1_c3_np": (w1_pools == "np") & (w1_cls == "C3"),
        }
        w1_res, leaks_w1 = _score_pure_analog_slices(
            w1_qids,
            w1_bags["truth_smiles"].cast(pl.String).to_list(),
            w1_masses,
            w1_idx,
            w1_sims,
            lib_keys,
            lib_smis,
            lib_masses,
            v4_blocked | w1_truths,
            w1_slices,
            repo_root,
        )
        results["pure_analog"]["w1"] = w1_res
        results["v4_leak_check"] += leaks_w1
        print("[W1 pure-analog]", json.dumps(w1_res), flush=True)

        # W1 C1 (175q) strict cross-library retrieval
        c1_mask = w1_cls == "C1"
        w1_c1_df = w1_bags.filter(pl.Series(c1_mask))
        z_w1_c1_np = z_w1_t.float().cpu().numpy()[c1_mask]
        w1_c1_neus, w1_c1_libs, _, _ = _query_neutral_masses_and_libs(w1_c1_df.select("qid", "spectra"), corp_store)
        lib_store = SpectrumStore(lib_dir / "spectra_store")
        c1_res = _eval_w1_c1_strict_crosslib(
            model,
            w1_c1_df.select("qid", "spectra"),
            w1_c1_df["truth_key"].cast(pl.String).to_list(),
            z_w1_c1_np,
            w1_c1_neus,
            w1_c1_libs,
            lib_store,
            lib_struct,
            lib_masses_sorted,
            lib_emb_idx_sorted,
            lib_keys_sorted,
            emb_mm,
            device,
        )
        results["c1"]["w1_c1_175"] = c1_res
        print("[W1 C1 175q xlib]", json.dumps(c1_res), flush=True)
        del z_w1_t

        # ======================================================================
        # 2. H1 (154q, 100% 0%-CE Orbitrap)
        # ======================================================================
        h1_panel = load_h1_panel(data, include_archived_plugins=False)
        h1_qdf = pl.read_parquet(
            check_unsealed(data / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_bags = pl.read_parquet(
            check_unsealed(data / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet"),
            columns=["truth_key", "truth_smiles", "mass"],
        ).unique("truth_key")
        h1_owners = (
            h1_panel.owners.with_columns(pl.col("qid").cast(pl.Int64))
            .join(h1_bags, on="truth_key", how="left")
            .join(h1_qdf, on="qid", how="inner")
            .sort("qid")
        )
        h1_store = SpectrumStore(check_unsealed(data / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        z_h1_t, h1_qids, _ = encode_query_bags_specembed(
            model, h1_owners.select("qid", "spectra"), h1_store, device, use_fp16=use_fp16
        )
        h1_idx, h1_sims = search_specembed_ann(z_h1_t.to(device, dtype=search_dtype), z_lib_t, top_k=96)
        h1_truths = set(h1_owners["truth_key"].cast(pl.String).to_list())
        h1_excl = v4_blocked | h1_truths
        h1_masses = h1_owners["mass"].fill_null(0.0).to_numpy().astype(np.float64)
        h1_res, leaks_h1 = _score_pure_analog_slices(
            h1_qids,
            h1_owners["truth_smiles"].cast(pl.String).to_list(),
            h1_masses,
            h1_idx,
            h1_sims,
            lib_keys,
            lib_smis,
            lib_masses,
            h1_excl,
            {"h1_all": np.ones(h1_owners.height, dtype=np.bool_), "h1_heavy": h1_masses >= 500.0},
            repo_root,
        )
        results["pure_analog"]["h1"] = h1_res
        results["v4_leak_check"] += leaks_h1
        print("[H1 pure-analog]", json.dumps(h1_res), flush=True)

        h1_neus, _, _, _ = _query_neutral_masses_and_libs(h1_owners.select("qid", "spectra"), h1_store)
        h1_fp = _eval_zero_c1_fp_cosines(
            h1_qids,
            z_h1_t.float().cpu().numpy(),
            h1_neus,
            lib_masses_sorted,
            lib_emb_idx_sorted,
            lib_keys_sorted,
            emb_mm,
            h1_excl,
        )
        results["c1"]["h1_zero_c1_fp"] = h1_fp
        print("[H1 zero-C1 FP]", json.dumps(h1_fp), flush=True)
        del z_h1_t

        # ======================================================================
        # 3. NP500 (500q: ALL, Dual-Pol, [M+Na]+, heavy >=500 Da) + Zero-C1 FP + Zero-CE Parity
        # ======================================================================
        np_panel = load_np500_panel(data, include_archived_plugins=False)
        np_qdf = pl.read_parquet(
            check_unsealed(data / "tmp/verifier_20261122/np500/table/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_bags = pl.read_parquet(
            check_unsealed(data / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet"),
            columns=["truth_key", "truth_smiles", "mass"],
        ).unique("truth_key")
        np_owners = (
            np_panel.owners.with_columns(pl.col("qid").cast(pl.Int64))
            .join(np_bags, on="truth_key", how="left")
            .join(np_qdf, on="qid", how="inner")
            .sort("qid")
        )
        np_store = SpectrumStore(check_unsealed(data / "bench/np-series/input-v1/input/spectra_store"))
        z_np500_t, np_qids, _ = encode_query_bags_specembed(
            model, np_owners.select("qid", "spectra"), np_store, device, use_fp16=use_fp16
        )
        np_idx, np_sims = search_specembed_ann(z_np500_t.to(device, dtype=search_dtype), z_lib_t, top_k=96)
        np_truths = set(np_owners["truth_key"].cast(pl.String).to_list())
        np_excl = v4_blocked | np_truths
        np_masses = np_owners["mass"].fill_null(0.0).to_numpy().astype(np.float64)
        np_neus, _, np_dp, np_mna = _query_neutral_masses_and_libs(np_owners.select("qid", "spectra"), np_store)
        np_dp_arr = np.array([np_dp.get(int(q), False) for q in np_qids.tolist()], dtype=np.bool_)
        np_mna_arr = np.array([np_mna.get(int(q), False) for q in np_qids.tolist()], dtype=np.bool_)

        np_res, leaks_np = _score_pure_analog_slices(
            np_qids,
            np_owners["truth_smiles"].cast(pl.String).to_list(),
            np_masses,
            np_idx,
            np_sims,
            lib_keys,
            lib_smis,
            lib_masses,
            np_excl,
            {
                "np500_all": np.ones(np_owners.height, dtype=np.bool_),
                "np500_dualpol": np_dp_arr,
                "np500_mna": np_mna_arr,
                "np500_heavy": np_masses >= 500.0,
            },
            repo_root,
        )
        results["pure_analog"]["np500"] = np_res
        results["v4_leak_check"] += leaks_np
        print("[NP500 pure-analog]", json.dumps(np_res), flush=True)

        np_fp = _eval_zero_c1_fp_cosines(
            np_qids,
            z_np500_t.float().cpu().numpy(),
            np_neus,
            lib_masses_sorted,
            lib_emb_idx_sorted,
            lib_keys_sorted,
            emb_mm,
            np_excl,
        )
        results["c1"]["np500_zero_c1_fp"] = np_fp
        print("[NP500 zero-C1 FP]", json.dumps(np_fp), flush=True)

        # Optional 0%-CE parity check on NP500 (for CE-aware v3 encoder)
        if bool(getattr(model, "accepts_ce", False)):
            z_np500_zce, _, _ = encode_query_bags_specembed(
                model, np_owners.select("qid", "spectra"), np_store, device, use_fp16=use_fp16, force_zero_ce=True
            )
            ce_cos = (z_np500_t.float() * z_np500_zce.float()).sum(dim=-1).cpu().numpy()
            zce_idx, zce_sims = search_specembed_ann(z_np500_zce.to(device, dtype=search_dtype), z_lib_t, top_k=96)
            zce_res, _ = _score_pure_analog_slices(
                np_qids,
                np_owners["truth_smiles"].cast(pl.String).to_list(),
                np_masses,
                zce_idx,
                zce_sims,
                lib_keys,
                lib_smis,
                lib_masses,
                np_excl,
                {"np500_all_zeroce": np.ones(np_owners.height, dtype=np.bool_)},
                repo_root,
            )
            results["zero_ce_parity"] = {
                "np500_cos_with_vs_zeroce_mean": round(float(ce_cos.mean()), 4),
                "np500_cos_with_vs_zeroce_p10": round(float(np.percentile(ce_cos, 10)), 4),
                "np500_zeroce_analog": zce_res["np500_all_zeroce"],
            }
            print("[NP500 0%-CE parity]", json.dumps(results["zero_ce_parity"]), flush=True)
            del z_np500_zce
        del z_np500_t

        # ======================================================================
        # 4. z_np (204q, catalogue-absent NPs)
        # ======================================================================
        pack = WriterPack(check_unsealed(repo_root / DEFAULT_WPACK))
        hq = holdout_queries(pack, check_unsealed(data / "aligned/holdouts/novel_z.parquet")).filter(pl.col("pool") == "z_np").sort("qid")
        sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        znp_qdf = pl.DataFrame(
            {
                "qid": hq["qid"].cast(pl.Int64).to_list(),
                "spectra": [[int(sp_map[int(x)]) for x in sp] for sp in hq["spectra"].to_list()],
            }
        )
        znp_truths_df = pl.read_parquet(
            check_unsealed(data / "corpus/structures.parquet"), columns=["mol_id", "smiles", "key", "mass"]
        ).join(hq.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right")
        z_znp_t, znp_qids, _ = encode_query_bags_specembed(
            model, znp_qdf, corp_store, device, use_fp16=use_fp16
        )
        znp_idx, znp_sims = search_specembed_ann(z_znp_t.to(device, dtype=search_dtype), z_lib_t, top_k=96)
        znp_truths = set(znp_truths_df["key"].cast(pl.String).to_list())
        znp_masses = znp_truths_df["mass"].fill_null(0.0).to_numpy().astype(np.float64)
        znp_res, leaks_znp = _score_pure_analog_slices(
            znp_qids,
            znp_truths_df["smiles"].cast(pl.String).to_list(),
            znp_masses,
            znp_idx,
            znp_sims,
            lib_keys,
            lib_smis,
            lib_masses,
            v4_blocked | znp_truths,
            {"z_np_all": np.ones(znp_qdf.height, dtype=np.bool_), "z_np_heavy": znp_masses >= 500.0},
            repo_root,
        )
        results["pure_analog"]["z_np"] = znp_res
        results["v4_leak_check"] += leaks_znp
        print("[z_np pure-analog]", json.dumps(znp_res), flush=True)

        del z_znp_t, z_lib_t, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["wall_s"] = round(time.monotonic() - t0, 2)
    results["usage"] = scope.report()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {args.out_json} in {results['wall_s']}s (v4_leak_check={results['v4_leak_check']})", flush=True)

    if args.compare_json is not None and args.compare_json.is_file():
        base = json.loads(args.compare_json.read_text())
        _print_h2h_table(results, base)


if __name__ == "__main__":
    main()
