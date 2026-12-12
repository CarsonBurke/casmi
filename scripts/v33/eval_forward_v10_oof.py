#!/usr/bin/env python3
"""Standalone GPU Evaluation of Forward-v10 2-Fold OOF (`foldA`, `foldB`, `ensemble_mean`) vs Forward-v8.

Features:
  1. Evaluates `foldA`, `foldB`, and `2-fold mean ensemble` on `eval_1012` (and/or `eval_1012_v13cond`)
     against `Forward-v8` (from `--v8-scores-parquet` or freshly scored from `--v8-ckpt`).
  2. Reports paired family-cluster bootstrap 95% CIs across all 7 Rule-1 cells
     (`np250, np_lowlit, np_highlit, heavy550_notwin, pub, e180, c3`) + `cho_only` + `v13_C2`
     (`all`, `sf`, `sf_no_c1`) + `overall_915q` + same-formula truth-wins rate & median same-formula
     `ll_fwd` margin.
  3. Supports `--check-oof-margin-pack <pretrain_slates_dir>` (e.g. 60 random shards balanced across
     f0/f1 and f2/f3) to compute per-fold `foldA` vs `foldB` OOF same-formula truth-wins & median
     margin separately, plus optional IS/OOS ratio parity check (`<= 1.2`).
  4. Deduplicates unique `(mol_id, smiles, eff_cand_adduct)` before GPU inference via
     `casmi.forward.serve_scorer.score_bags_forward_v5` while strictly preserving per-candidate
     `cand_adducts` (NEVER overwriting with query-level `[M+H]+`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi import compile_cache  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.metric import expected_rr  # noqa: E402
from casmi.forward.serve_scorer import (  # noqa: E402
    ServeScanRecord,
    load_native_forward_v5,
    score_bags_forward_v5,
)
from casmi.molstore import Heavy3CutMolStore, mol_cache  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.structure import featurise  # noqa: E402
from casmi.v33.forward_scoring import verify_oof_ckpt_excluded_folds  # noqa: E402

DATA = _DATA_ROOT / "data"
DEFAULT_SLATE_ROOT = DATA / "tmp/v32_full_slates_20261211"
DEFAULT_V8_RUN_ROOT = DATA / "tmp/v32_full_run_20261211"
DEFAULT_V8_CKPT = _DATA_ROOT / "runs/forward_v8/v8_heavy3cut_clean/ema_best.pt"
DEFAULT_PANEL_V1 = DATA / "cache/realistic_present_panel_v1.parquet"
DEFAULT_V13_REPLAY = DATA / "tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet"
DEFAULT_QUERIES = DATA / "splits/queries.parquet"

CHO_RE = re.compile(r"^C\d*H\d*(?:O\d*)?$")
RULE1_CELLS: tuple[str, ...] = (
    "np250",
    "np_lowlit",
    "np_highlit",
    "heavy550_notwin",
    "pub",
    "e180",
    "c3",
)
REPORT_CELLS: tuple[str, ...] = (
    *RULE1_CELLS,
    "cho_only",
    "v13_C2",
    "v13_C2_sf",
    "v13_C2_sf_no_c1",
    "overall_915q",
    "all_1012",
)


# ---------------------------------------------------------------------------
# 1. Per-Candidate Adduct Preservation + Deduplicated GPU Scoring
# ---------------------------------------------------------------------------


def extract_cand_adducts(df: pl.DataFrame) -> list[str | None] | None:
    """Extract per-candidate adduct overrides WITHOUT overwriting normal rows with query-level `[M+H]+`.

    Preserves `hyp_adduct` whenever `is_alt_precursor_hyp != 0` (or when a per-candidate
    `cand_adduct` column is explicitly provided). Returns `None` if no candidate overrides exist.
    """
    cols = set(df.columns)
    if "is_alt_precursor_hyp" in cols and "hyp_adduct" in cols:
        out: list[str | None] = []
        any_alt = False
        for ia, ha in zip(df["is_alt_precursor_hyp"].to_list(), df["hyp_adduct"].to_list(), strict=True):
            if int(ia or 0) != 0 and ha:
                out.append(str(ha))
                any_alt = True
            else:
                out.append(None)
        return out if any_alt else None
    if "cand_adduct" in cols:
        vals = [str(a) if a else None for a in df["cand_adduct"].to_list()]
        return vals if any(v is not None for v in vals) else None
    return None


def _scans_from_store(store: SpectrumStore, spec_ids: Sequence[int]) -> list[ServeScanRecord]:
    ad_names = store.adducts.names
    inv_dom = {v: k for k, v in DOMAIN_INDEX.items()}
    out: list[ServeScanRecord] = []
    for sid in spec_ids:
        s = int(sid)
        aid = int(store.adduct_id[s])
        if aid < 0 or aid >= len(ad_names):
            continue
        mz, it = store.peaks(s)
        ce_raw = np.asarray(store.ce[s], dtype=np.float32).reshape(-1)
        ce_vals = tuple(float(x) for x in ce_raw if np.isfinite(x) and float(x) > 0.0)
        dom_s = inv_dom.get(int(store.domain_id[s]), "timstof")
        out.append(
            ServeScanRecord(
                mz=np.asarray(mz, dtype=np.float64),
                intensity=np.asarray(it, dtype=np.float32),
                precursor_mz=float(store.precursor_mz[s]),
                adduct=str(ad_names[aid]),
                ce=ce_vals,
                domain=dom_s,
                base_peak_intensity=0.0,
            )
        )
    return out


def _scans_from_query_row(q: Mapping[str, Any]) -> list[ServeScanRecord]:
    out: list[ServeScanRecord] = []
    for mz, it, pmz, ad, ce, dom in zip(
        q["scan_raw_mzs"],
        q["scan_raw_ints"],
        q["scan_precursor_mz"],
        q["scan_adduct"],
        q["scan_ce"],
        q["scan_instrument"],
        strict=True,
    ):
        if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
            continue
        ce_vals = tuple(float(x) for x in (ce or ()) if x is not None and math.isfinite(float(x)) and float(x) > 0.0)
        out.append(
            ServeScanRecord(
                mz=np.asarray(mz, dtype=np.float64),
                intensity=np.asarray(it, dtype=np.float32),
                precursor_mz=float(pmz),
                adduct=str(ad or "[M+H]+"),
                ce=ce_vals,
                domain=str(dom or "timstof"),
                base_peak_intensity=0.0,
            )
        )
    return out


def score_dedup_pairs_with_ckpt(
    ckpt_path: Path,
    uniq_df: pl.DataFrame,
    q_scans_by_id: Mapping[Any, list[ServeScanRecord]],
    *,
    q_key_col: str,
    smi_to_mc: Mapping[str, int],
    ms_heavy: Heavy3CutMolStore,
    device: torch.device,
    pair_budget: int | None = None,
    max_peaks: int = 128,
    workers: int = 4,
    use_domain_em: bool = True,
    chunk_queries: int = 480,
) -> np.ndarray:
    """Score deduplicated `(q_key_col, smiles, eff_cand_adduct)` rows with one Forward checkpoint."""
    model, _cfg, adduct_vocab = load_native_forward_v5(ckpt_path, device=device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    n_tot = uniq_df.height
    out_ll = np.full(n_tot, np.nan, dtype=np.float64)

    q_vals_all = uniq_df[q_key_col].to_list()
    uniq_qs = sorted(set(q_vals_all))
    row_by_q: dict[Any, list[int]] = defaultdict(list)
    for idx, qv in enumerate(q_vals_all):
        row_by_q[qv].append(idx)

    smis_all = uniq_df["smiles"].to_list()
    cand_ad_all = extract_cand_adducts(uniq_df)
    hwm_shape = None

    for c0 in range(0, len(uniq_qs), max(1, int(chunk_queries))):
        chunk_q = uniq_qs[c0 : c0 + chunk_queries]
        q_to_local = {q: i for i, q in enumerate(chunk_q)}
        q_scans = [q_scans_by_id[q] for q in chunk_q]
        row_idxs = [r for q in chunk_q for r in row_by_q[q]]
        if not row_idxs:
            continue
        cand_mol = np.fromiter((int(smi_to_mc[str(smis_all[r])]) for r in row_idxs), dtype=np.int64, count=len(row_idxs))
        cand_qi = np.fromiter((q_to_local[q_vals_all[r]] for r in row_idxs), dtype=np.int64, count=len(row_idxs))
        sub_ad = [cand_ad_all[r] for r in row_idxs] if cand_ad_all is not None else None

        ll_c, stats = score_bags_forward_v5(
            model,
            adduct_vocab,
            ms_heavy,
            cand_mol,
            cand_qi,
            q_scans,
            device=device,
            amp_dtype=amp_dtype,
            pair_budget=pair_budget,
            max_peaks=int(max_peaks),
            workers=max(1, min(int(workers), 4)),
            return_per_peak=False,
            use_domain_em=bool(use_domain_em),
            cand_adducts=sub_ad,
            use_compile=(device.type == "cuda"),
            min_shape=hwm_shape,
            shape_headroom=1.25 if hwm_shape is None else 1.0,
        )
        hwm_shape = stats.get("ragged_shape", hwm_shape)
        out_ll[np.asarray(row_idxs, dtype=np.int64)] = ll_c

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return out_ll


# ---------------------------------------------------------------------------
# 2. Exact Panel Cells, Same-Formula Truth-Wins / Margin, Family Bootstrap CIs
# ---------------------------------------------------------------------------


def paired_family_bootstrap(
    val_a: Mapping[str, float],
    val_b: Mapping[str, float],
    uids: Sequence[str],
    uid_to_fam: Mapping[str, str],
    *,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Paired family-cluster bootstrap 95% CI for `mean(B) - mean(A)` over `uids`."""
    valid_u = [u for u in uids if u in val_a and u in val_b and math.isfinite(val_a[u]) and math.isfinite(val_b[u])]
    if not valid_u:
        return {"n": 0, "n_fam": 0, "mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    fam_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for u in valid_u:
        fam_groups[str(uid_to_fam.get(u, u))].append((float(val_a[u]), float(val_b[u])))
    fams = list(fam_groups.values())
    n_f = len(fams)
    fam_a = np.array([sum(x[0] for x in g) for g in fams], dtype=np.float64)
    fam_b = np.array([sum(x[1] for x in g) for g in fams], dtype=np.float64)
    fam_n = np.array([len(g) for g in fams], dtype=np.float64)
    mean_a = float(fam_a.sum() / fam_n.sum())
    mean_b = float(fam_b.sum() / fam_n.sum())

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_f, size=(int(n_boot), n_f))
    boot_n = fam_n[idx].sum(axis=1)
    boot_diff = (fam_b[idx].sum(axis=1) - fam_a[idx].sum(axis=1)) / np.maximum(boot_n, 1.0)
    lo, hi = np.quantile(boot_diff, [0.025, 0.975])
    return {
        "n": int(len(valid_u)),
        "n_fam": int(n_f),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(mean_b - mean_a, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def compute_query_rr_and_sf_metrics(
    df: pl.DataFrame,
    score_col: str,
    uids_all: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-query `rr25`, `hit1`, `sf_win` (same-formula truth wins), and `sf_margin` (`ll_truth - max_sf_rival`)."""
    rr_map: dict[str, float] = {}
    h1_map: dict[str, float] = {}
    sf_win_map: dict[str, float] = {}
    sf_margin_map: dict[str, float] = {}

    if uids_all is not None:
        for u in uids_all:
            rr_map[str(u)] = 0.0
            h1_map[str(u)] = 0.0

    sub = df.select(["query_id", "metric_key", "formula", "is_true", score_col])
    for (qid_raw,), g in sub.group_by("query_id", maintain_order=False):
        u = str(qid_raw)
        is_t = g["is_true"].fill_null(0).to_numpy().astype(np.int64) == 1
        if not np.any(is_t):
            rr_map[u] = 0.0
            h1_map[u] = 0.0
            continue
        sc = np.nan_to_num(g[score_col].to_numpy().astype(np.float64), nan=-1e9, posinf=1e9, neginf=-1e9)
        t_pos = np.flatnonzero(is_t)
        t_sc = float(np.max(sc[t_pos]))
        neg_sc = sc[~is_t]
        n_better = int(np.sum(neg_sc > t_sc + 1e-12))
        n_tied = int(np.sum(np.abs(neg_sc - t_sc) <= 1e-12))
        rr_val = float(expected_rr(np.array([n_better], dtype=np.int64), np.array([n_tied], dtype=np.int64))[0])
        h1_val = (1.0 / float(n_tied + 1)) if n_better == 0 else 0.0
        rr_map[u] = rr_val
        h1_map[u] = h1_val

        # Same-formula truth-wins & margin (only on bags with >= 1 same-formula rival!).
        forms = g["formula"].to_list()
        t_form = str(forms[int(t_pos[0])] or "")
        if t_form:
            sf_rivals = [
                sc[i] for i in range(len(sc))
                if (not is_t[i]) and str(forms[i] or "") == t_form
            ]
            if sf_rivals:
                best_riv = float(max(sf_rivals))
                margin = t_sc - best_riv
                sf_margin_map[u] = margin
                n_sf_better = sum(1 for v in sf_rivals if v > t_sc + 1e-12)
                n_sf_tied = sum(1 for v in sf_rivals if abs(v - t_sc) <= 1e-12)
                sf_win_map[u] = (1.0 / float(n_sf_tied + 1)) if n_sf_better == 0 else 0.0

    return {
        "rr": rr_map,
        "h1": h1_map,
        "sf_win": sf_win_map,
        "sf_margin": sf_margin_map,
    }


def _mol_id_from_uid(uid: str) -> int:
    return int(str(uid).split(":")[1])


def build_eval_panel_cells(
    meta: Mapping[str, Any],
    df_slate: pl.DataFrame,
    *,
    panel_v1_path: Path = DEFAULT_PANEL_V1,
    queries_path: Path = DEFAULT_QUERIES,
    v13_path: Path = DEFAULT_V13_REPLAY,
) -> dict[str, list[str]]:
    """Build all 7 Rule-1 cells + `cho_only` + `v13_C2` (`all/sf/sf_no_c1`) + `overall_915q`."""
    uids = [str(u) for u in meta.get("uids_all", df_slate["query_id"].unique().to_list())]
    slices = meta.get("slices_uids", {})
    c3_slices = meta.get("c3_slices_uids", {})
    is_c3_meta = meta.get("uid_is_c3_query", {})

    meta_of: dict[str, dict[str, Any]] = {}
    if panel_v1_path.is_file():
        pv = pl.read_parquet(panel_v1_path).filter(pl.col("query_id").is_in(uids)).unique("query_id", keep="first")
        meta_of = {str(r["query_id"]): r for r in pv.iter_rows(named=True)}

    np_low: list[str] = []
    np_high: list[str] = []
    cho: list[str] = []
    tan: dict[str, float] = {}
    if meta_of:
        for u in uids:
            r = meta_of.get(u)
            if r is None:
                continue
            is_c3_u = bool(r.get("is_c3_query", is_c3_meta.get(u, False)))
            if r.get("truth_in_np_db") and not is_c3_u:
                (np_high if r.get("truth_has_lit") else np_low).append(u)
            if CHO_RE.match(str(r.get("formula") or "").strip()):
                cho.append(u)
            tan[u] = float(r.get("max_tan_to_lib") or 0.0)
    else:
        # Synthetic / standalone fallback when panel_v1 parquet isn't present.
        for (u_raw,), g in df_slate.filter(pl.col("is_true") == 1).group_by("query_id", maintain_order=False):
            u = str(u_raw)
            if CHO_RE.match(str(g["formula"][0] or "").strip()):
                cho.append(u)

    h550 = [str(u) for u in slices.get("non_mh_and_heavy550", [])]
    c3_238 = (
        [u for u in uids if bool(meta_of[u].get("is_c3_query", False))]
        if (meta_of and len(meta_of) == len(uids))
        else [str(u) for u in c3_slices.get("combined_c3", [u for u in uids if is_c3_meta.get(u, False)])]
    )

    v13_c2: list[str] = []
    if queries_path.is_file() and v13_path.is_file() and all(":" in u for u in uids):
        q = pl.read_parquet(queries_path, columns=["mol_id", "cls"]).with_row_index("qid")
        qid_of = dict(zip(q["mol_id"].to_list(), q["qid"].to_list(), strict=True))
        rep = pl.read_parquet(v13_path, columns=["qid", "cls"])
        by_qid = {int(r["qid"]): str(r["cls"]) for r in rep.iter_rows(named=True)}
        for u in uids:
            mid = _mol_id_from_uid(u)
            if mid in qid_of and by_qid.get(qid_of[mid]) == "C2":
                v13_c2.append(u)
    else:
        v13_c2 = [str(u) for u in slices.get("pure_c2", uids)]

    # v13_C2_sf and v13_C2_sf_no_c1 breakdowns.
    c2_set = set(v13_c2)
    c1_col = "c1_sim_max" if "c1_sim_max" in df_slate.columns else ("s_c1" if "s_c1" in df_slate.columns else None)
    v13_c2_sf: list[str] = []
    v13_c2_sf_no_c1: list[str] = []
    for (u_raw,), g in df_slate.filter(pl.col("query_id").is_in(list(c2_set))).group_by("query_id", maintain_order=False):
        u = str(u_raw)
        tr = g.filter(pl.col("is_true") == 1)
        if tr.height == 0:
            continue
        tf = str(tr["formula"][0] or "")
        sf_g = g.filter(pl.col("formula") == tf)
        if sf_g.height >= 2:
            v13_c2_sf.append(u)
            max_c1 = float(sf_g[c1_col].fill_null(0.0).max() or 0.0) if c1_col else 0.0
            if max_c1 <= 0.0:
                v13_c2_sf_no_c1.append(u)

    return {
        "np250": [str(u) for u in slices.get("timstof_np_250", [])],
        "np_lowlit": np_low,
        "np_highlit": np_high,
        "heavy550_notwin": [u for u in h550 if tan.get(u, 0.0) < 0.99],
        "pub": [str(u) for u in slices.get("writer_unexposed_pub", [])],
        "e180": [str(u) for u in slices.get("e180_clean", [])],
        "c3": c3_238,
        "cho_only": cho,
        "v13_C2": v13_c2,
        "v13_C2_sf": v13_c2_sf,
        "v13_C2_sf_no_c1": v13_c2_sf_no_c1,
        "overall_915q": [str(u) for u in slices.get("overall_915q", uids)],
        "all_1012": uids,
    }


def evaluate_score_columns_on_panel(
    df: pl.DataFrame,
    *,
    baseline_col: str,
    candidate_cols: Sequence[str],
    cells: Mapping[str, Sequence[str]],
    uid_to_fam: Mapping[str, str],
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Compare each candidate score column against `baseline_col` across all cells with family-cluster CIs."""
    uids_all = list(cells.get("all_1012", df["query_id"].unique().to_list()))
    base_m = compute_query_rr_and_sf_metrics(df, baseline_col, uids_all=uids_all)

    def _summarize_sf(m: Mapping[str, dict[str, float]], uids: Sequence[str]) -> dict[str, Any]:
        wins = [m["sf_win"][u] for u in uids if u in m["sf_win"]]
        margs = [m["sf_margin"][u] for u in uids if u in m["sf_margin"]]
        return {
            "n_sf": len(wins),
            "sf_truth_wins_rate": round(float(np.mean(wins)), 4) if wins else 0.0,
            "sf_median_margin": round(float(np.median(margs)), 4) if margs else 0.0,
            "sf_mean_margin": round(float(np.mean(margs)), 4) if margs else 0.0,
        }

    report: dict[str, Any] = {
        "baseline_col": baseline_col,
        "baseline_sf_overall": _summarize_sf(base_m, uids_all),
        "arms": {},
    }
    for col in candidate_cols:
        cand_m = compute_query_rr_and_sf_metrics(df, col, uids_all=uids_all)
        cell_res: dict[str, Any] = {}
        for cname in REPORT_CELLS:
            c_uids = list(cells.get(cname, ()))
            cell_res[cname] = {
                "mrr25": paired_family_bootstrap(base_m["rr"], cand_m["rr"], c_uids, uid_to_fam, n_boot=n_boot, seed=seed),
                "hit1": paired_family_bootstrap(base_m["h1"], cand_m["h1"], c_uids, uid_to_fam, n_boot=n_boot, seed=seed),
                "sf_win": paired_family_bootstrap(base_m["sf_win"], cand_m["sf_win"], c_uids, uid_to_fam, n_boot=n_boot, seed=seed),
                "sf_margin_mean": paired_family_bootstrap(base_m["sf_margin"], cand_m["sf_margin"], c_uids, uid_to_fam, n_boot=n_boot, seed=seed),
                "sf_summary": _summarize_sf(cand_m, c_uids),
            }
        report["arms"][col] = {
            "sf_overall": _summarize_sf(cand_m, uids_all),
            "cells": cell_res,
        }
    return report


# ---------------------------------------------------------------------------
# 3. Pretrain OOF Margin & Fold-Parity Check (`--check-oof-margin-pack`)
# ---------------------------------------------------------------------------


def _shard_fold_group(path: Path) -> str:
    stem = path.stem
    if stem.endswith("-f0") or stem.endswith("-f1"):
        return "foldA"
    if stem.endswith("-f2") or stem.endswith("-f3"):
        return "foldB"
    raise ValueError(f"Expected pretrain shard suffix -f0/-f1/-f2/-f3, got {path.name!r}")


def summarize_oof_fold_parity(
    metrics_foldA: Mapping[str, dict[str, float]],
    metrics_foldB: Mapping[str, dict[str, float]],
    *,
    is_metrics: Mapping[str, dict[str, float]] | None = None,
    oos_sub_metrics: Mapping[str, dict[str, float]] | None = None,
    max_is_oos_ratio: float = 1.2,
) -> dict[str, Any]:
    """Summarize foldA vs foldB OOF same-formula truth-wins, median margin, and IS/OOS parity gate."""
    def _fold_stats(m: Mapping[str, dict[str, float]]) -> dict[str, Any]:
        rr = list(m["rr"].values())
        h1 = list(m["h1"].values())
        sw = list(m["sf_win"].values())
        sm = list(m["sf_margin"].values())
        return {
            "n_bags": len(rr),
            "n_sf_bags": len(sw),
            "mrr25": round(float(np.mean(rr)), 4) if rr else 0.0,
            "top1": round(float(np.mean(h1)), 4) if h1 else 0.0,
            "sf_truth_wins_rate": round(float(np.mean(sw)), 4) if sw else 0.0,
            "sf_median_margin": round(float(np.median(sm)), 4) if sm else 0.0,
            "sf_mean_margin": round(float(np.mean(sm)), 4) if sm else 0.0,
        }

    sA = _fold_stats(metrics_foldA)
    sB = _fold_stats(metrics_foldB)
    mA = abs(float(sA["sf_median_margin"]))
    mB = abs(float(sB["sf_median_margin"]))
    margin_ratio = (max(mA, mB) / max(min(mA, mB), 1e-6)) if (mA > 0 and mB > 0) else 1.0
    win_diff = abs(float(sA["sf_truth_wins_rate"]) - float(sB["sf_truth_wins_rate"]))

    out: dict[str, Any] = {
        "foldA_oof": sA,
        "foldB_oof": sB,
        "foldA_vs_foldB_margin_ratio": round(float(margin_ratio), 4),
        "foldA_vs_foldB_win_abs_diff": round(float(win_diff), 4),
        "fold_parity_pass": bool(margin_ratio <= max_is_oos_ratio and win_diff <= 0.05),
    }
    if is_metrics is not None and oos_sub_metrics is not None:
        s_is = _fold_stats(is_metrics)
        s_oos = _fold_stats(oos_sub_metrics)
        is_m = float(s_is["sf_median_margin"])
        oos_m = float(s_oos["sf_median_margin"])
        is_oos_m_ratio = (is_m / max(oos_m, 1e-6)) if (oos_m > 0.0 and is_m > 0.0) else float("nan")
        is_oos_w_ratio = (
            float(s_is["sf_truth_wins_rate"]) / max(float(s_oos["sf_truth_wins_rate"]), 1e-6)
            if float(s_oos["sf_truth_wins_rate"]) > 0.0
            else float("nan")
        )
        out["is_vs_oos"] = {
            "in_sample": s_is,
            "out_of_sample": s_oos,
            "margin_ratio": round(is_oos_m_ratio, 4) if math.isfinite(is_oos_m_ratio) else None,
            "win_ratio": round(is_oos_w_ratio, 4) if math.isfinite(is_oos_w_ratio) else None,
            "pass_le_1p2": bool(math.isfinite(is_oos_m_ratio) and is_oos_m_ratio <= float(max_is_oos_ratio)),
        }
    return out


def run_oof_margin_pack_check(
    pretrain_dir: Path,
    foldA_ckpt: Path,
    foldB_ckpt: Path,
    *,
    n_shards: int = 60,
    is_oos_shards: int = 8,
    top_k: int = 128,
    seed: int = 42,
    device: torch.device,
    workers: int = 4,
    pair_budget: int | None = None,
    max_peaks: int = 128,
    skip_oof_check: bool = False,
) -> dict[str, Any]:
    """Sample `n_shards` balanced pretrain shards and check foldA/foldB OOF parity + IS/OOS ratio."""
    if not skip_oof_check:
        verify_oof_ckpt_excluded_folds(foldA_ckpt, {0, 1})
        verify_oof_ckpt_excluded_folds(foldB_ckpt, {2, 3})

    slates_dir = pretrain_dir / "slates" if (pretrain_dir / "slates").is_dir() else pretrain_dir
    queries_dir = pretrain_dir / "queries"
    all_parts = sorted(slates_dir.glob("part-*.parquet"))
    parts_A = [p for p in all_parts if _shard_fold_group(p) == "foldA"]
    parts_B = [p for p in all_parts if _shard_fold_group(p) == "foldB"]
    rng = random.Random(int(seed))
    rng.shuffle(parts_A)
    rng.shuffle(parts_B)
    half = max(1, int(n_shards) // 2)
    sel_A = sorted(parts_A[:half])
    sel_B = sorted(parts_B[: max(1, int(n_shards) - len(sel_A))])

    def _load_parts(parts: Sequence[Path]) -> tuple[pl.DataFrame, dict[str, list[ServeScanRecord]]]:
        dfs: list[pl.DataFrame] = []
        q_scans: dict[str, list[ServeScanRecord]] = {}
        for p in parts:
            cols = set(pl.read_parquet_schema(p).keys())
            want = ["query_id", "metric_key", "smiles", "formula", "is_true", "s_ret"]
            for opt in ("is_alt_precursor_hyp", "hyp_adduct"):
                if opt in cols:
                    want.append(opt)
            sl = (
                pl.read_parquet(p, columns=want)
                .unique(subset=["query_id", "metric_key"], keep="first")
                .with_columns(pl.col("s_ret").cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).alias("_s1"))
                .sort(["query_id", "_s1", "metric_key"], descending=[False, True, False])
                .group_by("query_id", maintain_order=True)
                .head(int(top_k))
                .drop("_s1")
            )
            dfs.append(sl)
            qp = queries_dir / p.name
            qdf = pl.read_parquet(
                qp,
                columns=["query_id", "scan_raw_mzs", "scan_raw_ints", "scan_precursor_mz", "scan_adduct", "scan_ce", "scan_instrument"],
            )
            for r in qdf.iter_rows(named=True):
                q_scans[str(r["query_id"])] = _scans_from_query_row(r)
        return pl.concat(dfs, rechunk=True) if dfs else pl.DataFrame(), q_scans

    df_A, scans_A = _load_parts(sel_A)
    df_B, scans_B = _load_parts(sel_B)

    all_smis = sorted(set(df_A["smiles"].drop_nulls().to_list()) | set(df_B["smiles"].drop_nulls().to_list()))
    mc = mol_cache()
    uniq_mol_idx = np.asarray(
        featurise.ensure(pl.Series("smiles", all_smis, dtype=pl.String), {"molstore": mc}, workers=max(1, min(workers, 8)))["molstore"],
        dtype=np.int64,
    )
    smi_to_mc = dict(zip(all_smis, uniq_mol_idx.tolist(), strict=True))
    ms_heavy = Heavy3CutMolStore(mc, max_cache_bytes=256 << 20)

    def _score_df(ckpt: Path, df_in: pl.DataFrame, scans_map: Mapping[str, list[ServeScanRecord]]) -> pl.DataFrame:
        key_cols = ["query_id", "metric_key", "smiles"]
        for opt in ("is_alt_precursor_hyp", "hyp_adduct"):
            if opt in df_in.columns:
                key_cols.append(opt)
        uniq = df_in.select(key_cols).unique(subset=["query_id", "metric_key"], keep="first")
        ll = score_dedup_pairs_with_ckpt(
            ckpt, uniq, scans_map, q_key_col="query_id", smi_to_mc=smi_to_mc,
            ms_heavy=ms_heavy, device=device, pair_budget=pair_budget, max_peaks=max_peaks, workers=workers,
        )
        sc_df = uniq.select(["query_id", "metric_key"]).with_columns(pl.Series("ll_fwd", ll))
        return df_in.join(sc_df, on=["query_id", "metric_key"], how="left")

    scored_A = _score_df(foldA_ckpt, df_A, scans_A)
    scored_B = _score_df(foldB_ckpt, df_B, scans_B)
    mA = compute_query_rr_and_sf_metrics(scored_A, "ll_fwd")
    mB = compute_query_rr_and_sf_metrics(scored_B, "ll_fwd")

    is_m = None
    oos_sub_m = None
    if int(is_oos_shards) > 0 and sel_A and sel_B:
        k_half = max(1, int(is_oos_shards) // 2)
        sub_A_qids = set(pl.concat([pl.read_parquet(p, columns=["query_id"]) for p in sel_A[:k_half]])["query_id"].unique().to_list())
        sub_B_qids = set(pl.concat([pl.read_parquet(p, columns=["query_id"]) for p in sel_B[:k_half]])["query_id"].unique().to_list())
        df_sub_A = df_A.filter(pl.col("query_id").is_in(list(sub_A_qids)))
        df_sub_B = df_B.filter(pl.col("query_id").is_in(list(sub_B_qids)))
        # Score fold 0,1 with foldB (IN-SAMPLE) and fold 2,3 with foldA (IN-SAMPLE)
        is_A = _score_df(foldB_ckpt, df_sub_A, scans_A)
        is_B = _score_df(foldA_ckpt, df_sub_B, scans_B)
        is_df = pl.concat([is_A, is_B], rechunk=True)
        oos_df = pl.concat([
            scored_A.filter(pl.col("query_id").is_in(list(sub_A_qids))),
            scored_B.filter(pl.col("query_id").is_in(list(sub_B_qids))),
        ], rechunk=True)
        is_m = compute_query_rr_and_sf_metrics(is_df, "ll_fwd")
        oos_sub_m = compute_query_rr_and_sf_metrics(oos_df, "ll_fwd")

    return {
        "n_shards_foldA": len(sel_A),
        "n_shards_foldB": len(sel_B),
        **summarize_oof_fold_parity(mA, mB, is_metrics=is_m, oos_sub_metrics=oos_sub_m),
    }


# ---------------------------------------------------------------------------
# 4. Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone GPU evaluation of Forward-v10 2-fold OOF vs Forward-v8")
    ap.add_argument("--foldA-ckpt", type=Path, required=True, help="Forward-v10 foldA checkpoint (excludes folds 0,1)")
    ap.add_argument("--foldB-ckpt", type=Path, required=True, help="Forward-v10 foldB checkpoint (excludes folds 2,3)")
    ap.add_argument("--slate-root", type=Path, default=DEFAULT_SLATE_ROOT, help="Panel slate root containing eval_1012 / eval_1012_v13cond")
    ap.add_argument("--splits", nargs="+", default=["eval_1012", "eval_1012_v13cond"], help="Panel splits to evaluate")
    ap.add_argument("--v8-ckpt", type=Path, default=DEFAULT_V8_CKPT, help="Forward-v8 checkpoint (used if --v8-scores-dir lacks parquet)")
    ap.add_argument("--v8-scores-dir", type=Path, default=DEFAULT_V8_RUN_ROOT, help="Dir containing fwd_v8_3dom_<split>.parquet")
    ap.add_argument("--check-oof-margin-pack", type=Path, default=None, help="Optional pretrain_slates dir for foldA vs foldB OOF margin parity check")
    ap.add_argument("--n-oof-shards", type=int, default=60, help="Number of pretrain shards for OOF margin parity check")
    ap.add_argument("--is-oos-shards", type=int, default=8, help="Subset of shards to also score in-sample for IS/OOS <= 1.2 check")
    ap.add_argument("--out-json", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--save-scores-dir", type=Path, default=None, help="Optional dir to save scored parquets per split")
    ap.add_argument("--max-peaks", type=int, default=128)
    ap.add_argument("--pair-budget", type=int, default=None)
    ap.add_argument("--chunk-queries", type=int, default=480)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-oof-check", action="store_true", help="Skip fail-closed OOF config verification (tests only)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        use_expandable_segments()
    workers = args.workers if args.workers > 0 else max(1, min(compile_cache.grant(), 8))

    if not args.skip_oof_check:
        verify_oof_ckpt_excluded_folds(args.foldA_ckpt, {0, 1})
        verify_oof_ckpt_excluded_folds(args.foldB_ckpt, {2, 3})

    report: dict[str, Any] = {
        "foldA_ckpt": str(args.foldA_ckpt),
        "foldB_ckpt": str(args.foldB_ckpt),
        "device": str(device),
        "splits": {},
    }

    mc = mol_cache()
    ms_heavy = Heavy3CutMolStore(mc, max_cache_bytes=384 << 20)
    w1_q = read_queries(DEFAULT_QUERIES)
    mid_to_sids = {int(r["mol_id"]): [int(x) for x in r["spectra"]] for r in w1_q.iter_rows(named=True)}
    sstore = SpectrumStore(DATA / "corpus/spectra_store")

    for split in args.splits:
        sub_dir = args.slate_root / split
        cands_p = sub_dir / "assembled_candidates.parquet"
        meta_p = sub_dir / "panel_meta.json"
        if not cands_p.is_file():
            raise FileNotFoundError(f"Missing {cands_p}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        schema = set(pl.read_parquet_schema(cands_p).keys())
        read_cols = ["query_id", "mol_id", "metric_key", "smiles", "formula", "is_true"]
        for opt in ("is_alt_precursor_hyp", "hyp_adduct", "c1_sim_max", "s_c1"):
            if opt in schema:
                read_cols.append(opt)
        df = pl.read_parquet(cands_p, columns=read_cols).unique(subset=["query_id", "metric_key"], keep="first")

        # Deduplicate unique (mol_id, smiles, eff_cand_adduct) across all queries in this split!
        df = df.with_columns(
            (
                pl.when((pl.col("is_alt_precursor_hyp").fill_null(0) != 0) & pl.col("hyp_adduct").is_not_null())
                .then(pl.col("hyp_adduct").cast(pl.String))
                .otherwise(pl.lit(""))
                if ("is_alt_precursor_hyp" in df.columns and "hyp_adduct" in df.columns)
                else pl.lit("")
            ).alias("_eff_adduct")
        )
        uniq_cols = ["mol_id", "smiles", "_eff_adduct"]
        if "is_alt_precursor_hyp" in df.columns and "hyp_adduct" in df.columns:
            uniq_cols.extend(["is_alt_precursor_hyp", "hyp_adduct"])
        uniq_pairs = df.select(uniq_cols).unique(subset=["mol_id", "smiles", "_eff_adduct"], keep="first").sort(["mol_id", "smiles", "_eff_adduct"])

        all_mids = sorted(uniq_pairs["mol_id"].unique().to_list())
        mid_to_scans = {mid: _scans_from_store(sstore, mid_to_sids[mid]) for mid in all_mids}

        uniq_smis = uniq_pairs["smiles"].drop_nulls().unique().to_list()
        uniq_mc_idx = np.asarray(
            featurise.ensure(pl.Series("smiles", uniq_smis, dtype=pl.String), {"molstore": mc}, workers=workers)["molstore"],
            dtype=np.int64,
        )
        smi_to_mc = dict(zip(uniq_smis, uniq_mc_idx.tolist(), strict=True))
        if len(uniq_mc_idx) and int(uniq_mc_idx.max()) >= len(ms_heavy):
            ms_heavy = Heavy3CutMolStore(mc, max_cache_bytes=384 << 20)

        t_s = time.perf_counter()
        ll_A = score_dedup_pairs_with_ckpt(
            args.foldA_ckpt, uniq_pairs, mid_to_scans, q_key_col="mol_id", smi_to_mc=smi_to_mc,
            ms_heavy=ms_heavy, device=device, pair_budget=args.pair_budget, max_peaks=args.max_peaks,
            workers=workers, chunk_queries=args.chunk_queries,
        )
        ll_B = score_dedup_pairs_with_ckpt(
            args.foldB_ckpt, uniq_pairs, mid_to_scans, q_key_col="mol_id", smi_to_mc=smi_to_mc,
            ms_heavy=ms_heavy, device=device, pair_budget=args.pair_budget, max_peaks=args.max_peaks,
            workers=workers, chunk_queries=args.chunk_queries,
        )
        ll_ens = 0.5 * (ll_A + ll_B)

        v10_df = uniq_pairs.select(["mol_id", "smiles", "_eff_adduct"]).with_columns(
            pl.Series("ll_v10_foldA", ll_A),
            pl.Series("ll_v10_foldB", ll_B),
            pl.Series("ll_v10_ens", ll_ens),
        )
        joined = df.join(v10_df, on=["mol_id", "smiles", "_eff_adduct"], how="left")

        # Load existing Forward-v8 scores or score on GPU if absent.
        v8_pq = (args.v8_scores_dir / f"fwd_v8_3dom_{split}.parquet") if args.v8_scores_dir else None
        if v8_pq is not None and v8_pq.is_file():
            v8_df = pl.read_parquet(v8_pq, columns=["mol_id", "metric_key", "ll_fwd_sum"]).rename({"ll_fwd_sum": "ll_v8"})
            joined = joined.join(v8_df, on=["mol_id", "metric_key"], how="left")
        else:
            ll_v8 = score_dedup_pairs_with_ckpt(
                args.v8_ckpt, uniq_pairs, mid_to_scans, q_key_col="mol_id", smi_to_mc=smi_to_mc,
                ms_heavy=ms_heavy, device=device, pair_budget=args.pair_budget, max_peaks=args.max_peaks,
                workers=workers, chunk_queries=args.chunk_queries,
            )
            v8_tmp = uniq_pairs.select(["mol_id", "smiles", "_eff_adduct"]).with_columns(pl.Series("ll_v8", ll_v8))
            joined = joined.join(v8_tmp, on=["mol_id", "smiles", "_eff_adduct"], how="left")

        if args.save_scores_dir is not None:
            args.save_scores_dir.mkdir(parents=True, exist_ok=True)
            joined.drop("_eff_adduct").write_parquet(args.save_scores_dir / f"fwd_v10_oof2fold_{split}.parquet")

        cells = build_eval_panel_cells(meta, joined)
        uid_to_fam = {str(k): str(v) for k, v in meta.get("uid_to_family", {}).items()}
        split_rep = evaluate_score_columns_on_panel(
            joined,
            baseline_col="ll_v8",
            candidate_cols=["ll_v10_foldA", "ll_v10_foldB", "ll_v10_ens"],
            cells=cells,
            uid_to_fam=uid_to_fam,
            n_boot=args.n_boot,
        )
        split_rep["n_unique_pairs"] = int(uniq_pairs.height)
        split_rep["wall_s"] = round(time.perf_counter() - t_s, 2)
        report["splits"][split] = split_rep

        ens_cells = split_rep["arms"]["ll_v10_ens"]["cells"]
        print(
            f"[eval_v10:{split}] pairs={uniq_pairs.height} ({split_rep['wall_s']}s) | "
            f"overall_915q: v8={ens_cells['overall_915q']['mrr25']['mean_a']:.4f} -> "
            f"v10_ens={ens_cells['overall_915q']['mrr25']['mean_b']:.4f} "
            f"(d={ens_cells['overall_915q']['mrr25']['delta']:+.4f} "
            f"[{ens_cells['overall_915q']['mrr25']['ci_lo']:+.4f}, {ens_cells['overall_915q']['mrr25']['ci_hi']:+.4f}]) | "
            f"v13_C2={ens_cells['v13_C2']['mrr25']['mean_b']:.4f} (d={ens_cells['v13_C2']['mrr25']['delta']:+.4f}) | "
            f"sf_wins={split_rep['arms']['ll_v10_ens']['sf_overall']['sf_truth_wins_rate']:.4f} "
            f"med_margin={split_rep['arms']['ll_v10_ens']['sf_overall']['sf_median_margin']:.3f}",
            flush=True,
        )

    if args.check_oof_margin_pack is not None:
        report["oof_margin_parity"] = run_oof_margin_pack_check(
            args.check_oof_margin_pack,
            args.foldA_ckpt,
            args.foldB_ckpt,
            n_shards=args.n_oof_shards,
            is_oos_shards=args.is_oos_shards,
            device=device,
            workers=workers,
            pair_budget=args.pair_budget,
            max_peaks=args.max_peaks,
            skip_oof_check=bool(args.skip_oof_check),
        )
        print(f"[eval_v10:oof_parity] {json.dumps(report['oof_margin_parity'])}", flush=True)

    report["total_wall_s"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval_v10] Wrote {args.out_json} in {report['total_wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
