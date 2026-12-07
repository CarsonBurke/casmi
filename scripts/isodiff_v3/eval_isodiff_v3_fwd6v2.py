#!/usr/bin/env python3
"""Gate 1, Gate 2, & Stage-A Finalist Export for `IsoDiff-v3-Fwd6v2`.

Scores Top-K (`K=16` default) Stage-A finalists (`DB + SA_edit + SA_wri`) across all 5 canonical
slates (`w1`, `h1`, `np500`, `sg_right`, `sg_perm`) using 100% H2-alias-clean `IsoDiff-v3-Fwd6v2`
in FP16 micro-batches, measuring:
  - Gate 1: Standalone Top-K MRR & Pairwise AUC vs frozen `Forward-v6b-v2` LCE across
            `W1 ALL`, `W1 C2`, `W1 C3`, `W1 EnvNP`, `W1 0%-CE`, `H1`, `NP500` (ALL/DP/Na+/0%-CE),
            PLUS exact rescue rate on `W1 C2` all-5-engine misses!
  - Gate 2: Standalone SwapGuard (`sg_right` vs registered `sg_perm`: `perm_mrr`, `med_rho`,
            `|delta|` suppression ratio, `diff_frac > 0.99`).
  - `2xT4` FP16 Serving Contract: Peak FP16 VRAM and projected `2,000q` wall time.
  - Gate 3 Export: Writes `{w1,h1,np500,sg_right,sg_perm}.parquet` (`isodiff_v3_{delta,score,gate}`)
            and merges them with `equal_stagea_su33_sdelta_v2_20261206/export` for `Issuer v3.2 + 5-Eng`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import usage  # noqa: E402
from casmi.e2s.kpack import GatheredStore  # noqa: E402
from casmi.isodiff_v3.fwd6v2 import DEFAULT_EPOCH_V2_REL, DEFAULT_FWD6V2_REL  # noqa: E402
from casmi.isodiff_v3.infer_fwd6v2 import IsoDiffV3Fwd6v2Scorer, load_isodiff_v3_fwd6v2  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.specduel.infer import build_full_spectra  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from scripts.isodiff_v2.eval_isodiff_v2 import _cap_scans, _pairwise_auc  # noqa: E402
from scripts.specworld.score_equal_stagea_fwd6v2 import (  # noqa: E402
    DEFAULT_SU33_SDELTA_DIR,
    EXPECTED_SG_PERM_SHA256,
    _load_panel_spectrum_store,
    verify_sg_perm_vs_right,
)
from scripts.specworld.score_equal_stagea_physics import (  # noqa: E402
    CLEAN_SLATES_DIR,
    ENRICHED_SLATES_DIR,
    PANELS,
    _load_stagea_candidates,
)

DATA = _DATA_ROOT / "data"
RUNS = _DATA_ROOT / "runs"
FWD6V2_SCORES_DIR = DATA / "tmp/equal_stagea_fwd6v2_20261206/fwd6v2_scores"
E2E_EQ_DIR = DATA / "tmp/equal_sawri_e2e_20261206/export"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _standalone_metrics(df: pl.DataFrame, score_cols: tuple[str, ...] = ("fwd6_ll", "isodiff_v3_delta", "isodiff_v3_score")) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in score_cols:
        if col not in df.columns:
            continue
        aucs, mrrs, t1s = [], [], []
        for _, g in df.group_by("qid", maintain_order=True):
            t = g["is_true"].to_numpy().astype(bool)
            if not t.any() or t.all():
                continue
            sc = g[col].to_numpy().astype(np.float64)
            auc = _pairwise_auc(sc, t)
            if auc is not None:
                aucs.append(auc)
            order = np.lexsort((g["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
            rk = int(np.flatnonzero(t[order])[0]) + 1
            mrrs.append(1.0 / rk)
            t1s.append(1.0 if rk == 1 else 0.0)
        out[col] = {
            "n_comp": len(mrrs),
            "pair_auc": round(float(np.mean(aucs)), 5) if aucs else float("nan"),
            "mrr": round(float(np.mean(mrrs)), 5) if mrrs else float("nan"),
            "top1": round(float(np.mean(t1s)), 5) if t1s else float("nan"),
        }
    return out


def _score_stagea_panel(
    panel: str,
    scorer: IsoDiffV3Fwd6v2Scorer,
    mc,
    mol_store: MolStore,
    *,
    top_k: int = 16,
    max_scans: int = 16,
    fixed_topk_pairs: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Score Top-K Stage-A finalists on `panel`, returning `(full_scores_df, topk_scored_df, timing)`.

    When `fixed_topk_pairs` (columns `qid`, `ik14`) is provided (e.g. for `sg_perm` using `sg_right`'s
    exact candidate slates), scores the exact same candidate slates for apples-to-apples SwapGuard!
    """
    t0 = time.monotonic()
    stagea = _load_stagea_candidates(panel)  # (qid, ik14, smiles, ...)
    # Join fwd6v2_lce_bilat to select purely physics-ranked Top-K finalists per query
    fwd6_p = FWD6V2_SCORES_DIR / f"{panel}.parquet"
    if not fwd6_p.is_file():
        raise FileNotFoundError(f"Missing fwd6v2 scores parquet: {fwd6_p}")
    fwd6_df = pl.read_parquet(fwd6_p, columns=["qid", "ik14", "fwd6v2_lce_bilat"])
    work = stagea.join(fwd6_df, on=["qid", "ik14"], how="left")
    if work["fwd6v2_lce_bilat"].null_count() > 0:
        work = work.with_columns(pl.col("fwd6v2_lce_bilat").fill_null(-1e9))

    work = work.with_row_index("__rid")
    if fixed_topk_pairs is not None:
        topk_df = work.join(fixed_topk_pairs.select("qid", "ik14").unique(), on=["qid", "ik14"], how="inner").sort(
            ["qid", "ik14"]
        )
    else:
        # Select Top-K per query strictly by fwd6v2_lce_bilat (tie-broken by ik14 -> deterministic & zero-prior)
        topk_df = (
            work.sort(["qid", "fwd6v2_lce_bilat", "ik14"], descending=[False, True, False])
            .group_by("qid", maintain_order=True)
            .head(top_k)
        )

    # Map unique SMILES in topk_df to MolStore indices via mol_cache (zero RDKit!)
    uniq_smis = topk_df["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
    ms_to_local = {int(r): loc_i for loc_i, r in enumerate(uniq_mc)}
    smi_to_ms_idx = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))
    gathered = GatheredStore(mol_store, uniq_mc)

    q_to_sps, raw_store, q_path = _load_panel_spectrum_store(panel)
    if panel == "sg_perm":
        actual_sg_sha = _sha256_file(q_path)
        if actual_sg_sha != EXPECTED_SG_PERM_SHA256:
            raise RuntimeError(f"FAIL-CLOSED sg_perm donor SHA mismatch: {actual_sg_sha} != {EXPECTED_SG_PERM_SHA256}")

    qids_present = topk_df["qid"].unique(maintain_order=True).to_list()
    q_scans = {int(q): _cap_scans(q_to_sps.get(int(q), []), raw_store, max_scans=max_scans) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    # Prepare bags
    bags: list[tuple[np.ndarray, np.ndarray]] = []
    bag_rids: list[np.ndarray] = []
    bag_qids: list[int] = []
    for (qid,), grp in topk_df.group_by("qid", maintain_order=True):
        q_int = int(qid)
        rids = grp["__rid"].to_numpy()
        smis = grp["smiles"].to_list()
        loc_rows = [ms_to_local[int(smi_to_ms_idx[s])] for s in smis if smi_to_ms_idx.get(s) is not None and int(smi_to_ms_idx[s]) in ms_to_local]
        keep_mask = [smi_to_ms_idx.get(s) is not None and int(smi_to_ms_idx[s]) in ms_to_local for s in smis]
        rids_ok = rids[np.asarray(keep_mask, dtype=bool)]
        sc_slots = np.asarray([scan_to_slot[s] for s in q_scans.get(q_int, []) if s in scan_to_slot], dtype=np.int64)
        if len(loc_rows) >= 2 and len(sc_slots) >= 1:
            bags.append((np.asarray(loc_rows, dtype=np.int64), sc_slots))
            bag_rids.append(rids_ok)
            bag_qids.append(q_int)

    t_gpu0 = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    bag_outs = scorer.score_bags(gathered, packed_spectra, bags, max_k=top_k)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gpu_s = time.monotonic() - t_gpu0

    n_all = work.height
    iso_delta = np.zeros(n_all, dtype=np.float64)
    iso_score = work["fwd6v2_lce_bilat"].to_numpy().astype(np.float64).copy()
    iso_gate = np.zeros(n_all, dtype=np.float64)
    fwd6_ll = work["fwd6v2_lce_bilat"].to_numpy().astype(np.float64).copy()

    # Fill scored Top-K rows on the same uncentered scale as fwd6v2_lce_bilat (zero scale-jump at K=16!)
    qid_to_gate: dict[int, float] = {}
    for q_int, rids_ok, out in zip(bag_qids, bag_rids, bag_outs, strict=True):
        iso_delta[rids_ok] = out["delta_score"]
        iso_score[rids_ok] = fwd6_ll[rids_ok] + out["delta_score"]
        iso_gate[rids_ok] = out["gate"]
        fwd6_ll[rids_ok] = out["LL"]
        qid_to_gate[q_int] = out["gate"]

    full_out = work.select("qid", "ik14").with_columns(
        pl.Series("isodiff_v3_delta", iso_delta, dtype=pl.Float64),
        pl.Series("isodiff_v3_score", iso_score, dtype=pl.Float64),
        pl.Series("isodiff_v3_gate", iso_gate, dtype=pl.Float64),
    )

    topk_rids = topk_df["__rid"].to_numpy()
    topk_eval = topk_df.select("qid", "ik14").with_columns(
        pl.Series("fwd6_ll", fwd6_ll[topk_rids], dtype=pl.Float64),
        pl.Series("isodiff_v3_delta", iso_delta[topk_rids], dtype=pl.Float64),
        pl.Series("isodiff_v3_score", iso_score[topk_rids], dtype=pl.Float64),
        pl.Series("isodiff_v3_gate", iso_gate[topk_rids], dtype=pl.Float64),
    )

    timing = {
        "panel": panel,
        "n_rows_all": int(n_all),
        "n_queries": int(len(qids_present)),
        "n_bags_scored": int(len(bags)),
        "gpu_s": round(gpu_s, 2),
        "wall_s": round(time.monotonic() - t0, 2),
        "proj_2000q_2xt4_min": round((gpu_s / max(1, len(qids_present))) * 2000.0 * 2.5 / 60.0, 3),
    }
    return full_out, topk_eval, timing


def _score_fixed_roster_under_panel_spectra(
    roster_df: pl.DataFrame,
    spectra_panel: str,
    scorer: IsoDiffV3Fwd6v2Scorer,
    mc,
    mol_store: MolStore,
    *,
    top_k: int = 16,
    max_scans: int = 16,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score an EXACT fixed `(qid, ik14, smiles)` candidate roster under `spectra_panel`'s spectra.

    Never inner-joins another panel's candidate table and never zero-fills missing candidates:
    every query in `roster_df` is scored on the exact same candidates for apples-to-apples SwapGuard.
    """
    t0 = time.monotonic()
    work = roster_df.select("qid", "ik14", "smiles").with_row_index("__rid")
    uniq_smis = work["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
    ms_to_local = {int(r): loc_i for loc_i, r in enumerate(uniq_mc)}
    smi_to_ms_idx = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))
    gathered = GatheredStore(mol_store, uniq_mc)

    q_to_sps, raw_store, q_path = _load_panel_spectrum_store(spectra_panel)
    if spectra_panel == "sg_perm":
        actual_sg_sha = _sha256_file(q_path)
        if actual_sg_sha != EXPECTED_SG_PERM_SHA256:
            raise RuntimeError(f"FAIL-CLOSED sg_perm donor SHA mismatch: {actual_sg_sha} != {EXPECTED_SG_PERM_SHA256}")

    qids_present = work["qid"].unique(maintain_order=True).to_list()
    q_scans = {int(q): _cap_scans(q_to_sps.get(int(q), []), raw_store, max_scans=max_scans) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    bags: list[tuple[np.ndarray, np.ndarray]] = []
    bag_rids: list[np.ndarray] = []
    for (qid,), grp in work.group_by("qid", maintain_order=True):
        q_int = int(qid)
        rids = grp["__rid"].to_numpy()
        smis = grp["smiles"].to_list()
        loc_rows = [
            ms_to_local[int(smi_to_ms_idx[s])]
            for s in smis
            if smi_to_ms_idx.get(s) is not None and int(smi_to_ms_idx[s]) in ms_to_local
        ]
        keep_mask = [smi_to_ms_idx.get(s) is not None and int(smi_to_ms_idx[s]) in ms_to_local for s in smis]
        rids_ok = rids[np.asarray(keep_mask, dtype=bool)]
        sc_slots = np.asarray([scan_to_slot[s] for s in q_scans.get(q_int, []) if s in scan_to_slot], dtype=np.int64)
        if len(loc_rows) >= 2 and len(sc_slots) >= 1:
            bags.append((np.asarray(loc_rows, dtype=np.int64), sc_slots))
            bag_rids.append(rids_ok)

    t_gpu0 = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    bag_outs = scorer.score_bags(gathered, packed_spectra, bags, max_k=top_k)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gpu_s = time.monotonic() - t_gpu0

    n_all = work.height
    iso_delta = np.full(n_all, np.nan, dtype=np.float64)
    iso_gate = np.full(n_all, np.nan, dtype=np.float64)
    for rids_ok, out in zip(bag_rids, bag_outs, strict=True):
        iso_delta[rids_ok] = out["delta_score"]
        iso_gate[rids_ok] = out["gate"]

    out_df = work.select("qid", "ik14").with_columns(
        pl.Series("isodiff_v3_delta", iso_delta, dtype=pl.Float64),
        pl.Series("isodiff_v3_gate", iso_gate, dtype=pl.Float64),
    )
    return out_df, {
        "n_rows": int(n_all),
        "n_queries": int(len(qids_present)),
        "n_bags_scored": int(len(bags)),
        "gpu_s": round(gpu_s, 2),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def _clear_stale_provenance(out_dir: Path, reuse_from: Path | None = None) -> None:
    """Prevent a diagnostic (--reuse-from) or failed rerun from leaving a stale certified provenance.json visible."""
    prov_p = out_dir / "provenance.json"
    if reuse_from is not None and prov_p.exists() and out_dir.resolve() == reuse_from.resolve():
        raise RuntimeError(
            "FAIL-CLOSED: --reuse-from cannot target an out_dir that already contains a certified provenance.json; "
            "write diagnostic runs to a separate --out-dir."
        )
    prov_p.unlink(missing_ok=True)


def _validate_reuse_report(
    prior_rep: dict[str, Any],
    *,
    ckpt_sha256: str,
    top_k: int,
    max_scans: int,
    fwd6_input_sha256: dict[str, str],
) -> None:
    """Fail-closed cache-key validation for `--reuse-from` (verifies ckpt SHA-256, top_k, max_scans, fwd6 inputs)."""
    rec_ckpt_sha = prior_rep.get("ckpt_sha256")
    if not isinstance(rec_ckpt_sha, str) or rec_ckpt_sha != ckpt_sha256:
        raise RuntimeError(
            f"FAIL-CLOSED --reuse-from checkpoint SHA-256 mismatch: prior={rec_ckpt_sha!r} != live={ckpt_sha256!r}"
        )
    if int(prior_rep.get("top_k", -1)) != int(top_k):
        raise RuntimeError(
            f"FAIL-CLOSED --reuse-from top_k mismatch: prior={prior_rep.get('top_k')!r} != live={top_k}"
        )
    if int(prior_rep.get("max_scans", -1)) != int(max_scans):
        raise RuntimeError(
            f"FAIL-CLOSED --reuse-from max_scans mismatch: prior={prior_rep.get('max_scans')!r} != live={max_scans}"
        )
    rec_fwd = prior_rep.get("fwd6v2_input_sha256") or {}
    for panel, live_h in fwd6_input_sha256.items():
        if rec_fwd.get(panel) != live_h:
            raise RuntimeError(
                f"FAIL-CLOSED --reuse-from fwd6v2 input SHA-256 mismatch on {panel}: "
                f"prior={rec_fwd.get(panel)!r} != live={live_h!r}"
            )


def _eval_w1_c2_all5_misses(w1_ev: pl.DataFrame, w1_own: pl.DataFrame) -> dict[str, Any]:
    """Measure exact IsoDiff-v3-Fwd6v2 rescue rate on W1 C2 queries missed at Rank 1 by ALL 5 pointwise engines."""
    su33_df = pl.read_parquet(DEFAULT_SU33_SDELTA_DIR / "export/w1.parquet")
    e2e_df = pl.read_parquet(E2E_EQ_DIR / "w1.parquet")
    fwd6_df = pl.read_parquet(FWD6V2_SCORES_DIR / "w1.parquet", columns=["qid", "ik14", "fwd6v2_lce_bilat"])

    w1_c2_qids = w1_own.filter(pl.col("cls") == "C2")["qid"].unique().to_list()
    df = (
        w1_ev.filter(pl.col("qid").is_in(w1_c2_qids))
        .join(fwd6_df, on=["qid", "ik14"], how="left")
        .join(su33_df.select("qid", "ik14", "su33_score", "sdelta_score"), on=["qid", "ik14"], how="left")
        .join(e2e_df.select("qid", "ik14", "e2e_v10_eq_score", "e2e_v2_eq_score"), on=["qid", "ik14"], how="left")
    )

    engines = ("fwd6v2_lce_bilat", "su33_score", "sdelta_score", "e2e_v10_eq_score", "e2e_v2_eq_score")
    n_all5_miss = 0
    rescued_delta_r1 = 0
    rescued_score_r1 = 0
    mrr_fwd6, mrr_delta, mrr_score = [], [], []
    for _, g in df.group_by("qid", maintain_order=True):
        t = g["is_true"].to_numpy().astype(bool)
        if not t.any() or t.all():
            continue
        ik = g["ik14"].to_numpy()
        # Check if ALL 5 pointwise engines miss Rank 1
        all_missed = True
        for eng in engines:
            sc = g[eng].to_numpy().astype(np.float64)
            order = np.lexsort((ik, -np.where(np.isfinite(sc), sc, -1e18)))
            if t[order[0]]:
                all_missed = False
                break
        if not all_missed:
            continue
        n_all5_miss += 1
        for col, acc in (("fwd6_ll", mrr_fwd6), ("isodiff_v3_delta", mrr_delta), ("isodiff_v3_score", mrr_score)):
            sc = g[col].to_numpy().astype(np.float64)
            order = np.lexsort((ik, -np.where(np.isfinite(sc), sc, -1e18)))
            rk = int(np.flatnonzero(t[order])[0]) + 1
            acc.append(1.0 / rk)
            if col == "isodiff_v3_delta" and rk == 1:
                rescued_delta_r1 += 1
            if col == "isodiff_v3_score" and rk == 1:
                rescued_score_r1 += 1

    return {
        "n_w1_c2_all5_misses_in_top16": n_all5_miss,
        "rescued_r1_delta": rescued_delta_r1,
        "rescued_r1_delta_pct": round(100.0 * rescued_delta_r1 / max(1, n_all5_miss), 2),
        "rescued_r1_score": rescued_score_r1,
        "rescued_r1_score_pct": round(100.0 * rescued_score_r1 / max(1, n_all5_miss), 2),
        "mrr_fwd6_on_misses": round(float(np.mean(mrr_fwd6)), 5) if mrr_fwd6 else 0.0,
        "mrr_delta_on_misses": round(float(np.mean(mrr_delta)), 5) if mrr_delta else 0.0,
        "mrr_score_on_misses": round(float(np.mean(mrr_score)), 5) if mrr_score else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--forward-v6", type=Path, default=_DATA_ROOT / DEFAULT_FWD6V2_REL)
    ap.add_argument("--epoch-v2", type=Path, default=_DATA_ROOT / DEFAULT_EPOCH_V2_REL)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument(
        "--reuse-from",
        type=Path,
        default=None,
        help="Optional prior eval dir with verified SHA-256 per-panel parquets to reuse unchanged panels",
    )
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    _clear_stale_provenance(out_dir, args.reuse_from)
    scores_dir = out_dir / "isodiff_scores"
    merged_dir = out_dir / "merged_export"
    scores_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model, prov = load_isodiff_v3_fwd6v2(args.ckpt, args.forward_v6, device, epoch_v2_dir=args.epoch_v2)
        scorer = IsoDiffV3Fwd6v2Scorer(model, device, amp_dtype=(torch.float16 if device.type == "cuda" else None))
        mc = mol_cache(DATA / "cache")
        ms = MolStore(mc)

        timings = {}
        topk_by_panel: dict[str, pl.DataFrame] = {}
        full_by_panel: dict[str, pl.DataFrame] = {}
        per_slate_sha: dict[str, str] = {}

        ckpt_sha256 = _sha256_file(args.ckpt)
        fwd6_input_sha256 = {panel: _sha256_file(FWD6V2_SCORES_DIR / f"{panel}.parquet") for panel in PANELS}
        prior_rep = None
        if args.reuse_from is not None:
            rep_p = check_unsealed(args.reuse_from) / "eval_report.json"
            prior_rep = json.loads(rep_p.read_text())
            _validate_reuse_report(
                prior_rep,
                ckpt_sha256=ckpt_sha256,
                top_k=args.top_k,
                max_scans=args.max_scans,
                fwd6_input_sha256=fwd6_input_sha256,
            )

        for panel in PANELS:
            reused = False
            if prior_rep is not None:
                prior_pq = check_unsealed(args.reuse_from) / "isodiff_scores" / f"{panel}.parquet"
                rec_sha = (prior_rep.get("per_slate_sha256") or {}).get(panel)
                if prior_pq.is_file() and rec_sha and _sha256_file(prior_pq) == rec_sha:
                    full_df = pl.read_parquet(prior_pq)
                    fwd6_df = pl.read_parquet(FWD6V2_SCORES_DIR / f"{panel}.parquet", columns=["qid", "ik14", "fwd6v2_lce_bilat"])
                    topk_df = (
                        full_df.join(fwd6_df, on=["qid", "ik14"], how="left")
                        .with_columns(pl.col("fwd6v2_lce_bilat").fill_null(-1e9))
                        .sort(["qid", "fwd6v2_lce_bilat", "ik14"], descending=[False, True, False])
                        .group_by("qid", maintain_order=True)
                        .head(args.top_k)
                        .rename({"fwd6v2_lce_bilat": "fwd6_ll"})
                    )
                    full_by_panel[panel] = full_df
                    topk_by_panel[panel] = topk_df
                    timings[panel] = dict((prior_rep.get("timings") or {}).get(panel) or {"panel": panel, "reused": True})
                    reused = True
                    print(f"[eval] Reused SHA-256-verified {panel} ({full_df.height} rows)", flush=True)
            if not reused:
                print(f"[eval] Scoring {panel} (Top-{args.top_k})...", flush=True)
                full_df, topk_df, tm = _score_stagea_panel(
                    panel, scorer, mc, ms, top_k=args.top_k, max_scans=args.max_scans
                )
                full_by_panel[panel] = full_df
                topk_by_panel[panel] = topk_df
                timings[panel] = tm
                print(f"  [{panel}] {json.dumps(tm)}", flush=True)

        # Dedicated Fixed-Roster SwapGuard Control: score sg_right's EXACT Top-16 candidate roster
        # under sg_perm's donor-permuted spectra (ZERO inner-join dropping, ZERO zero-filling!)
        sg_right_stagea = _load_stagea_candidates("sg_right").select("qid", "ik14", "smiles").unique(["qid", "ik14"])
        sg_right_roster = topk_by_panel["sg_right"].select("qid", "ik14", "isodiff_v3_delta", "isodiff_v3_gate").join(
            sg_right_stagea, on=["qid", "ik14"], how="inner"
        )
        print(f"[eval] Running fixed-roster SwapGuard control ({sg_right_roster['qid'].n_unique()}q, {sg_right_roster.height} rows)...", flush=True)
        fixed_perm_df, fixed_tm = _score_fixed_roster_under_panel_spectra(
            sg_right_roster, "sg_perm", scorer, mc, ms, top_k=args.top_k, max_scans=args.max_scans
        )
        timings["sg_fixed_roster_perm"] = fixed_tm
        print(f"  [sg_fixed_roster_perm] {json.dumps(fixed_tm)}", flush=True)

        peak_vram_gib = round(torch.cuda.max_memory_reserved(device) / 2**30, 3) if device.type == "cuda" else 0.0

        # Gate 1: Standalone Top-K metrics across W1, H1, NP500
        gate1: dict[str, Any] = {}
        for panel, own_name, enr_name in (
            ("w1", "w1_owners.parquet", "w1_enriched.parquet"),
            ("h1", "h1_owners.parquet", "h1_enriched.parquet"),
            ("np500", "np500_owners.parquet", "np500_enriched.parquet"),
        ):
            own_df = pl.read_parquet(CLEAN_SLATES_DIR / own_name)
            enr_df = pl.read_parquet(ENRICHED_SLATES_DIR / enr_name, columns=["qid", "ik14", "metric_key"]).unique(["qid", "ik14"])
            ev = (
                topk_by_panel[panel]
                .join(enr_df, on=["qid", "ik14"], how="left")
                .join(own_df.select("qid", "truth_key"), on="qid", how="left")
                .with_columns((pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("is_true"))
            )
            gate1[panel] = _standalone_metrics(ev)
            if panel == "w1":
                for cls_v in sorted(own_df["cls"].unique().to_list()):
                    qset = own_df.filter(pl.col("cls") == cls_v)["qid"].to_list()
                    gate1[f"w1_{cls_v.lower()}"] = _standalone_metrics(ev.filter(pl.col("qid").is_in(qset)))
                gate1["w1_c2_all5_misses"] = _eval_w1_c2_all5_misses(ev, own_df)

        # Gate 2: Standalone SwapGuard (`sg_right` vs `sg_perm`)
        sg_diff = verify_sg_perm_vs_right(full_by_panel["sg_right"], full_by_panel["sg_perm"], "isodiff_v3_score")
        np_own = pl.read_parquet(CLEAN_SLATES_DIR / "np500_owners.parquet").select("qid", "truth_key")
        np_enr = pl.read_parquet(ENRICHED_SLATES_DIR / "np500_enriched.parquet", columns=["qid", "ik14", "metric_key"]).unique(["qid", "ik14"])
        sg_r_ev = (
            topk_by_panel["sg_right"]
            .join(np_enr, on=["qid", "ik14"], how="left")
            .join(np_own, on="qid", how="left")
            .with_columns((pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("is_true"))
        )
        sg_p_ev = (
            topk_by_panel["sg_perm"]
            .join(np_enr, on=["qid", "ik14"], how="left")
            .join(np_own, on="qid", how="left")
            .with_columns((pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("is_true"))
        )

        # Fail-closed finite Spearman correlation helper (NEVER turns empty set into 0.0!)
        def _pair_rho_stats(df_r: pl.DataFrame, df_p: pl.DataFrame, *, require_finite_both: bool = False) -> dict[str, Any]:
            rhos_l, r_abs_l, p_abs_l = [], [], []
            sj = df_r.select("qid", "ik14", "isodiff_v3_delta").join(
                df_p.select("qid", "ik14", pl.col("isodiff_v3_delta").alias("isodiff_v3_delta_p")),
                on=["qid", "ik14"],
                how="inner",
            )
            for _, g in sj.group_by("qid"):
                dr = g["isodiff_v3_delta"].to_numpy()
                dp = g["isodiff_v3_delta_p"].to_numpy()
                ok = np.isfinite(dr) & np.isfinite(dp)
                if not require_finite_both:
                    ok = ok & ((np.abs(dr) > 1e-9) | (np.abs(dp) > 1e-9))
                if ok.sum() >= 3:
                    r_abs_l.append(float(np.abs(dr[ok]).mean()))
                    p_abs_l.append(float(np.abs(dp[ok]).mean()))
                    if np.std(dr[ok]) > 1e-9 and np.std(dp[ok]) > 1e-9:
                        r = float(spearmanr(dr[ok], dp[ok]).statistic)
                        if math.isfinite(r):
                            rhos_l.append(r)
            med_r = round(float(np.median(rhos_l)), 5) if rhos_l else float("nan")
            r_m = round(float(np.mean(r_abs_l)), 5) if r_abs_l else float("nan")
            p_m = round(float(np.mean(p_abs_l)), 5) if p_abs_l else float("nan")
            supp = round(r_m / max(1e-6, p_m), 2) if (math.isfinite(r_m) and math.isfinite(p_m)) else float("nan")
            return {
                "n_comparable_qids": len(rhos_l),
                "med_rho": med_r,
                "right_mean_abs_delta": r_m,
                "perm_mean_abs_delta": p_m,
                "suppression_ratio": supp,
            }

        indep_rho = _pair_rho_stats(full_by_panel["sg_right"], full_by_panel["sg_perm"], require_finite_both=False)
        fixed_rho = _pair_rho_stats(sg_right_roster, fixed_perm_df, require_finite_both=True)

        # Explicit active IsoDiff coverage (queries with gate > 0 & non-zero delta)
        def _count_active_qids(df_s: pl.DataFrame) -> int:
            act = (
                df_s.group_by("qid")
                .agg(
                    max_g=pl.col("isodiff_v3_gate").max(),
                    max_d=pl.col("isodiff_v3_delta").abs().max(),
                )
                .filter((pl.col("max_g") > 0.0) & (pl.col("max_d") > 1e-9))
            )
            return int(act.height)

        n_active_right = _count_active_qids(full_by_panel["sg_right"])
        n_active_perm = _count_active_qids(full_by_panel["sg_perm"])
        n_active_fixed_perm = _count_active_qids(fixed_perm_df)

        sg_perm_metrics = _standalone_metrics(sg_p_ev)

        # Full-slate MRR@25 across ALL 500 sg_right and ALL 500 sg_perm queries (apples-to-apples 100% coverage!)
        def _full_slate_mrr25(panel_name: str, col: str) -> tuple[float, int]:
            df_f = (
                full_by_panel[panel_name]
                .join(np_enr, on=["qid", "ik14"], how="left")
                .join(np_own, on="qid", how="left")
                .with_columns((pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("is_true"))
            )
            rrs = []
            for _, g in df_f.group_by("qid", maintain_order=True):
                t = g["is_true"].to_numpy().astype(bool)
                if not t.any():
                    rrs.append(0.0)
                    continue
                sc = g[col].to_numpy().astype(np.float64)
                order = np.lexsort((g["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
                rk = int(np.flatnonzero(t[order])[0]) + 1
                rrs.append(1.0 / rk if rk <= 25 else 0.0)
            return round(float(np.mean(rrs)), 5), len(rrs)

        sg_right_full_mrr25, n_sg_right_q = _full_slate_mrr25("sg_right", "isodiff_v3_score")
        sg_perm_full_mrr25, n_sg_perm_q = _full_slate_mrr25("sg_perm", "isodiff_v3_score")
        active_cov_right = round(n_active_right / max(1, n_sg_right_q), 5)
        active_cov_perm = round(n_active_perm / max(1, n_sg_perm_q), 5)

        med_rho_val = float(indep_rho["med_rho"])
        fixed_med_rho_val = float(fixed_rho["med_rho"])
        sg_passed = (
            (n_sg_right_q == 500)
            and (n_sg_perm_q == 500)
            and (active_cov_right >= 0.95)
            and (active_cov_perm >= 0.95)
            and (sg_perm_full_mrr25 <= 0.100)
            and math.isfinite(med_rho_val)
            and (abs(med_rho_val) <= 0.250)
            and math.isfinite(fixed_med_rho_val)
            and (int(fixed_rho["n_comparable_qids"]) >= 400)
            and (abs(fixed_med_rho_val) <= 0.250)
        )
        gate2 = {
            "sg_right_standalone": _standalone_metrics(sg_r_ev),
            "sg_perm_standalone": sg_perm_metrics,
            "sg_right_full_mrr25": sg_right_full_mrr25,
            "sg_perm_full_mrr25": sg_perm_full_mrr25,
            "n_sg_right_queries": n_sg_right_q,
            "n_sg_perm_queries": n_sg_perm_q,
            "n_active_isodiff_right": n_active_right,
            "n_active_isodiff_perm": n_active_perm,
            "n_active_fixed_roster_perm": n_active_fixed_perm,
            "active_coverage_right": active_cov_right,
            "active_coverage_perm": active_cov_perm,
            "standalone_med_rho": indep_rho["med_rho"],
            "standalone_n_comparable_qids": indep_rho["n_comparable_qids"],
            "right_mean_abs_delta": indep_rho["right_mean_abs_delta"],
            "perm_mean_abs_delta": indep_rho["perm_mean_abs_delta"],
            "suppression_ratio": indep_rho["suppression_ratio"],
            "fixed_roster_med_rho": fixed_rho["med_rho"],
            "fixed_roster_n_comparable_qids": fixed_rho["n_comparable_qids"],
            "fixed_roster_right_mean_abs_delta": fixed_rho["right_mean_abs_delta"],
            "fixed_roster_perm_mean_abs_delta": fixed_rho["perm_mean_abs_delta"],
            "fixed_roster_suppression_ratio": fixed_rho["suppression_ratio"],
            "diff_check": sg_diff,
            "passed": sg_passed,
        }

        # Fail-closed: ONLY write raw isodiff_scores/, merged_export/, fixed-roster parquet, & provenance.json AFTER SwapGuard passes!
        merged_per_slate_sha: dict[str, str] = {}
        fixed_roster_perm_sha: str | None = None
        if sg_passed:
            for panel in PANELS:
                p_out = scores_dir / f"{panel}.parquet"
                full_by_panel[panel].write_parquet(p_out)
                per_slate_sha[panel] = _sha256_file(p_out)
                base_p = DEFAULT_SU33_SDELTA_DIR / "export" / f"{panel}.parquet"
                if base_p.is_file():
                    base_df = pl.read_parquet(base_p)
                    merged = base_df.join(full_by_panel[panel], on=["qid", "ik14"], how="left")
                    if merged["isodiff_v3_delta"].null_count() > 0:
                        raise RuntimeError(f"FAIL-CLOSED null isodiff_v3_delta after merge on {panel}!")
                    m_out = merged_dir / f"{panel}.parquet"
                    merged.write_parquet(m_out)
                    merged_per_slate_sha[panel] = _sha256_file(m_out)

            fixed_out = out_dir / "sg_fixed_roster_perm.parquet"
            fixed_perm_df.write_parquet(fixed_out)
            fixed_roster_perm_sha = _sha256_file(fixed_out)

            # Fail-closed: certified provenance.json requires fresh uncached scoring (no --reuse-from)
            # AND verified clean checkpoint data_audit (with wrong_scans donor embargo & 0 H2 leaks).
            ckpt_data_audit = prov.get("data_audit")
            if (
                not isinstance(ckpt_data_audit, dict)
                or "n_wrong_donors_cleared" not in ckpt_data_audit
                or int(ckpt_data_audit.get("h2_alias_leak_check", -1)) != 0
            ):
                raise RuntimeError(
                    "FAIL-CLOSED: cannot certify provenance.json without verified wrong_scans donor embargo audit "
                    f"(got {ckpt_data_audit!r})"
                )
            if args.reuse_from is not None:
                print(
                    "[PROVENANCE SKIP] --reuse-from is diagnostic-only; rerun fresh without --reuse-from "
                    "to publish certified provenance.json.",
                    flush=True,
                )
            else:
                prov_out = {
                    "format": "casmi-isodiff-v3-fwd6v2-provenance-v1",
                    "swapguard_passed": True,
                    "checkpoint_path": str(args.ckpt.resolve()),
                    "checkpoint_sha256": ckpt_sha256,
                    "forward_v6_checkpoint_path": prov["ckpt_path"],
                    "forward_v6_checkpoint_sha256": prov["ckpt_sha256"],
                    "data_audit": ckpt_data_audit,
                    "top_k": int(args.top_k),
                    "max_scans": int(args.max_scans),
                    "fwd6v2_input_sha256": fwd6_input_sha256,
                    "per_slate_sha256": per_slate_sha,
                    "merged_per_slate_sha256": merged_per_slate_sha,
                    "fixed_roster_perm_parquet_sha256": fixed_roster_perm_sha,
                    "gate2_summary": {
                        "sg_right_full_mrr25": sg_right_full_mrr25,
                        "sg_perm_full_mrr25": sg_perm_full_mrr25,
                        "standalone_med_rho": indep_rho["med_rho"],
                        "fixed_roster_med_rho": fixed_rho["med_rho"],
                        "fixed_roster_n_comparable_qids": fixed_rho["n_comparable_qids"],
                        "fixed_roster_suppression_ratio": fixed_rho["suppression_ratio"],
                        "n_active_isodiff_right": n_active_right,
                        "n_active_isodiff_perm": n_active_perm,
                    },
                }
                (out_dir / "provenance.json").write_text(json.dumps(prov_out, indent=2) + "\n")
        else:
            print(
                f"[SWAPGUARD FAIL] Skipping ALL parquet exports: perm_full_mrr25={sg_perm_full_mrr25:.5f}, "
                f"med_rho={med_rho_val:.5f}, n_right={n_sg_right_q}, n_perm={n_sg_perm_q}",
                flush=True,
            )

        report = {
            "ckpt": str(args.ckpt.resolve()),
            "ckpt_sha256": ckpt_sha256,
            "top_k": args.top_k,
            "max_scans": args.max_scans,
            "fwd6v2_input_sha256": fwd6_input_sha256,
            "peak_fp16_vram_gib": peak_vram_gib,
            "wall_s": round(time.monotonic() - t0, 2),
            "provenance": prov,
            "per_slate_sha256": per_slate_sha,
            "merged_per_slate_sha256": merged_per_slate_sha,
            "fixed_roster_perm_parquet_sha256": fixed_roster_perm_sha,
            "timings": timings,
            "gate1_standalone": gate1,
            "gate2_swapguard": gate2,
            "usage": scope.report(),
        }
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[EVAL DONE] peak_fp16_vram={peak_vram_gib} GiB | wall={report['wall_s']}s", flush=True)
        print(json.dumps({"gate1": gate1, "gate2": gate2, "timings": timings}, indent=2), flush=True)


if __name__ == "__main__":
    main()
