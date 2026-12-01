"""Validate pure-physics SpecDenoise bounds on NP500-k128, H1-k128, W1, and test.parquet.

Checks:
  1. Peak drop % and sqrt(I) weight drop % for A, B, C, A+B, A+B+C across all panels
     (with per-adduct breakdown on H1-k128 and NP500-k128).
  2. Exact false-drop rate on ALL true matched fragments (BASE42 subformula matches of truth
     molecules) in NP500-k128 and H1-k128 (target: <= 0.1%).
  3. Safety check on charge distribution and test.parquet (zero leak — only peak statistics).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELECTRON, MONOISOTOPIC
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import M_H, M_H2O, MATCH_ABS, MATCH_PPM
from casmi.specuni.data import ROOT
from casmi.specuni.denoise import DenoiseConfig, scan_keep_mask

MODES = ("A", "B", "C", "AB", "ABC")


def _audit_packed_panel(
    name: str,
    spectra_dir: Path,
    packed_dir: Path | None = None,
    bags_df: pl.DataFrame | None = None,
    cands_df: pl.DataFrame | None = None,
) -> dict:
    sp = PackedSpectra.load(spectra_dir)
    kept_ids = np.flatnonzero(sp.kept)
    charges, chg_cnt = np.unique(sp.charge[kept_ids], return_counts=True)
    out: dict = {
        "panel": name,
        "n_kept_scans": int(len(kept_ids)),
        "has_precomputed_feat": bool(sp.feat is not None),
        "charges": {int(c): int(n) for c, n in zip(charges, chg_cnt)},
        "modes": {},
    }

    # Build scan -> adduct map if bags_df has adduct
    scan_adduct: dict[int, str] = {}
    if bags_df is not None and "adduct" in bags_df.columns:
        spec_col = "spectra" if "spectra" in bags_df.columns else "scans"
        for r in bags_df.select(spec_col, "adduct").iter_rows():
            ad = str(r[1])
            for s in r[0]:
                scan_adduct[int(s)] = ad

    off = np.asarray(sp.off, dtype=np.int64)
    mz_all = np.asarray(sp.mz, dtype=np.float64)
    w_all = np.asarray(sp.w, dtype=np.float32)
    pmz_all = np.asarray(sp.precursor_mz, dtype=np.float64)
    chg_all = np.asarray(sp.charge, dtype=np.int64)

    for mode in MODES:
        cfg = DenoiseConfig.from_mode(mode)
        tot_p, drop_p = 0, 0
        tot_w, drop_w = 0.0, 0.0
        fb = 0
        by_ad: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])  # p, dp, w, dw, scans
        for s in kept_ids:
            si = int(s)
            p0, p1 = int(off[si]), int(off[si + 1])
            nk = p1 - p0
            if nk <= 0:
                continue
            mz = mz_all[p0:p1]
            w = w_all[p0:p1]
            ws = float(w.sum())
            keep = scan_keep_mask(mz, float(pmz_all[si]), cfg, charge=int(chg_all[si]))
            n_keep = int(keep.sum())
            w_keep = float(w[keep].sum()) if n_keep > 0 else 0.0
            if n_keep < min(cfg.min_peaks_keep, nk) or w_keep <= 0.0:
                if n_keep < nk:
                    fb += 1
                dp, dw = 0, 0.0
            else:
                dp = nk - n_keep
                dw = max(0.0, ws - w_keep)
            tot_p += nk
            drop_p += dp
            tot_w += ws
            drop_w += dw
            if si in scan_adduct:
                st = by_ad[scan_adduct[si]]
                st[0] += nk
                st[1] += dp
                st[2] += ws
                st[3] += dw
                st[4] += 1
        m_out: dict = {
            "peak_drop_pct": round(100.0 * drop_p / max(1, tot_p), 3),
            "weight_drop_pct": round(100.0 * drop_w / max(1e-12, tot_w), 3),
            "fallback_scans": int(fb),
        }
        if by_ad:
            m_out["by_adduct"] = {
                ad: {
                    "scans": int(st[4]),
                    "peak_drop_pct": round(100.0 * st[1] / max(1, st[0]), 3),
                    "weight_drop_pct": round(100.0 * st[3] / max(1e-12, st[2]), 3),
                }
                for ad, st in sorted(by_ad.items(), key=lambda kv: -kv[1][4])
                if st[4] >= 5
            }
        out["modes"][mode] = m_out

    # Exact false-drop check on ALL true matched fragments (BASE42 matches of truth molecules)
    if packed_dir is not None and bags_df is not None and cands_df is not None and "is_true" in cands_df.columns:
        store = PackedStore(packed_dir)
        f_off = np.asarray(store.formula_off, dtype=np.int64)
        f_mass = np.asarray(store.formula_mass, dtype=np.float64)
        # Map bag_id -> truth row
        truth_rows = cands_df.filter(pl.col("is_true")).select("bag_id", "row").unique(subset=["bag_id"])
        spec_col = "spectra" if "spectra" in bags_df.columns else "scans"
        joined = bags_df.select("bag_id", pl.col(spec_col).alias("_sp")).join(truth_rows, on="bag_id", how="inner")

        # Precompute 42 BASE42 shifts: H in -3..+3, H2O in 0..2, carrier in (0, 1)
        h_shifts = np.arange(-3, 4, dtype=np.float64) * M_H
        w_shifts = np.arange(0, 3, dtype=np.float64) * M_H2O
        hw_shifts = (h_shifts[:, None] - w_shifts[None, :]).reshape(-1)  # 21 shifts

        tot_matched_peaks = 0
        tot_matched_w = 0.0
        false_drop_p = {m: 0 for m in MODES}
        false_drop_w = {m: 0.0 for m in MODES}
        false_drop_examples = {m: [] for m in MODES}

        for r in joined.iter_rows(named=True):
            row_id = int(r["row"])
            u0, u1 = int(f_off[row_id]), int(f_off[row_id + 1])
            base_masses = f_mass[u0:u1]
            if len(base_masses) == 0:
                continue
            for s in r["_sp"]:
                si = int(s)
                if not (0 <= si < len(sp.kept) and sp.kept[si]):
                    continue
                p0, p1 = int(off[si]), int(off[si + 1])
                nk = p1 - p0
                if nk <= 0:
                    continue
                mz = mz_all[p0:p1]
                w = w_all[p0:p1]
                pmz = float(pmz_all[si])
                chg = int(chg_all[si])
                cm = float(sp.carrier_mass[si])

                # Compute all exact BASE42 theoretical fragment m/z values for this truth molecule
                # Protonated/deprotonated channel: (base_masses + hw_shifts - chg*ELECTRON) / |chg|
                ion_mzs = (base_masses[:, None] + hw_shifts[None, :] - chg * ELECTRON).reshape(-1) / max(1, abs(chg))
                if np.isfinite(cm):
                    ion_c = (base_masses[:, None] + hw_shifts[None, :] + cm - chg * ELECTRON).reshape(-1) / max(1, abs(chg))
                    ion_mzs = np.concatenate([ion_mzs, ion_c])
                ion_mzs = np.sort(ion_mzs)

                # Binary search each peak against sorted ion_mzs with MATCH_PPM / MATCH_ABS
                idx_r = np.searchsorted(ion_mzs, mz)
                idx_l = np.clip(idx_r - 1, 0, len(ion_mzs) - 1)
                idx_r = np.clip(idx_r, 0, len(ion_mzs) - 1)
                err = np.minimum(np.abs(mz - ion_mzs[idx_l]), np.abs(mz - ion_mzs[idx_r]))
                tol = np.maximum(MATCH_PPM * 1e-6 * mz, MATCH_ABS)
                matched = err <= tol
                if not matched.any():
                    continue

                tot_matched_peaks += int(matched.sum())
                tot_matched_w += float(w[matched].sum())

                for mode in MODES:
                    cfg = DenoiseConfig.from_mode(mode)
                    keep = scan_keep_mask(mz, pmz, cfg, charge=chg)
                    if int(keep.sum()) < min(cfg.min_peaks_keep, nk) or float(w[keep].sum()) <= 0.0:
                        continue  # fallback keeps all
                    fd = matched & (~keep)
                    if fd.any():
                        false_drop_p[mode] += int(fd.sum())
                        false_drop_w[mode] += float(w[fd].sum())
                        if len(false_drop_examples[mode]) < 5:
                            for k_i in np.flatnonzero(fd)[:2]:
                                false_drop_examples[mode].append(
                                    {"mz": round(float(mz[k_i]), 4), "pmz": round(pmz, 4), "w": round(float(w[k_i]), 4)}
                                )

        out["true_matched_fragments"] = {
            "total_matched_peaks": int(tot_matched_peaks),
            "total_matched_weight": round(tot_matched_w, 2),
            "false_drop_by_mode": {
                m: {
                    "peaks": int(false_drop_p[m]),
                    "peak_pct": round(100.0 * false_drop_p[m] / max(1, tot_matched_peaks), 4),
                    "weight_pct": round(100.0 * false_drop_w[m] / max(1e-12, tot_matched_w), 4),
                    "examples": false_drop_examples[m],
                }
                for m in MODES
            },
        }
    return out


def _audit_test_parquet(path: Path) -> dict:
    df = pl.read_parquet(path)
    out: dict = {"panel": "test.parquet", "n_scans": int(df.height), "modes": {}}
    # Infer charge from adduct string (always +/-1 in CASMI unless 2+/2-)
    mzs_col = df["ms2_mzs"].to_list()
    ints_col = df["ms2_normalized_intensities"].to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()

    for mode in MODES:
        cfg = DenoiseConfig.from_mode(mode)
        tot_p, drop_p = 0, 0
        tot_w, drop_w = 0.0, 0.0
        fb = 0
        by_ad: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
        for mzs, ints, pmz, ad in zip(mzs_col, ints_col, pmz_col, add_col):
            mz = np.asarray(mzs, dtype=np.float64)
            it = np.asarray(ints, dtype=np.float64)
            nk = len(mz)
            if nk == 0:
                continue
            w = np.sqrt(np.clip(it, 0.0, None))
            ws = float(w.sum())
            if ws > 0:
                w = (w / ws).astype(np.float32)
            ws = float(w.sum())
            ad_s = str(ad)
            chg = 2 if ("2+" in ad_s or "2-" in ad_s) else (-1 if ad_s.endswith("-") else 1)
            keep = scan_keep_mask(mz, float(pmz), cfg, charge=chg)
            n_keep = int(keep.sum())
            w_keep = float(w[keep].sum()) if n_keep > 0 else 0.0
            if n_keep < min(cfg.min_peaks_keep, nk) or w_keep <= 0.0:
                if n_keep < nk:
                    fb += 1
                dp, dw = 0, 0.0
            else:
                dp = nk - n_keep
                dw = max(0.0, ws - w_keep)
            tot_p += nk
            drop_p += dp
            tot_w += ws
            drop_w += dw
            st = by_ad[ad_s]
            st[0] += nk
            st[1] += dp
            st[2] += ws
            st[3] += dw
            st[4] += 1
        out["modes"][mode] = {
            "peak_drop_pct": round(100.0 * drop_p / max(1, tot_p), 3),
            "weight_drop_pct": round(100.0 * drop_w / max(1e-12, tot_w), 3),
            "fallback_scans": int(fb),
            "by_adduct": {
                ad: {
                    "scans": int(st[4]),
                    "peak_drop_pct": round(100.0 * st[1] / max(1, st[0]), 3),
                    "weight_drop_pct": round(100.0 * st[3] / max(1e-12, st[2]), 3),
                }
                for ad, st in sorted(by_ad.items(), key=lambda kv: -kv[1][4])
                if st[4] >= 10
            },
        }
    return out


def main() -> None:
    report = {}

    # 1. H1-k128
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    h1_ids = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
    if "adduct" not in h1_b.columns and "adduct" in h1_lbl_b.columns:
        h1_b = h1_b.join(h1_lbl_b.select("bag_id", "adduct"), on="bag_id", how="left")
    h1_c = (
        pl.read_parquet(h1_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(h1_ids))
        .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    report["h1_k128"] = _audit_packed_panel(
        "h1_k128", h1_in / "read-table/spectra", h1_in / "read-table/packed", h1_b, h1_c
    )

    # 2. NP500-k128
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    np_ids = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(np_ids))
    if "adduct" not in np_b.columns and "adduct" in np_lbl_b.columns:
        np_b = np_b.join(np_lbl_b.select("bag_id", "adduct"), on="bag_id", how="left")
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(np_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    report["np500_k128"] = _audit_packed_panel(
        "np500_k128", np_in / "read-table/spectra", np_in / "read-table/packed", np_b, np_c
    )

    # 3. test.parquet
    report["test_parquet"] = _audit_test_parquet(ROOT / "data/raw/competition/test.parquet")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
