"""Forensic anatomy of unexplained truth peaks in Forward-v5 (BASE42) on H1-k128 and NP500-k128."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import ELECTRON, ELEMENT_INDEX, MONOISOTOPIC
from casmi.e2s.gpumatch import SCALE, _rows
from casmi.forward.data import C13_SHIFT, M_H, M_H2O, MATCH_ABS, MATCH_PPM, N_CARRIER, N_H, N_LOSS
from scripts.forward_v3 import report as native_report
from scripts.forward_v5.evaluate import LABELS, _bag_meta, panel_paths
from scripts.forward_v6.phase0_audit import _match_column_mask
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_fit.replay import replay_buffers

I_C = ELEMENT_INDEX["C"]
I_H = ELEMENT_INDEX["H"]
I_N = ELEMENT_INDEX["N"]
I_O = ELEMENT_INDEX["O"]
I_P = ELEMENT_INDEX["P"]
I_S = ELEMENT_INDEX["S"]


def diagnose_panel(panel_name: str, data: Path, device: torch.device) -> dict:
    seals = native_report.Inputs()
    stages, _ = panel_paths(data, seals, full_w1=False)
    labels_root = data / LABELS
    seal = native_report.read(seals.bind(labels_root / "report.json"))

    panel = open_staged(stages[panel_name])
    labels_df = pl.read_parquet(
        seals.bind(labels_root / f"{panel_name}.parquet", seal["outputs"][f"{panel_name}.parquet"]),
        columns=["panel", "bag_id", "qid", "row", "ik14", "is_true"],
    )
    meta = _bag_meta(stages[panel_name])
    joined = (
        panel.rows.select("cell_index", "panel", "bag_id", "qid", "row", "ik14")
        .join(labels_df, on=["panel", "bag_id", "qid", "row", "ik14"], how="left")
        .join(meta.select("bag_id", "adduct"), on="bag_id", how="left")
    )
    cand_is_true = joined["is_true"].to_numpy().astype(bool)
    cand_adduct = joined["adduct"].to_numpy()
    inst_is_true = cand_is_true[panel.cell_index]
    inst_adduct = cand_adduct[panel.cell_index]

    # Per-adduct accumulators of peak_w mass:
    # total_w, base42_w, above_pmz_w, iso_c13_w, iso_2c13_w, prec_tol_miss_w,
    # unexp_low_mz_w (<100), unexp_mid_w, unexp_near_prec_w (pmz - mz < 100),
    # plus top exact (pmz - mz) neutral losses (rounded to 0.01 Da) and top exact mz (0.01 Da)
    stats: dict[str, dict[str, float]] = {}
    nl_hist: dict[str, Counter] = {}
    mz_hist: dict[str, Counter] = {}
    h_ext_w: dict[str, float] = {}  # H_shifts +/-4, +/-5

    def _get(ad: str):
        if ad not in stats:
            stats[ad] = {
                "n_inst": 0,
                "total_w": 0.0,
                "base42_w": 0.0,
                "above_pmz_w": 0.0,
                "iso_c13_w": 0.0,
                "iso_other_w": 0.0,
                "prec_wide_w": 0.0,  # within 0.05 Da of pmz but missed 30 ppm
                "h_shift_4_5_w": 0.0,
                "unexp_lt100_w": 0.0,
                "unexp_rem_w": 0.0,
                "has_carrier_frac": 0.0,
            }
            nl_hist[ad] = Counter()
            mz_hist[ad] = Counter()
        return stats[ad]

    for step, bucket, raw in replay_buffers(panel.steps, len(panel), 2):
        a, b = map(int, panel.inst_off[step : step + 2])
        if not inst_is_true[a:b].any():
            continue
        n_real = b - a
        shape = panel.shapes[bucket]
        views_cpu = shape.views(raw)
        v = {k: torch.as_tensor(arr, device=device) for k, arr in views_cpu.items()}
        r_b, r_x, at = _rows(v, shape, native_order=False)

        row_spec = r_b["row_spec"].long()
        row_mass = r_x["row_mass"]
        fidx = r_x["row_formula"]
        fvec = r_b["formula_vec"]
        row_c = fvec[fidx, I_C].to(torch.int32)
        row_h = fvec[fidx, I_H].to(torch.int32)
        row_n = fvec[fidx, I_N].to(torch.int32)
        row_o = fvec[fidx, I_O].to(torch.int32)
        row_p = fvec[fidx, I_P].to(torch.int32)
        row_s = fvec[fidx, I_S].to(torch.int32)
        row_key = row_spec.to(torch.float64) * SCALE + row_mass

        peak_spec = r_b["peak_spec"].long()
        peak_mz = r_x["peak_mz"]
        peak_w = torch.where(at["qv"], v["p_w"][at["up"]], 0.0).float()
        peak_tol = torch.clamp(MATCH_PPM * 1e-6 * peak_mz, min=MATCH_ABS)

        spec_charge = r_x["spec_charge"]
        spec_carrier_mass = r_x["spec_carrier_mass"]
        spec_carrier_h = r_x["spec_carrier_h"]
        spec_pmz = r_x["spec_pmz"]
        spec_valid = r_b["spec_valid"]

        base_hit = torch.zeros_like(peak_mz, dtype=torch.bool)
        for hi in range(N_H):
            h_s = hi - 3
            for l_w in range(N_LOSS):
                for ck in range(N_CARRIER):
                    h_m, _ = _match_column_mask(
                        row_key, row_mass, row_c, row_h, row_n, row_o, row_p, row_s,
                        peak_spec, peak_mz, peak_tol,
                        spec_charge, spec_carrier_mass, spec_carrier_h, spec_pmz, spec_valid,
                        h_shift=h_s, loss_mass=l_w * M_H2O, dc=0, dh_loss=2 * l_w, dn=0, do=l_w, dp=0, ds=0,
                        carrier_k=ck,
                    )
                    base_hit |= h_m

        # Also check extended H-shifts (-5, -4, +4, +5) with 0 H2O
        h_ext_hit = torch.zeros_like(base_hit)
        for h_s in (-5, -4, 4, 5):
            for ck in (0, 1):
                h_m, _ = _match_column_mask(
                    row_key, row_mass, row_c, row_h, row_n, row_o, row_p, row_s,
                    peak_spec, peak_mz, peak_tol,
                    spec_charge, spec_carrier_mass, spec_carrier_h, spec_pmz, spec_valid,
                    h_shift=h_s, loss_mass=0.0, dc=0, dh_loss=0, dn=0, do=0, dp=0, ds=0,
                    carrier_k=ck,
                )
                h_ext_hit |= h_m

        # Move truth instances to CPU for detailed peak classification
        ps_np = peak_spec.cpu().numpy()
        pmz_np = peak_mz.cpu().numpy()
        pw_np = peak_w.cpu().numpy()
        bh_np = base_hit.cpu().numpy()
        he_np = h_ext_hit.cpu().numpy()
        spmz_np = spec_pmz.cpu().numpy()
        scm_np = spec_carrier_mass.cpu().numpy()

        true_local = np.flatnonzero(inst_is_true[a:b])
        for s_loc in true_local:
            ad = str(inst_adduct[a + s_loc])
            st = _get(ad)
            st["n_inst"] += 1
            st["has_carrier_frac"] += float(not np.isnan(scm_np[s_loc]))
            m_s = (ps_np == s_loc) & (pw_np > 0)
            if not m_s.any():
                continue
            mzs = pmz_np[m_s]
            ws = pw_np[m_s]
            hits = bh_np[m_s]
            hets = he_np[m_s]
            pmz = float(spmz_np[s_loc])
            tol_pmz = max(MATCH_PPM * 1e-6 * pmz, MATCH_ABS)

            st["total_w"] += float(ws.sum())
            st["base42_w"] += float(ws[hits].sum())

            exp_mzs = mzs[hits]
            unexp_idx = np.flatnonzero(~hits)
            for idx in unexp_idx:
                mz = float(mzs[idx])
                w = float(ws[idx])
                if mz > pmz + tol_pmz:
                    st["above_pmz_w"] += w
                    continue
                # Check if C13 (+1.00335) or +2*C13 of an explained peak
                if len(exp_mzs) > 0:
                    d1 = np.abs(mz - (exp_mzs + C13_SHIFT))
                    d2 = np.abs(mz - (exp_mzs + 2 * C13_SHIFT))
                    tol_p = max(MATCH_PPM * 1e-6 * mz, MATCH_ABS)
                    if d1.min() <= tol_p:
                        st["iso_c13_w"] += w
                        continue
                    if d2.min() <= tol_p:
                        st["iso_other_w"] += w
                        continue
                if abs(mz - pmz) <= 0.05:
                    st["prec_wide_w"] += w
                    continue
                if hets[idx]:
                    st["h_shift_4_5_w"] += w
                    continue
                if mz < 100.0:
                    st["unexp_lt100_w"] += w
                else:
                    st["unexp_rem_w"] += w
                nl = round(pmz - mz, 2)
                if 1.0 <= nl <= 300.0:
                    nl_hist[ad][nl] += w
                mz_hist[ad][round(mz, 2)] += w

    out = {}
    for ad, st in stats.items():
        tw = max(st["total_w"], 1e-9)
        out[ad] = {
            "n_inst": int(st["n_inst"]),
            "has_carrier_frac": round(st["has_carrier_frac"] / max(st["n_inst"], 1), 3),
            "base42": round(st["base42_w"] / tw, 4),
            "above_pmz": round(st["above_pmz_w"] / tw, 4),
            "iso_c13": round(st["iso_c13_w"] / tw, 4),
            "iso_2c13": round(st["iso_other_w"] / tw, 4),
            "prec_wide": round(st["prec_wide_w"] / tw, 4),
            "h_shift_4_5": round(st["h_shift_4_5_w"] / tw, 4),
            "unexp_lt100": round(st["unexp_lt100_w"] / tw, 4),
            "unexp_rem": round(st["unexp_rem_w"] / tw, 4),
            "top_nl": [(k, round(v / tw, 4)) for k, v in nl_hist[ad].most_common(12)],
            "top_mz": [(k, round(v / tw, 4)) for k, v in mz_hist[ad].most_common(8)],
        }
    return out


def main():
    device = torch.device("cuda")
    data = Path("/home/marvin/Documents/repositories/casmi/data")
    res = {}
    for p in (native_report.H1, native_report.NP500):
        res[p] = diagnose_panel(p, data, device)
    out_p = Path("/home/marvin/Documents/repositories/casmi/data/tmp/fwd6_richlosses_20261201/unexp_anatomy.json")
    out_p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
