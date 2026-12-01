"""Phase 0 Zero-Training Coverage & Truth-vs-Rival Separation Audit for Forward-v6-RichLosses.

Measures exact observed peak intensity coverage (`explained_w`, weighted by `peak_w`) and
truth-minus-rival separation on `NP500-k128` and `H1-k128` (overall and by adduct:
`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`, `[M+Cl]-`) for stoichiometrically-gated
chemical neutral losses beyond `Forward-v5`'s 42-item (`H_SHIFTS x {0,1,2 H2O} x {proton,carrier}`) table.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import ELECTRON, ELEMENT_INDEX, MONOISOTOPIC
from casmi.e2s.gpumatch import SCALE, _rows
from casmi.forward.data import ITEMS, M_H, M_H2O, MATCH_ABS, MATCH_PPM, N_CARRIER, N_H, N_LOSS
from scripts.forward_v3 import report as native_report
from scripts.forward_v5.evaluate import LABELS, _bag_meta, panel_paths
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_fit.replay import replay_buffers

I_C = ELEMENT_INDEX["C"]
I_H = ELEMENT_INDEX["H"]
I_N = ELEMENT_INDEX["N"]
I_O = ELEMENT_INDEX["O"]
I_P = ELEMENT_INDEX["P"]
I_S = ELEMENT_INDEX["S"]


@dataclass(frozen=True)
class NeutralLossSpec:
    name: str
    c: int = 0
    h: int = 0
    n: int = 0
    o: int = 0
    p: int = 0
    s: int = 0

    @property
    def mass(self) -> float:
        return (
            self.c * MONOISOTOPIC["C"]
            + self.h * MONOISOTOPIC["H"]
            + self.n * MONOISOTOPIC["N"]
            + self.o * MONOISOTOPIC["O"]
            + self.p * MONOISOTOPIC["P"]
            + self.s * MONOISOTOPIC["S"]
        )


CANDIDATE_LOSSES: tuple[NeutralLossSpec, ...] = (
    NeutralLossSpec("CO", c=1, o=1),
    NeutralLossSpec("CO2", c=1, o=2),
    NeutralLossSpec("NH3", n=1, h=3),
    NeutralLossSpec("CH3OH", c=1, h=4, o=1),
    NeutralLossSpec("HCOOH", c=1, h=2, o=2),
    NeutralLossSpec("C2H4O2", c=2, h=4, o=2),
    NeutralLossSpec("CH2O", c=1, h=2, o=1),
    NeutralLossSpec("C2H2O", c=2, h=2, o=1),
    NeutralLossSpec("H2O+CO2", c=1, h=2, o=3),
    NeutralLossSpec("2CO", c=2, o=2),
    NeutralLossSpec("H2O+NH3", n=1, h=5, o=1),
    NeutralLossSpec("3H2O", h=6, o=3),
    NeutralLossSpec("CH4", c=1, h=4),
    NeutralLossSpec("C2H4", c=2, h=4),
    NeutralLossSpec("HCN", c=1, h=1, n=1),
    NeutralLossSpec("SO3", s=1, o=3),
    NeutralLossSpec("H3PO4", p=1, h=3, o=4),
    NeutralLossSpec("C6H10O5", c=6, h=10, o=5),
    NeutralLossSpec("C2H6O", c=2, h=6, o=1),
    NeutralLossSpec("CONH3", c=1, h=3, n=1, o=1),
)


def _match_column_mask(
    row_key: torch.Tensor,
    row_mass: torch.Tensor,
    row_c: torch.Tensor,
    row_h: torch.Tensor,
    row_n: torch.Tensor,
    row_o: torch.Tensor,
    row_p: torch.Tensor,
    row_s: torch.Tensor,
    peak_spec: torch.Tensor,
    peak_mz: torch.Tensor,
    peak_tol: torch.Tensor,
    spec_charge: torch.Tensor,
    spec_carrier_mass: torch.Tensor,
    spec_carrier_h: torch.Tensor,
    spec_pmz: torch.Tensor,
    spec_valid: torch.Tensor,
    *,
    h_shift: int,
    loss_mass: float,
    dc: int,
    dh_loss: int,
    dn: int,
    do: int,
    dp: int,
    ds: int,
    carrier_k: int,
    max_window: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(peak_hit (Q,) bool, n_edges scalar int64)` for one stoichiometrically-gated item column."""
    R = row_mass.shape[0]
    Q = peak_mz.shape[0]
    dev = row_mass.device

    charge_f = spec_charge.to(torch.float64)
    has_carrier = ~torch.isnan(spec_carrier_mass)
    carrier = torch.where(has_carrier, spec_carrier_mass, torch.zeros_like(spec_carrier_mass))
    if carrier_k == 0:
        delta = torch.sign(charge_f) * M_H
        dh_ion = torch.sign(spec_charge.to(torch.int32))
        col_carrier_ok = spec_valid
    else:
        delta = carrier
        dh_ion = spec_carrier_h.to(torch.int32)
        col_carrier_ok = spec_valid & has_carrier

    # m = row_mass + col_offset[s]
    col_offset = h_shift * M_H - loss_mass + delta - charge_f * ELECTRON  # (S,) float64
    p_s = peak_spec.long()
    p_off = col_offset[p_s]
    p_ok = col_carrier_ok[p_s] & (peak_mz > 1.0)
    target_mass = peak_mz - p_off
    # Precursor cap check on peak itself (conservative; exact check per row below)
    q_key_lo = p_s.to(torch.float64) * SCALE + (target_mass - peak_tol)
    q_key_hi = p_s.to(torch.float64) * SCALE + (target_mass + peak_tol)
    lo = torch.searchsorted(row_key, q_key_lo, right=False)
    hi = torch.searchsorted(row_key, q_key_hi, right=True)
    win = (hi - lo).clamp(min=0, max=max_window)

    offsets = torch.arange(max_window, device=dev, dtype=torch.int64)[None, :]  # (1, W)
    idx = (lo[:, None] + offsets).clamp(max=R - 1)  # (Q, W)
    in_win = (offsets < win[:, None]) & p_ok[:, None]

    # Exact stoichiometric & precursor-cap gating on matched candidate rows
    r_m = row_mass[idx]
    ion_m = r_m + p_off[:, None]
    p_pmz = spec_pmz[p_s][:, None]
    pmz_tol = torch.clamp(MATCH_PPM * 1e-6 * p_pmz, min=MATCH_ABS)
    r_h = row_h[idx]
    n_h = r_h + h_shift + dh_ion[p_s][:, None] - dh_loss

    valid = in_win & (n_h >= 0) & (ion_m > 1.0) & (ion_m <= p_pmz + pmz_tol)
    if dc:
        valid &= row_c[idx] >= dc
    if dn:
        valid &= row_n[idx] >= dn
    if do:
        valid &= row_o[idx] >= do
    if dp:
        valid &= row_p[idx] >= dp
    if ds:
        valid &= row_s[idx] >= ds
    # Exact tolerance recheck
    valid &= torch.abs(peak_mz[:, None] - ion_m) <= peak_tol[:, None]

    return valid.any(dim=1), valid.sum(dtype=torch.int64)


def audit_panel(
    panel_name: str,
    stage_path: Path,
    labels_df: pl.DataFrame,
    bag_meta: pl.DataFrame,
    device: torch.device,
    workers: int = 2,
) -> dict:
    panel = open_staged(stage_path)
    n_inst = len(panel.cell_index)
    n_cand = panel.rows.height

    # Map each cell_index -> (bag_id, is_true, adduct)
    joined = (
        panel.rows.select("cell_index", "panel", "bag_id", "qid", "row", "ik14")
        .join(labels_df.select("panel", "bag_id", "qid", "row", "ik14", "is_true"),
              on=["panel", "bag_id", "qid", "row", "ik14"], how="left")
        .join(bag_meta.select("bag_id", "adduct"), on="bag_id", how="left")
    )
    assert np.array_equal(joined["cell_index"].to_numpy(), np.arange(n_cand))
    cand_is_true = joined["is_true"].to_numpy().astype(bool)
    cand_bag = joined["bag_id"].to_numpy()
    cand_adduct = joined["adduct"].to_numpy()

    # Track per-instance explained_w for:
    # - base42 (Forward-v5)
    # - each candidate loss under H={0} (2 cols) and H={-1,0,+1} (6 cols), BOTH proton+carrier
    # - also track proton-only vs carrier-only for H={-1,0,+1} to see carrier contribution!
    n_losses = len(CANDIDATE_LOSSES)
    # Channels: 0=base42, 1..n_losses=base42+loss(H0), n_losses+1..2*n_losses=base42+loss(H1),
    # 2*n_losses+1=base42+ALL_top_H0, 2*n_losses+2=base42+ALL_top_H1
    # Even better: store per-instance explained_w for:
    #   base (1), each loss H0 (n_losses), each loss H1 (n_losses), each loss H1_carrier_only (n_losses)
    #   AND combined subsets!
    exp_base = np.zeros(n_inst, dtype=np.float32)
    exp_h0 = np.zeros((n_losses, n_inst), dtype=np.float32)
    exp_h1 = np.zeros((n_losses, n_inst), dtype=np.float32)
    exp_h1_car = np.zeros((n_losses, n_inst), dtype=np.float32)
    # Combined sets to test directly:
    # set_top7_h0: CO, CO2, NH3, CH3OH, HCOOH, C2H4O2, CH2O (H=0, 14 cols -> 56 total <= 63)
    # set_top10_h0: + C2H2O, 3H2O, H2O+CO2 (20 cols -> 62 total <= 63)
    # set_top3_h1: CO, CO2, NH3 (H=-1,0,+1, 18 cols -> 60 total <= 63)
    # set_top7_h1: CO, CO2, NH3, CH3OH, HCOOH, C2H4O2, CH2O (H=-1,0,+1, 42 cols -> 84 total)
    # set_top10_h1: + C2H2O, 3H2O, H2O+CO2 (60 cols -> 102 total)
    # set_all20_h1: all 20 losses (H=-1,0,+1, 120 cols -> 162 total)
    COMBOS = {
        "top7_H0_56items": (0, 1, 2, 3, 4, 5, 6),
        "top10_H0_62items": (0, 1, 2, 3, 4, 5, 6, 7, 8, 11),
        "top3_H1_60items": (0, 1, 2),
        "top7_H1_84items": (0, 1, 2, 3, 4, 5, 6),
        "top10_H1_102items": (0, 1, 2, 3, 4, 5, 6, 7, 8, 11),
        "all20_H1_162items": tuple(range(n_losses)),
    }
    exp_combos = {k: np.zeros(n_inst, dtype=np.float32) for k in COMBOS}
    edges_base = 0
    edges_h0 = np.zeros(n_losses, dtype=np.int64)
    edges_h1 = np.zeros(n_losses, dtype=np.int64)

    t0 = time.monotonic()
    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step : step + 2])
        n_real = b - a
        shape = panel.shapes[bucket]
        views_cpu = shape.views(raw)
        v = {k: torch.as_tensor(arr, device=device) for k, arr in views_cpu.items()}
        r_b, r_x, at = _rows(v, shape, native_order=False)

        S = shape.spectra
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

        def _spec_explained(hit_mask: torch.Tensor) -> np.ndarray:
            w_hit = torch.where(hit_mask, peak_w, torch.zeros_like(peak_w))
            out = torch.zeros(S, device=device, dtype=torch.float32)
            out.scatter_add_(0, peak_spec, w_hit)
            return out[:n_real].cpu().numpy()

        # 1. Baseline 42 items
        base_hit = torch.zeros_like(peak_mz, dtype=torch.bool)
        for hi in range(N_H):
            h_s = hi - 3
            for l_w in range(N_LOSS):
                for ck in range(N_CARRIER):
                    h_m, ne = _match_column_mask(
                        row_key, row_mass, row_c, row_h, row_n, row_o, row_p, row_s,
                        peak_spec, peak_mz, peak_tol,
                        spec_charge, spec_carrier_mass, spec_carrier_h, spec_pmz, spec_valid,
                        h_shift=h_s, loss_mass=l_w * M_H2O, dc=0, dh_loss=2 * l_w, dn=0, do=l_w, dp=0, ds=0,
                        carrier_k=ck,
                    )
                    base_hit |= h_m
                    edges_base += int(ne.item())
        exp_base[a:b] = _spec_explained(base_hit)

        # 2. Each candidate neutral loss
        loss_h0_masks = []
        loss_h1_masks = []
        for li, spec in enumerate(CANDIDATE_LOSSES):
            m_h0 = torch.zeros_like(base_hit)
            m_h1 = torch.zeros_like(base_hit)
            m_h1_car = torch.zeros_like(base_hit)
            for h_s in (-1, 0, 1):
                for ck in (0, 1):
                    h_m, ne = _match_column_mask(
                        row_key, row_mass, row_c, row_h, row_n, row_o, row_p, row_s,
                        peak_spec, peak_mz, peak_tol,
                        spec_charge, spec_carrier_mass, spec_carrier_h, spec_pmz, spec_valid,
                        h_shift=h_s, loss_mass=spec.mass,
                        dc=spec.c, dh_loss=spec.h, dn=spec.n, do=spec.o, dp=spec.p, ds=spec.s,
                        carrier_k=ck,
                    )
                    m_h1 |= h_m
                    edges_h1[li] += int(ne.item())
                    if h_s == 0:
                        m_h0 |= h_m
                        edges_h0[li] += int(ne.item())
                    if ck == 1:
                        m_h1_car |= h_m
            loss_h0_masks.append(m_h0)
            loss_h1_masks.append(m_h1)
            exp_h0[li, a:b] = _spec_explained(base_hit | m_h0)
            exp_h1[li, a:b] = _spec_explained(base_hit | m_h1)
            exp_h1_car[li, a:b] = _spec_explained(base_hit | m_h1_car)

        for cname, idxs in COMBOS.items():
            comb = base_hit.clone()
            use_h0 = "_H0_" in cname
            src = loss_h0_masks if use_h0 else loss_h1_masks
            for li in idxs:
                comb |= src[li]
            exp_combos[cname][a:b] = _spec_explained(comb)

        if (step + 1) % 256 == 0 or (step + 1) == len(panel):
            print(f"[{panel_name}] {step + 1}/{len(panel)} tiles ({time.monotonic() - t0:.1f}s)", flush=True)

    # Aggregate per candidate (mean across scans of the candidate)
    cells = panel.cell_index
    counts = np.bincount(cells, minlength=n_cand).astype(np.float64)

    def _agg_cand(arr_inst: np.ndarray) -> np.ndarray:
        return np.bincount(cells, weights=arr_inst.astype(np.float64), minlength=n_cand) / np.maximum(counts, 1.0)

    def _summarize(cand_vals: np.ndarray, base_cand: np.ndarray, adduct_filter: str | None = None) -> dict:
        mask = np.ones(n_cand, dtype=bool) if adduct_filter is None else (cand_adduct == adduct_filter)
        t_m = mask & cand_is_true
        r_m = mask & (~cand_is_true)
        if not t_m.any():
            return {}
        t_base = float(base_cand[t_m].mean())
        r_base = float(base_cand[r_m].mean())
        t_val = float(cand_vals[t_m].mean())
        r_val = float(cand_vals[r_m].mean())
        t_lift = t_val - t_base
        r_lift = r_val - r_base
        # Per-bag truth lift minus mean rival lift (only bags with truth present)
        df = pl.DataFrame({
            "bag_id": cand_bag[mask],
            "is_true": cand_is_true[mask],
            "lift": (cand_vals - base_cand)[mask],
        })
        t_bag = df.filter("is_true").group_by("bag_id").agg(pl.col("lift").mean().alias("t_lift"))
        r_bag = df.filter(~pl.col("is_true")).group_by("bag_id").agg(pl.col("lift").mean().alias("r_lift"))
        j = t_bag.join(r_bag, on="bag_id", how="inner")
        diff = (j["t_lift"] - j["r_lift"]).to_numpy()
        return {
            "n_bags": int(j.height),
            "truth_base": round(t_base, 5),
            "truth_val": round(t_val, 5),
            "truth_lift": round(t_lift, 5),
            "rival_lift": round(r_lift, 5),
            "sep_lift": round(float(diff.mean()), 5) if len(diff) else 0.0,
            "bag_win_rate": round(float((diff > 0).mean()), 4) if len(diff) else 0.0,
            "truth_lt50_base": round(float((base_cand[t_m] < 0.5).mean()), 4),
            "truth_lt50_val": round(float((cand_vals[t_m] < 0.5).mean()), 4),
        }

    base_c = _agg_cand(exp_base)
    res: dict = {
        "panel": panel_name,
        "wall_s": round(time.monotonic() - t0, 1),
        "edges_base": int(edges_base),
        "base_summary": _summarize(base_c, base_c),
        "per_loss_H0": {},
        "per_loss_H1": {},
        "per_loss_H1_carrier_only": {},
        "combos": {},
        "by_adduct": {},
    }
    for li, spec in enumerate(CANDIDATE_LOSSES):
        res["per_loss_H0"][spec.name] = _summarize(_agg_cand(exp_h0[li]), base_c) | {
            "edge_ratio": round(float(edges_h0[li] / max(edges_base, 1)), 4)
        }
        res["per_loss_H1"][spec.name] = _summarize(_agg_cand(exp_h1[li]), base_c) | {
            "edge_ratio": round(float(edges_h1[li] / max(edges_base, 1)), 4)
        }
        res["per_loss_H1_carrier_only"][spec.name] = _summarize(_agg_cand(exp_h1_car[li]), base_c)

    for cname, arr in exp_combos.items():
        c_c = _agg_cand(arr)
        res["combos"][cname] = _summarize(c_c, base_c)

    for ad in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+Cl]-"):
        ad_res = {"base": _summarize(base_c, base_c, ad)}
        if not ad_res["base"]:
            continue
        for cname, arr in exp_combos.items():
            ad_res[cname] = _summarize(_agg_cand(arr), base_c, ad)
        res["by_adduct"][ad] = ad_res

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    seals = native_report.Inputs()
    stages, _ = panel_paths(args.data, seals, full_w1=False)
    labels_root = args.data / LABELS
    seal = native_report.read(seals.bind(labels_root / "report.json"))
    device = torch.device("cuda")

    report = {}
    for pname in (native_report.H1, native_report.NP500):
        labels_df = pl.read_parquet(
            seals.bind(labels_root / f"{pname}.parquet", seal["outputs"][f"{pname}.parquet"]),
            columns=["panel", "bag_id", "qid", "row", "ik14", "is_true"],
        )
        meta = _bag_meta(stages[pname])
        report[pname] = audit_panel(pname, stages[pname], labels_df, meta, device, workers=args.workers)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
