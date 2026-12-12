"""Per-Atom MCS Correctness (Atom-pLDDT) Head attached onto frozen SpecUni v29.

Inputs (all derived from frozen `SpecUni v29` MoleculeEncoder + MultiScanBagEncoder + Head-1):
  1. `atom_ev (B_q, C, A_max, 20)`: Multi-scale per-atom fragment-explanation & absent-ion evidence
     projected onto exact real fragment atom bitmasks (`frag_lo`/`frag_hi`):
     - observed-peak soft/hard support, size-weighted specific support (`1/sqrt(frag_size)`),
       sub-half-molecule support (`frag_frac < 0.5`), complement-fragment support, brightest
       supported peak, gain, ppm mass accuracy, log_p_det, log1p(matched_peaks)
     - predicted-but-absent bright ions: total absent mass, size-weighted specific absence,
       sub-half absence, brightest absent ion, complement absence, log-odds ratio
     - global candidate spectrum fit context (`bilateral_ll`, `explained`, `unmatched_mass`)
       and coverage-normalized support/absence ratios.
  2. `peak_cand_feat (B_q, C, P_max, 4)`: Per-peak candidate explanation residuals (`resp`,
     `supported`, `asinh(gain)`, unexplained peak weight) so atom-peak cross-attention sees
     BOTH explained peaks AND bright unexplained observed peaks!
  3. `atom_peak_bias (B_q, C, A_max, P_max)`: Physical fragment-bitmask match matrix between
     heavy atom `a` and observed peak `p`.
  4. `mol_bond_adj (B_q, C, A_max, A_max)`: Covalent bond adjacency (extended to 2-hop graph
     distance) for bond-contextual message passing that resolves fragment set-differences.

Anti-shortcut architecture:
  - NO direct skip connection from frozen `atom_states` to the output logit `z_atom`!
  - `atom_states` only queries observed peaks in Atom-Peak Cross-Attention and enters the
    fused representation through a spectrum-evidence gate `ev_gate(h_ev, h_cross)`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from casmi.e2s.gpumatch import expand, segments
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.specuni.data import (
    build_gpu_mol_graph_aux,
    build_spec_bag_tensors_gpu,
    compute_wl_for_unified_batch,
)
from casmi.specuni.model import SpecUni

N_ATOM_EV = 20
N_PEAK_CAND_FEAT = 4


@dataclass
class AtomPLDDTConfig:
    """Hyperparameters for `AtomPLDDTHead`."""

    d_mol: int = 256
    d_spec: int = 384
    d_head: int = 128
    n_heads: int = 4
    n_graph_layers: int = 2
    a_max: int = 80
    dropout: float = 0.05
    n_atom_ev: int = N_ATOM_EV
    n_peak_cand_feat: int = N_PEAK_CAND_FEAT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_formula_atom_fractions_and_sizes(
    raw: dict[str, torch.Tensor],
    physical: dict[str, torch.Tensor],
    a_max: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-formula atom membership fraction `form_atoms (U, a_max)`,
    fragment heavy-atom count `frag_size (U,)`, and parent molecule heavy-atom count `mol_size (U,)`.
    """
    dev = raw["frag_lo"].device
    if "formula_mol" in physical:
        U = int(physical["formula_mol"].shape[0])
    elif "n_formulas" in physical:
        U = int(physical["n_formulas"])
    else:
        U = max(1, int(physical["row_formula"].max().item()) + 1)

    f_lo = raw["frag_lo"]
    f_hi = raw["frag_hi"]
    F_tot = int(f_lo.shape[0])
    fm, _, fv, _ = segments(raw["m_frags"].long(), F_tot)
    nu = raw["m_formulas"].long()
    ustart = torch.cumsum(nu, dim=0) - nu
    f_u = (ustart[fm] + raw["frag_formula"].long()).clamp(0, U - 1)

    form_sum = torch.zeros((U, a_max), dtype=torch.float32, device=dev)
    form_cnt = torch.zeros((U,), dtype=torch.float32, device=dev)
    n_lo = min(a_max, 64)
    bits_lo = torch.arange(n_lo, device=dev, dtype=torch.int64)
    bits_hi = torch.arange(max(0, a_max - 64), device=dev, dtype=torch.int64)
    chunk = 65536
    for f0 in range(0, F_tot, chunk):
        f1 = min(f0 + chunk, F_tot)
        fv_c = fv[f0:f1].float()
        fu_c = f_u[f0:f1]
        lo_m = ((f_lo[f0:f1, None] >> bits_lo[None, :]) & 1).float()
        if a_max > 64:
            hi_m = ((f_hi[f0:f1, None] >> bits_hi[None, :]) & 1).float()
            bits_c = torch.cat((lo_m, hi_m), dim=-1)
        else:
            bits_c = lo_m
        form_sum.index_add_(0, fu_c, bits_c * fv_c[:, None])
        form_cnt.index_add_(0, fu_c, fv_c)

    form_atoms = form_sum / form_cnt.clamp_min(1.0)[:, None]
    frag_size = form_atoms.sum(dim=-1).clamp_min(1.0)

    if "formula_mol" in physical:
        f_mol = physical["formula_mol"].long().clamp(0, raw["m_atoms"].shape[0] - 1)
        mol_size = raw["m_atoms"].float()[f_mol].clamp_min(1.0)
    else:
        mol_size = torch.ones((U,), dtype=torch.float32, device=dev)
        na = raw["m_atoms"].float()
        for f0 in range(0, F_tot, chunk):
            f1 = min(f0 + chunk, F_tot)
            mol_size[f_u[f0:f1]] = na[fm[f0:f1]].clamp_min(1.0)
    return form_atoms, frag_size, mol_size


@torch.no_grad()
def extract_frozen_specuni_features(
    model: SpecUni,
    raw: dict[str, torch.Tensor],
    shape,
    meta: dict[str, torch.Tensor],
    *,
    hits: int = 4,
    p_max: int | None = None,
    s_max: int | None = None,
) -> dict[str, torch.Tensor]:
    """Run ONLY frozen `SpecUni v29` MoleculeEncoder + MultiScanBagEncoder + Head-1 Forward,
    and extract rich multi-scale per-atom fragment-explanation tensors + atom-peak match matrices.

    Skips Head 2 TreeCross, Head 3 SpecDuel, Head 4 Absent, and RAG completely for maximum speed.
    """
    dev = raw["n"].device
    a_max = int(model.cfg.a_max)
    p_max_eff = int(model.cfg.p_max if p_max is None else p_max)
    s_max_eff = int(meta["bag_s_valid"].shape[1] if s_max is None else s_max)

    # 1. Expand packed batch & compute peak features
    batch, physical = expand(raw, shape)
    if "peak_feat" not in batch:
        s_peaks = raw["s_peaks"].long()
        up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
        up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
        up_feat = gpu_peak_features(
            raw["p_mz"].double(),
            raw["p_w"].float(),
            up_spec_pad,
            raw["s_pmz"].double(),
            s_peaks,
        )
        up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
        batch["peak_feat"] = up_feat[physical["peak_u"].long()]

    cand_mol = meta["cand_mol"].long()
    cand_valid = meta["cand_valid"].bool()
    inst_to_bag = meta["inst_to_bag"].long()
    inst_to_cand = meta["inst_to_cand"].long()
    inst_valid = meta["inst_valid"].bool()
    B_tot, C = cand_mol.shape

    # 2. Build graph aux + dense spectrum bag + grid_peak_idx (exact parity with SpecUni data.py)
    mol_bond_adj, mol_is_hetero, _ = build_gpu_mol_graph_aux(raw, shape, a_max=a_max)
    if "sb_mz" in meta and "peak_scan_local" in meta:
        spec_batch = {k[3:]: v for k, v in meta.items() if k.startswith("sb_")}
        peak_scan_local = meta["peak_scan_local"]
    else:
        spec_batch, peak_scan_local = build_spec_bag_tensors_gpu(
            raw, shape, meta["bag_scans"], meta["bag_s_valid"], p_max=p_max_eff, s_max=s_max_eff
        )

    # Compute exact grid_peak_idx (B_tot, C, P) into Head-1 flat peak array (Q,)
    Q = int(shape.peaks)
    S = int(shape.spectra)
    G = int(meta["group_bag"].shape[0])
    inst_group = meta["inst_group"].long()
    gi_flat = torch.full(((G + 1) * C,), S - 1, dtype=torch.long, device=dev)
    slot_id = torch.where(inst_valid, inst_group.clamp(0, G) * C + inst_to_cand.clamp(0, C - 1), G * C)
    gi_flat.scatter_(0, slot_id, torch.where(inst_valid, torch.arange(S, device=dev), S - 1))
    group_inst = gi_flat[: G * C].view(G, C)

    s_peaks = raw["s_peaks"].long()
    inst_isp = torch.where(inst_valid, raw["i_spec"].long().clamp(0, max(0, int(shape.uspectra) - 1)), 0)
    inst_npk = torch.where(inst_valid, s_peaks[inst_isp], 0)
    inst_pstart = torch.cumsum(inst_npk, dim=0) - inst_npk

    s_cap = int(meta["bag_s_valid"].shape[1])
    bs_to_g = meta["bs_to_g"].long()
    p_spos = peak_scan_local[..., 0]
    p_loc = peak_scan_local[..., 1]
    p_has = p_spos >= 0
    b_ar = torch.arange(B_tot, device=dev)[:, None]
    p_gid = torch.where(p_has, bs_to_g[b_ar, p_spos.clamp(0, max(0, s_cap - 1))], -1)
    p_gid_ok = p_gid >= 0
    p_inst = group_inst[p_gid.clamp(0, max(0, G - 1))]  # (B_tot, P, C)
    p_flat = (inst_pstart[p_inst] + p_loc[:, :, None].clamp(min=0)).clamp(0, max(0, Q - 1))
    P_cur = int(spec_batch["mz"].shape[1])
    grid_peak_idx = torch.where(
        p_gid_ok[:, None, :] & cand_valid[:, :, None],
        p_flat.transpose(1, 2),
        torch.full((B_tot, C, P_cur), -1, dtype=torch.long, device=dev),
    )

    # 3. Frozen MoleculeEncoder + FragmentCascade ONCE (`O(N_mol)`)
    mol_out = model.encode_molecules_once(
        batch,
        meta["physchem"],
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
    )

    # 4. Frozen Head-1 Forward-v5 emission + matching + top-32 absent ions
    _, row_wl_u = compute_wl_for_unified_batch(
        raw, shape, cand_mol, cand_valid, inst_to_bag, inst_to_cand, inst_valid, a_max=a_max
    )
    fwd_ev = model.run_head1_forward(
        mol_out,
        batch,
        physical,
        edges=shape.edges,
        hits=hits,
        row_wl_u=row_wl_u,
    )

    # 5. Frozen MultiScanBagEncoder ONCE (`O(B_tot)`)
    qp, _z_spec, w_spec, pv_spec, _sv, _se = model.encode_spectrum_once(
        spec_batch, bag_ion_feat=meta.get("bag_ion_feat")
    )

    # 6. Multi-scale Per-Atom Fragment-Explanation & Absence Features + Atom-Peak Bias
    form_atoms, frag_size, mol_size = _compute_formula_atom_fractions_and_sizes(raw, physical, a_max=a_max)
    U = int(form_atoms.shape[0])
    row_form = physical["row_formula"].long().clamp(0, U - 1)
    R = int(row_form.shape[0])
    frag_frac = (frag_size / mol_size).clamp(0.0, 1.0)  # (U,)
    inv_sqrt_size = torch.rsqrt(frag_size.clamp_min(1.0))  # (U,)
    is_small_half = (frag_frac < 0.50).float()  # (U,)
    not_intact_u = (frag_size < (mol_size - 0.5)).float()  # (U,)

    # 6a. Observed-peak matched edges -> per-instance (S, a_max) & per-peak atom match (Q, a_max)
    e_peak = fwd_ev["e_peak"].long()
    e_row = fwd_ev["e_row"].long().clamp(0, max(0, R - 1))
    ew = fwd_ev["ew"].float()
    real_e = fwd_ev["real_e"].bool()
    peak_w = fwd_ev["peak_w"].float()
    peak_spec = fwd_ev["peak_spec"].long()
    supported = fwd_ev["supported"].float()
    resp = fwd_ev["resp"].float()
    gain = fwd_ev["gain"].float().clamp(-5.0, 5.0)
    dmz_abs = fwd_ev["dmz_ppm"].float().abs().clamp(0.0, 3.0)
    lpd_pk = (-fwd_ev["log_p_det_peak"].float().clamp(-15.0, 0.0)) / 15.0

    ep_safe = torch.where(real_e, e_peak.clamp(0, max(0, Q - 1)), torch.zeros_like(e_peak))
    e_spec = peak_spec[ep_safe].clamp(0, max(0, S - 1))
    e_u = row_form[e_row]
    e_ok = real_e.float()
    e_pw = peak_w[ep_safe]
    e_resp = resp[ep_safe]
    e_supp = supported[ep_safe]
    e_gain = gain[ep_safe]
    e_dmz = dmz_abs[ep_safe]
    e_lpd = lpd_pk[ep_safe]

    w_soft = e_ok * ew * e_pw * e_resp
    w_hard = e_ok * ew * e_pw * e_supp
    w_cnt = e_ok * ew * e_resp

    inst_supp_all = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_hard = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_small = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_half = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_comp = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_max = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_gain = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_ppm = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_lpd = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    inst_supp_npk = torch.zeros((S, a_max), dtype=torch.float32, device=dev)
    peak_atom_prob = torch.zeros((Q, a_max), dtype=torch.float32, device=dev)

    chunk = 65536
    E_tot = int(e_peak.shape[0])
    for e0 in range(0, E_tot, chunk):
        e1 = min(e0 + chunk, E_tot)
        eu_c = e_u[e0:e1]
        es_c = e_spec[e0:e1]
        ep_c = ep_safe[e0:e1]
        fa_c = form_atoms[eu_c]  # (chunk, a_max)
        ws_c = w_soft[e0:e1, None]
        wh_c = w_hard[e0:e1, None]
        wc_c = w_cnt[e0:e1, None]
        isq_c = inv_sqrt_size[eu_c, None]
        ihf_c = is_small_half[eu_c, None]
        ni_c = not_intact_u[eu_c, None]

        inst_supp_all.index_add_(0, es_c, ws_c * fa_c)
        inst_supp_hard.index_add_(0, es_c, wh_c * fa_c)
        inst_supp_small.index_add_(0, es_c, (ws_c * isq_c) * fa_c)
        inst_supp_half.index_add_(0, es_c, (ws_c * ihf_c) * fa_c)
        inst_supp_comp.index_add_(0, es_c, (ws_c * ni_c) * (1.0 - fa_c))
        inst_supp_gain.index_add_(0, es_c, (ws_c * e_gain[e0:e1, None]) * fa_c)
        inst_supp_ppm.index_add_(0, es_c, (ws_c * e_dmz[e0:e1, None]) * fa_c)
        inst_supp_lpd.index_add_(0, es_c, (ws_c * e_lpd[e0:e1, None]) * fa_c)
        inst_supp_npk.index_add_(0, es_c, wc_c * fa_c)

        # Max brightest supported peak containing atom a
        inst_supp_max.scatter_reduce_(
            0, es_c[:, None].expand(-1, a_max), ws_c * fa_c, reduce="amax", include_self=True
        )
        # Physical peak-to-atom match probability (for Atom-Peak Cross-Attention bias!)
        peak_atom_prob.index_add_(0, ep_c, (e_ok[e0:e1] * ew[e0:e1])[:, None] * fa_c)

    # 6b. Predicted-but-ABSENT bright ions -> per-instance (S, a_max)
    top_p = fwd_ev["top_p"].float()  # (S, T)
    top_valid = fwd_ev["top_valid"].bool()  # (S, T)
    top_row = fwd_ev["top_row"].long().clamp(0, max(0, R - 1))  # (S, T)
    top_u = row_form[top_row]  # (S, T)
    top_mask = form_atoms[top_u]  # (S, T, a_max)
    top_ni = not_intact_u[top_u] > 0.5
    w_abs = torch.where(top_valid & top_ni, top_p, torch.zeros_like(top_p))  # (S, T)
    w_abs_small = w_abs * inv_sqrt_size[top_u]
    w_abs_half = w_abs * is_small_half[top_u]

    inst_abs_all = (w_abs[:, :, None] * top_mask).sum(dim=1)
    inst_abs_small = (w_abs_small[:, :, None] * top_mask).sum(dim=1)
    inst_abs_half = (w_abs_half[:, :, None] * top_mask).sum(dim=1)
    inst_abs_max = (w_abs[:, :, None] * top_mask).amax(dim=1)
    inst_abs_comp = (w_abs[:, :, None] * (1.0 - top_mask)).sum(dim=1)

    # 6c. Aggregate per-instance stats across scans for each (bag, cand)
    bc_idx = (inst_to_bag.clamp(0, B_tot - 1) * C + inst_to_cand.clamp(0, C - 1)).long()
    iv_f = inst_valid.float()
    cnt_bc = torch.zeros((B_tot * C,), dtype=torch.float32, device=dev).scatter_add_(0, bc_idx, iv_f).clamp_min(1.0)

    def _agg_atom(x_sa: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((B_tot * C, a_max), dtype=torch.float32, device=dev)
        out.index_add_(0, bc_idx, x_sa * iv_f[:, None])
        return (out / cnt_bc[:, None]).view(B_tot, C, a_max)

    def _agg_scalar(x_s: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((B_tot * C,), dtype=torch.float32, device=dev)
        out.scatter_add_(0, bc_idx, x_s.float() * iv_f)
        return (out / cnt_bc).view(B_tot, C)

    s_all = _agg_atom(inst_supp_all)
    s_hard = _agg_atom(inst_supp_hard)
    s_small = _agg_atom(inst_supp_small)
    s_half = _agg_atom(inst_supp_half)
    s_comp = _agg_atom(inst_supp_comp)
    s_max = _agg_atom(inst_supp_max)
    s_gain = _agg_atom(inst_supp_gain) / s_all.clamp_min(1e-4)
    s_ppm = _agg_atom(inst_supp_ppm) / s_all.clamp_min(1e-4)
    s_lpd = _agg_atom(inst_supp_lpd) / s_all.clamp_min(1e-4)
    s_npk = torch.log1p(_agg_atom(inst_supp_npk).clamp_min(0.0))

    a_all = _agg_atom(inst_abs_all)
    a_small = _agg_atom(inst_abs_small)
    a_half = _agg_atom(inst_abs_half)
    a_max_v = _agg_atom(inst_abs_max)
    a_comp = _agg_atom(inst_abs_comp)

    log_ratio_small = torch.log((s_small + 1e-3) / (a_small + 1e-3)).clamp(-6.0, 6.0) / 6.0

    # Global spectrum-fit context (strictly spectrum-dependent!)
    ll_fwd = _agg_scalar(fwd_ev["bilateral_ll"])
    expl_bc = _agg_scalar(fwd_ev["explained"])
    unm_bc = _agg_scalar(fwd_ev["unmatched_mass"])

    # Within-molecule z-normalized contrast of (s_small - a_small) (helps localize sharp peaks)
    na = raw["m_atoms"].long()
    cm_safe = cand_mol.clamp(0, max(0, int(na.shape[0]) - 1))
    a_ar = torch.arange(a_max, device=dev)[None, None, :]
    atom_valid = (a_ar < na[cm_safe][:, :, None].clamp(max=a_max)) & cand_valid[:, :, None]
    av_f = atom_valid.float()
    n_va = av_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    raw_diff = s_small - a_small
    diff_mean = (raw_diff * av_f).sum(dim=-1, keepdim=True) / n_va
    diff_centered = (raw_diff - diff_mean) * av_f

    # Stack 20-channel per-atom evidence tensor (all strictly spectrum-dependent!)
    ll_exp = (ll_fwd.clamp(-12.0, 2.0) / 6.0)[:, :, None].expand(B_tot, C, a_max)
    expl_exp = expl_bc.clamp(0.0, 1.0)[:, :, None].expand(B_tot, C, a_max)
    unm_exp = unm_bc.clamp(0.0, 1.0)[:, :, None].expand(B_tot, C, a_max)

    atom_ev = torch.stack(
        [
            s_all.clamp(0.0, 5.0),
            s_hard.clamp(0.0, 5.0),
            s_small.clamp(0.0, 5.0),
            s_half.clamp(0.0, 5.0),
            s_comp.clamp(0.0, 5.0),
            s_max.clamp(0.0, 2.0),
            s_gain.clamp(-5.0, 5.0) / 5.0,
            s_ppm.clamp(0.0, 3.0) / 3.0,
            s_lpd.clamp(0.0, 1.0),
            s_npk.clamp(0.0, 5.0) / 5.0,
            a_all.clamp(0.0, 5.0),
            a_small.clamp(0.0, 5.0),
            a_half.clamp(0.0, 5.0),
            a_max_v.clamp(0.0, 2.0),
            a_comp.clamp(0.0, 5.0),
            log_ratio_small,
            diff_centered.clamp(-3.0, 3.0),
            ll_exp,
            expl_exp,
            unm_exp,
        ],
        dim=-1,
    )
    atom_ev = torch.where(atom_valid[..., None], atom_ev, torch.zeros_like(atom_ev))

    # 6d. Per-peak candidate explanation features (B_tot, C, P, 4) & atom-peak match bias (B_tot, C, A, P)
    gp_ok = (grid_peak_idx >= 0) & cand_valid[:, :, None]
    gp_safe = grid_peak_idx.clamp(0, max(0, Q - 1))
    pk_resp = torch.where(gp_ok, resp[gp_safe], torch.zeros_like(gp_safe, dtype=torch.float32))
    pk_supp = torch.where(gp_ok, supported[gp_safe], torch.zeros_like(gp_safe, dtype=torch.float32))
    pk_gain = torch.where(gp_ok, gain[gp_safe] / 5.0, torch.zeros_like(gp_safe, dtype=torch.float32))
    pk_unexpl_w = torch.where(gp_ok, w_spec[:, None, :] * (1.0 - pk_resp).clamp(0.0, 1.0), torch.zeros_like(pk_resp))
    peak_cand_feat = torch.stack([pk_resp, pk_supp, pk_gain, pk_unexpl_w], dim=-1)  # (B_tot, C, P, 4)

    # Physical atom-peak match matrix: (B_tot, C, A_max, P_cur) in [0, 1]
    gp_atom_prob = peak_atom_prob[gp_safe] * gp_ok[..., None].float()  # (B_tot, C, P, A_max)
    atom_peak_bias = gp_atom_prob.transpose(-1, -2).contiguous()  # (B_tot, C, A_max, P)
    atom_peak_bias = torch.where(atom_valid[..., None], atom_peak_bias, torch.zeros_like(atom_peak_bias))

    # Gather per-candidate atom_states & bond_adj
    atom_states_bc = mol_out.atom_states[cm_safe] * atom_valid[..., None].to(mol_out.atom_states.dtype)
    bond_adj_bc = mol_bond_adj[cm_safe]  # (B_tot, C, A_max, A_max)

    # Also return untrained error-map-v1 channels (e_abs, e_supp) for exact baseline comparison!
    return {
        "atom_states": torch.nan_to_num(atom_states_bc.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "atom_valid": atom_valid,
        "atom_ev": torch.nan_to_num(atom_ev.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "qp": torch.nan_to_num(qp.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "peak_valid": pv_spec,
        "peak_cand_feat": torch.nan_to_num(peak_cand_feat.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "atom_peak_bias": torch.nan_to_num(atom_peak_bias.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "bond_adj": bond_adj_bc.detach(),
        "ll_fwd": torch.nan_to_num(ll_fwd.detach(), nan=-10.0, posinf=0.0, neginf=-10.0),
        "e_abs_v1": torch.nan_to_num(a_all.detach(), nan=0.0, posinf=0.0, neginf=0.0),
        "e_supp_v1": torch.nan_to_num(s_hard.detach(), nan=0.0, posinf=0.0, neginf=0.0),
    }


def _bond_distance_classes(bond_adj: torch.Tensor) -> torch.Tensor:
    """Compute 4-class graph proximity tensor `(..., A, A)` in `{0: self, 1: 1-hop, 2: 2-hop, 3: >=3-hop}`."""
    A = bond_adj.shape[-1]
    adj1 = (bond_adj > 0).float()
    adj2 = (torch.matmul(adj1, adj1) > 0.5)
    eye = torch.eye(A, device=bond_adj.device, dtype=torch.bool)
    dist = torch.full(bond_adj.shape, 3, dtype=torch.long, device=bond_adj.device)
    dist = torch.where(adj2, torch.full_like(dist, 2), dist)
    dist = torch.where(adj1 > 0.5, torch.full_like(dist, 1), dist)
    dist = torch.where(eye, torch.zeros_like(dist), dist)
    return dist


class AtomPeakCrossAttention(nn.Module):
    """Physics-biased multi-head cross-attention from heavy atoms (Q) to observed spectrum peaks (K, V)."""

    def __init__(self, d_head: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_head % n_heads == 0
        self.d_head = d_head
        self.n_heads = n_heads
        self.head_dim = d_head // n_heads
        self.q_proj = nn.Linear(d_head, d_head, bias=False)
        self.k_proj = nn.Linear(d_head, d_head, bias=False)
        self.v_proj = nn.Linear(d_head, d_head, bias=False)
        self.out_proj = nn.Linear(d_head, d_head)
        self.norm_q = nn.LayerNorm(d_head)
        self.norm_kv = nn.LayerNorm(d_head)
        # Per-head learned bias on physical atom-peak match strength (positive heads attend explained, negative unexplained!)
        self.match_scale = nn.Parameter(torch.linspace(2.0, -1.0, n_heads))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,  # (N, A, d)
        kv_in: torch.Tensor,  # (N, P, d)
        peak_valid: torch.Tensor,  # (N, P) bool
        atom_peak_bias: torch.Tensor,  # (N, A, P) float
    ) -> torch.Tensor:
        N, A, D = q_in.shape
        P = kv_in.shape[1]
        H, hd = self.n_heads, self.head_dim

        q = self.q_proj(self.norm_q(q_in)).view(N, A, H, hd).transpose(1, 2)  # (N, H, A, hd)
        kv_n = self.norm_kv(kv_in)
        k = self.k_proj(kv_n).view(N, P, H, hd).transpose(1, 2)  # (N, H, P, hd)
        v = self.v_proj(kv_n).view(N, P, H, hd).transpose(1, 2)  # (N, H, P, hd)

        scale = 1.0 / math.sqrt(float(hd))
        attn_logits = torch.matmul(q, k.transpose(-1, -2)) * scale  # (N, H, A, P)
        attn_logits = attn_logits + self.match_scale.view(1, H, 1, 1) * atom_peak_bias[:, None, :, :].to(attn_logits.dtype)

        # Safe masking when a spectrum has 0 valid peaks
        has_pk = peak_valid.any(dim=-1)  # (N,)
        pk_mask = peak_valid[:, None, None, :]  # (N, 1, 1, P)
        attn_logits = attn_logits.masked_fill(~pk_mask, -1e4)
        attn_w = torch.softmax(attn_logits.float(), dim=-1).to(v.dtype)
        attn_w = attn_w * has_pk[:, None, None, None].to(v.dtype)
        attn_w = self.drop(attn_w)

        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(N, A, D)
        return self.out_proj(out)


class BondContextBlock(nn.Module):
    """Bond-distance biased Transformer block over heavy atoms to resolve fragment set-differences."""

    def __init__(self, d_head: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_head % n_heads == 0
        self.d_head = d_head
        self.n_heads = n_heads
        self.head_dim = d_head // n_heads
        self.norm1 = nn.LayerNorm(d_head)
        self.qkv = nn.Linear(d_head, 3 * d_head, bias=False)
        self.out_proj = nn.Linear(d_head, d_head)
        self.dist_bias = nn.Embedding(4, n_heads)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_head)
        self.ffn = nn.Sequential(
            nn.Linear(d_head, 2 * d_head),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_head, d_head),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,  # (N, A, d)
        atom_valid: torch.Tensor,  # (N, A) bool
        dist_cls: torch.Tensor,  # (N, A, A) long in {0,1,2,3}
    ) -> torch.Tensor:
        N, A, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(N, A, H, hd).transpose(1, 2)
        k = k.view(N, A, H, hd).transpose(1, 2)
        v = v.view(N, A, H, hd).transpose(1, 2)

        bias = self.dist_bias(dist_cls).permute(0, 3, 1, 2)  # (N, H, A, A)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(float(hd))) + bias.to(q.dtype)
        # Allow valid keys; prevent NaN on padded query positions via diagonal fallback
        key_ok = atom_valid[:, None, None, :] | torch.eye(A, device=x.device, dtype=torch.bool)[None, None, :, :]
        logits = logits.masked_fill(~key_ok, -1e4)
        w = self.drop(torch.softmax(logits.float(), dim=-1).to(v.dtype))
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(N, A, D)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x * atom_valid[..., None].to(x.dtype)


class AtomPLDDTHead(nn.Module):
    """Lightweight AlphaFold-style Per-Atom MCS Correctness Head (~0.75M params).

    Predicts per-atom correctness logits `atom_logit (B_q, C, A_max)` -> `p_atom = sigmoid(atom_logit)`
    estimating `P(atom a is in MCS(G_cand, G*) | G_cand, Spectrum)`.
    """

    def __init__(self, cfg: AtomPLDDTConfig | None = None):
        super().__init__()
        self.cfg = AtomPLDDTConfig() if cfg is None else cfg
        d = self.cfg.d_head

        self.ev_norm = nn.LayerNorm(self.cfg.n_atom_ev)
        self.ev_proj = nn.Sequential(
            nn.Linear(self.cfg.n_atom_ev, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.atom_ln = nn.LayerNorm(self.cfg.d_mol)
        self.atom_q_proj = nn.Linear(self.cfg.d_mol, d)
        self.atom_ctx_proj = nn.Linear(self.cfg.d_mol, d)

        self.qp_ln = nn.LayerNorm(self.cfg.d_spec)
        self.peak_kv_proj = nn.Sequential(
            nn.Linear(self.cfg.d_spec + self.cfg.n_peak_cand_feat, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.cross_attn = AtomPeakCrossAttention(d, self.cfg.n_heads, dropout=self.cfg.dropout)
        # Spectrum-evidence gate controlling how much atom chemical context enters post-cross-attn fusion
        self.spec_gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid(),
        )
        self.fuse_ln = nn.LayerNorm(d)

        self.graph_blocks = nn.ModuleList(
            [BondContextBlock(d, self.cfg.n_heads, dropout=self.cfg.dropout) for _ in range(self.cfg.n_graph_layers)]
        )

        self.out_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def forward(
        self,
        atom_states: torch.Tensor,  # (B, C, A, d_mol)
        atom_valid: torch.Tensor,  # (B, C, A) bool
        atom_ev: torch.Tensor,  # (B, C, A, 20)
        qp: torch.Tensor,  # (B, P, d_spec)
        peak_valid: torch.Tensor,  # (B, P) bool
        peak_cand_feat: torch.Tensor,  # (B, C, P, 4)
        atom_peak_bias: torch.Tensor,  # (B, C, A, P)
        bond_adj: torch.Tensor,  # (B, C, A, A)
    ) -> dict[str, torch.Tensor]:
        B, C, A, _ = atom_states.shape
        P = qp.shape[1]
        N = B * C

        av = atom_valid.reshape(N, A)
        a_st = self.atom_ln(atom_states.reshape(N, A, -1).float())
        h_ev = self.ev_proj(self.ev_norm(atom_ev.reshape(N, A, -1).float()))

        # Broadcast qp and peak_valid across C candidates
        qp_exp = self.qp_ln(qp.float())[:, None, :, :].expand(B, C, P, -1).reshape(N, P, -1)
        pv_exp = peak_valid[:, None, :].expand(B, C, P).reshape(N, P)
        kv_in = self.peak_kv_proj(torch.cat([qp_exp, peak_cand_feat.reshape(N, P, -1).float()], dim=-1))

        # Physics-biased Atom-Peak Cross-Attention
        q_in = self.atom_q_proj(a_st) + h_ev
        h_cross = self.cross_attn(q_in, kv_in, pv_exp, atom_peak_bias.reshape(N, A, P).float())

        # Spectrum-gated fusion (zero ungated topology shortcut!)
        g = self.spec_gate(torch.cat([h_ev, h_cross], dim=-1))
        h = self.fuse_ln(h_ev + h_cross + g * self.atom_ctx_proj(a_st))
        h = h * av[..., None].to(h.dtype)

        # Graph-contextual propagation along covalent bonds
        dist_cls = _bond_distance_classes(bond_adj.reshape(N, A, A))
        for blk in self.graph_blocks:
            h = blk(h, av, dist_cls)

        atom_logit = self.out_head(h).squeeze(-1).view(B, C, A)
        atom_logit = torch.where(atom_valid, atom_logit, torch.zeros_like(atom_logit))

        # Molecule-level graded confidence readouts (all finite, strictly over valid atoms)
        p_atom = torch.sigmoid(atom_logit)
        log_p = F.logsigmoid(atom_logit)
        av_f = atom_valid.float()
        n_va = av_f.sum(dim=-1).clamp_min(1.0)

        mol_mean_logp = (log_p * av_f).sum(dim=-1) / n_va
        mol_mean_p = (p_atom * av_f).sum(dim=-1) / n_va

        # Soft-min (tau=0.25) over valid atoms' log p_atom to catch localized wrong functional groups smoothly
        tau = 0.25
        neg_lp_masked = torch.where(atom_valid, -log_p / tau, torch.full_like(log_p, -1e4))
        has_any = atom_valid.any(dim=-1)
        softmin_lp = -tau * torch.logsumexp(neg_lp_masked, dim=-1)
        # Subtract tau * log(n_va) baseline? No: softmin <= min <= mean, and adding tau*log(n_va) cancels size bias!
        mol_softmin_logp = torch.where(has_any, softmin_lp + tau * torch.log(n_va), torch.zeros_like(mol_mean_logp))
        # Also exact hard min log_p (useful diagnostic for Gate 3)
        hard_min_lp = torch.where(atom_valid, log_p, torch.zeros_like(log_p)).amin(dim=-1)
        mol_min_logp = torch.where(has_any, hard_min_lp, torch.zeros_like(mol_mean_logp))

        mol_score = 0.6 * mol_mean_logp + 0.4 * mol_softmin_logp

        return {
            "atom_logit": atom_logit,
            "p_atom": torch.where(atom_valid, p_atom, torch.zeros_like(p_atom)),
            "mol_score": mol_score,
            "mol_mean_logp": mol_mean_logp,
            "mol_softmin_logp": mol_softmin_logp,
            "mol_min_logp": mol_min_logp,
            "mol_mean_p": mol_mean_p,
        }
