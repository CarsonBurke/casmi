"""Frozen Forward-v5-10xData-ZeroCE (and optional Forward-v4.5) differential evidence extractor for IsoDiff-v2.

Runs ONE frozen Forward-v5 pass per ragged chunk (exact SpecDenoise ABC, grass_safe_weights,
ForwardLatentCEEstimator, stepped-CE mixture, 4-DOF transmission, exact FP64 match_likelihood)
and extracts:
  - Per-scan physical scalars: spec_ll, smooth_log_m, bilateral_ll, explained, unmatched_mass,
    mode (+1/-1), ce_vals, ce_known, scan_min_w, scan_conc, prec_mz.
  - Per-observed-peak differential evidence: gain, resp, supported, dmz_ppm, w_safe, peak_keep,
    peak_mz, peak_noise, peak_feat, edge-pooled Forward-v5 cascade embedding e_obs (256-d),
    and exact pairwise WL structural difference u_obs_pair (K, 12).
  - Top-T predicted-but-ABSENT ions per (cand, scan): top_mz (fp64), top_p, top_valid,
    top_e (256-d), and exact pairwise WL structural difference top_u_pair (K, 12).
  - Per-molecule contextualized MoleculeEncoder atom embeddings (d_model=256) for exact
    unique-subgraph difference embeddings sub_diff_emb(i > j).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.config import apply_overrides
from casmi.e2s.gpumatch import columns, expand, item_mz, segments
from casmi.e2s.kpack import PackedStore
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, LOGIT_CAP, ForwardConfig, ForwardModel, scatter_lse
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    spec_denoise_keep_mask,
)
from casmi.isodiff_v2.graph_diff import (
    N_PAIR_WL_FEATURES,
    WL_RADII,
    build_fragment_atom_masks,
    compute_pairwise_wl_diff,
    compute_wl_hashes,
)
from casmi.kernels.gather import gather as safe_gather
from casmi.kernels.gather import segment_pool as safe_segment_pool
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES


def load_forward_v5(ckpt_path: Path, device: torch.device) -> ForwardPhysicsV5:
    """Load a frozen `ForwardPhysicsV5` checkpoint cleanly in eval mode."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = state["config"]
    mcfg = PhysicsV5Config(**config["model"])
    model = ForwardPhysicsV5(mcfg).to(device).eval()
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    return model


def load_forward_v45(ckpt_path: Path, device: torch.device) -> ForwardModel:
    """Load a frozen `ForwardModel` (e.g. Forward-v4.5 hybrid DAG) checkpoint cleanly in eval mode."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = state["config"]
    mcfg = ForwardConfig(**config["model"])
    model = ForwardModel(mcfg).to(device).eval()
    weights = state.get("weights") if "weights" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    return model


def _seg_sum(x: torch.Tensor, seg: torch.Tensor, n_seg: int, presorted: bool = False) -> torch.Tensor:
    if not x.requires_grad:
        in_range = (seg >= 0) & (seg < n_seg)
        safe_seg = seg.clamp(0, n_seg - 1)
        vals = (
            x.masked_fill(~in_range.view(-1, *([1] * (x.ndim - 1))), 0)
            if x.is_floating_point()
            else torch.where(in_range.view(-1, *([1] * (x.ndim - 1))), x, torch.zeros_like(x))
        )
        out = x.new_zeros((n_seg, *x.shape[1:]))
        return out.index_add(0, safe_seg, vals)
    if x.ndim == 1:
        return safe_segment_pool(x[:, None], seg, n_seg, presorted=presorted)[:, 0]
    tail = x.shape[1:]
    return safe_segment_pool(x.reshape(x.shape[0], -1), seg, n_seg, presorted=presorted).view(n_seg, *tail)


def _seg_max(x: torch.Tensor, seg: torch.Tensor, n_seg: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    vals = x if valid is None else x.masked_fill(~valid.view(-1, *([1] * (x.ndim - 1))), -torch.inf)
    idx = seg.view(-1, *([1] * (x.ndim - 1))).expand_as(vals)
    out = vals.new_full((n_seg, *x.shape[1:]), -torch.inf)
    out = out.scatter_reduce(0, idx, vals, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _seg_softmax(logits: torch.Tensor, seg: torch.Tensor, n_seg: int, valid: torch.Tensor) -> torch.Tensor:
    """Numerically stable, NaN-gradient-free segmented softmax along dim 0 (zero ±inf in autograd graph)."""
    lf = logits.float()
    masked_det = lf.detach().masked_fill(~valid, -torch.inf)
    idx = seg.view(-1, *([1] * (lf.ndim - 1))).expand_as(masked_det)
    mx = masked_det.new_full((n_seg, *lf.shape[1:]), -torch.inf)
    mx = mx.scatter_reduce(0, idx, masked_det, reduce="amax", include_self=True)
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    diff = torch.where(valid, lf - mx_safe[seg], torch.zeros_like(lf)).clamp(-60.0, 0.0)
    ex = torch.where(valid, torch.exp(diff), torch.zeros_like(diff))
    denom = _seg_sum(ex, seg, n_seg).clamp_min(1e-12)
    denom_g = safe_gather(denom, seg, presorted=False) if (denom.requires_grad and denom.ndim > 1) else denom[seg]
    return torch.where(valid, ex / denom_g, torch.zeros_like(ex))


@torch.no_grad()
def compute_bag_pairwise_wl(
    stores: list[PackedStore],
    mol_refs: list[tuple[int, int]],  # (store_idx, mol_row) for k = 0..K-1
    device: torch.device,
    *,
    atom_cap: int = 96,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Compute exact pairwise WL diff (K, K, A_cap, 4) and per-formula projections for a bag of K finalists.

    Returns:
        pair_diff: (K, K, A_cap, 4) float32 atom-level pairwise multiset WL diff d_{i\\j}^{(r)}(a).
        per_cand_form_wl: list of length K; entry i has shape (n_formulas_i, K, 12) float32
            giving (u_in, u_out, u_cut) x 4 radii of candidate i's formula row relative to each rival j.
        n_atoms: (K,) int64 heavy atom count per candidate.
    """
    K = len(mol_refs)
    if K <= 1:
        st, mr = stores[mol_refs[0][0]], mol_refs[0][1]
        nf = int(st.formula_off[mr + 1] - st.formula_off[mr])
        na = int(st.atom_off[mr + 1] - st.atom_off[mr])
        return (
            torch.zeros((K, K, atom_cap, WL_RADII), dtype=torch.float32, device=device),
            [torch.zeros((nf, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=device)],
            torch.tensor([na], dtype=torch.int64, device=device),
        )

    atom_feats, bonds_l, bond_feats, bond_mols = [], [], [], []
    n_atoms_list, atom_starts = [], []
    a_off = 0
    for k, (si, mr) in enumerate(mol_refs):
        st = stores[si]
        af = np.asarray(st.atom_feat[st.atom_off[mr] : st.atom_off[mr + 1]], dtype=np.uint8)
        b = np.asarray(st.bonds[st.bond_off[mr] : st.bond_off[mr + 1]], dtype=np.int64)
        bf = np.asarray(st.bond_feat[st.bond_off[mr] : st.bond_off[mr + 1]], dtype=np.uint8)
        atom_feats.append(af)
        bonds_l.append(b)
        bond_feats.append(bf)
        bond_mols.append(np.full(len(b), k, dtype=np.int64))
        atom_starts.append(a_off)
        n_atoms_list.append(len(af))
        a_off += len(af)

    af_t = torch.from_numpy(np.concatenate(atom_feats, axis=0)).to(device)
    b_t = torch.from_numpy(
        np.concatenate(bonds_l, axis=0) if any(len(x) for x in bonds_l) else np.zeros((0, 2), np.int64)
    ).to(device)
    bf_t = torch.from_numpy(
        np.concatenate(bond_feats, axis=0) if any(len(x) for x in bond_feats) else np.zeros((0, 3), np.uint8)
    ).to(device)
    bm_t = torch.from_numpy(
        np.concatenate(bond_mols, axis=0) if any(len(x) for x in bond_mols) else np.zeros((0,), np.int64)
    ).to(device)
    astart_t = torch.tensor(atom_starts, dtype=torch.int64, device=device)

    hashes = compute_wl_hashes(
        af_t,
        torch.ones(a_off, dtype=torch.bool, device=device),
        b_t,
        bf_t,
        torch.ones(len(b_t), dtype=torch.bool, device=device),
        astart_t,
        bm_t,
    )  # (a_off, 4)

    A_use = min(max(max(n_atoms_list), 1), atom_cap)
    bag_h = torch.zeros((1, K, A_use, WL_RADII), dtype=torch.int64, device=device)
    bag_av = torch.zeros((1, K, A_use), dtype=torch.bool, device=device)
    for k, (st_a, na) in enumerate(zip(atom_starts, n_atoms_list, strict=True)):
        use = min(na, A_use)
        bag_h[0, k, :use] = hashes[st_a : st_a + use]
        bag_av[0, k, :use] = True
    pair_diff = compute_pairwise_wl_diff(
        bag_h, bag_av, torch.ones((1, K), dtype=torch.bool, device=device)
    )[0]  # (K, K, A_use, 4)
    tot_diff = pair_diff.sum(dim=2)  # (K, K, 4)

    # Project pair_diff[k] onto candidate k's fragments -> average per formula row.
    per_cand_form_wl: list[torch.Tensor] = []
    for k, (si, mr) in enumerate(mol_refs):
        st = stores[si]
        flo = np.asarray(st.frag_lo[st.frag_off[mr] : st.frag_off[mr + 1]], dtype=np.int64)
        fhi = np.asarray(st.frag_hi[st.frag_off[mr] : st.frag_off[mr + 1]], dtype=np.int64)
        fcb = np.asarray(st.frag_cut_bonds[st.frag_off[mr] : st.frag_off[mr + 1]], dtype=np.int64)
        fform = np.asarray(st.frag_formula[st.frag_off[mr] : st.frag_off[mr + 1]], dtype=np.int64)
        b = np.asarray(st.bonds[st.bond_off[mr] : st.bond_off[mr + 1]], dtype=np.int64)
        nform = int(st.formula_off[mr + 1] - st.formula_off[mr])
        if len(flo) == 0 or nform == 0:
            per_cand_form_wl.append(torch.zeros((nform, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=device))
            continue
        cok = fcb >= 0
        if len(b):
            safe_cb = np.clip(fcb, 0, len(b) - 1)
            cu = np.where(cok, b[safe_cb, 0], 0)
            cv = np.where(cok, b[safe_cb, 1], 0)
        else:
            cu = np.zeros_like(fcb)
            cv = np.zeros_like(fcb)

        m_in, n_in, m_cut = build_fragment_atom_masks(
            torch.from_numpy(flo).to(device),
            torch.from_numpy(fhi).to(device),
            torch.from_numpy(cu).to(device),
            torch.from_numpy(cv).to(device),
            torch.from_numpy(cok).to(device),
            A_use,
        )  # (F_k, A_use)
        pd_k = pair_diff[k]  # (K, A_use, 4)
        sum_in = torch.einsum("fa,jar->fjr", m_in, pd_k)  # (F_k, K, 4)
        u_in = sum_in / n_in.clamp_min(1.0)[:, None, None]
        n_out = (float(min(n_atoms_list[k], A_use)) - n_in).clamp_min(0.0)
        u_out = torch.where(
            (n_out > 0.5)[:, None, None],
            (tot_diff[k][None, :, :] - sum_in).clamp_min(0.0) / n_out.clamp_min(1.0)[:, None, None],
            torch.zeros_like(sum_in),
        )
        u_cut = torch.einsum("fa,jar->fjr", m_cut, pd_k)  # (F_k, K, 4)
        frag_wl = torch.cat((u_in, u_out, u_cut), dim=-1)  # (F_k, K, 12)

        ff_t = torch.from_numpy(fform).to(device)
        u_sum = torch.zeros((nform, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=device)
        u_cnt = torch.zeros((nform,), dtype=torch.float32, device=device)
        u_sum.index_add_(0, ff_t, frag_wl)
        u_cnt.index_add_(0, ff_t, torch.ones(len(flo), dtype=torch.float32, device=device))
        per_cand_form_wl.append(u_sum / u_cnt.clamp_min(1.0)[:, None, None])

    # Pad pair_diff to atom_cap if A_use < atom_cap? No, keep A_use (or pad if needed by caller).
    return pair_diff, per_cand_form_wl, torch.tensor(n_atoms_list, dtype=torch.int64, device=device)


@torch.no_grad()
def compute_batch_pairwise_wl(
    raw: dict[str, torch.Tensor],
    shape,
    bag_mols: torch.Tensor,    # (B, K) int64 unique-mol idx in batch (-1 invalid)
    bag_valid: torch.Tensor,   # (B, K) bool
    inst_owner: torch.Tensor,  # (S,) int64 in [0, B)
    inst_cand: torch.Tensor,   # (S,) int64 in [0, K)
    inst_valid: torch.Tensor,  # (S,) bool
    *,
    atom_cap: int = 96,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU computation of pairwise WL diff `(B, K, K, A_cap, 4)` and `row_pair_wl (R, K, 12)`
    directly from a packed ragged tile.
    """
    dev = raw["n"].device
    M = shape.mols
    S = shape.spectra
    R = shape.item_rows
    B_o, K = bag_mols.shape

    na = raw["m_atoms"].long()
    nb = raw["m_bonds"].long()
    am, _, av, astart = segments(na, shape.atoms)
    bm, _, bv, bstart = segments(nb, shape.bonds)
    atom_hashes = compute_wl_hashes(
        raw["atom_feat"].view(torch.uint8),
        av,
        raw["bonds"].long(),
        raw["bond_feat"].view(torch.uint8),
        bv,
        astart,
        bm,
    )  # (shape.atoms, 4)

    safe_m = bag_mols.clamp(min=0, max=M - 1)
    slot_na = torch.where(bag_valid, na[safe_m], torch.zeros_like(safe_m))  # (B_o, K)
    A_use = min(max(int(slot_na.max().item()), 1), atom_cap)
    a_ar = torch.arange(A_use, device=dev)[None, None, :]
    slot_a_valid = bag_valid[:, :, None] & (a_ar < slot_na[:, :, None])
    slot_a_idx = (astart[safe_m][:, :, None] + a_ar).clamp(max=shape.atoms - 1)
    slot_hashes = atom_hashes[slot_a_idx]  # (B_o, K, A_use, 4)

    pair_diff = compute_pairwise_wl_diff(slot_hashes, slot_a_valid, bag_valid)  # (B_o, K, K, A_use, 4)
    tot_diff = pair_diff.sum(dim=3)  # (B_o, K, K, 4)

    # Project onto every unique molecule's fragments for each (owner, cand) slot that uses it.
    # For each slot s_id = b * K + k, gather its molecule's fragments and project pair_diff[b, k].
    nf = raw["m_frags"].long()
    nu = raw["m_formulas"].long()
    f_start = torch.cumsum(nf, dim=0) - nf
    u_start = torch.cumsum(nu, dim=0) - nu
    raw_flo = raw["frag_lo"].long()
    raw_fhi = raw["frag_hi"].long()
    raw_fcb = raw["frag_cut_bonds"].long()
    raw_fform = raw["frag_formula"].long()
    raw_bonds = raw["bonds"].long()

    slot_m = safe_m.reshape(-1)  # (N_slots,)
    slot_v = bag_valid.reshape(-1)  # (N_slots,)
    slot_nf = torch.where(slot_v, nf[slot_m], torch.zeros_like(slot_m))
    slot_nu = torch.where(slot_v, nu[slot_m], torch.zeros_like(slot_m))
    slot_u_off = torch.cumsum(slot_nu, dim=0) - slot_nu
    tot_u = int(slot_nu.sum().item())
    tot_f = int(slot_nf.sum().item())

    if tot_f == 0 or tot_u == 0:
        return pair_diff, torch.zeros((R, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev), slot_na

    N_slots = B_o * K
    slot_ids = torch.repeat_interleave(torch.arange(N_slots, device=dev), slot_nf)
    slot_f_off = torch.cumsum(slot_nf, dim=0) - slot_nf
    local_f = torch.arange(tot_f, device=dev) - slot_f_off[slot_ids]
    m_for_f = slot_m[slot_ids]
    global_f = (f_start[m_for_f] + local_f).clamp(max=shape.frags - 1)

    flo = raw_flo[global_f]
    fhi = raw_fhi[global_f]
    fcb = raw_fcb[global_f]
    cok = fcb >= 0
    mb_start = bstart[m_for_f]
    mb_cnt = nb[m_for_f].clamp_min(1)
    safe_cb = fcb.clamp(min=0)
    safe_cb = torch.minimum(safe_cb, (mb_cnt - 1)[:, None])
    gb = (mb_start[:, None] + safe_cb).clamp(max=shape.bonds - 1)
    cu = torch.where(cok, raw_bonds[gb, 0], torch.zeros_like(fcb))
    cv = torch.where(cok, raw_bonds[gb, 1], torch.zeros_like(fcb))

    pd_flat = pair_diff.view(N_slots, K, A_use, WL_RADII)
    td_flat = tot_diff.view(N_slots, K, WL_RADII)
    na_flat = slot_na.reshape(N_slots).clamp(max=A_use).to(torch.float32)

    # Chunk projection over fragments so temporary (chunk, A_use) stays < 32 MB.
    chunk = 16384
    u_sum = torch.zeros((tot_u, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
    u_cnt = torch.zeros((tot_u,), dtype=torch.float32, device=dev)
    g_form = slot_u_off[slot_ids] + raw_fform[global_f]

    for f0 in range(0, tot_f, chunk):
        f1 = min(f0 + chunk, tot_f)
        sl = slot_ids[f0:f1]
        m_in, n_in, m_cut = build_fragment_atom_masks(
            flo[f0:f1], fhi[f0:f1], cu[f0:f1], cv[f0:f1], cok[f0:f1], A_use
        )
        pd_c = pd_flat[sl]  # (fc, K, A_use, 4)
        sum_in = torch.einsum("fa,fjar->fjr", m_in, pd_c)  # (fc, K, 4)
        u_in = sum_in / n_in.clamp_min(1.0)[:, None, None]
        n_out = (na_flat[sl] - n_in).clamp_min(0.0)
        u_out = torch.where(
            (n_out > 0.5)[:, None, None],
            (td_flat[sl] - sum_in).clamp_min(0.0) / n_out.clamp_min(1.0)[:, None, None],
            torch.zeros_like(sum_in),
        )
        u_cut = torch.einsum("fa,fjar->fjr", m_cut, pd_c)  # (fc, K, 4)
        fwl = torch.cat((u_in, u_out, u_cut), dim=-1)  # (fc, K, 12)
        gf = g_form[f0:f1]
        u_sum.index_add_(0, gf, fwl)
        u_cnt.index_add_(0, gf, torch.ones(f1 - f0, dtype=torch.float32, device=dev))

    form_wl = u_sum / u_cnt.clamp_min(1.0)[:, None, None]  # (tot_u, K, 12)

    # Map each instance's formula rows to its (owner, cand) slot's formula table.
    inst_mol = (raw["i_mol"] if "i_mol" in raw else raw["inst_mol"]).long()
    inst_u_cnt = torch.where(inst_valid, nu[inst_mol.clamp(max=M - 1)], torch.zeros_like(inst_mol))
    inst_r_start = torch.cumsum(inst_u_cnt, dim=0) - inst_u_cnt
    tot_r = int(inst_u_cnt.sum().item())

    row_pair_wl = torch.zeros((R, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
    if tot_r > 0:
        r_inst = torch.repeat_interleave(torch.arange(S, device=dev), inst_u_cnt)
        local_u = torch.arange(tot_r, device=dev) - inst_r_start[r_inst]
        r_slot = inst_owner[r_inst].clamp(0, B_o - 1) * K + inst_cand[r_inst].clamp(0, K - 1)
        src_u = (slot_u_off[r_slot] + local_u).clamp(max=tot_u - 1)
        row_pair_wl[:tot_r] = form_wl[src_u]
    return pair_diff, row_pair_wl, slot_na


class ForwardV5EvidenceExtractor(nn.Module):
    """Frozen `ForwardPhysicsV5` evidence extractor with optional trainable fragment projection.

    Never mutates `ForwardPhysicsV5` weights or emission logits, guaranteeing zero calibration drift
    and exact Forward-v5-10xData-ZeroCE physical fidelity.
    """

    def __init__(self, forward_v5: ForwardPhysicsV5, *, d_frag_emb: int = 48, top_ions: int = 24):
        super().__init__()
        self.forward_v5 = forward_v5.eval().requires_grad_(False)
        self.d_pair = int(forward_v5.cfg.d_pair)
        self.d_model = int(forward_v5.cfg.d_model)
        self.d_frag_emb = int(d_frag_emb)
        self.top_ions = int(top_ions)
        self.frag_proj = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, 2 * d_frag_emb),
            nn.SiLU(),
            nn.Linear(2 * d_frag_emb, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, d_frag_emb),
            nn.LayerNorm(d_frag_emb),
        )

    def _run_frozen_v5(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        *,
        capture_atoms: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run frozen ForwardPhysicsV5 under no_grad and return all exact physical tensors."""
        batch, physical = expand(raw, shape)
        full = batch | physical
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        model = self.forward_v5
        dev = indexed["row_spec"].device
        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        Q = indexed["peak_spec"].shape[0]
        denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

        with torch.no_grad():
            with torch.autocast(dev.type, enabled=False):
                peak_keep = spec_denoise_keep_mask(
                    full["peak_mz"],
                    batch["peak_w"],
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    model.cfg.denoise_mode,
                    presorted=True,
                )
                w_safe, f_obs = grass_safe_weights(
                    batch["peak_w"],
                    batch["peak_spec"],
                    batch["spec_valid"],
                    model.cfg.grass_tau,
                    presorted=True,
                    peak_keep=peak_keep if denoise_on else None,
                )
                ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(
                    indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_eff, log_pi, _ = model.apply_latent_ce(
                    ce_eff,
                    log_pi,
                    has_ce,
                    indexed["domain_id"],
                    full["peak_mz"],
                    w_safe,
                    peak_keep,
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    ce_true=None,
                    presorted=True,
                )

            # Single MoleculeEncoder pass via fragment_states; capture atom_h_tok via hook when requested.
            captured: list[torch.Tensor] = []
            hook = None
            if capture_atoms:
                def _grab_mol(_mod, _inp, out):
                    captured.append(out[0])
                hook = model.mol.register_forward_hook(_grab_mol)
            try:
                frag, glob = model.fragment_states(indexed)
            finally:
                if hook is not None:
                    hook.remove()
            if capture_atoms and captured:
                tok_is_atom = indexed["tok_kind"] == 2
                atom_h_tok = captured[0] * tok_is_atom[:, None].to(captured[0].dtype)
            else:
                atom_h_tok = None

            with torch.autocast(dev.type, enabled=False):
                cond_base = model.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = model.film(cond_base).chunk(2, dim=-1)
                gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)

            row_spec = indexed["row_spec"]
            pair_row = indexed["pair_row"]
            pair_spec = row_spec[pair_row]
            projected = model.frag_proj(frag)
            if model.cfg.frag_layers:
                projected = model.fragment_context(projected, indexed, glob)
            pair_x = projected[indexed["pair_frag"]]
            h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec])) + beta_base[pair_spec]
            h_in = h_pair if model.cfg.energy_before_hidden else model.item_hidden_pre(h_pair)

            K_e = ce_eff.shape[1]
            per_k = [model._energy_capped(h_in, gamma_e[:, k], beta_e[:, k], pair_spec) for k in range(K_e)]
            with torch.autocast(dev.type, enabled=False):
                capped_all = per_k[0] if K_e == 1 else torch.cat(per_k, dim=-1)
                from casmi.forward.physics_v5 import segment_lse_2d

                pooled = segment_lse_2d(capped_all, pair_row, R, presorted=True, all_finite=True)
                row_logits_k = pooled.view(R, K_e, ITEMS).permute(1, 0, 2)

            noise = model.noise_logits(
                indexed,
                cond_base,
                ce_eff=ce_eff,
                live=live,
                has_ce=has_ce,
                peak_valid=peak_keep if denoise_on else None,
            ).contiguous()

            with torch.autocast(dev.type, enabled=False):
                from casmi.kernels.match_lik import compact_match, compact_match_exact

                if not torch.is_grad_enabled():
                    pre_match, eff_edges, eff_hits, _ = compact_match_exact(
                        full, edges=int(shape.edges), hits=int(hits)
                    )
                else:
                    eff_edges, eff_hits = int(shape.edges), int(hits)
                    pre_match = compact_match(full, edges=eff_edges, hits=eff_hits)
                if dev.type == "cuda":
                    iv, ep, ei, dm, emz, info = pre_match
                    n_edges, edge_ov, hit_ov = info[0], info[1], info[2]
                else:
                    fields, info = pre_match
                    iv = fields["item_valid"]
                    ep = fields["e_peak"]
                    ei = fields["e_item"]
                    dm = fields["e_dmz"]
                    emz = fields["e_mz"]
                    n_edges = info["edges"]
                    edge_ov = info["edge_overflow"]
                    hit_ov = info["hit_overflow"]

                log_p_det, item_valid = model.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                )

                measured = match_likelihood(
                    full | {"peak_w": w_safe},
                    log_p_det.contiguous(),
                    noise,
                    model.obs.offset_ppm.float().contiguous(),
                    model.obs.log_sigma_ppm.float().contiguous(),
                    model.obs.log_sigma_abs.float().contiguous(),
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=True,
                    precomputed_match=pre_match,
                )
                torch._assert_async(
                    (measured["edge_overflow"] == 0) & (measured["hit_overflow"] == 0),
                    "IsoDiff-v2 Forward-v5 fragment matching overflow",
                )

                smooth_log_m, unmatched_mass = model.censored_absence_score(
                    log_p_det,
                    item_valid,
                    measured["e_item"],
                    measured["edges"],
                    full["row_spec"],
                    full["spec_valid"],
                    presorted=True,
                    e_peak=measured["e_peak"] if denoise_on else None,
                    peak_keep=peak_keep if denoise_on else None,
                )
                bilateral_ll = measured["spec_ll"] + model.cfg.absence_weight * smooth_log_m

        return {
            "batch": batch,
            "physical": physical,
            "indexed": indexed,
            "atom_h_tok": atom_h_tok.detach() if atom_h_tok is not None else None,
            "projected": projected.detach(),
            "log_p_det": log_p_det.detach(),
            "item_valid": item_valid.detach(),
            "noise": noise.detach(),
            "w_safe": w_safe.detach(),
            "peak_keep": peak_keep.detach(),
            "f_obs": f_obs.detach(),
            "measured": measured,
            "smooth_log_m": smooth_log_m.detach(),
            "unmatched_mass": unmatched_mass.detach(),
            "bilateral_ll": bilateral_ll.detach(),
        }

    def forward(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        hits: int,
        row_pair_wl: torch.Tensor | None = None,  # (R, K, 12) or None
        *,
        with_embeddings: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Extract per-peak observed evidence, top-T absent ions, and projected embeddings."""
        v5 = self._run_frozen_v5(raw, shape, hits, capture_atoms=with_embeddings)
        batch = v5["batch"]
        physical = v5["physical"]
        indexed = v5["indexed"]
        measured = v5["measured"]
        log_p_det = v5["log_p_det"]
        item_valid = v5["item_valid"]
        noise = v5["noise"]
        w_safe = v5["w_safe"]
        peak_keep = v5["peak_keep"]
        projected = v5["projected"]

        R = indexed["row_spec"].shape[0]
        S = batch["spec_valid"].shape[0]
        Q = indexed["peak_spec"].shape[0]
        U = shape.formulas
        dev = indexed["row_spec"].device

        # Pool trainable fragment embeddings per unique (mol, formula) once (real slots only -> U),
        # NEVER materializing padded (R, d_frag_emb) tensors!
        row_formula = physical["row_formula"]
        if with_embeddings:
            slot_form = physical["slot_formula"]
            slot_real = slot_form < U
            real_sl = torch.nonzero(slot_real, as_tuple=False).squeeze(-1)
            form_cnt = _seg_sum(slot_real.float(), slot_form.clamp(max=U - 1), U).clamp_min(1.0)
            if real_sl.numel() > 0:
                frag_emb_real = self.frag_proj(projected[real_sl])  # (SL_real, d_frag_emb)
                form_emb = _seg_sum(frag_emb_real, slot_form[real_sl], U) / form_cnt[:, None].to(frag_emb_real.dtype)
            else:
                form_emb = torch.zeros((U, self.d_frag_emb), dtype=projected.dtype, device=dev)
        else:
            form_emb = torch.zeros((U, 1), dtype=torch.float32, device=dev)

        # Observed peak differential signals (strictly masked by SpecDenoise peak_keep & spec_valid!).
        peak_spec = indexed["peak_spec"]
        peak_u = physical["peak_u"]
        peak_mz = physical["peak_mz"].float()
        spec_valid = batch["spec_valid"]
        peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1) & peak_keep
        signal = measured["peak_signal"]
        supported = signal.isfinite() & peak_valid
        log_ratio = torch.where(supported, signal + batch["log_range"][peak_spec], torch.full_like(signal, -40.0))
        gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
        resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))

        # Slice to ONLY real match edges [:E_eff] (eliminates ~95% padded edge work & VRAM with 0.0 math diff!)
        n_edges_i = int(measured["edges"].item())
        e_peak_full = measured["e_peak"].long()
        e_item_full = measured["e_item"].long()
        if n_edges_i > 0:
            e_peak = e_peak_full[:n_edges_i]
            e_item = e_item_full[:n_edges_i]
            e_dmz = measured["e_dmz"][:n_edges_i].float()
            e_mz = measured["e_mz"][:n_edges_i].float()
            real_e = peak_valid[e_peak.clamp(max=Q - 1)]
            e_row = torch.where(real_e, e_item // ITEMS, R - 1)
            e_col = torch.where(real_e, e_item % ITEMS, 0)
            e_lp = log_p_det[e_row, e_col]
            e_ppm = (e_dmz.abs() / e_mz.clamp_min(1.0) * 1e6).clamp(max=30.0)
            e_score = torch.where(torch.isfinite(e_lp), e_lp, torch.full_like(e_lp, -30.0)) - 0.05 * e_ppm
            ew = _seg_softmax(e_score, e_peak, Q, real_e)

            if with_embeddings:
                e_form = row_formula[e_row].clamp(max=U - 1)
                e_row_emb = safe_gather(form_emb, e_form, presorted=False) if form_emb.requires_grad else form_emb[e_form]
                e_obs = _seg_sum(ew[:, None].to(form_emb.dtype) * e_row_emb, e_peak, Q, presorted=True)
                e_obs = e_obs.masked_fill(~supported[:, None], 0.0)
            else:
                e_obs = torch.zeros((Q, 1), dtype=torch.float32, device=dev)

            if row_pair_wl is not None:
                K_wl = row_pair_wl.shape[1]
                u_obs_pair = _seg_sum(
                    (ew[:, None, None] * row_pair_wl[e_row]).reshape(-1, K_wl * N_PAIR_WL_FEATURES), e_peak, Q
                ).view(Q, K_wl, N_PAIR_WL_FEATURES)
                u_obs_pair = u_obs_pair.masked_fill(~supported[:, None, None], 0.0)
            else:
                u_obs_pair = None

            dmz_ppm = _seg_sum(ew * (e_ppm / 15.0), e_peak, Q)
            dmz_ppm = torch.where(supported, dmz_ppm, torch.zeros_like(dmz_ppm))
        else:
            e_item = e_item_full[:0]
            real_e = torch.zeros(0, dtype=torch.bool, device=dev)
            e_obs = torch.zeros((Q, self.d_frag_emb if with_embeddings else 1), dtype=form_emb.dtype if with_embeddings else torch.float32, device=dev)
            u_obs_pair = (
                torch.zeros((Q, row_pair_wl.shape[1], N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
                if row_pair_wl is not None
                else None
            )
            dmz_ppm = torch.zeros((Q,), dtype=torch.float32, device=dev)

        # Top-T predicted-but-ABSENT ions per instance using exact normalized log_p_det!
        row_spec = indexed["row_spec"]
        item_ok = item_valid & (spec_valid[row_spec] & (row_spec < S - 1))[:, None]
        item_obs = torch.zeros(R * ITEMS, dtype=torch.bool, device=dev)
        if n_edges_i > 0:
            safe_item = torch.where(real_e, e_item, 0)
            item_obs.scatter_(0, safe_item, real_e)
        absent_ok = item_ok & ~item_obs.view(R, ITEMS)

        abs_logp = log_p_det.masked_fill(~absent_ok, -torch.inf)
        best_abs_logp, best_abs_col = abs_logp.max(dim=-1)
        row_has_abs = absent_ok.any(dim=-1) & torch.isfinite(best_abs_logp)
        best_abs_logp = torch.where(row_has_abs, best_abs_logp.clamp(-31.0, 0.0), torch.full_like(best_abs_logp, -31.0))

        shift_c, loss_c, carrier_c = columns(dev, torch.float64)
        best_abs_mz = item_mz(
            physical["row_mass"],
            physical["spec_charge"][row_spec].to(torch.float64),
            physical["spec_carrier_mass"][row_spec],
            shift_c[best_abs_col],
            loss_c[best_abs_col],
            carrier_c[best_abs_col],
        )

        T_ion = self.top_ions
        neg_lp_q = ((-best_abs_logp.clamp(-31.0, 0.0)) * 65536.0).to(torch.int64)
        neg_lp_q = torch.where(row_has_abs, neg_lp_q, torch.full_like(neg_lp_q, (1 << 31) - 1))
        sort_key = (row_spec.to(torch.int64) << 32) | neg_lp_q
        order = torch.argsort(sort_key)

        row_counts = _seg_sum(torch.ones(R, dtype=torch.int64, device=dev), row_spec, S)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        t_ar = torch.arange(T_ion, device=dev)[None, :]
        in_seg = (t_ar < row_counts[:, None]) & spec_valid[:, None]
        pos = (row_starts[:, None] + t_ar).clamp(max=R - 1)
        top_row = order[pos]  # (S, T_ion)
        top_valid = in_seg & row_has_abs[top_row]
        top_logp = torch.where(top_valid, best_abs_logp[top_row], torch.full((S, T_ion), -31.0, device=dev))
        top_p = torch.where(top_valid, torch.exp(top_logp.clamp(max=0.0)), torch.zeros_like(top_logp))
        top_mz = torch.where(top_valid, best_abs_mz[top_row], torch.zeros((S, T_ion), dtype=torch.float64, device=dev))

        if with_embeddings:
            tr_form = row_formula[top_row.reshape(-1)].clamp(max=U - 1)
            te_flat = safe_gather(form_emb, tr_form, presorted=False) if form_emb.requires_grad else form_emb[tr_form]
            top_e = te_flat.view(S, T_ion, -1).masked_fill(~top_valid[:, :, None], 0.0)
        else:
            top_e = torch.zeros((S, T_ion, 1), dtype=torch.float32, device=dev)

        if row_pair_wl is not None:
            top_u_pair = row_pair_wl[top_row].masked_fill(~top_valid[:, :, None, None], 0.0)
        else:
            top_u_pair = None

        # Scan condition features (polarity, stepped-CE, detection floor, grass concentration; ZERO library/domain!).
        ce = batch["ce"]
        ce_known = ce.isfinite() & (ce > 0.0)
        ce_clean = ce.masked_fill(~ce_known, 0.0).float()
        ce_cnt = ce_known.sum(dim=-1).float()
        ce_mean = ce_clean.sum(dim=-1) / ce_cnt.clamp_min(1.0)
        has_ce = (ce_cnt > 0.5).float()
        ce_lo = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, 1e4)).amin(dim=-1) * has_ce
        ce_hi = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, -1e4)).amax(dim=-1) * has_ce
        ce_span = ((ce_hi - ce_lo).clamp_min(0.0) * has_ce) / 100.0
        is_stepped = (ce_cnt > 1.5).float()

        scan_min_w = v5["f_obs"].float().clamp(0.0, 1.0)
        pw_sq = torch.where(peak_valid, w_safe.square(), torch.zeros_like(w_safe))
        scan_conc = _seg_sum(pw_sq, peak_spec, S).clamp(0.0, 1.0)
        spec_charge = physical["spec_charge"].float()  # +1 / -1

        scan_feat = torch.cat(
            (
                ce_clean / 100.0,
                ce_known.float(),
                spec_charge[:, None],
                batch["precursor_mz"][:, None] / 500.0,
                has_ce[:, None],
                (ce_mean * has_ce)[:, None] / 100.0,
                ce_span[:, None],
                is_stepped[:, None],
                scan_min_w[:, None],
                scan_conc[:, None],
            ),
            dim=-1,
        )

        # Compact per-atom MoleculeEncoder embeddings indexed by (mol, local_atom) -> project on demand
        atom_h_proj = self.atom_proj(v5["atom_h_tok"]) if with_embeddings else None

        return {
            "spec_ll": measured["spec_ll"],
            "smooth_log_m": v5["smooth_log_m"],
            "bilateral_ll": v5["bilateral_ll"],
            "explained": measured["explained"],
            "unmatched_mass": v5["unmatched_mass"],
            "spec_valid": spec_valid,
            "spec_charge": spec_charge,
            "precursor_mz": batch["precursor_mz"],
            "scan_feat": scan_feat,
            "ce_vals": ce_clean,
            "ce_known": ce_known,
            "scan_min_w": scan_min_w,
            "scan_conc": scan_conc,
            "gain": gain,
            "resp": resp,
            "supported": supported.float(),
            "dmz_ppm": dmz_ppm,
            "u_obs_pair": u_obs_pair,
            "e_obs": e_obs,
            "noise": noise,
            "peak_w": w_safe,
            "peak_keep": peak_keep,
            "peak_mz": peak_mz,
            "peak_feat": raw["p_feat"][peak_u],
            "peak_spec": peak_spec,
            "top_mz": top_mz,
            "top_p": top_p,
            "top_valid": top_valid,
            "top_u_pair": top_u_pair,
            "top_e": top_e,
            "atom_h_tok": atom_h_proj,
            "tok_mol": indexed["tok_mol"],
            "tok_kind": indexed["tok_kind"],
        }


__all__ = [
    "ForwardV5EvidenceExtractor",
    "compute_bag_pairwise_wl",
    "compute_batch_pairwise_wl",
    "load_forward_v45",
    "load_forward_v5",
]
