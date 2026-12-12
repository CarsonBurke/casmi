from __future__ import annotations

import torch

from casmi.specduel.wl import WL_RADII, compute_wl_hashes

N_PAIR_WL_FEATURES = WL_RADII * 3


@torch.no_grad()
def compute_pairwise_wl_diff(
    atom_hashes: torch.Tensor,
    atom_valid: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    B, K, A_cap, R = atom_hashes.shape
    dev = atom_hashes.device
    valid_a = atom_valid & cand_valid[:, :, None]
    pair_ok = cand_valid[:, :, None] & cand_valid[:, None, :]
    eye = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
    pair_off = pair_ok & ~eye

    out = torch.zeros((B, K, K, A_cap, R), dtype=torch.float32, device=dev)
    for r in range(R):
        hr = atom_hashes[..., r]
        eq_self = (hr[:, :, :, None] == hr[:, :, None, :]) & valid_a[:, :, None, :]
        c_self = eq_self.sum(dim=-1).to(torch.float32).clamp_min(1.0)

        if K <= 16:
            eq_ij = (hr[:, :, None, :, None] == hr[:, None, :, None, :]) & valid_a[:, None, :, None, :]
            c_other = eq_ij.sum(dim=-1).to(torch.float32)
            excess = ((c_self[:, :, None, :] - c_other) / c_self[:, :, None, :]).clamp(0.0, 1.0)
            mask = pair_off[:, :, :, None] & valid_a[:, :, None, :]
            out[..., r] = torch.where(mask, excess, torch.zeros_like(excess))
        else:
            chunk = 8
            for j0 in range(0, K, chunk):
                j1 = min(j0 + chunk, K)
                eq_ij = (hr[:, :, None, :, None] == hr[:, None, j0:j1, None, :]) & valid_a[:, None, j0:j1, None, :]
                c_other = eq_ij.sum(dim=-1).to(torch.float32)
                excess = ((c_self[:, :, None, :] - c_other) / c_self[:, :, None, :]).clamp(0.0, 1.0)
                mask = pair_off[:, :, j0:j1, None] & valid_a[:, :, None, :]
                out[:, :, j0:j1, :, r] = torch.where(mask, excess, torch.zeros_like(excess))

    return out


@torch.no_grad()
def build_fragment_atom_masks(
    frag_lo: torch.Tensor,
    frag_hi: torch.Tensor,
    frag_cut_u: torch.Tensor,
    frag_cut_v: torch.Tensor,
    frag_cut_valid: torch.Tensor,
    atom_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    F_tot = frag_lo.shape[0]
    dev = frag_lo.device
    if F_tot == 0:
        z = torch.zeros((0, atom_cap), dtype=torch.float32, device=dev)
        return z, torch.zeros((0,), dtype=torch.float32, device=dev), z

    lo_bits = min(atom_cap, 64)
    bit_idx = torch.arange(lo_bits, dtype=torch.int64, device=dev)
    m_lo = (((frag_lo[:, None] >> bit_idx[None, :]) & 1) == 1).to(torch.float32)
    if atom_cap > 64:
        hi_idx = torch.arange(atom_cap - 64, dtype=torch.int64, device=dev)
        m_hi = (((frag_hi[:, None] >> hi_idx[None, :]) & 1) == 1).to(torch.float32)
        mask_in = torch.cat((m_lo, m_hi), dim=1)
    else:
        mask_in = m_lo
    n_in = mask_in.sum(dim=1)

    mask_cut = torch.zeros((F_tot, atom_cap), dtype=torch.float32, device=dev)
    if frag_cut_u.numel() > 0:
        cu = frag_cut_u.clamp(0, atom_cap - 1)
        cv = frag_cut_v.clamp(0, atom_cap - 1)
        w = frag_cut_valid.to(torch.float32) * 0.5
        mask_cut.scatter_add_(1, cu, w)
        mask_cut.scatter_add_(1, cv, w)
        c_sum = mask_cut.sum(dim=1, keepdim=True)
        mask_cut = torch.where(c_sum > 0.0, mask_cut / c_sum.clamp_min(1e-6), mask_cut)
    return mask_in, n_in, mask_cut


def project_pair_diff_from_masks(
    mask_in: torch.Tensor,
    n_in: torch.Tensor,
    mask_cut: torch.Tensor,
    n_atoms: torch.Tensor,
    pair_diff: torch.Tensor,
) -> torch.Tensor:
    sum_in = torch.einsum("...ia,...ijar->...ijr", mask_in, pair_diff)
    has_in = (n_in > 0.5).unsqueeze(-1).unsqueeze(-1)
    u_in = torch.where(has_in, sum_in / n_in.clamp_min(1.0).unsqueeze(-1).unsqueeze(-1), torch.zeros_like(sum_in))

    tot_diff = pair_diff.sum(dim=-2)
    n_out = (n_atoms - n_in).clamp_min(0.0)
    has_out = (n_out > 0.5).unsqueeze(-1).unsqueeze(-1) & has_in
    u_out = torch.where(has_out, (tot_diff - sum_in).clamp_min(0.0) / n_out.clamp_min(1.0).unsqueeze(-1).unsqueeze(-1), torch.zeros_like(sum_in))

    u_cut = torch.einsum("...ia,...ijar->...ijr", mask_cut, pair_diff)
    return torch.cat((u_in, u_out, u_cut), dim=-1)


__all__ = [
    "N_PAIR_WL_FEATURES",
    "WL_RADII",
    "build_fragment_atom_masks",
    "compute_pairwise_wl_diff",
    "compute_wl_hashes",
    "project_pair_diff_from_masks",
]
