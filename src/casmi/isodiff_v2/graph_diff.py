"""Pure GPU graph-array Pairwise Weisfeiler-Lehman (WL) structural difference masks (r = 0..3, zero RDKit).

Unlike within-set uniqueness (which averages over all K-1 rivals and dilutes ortho/para regioisomer
differences when distant scaffolds share the slate), pairwise multiset WL difference computes:

    d_{i\\j}^{(r)}(a) = clamp((count_i(h_r(i, a)) - count_j(h_r(i, a))) / max(count_i(h_r(i, a)), 1), 0, 1)

for every ordered pair (i, j) in Top-8 (K <= 8), isolating the EXACT atoms, bonds, and neighborhoods
unique to finalist i relative to finalist j. Projecting d_{i\\j} against fragment interior, exterior
(neutral loss), and cleaved-bond endpoint atom masks via batched contraction maps every observed peak
and predicted-but-absent ion directly onto the structural difference between i and j.
"""

from __future__ import annotations

import torch

from casmi.specduel.wl import WL_RADII, compute_wl_hashes

# (u_in, u_out, u_cut) x 4 radii = 12 pairwise structural difference features per peak/absent channel
N_PAIR_WL_FEATURES = WL_RADII * 3


@torch.no_grad()
def compute_pairwise_wl_diff(
    atom_hashes: torch.Tensor,
    atom_valid: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-atom pairwise multiset WL difference d_{i\\j}^{(r)}(a) in [0, 1].

    Properties:
      - Strictly invariant to atom permutation and candidate permutation.
      - Identically 0.0 on diagonal (i == j), invalid candidates, or padded atoms.
      - Exact 1.0 when atom a's radius-r WL neighborhood in candidate i never appears in candidate j.
      - Fractional excess (c_i - c_j) / c_i when candidate i has higher multiplicity than j.

    Args:
        atom_hashes: (B, K, A_cap, R) int64 WL hashes (0 for padded atoms).
        atom_valid: (B, K, A_cap) bool real atom mask.
        cand_valid: (B, K) bool real candidate mask.

    Returns:
        diff: (B, K, K, A_cap, R) float32 where diff[b, i, j, a, r] = d_{i\\j}^{(r)}(a).
    """
    B, K, A_cap, R = atom_hashes.shape
    dev = atom_hashes.device
    valid_a = atom_valid & cand_valid[:, :, None]  # (B, K, A_cap)
    pair_ok = cand_valid[:, :, None] & cand_valid[:, None, :]  # (B, K, K)
    eye = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]  # (1, K, K)
    pair_off = pair_ok & ~eye  # (B, K, K)

    out = torch.zeros((B, K, K, A_cap, R), dtype=torch.float32, device=dev)
    for r in range(R):
        hr = atom_hashes[..., r]  # (B, K, A_cap)
        # Count occurrences of each atom's hash within its own molecule i: (B, K, A_cap)
        eq_self = (hr[:, :, :, None] == hr[:, :, None, :]) & valid_a[:, :, None, :]
        c_self = eq_self.sum(dim=-1).to(torch.float32).clamp_min(1.0)  # (B, K, A_cap)

        # Count occurrences of each atom's hash of molecule i inside molecule j:
        # (B, K_i, 1, A_i, 1) == (B, 1, K_j, 1, A_j) -> sum over A_j -> (B, K_i, K_j, A_i)
        # Chunk over K_j only if K > 16 to bound peak memory; for K <= 8 it is tiny (~few MB).
        if K <= 16:
            eq_ij = (hr[:, :, None, :, None] == hr[:, None, :, None, :]) & valid_a[:, None, :, None, :]
            c_other = eq_ij.sum(dim=-1).to(torch.float32)  # (B, K, K, A_cap)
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
    """Decode 128-bit fragment atom masks and cut-bond endpoint masks into compact float32 arrays.

    Args:
        frag_lo: (F,) int64 low 64-bit atom mask.
        frag_hi: (F,) int64 high 64-bit atom mask.
        frag_cut_u: (F, K_cut) int64 local atom u of cut bond.
        frag_cut_v: (F, K_cut) int64 local atom v of cut bond.
        frag_cut_valid: (F, K_cut) bool valid cut bond mask.
        atom_cap: A_cap <= 128.

    Returns:
        mask_in: (F, A_cap) float32 indicator (0/1) of atoms in fragment.
        n_in: (F,) float32 heavy atom count in fragment.
        mask_cut: (F, A_cap) float32 normalized weights on cleaved-bond endpoints (sums to 1 when cut exists).
    """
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
    """Project per-atom pairwise WL difference onto fragment interior, exterior, and cleaved-bond endpoints.

    Args:
        mask_in: (..., K, A_cap) float32 soft atom membership (unnormalized count weights per atom, sum == n_in).
        n_in: (..., K) float32 expected number of atoms inside the fragment.
        mask_cut: (..., K, A_cap) float32 normalized cleaved-bond endpoint weights (sum in [0, 1]).
        n_atoms: (..., K) float32 total heavy atoms of candidate k.
        pair_diff: (..., K, K, A_cap, R) float32 pairwise atom diff d_{i\\j}^{(r)}(a).

    Returns:
        feat: (..., K, K, 3 * R) float32 concatenating (u_in, u_out, u_cut) for candidate i relative to j.
    """
    # Interior sum over atoms a: (..., K_i, A) x (..., K_i, K_j, A, R) -> (..., K_i, K_j, R)
    sum_in = torch.einsum("...ia,...ijar->...ijr", mask_in, pair_diff)
    has_in = (n_in > 0.5).unsqueeze(-1).unsqueeze(-1)
    u_in = torch.where(has_in, sum_in / n_in.clamp_min(1.0).unsqueeze(-1).unsqueeze(-1), torch.zeros_like(sum_in))

    # Exterior (neutral loss) mean: (sum_all_i d_{i\\j} - sum_in) / (n_atoms_i - n_in)
    tot_diff = pair_diff.sum(dim=-2)  # (..., K_i, K_j, R)
    n_out = (n_atoms - n_in).clamp_min(0.0)
    has_out = (n_out > 0.5).unsqueeze(-1).unsqueeze(-1) & has_in
    u_out = torch.where(has_out, (tot_diff - sum_in).clamp_min(0.0) / n_out.clamp_min(1.0).unsqueeze(-1).unsqueeze(-1), torch.zeros_like(sum_in))

    # Cleaved-bond endpoint mean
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
