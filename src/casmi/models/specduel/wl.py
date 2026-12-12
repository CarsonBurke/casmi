"""Pure graph-array Weisfeiler-Lehman (WL) subtree uniqueness (r = 0..3) without RDKit.

Computes permutation-invariant 64-bit WL atom subtree hashes directly from PackedStore
atom/bond arrays, compares them across each query's K finalists to measure per-atom
within-set uniqueness u_k^{(r)}(a) in [0, 1], and projects u_k onto every fragment's
interior, max-interior, neutral-loss exterior, and cleaved-bond endpoints.
"""

from __future__ import annotations

import torch

WL_RADII = 4  # r = 0, 1, 2, 3
N_WL_FEATURES = WL_RADII * 4  # (u_in, u_max, u_out, u_cut) x 4 radii

# SplitMix64 / MurmurHash3-style odd 64-bit mixing constants (signed int64 representation).
_C1 = -7046029254386353131  # 0x9E3779B97F4A7C15
_C2 = -4658895280553007687  # 0xBF58476D1CE4E5B9
_C3 = -7723592293110705685  # 0x94D049BB133111EB
_B1 = -8234263656091936381  # 0x8DBAA36345007D83
_B2 = 6364136223846793005   # 0x5851F42D4C957F2D


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    """Deterministic 64-bit integer avalanche mixer in signed int64 arithmetic."""
    x = x + _C1
    # Logical right shift via unsigned-equivalent masking after arithmetic shift.
    x = (x ^ ((x >> 30) & 0x00000003FFFFFFFF)) * _C2
    x = (x ^ ((x >> 27) & 0x0000001FFFFFFFFF)) * _C3
    x = x ^ ((x >> 31) & 0x00000001FFFFFFFF)
    return x


def _mix_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _splitmix64(a ^ _splitmix64(b + _B1))


@torch.no_grad()
def compute_wl_hashes(
    atom_feat: torch.Tensor,
    atom_valid: torch.Tensor,
    bonds: torch.Tensor,
    bond_feat: torch.Tensor,
    bond_valid: torch.Tensor,
    atom_mol_start: torch.Tensor,
    bond_mol: torch.Tensor,
) -> torch.Tensor:
    """Compute exact WL-subtree hashes at radii r = 0, 1, 2, 3 for every atom.

    Args:
        atom_feat: (A, 9) uint8/int64 atom feature table (compact over valid molecules).
        atom_valid: (A,) bool marking real atoms.
        bonds: (B, 2) int64/uint8 local atom indices within each bond's molecule.
        bond_feat: (B, 3) uint8/int64 bond features (type, conjugated, in_ring).
        bond_valid: (B,) bool marking real bonds.
        atom_mol_start: (M,) int64 starting index of each molecule's atoms in [0, A).
        bond_mol: (B,) int64 molecule index for each bond.

    Returns:
        hashes: (A, 4) int64 WL hashes for radii r = 0..3 (0 for padded atoms).
    """
    A = atom_feat.shape[0]
    dev = atom_feat.device
    af = atom_feat.to(torch.int64)
    # Pack the 9 small integer atom features into a unique initial int64 key.
    h = torch.zeros(A, dtype=torch.int64, device=dev)
    shifts = (0, 8, 12, 16, 20, 22, 26, 28, 30)
    for col, sh in enumerate(shifts):
        if col < af.shape[1]:
            h = h | (af[:, col] << sh)
    h0 = _splitmix64(h)
    h0 = torch.where(atom_valid, h0, torch.zeros_like(h0))

    # Global atom indices for bond endpoints; invalid bonds point to dummy slot A.
    b_start = atom_mol_start[bond_mol]
    u = torch.where(bond_valid, b_start + bonds[:, 0].to(torch.int64), A)
    v = torch.where(bond_valid, b_start + bonds[:, 1].to(torch.int64), A)
    bf = bond_feat.to(torch.int64)
    bcode = (bf[:, 0] | (bf[:, 1] << 4) | (bf[:, 2] << 8))
    bhash = _splitmix64(bcode * _B2 + _C1)

    hashes = [h0]
    cur = h0
    for _ in range(1, WL_RADII):
        # Extend cur with one zero dummy entry at index A for invalid bonds.
        cur_pad = torch.cat((cur, cur.new_zeros(1)), dim=0)
        msg_u = torch.where(bond_valid, _mix_pair(cur_pad[v], bhash), torch.zeros_like(bhash))
        msg_v = torch.where(bond_valid, _mix_pair(cur_pad[u], bhash), torch.zeros_like(bhash))
        # Commutative wrapping sum over incident edges -> strictly invariant to edge/atom ordering.
        acc = torch.zeros(A + 1, dtype=torch.int64, device=dev)
        acc.index_add_(0, u, msg_u)
        acc.index_add_(0, v, msg_v)
        nxt = _mix_pair(cur, acc[:A])
        nxt = torch.where(atom_valid, nxt, torch.zeros_like(nxt))
        hashes.append(nxt)
        cur = nxt

    return torch.stack(hashes, dim=-1)


@torch.no_grad()
def within_set_uniqueness(
    atom_hashes: torch.Tensor,
    atom_valid: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Compute per-atom within-set WL uniqueness u_k^{(r)}(a) in [0, 1].

    For each bag b, candidate k, atom a, and radius r:
        u_k^{(r)}(a) = 1 - (1 / (K_valid - 1)) * sum_{k' != k, valid} I[h_r(k, a) in G_{k'}]

    Strictly equivariant to candidate permutation and atom permutation.
    If K_valid <= 1, uniqueness is 0.

    Args:
        atom_hashes: (B, K, A_max, R) int64 WL hashes.
        atom_valid: (B, K, A_max) bool real atom mask.
        cand_valid: (B, K) bool real candidate mask.

    Returns:
        u: (B, K, A_max, R) float32 uniqueness in [0, 1] (0 for padded atoms/candidates).
    """
    B, K, A_max, R = atom_hashes.shape
    dev = atom_hashes.device
    valid_a = atom_valid & cand_valid[:, :, None]  # (B, K, A_max)
    # Count other valid candidates per bag: max(K_valid - 1, 1)
    n_other = (cand_valid.sum(dim=1, keepdim=True) - 1).clamp_min(1).to(torch.float32)  # (B, 1)
    has_rival = (cand_valid.sum(dim=1) > 1)[:, None, None]  # (B, 1, 1)

    eye = torch.eye(K, dtype=torch.bool, device=dev)[None, :, None, :]  # (1, K, 1, K)
    out = torch.empty((B, K, A_max, R), dtype=torch.float32, device=dev)

    # Loop over radii R=4 to keep peak temporary memory tiny (~few MB).
    for r in range(R):
        hr = atom_hashes[..., r]  # (B, K, A_max)
        # Process rival index k' in chunks if K is large (e.g. K=128 at inference).
        shared_count = torch.zeros((B, K, A_max), dtype=torch.float32, device=dev)
        chunk = 16
        for k0 in range(0, K, chunk):
            k1 = min(k0 + chunk, K)
            # (B, K, A_max, 1, 1) == (B, 1, 1, kc, A_max) -> (B, K, A_max, kc, A_max)
            h_other = hr[:, k0:k1, :]  # (B, kc, A_max)
            v_other = valid_a[:, k0:k1, :]  # (B, kc, A_max)
            eq = (hr[:, :, :, None, None] == h_other[:, None, None, :, :]) & v_other[:, None, None, :, :]
            present = eq.any(dim=-1)  # (B, K, A_max, kc)
            not_self = ~eye[:, :, :, k0:k1]  # (1, K, 1, kc)
            shared_count = shared_count + (present & not_self).to(torch.float32).sum(dim=-1)
        u_r = (1.0 - shared_count / n_other[:, :, None]).clamp(0.0, 1.0)
        out[..., r] = torch.where(valid_a & has_rival, u_r, torch.zeros_like(u_r))

    return out


@torch.no_grad()
def project_fragment_uniqueness(
    u_atom: torch.Tensor,
    n_atoms: torch.Tensor,
    frag_lo: torch.Tensor,
    frag_hi: torch.Tensor,
    frag_slot: torch.Tensor,
    frag_cut_u: torch.Tensor,
    frag_cut_v: torch.Tensor,
    frag_cut_valid: torch.Tensor,
) -> torch.Tensor:
    """Project per-atom within-set uniqueness onto fragments via 128-bit atom masks.

    Args:
        u_atom: (N_slots, A_cap, R) float32 atom uniqueness per (bag, cand) slot.
        n_atoms: (N_slots,) int64 heavy atom count per slot.
        frag_lo: (F,) int64 low 64-bit atom mask per fragment.
        frag_hi: (F,) int64 high 64-bit atom mask per fragment.
        frag_slot: (F,) int64 slot index in [0, N_slots) for each fragment.
        frag_cut_u: (F, MAX_K) int64 local atom index u of each cut bond.
        frag_cut_v: (F, MAX_K) int64 local atom index v of each cut bond.
        frag_cut_valid: (F, MAX_K) bool marking valid cut bonds.

    Returns:
        frag_u: (F, 4 * R) float32 concatenating (u_in, u_max, u_out, u_cut).
    """
    N_slots, A_cap, R = u_atom.shape
    F_tot = frag_lo.shape[0]
    dev = u_atom.device
    if F_tot == 0:
        return torch.zeros((0, 4 * R), dtype=torch.float32, device=dev)

    # Precompute total atom uniqueness sum per slot for exact exterior (neutral loss) mean.
    slot_sum = u_atom.sum(dim=1)  # (N_slots, R)
    slot_n = n_atoms.to(torch.float32).clamp_min(1.0)  # (N_slots,)

    # Process fragments in large chunks to minimize kernel launches while bounding peak memory.
    chunk = 32768
    bit_idx = torch.arange(min(A_cap, 64), dtype=torch.int64, device=dev)
    has_hi = A_cap > 64
    hi_idx = torch.arange(A_cap - 64, dtype=torch.int64, device=dev) if has_hi else None

    out = torch.empty((F_tot, 4 * R), dtype=torch.float32, device=dev)
    for f0 in range(0, F_tot, chunk):
        f1 = min(f0 + chunk, F_tot)
        sl = frag_slot[f0:f1]  # (fc,)
        lo = frag_lo[f0:f1]
        hi = frag_hi[f0:f1]
        m_lo = ((lo[:, None] >> bit_idx[None, :]) & 1) == 1  # (fc, <=64)
        if has_hi:
            m_hi = ((hi[:, None] >> hi_idx[None, :]) & 1) == 1
            mask = torch.cat((m_lo, m_hi), dim=1)  # (fc, A_cap)
        else:
            mask = m_lo
        mask_f = mask.to(torch.float32)  # (fc, A_cap)
        ua = u_atom[sl]  # (fc, A_cap, R)

        # 1) Interior mean & max
        n_in = mask_f.sum(dim=1, keepdim=True)  # (fc, 1)
        sum_in = (mask_f[:, :, None] * ua).sum(dim=1)  # (fc, R)
        u_in = sum_in / n_in.clamp_min(1.0)
        u_max = ua.masked_fill(~mask[:, :, None], 0.0).amax(dim=1)  # (fc, R)

        # 2) Exterior (neutral loss) mean
        n_out = (slot_n[sl, None] - n_in).clamp_min(0.0)
        u_out = torch.where(n_out > 0.5, (slot_sum[sl] - sum_in) / n_out.clamp_min(1.0), torch.zeros_like(u_in))

        # 3) Cut-bond endpoint mean
        cu = frag_cut_u[f0:f1].clamp(0, A_cap - 1)  # (fc, K_cut)
        cv = frag_cut_v[f0:f1].clamp(0, A_cap - 1)
        cv_ok = frag_cut_valid[f0:f1].to(torch.float32)  # (fc, K_cut)
        ar = torch.arange(f1 - f0, device=dev)[:, None]
        end_u = ua[ar, cu]  # (fc, K_cut, R)
        end_v = ua[ar, cv]
        cut_sum = ((end_u + end_v) * (0.5 * cv_ok[:, :, None])).sum(dim=1)  # (fc, R)
        u_cut = cut_sum / cv_ok.sum(dim=1, keepdim=True).clamp_min(1.0)

        out[f0:f1] = torch.cat((u_in, u_max, u_out, u_cut), dim=-1)

    return out
