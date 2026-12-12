from __future__ import annotations

import torch

from casmi.models.isoformer.backbone import BackboneOut
from casmi.models.kernels.gather import segment_pool
from casmi.models.omni.contracts import EdgeTable
from casmi.models.omni.readout import Responsibilities

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _row_atom_membership_kernel(
        LO,
        HI,
        SF,
        COUNTS,
        ROW_N,
        SL: tl.constexpr,
        F_ROWS: tl.constexpr,
        A_BATCH: tl.constexpr,
        BF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = pid * BF + tl.arange(0, BF)
        in_bounds = s < SL
        sf = tl.load(SF + s, mask=in_bounds, other=-1)
        valid = in_bounds & (sf >= 0) & (sf < F_ROWS)
        lo = tl.load(LO + s, mask=valid, other=0).to(tl.uint64)
        hi = tl.load(HI + s, mask=valid, other=0).to(tl.uint64)
        tl.atomic_add(ROW_N + sf, 1, mask=valid)
        max_atoms = A_BATCH - 1
        for a in range(0, max_atoms):
            if a < 64:
                bit = ((lo >> a) & 1) != 0
            elif a < 128:
                bit = ((hi >> (a - 64)) & 1) != 0
            else:
                bit = valid & False
            hit = valid & bit
            tl.atomic_add(COUNTS + sf * A_BATCH + (a + 1), 1, mask=hit)


@torch.no_grad()
def compute_row_atom_membership(bb: BackboneOut, a_batch: int) -> torch.Tensor:
    F_rows = bb.row_state.shape[0]
    dev = bb.row_state.device
    if bb.frag_lo is None or bb.frag_hi is None or bb.slot_formula is None or a_batch <= 1:
        return torch.zeros((F_rows, a_batch), device=dev, dtype=torch.float32)

    lo = bb.frag_lo.contiguous()
    hi = bb.frag_hi.contiguous()
    sf = bb.slot_formula.long().contiguous()
    SL = lo.shape[0]
    if SL == 0:
        return torch.zeros((F_rows, a_batch), device=dev, dtype=torch.float32)

    if lo.is_cuda and _HAS_TRITON and a_batch <= 129:
        counts = torch.zeros((F_rows, a_batch), device=dev, dtype=torch.int32)
        row_n = torch.zeros((F_rows,), device=dev, dtype=torch.int32)
        BF = 64
        grid = ((SL + BF - 1) // BF,)
        _row_atom_membership_kernel[grid](
            lo, hi, sf, counts, row_n, SL=SL, F_ROWS=F_rows, A_BATCH=a_batch, BF=BF
        )
        return counts.float() / row_n.clamp(min=1).float()[:, None]

    valid = (sf >= 0) & (sf < F_rows)
    sf_safe = torch.where(valid, sf, 0)
    n_atoms = min(a_batch - 1, 128)
    bits = torch.arange(n_atoms, device=dev, dtype=torch.int64)
    lo_bits = ((lo[:, None] >> bits[None, : min(64, n_atoms)]) & 1).float()
    if n_atoms > 64:
        hi_bits = ((hi[:, None] >> (bits[None, 64:] - 64)) & 1).float()
        atom_mem = torch.cat([lo_bits, hi_bits], dim=-1)
    else:
        atom_mem = lo_bits
    atom_mem = atom_mem * valid[:, None].float()

    counts = torch.zeros((F_rows, a_batch), device=dev, dtype=torch.float32)
    counts[:, 1 : 1 + n_atoms].index_add_(0, sf_safe, atom_mem)
    row_n = torch.zeros((F_rows,), device=dev, dtype=torch.float32)
    row_n.index_add_(0, sf_safe, valid.float())
    return counts / row_n.clamp(min=1.0)[:, None]


@torch.no_grad()
def compute_peak_atom_membership(
    bb: BackboneOut,
    t_live: EdgeTable,
    rp: Responsibilities,
    inst_peak: torch.Tensor,
    has_grid: torch.Tensor,
    ok: torch.Tensor,
    a_batch: int,
) -> torch.Tensor:
    B_q, K, P = inst_peak.shape
    dev = inst_peak.device
    out_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    if bb.frag_lo is None or bb.frag_hi is None or bb.slot_formula is None or a_batch <= 1:
        return torch.zeros((B_q, K, P, a_batch), device=dev, dtype=out_dtype)

    F_rows = bb.row_state.shape[0]
    P_inst = bb.peak_w.shape[0]
    m_row = compute_row_atom_membership(bb, a_batch)
    row_safe = torch.where(rp.real, t_live.table_row.long().clamp(0, F_rows - 1), 0)
    pi = torch.where(rp.real, rp.pi.detach().float(), 0.0)
    e_mem = pi[:, None] * m_row.index_select(0, row_safe)
    p_inst_mem = segment_pool(e_mem, rp.dead, P_inst, presorted=True)
    ip_safe = torch.where(ok, inst_peak.clamp(0, P_inst - 1), 0)
    grid_mem = p_inst_mem.index_select(0, ip_safe.reshape(-1)).view(B_q, K, P, a_batch)
    grid_mem = grid_mem * (has_grid & ok)[..., None].float()
    return grid_mem.clamp(0.0, 1.0).to(out_dtype)
