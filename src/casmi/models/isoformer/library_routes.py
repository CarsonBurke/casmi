"""Native fragment-route probabilities over sparse library-supported peaks."""

from __future__ import annotations

from typing import NamedTuple

import torch

from casmi.kernels.gather import gather, segment_pool
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import Responsibilities


class NativeRouteIndex(NamedTuple):
    """Sorted geometry for the expanded native instance and fragment rows."""

    row_key: torch.Tensor  # (R,) instance * native formula capacity + formula, int64 max on padding
    pair_row: torch.Tensor  # (N,) expanded physical row of each pair, nondecreasing
    pair_frag: torch.Tensor  # (N,) native fragment slot of each pair
    n_pairs: torch.Tensor  # () live prefix of the pair arrays


def _span_indices(start: torch.Tensor, end: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact ragged spans into their original indices and sorted span owners."""
    count = end - start
    owner = torch.repeat_interleave(torch.arange(len(count), device=start.device), count)
    offsets = count.cumsum(0) - count
    return torch.arange(len(owner), device=start.device) + (start - offsets)[owner], owner


def _uniform_site_probabilities(
    routes: NativeRouteIndex, row: torch.Tensor, candidate: torch.Tensor, frag_lo: torch.Tensor, frag_hi: torch.Tensor,
    core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor,
) -> torch.Tensor:
    """Uniformly average entire-core and touches-modification events over each row's drawn routes."""
    keys = row.to(routes.pair_row.dtype)
    start = torch.searchsorted(routes.pair_row, keys).clamp(max=routes.n_pairs)
    end = torch.searchsorted(routes.pair_row, keys, right=True).clamp(max=routes.n_pairs)
    entries, owner = _span_indices(start, end)
    if not len(entries):
        return torch.zeros((len(row), 2 * pair_valid.shape[-1]), device=row.device, dtype=torch.float32)
    slot = routes.pair_frag[entries].long()
    valid = (slot >= 0) & (slot < len(frag_lo))
    safe_slot = slot.clamp(0, len(frag_lo) - 1)
    fragment = torch.stack((frag_lo[safe_slot], frag_hi[safe_slot]), dim=-1)
    cand = candidate[owner]
    present = valid[:, None] & (fragment != 0).any(-1, keepdim=True) & pair_valid[cand]
    inside = ((fragment[:, None] & ~core[cand]) == 0).all(-1) & present
    touches = ((fragment[:, None] & modified[cand]) != 0).any(-1) & present
    summed = segment_pool(torch.cat((inside, touches, valid[:, None]), dim=-1).float(), owner,
                          len(row), presorted=True)
    return summed[:, :-1] / summed[:, -1:].clamp_min(1.0)


class _JointRouteTrace(NamedTuple):
    selected: torch.Tensor  # supported candidate-peak grid positions
    edge: torch.Tensor      # all explaining edge IDs for those positions
    peak_owner: torch.Tensor
    tracked: torch.Tensor   # positions in edge that have a drawn row
    fractions: torch.Tensor # event fractions for tracked positions only


def _trace_joint_routes(
    routes: NativeRouteIndex, frag_lo: torch.Tensor, frag_hi: torch.Tensor, peak_spec: torch.Tensor,
    t_live: EdgeTable, rp: Responsibilities, inst_peak: torch.Tensor, active: torch.Tensor,
    core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor,
    formula_stride: int,
) -> _JointRouteTrace:
    if (inst_peak.ndim != 3 or active.shape != inst_peak.shape or pair_valid.ndim != 3
            or pair_valid.shape[:2] != inst_peak.shape[:2] or core.shape != (*pair_valid.shape, 2)
            or modified.shape != core.shape or formula_stride <= 0):
        raise ValueError("route events require native peak grids and paired signed atom words")

    width = pair_valid.shape[-1]
    empty = inst_peak.new_empty(0)
    fractions = rp.pi.new_empty((0, 2 * width), dtype=torch.float32)
    if not (width and len(routes.row_key) and len(frag_lo) and len(peak_spec)):
        return _JointRouteTrace(empty, empty, empty, empty, fractions)
    support = active & pair_valid.any(-1, keepdim=True) & (inst_peak >= 0) & (inst_peak < len(peak_spec))
    selected = torch.nonzero(support.reshape(-1), as_tuple=True)[0]
    if not len(selected):
        return _JointRouteTrace(selected, empty, empty, empty, fractions)

    peaks = inst_peak.reshape(-1)[selected]
    start = torch.searchsorted(rp.dead, peaks)
    end = torch.searchsorted(rp.dead, peaks, right=True)
    edge, peak_owner = _span_indices(start, end)
    instance = peak_spec[peaks[peak_owner]].long()
    formula = t_live.table_row[edge].long()
    valid_formula = (formula >= 0) & (formula < formula_stride)
    key = instance * formula_stride + torch.where(valid_formula, formula, 0)
    row = torch.searchsorted(routes.row_key, key).clamp_max(len(routes.row_key) - 1)
    tracked = rp.real[edge] & valid_formula & (instance >= 0) & (routes.row_key[row] == key)
    keep = torch.nonzero(tracked, as_tuple=True)[0]
    if len(keep):
        candidate = selected[peak_owner[keep]] // inst_peak.shape[-1]
        stride = pair_valid.shape[0] * pair_valid.shape[1]
        unique, owner = torch.unique(row[keep] * stride + candidate, return_inverse=True)
        unique_fractions = _uniform_site_probabilities(
            routes, unique // stride, unique % stride, frag_lo, frag_hi,
            core.reshape(stride, width, 2), modified.reshape(stride, width, 2),
            pair_valid.reshape(stride, width),
        )
        fractions = unique_fractions[owner]
    return _JointRouteTrace(selected, edge, peak_owner, keep, fractions)


def _contract_joint_routes(trace: _JointRouteTrace, pi: torch.Tensor, n_peaks: int, width: int) -> torch.Tensor:
    output = pi[:0].sum().expand(n_peaks, 2 * width)
    if len(trace.tracked):
        mass = trace.fractions * gather(pi[:, None], trace.edge[trace.tracked])
        selected_events = segment_pool(mass, trace.peak_owner[trace.tracked], len(trace.selected), presorted=True)
        output = output.index_copy(0, trace.selected, selected_events)
    return output


def joint_fragment_events(
    routes: NativeRouteIndex, frag_lo: torch.Tensor, frag_hi: torch.Tensor, peak_spec: torch.Tensor,
    t_live: EdgeTable, rp: Responsibilities, inst_peak: torch.Tensor, active: torch.Tensor,
    core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor,
    *, formula_stride: int, live_pi: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact joint core and modification events as two (B, K, P, L) grids.

    Only signed active peaks enter the join. An edge's instance and native formula
    locate the expanded physical row, whose fragment slots have uniform weight.
    Each edge retains its responsibility over all of the peak's items. Lattice
    items and rows without drawn routes contribute zero to the events.

    Event counts depend on fixed geometry. The two comparison arms share the
    same forward values, with only the live arm differentiating through pi.
    """
    trace = _trace_joint_routes(
        routes, frag_lo, frag_hi, peak_spec, t_live, rp, inst_peak, active, core, modified, pair_valid, formula_stride,
    )
    width = pair_valid.shape[-1]
    pi = rp.pi.float() if live_pi else rp.pi.detach().float()
    grid = _contract_joint_routes(trace, pi, inst_peak.numel(), width).reshape(*inst_peak.shape, 2 * width)
    return grid[..., :width], grid[..., width:]
