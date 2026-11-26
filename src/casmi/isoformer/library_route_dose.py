"""Measure which signed native library events can train an ion responsibility."""

from __future__ import annotations

import torch

from casmi.isoformer.library_routes import NativeRouteIndex, _contract_joint_routes, _trace_joint_routes
from casmi.kernels.gather import segment_pool
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import LOG_SHARE_MIN, Responsibilities, responsibilities


@torch.inference_mode(False)
def measure_route_dose(
    routes: NativeRouteIndex, frag_lo: torch.Tensor, frag_hi: torch.Tensor, peak_spec: torch.Tensor,
    table: EdgeTable, rp: Responsibilities, inst_peak: torch.Tensor, peak_ok: torch.Tensor,
    core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor,
    invariant: torch.Tensor, displaced: torch.Tensor, peak_weight: torch.Tensor,
    *, formula_stride: int,
) -> dict:
    """Audit event variation and one analytic log-share VJP per batch with signal.

    The TIC counts each supported candidate-peak once using squared native
    weights. Alignment dose sums signed, confidence-weighted donor strengths
    once per lane. Either of a lane's two events can supply variation. All
    positive-posterior native edges enter the event comparison, including
    lattice items and missing drawn routes with event value zero.
    """
    if peak_weight.shape != (inst_peak.shape[0], inst_peak.shape[-1]):
        raise ValueError("route dose requires native retained weights per bag and peak")

    width = pair_valid.shape[-1]
    shape = (*inst_peak.shape, width)
    with torch.no_grad():
        peak_live = peak_ok & (inst_peak >= 0) & (inst_peak < len(peak_spec))
        live_lane = peak_live[..., None] & pair_valid[..., None, :]
        direct = torch.where(live_lane & (invariant > 0), invariant, 0.0).broadcast_to(shape)
        shifted = torch.where(live_lane & (displaced > 0), displaced, 0.0).broadcast_to(shape)
        alignment = (direct + shifted).reshape(inst_peak.numel(), width)
        signed_lane = alignment > 0
        signed_peak = signed_lane.any(-1)
        tic = peak_weight[:, None].expand_as(inst_peak).reshape(-1).double().square()
        signed_grid = torch.nonzero(signed_peak, as_tuple=True)[0]
        multi_edge_grid = signed_grid[rp.n_edges[inst_peak.reshape(-1)[signed_grid]] > 1]
        trace = _trace_joint_routes(
            routes, frag_lo, frag_hi, peak_spec, table, rp, inst_peak,
            signed_peak.reshape_as(inst_peak), core, modified, pair_valid, formula_stride,
        )
        owner = trace.peak_owner
        pi = rp.pi.detach().float()
        edge_pi = pi[trace.edge]
        g = pi.new_zeros((len(trace.edge), 2 * width)).index_copy(0, trace.tracked, trace.fractions)
        groups = owner[:, None].expand_as(g)
        ref_shape = (len(trace.selected), 2 * width)
        live_edge = (edge_pi > 0)[:, None]
        lo = g.new_full(ref_shape, torch.inf).scatter_reduce_(
            0, groups, torch.where(live_edge, g, torch.inf), "amin",
        )
        hi = g.new_full(ref_shape, -torch.inf).scatter_reduce_(
            0, groups, torch.where(live_edge, g, -torch.inf), "amax",
        )
        signed = signed_lane[trace.selected]
        varied = (lo < hi) & torch.cat((signed, signed), dim=-1)
        varied_lane = varied[:, :width] | varied[:, width:]
        varied_peak = varied_lane.any(-1)
        mean = segment_pool(edge_pi[:, None] * g, owner, len(trace.selected), presorted=True) if len(trace.edge) else g.new_zeros(ref_shape)
        analytic = edge_pi[:, None] * (g - mean[owner])
        # The native responsibility softmax clamps its source log shares.
        valid_source = table.log_share[trace.edge] >= LOG_SHARE_MIN
        analytic = torch.where(valid_source[:, None], analytic, 0.0)
        dose = analytic.new_zeros(ref_shape).scatter_reduce_(0, groups, analytic.abs(), "amax")
        dose = torch.where(varied, dose, 0.0)
        gradient_lane = (dose[:, :width] > 0) | (dose[:, width:] > 0)
        gradient_peak = gradient_lane.any(-1)

    with torch.enable_grad():
        log_share = table.log_share.detach().clone().requires_grad_()
        # Keep exactly the native live items, including any lattice denominator
        # mass, without needing the original structure-table capacity here.
        sentinel = torch.iinfo(table.table_row.dtype).max
        replay = table._replace(log_share=log_share, table_row=table.table_row.masked_fill(~rp.real, sentinel))
        live_pi = responsibilities(replay, rp.n_edges.numel(), sentinel).pi
        live_out = _contract_joint_routes(trace, live_pi, inst_peak.numel(), width)
        detached_out = _contract_joint_routes(trace, pi, inst_peak.numel(), width)
        forward_bitwise = torch.equal(live_out.detach().view(torch.int32), detached_out.view(torch.int32))
        vjp_events = 0
        vjp_max_abs = vjp_max_ref_abs = 0.0
        vjp_close = True
        if bool(gradient_peak.any()):
            # The largest elementary derivative gives a decisive check without
            # cancellation across donor lanes or repeated candidate contexts.
            target = int(dose.reshape(-1).argmax())
            owner_id, event = divmod(target, 2 * width)
            output = live_out[trace.selected[owner_id], event]
            actual, = torch.autograd.grad(output, log_share)
            on_peak = owner == owner_id
            expected = torch.zeros_like(actual).index_copy(0, trace.edge[on_peak], analytic[on_peak, event])
            vjp_events = 1
            vjp_max_abs = float((actual - expected).abs().max())
            vjp_max_ref_abs = float(expected.abs().max())
            vjp_close = bool(actual.abs().max() > 0) and torch.allclose(actual, expected, rtol=2e-5, atol=2e-7)

    return {
        "signed_peaks": int(signed_peak.sum()),
        "multi_edge_peaks": len(multi_edge_grid),
        "varied_peaks": int(varied_peak.sum()),
        "gradient_peaks": int(gradient_peak.sum()),
        "signed_tic": float(tic[signed_peak].sum()),
        "multi_edge_tic": float(tic[multi_edge_grid].sum()),
        "varied_tic": float(tic[trace.selected[varied_peak]].sum()),
        "gradient_tic": float(tic[trace.selected[gradient_peak]].sum()),
        "signed_alignment": float(alignment.double().sum()),
        "varied_alignment": float(alignment[trace.selected][varied_lane].double().sum()),
        "signed_events": 2 * int(signed_lane.sum()),
        "varied_events": int(varied.sum()),
        "forward_bitwise": forward_bitwise,
        "vjp_events": vjp_events,
        "vjp_max_abs": vjp_max_abs,
        "vjp_max_ref_abs": vjp_max_ref_abs,
        "vjp_close": vjp_close,
    }
