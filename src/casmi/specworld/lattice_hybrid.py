"""Frozen enumerated likelihood plus a normalized grammar-uncovered residual."""

from __future__ import annotations

from torch import nn
from torch.nn import functional as F

from casmi.specworld.lattice_reachability import ReachableLatticePhysics
from casmi.specworld.physics_lattice import _sparse_lse, _sum


def uncovered_log_ratio(signal, weight, inst, uncovered_tic, gate_logit, width):
    """Log density ratio to uniform on unexplained original TIC.

    Without an ion match, density is exactly the uniform mixture component.
    Every ion remains in the fragment distribution's normalization.
    """
    noise = F.logsigmoid(-gate_logit)
    odds = gate_logit[inst] + signal + width.log()[inst]
    return uncovered_tic * noise + _sum(weight * F.softplus(odds), inst, width.numel())


class HybridResidualPhysics(ReachableLatticePhysics):
    """Score lattice ions only where the frozen enumerator has no valid match."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual_gate = nn.Linear(self.cfg.d_model, 1)
        nn.init.zeros_(self.residual_gate.weight)
        nn.init.constant_(self.residual_gate.bias, -3.)
        # Only the enumerated channel keeps its original per-peak noise gate.
        self.peak_noise.requires_grad_(False)

    def forward(self, batch):
        graph = self.encode_graph(batch)
        cond, _, _, ce_loss, _ = self.encode_scans(batch)
        node_ll = self.node_log_prob(batch, graph, cond)
        peak = batch["obs_peak"].long()
        edge_to_peak = batch["edge_obs"].long()
        keep = batch["residual_peak"] & batch["obs_valid"]
        edges = batch["edge_valid"] & keep[edge_to_peak]
        density = self._gaussian(batch["edge_dmz"], batch["edge_mz"])
        edge = node_ll[batch["edge_node"].long()] + batch["edge_log_isotope"] + density
        signal = _sparse_lse(edge, edge_to_peak, peak.numel(), edges)
        scans = batch["i_spec"].long()
        inst = batch["obs_inst"].long()
        weight = batch["p_w"][peak].float().masked_fill(~keep, 0.)
        width = (batch["s_pmz"][scans].float() + 2.).clamp_min(1.)
        activation = self.residual_gate(cond).float().squeeze(-1)[scans]
        tic = batch["residual_tic"]
        residual = uncovered_log_ratio(signal, weight, inst, tic, activation, width)
        valid = batch["inst_valid"]
        frozen = batch["v5_ll"]
        return {
            "spec_ll": (frozen + residual).masked_fill(~valid, 0.),
            "residual_ll": residual.masked_fill(~valid, 0.),
            "signal_tic": tic.masked_fill(~valid, 0.),
            "ce_loss": ce_loss,
        }
