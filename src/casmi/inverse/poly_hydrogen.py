"""Charged components with reversible hydrogen exchange between cut endpoints."""

import torch
from torch import nn

from casmi import chem
from casmi.inverse import poly_emitter as base
from casmi.inverse import poly_transfer
from casmi.inverse.poly_emitter import BINS, MODES, SIZE


class Emitter(base.Emitter):
    def __init__(self, carriers, d=192, h=128):
        super().__init__(carriers, d, h)
        self.movement = nn.Sequential(nn.Linear(2 * h + 32, h), nn.SiLU(), nn.Linear(h, MODES))
        self.register_buffer("hydrogen", base.phase_table(chem.ELEMENT_MASSES[1]).flatten())

    def parameters_for(self, graph, obs, tree):
        paths = super().parameters_for(graph, obs, tree)
        u = base.postorder(graph.site, tree)
        v = u.gather(1, tree.parent.clamp_min(0).long()[..., None].expand_as(u))
        edge = self.edge(tree.bond)
        # Same ordered-pair function in both directions ensures equivariance.
        left = self.movement(torch.cat((u, v, edge), -1)).float() - 1.8
        right = self.movement(torch.cat((v, u, edge), -1)).float() - 1.8
        rates = torch.stack((left, right, torch.zeros_like(left)), -1).softmax(-1)
        return paths, rates[..., :2].transpose(1, 2).contiguous()

    def spectrum(self, graph, obs, tree, params, mode="joint"):
        paths, rates = params
        if mode == "none":
            rates = torch.zeros_like(rates)
        elif mode == "reverse":
            rates = rates.flip(-1)
        elif mode == "neutral":
            rates = rates.mean(-1, keepdim=True).expand_as(rates).contiguous()
        q, p = base.factors(paths, graph, tree, mode)
        b, _, n = q.shape
        mass = graph.mass.gather(1, tree.atom.long()).int().repeat_interleave(MODES, 0)
        with torch.autocast("cuda", enabled=False):
            count = graph.valid.sum(1, dtype=torch.int32).repeat_interleave(MODES)
            children = tree.children.repeat_interleave(MODES, 0)
            x = poly_transfer.polynomial(
                self.units,
                mass,
                q.flatten(0, 1),
                p.flatten(0, 1),
                children,
                count,
                rates.flatten(0, 1),
                self.hydrogen,
            )
            carrier = torch.view_as_real(self.carriers[obs.adduct.long()]).flatten(2)
            kernel = torch.view_as_complex((paths.shift @ carrier).reshape(b, MODES, 2, BINS, 2))
            characteristic = x.view(b, MODES, 2, BINS) * kernel
            # Positive rounding guard for tiny negative FFT residuals.
            raw = torch.fft.irfft(
                (characteristic * paths.mix[:, 1:, None, None]).sum(1) * self.window, n=SIZE
            )
            law = raw.clamp_min(0) + paths.mix[:, :1, None] * paths.background + 1.0e-5 / SIZE
            return law / law.sum(2, keepdim=True)
