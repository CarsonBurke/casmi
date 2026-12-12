"""Physical edge probabilities and detector weights for cyclic connectivity."""

import torch

from casmi.inverse import cluster_cuda, poly_hydrogen
from casmi.inverse.poly_emitter import BINS, MODES, SIZE, Paths


def select(site, idx):
    return site.gather(1, idx.long()[..., None].expand(-1, -1, site.size(-1)))


class Emitter(poly_hydrogen.Emitter):
    def parameters_for(self, graph, obs, g):
        pm = obs.precursor
        ce = obs.energy
        charge = obs.charge.float()
        e = torch.where(ce > 0, ce, 0.0).sum(-1) / (ce > 0).sum(-1).clamp_min(1) / 50
        inputs = torch.stack(
            (
                pm / 500,
                pm - pm.round(),
                charge / 2,
                e,
                (e == 0).float(),
                e.square(),
                e / (pm / 500).clamp_min(0.1),
                pm.log() / 6,
            ),
            -1,
        )
        scan = torch.cat((self.adduct(obs.adduct), inputs), -1)
        context = self.context(torch.cat((graph.summary, scan), -1))
        x = graph.site + context[:, None]
        origin = self.origin(x).float().masked_fill(~graph.valid[..., None], -1e6).softmax(1)
        u, v = select(x, g.src), select(x, g.dst)
        edge = self.edge(g.bond)
        link = torch.cat((u + v, (u - v).abs(), edge), -1)
        retain = (self.transmit(link).float() + self.retention).sigmoid()
        shift = self.shift(context).float().view(-1, MODES, 14).softmax(2)
        mix = self.weight(context).float().softmax(-1)
        noise = self.noise(scan).float().view(-1, 2, SIZE).softmax(-1)
        paths = Paths(origin, retain, shift, mix, noise)
        u, v = select(graph.site, g.src), select(graph.site, g.dst)
        left = self.movement(torch.cat((u, v, edge), -1)).float() - 1.8
        right = self.movement(torch.cat((v, u, edge), -1)).float() - 1.8
        rates = torch.stack((left, right, torch.zeros_like(left)), -1).softmax(-1)
        return paths, rates[..., :2].transpose(1, 2).contiguous()

    def spectrum(self, graph, obs, schedule, params, mode="joint"):
        paths, rates = params
        q = paths.charge.transpose(1, 2).contiguous()
        p = paths.edge.transpose(1, 2).contiguous()
        mass = graph.mass.int().repeat_interleave(MODES, 0)
        b = len(q)
        if mode == "none":
            rates = torch.zeros_like(rates)
        if mode == "reverse":
            rates = rates.flip(-1)
        with torch.autocast("cuda", enabled=False):
            x = cluster_cuda.polynomial(
                schedule,
                self.units,
                mass,
                q.flatten(0, 1),
                p.flatten(0, 1),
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

    def forward(self, g, obs, schedule):
        graph = self.encode(g)
        return self.spectrum(graph, obs, schedule, self.parameters_for(graph, obs, g))
