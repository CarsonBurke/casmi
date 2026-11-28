"""A normalized, structure-conditioned distribution over a precursor's count lattice.

Each carrier is a root choice. Given this choice, count conditionals traverse the
elements in ORDER. Their product includes every in-budget ion composition. Sparse
measurement programs visit only the prefixes that can explain observed m/z values.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_BOND_CODES, N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, PeakNoise
from casmi.kernels.gather import segment_pool
from casmi.specworld.packed_physics import PackedConditionEncoder, PackedMolTrunk

ORDER = tuple(ELEMENT_INDEX[e] for e in ("As", "K", "Na", "Se", "B", "Si", "I", "Br", "Cl", "F", "S", "P", "N", "O", "C", "H"))
ENERGIES = (10., 20., 30., 40., 55., 75.)
N_ELEM = len(ELEMENTS)
N_MIX = 3
H = ELEMENT_INDEX["H"]


def count_log_prob(count, low, high, logits, loc, scale):
    """Discretized logistic mixture with the tails included at the two endpoints."""
    count = count[..., None].float()
    low = low[..., None]
    high = high[..., None]
    scale = scale.float()
    z_lo = (count - .5 - loc.float()) / scale
    z_hi = z_lo + scale.reciprocal()
    mid = F.logsigmoid(z_hi) + F.logsigmoid(-z_lo) + (-torch.expm1(-scale.reciprocal())).log()
    p = torch.where(count == low, F.logsigmoid(z_hi), torch.where(count == high, F.logsigmoid(-z_lo), mid))
    p = torch.where(low == high, 0., p)
    valid = ((count >= low) & (count <= high)).squeeze(-1)
    return (p + logits.float().log_softmax(-1)).logsumexp(-1).masked_fill(~valid, -torch.inf)



def _accumulate_prefix(log_prob, parent):
    """Sum a <=16-element tree path by doubling the ancestor distance each pass."""
    for _ in range((N_ELEM - 1).bit_length()):
        live = parent >= 0
        prev = parent.clamp_min(0)
        log_prob = log_prob + log_prob[prev].masked_fill(~live, 0.)
        parent = parent[prev].masked_fill(~live, -1)
    return log_prob


def _transition(parent, count, low, high, logits, centers, scale):
    live = parent >= 0
    use = parent.clamp_min(0)
    count = torch.where(live, count.long(), low[use])
    ll = count_log_prob(count, low[use], high[use], logits[use], centers[use], scale[use])
    return ll.masked_fill(~live, 0.)

def _sum(src, index, size):
    return src.new_zeros((size, *src.shape[1:])).index_add(0, index, src)


def _max(src, index, size):
    shape = (size, *src.shape[1:])
    ix = index.reshape((-1,) + (1,) * (src.ndim - 1)).expand_as(src)
    return src.new_full(shape, -1.e30).scatter_reduce(0, ix, src, reduce="amax")


def _sparse_lse(src, index, size, valid):
    src = src.float().masked_fill(~valid, -1.e30)
    high = _max(src.detach(), index, size)
    mass = _sum((src - high[index]).exp().masked_fill(~valid, 0.), index, size)
    return high + mass.clamp_min(1.e-30).log()


def _pool(keys, values, query, owner, valid, size):
    score = ((keys @ query.T) / math.sqrt(keys.shape[-1])).float().masked_fill(~valid[:, None], -1.e30)
    high = _max(score.detach(), owner, size)
    w = (score - high[owner]).exp().masked_fill(~valid[:, None], 0.)
    w = w / _sum(w, owner, size)[owner].clamp_min(1.e-20)
    out = _sum(w[..., None] * values.float()[:, None], owner, size)
    return out.to(values.dtype)


class LatticePhysics(nn.Module):
    """MolTrunk atom/bond attention, exact count probabilities and shared scan context."""

    def __init__(self, cfg: ForwardConfig, *, n_carriers: int, width: int = 32, slots: int = 8):
        super().__init__()
        if cfg.library or n_carriers < 1:
            raise ValueError("lattice physics needs carrier states and no source-library labels")
        self.cfg = cfg
        self.n_carriers = n_carriers
        self.width = width
        self.mol = PackedMolTrunk(cfg)
        self.acquire = PackedConditionEncoder(cfg)
        d = cfg.d_model

        self.atom_kv = nn.Linear(d, 2 * width, bias=False)
        self.bond_ends = nn.Linear(d, width, bias=False)
        self.bond_kv = nn.Linear(2 * width, 2 * width, bias=False)
        self.bond_emb = nn.Embedding(N_BOND_CODES, width)
        self.atom_queries = nn.Parameter(torch.randn(slots, width) / math.sqrt(width))
        self.bond_queries = nn.Parameter(torch.randn(slots, width) / math.sqrt(width))
        self.graph_proj = nn.Linear(d, width, bias=False)
        self.route_kv = nn.Linear(width, 2 * width, bias=False)
        self.carrier_graph = nn.Linear(width, n_carriers)
        self.carrier_scan = nn.Linear(d, width, bias=False)

        self.prefix = nn.Linear(N_ELEM, width, bias=False)
        self.element = nn.Embedding(N_ELEM, width)
        self.carrier = nn.Embedding(n_carriers, width)
        self.scan_query = nn.Linear(d, width, bias=False)
        self.count_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * N_MIX))

        self.peak_proj = nn.Sequential(nn.Linear(N_PEAK_FEATURES, width), nn.GELU(), nn.Linear(width, width))
        self.scan_features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(ENERGIES) + 1))
        self.ce_distribution = nn.Linear(len(ENERGIES), d, bias=False)
        nn.init.zeros_(self.ce_distribution.weight)
        self.peak_noise = PeakNoise(cfg)
        self.offset_ppm = nn.Parameter(torch.zeros(()))
        self.log_sigma_ppm = nn.Parameter(torch.tensor(math.log(4.)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(.002)))
        self.register_buffer("energy_grid", torch.tensor(ENERGIES), persistent=False)
        self.register_buffer("default_ce", torch.tensor([.08, .14, .24, .24, .20, .10]).log(), persistent=False)

    @property
    def output_layers(self):
        """Keep emission and noise readouts in AdamW under the native optimizer split."""
        return self.carrier_graph, self.count_head[-1], self.scan_features[-1], self.peak_noise.out

    def encode_graph(self, batch):
        atom, glob = self.mol(batch["tok_feat"].long(), batch["tok_kind"], batch["pair_code"], batch["mol_tok"].long())
        ak, av = self.atom_kv(atom).chunk(2, -1)
        n = glob.shape[0]
        atom_ctx = _pool(ak, av, self.atom_queries.to(ak.dtype), batch["tok_mol"].long(), batch["tok_kind"] == 2, n)
        ends = self.bond_ends(atom)
        src = ends[batch["bond_src"].long()]
        dst = ends[batch["bond_dst"].long()]
        variant = self.bond_emb(batch["bond_type"].long()).to(ends.dtype)
        bk, bv = self.bond_kv(torch.cat((src + dst + variant, (src - dst).abs()), -1)).chunk(2, -1)
        bond_ctx = _pool(bk, bv, self.bond_queries.to(bk.dtype), batch["bond_mol"].long(), batch["bond_valid"], n)
        whole = self.graph_proj(glob)
        key, value = self.route_kv(atom_ctx + bond_ctx + whole[:, None]).chunk(2, -1)
        return whole, key, value

    def encode_scans(self, batch):
        """Infer one shared CE and one shared informativeness measure per acquisition."""
        pspec = batch["p_spec"].long()
        ce = batch["s_ce"].float()
        weight = batch["p_w"].float()
        nspec = ce.shape[0]
        with torch.autocast(ce.device.type, enabled=False):
            peak_context = segment_pool(self.peak_proj(batch["p_feat"].float()) * weight[:, None], pspec, nspec)
            logit = self.scan_features(peak_context)
        prior, scan_logit = logit[:, :-1] + self.default_ce, logit[:, -1]
        known = ce.isfinite()
        target = ce.masked_fill(~known, 0.)
        soft_label = (-.5 * ((target[..., None] - self.energy_grid) / 5.).square()).softmax(-1)
        support = known.sum(-1, keepdim=True)
        distribution = (soft_label * known[..., None]).sum(-2) / support.clamp_min(1)
        ce_loss = -(prior.log_softmax(-1) * distribution).sum() / known.any(-1).sum().clamp_min(1)
        posterior = prior.softmax(-1)
        predict = (posterior * self.energy_grid).sum(-1, keepdim=True)
        seen = batch.get("ce_visible", known.any(-1))[:, None] & known.any(-1, keepdim=True)
        inferred = torch.where(
            seen, ce, torch.cat((predict, ce.new_full((nspec, ce.size(-1) - 1), torch.nan)), dim=-1),
        )
        cond = self.acquire(
            batch["s_adduct"].long(), batch["s_adduct"].new_zeros(nspec).long(), batch["s_domain"].long(),
            batch["s_mode"].long(), inferred, batch["s_pmz"],
            extra=self.ce_distribution(posterior).masked_fill(seen, 0.),
        )
        noise = self.peak_noise(batch["p_feat"], pspec, cond).float()
        return cond, scan_logit, noise, ce_loss, predict.squeeze(-1)

    def node_log_prob(self, batch, graph, cond):
        whole, key, value = graph
        i_mol, i_spec = batch["i_mol"].long(), batch["i_spec"].long()
        pi = batch["prefix_inst"].long()
        element, pc = batch["prefix_element"].long(), batch["prefix_carrier"].long()
        mol, scan = i_mol[pi], i_spec[pi]
        f = batch["lattice_formula"][mol].float() * batch["s_multiplicity"][scan, None]
        prefix = batch["prefix_counts"]
        q = self.prefix(prefix.float() / f.clamp_min(1))
        q = q + self.element(element).to(q.dtype) + self.carrier(pc).to(q.dtype) + self.scan_query(cond)[scan]
        route = ((key[mol] * q[:, None]).sum(-1).float() / math.sqrt(self.width)).softmax(-1)
        state = (route.to(value.dtype)[..., None] * value[mol]).sum(-2)
        logits, center, dispersion = self.count_head(state).float().chunk(3, -1)

        low = batch["carrier_lower"][scan, pc, element].long()
        high = f.gather(1, element[:, None]).squeeze(-1).long()
        delta = (high - low).clamp_min(0)
        # Stagger adjacent components initially. Centers can all move anywhere in the count interval.
        centers = low[:, None] + delta[:, None] * (center + center.new_tensor((-1., 0., 1.))).sigmoid()
        scale = .03 + F.softplus(dispersion)
        parent = batch["prefix_parent"].long()
        prev = _transition(parent, batch["prefix_count"], low, high, logits, centers, scale)
        ancestors = _accumulate_prefix(prev, parent)
        terminal = batch["node_prefix"].long()
        leaf = _transition(terminal, batch["node_count"], low, high, logits, centers, scale)
        path = leaf + ancestors[terminal.clamp_min(0)].masked_fill(terminal < 0, 0.)
        inst = batch["lattice_inst"].long()
        node_carrier = batch["lattice_carrier"].long()
        carrier_context = whole[i_mol] * (1 + self.carrier_scan(cond)[i_spec].tanh())
        carrier_logit = self.carrier_graph(carrier_context).float()
        upper = batch["lattice_formula"][i_mol] * batch["s_multiplicity"][i_spec, None]
        allowed = batch["carrier_valid"][i_spec] & (batch["carrier_lower"][i_spec] <= upper[:, None]).all(-1)
        carrier_logit = carrier_logit.masked_fill(~allowed, -1.e30).log_softmax(-1)
        categorical = carrier_logit[inst, node_carrier]
        return categorical + path

    def _gaussian(self, delta_mz, predicted):
        """Calibrated Gaussian density normalized on the matcher's finite ppm window."""
        predicted = predicted.float()
        scale = torch.sqrt(
            1.e-8 + self.log_sigma_abs.exp().square() + (predicted * (1.e-6 * self.log_sigma_ppm.exp())).square(),
        )
        shift = predicted * (12.e-6 * self.offset_ppm.tanh())
        ppm = MATCH_PPM * 1.e-6
        low = -torch.maximum(predicted * (ppm / (1 + ppm)), predicted.new_full((), MATCH_ABS))
        high = torch.maximum(predicted * (ppm / (1 - ppm)), predicted.new_full((), MATCH_ABS))
        norm = torch.special.ndtr((high - shift) / scale) - torch.special.ndtr((low - shift) / scale)
        error = (delta_mz.float() - shift) / scale
        return -.5 * (error.square() + math.log(2 * math.pi)) - scale.log() - norm.clamp_min(1.e-15).log()

    def forward(self, batch):
        graph = self.encode_graph(batch)
        cond, scan, peak_noise, ce_loss, energy = self.encode_scans(batch)
        node_ll = self.node_log_prob(batch, graph, cond)
        obs_peak = batch["obs_peak"].long()
        density = self._gaussian(batch["edge_dmz"], batch["edge_mz"])
        edge = node_ll[batch["edge_node"].long()] + batch["edge_log_isotope"] + density
        signal = _sparse_lse(edge, batch["edge_obs"].long(), obs_peak.numel(), batch["edge_valid"])
        i_spec, oi = batch["i_spec"].long(), batch["obs_inst"].long()
        ninst = i_spec.numel()
        width = batch["s_pmz"][i_spec].float().clamp_min(1.)
        peak_weight = batch["p_w"].float()
        log_noise = F.logsigmoid(peak_noise)
        baseline = segment_pool((peak_weight * log_noise)[:, None], batch["p_spec"].long(), scan.numel())[:, 0]
        # Unmatched peaks retain the scan-wide noise baseline. Only matched
        # observations need a candidate-specific update to that baseline.
        fg = F.logsigmoid(-peak_noise[obs_peak]) + signal + width[oi].log()
        excess = F.softplus(fg - log_noise[obs_peak])
        weight = peak_weight[obs_peak].masked_fill(~batch["obs_valid"], 0.)
        ll = baseline[i_spec] + _sum(weight * excess, oi, ninst)
        posterior_noise = (-excess).exp()
        informative = scan[i_spec]
        mixed = torch.logaddexp(F.logsigmoid(informative) + ll, F.logsigmoid(-informative))
        spec_ll = mixed - width.log()
        valid = batch["inst_valid"]
        return {
            "spec_ll": spec_ll.masked_fill(~valid, 0.), "ce_loss": ce_loss,
            "informative_ll": (ll - width.log()).masked_fill(~valid, 0.),
            "signal_tic": _sum(weight * (1 - posterior_noise), oi, ninst).masked_fill(~valid, 0.),
            "scan_gate": scan.sigmoid(), "latent_ce": energy,
        }
