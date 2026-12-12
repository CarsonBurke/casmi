"""Candidate-only subgraph emissions and spectrum likelihood."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.forward.data import MATCH_ABS, MATCH_PPM, MAX_SPD, N_BOND_CODES
from casmi.forward.model import ATOM_VOCAB
from casmi.neuralms.data import FAMILIES
from casmi.neuralms.isotopes import IsotopeEnvelope
from casmi.transformer import TransformerBlock

H = ELEMENT_INDEX["H"]
N_ELEMENTS = len(ELEMENT_MASSES)


class GraphState(NamedTuple):
    atoms: torch.Tensor
    mask: torch.Tensor
    elements: torch.Tensor

    def take(self, index):
        return GraphState(self.atoms[index], self.mask[index], self.elements[index])


class Ions(NamedTuple):
    mz: torch.Tensor
    share: torch.Tensor
    valid: torch.Tensor
    isotope: torch.Tensor
    soft_mz: torch.Tensor
    curve: torch.Tensor
    noise_logit: torch.Tensor
    abs_charge: torch.Tensor

    def take(self, index):
        return Ions(*(value[index] for value in self))


def exact_counts(soft: torch.Tensor, precursor: torch.Tensor) -> torch.Tensor:
    rounded = torch.minimum(soft.round().clamp_min(0), precursor)
    return rounded + (soft - soft.detach())


def breakdown_distribution(curve, noise_logit, valid, energy):
    """Softmax over fragment slots and background at each requested energy."""
    a, rise, fall, onset, offset = curve.unbind(-1)
    e = energy[:, :, None]
    logits = a[:, None] + rise[:, None] * F.softplus((e - onset[:, None]) / 10)
    logits = logits - fall[:, None] * F.softplus((e - offset[:, None]) / 10)
    logits = logits.masked_fill(~valid[:, None], -torch.inf)
    return torch.cat((logits, noise_logit[:, None, None].expand(-1, e.shape[1], 1)), -1).softmax(-1)


def scan_likelihood(peak_p, weight, known, latent_count):
    """Mix known-CE ion probabilities, or marginalize a common scan-level latent CE."""
    n = known.sum(-1, keepdim=True).clamp_min(1)
    mixed = (peak_p[:, :-latent_count] * known[:, :, None]).sum(1) / n
    ramp_ll = (mixed.clamp_min(1e-25).log() * weight).sum(-1)
    latent_ll = (peak_p[:, -latent_count:].clamp_min(1e-25).log() * weight[:, None]).sum(-1)
    return torch.where(known.any(-1), ramp_ll, latent_ll.logsumexp(-1) - math.log(latent_count))


def ion_matches(peak_mz, ion_mz):
    """Return the nearest centroid and its in-window mask, with no ion x peak array."""
    masses = ion_mz.flatten(1).contiguous()
    right = torch.searchsorted(peak_mz.contiguous(), masses, out_int32=True)
    left = (right - 1).clamp_min(0)
    right = right.clamp_max(peak_mz.shape[1] - 1)
    lo = peak_mz.gather(1, left.long())
    hi = peak_mz.gather(1, right.long())
    use_left = (masses - lo).abs() <= (hi - masses).abs()
    which = torch.where(use_left, left, right).long()
    nearest = torch.where(use_left, lo, hi)
    tolerance = (nearest * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
    match = torch.isfinite(nearest) & ((nearest - masses).abs() <= tolerance)
    return which, match


class NeuralMS(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, slots=96):
        super().__init__()
        self.d, self.slots = d, slots
        self.atom_emb = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.spd_bias = nn.Parameter(torch.zeros(MAX_SPD + 2, heads))
        self.bond_bias = nn.Parameter(torch.zeros(5, heads))
        self.layers = nn.ModuleList(TransformerBlock(d, heads, 4) for _ in range(layers))
        self.atom_norm = nn.LayerNorm(d)
        self.condition = nn.Embedding(2 * len(FAMILIES), d)
        self.queries = nn.Parameter(torch.randn(slots, d) * 0.2)
        self.query_norm = nn.LayerNorm(d)
        self.atom_keys = nn.Linear(d, d, bias=False)
        self.atom_values = nn.Linear(d, d, bias=False)
        self.cross = nn.Linear(d, d, bias=False)
        self.slot_norm = nn.LayerNorm(d)
        self.membership = nn.Linear(d, d, bias=False)
        self.member_bias = nn.Linear(d, 1)
        self.curve = nn.Linear(d, 5)
        self.variant = nn.Linear(d, 9)
        self.noise_logit = nn.Parameter(torch.tensor(0.))
        self.log_temp = nn.Parameter(torch.tensor(0.))
        self.isotopes = IsotopeEnvelope()
        self.register_buffer("masses", torch.tensor(ELEMENT_MASSES, dtype=torch.float32), persistent=False)
        self.register_buffer("h", F.one_hot(torch.tensor(H), N_ELEMENTS), persistent=False)
        self.register_buffer("shifts", torch.arange(-3, 4), persistent=False)
        self.register_buffer("latent_ce", torch.tensor([15., 30., 45., 65.]), persistent=False)
        fractions = torch.linspace(.025, .99, slots)
        self.register_buffer("initial_membership", fractions.logit(), persistent=False)
        nn.init.zeros_(self.member_bias.bias)
        nn.init.normal_(self.member_bias.weight, std=.01 / math.sqrt(d))

    def encode(self, atoms, pair_code, atom_mask):
        x = sum(emb(atoms[..., i].long()) for i, emb in enumerate(self.atom_emb))
        spd = pair_code // N_BOND_CODES
        bond = pair_code % N_BOND_CODES
        # Factored one-hot matmul avoids hot atomic embedding backward.
        categories = torch.arange(MAX_SPD + 2 + 5, device=atoms.device)[:, None, None]
        onehot = ((spd[:, None] == categories) | (bond[:, None] + MAX_SPD + 2 == categories))
        table = torch.cat((self.spd_bias, self.bond_bias), 0)
        bias = (table.T @ onehot.to(x.dtype).flatten(2)).reshape(-1, table.shape[-1], atoms.shape[1], atoms.shape[1])
        bias = bias.masked_fill(~atom_mask[:, None, None, :], -torch.inf)
        for layer in self.layers:
            x = layer(x, bias)
        e = F.one_hot(atoms[..., 0].long(), N_ELEMENTS) + atoms[..., 2, None] * self.h
        return GraphState(self.atom_norm(x), atom_mask, e * atom_mask[..., None])

    def subgraphs(self, graph, adduct, charge):
        cond = self.condition(adduct.long() + (charge < 0).long() * len(FAMILIES))
        query = self.query_norm(self.queries[None] + cond[:, None])
        keys = self.atom_keys(graph.atoms)
        attention = ((query @ keys.transpose(-2, -1)) * self.d**-.5).masked_fill(~graph.mask[:, None], -torch.inf)
        slots = self.slot_norm(query + self.cross(attention.softmax(-1) @ self.atom_values(graph.atoms)))
        logits = (self.membership(slots) @ keys.transpose(-2, -1)).float() * self.d**-.5
        logits = logits + self.member_bias(slots).float() + self.initial_membership[None, :, None]
        return slots, logits.sigmoid() * graph.mask[:, None]

    def emit(self, graph, adduct, charge, carrier):
        slots, membership = self.subgraphs(graph, adduct, charge)
        # Keep rounding and mass arithmetic outside BF16 autocast.
        with torch.autocast(graph.atoms.device.type, enabled=False):
            soft = membership.float() @ graph.elements.float()
            precursor = graph.elements.sum(1)[:, None]
            hard = exact_counts(soft, precursor)
        abs_charge = charge.abs().float()
        nominal = charge[:, None] * self.h
        carrier_pair = torch.stack((nominal, carrier), 1)
        counts = hard[:, :, None, None] + carrier_pair[:, None, :, None] + self.shifts[:, None] * self.h
        valid = (counts >= 0).all(-1) & (hard[..., 0] + hard[..., 2:].sum(-1) > 0)[:, :, None, None]
        distinct = (nominal != carrier).any(-1)
        valid = valid & torch.stack((torch.ones_like(distinct), distinct), -1)[:, None, :, None]
        variant = self.variant(slots).float()
        variant_logit = (variant[..., 7:, None] + variant[..., None, :7]).masked_fill(~valid, -1e9)
        share = variant_logit.flatten(2).softmax(-1).view_as(variant_logit) * valid
        mz = ((counts * self.masses).sum(-1) - charge[:, None, None, None] * ELECTRON) / abs_charge[:, None, None, None]
        iso = self.isotopes(hard[:, :, None] + carrier_pair[:, None])
        h_mean = (variant[..., :7].softmax(-1) * self.shifts).sum(-1)
        soft_mz = ((soft[:, :, None] + carrier_pair[:, None]) * self.masses).sum(-1)
        soft_mz = (soft_mz + (h_mean * self.masses[H])[:, :, None] - charge[:, None, None] * ELECTRON)
        soft_mz = soft_mz / abs_charge[:, None, None]
        a, rise, fall, start, duration = self.curve(slots).float().unbind(-1)
        onset = 10 + 45 * start.sigmoid()
        curve = torch.stack((a, F.softplus(rise), F.softplus(fall), onset, onset + F.softplus(duration) * 15), -1)
        return Ions(mz, share, valid, iso, soft_mz, curve, self.noise_logit.expand_as(abs_charge), abs_charge)

    def forward(self, atoms, pair_code, atom_mask, adduct, charge, carrier):
        return self.emit(self.encode(atoms, pair_code, atom_mask), adduct, charge, carrier)

    def peak_probabilities(self, ions, mz, ce, noise):
        known = torch.isfinite(ce)
        energy = torch.cat((torch.where(known, ce, 0.), self.latent_ce.expand(len(ce), -1)), -1)
        prob = breakdown_distribution(ions.curve, ions.noise_logit, ions.valid.flatten(2).any(-1), energy)
        slot_p, noise_p = prob[..., :-1], prob[..., -1]
        stick_mz = ions.mz[..., None] + self.isotopes.shift / ions.abs_charge[:, None, None, None, None]
        index, hit = ion_matches(mz, stick_mz)
        shares = (ions.share[..., None] * ions.isotope.unsqueeze(-2)).flatten(2)
        slot_peaks = shares.new_zeros((mz.shape[0], shares.shape[1], mz.shape[1]))
        slot_peaks = slot_peaks.scatter_add(2, index.view_as(shares), shares * hit.view_as(shares))
        with torch.autocast(mz.device.type, enabled=False):
            peak_p = slot_p @ slot_peaks
        return peak_p + noise_p[..., None] * noise[:, None], known

    def score(self, ions, mz, weight, ce, noise):
        peak_p, known = self.peak_probabilities(ions, mz, ce, noise)
        return scan_likelihood(peak_p, weight, known, len(self.latent_ce))


def alignment_loss(ions, mz, weight):
    """Bidirectional mass supervision with narrow and broad Gaussian scales."""
    delta = ions.soft_mz.flatten(1)[..., None] - torch.where(weight > 0, mz, 1e4)[:, None]
    square = delta.square()
    # The second carrier is redundant for ordinary (de)protonation.
    carriers = (ions.soft_mz[..., :1] != ions.soft_mz[..., 1:]).any(-1)
    feasible = torch.stack((torch.ones_like(carriers), carriers), -1).flatten(1)
    toward_peaks = square.min(-1).values
    toward_ions = square.masked_fill(~feasible[..., None], torch.inf).min(-2).values

    def kernel(squared_error):
        narrow, broad = -squared_error / (2 * 1.5**2), -squared_error / (2 * 15.**2)
        return -torch.logaddexp(narrow, broad - 2.)

    coverage = (kernel(toward_ions) * weight).sum(-1)
    precision = (kernel(toward_peaks) * feasible).sum(-1) / feasible.sum(-1)
    return coverage + .25 * precision
