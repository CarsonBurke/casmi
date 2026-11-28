"""Formula-indexed whole-graph categorical denoising with optional analog bridges."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.generator import _ATOMIC

MASK_BOND = 4
MASK_CHARGE = 5
POSTERIOR_BITS = 8192


class BridgeCondition(NamedTuple):
    atoms: torch.Tensor
    valid: torch.Tensor
    bonds: torch.Tensor
    charges: torch.Tensor


class _PairBlock(nn.Module):
    """Atom attention coupled to a directed pair representation."""

    def __init__(self, width: int, pair_width: int, heads: int, rank: int):
        super().__init__()
        self.heads = heads
        self.atom_norm = nn.LayerNorm(width)
        self.pair_norm = nn.LayerNorm(pair_width)
        self.qkv = nn.Linear(width, 3 * width)
        self.pair_bias = nn.Linear(pair_width, heads, bias=False)
        self.atom_out = nn.Linear(width, width)
        self.atom_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                      nn.GELU(), nn.Linear(4 * width, width))
        self.atom_pair = nn.Linear(width, 2 * pair_width)
        self.tri_norm = nn.LayerNorm(pair_width)
        self.tri_input = nn.Linear(pair_width, 4 * rank)
        self.tri_out = nn.Linear(rank, pair_width)
        self.tri_gate = nn.Linear(pair_width, pair_width)
        self.pair_mlp = nn.Sequential(nn.LayerNorm(pair_width), nn.Linear(pair_width, 2 * pair_width),
                                      nn.GELU(), nn.Linear(2 * pair_width, pair_width))

    def forward(self, atom, pair, mask):
        b, n, width = atom.shape
        q, k, v = self.qkv(self.atom_norm(atom)).reshape(b, n, 3, self.heads, width // self.heads).permute(
            2, 0, 3, 1, 4,
        ).unbind()
        bias = self.pair_bias(self.pair_norm(pair)).permute(0, 3, 1, 2).to(q.dtype)
        bias = bias.masked_fill(~mask[:, None, None], -torch.inf)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        atom = atom + self.atom_out(attention.transpose(1, 2).reshape(b, n, width))
        atom = atom + self.atom_mlp(atom)

        left_atom, right_atom = self.atom_pair(atom).chunk(2, dim=-1)
        pair = pair + left_atom[:, :, None] + right_atom[:, None, :]
        normalized = self.tri_norm(pair)
        left, right, left_gate, right_gate = self.tri_input(normalized).chunk(4, dim=-1)
        valid = (mask[:, :, None] & mask[:, None, :])[..., None]
        left = (left * left_gate.sigmoid()).masked_fill(~valid, 0).permute(0, 3, 1, 2)
        right = (right * right_gate.sigmoid()).masked_fill(~valid, 0).permute(0, 3, 2, 1)
        triangle = (left @ right).permute(0, 2, 3, 1)
        triangle = triangle * mask.sum(-1).clamp_min(1).rsqrt().to(triangle.dtype)[:, None, None, None]
        pair = pair + self.tri_out(triangle) * self.tri_gate(normalized).sigmoid()
        return atom, pair + self.pair_mlp(pair)


class DiscretePairformer(nn.Module):
    """Denoise every bond and charge over the target formula's heavy-atom slots.

    Donor bridges are noisy starts and reference features. Every pair is
    predicted at every step, including pairs initially absent from all donors.
    """

    def __init__(self, *, width: int = 128, pair_width: int = 48, layers: int = 6,
                 heads: int = 4, triangle_rank: int = 16, max_atoms: int = 96, spec_dim: int = 256,
                 posterior_bits: int = POSTERIOR_BITS):
        super().__init__()
        if (min(width, pair_width, layers, heads, triangle_rank, max_atoms, spec_dim, posterior_bits) < 1
                or width % heads or posterior_bits % 4):
            raise ValueError("invalid Pairformer geometry")
        self.width, self.max_atoms = width, max_atoms
        self.pair_width = pair_width
        self.triangle_rank = triangle_rank
        self.atom = nn.Embedding(max(_ATOMIC) + 1, width, padding_idx=0)
        self.position = nn.Embedding(max_atoms, width)
        self.formula = nn.Linear(len(ELEMENTS), width)
        self.charge = nn.Embedding(MASK_CHARGE + 1, width)
        self.hydrogen = nn.Embedding(5, width)
        self.bond = nn.Embedding(MASK_BOND + 1, pair_width)
        self.anchor = nn.Embedding(MASK_BOND + 1, pair_width)
        self.time = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))

        self.peak = nn.Linear(spec_dim, width)
        self.shift = nn.Linear(4, width, bias=False)
        self.query = nn.Linear(spec_dim, width)
        self.posterior = nn.Linear(posterior_bits // 4, width)
        self.posterior_slot = nn.Parameter(torch.zeros(4, width))
        self.evidence_query = nn.Linear(width, width)
        self.evidence_kv = nn.Linear(width, 2 * width)
        self.evidence_out = nn.Linear(width, width, bias=False)
        self.donor_neighbor = nn.Linear(3 * width, width)
        self.donor_query = nn.Linear(width, width)
        self.donor_kv = nn.Linear(width, 2 * width)
        self.donor_out = nn.Linear(width, width, bias=False)

        self.blocks = nn.ModuleList(_PairBlock(width, pair_width, heads, triangle_rank) for _ in range(layers))
        self.charge_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 5))
        self.bond_out = nn.Sequential(nn.LayerNorm(pair_width), nn.Linear(pair_width, 4))
        with torch.no_grad():
            self.bond_out[-1].bias[0] = -2

    def condition(
        self, elements, formulas, *, spec: SpecAnalogState | None = None, posterior=None,
        donor_elements=None, donor_bonds=None, donor_charges=None, donor_hydrogens=None, donor_to_query=None,
        bridge_bonds=None, bridge_charges=None, spectrum_valid=None, posterior_valid=None, analog_valid=None,
    ) -> BridgeCondition:
        """Read shared peak, posterior and chemistry context once per query."""
        b, n = elements.shape
        valid = elements.ne(0)
        enabled = torch.ones(b, dtype=torch.bool, device=elements.device)
        live_spectrum = enabled if spectrum_valid is None else spectrum_valid
        live_posterior = enabled if posterior_valid is None else posterior_valid
        live_analog = enabled if analog_valid is None else analog_valid
        atom = self.atom(elements) + self.position.weight[:n] + self.formula(formulas.float().asinh())[:, None]
        contexts, context_masks = [], []
        if spec is not None:
            peak_valid = spec.peak_valid & live_spectrum[:, None]
            peak = self.peak(spec.h_peak.masked_fill(~peak_valid[..., None], 0))
            shift = self.shift(spec.peak_shift_ev.masked_fill(~peak_valid[..., None], 0))
            contexts.extend((self.query(spec.h_query.masked_fill(~live_spectrum[:, None], 0))[:, None], peak + shift))
            context_masks.extend((live_spectrum[:, None], peak_valid))
        if posterior is not None:
            probabilities = posterior.masked_fill(~live_posterior[:, None], 0).reshape(b, 4, -1)
            contexts.append(self.posterior(probabilities) + self.posterior_slot)
            context_masks.append(live_posterior[:, None].expand(-1, 4))
        if contexts:
            key, value = self.evidence_kv(torch.cat(contexts, dim=1)).chunk(2, dim=-1)
            mask = torch.cat(context_masks, dim=1)
            read = F.scaled_dot_product_attention(self.evidence_query(atom)[:, None], key[:, None], value[:, None],
                                                  attn_mask=mask[:, None, None]).squeeze(1)
            atom = atom + self.evidence_out(read)
        if donor_elements is not None:
            atom = atom + self._aligned_analogs(
                atom, elements, donor_elements, donor_bonds, donor_charges, donor_hydrogens, donor_to_query, live_analog,
            )
        if bridge_bonds is None:
            bridge_bonds = elements.new_full((b, n, n), MASK_BOND)
        if bridge_charges is None:
            bridge_charges = elements.new_full((b, n), MASK_CHARGE)
        bridge_bonds = bridge_bonds.masked_fill(~live_analog[:, None, None], MASK_BOND)
        bridge_charges = bridge_charges.masked_fill(~live_analog[:, None], MASK_CHARGE)
        bridge_bonds = bridge_bonds.masked_fill(~_pair_mask(valid), 0)
        bridge_charges = bridge_charges.masked_fill(~valid, 0)
        return BridgeCondition(atom.masked_fill(~valid[..., None], 0), valid, bridge_bonds, bridge_charges)

    def _aligned_analogs(self, query, elements, donors, bonds, charges, hydrogens, assignment, enabled):
        b, count, width = donors.shape
        donor_valid = donors.ne(0) & enabled[:, None, None]
        x = self.atom(donors) + self.charge(charges) + self.hydrogen(hydrogens)
        x = x.masked_fill(~donor_valid[..., None], 0)
        adjacency = F.one_hot(bonds, 4)[..., 1:].permute(0, 1, 4, 2, 3).to(x.dtype)
        neighbor = (adjacency @ x[:, :, None]).transpose(2, 3).flatten(-2)
        x = x + self.donor_neighbor(neighbor)
        key, value = self.donor_kv(x.flatten(1, 2)).chunk(2, dim=-1)
        same_element = elements[..., None].eq(donors.reshape(b, count * width)[:, None])
        mask = same_element & donor_valid.reshape(b, count * width)[:, None]
        bias = torch.zeros_like(mask, dtype=key.dtype)
        if assignment is not None:
            slots = torch.arange(elements.shape[-1], device=elements.device)
            bias = bias + .5 * slots[None, :, None].eq(assignment.reshape(b, count * width)[:, None]).to(bias.dtype)
        bias = bias.masked_fill(~mask, -torch.inf)
        output = F.scaled_dot_product_attention(self.donor_query(query)[:, None], key[:, None], value[:, None],
                                                attn_mask=bias[:, None]).squeeze(1)
        return self.donor_out(output)

    def forward(self, noisy_bonds, noisy_charges, time, condition: BridgeCondition):
        t = time.float()
        encoded_time = self.time(torch.stack((t, t.square(), (math.pi * t).sin(), (math.pi * t).cos()), dim=-1))
        atom = condition.atoms + self.charge(noisy_charges) + encoded_time[:, None]
        pair = self.bond(noisy_bonds) + self.anchor(condition.bonds)
        for block in self.blocks:
            atom, pair = block(atom, pair, condition.valid)
        charge = self.charge_out(atom)
        edge = self.bond_out(pair)
        edge = (edge + edge.transpose(1, 2)) * .5
        # Separate occupancy from order while emitting a single four-class logit vector.
        presence = edge[..., :1]
        order = edge[..., 1:].float().log_softmax(-1).to(edge.dtype)
        return charge, torch.cat((torch.zeros_like(presence), presence + order), dim=-1)

    def objective(self, target_bonds, target_charges, condition: BridgeCondition):
        """Fit clean-graph predictions over intermediate categorical bridge states."""
        b, n = target_charges.shape
        device = target_bonds.device
        stage = torch.randint(0, 3, (b,), device=device)
        time = stage.float() / 3
        # Stage corruption also presents fallible commits, so the field learns
        # to revise its own predictions rather than copy all observed edges.
        reveal = _symmetric(torch.rand((b, n, n), device=device)) < time[:, None, None]
        corrupt = _symmetric(torch.rand((b, n, n), device=device)) < .10
        legal = _pair_mask(condition.valid)
        bonded = target_bonds.ne(0)
        fraction = (bonded & legal).sum((1, 2)) / legal.sum((1, 2)).clamp_min(1)
        added = _symmetric(torch.rand((b, n, n), device=device)) < fraction[:, None, None]
        mistakes = torch.where(bonded, 0, added.long())
        known_bonds = torch.where(corrupt, mistakes, target_bonds)
        noisy_bonds = torch.where(reveal & legal, known_bonds, condition.bonds)
        seen_charge = (torch.rand((b, n), device=device) < time[:, None]) & condition.valid
        noisy_charge = torch.where(seen_charge, target_charges, condition.charges)
        charges, edges = self(noisy_bonds, noisy_charge, time, condition)
        upper = torch.ones_like(legal[0]).triu(1)
        pairs = legal & upper
        occupancy = torch.logsumexp(edges[..., 1:].float(), dim=-1)
        presence = F.binary_cross_entropy_with_logits(occupancy, bonded.float(), reduction="none")
        orders = F.cross_entropy(edges[..., 1:].float().permute(0, 3, 1, 2),
                                 (target_bonds - 1).clamp_min(0), reduction="none")
        charge_loss = F.cross_entropy(charges.float().transpose(1, 2), target_charges, reduction="none")
        degree = occupancy.sigmoid().masked_fill(~legal, 0).sum(-1)
        degree_loss = F.smooth_l1_loss(degree, (bonded & legal).sum(-1).float(), reduction="none")
        real_bonds = bonded & pairs
        return ((presence * pairs).sum() / pairs.sum().clamp_min(1)
                + (orders * real_bonds).sum() / real_bonds.sum().clamp_min(1)
                + ((charge_loss + .10 * degree_loss) * condition.valid).sum() / condition.valid.sum().clamp_min(1))

    @torch.no_grad()
    def sample(self, condition: BridgeCondition, *, draws: int = 16, steps: int = 3,
               generator: torch.Generator | None = None):
        """Return final raw logits over paired draws after at most four evaluations."""
        if draws < 1 or not 2 <= steps <= 4:
            raise ValueError("sample requires positive draws and two to four denoising steps")
        b, n = condition.valid.shape
        repeated = BridgeCondition(*(part.repeat_interleave(draws, dim=0) for part in condition))
        device = condition.valid.device
        count = b * draws
        valid_pairs = _pair_mask(repeated.valid)
        bond_priority = _symmetric(torch.rand((count, n, n), device=device, generator=generator))
        charge_priority = torch.rand((count, n), device=device, generator=generator)
        bonds, charges = repeated.bonds, repeated.charges
        for s in range(steps):
            time = torch.full((count,), s / steps, device=device)
            charge_logits, bond_logits = self(bonds, charges, time, repeated)
            if s + 1 < steps:
                bond_sample = (bond_logits.float() + _symmetric(_gumbel(bond_logits, generator))).argmax(-1)
                charge_sample = (charge_logits.float() + _gumbel(charge_logits, generator)).argmax(-1)
                threshold = (s + 1) / steps
                bonds = torch.where(valid_pairs & (bond_priority < threshold), bond_sample, repeated.bonds)
                charges = torch.where(repeated.valid & (charge_priority < threshold), charge_sample, repeated.charges)
        return charge_logits.reshape(b, draws, n, 5), bond_logits.reshape(b, draws, n, n, 4)


def _pair_mask(valid):
    n = valid.shape[-1]
    diagonal = torch.eye(n, device=valid.device, dtype=torch.bool)
    return valid[:, :, None] & valid[:, None, :] & ~diagonal


def _symmetric(values):
    # Bond axes always follow the batch axis, with optional class channels.
    n = values.shape[1]
    upper = torch.ones((n, n), device=values.device, dtype=torch.bool).triu().unsqueeze(0)
    if values.ndim == 4:
        upper = upper.unsqueeze(-1)
    return torch.where(upper, values, values.transpose(1, 2))


def _gumbel(logits, generator):
    uniform = torch.rand(logits.shape, device=logits.device, generator=generator).clamp_min_(1e-7)
    return -(-uniform.log()).log()
