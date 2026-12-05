"""Formula-indexed whole-graph categorical denoising with optional analog bridges."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.specworld.bond_frontier import (
    _H_MASS,
    _MASS_BY_Z,
    CERTIFIED_VALENCE_DICT,
    CERTIFIED_VALENCE_TABLE,
    BondFrontierState,
    advance_frontier_batch,
    compute_component_masses_batch,
    formula_to_heavy_inventory,
    formula_vector_to_heavy_inventory,
    kekulize_drawn_bonds,
)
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


# ---------------------------------------------------------------------------
# Whole, Formula-Conserving Graph Completion Decoder (6-Block Width-192 Pair Model)
# ---------------------------------------------------------------------------

N_ADDUCT_CLASSES = 12
DIAGNOSTIC_NEUTRAL_LOSSES: tuple[float, ...] = (
    15.023475,   # CH3
    17.026549,   # NH3
    18.010565,   # H2O
    27.994915,   # CO
    30.010565,   # CH2O
    32.026215,   # CH3OH
    42.010565,   # C2H2O (ketene/acetyl)
    43.989829,   # CO2
    46.005479,   # HCOOH
    60.021129,   # C2H4O2 (acetic acid)
    79.956815,   # SO3
    79.966331,   # HPO3
    97.976895,   # H3PO4
    132.042259,  # C5H8O4 (pentose)
    146.057909,  # C6H10O4 (deoxyhexose / rhamnose)
    162.052823,  # C6H10O5 (hexose)
    176.032088,  # C6H8O6 (glucuronide)
    203.079373,  # C8H13NO5 (HexNAc)
)

ADDUCT_TO_ID: dict[str, int] = {
    "[M+H]+": 0,
    "[M-H]-": 1,
    "[M+Na]+": 2,
    "[M+NH4]+": 3,
    "[M-H2O+H]+": 4,
    "[M+H-H2O]+": 4,
    "[M+CH2O2-H]-": 5,
    "[M+FA-H]-": 5,
    "[M+Cl]-": 6,
    "[M+K]+": 7,
    "[M-2H2O+H]+": 8,
    "[M]+": 9,
}


def encode_adduct_id(adduct: str | None, polarity: int = 1) -> int:
    """Map an adduct string to compact bucket ID `0..11`."""
    if adduct and adduct in ADDUCT_TO_ID:
        return ADDUCT_TO_ID[adduct]
    return 10 if polarity >= 0 else 11


@dataclass(frozen=True)
class GraphCompletionConfig:
    """Architecture configuration for the 6-block width-192 `GraphCompletionDecoder`."""

    d_model: int = 192
    d_pair: int = 192
    n_layers: int = 6
    n_heads: int = 6
    triangle_rank: int = 32
    spec_layers: int = 4
    spec_heads: int = 6
    n_mass_freq: int = 24
    max_atoms: int = 96
    max_peaks: int = 128
    n_adducts: int = N_ADDUCT_CLASSES
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.d_model % self.spec_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by spec_heads ({self.spec_heads})")
        if min(self.d_model, self.d_pair, self.n_layers, self.triangle_rank, self.max_atoms) < 1:
            raise ValueError("GraphCompletionConfig dimensions must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> GraphCompletionConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class GraphCompletionOutputs(NamedTuple):
    bond_logits: torch.Tensor     # (B, N, N, 5): [none, single, double, triple, aromatic]
    attach_logits: torch.Tensor   # (B, N): next-frontier attachment site logit
    charge_logits: torch.Tensor   # (B, N, 5): formal charge (-2..+2)
    h_logits: torch.Tensor        # (B, N, 5): final implicit H count (0..4)
    valence_logits: torch.Tensor  # (B, N, 7): total valence (0..6)


class _SinusoidalMass(nn.Module):
    """Multi-scale sinusoidal mass encoder spanning 0.02 Da (mass defect) to 1000 Da."""

    def __init__(self, n_freq: int = 24, min_period: float = 0.02, max_period: float = 1000.0) -> None:
        super().__init__()
        freqs = torch.exp(
            torch.linspace(math.log(2.0 * math.pi / max_period), math.log(2.0 * math.pi / min_period), n_freq)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Never downcast mass-defect frequencies to fp16/bf16 (preserves 0.02 Da phase precision!)
        orig = self.freqs
        out = super()._apply(fn, recurse=recurse)
        self.freqs = orig.to(device=self.freqs.device, dtype=torch.float32)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.unsqueeze(-1).float() * self.freqs
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1).to(x.dtype)


class _PeakBlock(nn.Module):
    """Pre-Norm FP16/BF16-safe self-attention block for multi-scan MS/MS peak bags."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Token 0 (global query token) is always valid, guaranteeing every row attends to >=1 valid key (0 NaNs in FP16)
        attn_mask = valid[:, None, None, :]
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + F.dropout(self.proj(y), p=dp, training=self.training)
        x = x + F.dropout(self.mlp(self.norm2(x)), p=dp, training=self.training)
        return x * valid[..., None].to(x.dtype)


class ScanBagEncoder(nn.Module):
    """Ragged multi-scan MS/MS encoder with precursor mass/formula/adduct/CE & neutral-loss summary."""

    def __init__(self, cfg: GraphCompletionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mz_enc = _SinusoidalMass(cfg.n_mass_freq)
        self.nl_enc = _SinusoidalMass(cfg.n_mass_freq)
        self.mass_enc = _SinusoidalMass(cfg.n_mass_freq)
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 16)
        self.pol_emb = nn.Embedding(3, 8, padding_idx=0)
        self.register_buffer(
            "diag_nl",
            torch.tensor(DIAGNOSTIC_NEUTRAL_LOSSES, dtype=torch.float32),
            persistent=False,
        )
        # Peak input: mz_sin(2F) + nl_sin(2F) + 7 scalars (log_i, sqrt_i, i, mz/pmz, is_prec, ce, has_ce) + adduct(16) + pol(8)
        peak_in = 4 * cfg.n_mass_freq + 7 + 16 + 8
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        # Global query token: mass_sin(2F) + formula_asinh(16) + formula_frac(16) + 8 global scalars + diagnostic NL summary
        query_in = 2 * cfg.n_mass_freq + 2 * len(ELEMENTS) + 8 + len(DIAGNOSTIC_NEUTRAL_LOSSES)
        self.query_proj = nn.Sequential(
            nn.Linear(query_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_PeakBlock(cfg.d_model, cfg.spec_heads, cfg.dropout) for _ in range(cfg.spec_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact float32 diagnostic neutral-loss masses (0.08 Da window) across fp16/bf16 casts
        orig = self.diag_nl
        out = super()._apply(fn, recurse=recurse)
        self.diag_nl = orig.to(device=self.diag_nl.device, dtype=torch.float32)
        return out

    def forward(
        self,
        peak_mz: torch.Tensor,         # (B, P) float32/fp16/bf16
        peak_nl: torch.Tensor,         # (B, P)
        peak_int: torch.Tensor,        # (B, P)
        peak_adduct: torch.Tensor,     # (B, P) int64
        peak_ce: torch.Tensor,         # (B, P) float normalized (ce / 100)
        peak_has_ce: torch.Tensor,     # (B, P) float 0/1
        peak_pol: torch.Tensor,        # (B, P) int64 (0=pad, 1=pos, 2=neg)
        peak_mask: torch.Tensor,       # (B, P) bool
        precursor_mass: torch.Tensor,  # (B,) float
        formula_vec: torch.Tensor,     # (B, 16) int/float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.query_proj[0].weight.dtype
        b = peak_mz.shape[0]
        pm = precursor_mass.float().clamp(min=0.0)
        pm_denom = pm.clamp(min=50.0).unsqueeze(-1)
        p_int_c = peak_int.float().clamp(0.0, 1.0)
        p_mz_c = peak_mz.float().clamp(0.0, 2500.0)
        p_nl_c = peak_nl.float().clamp(-2.0, 2500.0)
        is_prec = (p_nl_c.abs() <= 1.5).float()

        p_scalars = torch.stack(
            (
                torch.log1p(100.0 * p_int_c) / 4.615,
                torch.sqrt(p_int_c + 1e-6),
                p_int_c,
                (p_mz_c / pm_denom).clamp(0.0, 2.0),
                is_prec,
                peak_ce.float().clamp(0.0, 2.0),
                peak_has_ce.float().clamp(0.0, 1.0),
            ),
            dim=-1,
        )
        p_feat = torch.cat(
            (
                self.mz_enc(p_mz_c),
                self.nl_enc(p_nl_c),
                p_scalars,
                self.adduct_emb(peak_adduct.clamp(0, self.cfg.n_adducts - 1)).float(),
                self.pol_emb(peak_pol.clamp(0, 2)).float(),
            ),
            dim=-1,
        ).to(dtype)
        peak_tok = self.peak_proj(p_feat) * peak_mask[..., None].to(dtype)

        # Diagnostic NP neutral-loss summary in float32 (zero overflow in FP16)
        if peak_mz.shape[1] > 0:
            nl_diff = (p_nl_c.unsqueeze(-1) - self.diag_nl[None, None, :]) / 0.08
            nl_match = torch.exp(-(nl_diff * nl_diff).clamp(max=40.0)) * p_int_c.unsqueeze(-1)
            nl_match = nl_match * peak_mask[..., None].float()
            nl_summary = nl_match.amax(dim=1)  # (B, K_nl)
        else:
            nl_summary = torch.zeros((b, len(DIAGNOSTIC_NEUTRAL_LOSSES)), dtype=torch.float32, device=peak_mz.device)

        fv = formula_vec.float().clamp(min=0.0)
        fv_sum = fv.sum(dim=-1, keepdim=True).clamp(min=1.0)
        fv_frac = fv / fv_sum
        # Formula chemistry summary: heavy count, DBE, H/C, O/C, N/C, has_pos, has_neg, log_n_peaks
        c_cnt = fv[:, 0]
        h_cnt = fv[:, 1]
        n_cnt = fv[:, 2]
        o_cnt = fv[:, 3]
        p_cnt = fv[:, 4]
        hal_cnt = fv[:, 6] + fv[:, 7] + fv[:, 8] + fv[:, 9]
        heavy = (fv.sum(dim=-1) - h_cnt).clamp(min=1.0)
        dbe = (c_cnt - 0.5 * h_cnt + 0.5 * (n_cnt + p_cnt) - 0.5 * hal_cnt + 1.0).clamp(-5.0, 60.0)
        has_pos = ((peak_pol == 1) & peak_mask).any(dim=-1).float()
        has_neg = ((peak_pol == 2) & peak_mask).any(dim=-1).float()
        n_valid = peak_mask.sum(dim=-1).float()

        q_scalars = torch.stack(
            (
                (pm / 500.0).clamp(0.0, 4.0),
                heavy / 50.0,
                dbe / 20.0,
                (h_cnt / c_cnt.clamp(min=1.0)).clamp(0.0, 4.0),
                (o_cnt / c_cnt.clamp(min=1.0)).clamp(0.0, 4.0),
                has_pos,
                has_neg,
                torch.log1p(n_valid) / 5.0,
            ),
            dim=-1,
        )
        q_feat = torch.cat(
            (self.mass_enc(pm), fv.asinh(), fv_frac, q_scalars, nl_summary),
            dim=-1,
        ).to(dtype)
        q_tok = self.query_proj(q_feat).unsqueeze(1)  # (B, 1, D)

        x = torch.cat((q_tok, peak_tok), dim=1)
        valid = torch.cat((torch.ones((b, 1), dtype=torch.bool, device=peak_mask.device), peak_mask), dim=1)
        for blk in self.blocks:
            x = blk(x, valid)
        x = self.out_norm(x)
        h_query = x[:, 0]
        h_peak = x[:, 1:] * peak_mask[..., None].to(x.dtype)
        return h_query, h_peak


class SoftFragmentCrossAttention(nn.Module):
    """Bidirectional atom <-> MS2 peak cross-attention with exact partial-component mass matching
    and soft co-fragmentation outer-product pair evidence `R^T diag(w) R -> (B, N, N, d_pair)`.
    """

    def __init__(self, d_model: int, d_pair: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.atom_norm = nn.LayerNorm(d_model)
        self.peak_norm = nn.LayerNorm(d_model)
        self.atom_q = nn.Linear(d_model, d_model, bias=False)
        self.peak_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.atom_out = nn.Linear(d_model, d_model, bias=False)

        self.resp_peak_q = nn.Linear(d_model, d_model, bias=False)
        self.resp_atom_k = nn.Linear(d_model, d_model, bias=False)
        self.mass_bias = nn.Linear(6, n_heads, bias=False)
        self.cofrag_proj = nn.Linear(n_heads, d_pair, bias=False)

    def forward(
        self,
        atom: torch.Tensor,        # (B, N, D)
        atom_mask: torch.Tensor,   # (B, N) bool
        comp_mass: torch.Tensor,   # (B, N) float32 partial component monoisotopic mass
        h_peak: torch.Tensor,      # (B, P, D)
        peak_mz: torch.Tensor,     # (B, P)
        peak_nl: torch.Tensor,     # (B, P)
        peak_int: torch.Tensor,    # (B, P)
        peak_mask: torch.Tensor,   # (B, P) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = atom.shape
        p = h_peak.shape[1]
        dtype = atom.dtype
        if p == 0:
            return atom, atom.new_zeros((b, n, n, self.cofrag_proj.out_features))

        # Multi-scale exact mass match between current connected-component mass and observed MS2 ions / neutral losses
        cm = comp_mass.float().unsqueeze(-1)               # (B, N, 1)
        ion_m = (peak_mz.float() - 1.007276).unsqueeze(1)  # (B, 1, P)
        nl_m = peak_nl.float().unsqueeze(1)                # (B, 1, P)
        d_ion = (cm - ion_m).abs()
        d_nl = (cm - nl_m).abs()
        mm = torch.stack(
            (
                torch.exp(-((d_ion / 0.05) ** 2).clamp(max=40.0)),
                torch.exp(-((d_ion / 0.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_ion / 2.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 0.05) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 0.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 2.50) ** 2).clamp(max=40.0)),
            ),
            dim=-1,
        )  # (B, N, P, 6) float32
        # (B, H, N, P) float32 mass-match attention bias
        m_bias = self.mass_bias(mm.to(dtype)).permute(0, 3, 1, 2).float()

        a_norm = self.atom_norm(atom)
        p_norm = self.peak_norm(h_peak)

        # Direction 1: Atom attends to MS2 peaks (computed in float32 softmax for pure FP16 zero-NaN guarantee)
        q_a = self.atom_q(a_norm).view(b, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float()
        kv_p = self.peak_kv(p_norm).view(b, p, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).float()
        k_p, v_p = kv_p[0], kv_p[1]
        scale = self.head_dim ** -0.5
        logits_ap = torch.matmul(q_a, k_p.transpose(-1, -2)) * scale + m_bias  # (B, H, N, P)
        has_peaks = peak_mask.any(dim=-1)  # (B,)
        logits_ap = logits_ap.masked_fill(~peak_mask[:, None, None, :], -1e9)
        attn_ap = torch.softmax(logits_ap, dim=-1)
        attn_ap = attn_ap * (peak_mask[:, None, None, :] & has_peaks[:, None, None, None]).float()
        read_a = torch.matmul(attn_ap, v_p).permute(0, 2, 1, 3).contiguous().view(b, n, d).to(dtype)
        atom_out = atom + self.atom_out(read_a) * atom_mask[..., None].to(dtype)

        # Direction 2: Soft fragment responsibilities R (B, H, P, N) -> co-fragmentation pair potential R^T diag(w) R
        q_p = self.resp_peak_q(p_norm).view(b, p, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float()
        k_a = self.resp_atom_k(a_norm).view(b, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float()
        logits_pa = torch.matmul(q_p, k_a.transpose(-1, -2)) * scale + m_bias.transpose(-1, -2)  # (B, H, P, N)
        has_atoms = atom_mask.any(dim=-1)
        logits_pa = logits_pa.masked_fill(~atom_mask[:, None, None, :], -1e9)
        resp = torch.softmax(logits_pa, dim=-1)
        resp = resp * (atom_mask[:, None, None, :] & peak_mask[:, None, :, None] & has_atoms[:, None, None, None]).float()

        w_p = torch.sqrt(peak_int.float().clamp(0.0, 1.0) + 1e-6) * peak_mask.float()  # (B, P)
        w_sum = w_p.sum(dim=-1).clamp(min=1e-3)  # (B,)
        w_sqrt = torch.sqrt(w_p / w_sum[:, None])[:, None, :, None]  # (B, 1, P, 1)
        r_weighted = resp * w_sqrt  # (B, H, P, N)
        # Symmetric co-fragmentation Gram matrix: (B, H, N, N) -> (B, N, N, H)
        co_frag = torch.matmul(r_weighted.transpose(-1, -2), r_weighted).permute(0, 2, 3, 1)
        pair_ev = self.cofrag_proj(co_frag.to(dtype))
        pair_valid = _pair_mask(atom_mask)
        pair_ev = pair_ev * pair_valid[..., None].to(dtype)
        return atom_out, pair_ev


class _GraphCompletionPairBlock(nn.Module):
    """FP16/BF16-safe pair-aware transformer + low-rank gated triangle-lite block (`d_model=192`, `d_pair=192`)."""

    def __init__(self, d_model: int, d_pair: int, n_heads: int, tri_rank: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.atom_norm = nn.LayerNorm(d_model)
        self.pair_bias_norm = nn.LayerNorm(d_pair)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.pair_bias = nn.Linear(d_pair, n_heads, bias=False)
        self.atom_out = nn.Linear(d_model, d_model, bias=False)
        self.atom_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

        self.atom_to_pair = nn.Linear(d_model, 2 * d_pair, bias=False)
        self.tri_norm = nn.LayerNorm(d_pair)
        self.tri_in = nn.Linear(d_pair, 4 * tri_rank, bias=False)
        self.tri_out = nn.Linear(tri_rank, d_pair, bias=False)
        self.tri_gate = nn.Linear(d_pair, d_pair)
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, 2 * d_pair),
            nn.GELU(),
            nn.Linear(2 * d_pair, d_pair),
        )

    def forward(
        self,
        atom: torch.Tensor,       # (B, N, D)
        pair: torch.Tensor,       # (B, N, N, D_p)
        atom_mask: torch.Tensor,  # (B, N) bool
        pair_valid: torch.Tensor, # (B, N, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = atom.shape
        dtype = atom.dtype
        dp = self.dropout if self.training else 0.0

        # 1. Pair-biased atom self-attention (keep self-diagonal open on pad rows so SDPA never sees all -inf in FP16)
        qkv = self.qkv(self.atom_norm(atom)).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.pair_bias(self.pair_bias_norm(pair)).permute(0, 3, 1, 2).to(q.dtype)
        diag = torch.eye(n, device=atom.device, dtype=torch.bool)[None, None, :, :]
        key_ok = atom_mask[:, None, None, :] | diag
        bias = bias.masked_fill(~key_ok, -1e4 if dtype == torch.float16 else -1e9)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dp)
        atom = atom + F.dropout(self.atom_out(attn.transpose(1, 2).contiguous().view(b, n, d)), p=dp, training=self.training)
        atom = atom + F.dropout(self.atom_mlp(atom), p=dp, training=self.training)
        atom = atom * atom_mask[..., None].to(dtype)

        # 2. Outer sum atom -> pair update + pre-scaled low-rank gated triangle update (FP16 overflow-safe)
        la, ra = self.atom_to_pair(atom).chunk(2, dim=-1)
        pair = pair + (la[:, :, None, :] + ra[:, None, :, :]) * pair_valid[..., None].to(dtype)

        p_norm = self.tri_norm(pair)
        left, right, l_gate, r_gate = self.tri_in(p_norm).chunk(4, dim=-1)
        inv_sqrt_n = atom_mask.sum(-1).float().clamp(min=1.0).rsqrt().to(dtype)[:, None, None, None]
        v_mask = pair_valid[..., None]
        # Pre-scale both factors by N^-0.25 (product = N^-0.5) so FP16 matmul never overflows!
        inv_q = torch.sqrt(inv_sqrt_n)
        left_p = (left * l_gate.sigmoid() * inv_q).masked_fill(~v_mask, 0).permute(0, 3, 1, 2)
        right_p = (right * r_gate.sigmoid() * inv_q).masked_fill(~v_mask, 0).permute(0, 3, 2, 1)
        tri = torch.matmul(left_p, right_p).permute(0, 2, 3, 1)
        pair = pair + F.dropout(self.tri_out(tri) * self.tri_gate(p_norm).sigmoid(), p=dp, training=self.training)
        pair = pair + F.dropout(self.pair_mlp(pair), p=dp, training=self.training)
        pair = pair * pair_valid[..., None].to(dtype)
        return atom, pair


class GraphCompletionDecoder(nn.Module):
    """6-Block Width-192 Formula-Conserving Whole-Graph Completion Decoder.

    Reads multi-scan MS/MS spectra + soft fragment responsibilities + exact heavy-atom inventory
    + optional partial donor subgraph (`N x N x 192` pair state, zero-initialized for unrevealed
    pairs in empty-start mode) and predicts next-frontier bond orders (`0, 1, 2, 3, aromatic`),
    attachment sites, formal charges, implicit H counts, and total valences.
    """

    def __init__(self, cfg: GraphCompletionConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else GraphCompletionConfig()
        c = self.cfg
        self.spec_enc = ScanBagEncoder(c)
        self.frag_attn = SoftFragmentCrossAttention(c.d_model, c.d_pair, c.n_heads)

        # Heavy-atom node embeddings
        self.atom_emb = nn.Embedding(max(_ATOMIC) + 1, c.d_model, padding_idx=0)
        self.slot_emb = nn.Embedding(c.max_atoms, c.d_model)
        self.deg_emb = nn.Embedding(8, c.d_model)
        self.rem_emb = nn.Embedding(8, c.d_model)
        self.charge_in_emb = nn.Embedding(MASK_CHARGE + 1, c.d_model)
        self.donor_atom_emb = nn.Embedding(2, c.d_model)
        self.frontier_emb = nn.Embedding(2, c.d_model)
        self.global_cond = nn.Linear(c.d_model + 4, c.d_model)

        # Pair state embeddings (padding_idx=0 => strictly zero-initialized for unrevealed pairs in empty-start mode!)
        self.pair_bond_emb = nn.Embedding(6, c.d_pair, padding_idx=0)
        self.pair_donor_emb = nn.Embedding(3, c.d_pair, padding_idx=0)

        self.blocks = nn.ModuleList(
            [
                _GraphCompletionPairBlock(c.d_model, c.d_pair, c.n_heads, c.triangle_rank, c.dropout)
                for _ in range(c.n_layers)
            ]
        )

        # Output prediction heads
        self.bond_head = nn.Sequential(nn.LayerNorm(c.d_pair), nn.Linear(c.d_pair, 5))
        with torch.no_grad():
            self.bond_head[-1].bias[0] = -2.0  # sparse-graph presence prior
        self.attach_head = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, 1))
        self.charge_head = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, 5))
        self.h_head = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, 5))
        self.valence_head = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, 7))

    def encode_spectrum(
        self,
        peak_mz: torch.Tensor,
        peak_nl: torch.Tensor,
        peak_int: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_ce: torch.Tensor,
        peak_has_ce: torch.Tensor,
        peak_pol: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mass: torch.Tensor,
        formula_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode query scan bag once (reusable across all decoding rounds and draws)."""
        return self.spec_enc(
            peak_mz,
            peak_nl,
            peak_int,
            peak_adduct,
            peak_ce,
            peak_has_ce,
            peak_pol,
            peak_mask,
            precursor_mass,
            formula_vec,
        )

    def decode_step(
        self,
        elements_z: torch.Tensor,       # (B, N) int64 atomic numbers (0=pad)
        cur_bonds: torch.Tensor,        # (B, N, N) int64 current Kekule bonds (0..3, 0=unrevealed)
        cur_charges: torch.Tensor,      # (B, N) int64 (0..4 for -2..+2, 5=MASK_CHARGE)
        cur_rem: torch.Tensor,          # (B, N) int64 remaining valence (0..6, 7=unknown)
        donor_atom_mask: torch.Tensor,  # (B, N) bool
        donor_pair_state: torch.Tensor, # (B, N, N) int64 (0=unrevealed/empty, 1=donor_bond, 2=donor_nonbond)
        comp_mass: torch.Tensor,        # (B, N) float32 current connected-component mass
        progress: torch.Tensor,         # (B, 4) float32 [e_rem_frac, comp_frac, h_per_atom, dbe_per_atom]
        h_query: torch.Tensor,          # (B, D)
        h_peak: torch.Tensor,           # (B, P, D)
        peak_mz: torch.Tensor,          # (B, P)
        peak_nl: torch.Tensor,          # (B, P)
        peak_int: torch.Tensor,         # (B, P)
        peak_mask: torch.Tensor,        # (B, P) bool
    ) -> GraphCompletionOutputs:
        """One 6-block width-192 pair-model refinement pass over the current partial graph state."""
        b, n = elements_z.shape
        dtype = h_query.dtype
        atom_mask = elements_z.ne(0)
        pair_valid = _pair_mask(atom_mask)

        cur_deg = cur_bonds.clamp(0, 3).sum(dim=-1).clamp(0, 7)
        is_frontier = ((cur_deg > 0) & (cur_rem > 0) & (cur_rem < 7) & atom_mask).long()

        # Atom state representation
        slot_ids = torch.arange(n, device=elements_z.device)
        g_ctx = self.global_cond(torch.cat((h_query, progress.to(dtype)), dim=-1))[:, None, :]
        atom = (
            self.atom_emb(elements_z.clamp(0, max(_ATOMIC)))
            + self.slot_emb(slot_ids)[None, :, :]
            + self.deg_emb(cur_deg)
            + self.rem_emb(cur_rem.clamp(0, 7))
            + self.charge_in_emb(cur_charges.clamp(0, MASK_CHARGE))
            + self.donor_atom_emb(donor_atom_mask.long())
            + self.frontier_emb(is_frontier)
            + g_ctx
        ).to(dtype)
        atom = atom * atom_mask[..., None].to(dtype)

        # Soft fragment responsibilities -> atom update + co-fragmentation pair potential
        atom, pair_cofrag = self.frag_attn(
            atom, atom_mask, comp_mass, h_peak, peak_mz, peak_nl, peak_int, peak_mask
        )

        # Pair state: strictly zero-initialized for unrevealed pairs in empty-start mode (+ co-frag evidence)
        pair = (
            self.pair_bond_emb(cur_bonds.clamp(0, 5))
            + self.pair_donor_emb(donor_pair_state.clamp(0, 2))
            + pair_cofrag
        ).to(dtype)
        pair = pair * pair_valid[..., None].to(dtype)

        for block in self.blocks:
            atom, pair = block(atom, pair, atom_mask, pair_valid)

        # Symmetric bond logits (B, N, N, 5): channels 0..3 = Kekule (none, single, double, triple), channel 4 = aromatic
        raw_bond = self.bond_head(pair)
        raw_bond = 0.5 * (raw_bond + raw_bond.transpose(1, 2))
        presence = raw_bond[..., :1]
        order = raw_bond[..., 1:4].float().log_softmax(dim=-1).to(raw_bond.dtype)
        arom = raw_bond[..., 4:5]
        bond_logits = torch.cat((torch.zeros_like(presence), presence + order, arom), dim=-1)

        attach_logits = self.attach_head(atom).squeeze(-1)
        charge_logits = self.charge_head(atom)
        h_logits = self.h_head(atom)
        valence_logits = self.valence_head(atom)
        return GraphCompletionOutputs(bond_logits, attach_logits, charge_logits, h_logits, valence_logits)

    def forward(
        self,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        cur_charges: torch.Tensor,
        cur_rem: torch.Tensor,
        donor_atom_mask: torch.Tensor,
        donor_pair_state: torch.Tensor,
        comp_mass: torch.Tensor,
        progress: torch.Tensor,
        peak_mz: torch.Tensor,
        peak_nl: torch.Tensor,
        peak_int: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_ce: torch.Tensor,
        peak_has_ce: torch.Tensor,
        peak_pol: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mass: torch.Tensor,
        formula_vec: torch.Tensor,
    ) -> GraphCompletionOutputs:
        h_query, h_peak = self.encode_spectrum(
            peak_mz,
            peak_nl,
            peak_int,
            peak_adduct,
            peak_ce,
            peak_has_ce,
            peak_pol,
            peak_mask,
            precursor_mass,
            formula_vec,
        )
        return self.decode_step(
            elements_z,
            cur_bonds,
            cur_charges,
            cur_rem,
            donor_atom_mask,
            donor_pair_state,
            comp_mass,
            progress,
            h_query,
            h_peak,
            peak_mz,
            peak_nl,
            peak_int,
            peak_mask,
        )

    def compute_loss(
        self,
        outputs: GraphCompletionOutputs,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        target_bonds: torch.Tensor,     # (B, N, N) int64 Kekule 0..3
        target_arom: torch.Tensor,      # (B, N, N) bool aromatic bonds
        target_charges: torch.Tensor,   # (B, N) int64 0..4 (-2..+2)
        target_h: torch.Tensor,         # (B, N) int64 0..4
        target_valence: torch.Tensor,   # (B, N) int64 0..6
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-task permutation-aligned completion loss emphasizing unrevealed frontier bonds."""
        atom_mask = elements_z.ne(0)
        n = atom_mask.shape[1]
        legal = _pair_mask(atom_mask)
        upper = torch.ones((n, n), device=atom_mask.device, dtype=torch.bool).triu(1)[None, :, :]
        pairs = legal & upper

        # Unrevealed / missing bond focus: weight unrevealed pairs 2x so the model focuses on completion, not copying
        unrevealed = cur_bonds.eq(0) & pairs
        pair_w = torch.where(unrevealed, 2.0, 0.5) * pairs.float()

        b_logits = outputs.bond_logits.float()
        kek_logits = b_logits[..., :4]
        arom_logit = b_logits[..., 4]

        bonded = target_bonds.ne(0)
        occupancy = torch.logsumexp(kek_logits[..., 1:4], dim=-1)
        pres_bce = F.binary_cross_entropy_with_logits(occupancy, bonded.float(), reduction="none")
        # Emphasize true missing bonds (sparse positive class)
        missing_pos = bonded & unrevealed
        pos_boost = torch.where(missing_pos, 4.0, 1.0)
        w_pres = pair_w * pos_boost
        loss_pres = (pres_bce * w_pres).sum() / w_pres.sum().clamp(min=1.0)

        order_ce = F.cross_entropy(
            kek_logits[..., 1:4].permute(0, 3, 1, 2),
            (target_bonds - 1).clamp(0, 2),
            reduction="none",
        )
        real_bonds = bonded & pairs
        w_ord = torch.where(missing_pos, 2.0, 0.5) * real_bonds.float()
        loss_order = (order_ce * w_ord).sum() / w_ord.sum().clamp(min=1.0)

        arom_bce = F.binary_cross_entropy_with_logits(arom_logit, target_arom.float(), reduction="none")
        loss_arom = (arom_bce * real_bonds.float()).sum() / real_bonds.sum().clamp(min=1.0)

        # Next-frontier attachment site BCE (atoms that still need >= 1 bond unit)
        t_deg = target_bonds.clamp(0, 3).sum(dim=-1)
        c_deg = cur_bonds.clamp(0, 3).sum(dim=-1)
        needs_bond = (t_deg > c_deg).float()
        att_bce = F.binary_cross_entropy_with_logits(outputs.attach_logits.float(), needs_bond, reduction="none")
        loss_attach = (att_bce * atom_mask.float()).sum() / atom_mask.sum().clamp(min=1.0)

        # Per-atom chemistry heads: charge, implicit H, total valence, plus soft degree consistency
        c_ce = F.cross_entropy(outputs.charge_logits.float().transpose(1, 2), target_charges.clamp(0, 4), reduction="none")
        h_ce = F.cross_entropy(outputs.h_logits.float().transpose(1, 2), target_h.clamp(0, 4), reduction="none")
        v_ce = F.cross_entropy(outputs.valence_logits.float().transpose(1, 2), target_valence.clamp(0, 6), reduction="none")
        pred_deg = occupancy.sigmoid().masked_fill(~legal, 0.0).sum(dim=-1)
        deg_l1 = F.smooth_l1_loss(pred_deg, (bonded & legal).sum(dim=-1).float(), reduction="none")

        denom_a = atom_mask.sum().clamp(min=1.0)
        loss_charge = (c_ce * atom_mask.float()).sum() / denom_a
        loss_h = (h_ce * atom_mask.float()).sum() / denom_a
        loss_val = (v_ce * atom_mask.float()).sum() / denom_a
        loss_deg = (deg_l1 * atom_mask.float()).sum() / denom_a

        total = (
            1.5 * loss_pres
            + 1.0 * loss_order
            + 0.25 * loss_arom
            + 0.50 * loss_attach
            + 0.40 * loss_charge
            + 0.50 * loss_h
            + 0.40 * loss_val
            + 0.15 * loss_deg
        )
        metrics = {
            "loss_pres": loss_pres.detach(),
            "loss_order": loss_order.detach(),
            "loss_arom": loss_arom.detach(),
            "loss_attach": loss_attach.detach(),
            "loss_charge": loss_charge.detach(),
            "loss_h": loss_h.detach(),
            "loss_val": loss_val.detach(),
        }
        return total, metrics

    @torch.inference_mode()
    def sample_complete(
        self,
        formulas: list[str],
        peak_mz: torch.Tensor,
        peak_nl: torch.Tensor,
        peak_int: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_ce: torch.Tensor,
        peak_has_ce: torch.Tensor,
        peak_pol: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mass: torch.Tensor,
        formula_vec: torch.Tensor,
        *,
        donor_subgraphs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None = None,
        draws: int = 16,
        rounds: int = 8,
        temperatures: tuple[float, ...] = (0.7, 1.0, 1.2),
        attach_weight: float = 0.15,
        lock_donor_nonbonds: bool = False,
        seed: int = 0,
        compute_metric_key: bool = True,
    ) -> list[list[tuple[str, str, str, float]]]:
        """Multi-round constrained bond-frontier sampling returning 100% formula-valid connected molecules.

        Returns per-query list of `(smiles, ik14, metric_key, log_score)` of length `draws`
        (empty strings only if the input formula itself is chemically unsupported).
        """
        device = peak_mz.device
        dtype = next(self.parameters()).dtype
        b = len(formulas)
        if b == 0 or draws < 1 or rounds < 1:
            return [[] for _ in range(b)]

        # 1. Encode query scan-bags ONCE
        h_query, h_peak = self.encode_spectrum(
            peak_mz,
            peak_nl,
            peak_int,
            peak_adduct,
            peak_ce,
            peak_has_ce,
            peak_pol,
            peak_mask,
            precursor_mass,
            formula_vec,
        )

        # 2. Initialize exact heavy-atom inventory + optional partial donor states per query
        init_states: list[BondFrontierState | None] = []
        max_n = 0
        for qi, form in enumerate(formulas):
            d_sub = donor_subgraphs[qi] if donor_subgraphs is not None else None
            st: BondFrontierState | None = None
            if d_sub is not None:
                d_atoms, d_bonds, d_charges = d_sub
                try:
                    st = BondFrontierState.from_formula(
                        form,
                        donor_atoms=d_atoms,
                        donor_bonds=d_bonds,
                        donor_charges=d_charges,
                        lock_donor_nonbonds=lock_donor_nonbonds,
                    )
                except ValueError:
                    st = None
            if st is None:
                try:
                    st = BondFrontierState.from_formula(form)
                except ValueError:
                    st = None
            if st is not None and st.n_atoms <= self.cfg.max_atoms:
                init_states.append(st)
                max_n = max(max_n, st.n_atoms)
            else:
                init_states.append(None)

        if max_n == 0:
            return [[("", "", "", -1e9)] * draws for _ in range(b)]

        total = b * draws
        rng = np.random.default_rng(seed)

        # Allocate padded batch arrays on CPU for Numba frontier stepping
        atoms_z = np.zeros((total, max_n), dtype=np.int16)
        bonds = np.zeros((total, max_n, max_n), dtype=np.int8)
        charges = np.zeros((total, max_n), dtype=np.int8)
        valences = np.zeros((total, max_n), dtype=np.int16)
        rem = np.zeros((total, max_n), dtype=np.int16)
        roots = np.zeros((total, max_n), dtype=np.int32)
        comp_rem = np.zeros((total, max_n), dtype=np.int16)
        n_comp = np.zeros(total, dtype=np.int32)
        e_rem = np.zeros(total, dtype=np.int32)
        e_init = np.ones(total, dtype=np.int32)
        h_target = np.zeros(total, dtype=np.int32)
        n_atoms = np.zeros(total, dtype=np.int32)
        donor_mask = np.zeros((total, max_n), dtype=np.bool_)
        donor_pair_state = np.zeros((total, max_n, max_n), dtype=np.int8)
        forbidden = np.zeros((total, max_n, max_n), dtype=np.bool_)
        dbe_arr = np.zeros(total, dtype=np.float32)

        for qi, st in enumerate(init_states):
            if st is None:
                continue
            n = st.n_atoms
            fv = st.formula
            dbe_q = float(fv[0] - 0.5 * fv[1] + 0.5 * (fv[2] + fv[4]) - 0.5 * (fv[6] + fv[7] + fv[8] + fv[9]) + 1.0)
            for d in range(draws):
                idx = qi * draws + d
                atoms_z[idx, :n] = st.atoms
                bonds[idx, :n, :n] = st.bonds
                charges[idx, :n] = st.charges
                valences[idx, :n] = st.valences
                rem[idx, :n] = st.rem
                roots[idx, :n] = st.roots
                comp_rem[idx, :n] = st.comp_rem
                n_comp[idx] = st.n_components
                e_rem[idx] = st.e_rem
                e_init[idx] = max(st.e_rem, 1)
                h_target[idx] = st.h_target
                n_atoms[idx] = n
                donor_mask[idx, :n] = st.donor_mask
                forbidden[idx, :n, :n] = st.forbidden_pairs
                dbe_arr[idx] = dbe_q
                if np.any(st.donor_mask):
                    m_don = int(st.donor_mask.sum())
                    for u in range(m_don):
                        for v in range(u + 1, m_don):
                            code = 1 if st.bonds[u, v] > 0 else 2
                            donor_pair_state[idx, u, v] = donor_pair_state[idx, v, u] = code

        # Expand spectrum tensors across draws
        hq_rep = h_query.repeat_interleave(draws, dim=0)
        hp_rep = h_peak.repeat_interleave(draws, dim=0)
        pmz_rep = peak_mz.repeat_interleave(draws, dim=0)
        pnl_rep = peak_nl.repeat_interleave(draws, dim=0)
        pint_rep = peak_int.repeat_interleave(draws, dim=0)
        pmask_rep = peak_mask.repeat_interleave(draws, dim=0)

        el_t = torch.from_numpy(atoms_z.astype(np.int64)).to(device)
        dmask_t = torch.from_numpy(donor_mask).to(device)
        dpair_t = torch.from_numpy(donor_pair_state.astype(np.int64)).to(device)

        # Assign per-draw temperatures
        temps = np.asarray([temperatures[d % len(temperatures)] for d in range(draws)], dtype=np.float32)
        temps_all = np.tile(temps, b)

        # Round 0: predict initial charges/valences and re-project frontier states with Gumbel diversity!
        for r in range(rounds):
            comp_m = compute_component_masses_batch(atoms_z, rem, roots, n_atoms, _MASS_BY_Z, _H_MASS)
            prog = np.stack(
                (
                    e_rem.astype(np.float32) / np.maximum(e_init.astype(np.float32), 1.0),
                    n_comp.astype(np.float32) / np.maximum(n_atoms.astype(np.float32), 1.0),
                    h_target.astype(np.float32) / np.maximum(n_atoms.astype(np.float32), 1.0),
                    dbe_arr / np.maximum(n_atoms.astype(np.float32), 1.0),
                ),
                axis=-1,
            )
            cur_q_in = np.where(donor_mask | (r > 0), charges.astype(np.int64) + 2, MASK_CHARGE)
            cur_rem_in = np.where(atoms_z > 0, np.clip(rem, 0, 6), 7)

            out = self.decode_step(
                el_t,
                torch.from_numpy(bonds.astype(np.int64)).to(device),
                torch.from_numpy(cur_q_in).to(device),
                torch.from_numpy(cur_rem_in.astype(np.int64)).to(device),
                dmask_t,
                dpair_t,
                torch.from_numpy(comp_m).to(device),
                torch.from_numpy(prog).to(device=device, dtype=dtype),
                hq_rep,
                hp_rep,
                pmz_rep,
                pnl_rep,
                pint_rep,
                pmask_rep,
            )

            # On Round 0, project predicted charges & valences (with temperature-scaled Gumbel noise)
            if r == 0:
                c_log_np = out.charge_logits.float().log_softmax(dim=-1).cpu().numpy()
                v_log_np = out.valence_logits.float().log_softmax(dim=-1).cpu().numpy()
                for qi, st in enumerate(init_states):
                    if st is None:
                        continue
                    n = st.n_atoms
                    for d in range(draws):
                        idx = qi * draws + d
                        t_d = float(temps_all[idx])
                        # Draw 0 is greedy (zero noise); draws >= 1 add temperature-scaled Gumbel diversity
                        if d > 0 and t_d > 0.0:
                            u_c = np.clip(rng.random((n, 5)), 1e-7, 1.0 - 1e-7)
                            u_v = np.clip(rng.random((n, 7)), 1e-7, 1.0 - 1e-7)
                            c_sc = c_log_np[idx, :n] - t_d * 0.5 * np.log(-np.log(u_c))
                            v_sc = v_log_np[idx, :n] - t_d * 0.5 * np.log(-np.log(u_v))
                        else:
                            c_sc = c_log_np[idx, :n]
                            v_sc = v_log_np[idx, :n]
                        try:
                            st_d = BondFrontierState.from_formula(
                                st.formula,
                                q_target=st.q_target,
                                charge_logits=c_sc,
                                valence_logits=v_sc,
                                donor_atoms=st.atoms[st.donor_mask] if np.any(st.donor_mask) else None,
                                donor_bonds=(
                                    st.bonds[: int(st.donor_mask.sum()), : int(st.donor_mask.sum())]
                                    if np.any(st.donor_mask)
                                    else None
                                ),
                                donor_charges=st.charges[st.donor_mask] if np.any(st.donor_mask) else None,
                                lock_donor_nonbonds=lock_donor_nonbonds,
                            )
                            charges[idx, :n] = st_d.charges
                            valences[idx, :n] = st_d.valences
                            rem[idx, :n] = st_d.rem
                            roots[idx, :n] = st_d.roots
                            comp_rem[idx, :n] = st_d.comp_rem
                            n_comp[idx] = st_d.n_components
                            e_rem[idx] = st_d.e_rem
                            e_init[idx] = max(st_d.e_rem, 1)
                        except ValueError:
                            pass

            # Clean Kekule log-probabilities -> Top-K legal-frontier softmax sampling (zero O(N^2) Gumbel blowup!)
            kek_logp = out.bond_logits[..., :4].float().log_softmax(dim=-1).cpu().numpy()
            att_logp = F.logsigmoid(out.attach_logits.float()).cpu().numpy()
            step_temps = temps_all.copy()
            step_temps[0::draws] = 0.0  # Draw 0 per query is strictly greedy!

            rem_rounds = rounds - r
            k_steps = np.where(e_rem > 0, (e_rem + rem_rounds - 1) // rem_rounds, 0).astype(np.int32)
            advance_frontier_batch(
                bonds,
                rem,
                roots,
                comp_rem,
                n_comp,
                e_rem,
                h_target,
                n_atoms,
                kek_logp,
                att_logp,
                forbidden,
                k_steps,
                attach_weight,
                True,
                step_temps,
                8,
                seed + r * 7919,
            )
            if not np.any(e_rem > 0):
                break

        # Final clean log-likelihood score from the last forward pass
        final_logp = out.bond_logits[..., :4].float().log_softmax(dim=-1).cpu().numpy()
        results: list[list[tuple[str, str, str, float]]] = []
        for qi, st in enumerate(init_states):
            row_res: list[tuple[str, str, str, float]] = []
            if st is None:
                results.append([("", "", "", -1e9)] * draws)
                continue
            n = st.n_atoms
            for d in range(draws):
                idx = qi * draws + d
                state_d = BondFrontierState(
                    atoms=atoms_z[idx, :n].copy(),
                    formula=st.formula,
                    h_target=st.h_target,
                    q_target=st.q_target,
                    charges=charges[idx, :n].copy(),
                    valences=valences[idx, :n].copy(),
                    bonds=bonds[idx, :n, :n].copy(),
                    rem=rem[idx, :n].copy(),
                    roots=roots[idx, :n].copy(),
                    comp_rem=comp_rem[idx, :n].copy(),
                    n_components=int(n_comp[idx]),
                    e_rem=int(e_rem[idx]),
                    donor_mask=donor_mask[idx, :n].copy(),
                    forbidden_pairs=forbidden[idx, :n, :n].copy(),
                )
                smi, ik14, mk = state_d.render(compute_metric_key=compute_metric_key)
                if smi:
                    iu, iv = np.triu_indices(n, k=1)
                    b_ord = bonds[idx, iu, iv]
                    sc = float(final_logp[idx, iu, iv, b_ord].mean())
                else:
                    sc = -1e9
                row_res.append((smi, ik14, mk, sc))
            results.append(row_res)
        return results


__all__ = [
    "ADDUCT_TO_ID",
    "BondFrontierState",
    "BridgeCondition",
    "CERTIFIED_VALENCE_DICT",
    "CERTIFIED_VALENCE_TABLE",
    "DIAGNOSTIC_NEUTRAL_LOSSES",
    "DiscretePairformer",
    "GraphCompletionConfig",
    "GraphCompletionDecoder",
    "GraphCompletionOutputs",
    "MASK_BOND",
    "MASK_CHARGE",
    "N_ADDUCT_CLASSES",
    "POSTERIOR_BITS",
    "ScanBagEncoder",
    "SoftFragmentCrossAttention",
    "encode_adduct_id",
    "formula_to_heavy_inventory",
    "formula_vector_to_heavy_inventory",
    "kekulize_drawn_bonds",
]
