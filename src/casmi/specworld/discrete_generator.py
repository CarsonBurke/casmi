"""Formula-indexed whole-graph categorical denoising with optional analog bridges."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.specworld.bond_frontier import (
    _ATOMIC_TO_ELEM_IDX,
    _H_MASS,
    _MASS_BY_Z,
    CERTIFIED_VALENCE_DICT,
    CERTIFIED_VALENCE_TABLE,
    ORGANIC_MAX_VALENCE_TABLE,
    BondFrontierState,
    adjust_hypervalent_batch,
    advance_frontier_batch,
    compute_observed_partial_features_batch,
    formula_to_heavy_inventory,
    formula_vector_to_heavy_inventory,
    kekulize_drawn_bonds,
    try_core_rewrite_batch,
    try_reversible_edits_batch,
)
from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.generator import _ATOMIC

MASK_BOND = 4
MASK_CHARGE = 5
POSTERIOR_BITS = 8192


def _stable_draw_seed(
    base_seed: int,
    query_id: int | None,
    formula: str,
    donor_sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    abs_draw_idx: int,
) -> int:
    """Deterministic 63-bit per-draw seed bound strictly to `(base_seed, query_id, formula, donor_identity, abs_draw_idx)`.

    Strictly independent of batch order, batch size, chunk index, and `max_total_draws` cap.
    """
    h = hashlib.sha256()
    h.update(f"s={int(base_seed)}|q={'' if query_id is None else int(query_id)}|f={formula}|d={int(abs_draw_idx)}|".encode())
    if donor_sub is None:
        h.update(b"empty")
    else:
        da, db, dq = donor_sub
        h.update(np.ascontiguousarray(da, dtype=np.int16).tobytes())
        h.update(b"|")
        h.update(np.ascontiguousarray(db, dtype=np.int8).tobytes())
        h.update(b"|")
        h.update(np.ascontiguousarray(dq, dtype=np.int8).tobytes())
    return int.from_bytes(h.digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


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
    "[M-H-H2O]-": 1,
    "[M-H2O-H]-": 1,
    "[M+Na]+": 2,
    "[M+NH4]+": 3,
    "[M-H2O+H]+": 4,
    "[M+H-H2O]+": 4,
    "[M+CH2O2-H]-": 5,
    "[M+HCOO]-": 5,
    "[M+FA-H]-": 5,
    "[M+Cl]-": 6,
    "[M+K]+": 7,
    "[M-2H2O+H]+": 8,
    "[M+H-2H2O]+": 8,
    "[M]+": 9,
}

# Signed carrier mass offset (ion_mz - neutral_mass) for each compact adduct ID 0..11
ADDUCT_CARRIER_MASS: tuple[float, ...] = (
    1.00727647,    # 0: [M+H]+
    -1.00727647,   # 1: [M-H]-
    22.989218,     # 2: [M+Na]+
    18.033823,     # 3: [M+NH4]+
    1.00727647,    # 4: [M-H2O+H]+ (fragment ions carry H+)
    44.998201,     # 5: [M+HCOO]- / [M+CH2O2-H]-
    34.969402,     # 6: [M+Cl]-
    38.963158,     # 7: [M+K]+
    1.00727647,    # 8: [M-2H2O+H]+
    -0.00054858,   # 9: [M]+ (radical / fixed-charge cation)
    1.00727647,    # 10: other positive
    -1.00727647,   # 11: other negative
)

# Signed proton offset by scan polarity (0=pad, 1=pos, 2=neg)
POL_PROTON_OFFSET: tuple[float, ...] = (0.0, 1.00727647, -1.00727647)

# Lookup table mapping atomic number Z -> compact element index 0..15 (for vectorized symmetry losses)
_Z_TO_EIDX_LIST: list[int] = [0] * (max(_ATOMIC) + 1)
for _z_k, _e_v in _ATOMIC_TO_ELEM_IDX.items():
    _Z_TO_EIDX_LIST[_z_k] = _e_v


def encode_adduct_id(adduct: str | None, polarity: int = 1) -> int:
    """Map an adduct string to compact bucket ID `0..11`."""
    if adduct and adduct in ADDUCT_TO_ID:
        return ADDUCT_TO_ID[adduct]
    return 10 if polarity >= 0 else 11


@dataclass(frozen=True)
class GraphCompletionConfig:
    """Architecture configuration for the 6-block width-192 `GraphCompletionDecoder` v2."""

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
    fp_bits: int = 2048
    use_mid_frag_attn: bool = True
    dropout: float = 0.05
    wrong_bond_weight: float = 4.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.d_model % self.spec_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by spec_heads ({self.spec_heads})")
        if min(self.d_model, self.d_pair, self.n_layers, self.triangle_rank, self.max_atoms, self.fp_bits) < 1:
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
    fp_logits: torch.Tensor       # (B, fp_bits): Morgan2-2048 spectral substructure logits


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
    """Bidirectional atom <-> MS2 peak cross-attention with signed adduct/polarity exact mass matching,
    learned background/noise dustbin slots, and soft co-fragmentation pair potential `R^T diag(w) R`.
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
        # 9 multi-scale mass-match channels: 3 carrier-adduct ion + 3 polarity-proton ion + 3 neutral loss
        self.mass_bias = nn.Linear(9, n_heads, bias=False)
        self.cofrag_proj = nn.Linear(n_heads, d_pair, bias=False)

        # Learned per-head background/noise dustbin logits for both directions
        self.atom_dustbin = nn.Linear(d_model, n_heads)
        self.resp_dustbin = nn.Linear(d_model, n_heads)
        with torch.no_grad():
            self.atom_dustbin.bias.fill_(0.0)
            self.resp_dustbin.bias.fill_(0.5)

        self.register_buffer("carrier_mass", torch.tensor(ADDUCT_CARRIER_MASS, dtype=torch.float32), persistent=False)
        self.register_buffer("pol_offset", torch.tensor(POL_PROTON_OFFSET, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact float32 adduct/polarity mass offsets across fp16/bf16 casts
        c_orig = self.carrier_mass
        p_orig = self.pol_offset
        out = super()._apply(fn, recurse=recurse)
        self.carrier_mass = c_orig.to(device=self.carrier_mass.device, dtype=torch.float32)
        self.pol_offset = p_orig.to(device=self.pol_offset.device, dtype=torch.float32)
        return out

    def forward(
        self,
        atom: torch.Tensor,         # (B, N, D)
        atom_mask: torch.Tensor,    # (B, N) bool
        comp_mass: torch.Tensor,    # (B, N) float32 observed partial component monoisotopic mass
        h_peak: torch.Tensor,       # (B, P, D)
        peak_mz: torch.Tensor,      # (B, P)
        peak_nl: torch.Tensor,      # (B, P)
        peak_int: torch.Tensor,     # (B, P)
        peak_adduct: torch.Tensor,  # (B, P) int64
        peak_pol: torch.Tensor,     # (B, P) int64
        peak_mask: torch.Tensor,    # (B, P) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = atom.shape
        p = h_peak.shape[1]
        dtype = atom.dtype
        if p == 0:
            return atom, atom.new_zeros((b, n, n, self.cofrag_proj.out_features))

        # Signed adduct & polarity neutral-fragment mass matching in float32 (zero FP16 drift)
        cm = comp_mass.float().unsqueeze(-1)  # (B, N, 1)
        add_off = self.carrier_mass[peak_adduct.clamp(0, len(ADDUCT_CARRIER_MASS) - 1)]  # (B, P)
        pol_off = self.pol_offset[peak_pol.clamp(0, 2)]                                   # (B, P)
        ion_m_add = (peak_mz.float() - add_off).unsqueeze(1)  # (B, 1, P) carrier-retaining ion
        ion_m_pol = (peak_mz.float() - pol_off).unsqueeze(1)  # (B, 1, P) protonated/deprotonated ion
        nl_m = peak_nl.float().unsqueeze(1)                   # (B, 1, P) neutral loss

        d_add = (cm - ion_m_add).abs()
        d_pol = (cm - ion_m_pol).abs()
        d_nl = (cm - nl_m).abs()
        mm = torch.stack(
            (
                torch.exp(-((d_add / 0.05) ** 2).clamp(max=40.0)),
                torch.exp(-((d_add / 0.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_add / 2.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_pol / 0.05) ** 2).clamp(max=40.0)),
                torch.exp(-((d_pol / 0.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_pol / 2.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 0.05) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 0.50) ** 2).clamp(max=40.0)),
                torch.exp(-((d_nl / 2.50) ** 2).clamp(max=40.0)),
            ),
            dim=-1,
        )  # (B, N, P, 9) float32
        m_bias = self.mass_bias(mm.to(dtype)).permute(0, 3, 1, 2).float()  # (B, H, N, P)

        a_norm = self.atom_norm(atom)
        p_norm = self.peak_norm(h_peak)
        mm_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32

        # Direction 1: Atom attends to MS2 peaks + learned no-peak dustbin slot (zero-NaN even with 0 peaks!)
        q_a = self.atom_q(a_norm).view(b, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(mm_dtype)
        kv_p = self.peak_kv(p_norm).view(b, p, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).to(mm_dtype)
        k_p, v_p = kv_p[0], kv_p[1]
        scale = self.head_dim ** -0.5
        logits_ap = torch.matmul(q_a, k_p.transpose(-1, -2)).float() * scale + m_bias  # (B, H, N, P)
        logits_ap = logits_ap.masked_fill(~peak_mask[:, None, None, :], -1e4 if logits_ap.dtype == torch.float16 else -1e9)
        dust_ap = self.atom_dustbin(a_norm).permute(0, 2, 1).float().unsqueeze(-1)  # (B, H, N, 1)
        attn_ap = torch.softmax(torch.cat((logits_ap, dust_ap), dim=-1), dim=-1)[..., :p]
        attn_ap = attn_ap * peak_mask[:, None, None, :].float()
        read_a = torch.matmul(attn_ap.to(mm_dtype), v_p).permute(0, 2, 1, 3).contiguous().view(b, n, d).to(dtype)
        atom_out = atom + self.atom_out(read_a) * atom_mask[..., None].to(dtype)

        # Direction 2: Peak -> atom soft responsibilities R + learned background/noise dustbin slot
        q_p = self.resp_peak_q(p_norm).view(b, p, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(mm_dtype)
        k_a = self.resp_atom_k(a_norm).view(b, n, self.n_heads, self.head_dim).permute(0, 2, 1, 3).to(mm_dtype)
        logits_pa = torch.matmul(q_p, k_a.transpose(-1, -2)).float() * scale + m_bias.transpose(-1, -2)  # (B, H, P, N)
        logits_pa = logits_pa.masked_fill(~atom_mask[:, None, None, :], -1e4 if logits_pa.dtype == torch.float16 else -1e9)
        dust_pa = self.resp_dustbin(p_norm).permute(0, 2, 1).float().unsqueeze(-1)  # (B, H, P, 1)
        resp = torch.softmax(torch.cat((logits_pa, dust_pa), dim=-1), dim=-1)[..., :n]
        resp = resp * (atom_mask[:, None, None, :] & peak_mask[:, None, :, None]).float()

        w_p = torch.sqrt(peak_int.float().clamp(0.0, 1.0) + 1e-6) * peak_mask.float()  # (B, P)
        w_sum = w_p.sum(dim=-1).clamp(min=1e-3)  # (B,)
        w_sqrt = torch.sqrt(w_p / w_sum[:, None])[:, None, :, None]  # (B, 1, P, 1)
        r_weighted = (resp * w_sqrt).to(mm_dtype)  # (B, H, P, N)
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
        dp = self.dropout if self.training else 0.0

        # 1. Pair-biased atom self-attention (keep self-diagonal open on pad rows so SDPA never sees all -inf in FP16)
        qkv = self.qkv(self.atom_norm(atom)).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.pair_bias(self.pair_bias_norm(pair)).permute(0, 3, 1, 2).to(q.dtype)
        diag = torch.eye(n, device=atom.device, dtype=torch.bool)[None, None, :, :]
        key_ok = atom_mask[:, None, None, :] | diag
        # Derive mask sentinel from `bias.dtype` (NOT `atom.dtype`!) so FP32 weights under FP16 autocast
        # never fill FP16 `bias` with `-1e9` (which overflows FP16 to `-inf` and crashes/NaNs SDPA!).
        mask_val = -1e4 if bias.dtype == torch.float16 else max(float(torch.finfo(bias.dtype).min) * 0.25, -1e9)
        bias = bias.masked_fill(~key_ok, mask_val)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dp)
        atom = atom + F.dropout(self.atom_out(attn.transpose(1, 2).contiguous().view(b, n, d)), p=dp, training=self.training)
        atom = atom + F.dropout(self.atom_mlp(atom), p=dp, training=self.training)
        atom = atom * atom_mask[..., None].to(atom.dtype)

        # 2. Outer sum atom -> pair update + pre-scaled low-rank gated triangle update (FP16 overflow-safe)
        la, ra = self.atom_to_pair(atom).chunk(2, dim=-1)
        pair = pair + (la[:, :, None, :] + ra[:, None, :, :]) * pair_valid[..., None].to(la.dtype)

        p_norm = self.tri_norm(pair)
        left, right, l_gate, r_gate = self.tri_in(p_norm).chunk(4, dim=-1)
        inv_sqrt_n = atom_mask.sum(-1).float().clamp(min=1.0).rsqrt().to(left.dtype)[:, None, None, None]
        v_mask = pair_valid[..., None]
        # Pre-scale both factors by N^-0.25 (product = N^-0.5) so FP16 matmul never overflows!
        inv_q = torch.sqrt(inv_sqrt_n)
        left_p = (left * l_gate.sigmoid() * inv_q).masked_fill(~v_mask, 0).permute(0, 3, 1, 2)
        right_p = (right * r_gate.sigmoid() * inv_q).masked_fill(~v_mask, 0).permute(0, 3, 2, 1)
        tri = torch.matmul(left_p, right_p).permute(0, 2, 3, 1)
        pair = pair + F.dropout(self.tri_out(tri) * self.tri_gate(p_norm).sigmoid(), p=dp, training=self.training)
        pair = pair + F.dropout(self.pair_mlp(pair), p=dp, training=self.training)
        pair = pair * pair_valid[..., None].to(pair.dtype)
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
        self.frag_attn_mid = (
            SoftFragmentCrossAttention(c.d_model, c.d_pair, c.n_heads) if c.use_mid_frag_attn else None
        )

        # Direct Morgan2-2048 substructure auxiliary head on `h_query` (permutation-invariant spectral grounding!)
        self.fp_head = nn.Sequential(
            nn.LayerNorm(c.d_model),
            nn.Linear(c.d_model, 2 * c.d_model),
            nn.GELU(),
            nn.Linear(2 * c.d_model, c.fp_bits),
        )
        self.register_buffer("z_to_eidx", torch.tensor(_Z_TO_EIDX_LIST, dtype=torch.long), persistent=False)

        # Heavy-atom node embeddings
        self.atom_emb = nn.Embedding(max(_ATOMIC) + 1, c.d_model, padding_idx=0)
        self.slot_emb = nn.Embedding(c.max_atoms, c.d_model)
        self.deg_emb = nn.Embedding(8, c.d_model)
        self.rem_emb = nn.Embedding(8, c.d_model)
        self.max_rem_emb = nn.Embedding(8, c.d_model)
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

    @torch.inference_mode()
    def predict_fp_probs(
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
    ) -> torch.Tensor:
        """Predict per-query `(B, fp_bits)` Morgan2-2048 substructure probabilities directly from MS/MS scan bags."""
        h_query, _ = self.encode_spectrum(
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
        return torch.sigmoid(self.fp_head(h_query).float())

    def decode_step(
        self,
        elements_z: torch.Tensor,       # (B, N) int64 atomic numbers (0=pad)
        cur_bonds: torch.Tensor,        # (B, N, N) int64 current Kekule bonds (0..3, 0=unrevealed)
        cur_charges: torch.Tensor,      # (B, N) int64 (0..4 for -2..+2, 5=MASK_CHARGE)
        cur_rem: torch.Tensor,          # (B, N) int64 observed remaining valence (0..6, 7=pad)
        cur_max_rem: torch.Tensor,      # (B, N) int64 observed max hypervalent remaining (0..6, 7=pad)
        donor_atom_mask: torch.Tensor,  # (B, N) bool
        donor_pair_state: torch.Tensor, # (B, N, N) int64 (0=unrevealed/empty, 1=donor_bond, 2=donor_nonbond)
        comp_mass: torch.Tensor,        # (B, N) float32 observed connected-component mass
        progress: torch.Tensor,         # (B, 4) float32 [e_rem_frac, comp_frac, h_per_atom, dbe_per_atom]
        h_query: torch.Tensor,          # (B, D)
        h_peak: torch.Tensor,           # (B, P, D)
        peak_mz: torch.Tensor,          # (B, P)
        peak_nl: torch.Tensor,          # (B, P)
        peak_int: torch.Tensor,         # (B, P)
        peak_adduct: torch.Tensor,      # (B, P) int64
        peak_pol: torch.Tensor,         # (B, P) int64
        peak_mask: torch.Tensor,        # (B, P) bool
    ) -> GraphCompletionOutputs:
        """One 6-block width-192 pair-model refinement pass over the current partial graph state."""
        b, n = elements_z.shape
        dtype = h_query.dtype
        atom_mask = elements_z.ne(0)
        pair_valid = _pair_mask(atom_mask)

        cur_deg = cur_bonds.clamp(0, 3).sum(dim=-1).clamp(0, 7)
        is_frontier = ((cur_deg > 0) & (cur_max_rem > 0) & (cur_max_rem < 7) & atom_mask).long()

        # Atom state representation
        slot_ids = torch.arange(n, device=elements_z.device)
        g_ctx = self.global_cond(torch.cat((h_query, progress.to(dtype)), dim=-1))[:, None, :]
        atom = (
            self.atom_emb(elements_z.clamp(0, max(_ATOMIC)))
            + self.slot_emb(slot_ids)[None, :, :]
            + self.deg_emb(cur_deg)
            + self.rem_emb(cur_rem.clamp(0, 7))
            + self.max_rem_emb(cur_max_rem.clamp(0, 7))
            + self.charge_in_emb(cur_charges.clamp(0, MASK_CHARGE))
            + self.donor_atom_emb(donor_atom_mask.long())
            + self.frontier_emb(is_frontier)
            + g_ctx
        ).to(dtype)
        atom = atom * atom_mask[..., None].to(dtype)

        # Layer-0 signed adduct-aware soft fragment cross-attention + dustbin
        atom, pair_cofrag = self.frag_attn(
            atom, atom_mask, comp_mass, h_peak, peak_mz, peak_nl, peak_int, peak_adduct, peak_pol, peak_mask
        )

        # Pair state: strictly zero-initialized for unrevealed pairs in empty-start mode (+ co-frag evidence)
        pair = (
            self.pair_bond_emb(cur_bonds.clamp(0, 5))
            + self.pair_donor_emb(donor_pair_state.clamp(0, 2))
            + pair_cofrag
        ).to(dtype)
        pair = pair * pair_valid[..., None].to(dtype)

        mid_idx = len(self.blocks) // 2
        for bi, block in enumerate(self.blocks):
            atom, pair = block(atom, pair, atom_mask, pair_valid)
            if self.frag_attn_mid is not None and bi + 1 == mid_idx:
                atom, pair_cofrag_mid = self.frag_attn_mid(
                    atom, atom_mask, comp_mass, h_peak, peak_mz, peak_nl, peak_int, peak_adduct, peak_pol, peak_mask
                )
                pair = (pair + pair_cofrag_mid) * pair_valid[..., None].to(dtype)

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
        fp_logits = self.fp_head(h_query)
        return GraphCompletionOutputs(bond_logits, attach_logits, charge_logits, h_logits, valence_logits, fp_logits)

    def forward(
        self,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        cur_charges: torch.Tensor,
        cur_rem: torch.Tensor,
        cur_max_rem: torch.Tensor,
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
            cur_max_rem,
            donor_atom_mask,
            donor_pair_state,
            comp_mass,
            progress,
            h_query,
            h_peak,
            peak_mz,
            peak_nl,
            peak_int,
            peak_adduct,
            peak_pol,
            peak_mask,
        )

    def compute_loss(
        self,
        outputs: GraphCompletionOutputs,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        donor_atom_mask: torch.Tensor,
        target_bonds: torch.Tensor,     # (B, N, N) int64 Kekule 0..3
        target_arom: torch.Tensor,      # (B, N, N) bool aromatic bonds
        target_charges: torch.Tensor,   # (B, N) int64 0..4 (-2..+2)
        target_h: torch.Tensor,         # (B, N) int64 0..4
        target_valence: torch.Tensor,   # (B, N) int64 0..6
        target_fp: torch.Tensor | None = None,  # (B, fp_bits) float 0/1
        has_fp: torch.Tensor | None = None,     # (B,) bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-task completion loss + Morgan2 substructure BCE + symmetry-invariant frontier/global bond losses."""
        atom_mask = elements_z.ne(0)
        n = atom_mask.shape[1]
        legal = _pair_mask(atom_mask)
        upper = torch.ones((n, n), device=atom_mask.device, dtype=torch.bool).triu(1)[None, :, :]
        pairs = legal & upper

        # Focus on unrevealed pairs AND perturbed revealed pairs (teaching reversal of wrong donor/prefix edges!)
        unrevealed = cur_bonds.eq(0) & pairs
        mismatched = cur_bonds.ne(target_bonds) & pairs
        pair_w = torch.where(unrevealed | mismatched, 2.0, 0.5) * pairs.float()

        b_logits = outputs.bond_logits.float()
        kek_logits = b_logits[..., :4]
        arom_logit = b_logits[..., 4]

        bonded = target_bonds.ne(0)
        occupancy = torch.logsumexp(kek_logits[..., 1:4], dim=-1)
        pres_bce = F.binary_cross_entropy_with_logits(occupancy, bonded.float(), reduction="none")
        missing_pos = bonded & unrevealed
        false_pos_existing = (~bonded) & cur_bonds.ne(0) & pairs
        wb_w = float(self.cfg.wrong_bond_weight)
        pos_boost = torch.where(false_pos_existing, wb_w, torch.where(missing_pos, 4.0, 1.0))
        w_pres = pair_w * pos_boost
        loss_pres = (pres_bce * w_pres).sum() / w_pres.sum().clamp(min=1.0)
        fp_mask_f = false_pos_existing.float()
        loss_wrong_bond = (pres_bce * fp_mask_f).sum() / fp_mask_f.sum().clamp(min=1.0)

        order_ce = F.cross_entropy(
            kek_logits[..., 1:4].permute(0, 3, 1, 2),
            (target_bonds - 1).clamp(0, 2),
            reduction="none",
        )
        real_bonds = bonded & pairs
        w_ord = torch.where(missing_pos | mismatched, 2.0, 0.5) * real_bonds.float()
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

        # Permutation-invariant symmetry-marginalized losses (zero isolated-slot permutation noise!)
        p_bond = torch.softmax(kek_logits, dim=-1)[..., 1:4] * legal[..., None].float()  # (B, N, N, 3)
        t_bond_oh = F.one_hot(target_bonds.clamp(0, 3), 4)[..., 1:4].float() * legal[..., None].float()
        e_idx = self.z_to_eidx[elements_z.clamp(0, max(_ATOMIC))]  # (B, N) in 0..15
        e_oh = F.one_hot(e_idx, len(ELEMENTS)).float() * atom_mask[..., None].float()  # (B, N, 16)

        # (a) Anchored-to-isolated symmetry-equivalent attachment count per (u, elem_v, order)
        anchored = ((c_deg > 0) | donor_atom_mask) & atom_mask
        isolated = atom_mask & ~anchored
        iso_e = e_oh * isolated[..., None].float()  # (B, N, 16)
        pred_front = torch.einsum("buvo,bve->bueo", p_bond, iso_e)
        true_front = torch.einsum("buvo,bve->bueo", t_bond_oh, iso_e)
        has_iso_e = iso_e.sum(dim=1) > 0.5  # (B, 16)
        front_mask = (anchored[:, :, None] & has_iso_e[:, None, :])[..., None].float()  # (B, N, 16, 1)
        loss_sym_front = (
            F.smooth_l1_loss(pred_front, true_front, reduction="none") * front_mask
        ).sum() / (front_mask.sum() * 3.0).clamp(min=1.0)

        # (b) Global permutation-invariant element-pair bond-order counts (crucial for empty-start grounding!)
        p_bond_u = p_bond * upper[..., None].float()
        t_bond_u = t_bond_oh * upper[..., None].float()
        pred_glob = torch.einsum("bue,buvo,bvf->befo", e_oh, p_bond_u, e_oh)
        true_glob = torch.einsum("bue,buvo,bvf->befo", e_oh, t_bond_u, e_oh)
        # Symmetrize (e, f) so element-pair counts are independent of index order
        pred_glob = 0.5 * (pred_glob + pred_glob.transpose(1, 2))
        true_glob = 0.5 * (true_glob + true_glob.transpose(1, 2))
        n_scale = atom_mask.float().sum(dim=-1).clamp(min=1.0)[:, None, None, None]
        loss_sym_glob = F.smooth_l1_loss(pred_glob / n_scale, true_glob / n_scale, reduction="mean") * 25.0

        # (c) Direct Morgan2-2048 substructure BCE on `h_query` (pos_weight=4.0 for sparse active bits!)
        if target_fp is not None and has_fp is not None:
            fp_bce = F.binary_cross_entropy_with_logits(
                outputs.fp_logits.float(),
                target_fp.float(),
                pos_weight=outputs.fp_logits.new_full((outputs.fp_logits.shape[-1],), 4.0, dtype=torch.float32),
                reduction="none",
            ).mean(dim=-1)
            fp_m = has_fp.float()
            loss_fp = (fp_bce * fp_m).sum() / fp_m.sum().clamp(min=1.0)
        else:
            loss_fp = outputs.fp_logits.new_zeros((), dtype=torch.float32)

        total = (
            1.5 * loss_pres
            + 1.0 * loss_order
            + 0.25 * loss_arom
            + 0.50 * loss_attach
            + 0.40 * loss_charge
            + 0.50 * loss_h
            + 0.40 * loss_val
            + 0.15 * loss_deg
            + 0.60 * loss_sym_front
            + 0.30 * loss_sym_glob
            + 1.50 * loss_fp
        )
        metrics = {
            "loss_pres": loss_pres.detach(),
            "loss_wrong_bond": loss_wrong_bond.detach(),
            "loss_order": loss_order.detach(),
            "loss_arom": loss_arom.detach(),
            "loss_attach": loss_attach.detach(),
            "loss_charge": loss_charge.detach(),
            "loss_h": loss_h.detach(),
            "loss_val": loss_val.detach(),
            "loss_sym_front": loss_sym_front.detach(),
            "loss_sym_glob": loss_sym_glob.detach(),
            "loss_fp": loss_fp.detach(),
        }
        return total, metrics

    def forward_and_loss(
        self,
        elements_z: torch.Tensor,
        cur_bonds: torch.Tensor,
        cur_charges: torch.Tensor,
        cur_rem: torch.Tensor,
        cur_max_rem: torch.Tensor,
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
        target_bonds: torch.Tensor,
        target_arom: torch.Tensor,
        target_charges: torch.Tensor,
        target_h: torch.Tensor,
        target_valence: torch.Tensor,
        target_fp: torch.Tensor | None = None,
        has_fp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-graph forward + multi-task loss for zero-overhead fused `torch.compile` training."""
        outputs = self.forward(
            elements_z,
            cur_bonds,
            cur_charges,
            cur_rem,
            cur_max_rem,
            donor_atom_mask,
            donor_pair_state,
            comp_mass,
            progress,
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
        loss, _ = self.compute_loss(
            outputs,
            elements_z,
            cur_bonds,
            donor_atom_mask,
            target_bonds,
            target_arom,
            target_charges,
            target_h,
            target_valence,
            target_fp,
            has_fp,
        )
        return loss

    @torch.inference_mode()
    def sample_complete_graphs(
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
        query_indices: list[int] | None = None,
        query_ids: list[int] | None = None,
        draws: int = 16,
        draws_per_job: list[int] | None = None,
        rounds: int = 10,
        temperatures: tuple[float, ...] = (0.35, 0.60, 0.85, 1.10),
        attach_weight: float = 0.15,
        lock_donor_nonbonds: bool = False,
        allow_reversible: bool = True,
        allow_core_rewrite: bool = False,
        rewrite_thresholds: tuple[float, ...] = (1e9, 1.8, 1.1, 0.55),
        max_round0_breaks: int = 5,
        max_mid_breaks: int = 2,
        cfg_scale: float = 0.0,
        seed: int = 0,
        precomputed_spec: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_null_spec: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_total_draws: int | None = None,
        _draw_offsets: list[int] | None = None,
    ) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None]]:
        """Batched multi-round constrained bond-frontier sampling returning compact integer graph payloads
        with ZERO RDKit calls on the GPU lease.

        Supports cross-query batching via `query_indices` (mapping each job in `formulas` to its row in
        `peak_*` / `precomputed_spec`), heterogeneous `draws_per_job`, and hard `max_total_draws`
        chunking before allocation (including splitting oversized single jobs).

        Returns per-job list of `(atoms_z, bonds, charges, valences, rem, h_target, q_target, formula, log_score)` or `None`.
        """
        device = peak_mz.device
        dtype = next(self.parameters()).dtype
        b = len(formulas)
        if b == 0 or rounds < 1:
            return [[] for _ in range(b)]
        d_counts = [int(x) for x in draws_per_job] if draws_per_job is not None else [int(draws)] * b
        if len(d_counts) != b or any(d < 1 for d in d_counts):
            return [[] for _ in range(b)]
        if max_total_draws is not None:
            cap_draws = int(max_total_draws)
            if cap_draws < 1:
                raise ValueError(f"max_total_draws must be >= 1, got {cap_draws}")
        else:
            cap_draws = None

        # 1. Encode unique query scan-bags ONCE (or reuse precomputed encodings!)
        if precomputed_spec is not None:
            h_query, h_peak = precomputed_spec
        else:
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

        use_cfg = float(cfg_scale) > 0.0
        if use_cfg:
            if precomputed_null_spec is not None:
                h_query_null, h_peak_null = precomputed_null_spec
            else:
                null_mask = torch.zeros_like(peak_mask)
                h_query_null, h_peak_null = self.encode_spectrum(
                    peak_mz,
                    peak_nl,
                    peak_int,
                    peak_adduct,
                    peak_ce,
                    peak_has_ce,
                    peak_pol,
                    null_mask,
                    precursor_mass,
                    formula_vec,
                )
        else:
            h_query_null = h_peak_null = None

        # Enforce `max_total_draws` at the sampler boundary BEFORE allocating `(total, max_n, max_n)` state/pair tensors.
        if cap_draws is not None and sum(d_counts) > cap_draws:
            # Split any single oversized job into chunks `<= cap_draws`, then pack chunks into sub-batches `<= cap_draws`.
            pieces: list[tuple[int, int, int]] = []  # (orig_ji, draw_offset, chunk_draws)
            for ji, dc in enumerate(d_counts):
                base_off = int(_draw_offsets[ji]) if _draw_offsets is not None else 0
                rem_dc = dc
                cur_off = base_off
                while rem_dc > 0:
                    take = min(rem_dc, cap_draws)
                    pieces.append((ji, cur_off, take))
                    cur_off += take
                    rem_dc -= take

            out_accum: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None]] = [
                [] for _ in range(b)
            ]
            p_pos = 0
            while p_pos < len(pieces):
                batch_pieces: list[tuple[int, int, int]] = []
                batch_dr = 0
                while p_pos < len(pieces):
                    _, _, p_dr = pieces[p_pos]
                    if batch_pieces and batch_dr + p_dr > cap_draws:
                        break
                    batch_pieces.append(pieces[p_pos])
                    batch_dr += p_dr
                    p_pos += 1
                sub_forms = [formulas[ji] for ji, _, _ in batch_pieces]
                sub_dons = (
                    [donor_subgraphs[ji] for ji, _, _ in batch_pieces]
                    if donor_subgraphs is not None
                    else None
                )
                sub_qidx = [
                    int(query_indices[ji]) if query_indices is not None else ji
                    for ji, _, _ in batch_pieces
                ]
                sub_qids = (
                    [int(query_ids[ji]) for ji, _, _ in batch_pieces]
                    if query_ids is not None
                    else None
                )
                sub_drs = [p_dr for _, _, p_dr in batch_pieces]
                sub_offs = [p_off for _, p_off, _ in batch_pieces]
                sub_out = self.sample_complete_graphs(
                    sub_forms,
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
                    donor_subgraphs=sub_dons,
                    query_indices=sub_qidx,
                    query_ids=sub_qids,
                    draws_per_job=sub_drs,
                    rounds=rounds,
                    temperatures=temperatures,
                    attach_weight=attach_weight,
                    lock_donor_nonbonds=lock_donor_nonbonds,
                    allow_reversible=allow_reversible,
                    allow_core_rewrite=allow_core_rewrite,
                    rewrite_thresholds=rewrite_thresholds,
                    max_round0_breaks=max_round0_breaks,
                    max_mid_breaks=max_mid_breaks,
                    cfg_scale=cfg_scale,
                    seed=seed,
                    precomputed_spec=(h_query, h_peak),
                    precomputed_null_spec=(h_query_null, h_peak_null) if use_cfg else None,
                    max_total_draws=None,
                    _draw_offsets=sub_offs,
                )
                for (orig_ji, _, _), row_g in zip(batch_pieces, sub_out, strict=True):
                    out_accum[orig_ji].extend(row_g)
            return out_accum

        # 2. Initialize exact heavy-atom inventory + optional partial donor states per job
        init_states: list[BondFrontierState | None] = []
        max_n = 0
        for ji, form in enumerate(formulas):
            d_sub = donor_subgraphs[ji] if donor_subgraphs is not None else None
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
            return [[None] * d_counts[ji] for ji in range(b)]

        job_off = np.zeros(b + 1, dtype=np.int64)
        for ji, dc in enumerate(d_counts):
            job_off[ji + 1] = job_off[ji] + dc
        total = int(job_off[-1])

        atoms_z = np.zeros((total, max_n), dtype=np.int16)
        bonds = np.zeros((total, max_n, max_n), dtype=np.int8)
        charges = np.zeros((total, max_n), dtype=np.int8)
        donor_charges = np.zeros((total, max_n), dtype=np.int8)
        valences = np.zeros((total, max_n), dtype=np.int16)
        rem = np.zeros((total, max_n), dtype=np.int16)
        roots = np.zeros((total, max_n), dtype=np.int32)
        comp_rem = np.zeros((total, max_n), dtype=np.int16)
        n_comp = np.zeros(total, dtype=np.int32)
        e_rem = np.zeros(total, dtype=np.int32)
        h_target = np.zeros(total, dtype=np.int32)
        n_atoms = np.zeros(total, dtype=np.int32)
        donor_mask = np.zeros((total, max_n), dtype=np.bool_)
        donor_pair_state = np.zeros((total, max_n, max_n), dtype=np.int8)
        forbidden = np.zeros((total, max_n, max_n), dtype=np.bool_)
        taken_logp_sum = np.zeros(total, dtype=np.float64)
        taken_steps = np.zeros(total, dtype=np.int32)

        q_idx_for_draw = np.empty(total, dtype=np.int64)
        draw_seeds = np.empty(total, dtype=np.int64)
        temps_all = np.empty(total, dtype=np.float32)
        step_temps = np.empty(total, dtype=np.float32)
        rw_thresh_all = np.full(total, 1e9, dtype=np.float32)
        broken_mask = np.zeros((total, max_n, max_n), dtype=np.bool_)
        broken_ttl = np.zeros((total, max_n, max_n), dtype=np.int8)

        for ji, st in enumerate(init_states):
            q_src = int(query_indices[ji]) if query_indices is not None else ji
            qid_val = int(query_ids[ji]) if query_ids is not None else None
            d_sub_j = donor_subgraphs[ji] if donor_subgraphs is not None else None
            lo, hi = int(job_off[ji]), int(job_off[ji + 1])
            dc = hi - lo
            d_off = int(_draw_offsets[ji]) if _draw_offsets is not None else 0
            q_idx_for_draw[lo:hi] = q_src
            for d in range(dc):
                g_d = d_off + d
                draw_seeds[lo + d] = _stable_draw_seed(seed, qid_val, formulas[ji], d_sub_j, g_d)
                t_val = float(temperatures[g_d % len(temperatures)])
                temps_all[lo + d] = t_val
                step_temps[lo + d] = 0.0 if g_d == 0 else t_val  # Global draw 0 per job is strictly greedy!
                if allow_core_rewrite and len(rewrite_thresholds) > 0:
                    rw_thresh_all[lo + d] = float(rewrite_thresholds[g_d % len(rewrite_thresholds)])
            if st is None:
                continue
            n = st.n_atoms
            dp_st = np.zeros((n, n), dtype=np.int8)
            if np.any(st.donor_mask):
                m_don = int(st.donor_mask.sum())
                sub_b = st.bonds[:m_don, :m_don]
                dp_sub = np.where(sub_b > 0, 1, 2).astype(np.int8)
                np.fill_diagonal(dp_sub, 0)
                dp_st[:m_don, :m_don] = dp_sub
            dc_obs = np.where(st.donor_mask, st.charges, 0).astype(np.int8)
            atoms_z[lo:hi, :n] = st.atoms
            bonds[lo:hi, :n, :n] = st.bonds
            charges[lo:hi, :n] = st.charges
            donor_charges[lo:hi, :n] = dc_obs
            valences[lo:hi, :n] = st.valences
            rem[lo:hi, :n] = st.rem
            roots[lo:hi, :n] = st.roots
            comp_rem[lo:hi, :n] = st.comp_rem
            n_comp[lo:hi] = st.n_components
            e_rem[lo:hi] = st.e_rem
            h_target[lo:hi] = st.h_target
            n_atoms[lo:hi] = n
            donor_mask[lo:hi, :n] = st.donor_mask
            donor_pair_state[lo:hi, :n, :n] = dp_st
            forbidden[lo:hi, :n, :n] = st.forbidden_pairs

        q_idx_t = torch.from_numpy(q_idx_for_draw).to(device)
        hq_rep = h_query.index_select(0, q_idx_t)
        hp_rep = h_peak.index_select(0, q_idx_t)
        pmz_rep = peak_mz.index_select(0, q_idx_t)
        pnl_rep = peak_nl.index_select(0, q_idx_t)
        pint_rep = peak_int.index_select(0, q_idx_t)
        padd_rep = peak_adduct.index_select(0, q_idx_t)
        ppol_rep = peak_pol.index_select(0, q_idx_t)
        pmask_rep = peak_mask.index_select(0, q_idx_t)

        el_t = torch.from_numpy(atoms_z.astype(np.int64)).to(device)
        hq_null_rep = h_query_null.index_select(0, q_idx_t) if (use_cfg and h_query_null is not None) else None
        hp_null_rep = h_peak_null.index_select(0, q_idx_t) if (use_cfg and h_peak_null is not None) else None
        null_pmask_rep = torch.zeros_like(pmask_rep) if use_cfg else None

        def _eval_step(r_idx: int, row_indices: np.ndarray) -> tuple[GraphCompletionOutputs, torch.Tensor, torch.Tensor, int]:
            sub_n_atoms = n_atoms[row_indices]
            sub_max_n = int(sub_n_atoms.max())
            obs_rem, max_rem, comp_m, prog, obs_q = compute_observed_partial_features_batch(
                atoms_z[row_indices, :sub_max_n],
                bonds[row_indices, :sub_max_n, :sub_max_n],
                donor_mask[row_indices, :sub_max_n],
                donor_charges[row_indices, :sub_max_n],
                h_target[row_indices],
                sub_n_atoms,
                CERTIFIED_VALENCE_TABLE,
                ORGANIC_MAX_VALENCE_TABLE,
                _MASS_BY_Z,
                _H_MASS,
            )
            idx_t = torch.from_numpy(row_indices).to(device)
            el_sub = el_t.index_select(0, idx_t)[:, :sub_max_n]
            atom_mask_sub = el_sub.ne(0)
            pair_valid_sub = _pair_mask(atom_mask_sub)
            cb_t = torch.from_numpy(bonds[row_indices, :sub_max_n, :sub_max_n].astype(np.int64)).to(
                device, non_blocking=True
            )
            oq_t = torch.from_numpy(obs_q).to(device, non_blocking=True)
            or_t = torch.from_numpy(obs_rem).to(device, non_blocking=True)
            mr_t = torch.from_numpy(max_rem).to(device, non_blocking=True)
            dm_t = torch.from_numpy(donor_mask[row_indices, :sub_max_n]).to(device, non_blocking=True)
            dp_t = torch.from_numpy(donor_pair_state[row_indices, :sub_max_n, :sub_max_n].astype(np.int64)).to(
                device, non_blocking=True
            )
            cm_t = torch.from_numpy(comp_m).to(device, non_blocking=True)
            pr_t = torch.from_numpy(prog).to(device=device, dtype=dtype, non_blocking=True)

            hq_s = hq_rep.index_select(0, idx_t)
            hp_s = hp_rep.index_select(0, idx_t)
            pmz_s = pmz_rep.index_select(0, idx_t)
            pnl_s = pnl_rep.index_select(0, idx_t)
            pint_s = pint_rep.index_select(0, idx_t)
            padd_s = padd_rep.index_select(0, idx_t)
            ppol_s = ppol_rep.index_select(0, idx_t)
            pmask_s = pmask_rep.index_select(0, idx_t)

            out_c = self.decode_step(
                el_sub, cb_t, oq_t, or_t, mr_t, dm_t, dp_t, cm_t, pr_t,
                hq_s, hp_s, pmz_s, pnl_s, pint_s, padd_s, ppol_s, pmask_s,
            )
            bond_l = out_c.bond_logits[..., :4].float()
            att_l = out_c.attach_logits.float()

            if use_cfg and hq_null_rep is not None and hp_null_rep is not None and null_pmask_rep is not None:
                out_u = self.decode_step(
                    el_sub, cb_t, oq_t, or_t, mr_t, dm_t, dp_t, cm_t, pr_t,
                    hq_null_rep.index_select(0, idx_t),
                    hp_null_rep.index_select(0, idx_t),
                    pmz_s, pnl_s, pint_s, padd_s, ppol_s,
                    null_pmask_rep.index_select(0, idx_t),
                )
                bond_u = out_u.bond_logits[..., :4].float()
                att_u = out_u.attach_logits.float()
                bond_l = bond_l + float(cfg_scale) * (bond_l - bond_u)
                att_l = att_l + float(cfg_scale) * (att_l - att_u)

            # Fail closed BEFORE frontier selection if ANY active decoder logit is non-finite (NaN / +-Inf).
            active_bond_ok = (not bool(pair_valid_sub.any())) or bool(torch.isfinite(bond_l[pair_valid_sub]).all().item())
            active_atom_ok = (not bool(atom_mask_sub.any())) or (
                bool(torch.isfinite(att_l[atom_mask_sub]).all().item())
                and bool(torch.isfinite(out_c.valence_logits[atom_mask_sub]).all().item())
                and (r_idx > 0 or bool(torch.isfinite(out_c.charge_logits[atom_mask_sub]).all().item()))
            )
            if not (active_bond_ok and active_atom_ok):
                raise RuntimeError(
                    f"Non-finite active logits detected in GraphCompletionDecoder.sample_complete_graphs "
                    f"at round {r_idx} (active_bond_ok={active_bond_ok}, active_atom_ok={active_atom_ok})"
                )
            return out_c, bond_l, att_l, sub_max_n

        # Strictly batch-independent per-draw lifecycle: once a draw completes (`e_rem == 0 and n_comp == 1`),
        # freeze its state & snapshotted bond score permanently so batch peers can NEVER mutate or re-score it!
        finalized = (n_atoms <= 0).copy()
        final_bonded_sc = np.full(total, -5.0, dtype=np.float64)
        raw_kek_logp = np.zeros((total, max_n, max_n, 4), dtype=np.float32)
        att_logp = np.zeros((total, max_n), dtype=np.float32)
        v_log_np = np.zeros((total, max_n, 7), dtype=np.float32)
        c_log_np = np.zeros((total, max_n, 5), dtype=np.float32)

        for r in range(rounds):
            active_rows = np.flatnonzero(~finalized)
            if len(active_rows) == 0:
                break
            out, bond_l, att_l, sub_max_n = _eval_step(r, active_rows)

            v_log_np[active_rows, :sub_max_n] = out.valence_logits.float().log_softmax(dim=-1).cpu().numpy()
            raw_kek_logp[active_rows, :sub_max_n, :sub_max_n] = bond_l.log_softmax(dim=-1).cpu().numpy()
            att_logp[active_rows, :sub_max_n] = F.logsigmoid(att_l).cpu().numpy()
            active_n_atoms = np.where(finalized, 0, n_atoms).astype(np.int32)

            if r == 0:
                c_log_np[active_rows, :sub_max_n] = out.charge_logits.float().log_softmax(dim=-1).cpu().numpy()
                for ji, st in enumerate(init_states):
                    if st is None:
                        continue
                    n = st.n_atoms
                    lo, hi = int(job_off[ji]), int(job_off[ji + 1])
                    d_off = int(_draw_offsets[ji]) if _draw_offsets is not None else 0
                    for d in range(hi - lo):
                        idx = lo + d
                        t_d = float(temps_all[idx])
                        if (d_off + d) > 0 and t_d > 0.0:
                            draw_rng = np.random.default_rng(int(draw_seeds[idx]))
                            u_c = np.clip(draw_rng.random((n, 5)), 1e-7, 1.0 - 1e-7)
                            u_v = np.clip(draw_rng.random((n, 7)), 1e-7, 1.0 - 1e-7)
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
                        except ValueError:
                            pass
            elif r < rounds - 1:
                adjust_hypervalent_batch(
                    atoms_z,
                    charges,
                    valences,
                    bonds,
                    rem,
                    roots,
                    comp_rem,
                    n_comp,
                    e_rem,
                    h_target,
                    active_n_atoms,
                    forbidden,
                    v_log_np,
                    step_temps,
                    r * 6131 + 17,
                    draw_seeds,
                )

            if allow_core_rewrite and r <= rounds - 3:
                lim_r = int(max_round0_breaks) if r == 0 else int(max_mid_breaks)
                has_bonds = (~finalized) & (bonds.reshape(total, -1).sum(axis=-1) > 0)
                mb_arr = np.where(has_bonds, lim_r, 0).astype(np.int32)
                broken_mask.fill(False)
                n_br = try_core_rewrite_batch(
                    bonds,
                    rem,
                    roots,
                    comp_rem,
                    n_comp,
                    e_rem,
                    h_target,
                    active_n_atoms,
                    donor_mask,
                    donor_charges,
                    donor_pair_state,
                    forbidden,
                    raw_kek_logp,
                    rw_thresh_all,
                    mb_arr,
                    broken_mask,
                    True,
                    True,
                    step_temps,
                    r * 4327 + 29,
                    draw_seeds,
                )
                if np.any(n_br > 0):
                    broken_ttl[broken_mask] = 2
                    # On Round 0 core-audit rewrite, re-evaluate logits ONLY on draws that actually broke bonds!
                    if r == 0:
                        broken_rows = np.flatnonzero((n_br > 0) & (~finalized))
                        if len(broken_rows) > 0:
                            _, bond_l_br, att_l_br, br_max_n = _eval_step(r, broken_rows)
                            raw_kek_logp[broken_rows, :br_max_n, :br_max_n] = (
                                bond_l_br.log_softmax(dim=-1).cpu().numpy()
                            )
                            att_logp[broken_rows, :br_max_n] = F.logsigmoid(att_l_br).cpu().numpy()
            elif allow_reversible and 1 <= r <= rounds - 3:
                try_reversible_edits_batch(
                    bonds,
                    rem,
                    roots,
                    comp_rem,
                    n_comp,
                    e_rem,
                    h_target,
                    active_n_atoms,
                    donor_mask,
                    forbidden,
                    raw_kek_logp,
                    2.5,
                )

            # Soft taboo penalty on recently broken pairs (NEVER mutates `raw_kek_logp` used for scoring!)
            if allow_core_rewrite and np.any(broken_ttl > 0):
                step_kek_logp = raw_kek_logp.copy()
                taboo = (broken_ttl > 0) & (~finalized)[:, None, None]
                step_kek_logp[taboo, 1:] -= 1.5
                broken_ttl[taboo] -= 1
            else:
                step_kek_logp = raw_kek_logp

            rem_rounds = rounds - r
            k_steps = np.where((~finalized) & (e_rem > 0), (e_rem + rem_rounds - 1) // rem_rounds, 0).astype(np.int32)
            advance_frontier_batch(
                atoms_z,
                donor_mask,
                bonds,
                rem,
                roots,
                comp_rem,
                n_comp,
                e_rem,
                h_target,
                active_n_atoms,
                step_kek_logp,
                att_logp,
                forbidden,
                k_steps,
                taken_logp_sum,
                taken_steps,
                attach_weight,
                True,
                step_temps,
                8,
                r * 7919 + 41,
                draw_seeds,
            )

            # Freeze every draw that reached completion on this round (strictly independent of batch peers!)
            newly_done = (~finalized) & (e_rem == 0) & (n_comp == 1)
            if np.any(newly_done):
                for idx in np.flatnonzero(newly_done).tolist():
                    n_i = int(n_atoms[idx])
                    iu_i, iv_i = np.triu_indices(n_i, k=1)
                    b_ord_i = bonds[idx, iu_i, iv_i]
                    pos_m_i = b_ord_i > 0
                    final_bonded_sc[idx] = (
                        float(raw_kek_logp[idx, iu_i[pos_m_i], iv_i[pos_m_i], b_ord_i[pos_m_i]].mean())
                        if np.any(pos_m_i)
                        else -5.0
                    )
                    finalized[idx] = True
                    broken_ttl[idx] = 0
            if bool(np.all(finalized)):
                break

        out_graphs: list[
            list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None]
        ] = []
        for ji, st in enumerate(init_states):
            lo, hi = int(job_off[ji]), int(job_off[ji + 1])
            if st is None:
                out_graphs.append([None] * (hi - lo))
                continue
            n = st.n_atoms
            row_g: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None] = []
            for idx in range(lo, hi):
                if (not bool(finalized[idx])) or int(e_rem[idx]) != 0 or int(n_comp[idx]) != 1:
                    row_g.append(None)
                    continue
                bonded_sc = float(final_bonded_sc[idx])
                taken_sc = (
                    float(taken_logp_sum[idx] / max(int(taken_steps[idx]), 1))
                    if int(taken_steps[idx]) > 0
                    else bonded_sc
                )
                sc = 0.5 * taken_sc + 0.5 * bonded_sc
                row_g.append(
                    (
                        atoms_z[idx, :n].copy(),
                        bonds[idx, :n, :n].copy(),
                        charges[idx, :n].copy(),
                        valences[idx, :n].copy(),
                        rem[idx, :n].copy(),
                        int(st.h_target),
                        int(st.q_target),
                        st.formula,
                        sc,
                    )
                )
            out_graphs.append(row_g)
        return out_graphs

    @staticmethod
    def render_graph_payload(
        payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float] | None,
        *,
        compute_metric_key: bool = True,
    ) -> tuple[str, str, str, float]:
        """Render a single compact integer graph payload on CPU via RDKit (`BondFrontierState.render`)."""
        if payload is None:
            return ("", "", "", -1e9)
        az, bm, chg, vals, rem_h, ht, qt, form, sc = payload
        n = len(az)
        state_d = BondFrontierState(
            atoms=az,
            formula=form,
            h_target=ht,
            q_target=qt,
            charges=chg,
            valences=vals,
            bonds=bm,
            rem=rem_h,
            roots=np.zeros(n, dtype=np.int32),
            comp_rem=np.zeros(n, dtype=np.int16),
            n_components=1,
            e_rem=0,
            donor_mask=np.zeros(n, dtype=np.bool_),
            forbidden_pairs=np.zeros((n, n), dtype=np.bool_),
        )
        smi, ik14, mk = state_d.render(compute_metric_key=compute_metric_key)
        return (smi, ik14, mk, sc if smi else -1e9)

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
        rounds: int = 10,
        temperatures: tuple[float, ...] = (0.35, 0.60, 0.85, 1.10),
        attach_weight: float = 0.15,
        lock_donor_nonbonds: bool = False,
        allow_reversible: bool = True,
        seed: int = 0,
        compute_metric_key: bool = True,
        max_total_draws: int | None = None,
    ) -> list[list[tuple[str, str, str, float]]]:
        """Multi-round constrained bond-frontier sampling returning 100% formula-valid connected molecules."""
        graphs = self.sample_complete_graphs(
            formulas,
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
            donor_subgraphs=donor_subgraphs,
            draws=draws,
            rounds=rounds,
            temperatures=temperatures,
            attach_weight=attach_weight,
            lock_donor_nonbonds=lock_donor_nonbonds,
            allow_reversible=allow_reversible,
            seed=seed,
            max_total_draws=max_total_draws,
        )
        return [
            [self.render_graph_payload(item, compute_metric_key=compute_metric_key) for item in row_g]
            for row_g in graphs
        ]


__all__ = [
    "ADDUCT_CARRIER_MASS",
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
    "ORGANIC_MAX_VALENCE_TABLE",
    "POL_PROTON_OFFSET",
    "POSTERIOR_BITS",
    "ScanBagEncoder",
    "SoftFragmentCrossAttention",
    "encode_adduct_id",
    "formula_to_heavy_inventory",
    "formula_vector_to_heavy_inventory",
    "kekulize_drawn_bonds",
]
