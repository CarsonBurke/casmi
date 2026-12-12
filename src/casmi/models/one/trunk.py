"""The one model's network: a graph transformer over a structure's heavy atoms, optionally conditioned.

    trunk(graph, t, cond) -> TrunkOut(atoms (B, N, d), pairs (B, N, N, d_pair), molecule (B, d))

One network, read three ways (`docs` of the target model, agents/lead/TARGET.md):
  t = 0, cond None     the structure encoder T(G): query-free states of a whole graph, cacheable per structure
  t > 0, cond given    the writer's denoiser q(G | Q, formula) (`casmi.one.diffusion`)
  t > 0, cond None     the same denoiser with the condition dropped: the chemistry prior p_chem(G | formula)

Inputs (`Graph`): per atom slot its element (-1: padding) and node class (`casmi.one.graphs`; `NODE_MASK` when the
variable is hidden), per pair its bond class (`BOND_MASK` when hidden), the formula's element counts and the
molecule's net charge. What is known of the graph is also read structurally: per atom the summed order of its
visible bonds, its visible and hidden bond counts, and random-walk probabilities over the visible bonds (`walks`
steps; per atom the return probability, per pair the walk probability), which tell atoms of one element apart by
where they sit. Nothing depends on the atom order: every operation is per atom, per pair, or a sum over atoms, so
permuting the atoms permutes the outputs (tests/test_one_trunk.py).

A block: a triangle multiplicative update and a transition on the pairs (symmetrised, so pair (i, j) and (j, i)
stay equal); self-attention over the atoms and a molecule token, biased per head by the pairs; cross-attention
from the atoms and the molecule token to the condition (`Condition`); a transition on the atoms; the atoms'
outer sum and product back into the pairs. The noise level enters at the input, a vector added to the atoms and
the molecule token.

The condition (`Condition`) is a set of tokens of width d with a mask, preceded always by one learned null token,
so a row without any condition attends to the null token alone and is the unconditioned network exactly. Two
sources fill it: the spectra (`Evidence`, the SMILES writer's evidence encoder with every collision energy,
`casmi.aligned.writer.Writer.encode`), and, in the memory arm, retrieved structures' states (not built yet: a
memory row is its trunk states at t = 0 brought to width d with a type embedding, appended to the same token set,
so the model can attend from an atom to a remembered atom and copy what helps; the objective sets how much).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.aligned.annotate import ALTS
from casmi.aligned.writer import ABSENT, ENERGY_BANDS, MassFeatures
from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.denovo.model import count_features
from casmi.inverse.annotate import MAX_MATCHES
from casmi.one.graphs import BOND_MASK, N_BOND, NODE_CLASSES
from casmi.spectra import MAX_CE_VALUES
from casmi.transformer import ReLU2, TransformerBlock

N_ELEMENTS = len(ELEMENTS)
SELF_PAIR = BOND_MASK + 1  # the pair input class of an atom with itself
PAIR_INPUTS = SELF_PAIR + 1
CHARGES = 5  # net charge -2..+2 of the molecule, offset to 0..4
EVIDENCE = ("source", "s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind")


@dataclass
class TrunkConfig:
    d: int = 512
    heads: int = 8
    layers: int = 10
    d_pair: int = 64
    tri_hidden: int = 64
    ffn_mult: int = 4
    walks: int = 8
    # The evidence encoder (`Evidence`): the SMILES writer's, under the energies recipe.
    enc_layers: int = 6
    adducts: int = 32
    spectra: int = 9
    peaks: int = 118
    alts: int = ALTS
    d_alt: int = 128
    mass_bands: int = 32
    sources: int = 2
    energies: int = MAX_CE_VALUES


@dataclass
class Graph:
    """A batch of (partly hidden) graphs over `N` atom slots, as tensors: element (B, N) long (-1: no atom), node
    (B, N) long node class or `NODE_MASK`, edge (B, N, N) long bond class or `BOND_MASK` (symmetric), formula (B, E)
    element counts, charge (B,) the molecule's net charge."""

    element: torch.Tensor
    node: torch.Tensor
    edge: torch.Tensor
    formula: torch.Tensor
    charge: torch.Tensor

    @property
    def real(self) -> torch.Tensor:
        return self.element >= 0


@dataclass
class Condition:
    """Tokens (B, M, d) a graph attends to and their mask (B, M), True = attend. A row with no condition has no
    true entry (it then attends to the null token alone)."""

    tokens: torch.Tensor
    mask: torch.Tensor


@dataclass
class TrunkOut:
    atoms: torch.Tensor  # (B, N, d)
    pairs: torch.Tensor  # (B, N, N, d_pair), symmetric
    molecule: torch.Tensor  # (B, d)


class Evidence(nn.Module):
    """A query's spectra as condition tokens: one per spectrum (adduct, collision energies, precursor m/z, measured
    or synthesised) and one per kept peak (m/z, loss from its precursor, weight, its subformula annotation under the
    hypothesised formula and its spectrum's token), through `enc_layers` transformer blocks. The features are those
    of `casmi.aligned.writer.Writer.encode` (energies > 1), the SMILES writer's, so the two writers read the same
    evidence and differ in what they write."""

    def __init__(self, c: TrunkConfig):
        super().__init__()
        self.c = c
        self.mass = MassFeatures(c.mass_bands)
        m = 2 * c.mass_bands
        self.register_buffer("element_mass", torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64), persistent=False)
        self.formula = nn.Linear(2 * N_ELEMENTS + m, c.d)
        self.adduct = nn.Embedding(c.adducts, c.d)
        self.slot = nn.Embedding(c.spectra, c.d)
        self.energy = MassFeatures(ENERGY_BANDS, 8.0, 1000.0)
        self.acquisition = nn.Linear(1 + 2 * ENERGY_BANDS + 2 + m, c.d)
        self.source = nn.Embedding(c.sources, c.d)
        nn.init.zeros_(self.source.weight)
        self.alt = nn.Sequential(nn.Linear(4 * N_ELEMENTS + 3, c.d_alt), ReLU2())
        self.alt_rank = nn.Parameter(torch.zeros(c.alts, c.d_alt))
        self.peak = nn.Linear(c.alts * c.d_alt + 2 * m + 2, c.d)
        self.fits = nn.Embedding(MAX_MATCHES + 1, c.d)
        for table in (self.adduct, self.slot, self.fits):
            nn.init.normal_(table.weight, std=c.d ** -0.5)
        self.blocks = nn.ModuleList(TransformerBlock(c.d, c.heads, c.ffn_mult) for _ in range(c.enc_layers))
        self.norm = nn.LayerNorm(c.d)

    def _energies(self, s_ce: torch.Tensor) -> torch.Tensor:
        known = s_ce.isfinite()
        ce = torch.where(known, s_ce, 0.0).float().clamp(min=0)
        each = torch.cat([torch.log1p(ce)[..., None] / 5, self.energy(ce)], -1) * known[..., None]
        n = known.sum(-1, keepdim=True).float()
        return torch.cat([each.sum(-2) / n.clamp(min=1), (n > 0).float(), n / self.c.energies], -1)

    def forward(self, formula: torch.Tensor, source, s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w, p_n, p_alt, p_err,
                p_kind) -> Condition:
        c = self.c
        total = formula.float()
        spectrum = s_adduct >= 0
        spec = self.acquisition(torch.cat([self._energies(s_ce), self.mass(s_pmz)], -1))
        spec = spec + self.adduct(s_adduct.clamp(min=0).long()) + self.slot.weight + self.source(source.long())[:, None]
        peak = p_slot != ABSENT
        slot = torch.where(peak, p_slot, 0).long()
        fits = p_n.long()
        present = torch.arange(c.alts, device=p_n.device) < fits[..., None]
        ion = p_alt.float()
        loss = total[:, None, None, :] - ion
        alt = self.alt(torch.cat([count_features(ion), count_features(loss), p_err.float()[..., None] / 100,
                                  F.one_hot(p_kind.long(), 2).float()], -1))
        alt = (alt + self.alt_rank) * present[..., None]
        pmz = s_pmz.gather(1, slot)
        weight = p_w.float()
        x = self.peak(torch.cat([alt.flatten(2), self.mass(p_mz), self.mass(pmz - p_mz), weight[..., None],
                                 torch.log(weight.clamp(min=1e-3))[..., None] / 4], -1))
        x = x + self.fits(fits) + spec.gather(1, slot[..., None].expand(-1, -1, c.d))
        with torch.autocast("cuda", enabled=False):
            mass = (formula.double() * self.element_mass).sum(-1)
        f = self.formula(torch.cat([count_features(total), self.mass(mass)], -1))[:, None]
        tokens = torch.cat([f, spec, x], 1)
        mask = torch.cat([torch.ones_like(spectrum[:, :1]), spectrum, peak], 1)
        for block in self.blocks:
            tokens = block(tokens, mask[:, None, None, :])
        return Condition(self.norm(tokens), mask)


def walk_features(edge: torch.Tensor, real: torch.Tensor, steps: int) -> torch.Tensor:
    """Random-walk probabilities over the visible bonds, (B, N, N, steps) fp32: entry (i, j, k) is the probability
    that a walk of k + 1 steps from atom i ends at atom j (an atom without a visible bond: zeros)."""
    with torch.autocast("cuda", enabled=False):
        pair = real[:, :, None] & real[:, None, :]
        adjacency = ((edge > 0) & (edge < BOND_MASK) & pair).float()
        step = adjacency / adjacency.sum(-1, keepdim=True).clamp(min=1)
        walks = [step]
        for _ in range(steps - 1):
            walks.append(walks[-1] @ step)
        return torch.stack(walks, -1)


BOND_ORDER = (0.0, 1.0, 2.0, 3.0, 1.5)  # a visible bond's contribution to its atoms' valence


class TriangleUpdate(nn.Module):
    """Pair (i, j) from the products of pairs (i, k) and (j, k) over third atoms k, symmetrised."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.ln, self.ln_out = nn.LayerNorm(d), nn.LayerNorm(hidden)
        self.side, self.side_gate = nn.Linear(d, 2 * hidden), nn.Linear(d, 2 * hidden)
        self.gate, self.out = nn.Linear(d, d), nn.Linear(hidden, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        h = self.ln(z)
        a, b = (torch.sigmoid(self.side_gate(h)) * self.side(h) * pair[..., None]).permute(0, 3, 1, 2).chunk(2, 1)
        x = a @ b.transpose(2, 3)
        x = 0.5 * (x + x.transpose(2, 3)) / pair.sum(-1).amax(-1).clamp(min=1)[:, None, None, None].sqrt()
        return torch.sigmoid(self.gate(h)) * self.out(self.ln_out(x.permute(0, 2, 3, 1)))


class Block(nn.Module):
    def __init__(self, c: TrunkConfig):
        super().__init__()
        d, dp = c.d, c.d_pair
        self.heads = c.heads
        self.tri = TriangleUpdate(dp, c.tri_hidden)
        self.pair_ffn = nn.Sequential(nn.LayerNorm(dp), nn.Linear(dp, 4 * dp), ReLU2(), nn.Linear(4 * dp, dp))
        self.bias = nn.Sequential(nn.LayerNorm(dp), nn.Linear(dp, c.heads, bias=False))
        self.ln_self = nn.LayerNorm(d)
        self.qkv, self.self_out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln_cross = nn.LayerNorm(d)
        self.q, self.kv, self.cross_out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.ffn_mult * d), ReLU2(), nn.Linear(c.ffn_mult * d, d))
        self.ln_outer = nn.LayerNorm(d)
        self.outer_a, self.outer_b, self.outer_out = nn.Linear(d, dp), nn.Linear(d, dp), nn.Linear(dp, dp)
        for lin in (self.pair_ffn[-1], self.self_out, self.cross_out, self.ffn[-1], self.outer_out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        return F.rms_norm(x.view(B, L, self.heads, d // self.heads).transpose(1, 2), (d // self.heads,))

    def forward(self, x: torch.Tensor, z: torch.Tensor, pair: torch.Tensor, keys: torch.Tensor,
                cond: Condition) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, 1 + N, d): the molecule token then the atoms; z (B, N, N, dp); pair (B, N, N) float, 1 for two
        real atoms; keys (B, 1, 1 + N, 1 + N) additive attention mask; cond the condition with its null token."""
        B, L, d = x.shape
        z = z + self.tri(z, pair)
        z = z + self.pair_ffn(z) * pair[..., None]
        bias = self.bias(z).permute(0, 3, 1, 2).float()  # (B, H, N, N)
        bias = F.pad(bias, (1, 0, 1, 0)) + keys
        h = self.ln_self(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        v = v.view(B, L, self.heads, d // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(self._heads(q), self._heads(k), v, attn_mask=bias.to(v.dtype))
        x = x + self.self_out(a.transpose(1, 2).reshape(B, L, d))
        h = self.ln_cross(x)
        k, v = self.kv(cond.tokens).chunk(2, -1)
        M = k.shape[1]
        v = v.view(B, M, self.heads, d // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(self._heads(self.q(h)), self._heads(k), v, attn_mask=cond.mask[:, None, None, :])
        x = x + self.cross_out(a.transpose(1, 2).reshape(B, L, d))
        x = x + self.ffn(x)
        atoms = self.ln_outer(x[:, 1:])
        a, b = self.outer_a(atoms), self.outer_b(atoms)
        outer = a[:, :, None] + a[:, None, :] + b[:, :, None] * b[:, None, :]
        z = z + self.outer_out(outer) * pair[..., None]
        return x, z


class Trunk(nn.Module):
    """The network (module docstring). `evidence` makes spectrum conditions; `forward` takes a `Graph`, the noise
    level t (B,) in [0, 1] (0: the whole graph visible) and a `Condition` or None."""

    def __init__(self, c: TrunkConfig):
        super().__init__()
        self.config = c
        d, dp = c.d, c.d_pair
        self.element = nn.Embedding(N_ELEMENTS, d)
        self.node = nn.Embedding(NODE_CLASSES + 1, d)
        self.atom_in = nn.Linear(3 + c.walks, d)
        self.formula = nn.Linear(2 * N_ELEMENTS, d)
        self.net_charge = nn.Embedding(CHARGES, d)
        self.level = nn.Sequential(nn.Linear(16, d), ReLU2(), nn.Linear(d, d))
        self.pair_class = nn.Embedding(PAIR_INPUTS, dp)
        self.pair_in = nn.Linear(c.walks, dp)
        self.null = nn.Parameter(torch.randn(1, 1, d) * d ** -0.5)
        self.evidence = Evidence(c)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm, self.pair_norm = nn.LayerNorm(d), nn.LayerNorm(dp)
        self.register_buffer("order", torch.tensor(BOND_ORDER), persistent=False)

    def hidden_matrices(self) -> list[nn.Parameter]:
        """The weight matrices NorMuon takes: every Linear inside the blocks and the evidence encoder's blocks."""
        stacks = (self.blocks, self.evidence.blocks)
        return [m.weight for s in stacks for m in s.modules() if isinstance(m, nn.Linear) and min(m.weight.shape) >= 16]

    def _level(self, t: torch.Tensor) -> torch.Tensor:
        freq = torch.arange(8, device=t.device, dtype=torch.float32)
        phase = t.float()[:, None] * math.pi * (2.0 ** freq)[None] / 2
        return self.level(torch.cat([phase.sin(), phase.cos()], -1))

    def condition(self, cond: Condition | None, batch: int, device) -> Condition:
        null = self.null.expand(batch, -1, -1)
        ones = torch.ones(batch, 1, dtype=torch.bool, device=device)
        if cond is None:
            return Condition(null, ones)
        return Condition(torch.cat([null.to(cond.tokens.dtype), cond.tokens], 1), torch.cat([ones, cond.mask], 1))

    def forward(self, g: Graph, t: torch.Tensor, cond: Condition | None = None) -> TrunkOut:
        B, N = g.element.shape
        real = g.real
        pair = (real[:, :, None] & real[:, None, :]) & ~torch.eye(N, dtype=torch.bool, device=real.device)
        visible = (g.edge < BOND_MASK) & pair
        order = self.order[g.edge.clamp(max=N_BOND - 1)] * visible
        hidden = ((g.edge == BOND_MASK) & pair).float()
        walks = walk_features(g.edge, real, self.config.walks)
        diag = torch.diagonal(walks, dim1=1, dim2=2).transpose(1, 2)  # (B, N, walks): return probabilities
        atom_feat = torch.cat([order.sum(-1, keepdim=True) / 4, visible.float().sum(-1, keepdim=True) / 4,
                               hidden.sum(-1, keepdim=True) / 8, diag], -1)
        level = self._level(t)
        x = self.element(g.element.clamp(min=0)) + self.node(g.node) + self.atom_in(atom_feat) + level[:, None]
        mol = self.formula(count_features(g.formula.float())) + self.net_charge((g.charge + 2).clamp(0, CHARGES - 1)) + level
        x = torch.cat([mol[:, None], x * real[..., None]], 1)
        cls = torch.where(pair, g.edge, torch.full_like(g.edge, SELF_PAIR))
        z = (self.pair_class(cls) + self.pair_in(walks)) * (pair | torch.diag_embed(real))[..., None]
        keys = torch.cat([torch.ones_like(real[:, :1]), real], 1)
        keys = torch.zeros(B, 1, 1, N + 1, device=x.device).masked_fill(~keys[:, None, None, :], float("-inf"))
        cond = self.condition(cond, B, x.device)
        pair_f = pair.float()
        for block in self.blocks:
            x, z = block(x, z, pair_f, keys, cond)
        x = self.norm(x)
        return TrunkOut(atoms=x[:, 1:] * real[..., None], pairs=self.pair_norm(z) * pair[..., None], molecule=x[:, 0])
