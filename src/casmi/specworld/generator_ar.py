"""Formula-constrained autoregression over connected molecular graph actions.

An atom token spends its element and hydrogen inventory and declares its
required heavy-bond order. Bond tokens connect the newest atom to a strictly
descending earlier index. The first backward bond connects the atom to the
existing graph. Further backward bonds close rings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.varlen import varlen_attn

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import EditProposal, MolState, SpecAnalogState
from casmi.specworld.generator import _ATOMIC, _BONDS, GeneratorRollout
from casmi.specworld.graph_projection import _atom_states, _render_with_validity

BOS, EOS, DEAD = range(3)
HYDROGEN = ELEMENTS.index("H")
ATOM_STATES = tuple(
    (e, label - 2, h, order)
    for e, z in enumerate(_ATOMIC) if e != HYDROGEN
    for label, h, order in (*_atom_states(z, 128), *_atom_states(z, 1))
)
ATOM_IDS = {state: i for i, state in enumerate(ATOM_STATES, start=3)}
BOND_START = 3 + len(ATOM_STATES)
_ATOMIC_INDEX = {z: i for i, z in enumerate(_ATOMIC)}
_MAX_ORDER = max(order for _, _, _, order in ATOM_STATES)


def _kekule(elements, charges, hydrogens, bonds):
    """Use cached graph arrays as input, and assign integer orders to aromatic edges."""
    graph = Chem.RWMol()
    for element, charge, hydrogen in zip(elements, charges, hydrogens, strict=True):
        atom = Chem.Atom(int(element))
        atom.SetFormalCharge(int(charge))
        atom.SetNumExplicitHs(int(hydrogen))
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    endpoints = np.argwhere(np.tril(bonds, -1) != 0)
    for i, j in endpoints:
        code = bonds[i, j]
        graph.AddBond(int(i), int(j), _BONDS[code])
        if code == 4:
            graph.GetAtomWithIdx(int(i)).SetIsAromatic(True)
            graph.GetAtomWithIdx(int(j)).SetIsAromatic(True)
    mol = graph.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    result = np.zeros_like(bonds)
    for bond in mol.GetBonds():
        i, j, order = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), int(bond.GetBondTypeAsDouble())
        result[i, j] = result[j, i] = order
    return result


def kekule_graph(elements, charges, hydrogens, bonds):
    """Make reusable integer-order graph arrays before traversing alternate views."""
    bonds = np.asarray(bonds)
    return _kekule(elements, charges, hydrogens, bonds) if np.any(bonds == 4) else bonds


def encode_graph(elements, charges, hydrogens, bonds, *, order=None) -> np.ndarray:
    """Serialize a connected graph with exact per-atom hydrogen and formal charge.

    An optional connected permutation changes the serialization, preserving
    graph identity. Charges are signed, elements are atomic numbers and bonds
    use the packed store's 0/1/2/3/4 codes.
    """
    n = len(elements)
    if not 0 < n <= 128:
        raise ValueError("graph tokenization supports 1–128 heavy atoms")
    elements, charges, hydrogens = map(np.asarray, (elements, charges, hydrogens))
    bonds = kekule_graph(elements, charges, hydrogens, bonds)
    if order is None:
        queue = [0]
        seen = {0}
        for atom in queue:
            new = [int(i) for i in np.flatnonzero(bonds[atom]) if i not in seen]
            queue.extend(new)
            seen.update(new)
        order = queue
    order = np.asarray(order, dtype=np.intp)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("graph traversal must visit every atom exactly once")
    bonds = bonds[np.ix_(order, order)]
    degrees = bonds.sum(1)
    tokens = [BOS]
    for i, atom in enumerate(order):
        state = (_ATOMIC_INDEX.get(elements[atom]), charges[atom], hydrogens[atom], degrees[i])
        if state not in ATOM_IDS:
            raise ValueError(f"unsupported atom state {state}")
        prior = np.flatnonzero(bonds[i, :i])
        if i and not len(prior):
            raise ValueError("each graph atom after the root needs a previous neighbor")
        tokens.append(ATOM_IDS[state])
        tokens.extend(BOND_START + 3 * j + int(bonds[i, j]) - 1 for j in prior[::-1])
    return np.asarray([*tokens, EOS], np.int16)


@lru_cache(maxsize=4096)
def _decode_with_validity(tokens: tuple[int, ...], counts: tuple[int, ...]):
    if EOS not in tokens:
        return ("", "", ""), False, False
    elements, charges, hydrogens, edges = [], [], [], []
    for token in tokens[:tokens.index(EOS)]:
        if 3 <= token < BOND_START:
            element, charge, h, _ = ATOM_STATES[token - 3]
            elements.append(_ATOMIC[element])
            charges.append(charge + 2)
            hydrogens.append(h)
        elif token >= BOND_START:
            atom, order = divmod(token - BOND_START, 3)
            edges.append((len(elements) - 1, atom, order + 1))
        else:
            return ("", "", ""), False, False
    bonds = np.zeros((len(elements), len(elements)), np.uint8)
    for i, j, order in edges:
        bonds[i, j] = bonds[j, i] = order
    return _render_with_validity(elements, charges, hydrogens, bonds, counts)


@dataclass
class _Grammar:
    remaining: torch.Tensor
    n_heavy: torch.Tensor
    n_atoms: torch.Tensor
    residual: torch.Tensor
    budget: torch.Tensor
    edge_limit: torch.Tensor
    connected: torch.Tensor
    last: torch.Tensor
    active: torch.Tensor

    @classmethod
    def create(cls, counts: torch.Tensor, max_atoms: int):
        n = len(counts)
        zeros = counts.new_zeros(n)
        false = zeros.bool()
        return cls(counts.clone(), counts.sum(-1) - counts[:, HYDROGEN], zeros.clone(),
                   counts.new_zeros(n, max_atoms), zeros.clone(), zeros.clone(), ~false, false.clone(),
                   ~false)

    def mask(self, states: torch.Tensor, positions: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
        """Inventory lookups have constant cost per vocabulary logit."""
        element, _, h, valence = states.unbind(-1)
        h_left = self.remaining[:, HYDROGEN, None]
        final_atom = self.n_heavy[:, None] == 1
        root = self.n_atoms[:, None] == 0
        can_add = self.connected[:, None] & (self.n_atoms[:, None] < len(positions))
        atom_ok = can_add & (self.remaining[:, element] > 0) & (h_left >= h)
        # While unplaced atoms remain, retain at least one bond to the frontier.
        atom_ok &= torch.where(final_atom,
                               (h_left == h) & (self.budget[:, None] == valence)
                               & (self.residual.amax(-1, keepdim=True) <= 3),
                               valence > 0)
        # Non-final attachments need an open endpoint in the existing graph.
        atom_ok &= root | (self.budget[:, None] > 0)

        current = self.residual.gather(1, (self.n_atoms - 1).clamp_min(0)[:, None])
        candidates = (positions[None] < self.edge_limit[:, None]) & (self.n_atoms[:, None] > 1)
        bond_ok = candidates[..., None] & (self.residual[..., None] >= orders)
        bond_ok &= current[..., None] >= orders
        # A final atom must discharge every open slot, in descending order.
        last_target = torch.where(candidates & (self.residual > 0), positions, -1).amax(-1)
        finish = (positions[None, :, None] == last_target[:, None, None]) & (self.residual[..., None] == orders)
        bond_ok &= ~self.last[:, None, None] | finish
        # Closing the frontier before placing all heavy atoms strands the prefix.
        bond_ok &= self.last[:, None, None] | (self.budget[:, None, None] > 2 * orders)
        eos = self.connected & (self.n_heavy == 0) & (h_left[:, 0] == 0) & (self.budget == 0)
        inactive = ~self.active
        legal = torch.cat((torch.zeros_like(eos[:, None]), eos[:, None], inactive[:, None],
                           atom_ok, bond_ok.flatten(1)), dim=1)
        legal = torch.where(self.active[:, None], legal,
                            torch.arange(legal.shape[-1], device=legal.device) == DEAD)
        legal[:, DEAD] = ~legal.any(-1) | inactive
        return legal

    def advance(self, token: torch.Tensor, states: torch.Tensor) -> None:
        atom = (token >= 3) & (token < BOND_START) & self.active
        bond = (token >= BOND_START) & self.active
        attrs = states[(token - 3).clamp(0, len(states) - 1)]
        element, _, h, valence = attrs.unbind(-1)
        self.remaining.scatter_add_(1, element[:, None], -atom.long()[:, None])
        self.remaining[:, HYDROGEN].sub_(h * atom)
        self.last.copy_(torch.where(atom, self.n_heavy == 1, self.last))
        self.n_heavy.sub_(atom.long())

        edge = (token - BOND_START).clamp_min(0)
        target, order = edge // 3, (edge % 3 + 1) * bond
        index = (self.n_atoms - 1 + atom).clamp(0, self.residual.size(1) - 1)
        self.residual.scatter_add_(1, index[:, None], (valence * atom - order)[:, None])
        self.residual.scatter_add_(1, target[:, None], -order[:, None])
        self.budget.add_(valence * atom - 2 * order)
        self.edge_limit.copy_(torch.where(atom, self.n_atoms, torch.where(bond, target, self.edge_limit)))
        self.connected.copy_(torch.where(atom, self.n_atoms == 0, self.connected | bond))
        self.n_atoms.add_(atom.long())
        self.active.logical_and_((token != EOS) & (token != DEAD))


class _DecoderLayer(nn.Module):
    def __init__(self, width: int, heads: int, memory: int):
        super().__init__()
        self.heads, self.dim, self.memory = heads, width // heads, memory
        self.self_norm = nn.LayerNorm(width)
        self.self_qkv = nn.Linear(width, 3 * width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_q = nn.Linear(width, width, bias=False)
        self.cross_kv = nn.Linear(width, 2 * width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width, bias=False),
                                nn.GELU(approximate="tanh"), nn.Linear(4 * width, width, bias=False))

    def memory_kv(self, memory):
        return self.cross_kv(memory).unflatten(-1, (2, self.heads, self.dim)).unbind(-3)

    def forward(self, x, memory, offsets, max_length):
        q, k, v = self.self_qkv(self.self_norm(x)).unflatten(-1, (3, self.heads, self.dim)).unbind(-3)
        if x.is_cuda:
            update = varlen_attn(q, k, v, offsets, offsets, max_length, max_length, window_size=(-1, 0))
        else:
            update = torch.cat([
                F.scaled_dot_product_attention(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1),
                                               v[a:b].transpose(0, 1), is_causal=True).transpose(0, 1)
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            ])
        x = x + self.self_out(update.flatten(-2))
        q = self.cross_q(self.cross_norm(x)).unflatten(-1, (self.heads, self.dim))
        k, v = self.memory_kv(memory)
        if x.is_cuda:
            cross_offsets = torch.arange(len(offsets), dtype=torch.int32, device=x.device) * self.memory
            update = varlen_attn(q, k.flatten(0, 1), v.flatten(0, 1), offsets, cross_offsets,
                                 max_length, self.memory)
        else:
            update = torch.cat([
                F.scaled_dot_product_attention(q[a:b].transpose(0, 1), ka.transpose(0, 1),
                                               va.transpose(0, 1)).transpose(0, 1)
                for a, b, ka, va in zip(offsets[:-1], offsets[1:], k, v, strict=True)
            ])
        x = x + self.cross_out(update.flatten(-2))
        return x + self.ff(x)

    def decode(self, x, memory, keys, values, position, positions):
        q, k, v = self.self_qkv(self.self_norm(x)).unflatten(-1, (3, self.heads, self.dim)).unbind(-3)
        keys.index_copy_(2, position, k.unsqueeze(2))
        values.index_copy_(2, position, v.unsqueeze(2))
        update = F.scaled_dot_product_attention(q.unsqueeze(2), keys, values,
                                               attn_mask=(positions <= position)[None, :]).squeeze(2)
        x = x + self.self_out(update.flatten(-2))
        q = self.cross_q(self.cross_norm(x)).unflatten(-1, (self.heads, self.dim))
        k, v = memory
        # Draws are the query sequence here. All draws for an owner share the
        # same cross-attention KV projections and never attend to one another.
        q = q.view(len(k), -1, self.heads, self.dim).transpose(1, 2)
        update = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.cross_out(update.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class AutoregressiveGenerator(nn.Module):
    """Packed training and cached sampling over grammar-constrained graph actions."""

    def __init__(self, *, input_width=256, width=256, heads=4, layers=6, max_atoms=128,
                 peak_slots=12, analog_slots=6, analog_width=None):
        super().__init__()
        if width % heads or not 0 < max_atoms <= 128:
            raise ValueError("invalid decoder dimensions")
        self.heads, self.dim, self.max_atoms = heads, width // heads, max_atoms
        self.peak_slots, self.analog_slots = peak_slots, analog_slots
        self.max_length = (1 + _MAX_ORDER // 2) * max_atoms + 2
        vocab = BOND_START + 3 * max_atoms
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(self.max_length + 1, width)
        self.formula = nn.Linear(len(ELEMENTS), width)
        self.query = nn.Linear(input_width, width)
        self.bits = nn.Sequential(nn.Linear(8192, width, bias=False), nn.LayerNorm(width))
        self.probes = nn.Parameter(torch.randn(1 + peak_slots + 3 * analog_slots, width) * width ** -0.5)
        self.peak_kv = nn.Linear(input_width, 2 * width, bias=False)
        self.analog_kv = nn.Linear(input_width if analog_width is None else analog_width, 2 * width, bias=False)
        self.source_rank = nn.Parameter(torch.randn(3, width) * width ** -0.5)
        self.blocks = nn.ModuleList(_DecoderLayer(width, heads, len(self.probes)) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab, bias=False))
        self.register_buffer("atom_states", torch.tensor(ATOM_STATES), persistent=False)

    def _read(self, queries, values, valid, project):
        q = queries.unflatten(-1, (self.heads, self.dim)).transpose(1, 2)
        key, val = project(values).unflatten(-1, (2, self.heads, self.dim)).unbind(-3)
        update = F.scaled_dot_product_attention(
            q, key.transpose(1, 2), val.transpose(1, 2), attn_mask=valid[:, None, None],
        )
        return queries + update.transpose(1, 2).flatten(-2)

    def condition(self, h_query, h_peak, peak_valid, posterior, analog_atoms, analog_mask):
        query = self.query(h_query) + self.bits(posterior.to(h_query.dtype))
        probes = query[:, None] + self.probes.to(query.dtype)
        global_slot = probes[:, :1]
        peak = probes[:, 1:1 + self.peak_slots]
        peaks = self._read(peak, h_peak, peak_valid, self.peak_kv)
        analog = probes[:, 1 + self.peak_slots:].reshape(len(query), 3, self.analog_slots, -1)
        analog = analog + self.source_rank.to(query.dtype)[None, :, None]
        if analog_atoms is not None:
            analog = self._read(analog.flatten(0, 1), analog_atoms.flatten(0, 1),
                                analog_mask.flatten(0, 1), self.analog_kv).reshape_as(analog)
        return torch.cat((global_slot, peaks, analog.flatten(1, 2)), dim=1)

    def objective(self, tokens, offsets, formulas, h_query, h_peak, peak_valid, posterior,
                  analog_atoms, analog_mask, *, max_length=None):
        """Mean token NLL on an unpadded concatenation of complete graph tapes."""
        tokens = tokens.long()
        positions = torch.arange(len(tokens), device=tokens.device)
        rows = torch.searchsorted(offsets[1:], positions, right=True)
        starts = offsets[rows]
        loc = positions - starts
        memory = self.condition(h_query, h_peak, peak_valid, posterior, analog_atoms, analog_mask)
        x = self.token(tokens) + self.position(loc) + self.formula(formulas.to(self.formula.weight.dtype).asinh())[rows]
        for block in self.blocks:
            x = block(x, memory, offsets, self.max_length if max_length is None else max_length)
        logits = self.output(x).float()

        is_atom = (tokens >= 3) & (tokens < BOND_START)
        atom = self.atom_states[(tokens - 3).clamp(0, len(ATOM_STATES) - 1)]
        spent = F.one_hot(atom[:, 0], len(ELEMENTS)) * is_atom[:, None]
        spent[:, HYDROGEN] = atom[:, 2] * is_atom
        cumsum = spent.cumsum(0, dtype=torch.int32)
        remaining = formulas[rows] - (cumsum - cumsum[starts.long()])
        allowed = (remaining[:, self.atom_states[:, 0]] > 0)
        allowed &= remaining[:, HYDROGEN, None] >= self.atom_states[:, 2]
        # Use finite masking so ignored terminal rows still have finite gradients.
        logits[:, 3:BOND_START] = logits[:, 3:BOND_START].masked_fill(~allowed, -1e9)
        logits[:, EOS] = logits[:, EOS].masked_fill((remaining != 0).any(-1), -1e9)
        logits[:, (BOS, DEAD)] = -1e9
        target = tokens.roll(-1).masked_fill(tokens == EOS, -100)
        return F.cross_entropy(logits, target)

    def forward(self, spec: SpecAnalogState, posterior: torch.Tensor, analog: MolState | None, *,
                target_formulas: Sequence[Sequence[str]], k_gen=24, incumbent_keys=None, query_valid=None,
                generator=None) -> EditProposal:
        if query_valid is not None:
            target_formulas = [menu if valid else () for menu, valid in
                               zip(target_formulas, query_valid.tolist(), strict=True)]
        rollout = self.sample(spec, posterior, analog, target_formulas, generator=generator)
        return rollout.proposals(k_gen, spec.h_query.device, incumbent_keys)

    @torch.inference_mode()
    def sample(self, spec: SpecAnalogState, posterior: torch.Tensor, analog: MolState | None,
               formulas: Sequence[Sequence[str]], *, draws=48, generator=None, temperature=1.,
               dtype=None) -> GeneratorRollout:
        from casmi.specworld.generator_ar_decode import sample_graphs

        return sample_graphs(self, spec, posterior, analog, formulas, draws=draws,
                             generator=generator, temperature=temperature, dtype=dtype)
