"""Supervise an unmarked missing single bond on two neutral C/N/O pieces.

A synthetic reference contract. A drawing means atomic numbers and integer
bond orders, without stereo, radicals, charges, or tautomer equivalence.
The graph builder accepts no H counts, attachment flags, or auxiliary fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
import torch
from torch import Tensor, nn

from casmi.structure.certify import BOND_LABELS, certificate, csr

_VALENCE = {6: 4, 7: 3, 8: 2}
_FIRST = {6: 0, 7: 4, 8: 7}  # C with 1–4 H, N with 1–3 H, O with 1–2 H
_STATES = sum(_VALENCE.values())
_Edges = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Bridge:
    """Canonical hole. Every field is determined by the unmarked pieces."""

    elements: tuple[int, ...]
    bonds: _Edges
    pairs: tuple[tuple[int, int], ...]
    classes: tuple[int, ...]  # action -> class of exact completed drawings

    @property
    def products(self) -> int:
        return max(self.classes) + 1


def _hydrogens(elements, bonds):
    remaining = [_VALENCE[z] for z in elements]
    for i, j, k in bonds:
        remaining[i] -= k
        remaining[j] -= k
    if min(remaining) < 0:
        raise ValueError("valence exceeded")
    return remaining


def _drawing(elements, bonds):
    z = np.asarray(elements)
    if z.ndim != 1 or z.dtype.kind not in "iu" or not 2 <= len(z) < 2**15:
        raise ValueError("expected a vector of at least two atomic numbers")
    atoms = tuple(map(int, z))
    if any(i not in _VALENCE for i in atoms):
        raise ValueError("supported elements are neutral carbon, nitrogen and oxygen")
    rows = np.asarray(bonds)
    if rows.shape == (0,):
        rows = np.empty((0, 3), np.int64)
    if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
        raise ValueError("expected integral (u, v, order) rows only")
    edges = {}
    for row in rows:
        u, v, order = map(int, row)
        a, b = sorted((u, v))
        if not 0 <= a < b < len(z) or order not in (1, 2, 3) or (a, b) in edges:
            raise ValueError("invalid, repeated or unsupported bond")
        edges[a, b] = order
    graph = tuple((a, b, k) for (a, b), k in edges.items())
    _hydrogens(atoms, graph)
    return atoms, graph


def _key(elements, bonds):
    # Valence-closed H counts are a deterministic function of this drawing.
    adjacency = csr(len(elements), [(u, v) for u, v, _ in bonds], [k for _, _, k in bonds])
    code = certificate(np.asarray(elements, np.int64), *adjacency)
    if not len(code):
        raise ValueError("graph certification refused")
    return tuple(map(int, code))


def _components(n, bonds):
    neighbors = [[] for _ in range(n)]
    for a, b, _ in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    free = set(range(n))
    parts = []
    while free:
        queue = [free.pop()]
        for atom in queue:
            for other in neighbors[atom]:
                if other in free:
                    queue.append(other)
                    free.remove(other)
        parts.append(queue)
    return parts


@lru_cache(maxsize=64)
def _choices(code):
    # Reconstruct the node and bond axes from the masked graph alone. Neither
    # the full graph's atom order nor its implicit hydrogens may survive here.
    n = code[0]
    elements = code[1 : n + 1]
    bonds = tuple((*divmod(e // BOND_LABELS, n), e % BOND_LABELS) for e in code[n + 1 :])
    left, right = _components(n, bonds)
    hs = _hydrogens(elements, bonds)
    pairs = tuple(sorted((min(i, j), max(i, j)) for i, j in product(left, right) if hs[i] and hs[j]))
    if not pairs:
        raise ValueError("pieces have no admissible bridge")
    keys = [_key(elements, bonds + ((i, j, 1),)) for i, j in pairs]
    drawings = tuple(sorted(set(keys)))
    index = {key: i for i, key in enumerate(drawings)}
    question = Bridge(elements, bonds, pairs, tuple(index[key] for key in keys))
    return question, drawings


def _options(atoms, edges):
    if len(_components(len(atoms), edges)) != 2:
        raise ValueError("expected exactly two nonempty pieces")
    return _choices(_key(atoms, edges))


def bridge(elements, bonds) -> Bridge:
    """Build all eligible unordered cross-pairs without a target at inference."""
    return _options(*_drawing(elements, bonds))[0]


def hide_bond(elements, bonds, cut) -> tuple[Bridge, int]:
    """Make the training question first, then match the full drawing to its label."""
    atoms, edges = _drawing(elements, bonds)
    pair = np.asarray(cut)
    if pair.shape != (2,) or pair.dtype.kind not in "iu":
        raise ValueError("expected two endpoint indices")
    removed = (*sorted(map(int, pair)), 1)
    if removed not in edges or len(_components(len(atoms), edges)) != 1:
        raise ValueError("expected a connected graph and a present single bond")
    question, drawings = _options(atoms, tuple(e for e in edges if e != removed))
    return question, drawings.index(_key(atoms, edges))


class EndpointHead(nn.Module):
    """Tiny query-conditioned baseline with no atom indices or product labels.

    Each endpoint type is its element and available H after capping. Compare
    a response per unordered type pair against a sum of two single-site
    responses. All choices for one acquisition see the same channel vector.
    """

    def __init__(self, channels: int, *, joint: bool = True):
        super().__init__()
        if channels < 1:
            raise ValueError("at least one query channel is required")
        self.joint = joint
        size = _STATES * (_STATES + 1) // 2 if joint else _STATES
        self.response = nn.Parameter(torch.zeros(size, channels))

    def forward(self, question: Bridge, measured: Tensor) -> Tensor:
        if (
            measured.ndim != 2
            or measured.shape[1] != self.response.shape[1]
            or not measured.is_floating_point()
            or not torch.isfinite(measured).all()
        ):
            raise ValueError("expected one finite channel vector per acquisition")
        hs = _hydrogens(question.elements, question.bonds)
        states = [_FIRST[z] + h - 1 for z, h in zip(question.elements, hs, strict=True)]
        # Only sites with positive h occur in pairs.
        index = torch.tensor(
            [(states[a], states[b]) for a, b in question.pairs], dtype=torch.long, device=self.response.device
        )
        if self.joint:
            lo, hi = index.sort(dim=1).values.unbind(dim=1)
            responses = self.response[hi * (hi + 1) // 2 + lo]
        else:
            responses = self.response[index].sum(1)
        return measured @ responses.T


def _ids(logits, question):
    if (
        not logits.is_floating_point()
        or logits.ndim < 1
        or logits.shape[-1] != len(question.pairs)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("expected one finite logit per endpoint pair")
    return torch.tensor(question.classes, device=logits.device)


def product_log_probs(logits: Tensor, question: Bridge, *, balanced: bool = False) -> Tensor:
    """Sum the probability of every action producing the same exact drawing.

    Balanced divides the base measure of each action by the number of
    equivalent actions, providing equal mass per drawing at identical logits.
    """
    ids = _ids(logits, question)
    index = ids.expand_as(logits)
    dest = logits.new_zeros((*logits.shape[:-1], question.products))
    top = dest.scatter_reduce(-1, index, logits.detach(), reduce="amax", include_self=False)
    mass = dest.scatter_add(-1, index, (logits - top.gather(-1, index)).exp())
    if balanced:
        mass = mass / ids.bincount()
    return (top + mass.log()).log_softmax(-1)


def bond_nll(logits: Tensor, question: Bridge, target, *, objective: str = "marginal") -> Tensor:
    """Unreduced loss for class IDs on the leading dimensions of action logits.

    Single is a negative control that credits just the first action in each
    product class. Its gradient can penalize another correct drawing path.
    """
    y = torch.as_tensor(target, device=logits.device)
    if (
        y.dtype != torch.long
        or y.shape != logits.shape[:-1]
        or not ((y >= 0) & (y < question.products)).all()
    ):
        raise ValueError("expected aligned integer product targets")
    index = y.unsqueeze(-1)
    if objective == "single":
        index = (index == _ids(logits, question)).long().argmax(-1, keepdim=True)
        logp = logits.log_softmax(-1)
    elif objective in ("marginal", "balanced"):
        logp = product_log_probs(logits, question, balanced=objective == "balanced")
    else:
        raise ValueError("unknown endpoint objective")
    return -logp.gather(-1, index).squeeze(-1)
