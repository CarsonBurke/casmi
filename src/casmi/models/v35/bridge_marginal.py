from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from casmi.models.v35.bridge import _VALENCE, Bridge, _choices, _drawing, _key, bridge


class Cut(NamedTuple):
    question: Bridge
    answer: int
    copies: int


def _single_bridges(n, edges):
    adjacent = [[] for _ in range(n)]
    for i, (a, b, _) in enumerate(edges):
        adjacent[a].append((b, i))
        adjacent[b].append((a, i))
    entered, low = [-1] * n, [0] * n
    entered[0] = 0
    seen = 1
    stack = [(0, -1, iter(adjacent[0]))]
    cuts = []
    while stack:
        u, incoming, row = stack[-1]
        link = next(row, None)
        if link is None:
            stack.pop()
            if stack:
                parent = stack[-1][0]
                if low[u] > entered[parent] and edges[incoming][2] == 1:
                    cuts.append(incoming)
                low[parent] = min(low[parent], low[u])
        else:
            v, idx = link
            if idx == incoming:
                continue
            if entered[v] >= 0:
                low[u] = min(low[u], entered[v])
            else:
                low[v] = entered[v] = seen
                seen += 1
                stack.append((v, idx, iter(adjacent[v])))
    if seen != n:
        raise ValueError("expected one connected product")
    return cuts


@lru_cache(maxsize=128)
def _reverse(atoms, edges):
    multiplicity = Counter(
        _key(atoms, edges[:i] + edges[i + 1 :]) for i in _single_bridges(len(atoms), edges)
    )
    if not multiplicity:
        return ()
    product = _key(atoms, edges)
    result = []
    for code, copies in sorted(multiplicity.items()):
        question, products = _choices(code)
        result.append(Cut(question, products.index(product), copies))
    return tuple(result)


def all_cuts(elements, bonds) -> tuple[Cut, ...]:
    z = np.asarray(elements)
    if z.shape == (1,) and z.dtype.kind in "iu" and int(z[0]) in _VALENCE:
        rows = np.asarray(bonds)
        if rows.shape == (0,) or (rows.shape == (0, 3) and rows.dtype.kind in "iu"):
            return ()
    atoms, edges = _drawing(elements, bonds)
    return _reverse(atoms, tuple(sorted(edges)))


@dataclass(frozen=True)
class Batch:
    size: int
    cuts: tuple[Cut, ...]
    owner: Tensor
    group: Tensor
    correct: Tensor
    aliases: Tensor


def pack(products) -> Batch:
    return _packed([all_cuts(*p) for p in products])


def _packed(rows):
    if not rows:
        raise ValueError("empty training batch")
    cuts = tuple(c for group in rows for c in group)
    owner = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
    group, correct, aliases = [], [], []
    for i, c in enumerate(cuts):
        counts = Counter(c.question.classes)
        for label in c.question.classes:
            if label == c.answer:
                correct.append(len(group))
            group.append(i)
            aliases.append(counts[label])
    return Batch(
        len(rows),
        cuts,
        torch.from_numpy(owner),
        torch.tensor(group, dtype=torch.long),
        torch.tensor(correct, dtype=torch.long),
        torch.tensor(aliases, dtype=torch.long),
    )


def _check(x, n, *, allow_missing=False):
    if (
        x.shape != (n,)
        or x.dtype not in (torch.float32, torch.float64)
        or x.device.type != "cpu"
        or not (torch.isfinite(x) | (allow_missing & torch.isneginf(x))).all()
    ):
        raise ValueError("expected an aligned CPU vector of floating scores")


def _segments(x, ids, size):
    start = x.new_full((size,), -torch.inf)
    top = start.scatter_reduce_(0, ids, x.detach(), reduce="amax")
    base = top.masked_fill(torch.isneginf(top), 0)
    shifted = x - base[ids]
    sums = x.new_zeros(size).scatter_add_(0, ids, shifted.exp())
    empty = sums == 0
    norm = sums.masked_fill(empty, 1).log()
    log_mass = (base + norm).masked_fill(empty, -torch.inf)
    return log_mass, shifted - norm[ids]


def _combine(batch, pair_logp, action_logits, balanced):
    _check(action_logits, len(batch.group))
    if pair_logp.dtype != action_logits.dtype:
        raise ValueError("score precisions must agree")
    actions = action_logits
    if balanced:
        actions = actions - batch.aliases.to(actions.dtype).log()
    n = len(batch.cuts)
    _, logp = _segments(actions, batch.group, n)
    answer, _ = _segments(logp[batch.correct], batch.group[batch.correct], n)
    return _segments(pair_logp + answer, batch.owner, batch.size)[0]


def open_logp(batch: Batch, pair_logp: Tensor, action_logits: Tensor, *, balanced=True) -> Tensor:
    _check(pair_logp, len(batch.cuts), allow_missing=True)
    if (
        _segments(pair_logp.detach(), batch.owner, batch.size)[0] > 8 * torch.finfo(pair_logp.dtype).eps
    ).any():
        raise ValueError("pair probabilities exceed one within a query")
    return _combine(batch, pair_logp, action_logits, balanced)


@dataclass(frozen=True)
class Menu:
    batch: Batch
    owner: Tensor
    offers: Tensor
    supported: Tensor


def bind(batch: Batch, menus) -> Menu:
    index = {
        (owner, cut.question): i
        for i, (owner, cut) in enumerate(zip(batch.owner.tolist(), batch.cuts, strict=True))
    }
    owners, offers = [], []
    matched = [[] for _ in range(batch.size)]
    checked = set()
    for query, questions in zip(range(batch.size), menus, strict=True):
        seen = set()
        for question in questions:
            if not isinstance(question, Bridge) or question in seen:
                raise ValueError("expected distinct blind pair proposals")
            if question not in checked:
                if bridge(question.elements, question.bonds) != question:
                    raise ValueError("noncanonical proposal")
                checked.add(question)
            seen.add(question)
            hit = index.get((query, question))
            if hit is not None:
                offers.append(len(owners))
                matched[query].append(batch.cuts[hit])
            owners.append(query)
    return Menu(
        _packed(matched),
        torch.tensor(owners, dtype=torch.long),
        torch.tensor(offers, dtype=torch.long),
        torch.tensor([bool(group) for group in matched]),
    )


class Event(NamedTuple):
    exact_logp: Tensor
    outside_logp: Tensor
    supported: Tensor
    event_nll: Tensor


def menu_loss(
    menu: Menu, pair_logits: Tensor, action_logits: Tensor, outside_logits: Tensor, *, balanced=True
) -> Event:
    batch = menu.batch
    _check(pair_logits, len(menu.owner))
    _check(outside_logits, batch.size)
    if pair_logits.dtype != outside_logits.dtype:
        raise ValueError("score precisions must agree")
    logits = torch.cat((pair_logits, outside_logits))
    ids = torch.cat((menu.owner, torch.arange(batch.size)))
    _, logp = _segments(logits, ids, batch.size)
    outside = logp[len(pair_logits) :]
    exact = _combine(batch, logp[menu.offers], action_logits, balanced)
    event = torch.where(menu.supported, exact, outside)
    if not torch.isfinite(event).all():
        raise FloatingPointError("unrepresentable event log probability")
    return Event(exact, outside, menu.supported, -event)
