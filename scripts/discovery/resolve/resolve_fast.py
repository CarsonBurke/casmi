"""Prepare the paired V5 score frontiers from a validated uint8 draw tape.

The chemistry resolver, metric-key store and publisher remain the original
ones. All lookup state here is local to the two tapes and their vocabulary.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from casmi.denovo.tokens import SPECIALS, Vocab
from scripts.discovery.free_resolve import BUDGETS, PREFIX, ROUTE, Frontier, Tape, formulas, signature


def _decoder(vocab: Vocab):
    """Translate literal bytes in C, expanding multi-character tokens on demand."""
    if len(vocab.tokens) > 256 or len(set(vocab.tokens)) != len(vocab.tokens):
        raise ValueError("expected unique uint8 vocabulary")
    eos = bytes([vocab.eos])
    ignore = bytes(i for i, token in enumerate(vocab.tokens) if token in SPECIALS)
    text = tuple("" if t in SPECIALS else t for t in vocab.tokens)
    character = bytearray(256)
    for i, token in enumerate(text):
        if len(token) == 1 and token.isascii():
            character[i] = ord(token)
    table = bytes(character)
    lookup = text.__getitem__
    spellings = {}

    def literal(draw: bytes) -> str:
        code = draw.partition(eos)[0]
        value = spellings.get(code)
        if value is None:
            compact = code.translate(table, ignore)
            # Zero also covers invalid indices, which raise on lookup as in Vocab.decode.
            value = "".join(map(lookup, code)) if b"\0" in compact else compact.decode("ascii")
            spellings[code] = value
        return value

    return literal


def prepare(arms: dict[str, Tape], vocab: Vocab):
    """Preserve each budget's first occurrence per (literal, composition)."""
    decode = _decoder(vocab)
    targets = defaultdict(set)
    frontiers = {}
    for arm, raw in arms.items():
        shape = (len(raw.ids), len(ROUTE))
        if (
            raw.ids.ndim != 3
            or raw.ids.shape[:2] != shape
            or raw.ids.shape[2] == 0
            or raw.ids.dtype != np.uint8
            or raw.done.shape != shape
            or raw.done.dtype != np.bool_
            or raw.scores.shape != shape
            or raw.scores.dtype != np.float32
        ):
            raise ValueError("expected a validated paired V5 draw tape")
        menus = formulas(raw.routes, len(raw.ids))
        groups = frontiers[arm] = {budget: [] for budget in BUDGETS}
        # Void records preserve terminal NULs even if token zero is a real atom.
        draws = np.ascontiguousarray(raw.ids).view(f"V{raw.ids.shape[2]}").reshape(shape)
        valid = raw.done & np.isfinite(raw.scores)
        order = np.argsort(np.where(valid, -raw.scores, np.inf), axis=1, kind="stable")
        counts = valid.sum(axis=1)
        for q, menu in enumerate(menus):
            expected = tuple(map(signature, menu))
            seen = {}
            # A literal's presence tracks the full frontier. Its bool tracks
            # the nested prefix, which may first occur on a lower-scoring draw.
            by_route = [seen.setdefault(atoms, {}) for atoms in expected]
            full, half = [], []
            indices = order[q, : counts[q]]
            for j, draw in zip(indices.tolist(), draws[q, indices].tolist(), strict=True):
                route = ROUTE[j]
                atoms = expected[route]
                if not atoms:
                    continue
                literal = decode(draw)
                group = by_route[route]
                nested = group.get(literal)
                if nested is None:
                    targets[literal].add(atoms)
                    entry = (literal, atoms, j)
                    full.append(entry)
                    group[literal] = PREFIX[j]
                    if PREFIX[j]:
                        half.append(entry)
                elif not nested and PREFIX[j]:
                    half.append((literal, atoms, j))
                    group[literal] = True
            groups[""].append(Frontier(full, BUDGETS[""]))
            groups["128"].append(Frontier(half, BUDGETS["128"]))
    return frontiers, targets
