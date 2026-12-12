"""Reversible formula constraints for an opt-in V5 composition search.

Each input row survives in exactly one of two streams. Zero flags mean the
row passes necessary tests under the stated assumptions. Flags are reasons
to try the independent escape route, never proof of molecular nonexistence.

Use Constraints(...).blocks(index, measured) to inspect every composition.
Use select(index, rules, score, ordinary=k, escape=j) to allocate independent
route budgets without a native menu. Supply native=score.native() to preserve
the original slots ahead of both additions. The scorer needs only measured,
prefix_lp and tail_lp from scripts.discovery.open_formula_score.JointScore.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from enum import IntFlag
from numbers import Integral
from typing import NamedTuple

import numpy as np

from casmi.chem import ELEMENT_INDEX, ELEMENTS, parse_adduct
from casmi.denovo.tokens import HEAVY
from casmi.inverse.annotate import RDBE_WEIGHT
from scripts.discovery.open_formulas import FormulaIndex


class Reason(IntFlag):
    ODD = 1
    CONNECTIVITY = 2
    MIXED_HALOGENS = 4
    OTHER_ELEMENT = 8
    ION_BALANCE = 16
    UNKNOWN_CARRIER = 32
    TOKEN_ABSENT = 64
    TOKEN_BUDGET = 128


_HALOGENS = tuple(ELEMENT_INDEX[s] for s in ("F", "Cl", "Br", "I"))
_OTHER = tuple(
    i for i, e in enumerate(ELEMENTS) if e not in {"C", "H", "N", "O", "P", "S"} and i not in _HALOGENS
)
# Same twice-RDBE coefficients as generate.formula_score, without importing
# the forward network. P and S can take higher valences in increments of two.
_WEIGHT = (RDBE_WEIGHT * 2).astype(np.int32)
_WEIGHT[ELEMENT_INDEX["P"]] = 3
_WEIGHT[ELEMENT_INDEX["S"]] = 4
# The shared adduct parser accepts some malformed expressions (e.g. mixed
# charge signs or a bare coefficient). Keep such declarations undecided.
_FORM = re.compile(
    r"\[(?:[1-9]\d*)?M(?:[+-](?:[1-9]\d*)?(?:[A-Z][a-z]?(?:[1-9]\d*)?)+)*\](?:[1-9]\d*[+-]|\++|-+)"
)


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _rows(counts) -> np.ndarray:
    x = np.asarray(counts)
    if (
        x.ndim != 2
        or x.shape[1] != len(ELEMENTS)
        or x.dtype.kind not in "iu"
        or np.any(x < 0)
        or np.any(x > np.iinfo(np.int16).max)
    ):
        raise ValueError("expected nonnegative integer composition vectors in Writer order")
    return np.ascontiguousarray(x, dtype=np.int16)


class Constraints:
    """Precompute requirements for the declared scans of a single query.

    Adducts are observations that must all be explained, not alternative
    interpretations of the same scan. Use a separate instance per hypothesis.
    Empty adducts disable that check. A missing or unknown entry marks the
    entire stream uncertain. The optional token table is V5's existing
    heavy-atom matrix in HEAVY order, with at most one heavy atom per token.
    """

    def __init__(
        self,
        adducts: Sequence[str | None] | None = (),
        *,
        single_halogen: bool = False,
        token_atoms: np.ndarray | None = None,
        max_len: int | None = None,
    ):
        if not isinstance(single_halogen, bool):
            raise ValueError("single_halogen must be boolean")
        self.single_halogen = single_halogen
        self.unknown = False
        self.need = {}
        self.min_total = 1
        if adducts is None or isinstance(adducts, str):
            adducts = (adducts,)
        for name in adducts:
            name = name.strip() if isinstance(name, str) else ""
            ad = parse_adduct(name) if _FORM.fullmatch(name) else None
            if ad is None:
                self.unknown = True
                continue
            # n*x + delta >= 0, coordinatewise. Positive carrier atoms can
            # offset losses. Require the resulting ion to contain an atom.
            for e, d in ad.delta:
                if d < 0:
                    i = ELEMENT_INDEX[e]
                    self.need[i] = max(self.need.get(i, 0), -(d // ad.n_mol))
            self.min_total = max(self.min_total, (-sum(d for _, d in ad.delta)) // ad.n_mol + 1)

        if (token_atoms is None) != (max_len is None):
            raise ValueError("token_atoms and max_len must be supplied together")
        self.missing = ()
        self.max_heavy = None
        if token_atoms is not None:
            atoms = np.asarray(token_atoms)
            if (
                atoms.ndim != 2
                or atoms.shape[1] != len(HEAVY)
                or not len(atoms)
                or atoms.dtype.kind not in "iuf"
                or not ((atoms == 0) | (atoms == 1)).all()
                or np.any(atoms.sum(1) > 1)
            ):
                raise ValueError("expected V5 single-heavy-atom token table")
            self.missing = tuple(ELEMENT_INDEX[HEAVY[i]] for i in np.flatnonzero(~atoms.any(axis=0)))
            self.max_heavy = _positive(max_len, "max_len") - 2  # BOS and EOS
            if self.max_heavy < 0:
                raise ValueError("decoder must have room for BOS and EOS")

    def flags(self, counts) -> np.ndarray:
        """Return one uint8 reason mask per nonempty formula, preserving order."""
        x = _rows(counts)
        total = x.sum(axis=1, dtype=np.int32)
        if np.any(total == 0):
            raise ValueError("empty neutral composition")
        flags = np.full(len(x), int(Reason.UNKNOWN_CARRIER) if self.unknown else 0, np.uint8)
        other = x[:, _OTHER].any(axis=1)
        flags[other] |= int(Reason.OTHER_ELEMENT)
        # A connected graph with N atoms requires at least N-1 bonds,
        # and each bond contributes twice its order to the total valence.
        excess = 2 + x @ _WEIGHT
        flags[~other & ((excess & 1) != 0)] |= int(Reason.ODD)
        flags[~other & (excess < 0)] |= int(Reason.CONNECTIVITY)
        if self.single_halogen:
            flags[np.count_nonzero(x[:, _HALOGENS], axis=1) > 1] |= int(Reason.MIXED_HALOGENS)
        deficit = total < self.min_total
        for i, need in self.need.items():
            deficit |= x[:, i] < need
        flags[deficit] |= int(Reason.ION_BALANCE)
        if self.missing:
            flags[x[:, self.missing].any(axis=1)] |= int(Reason.TOKEN_ABSENT)
        if self.max_heavy is not None:
            flags[total - x[:, ELEMENT_INDEX["H"]] > self.max_heavy] |= int(Reason.TOKEN_BUDGET)
        return flags

    def blocks(
        self, index: FormulaIndex, measured: float, *, chunk_size: int = 32768
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (counts, flags) for the entire window, including every exception."""
        if isinstance(index, _Lane):
            raise ValueError("use the full index to preserve both streams")
        for rows in index.writer_window(measured, chunk_size=chunk_size):
            yield rows, self.flags(rows)

    def lanes(self, index: FormulaIndex) -> tuple[FormulaIndex, FormulaIndex]:
        """Return ordinary and escape views for separate or deferred scoring.

        Both share the source index. Use query-specific adducts only for that
        query. To score both lanes immediately use select for one traversal.
        """
        if isinstance(index, _Lane):
            raise ValueError("cannot partition an already filtered stream")
        return _Lane(index, self, False), _Lane(index, self, True)


class _Lane(FormulaIndex):
    """Delegate interval enumeration to the source and inherit both rankers."""

    def __init__(self, index: FormulaIndex, rules: Constraints, escape: bool):
        self.source = index
        self.rules = rules
        self.escape = escape
        self.index_rows = index.index_rows
        self.probe_rows = index.probe_rows

    @property
    def max_count(self) -> int:
        return self.source.max_count

    def interval(self, low: float, high: float, *, chunk_size: int = 4096) -> Iterator[np.ndarray]:
        for rows in self.source.interval(low, high, chunk_size=chunk_size):
            keep = (self.rules.flags(rows) != 0) == self.escape
            if keep.any():
                yield rows if keep.all() else rows[keep]


class Menu(NamedTuple):
    routes: np.ndarray
    n_native: int
    n_ordinary: int
    escape_flags: np.ndarray
    eligible: tuple[int, int]
    scored: tuple[int, int]


class _Winners:
    """One lane's bounded top scores, shared across pages of a single traversal."""

    def __init__(self, slots: int):
        self.slots = slots
        self.eligible = self.scored = 0
        self.rows = np.empty((0, len(ELEMENTS)), np.int16)
        self.flags = np.empty(0, np.uint8)
        self.values = np.empty(0, np.float64)
        self.floor = -np.inf

    def offer(self, rows, flags, upper, ids, tail_lp, batch):
        self.eligible += len(ids)
        ids = ids[upper[ids] >= self.floor]
        ids = ids[np.argsort(-upper[ids], kind="stable")]
        for start in range(0, len(ids), batch):
            # Conditional log probabilities can only reduce the prefix score.
            # Preserve equality for deterministic lexicographic tie resolution.
            idx = ids[start : start + batch]
            idx = idx[upper[idx] >= self.floor]
            if not len(idx):
                break
            added = rows[idx]
            tail = np.asarray(tail_lp(added), np.float64)
            if tail.shape != (len(idx),) or np.any(tail > 0) or not np.isfinite(tail).all():
                raise ValueError("invalid conditional log probabilities")
            values = np.concatenate((self.values, upper[idx] + tail))
            if not np.isfinite(values).all():
                raise ValueError("nonfinite joint score")
            self.scored += len(idx)
            pool = np.concatenate((self.rows, added))
            take = np.lexsort((*pool.T[::-1], -values))[: self.slots]
            self.rows, self.values = pool[take], values[take]
            self.flags = np.concatenate((self.flags, flags[idx]))[take]
            if len(take) == self.slots:
                self.floor = self.values[-1]


def select(
    index: FormulaIndex,
    rules: Constraints,
    score,
    *,
    native=(),
    ordinary: int,
    escape: int,
    chunk_size: int = 32768,
    score_batch: int = 128,
) -> Menu:
    """Select exact per-stream winners in a single pass, preserving native slots.

    Both extra budgets are explicit and positive. Unfilled slots stay empty.
    The returned routes comprise native, ordinary and then escape rows. The
    eligible and scored pairs count ordinary and escape extras respectively.
    """
    primary = _Winners(_positive(ordinary, "ordinary"))
    uncertain = _Winners(_positive(escape, "escape"))
    batch = _positive(score_batch, "score_batch")
    chunk = _positive(chunk_size, "chunk_size")
    native = np.asarray(native)
    if native.shape == (0,):
        native = np.empty((0, len(ELEMENTS)), np.int16)
    native = _rows(native)
    prefix = np.asarray(score.prefix_lp, dtype=np.float64)
    if (
        prefix.ndim != 2
        or prefix.shape[0] != prefix.shape[1]
        or index.max_count >= len(prefix)
        or np.any(native >= len(prefix))
        or not np.isfinite(prefix).all()
        or np.any(prefix > 0)
    ):
        raise ValueError("invalid prefix table or out-of-range count class")
    key = np.dtype((np.void, native.itemsize * len(ELEMENTS)))
    keys = native.view(key).ravel()
    for rows, flags in rules.blocks(index, score.measured, chunk_size=chunk):
        new = ~np.isin(rows.view(key).ravel(), keys) if len(keys) else True
        upper = prefix[rows[:, 0], rows[:, 1]]
        primary.offer(rows, flags, upper, np.flatnonzero(new & (flags == 0)), score.tail_lp, batch)
        uncertain.offer(rows, flags, upper, np.flatnonzero(new & (flags != 0)), score.tail_lp, batch)
    return Menu(
        np.concatenate((native, primary.rows, uncertain.rows)),
        len(native),
        len(primary.rows),
        uncertain.flags,
        (primary.eligible, uncertain.eligible),
        (primary.scored, uncertain.scored),
    )
