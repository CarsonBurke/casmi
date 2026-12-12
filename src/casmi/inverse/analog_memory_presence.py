"""One missing-identity event among competing sources on each measured formula.

The evidence model is called once for each exposed drawing. Column order is
catalogue, completion, hydrogen relocation, cross-formula proposal. A source
with no exposed positions has no right to distribute its unavailable mass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

POLICIES = (
    "db",
    "c",
    "w",
    "cw",
    "all",
    "split",
    "raw",
    "shared",
    "conditional",
    "free",
    "db_measure",
    "measure",
)


def _sum(x, axis):
    """Log mass, returning zero log units for an empty anchor set."""
    live = np.isfinite(x).any(axis)
    return np.where(live, logsumexp(x, axis=axis), 0.0)


def _grouped(x, code, n):
    """Unnormalized log mass of each (owner, formula). Padding has zero probability."""
    out = np.full(n, -np.inf)
    np.maximum.at(out, code, x)
    active = np.isfinite(out)
    shift = np.where(active, out, 0.0)
    mass = np.bincount(code.ravel(), weights=np.exp(x - shift[code]).ravel(), minlength=n)
    out[active] += np.log(mass[active])
    return out


@dataclass(slots=True)
class Classes:
    """Sparse tie resolution for a fixed axis of available metric identities."""

    blocked: np.ndarray
    repeated: np.ndarray
    starts: np.ndarray
    classes: np.ndarray

    @classmethod
    def build(cls, aliases, width):
        if aliases.dtype.kind != "i" or width <= 0 or aliases.size % width:
            raise ValueError("invalid aliases")
        raw = aliases.reshape(-1, width).astype(np.int64)
        live = np.flatnonzero(raw >= 0)
        val = raw.ravel()[live]
        radix = int(val.max(initial=0)) + 1
        if radix > np.iinfo(np.int64).max // max(1, len(raw)):
            raise OverflowError("unrepresentable metric keys")
        codes = (live // width) * radix + val
        order = np.argsort(codes, kind="stable")
        tied = codes[order[1:]] == codes[order[:-1]]
        repeated = order[np.r_[False, tied] | np.r_[tied, False]] if len(order) else order
        keys = codes[repeated]
        starts = np.r_[0, 1 + np.flatnonzero(keys[1:] != keys[:-1])] if len(keys) else np.empty(0, np.int64)
        classes = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(keys)]))
        return cls(aliases < 0, live[repeated], starts, classes)

    def conditioned(self, code):
        """Restrict pre-physical ties to identical elemental vectors.

        Two charge states may share a metric identity while competing on
        separate formulas. They lose the nonwinning proposal only on issue.
        """
        if not len(self.repeated):
            return self
        labels = code.ravel()[self.repeated]
        if np.array_equal(labels, labels[self.starts][self.classes]):
            return self
        order = np.lexsort((labels, self.classes))
        same = (np.diff(labels[order]) == 0) & (np.diff(self.classes[order]) == 0)
        starts = np.r_[0, 1 + np.flatnonzero(~same)]
        classes = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))
        return Classes(self.blocked, self.repeated[order], starts, classes)

    def distinct(self, values):
        """Highest updated price per key, with the first physical occurrence winning ties."""
        if values.shape != self.blocked.shape:
            raise ValueError("incompatible metric axis")
        y = np.array(values, dtype=np.float64, order="C")
        y[self.blocked] = -np.inf
        if len(self.repeated):
            values = y.ravel()[self.repeated]
            top = np.maximum.reduceat(values, self.starts)
            index = np.arange(len(values))
            winner = np.minimum.reduceat(
                np.where(values == top[self.classes], index, len(values)), self.starts
            )
            y.ravel()[self.repeated[index != winner[self.classes]]] = -np.inf
        return y


class Inventory:
    """Observed source exposures shared across interventions on a single reader."""

    def __init__(self, prior, before, alias, index, gain, increment):
        n, w = prior.shape
        if not (
            n
            and w
            and before.shape == alias.shape == (n, 3 * w)
            and gain.shape == (n, w)
            and index.shape == (n, 4 * w)
            and index.dtype.kind in "iu"
            and increment.ndim == 1
            and len(increment)
            and increment[0] == 0
            and index.min() >= 0
            and index.max() < len(increment)
            and np.isfinite(increment).all()
            and np.isfinite(gain).all()
            and (gain >= 0).all()
            and np.array_equal(np.isfinite(prior), index[:, :w] > 0)
            and np.isneginf(prior[index[:, :w] == 0]).all()
            and np.all((index[:, w:] > 0) | np.isneginf(before))
            and not np.isnan(before).any()
            and not np.isposinf(before).any()
        ):
            raise ValueError("inconsistent physical inventory")
        # Formula codes must be distinct across owners. Code zero never carries a score.
        owners = np.nonzero(index)[0]
        identity = index[index != 0]
        last = np.zeros(len(increment), np.int64)
        last[identity] = owners
        if np.any(last[identity] != owners):
            raise ValueError("shared code across owners")
        self.n, self.w, self.size = n, w, len(increment)
        self.index = index
        self.increment = increment[index]
        self.gain = gain
        self.before = before
        self.within = Classes.build(alias, w)
        self.cross = Classes.build(alias, 3 * w)
        self.anchor = _sum(prior, 1)
        self.valid = np.isfinite(prior)
        self.offered = self.within.distinct(before)
        self.volume = _sum(self.offered.reshape(n, 3, w), 2)
        present = np.bincount(index[:, :w].ravel(), minlength=self.size) > 0
        present[0] = False
        self.present = present
        self.measured = present[index[:, w:]]
        ids = index[:, w:]
        # Per-formula mass credited once even when two routes reconstruct one molecule.
        available = _grouped(self.cross.conditioned(ids).distinct(before), ids, self.size)
        within = self.within.conditioned(ids).distinct(before)
        strongest = np.maximum.reduce(
            [
                _grouped(b, c, self.size)
                for b, c in zip(np.split(within, 3, axis=1), np.split(ids, 3, axis=1), strict=True)
            ]
        )
        self.budget = np.zeros(self.size)
        funded = np.isfinite(available) & present
        self.budget[funded] = strongest[funded] - available[funded]
        if np.any(self.budget > 1e-10):
            raise ArithmeticError("unjustified novelty mass")

    def price(self, db, delta):
        n, w = self.n, self.w
        if not (
            db.shape == (n, w)
            and np.array_equal(np.isfinite(db), self.valid)
            and np.isneginf(db[~self.valid]).all()
            and delta.shape == self.before.shape
            and np.isfinite(delta).all()
        ):
            raise ValueError("changed reader observations")
        physical = self.before + delta
        after = self.within.distinct(physical)
        free = physical + self.anchor[:, None]
        post = self.volume - _sum(after.reshape(n, 3, w), 2) + _sum(db, 1)[:, None]
        usual = physical + np.repeat(post, w, axis=1)
        usual[:, :w] = free[:, :w]

        def select(name):
            return self.cross.distinct(np.where(np.repeat([c in name for c in "chw"], w), usual, -np.inf))

        empty = np.full_like(free, -np.inf)
        ordinary = self.cross.distinct(usual)
        with_gain = usual.copy()
        with_gain[:, 2 * w :] += self.gain
        raw = self.cross.distinct(with_gain)
        shared = np.where(self.measured, free + self.budget[self.index[:, w:]], usual)
        shared[:, 2 * w :] += self.gain
        shared = self.cross.distinct(shared)
        unified = np.column_stack((db, shared))
        # Conditional comparison. Preserve each nonempty catalogue formula's physical
        # volume exactly. Outside the measured roster leave the writer's own mass.
        anchor = _grouped(db, self.index[:, :w], self.size)
        combined = _grouped(unified, self.index, self.size)
        correction = np.zeros(self.size)
        live = self.present
        correction[live] = anchor[live] - combined[live]
        free[:, 2 * w :] += self.gain
        options = (
            empty,
            select("c"),
            select("w"),
            select("cw"),
            ordinary,
            ordinary - np.log(3.0),
            raw,
            shared,
            None,
            self.cross.distinct(free),
            empty,
            None,
        )
        for name, novel in zip(POLICIES, options, strict=True):
            if name == "conditional":
                yield name, unified + correction[self.index]
            elif name == "measure":
                yield name, unified + self.increment
            elif name == "db_measure":
                yield name, np.column_stack((db, empty)) + self.increment
            else:
                yield name, np.column_stack((db, novel))
