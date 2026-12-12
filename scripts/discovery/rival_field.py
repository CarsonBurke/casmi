"""Exchange evidence between rival structures, preserving a formula's total odds.

Each edge contains signed log likelihood contrasts before nonlinear compression.
The partner distribution is an out-of-sample incumbent prediction. It never
uses answer position or acquisition-library identity. The update can move
probability between a generated structure and a catalogue structure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from casmi.eval.replay import require
from scripts.discovery import choice_model, origin_density, origin_tilt

ARMS = ("field", "native", "prior", "uniform", "unrestricted")
NAMES = ("native", "free", "prior")


def evidence(tape, fallback):
    """Keep whole-sequence preference and per-target preference separately."""
    n = tape["length"]
    require(
        n.shape == fallback.shape
        and n.ndim == 1
        and n.dtype.kind in "iu"
        and not np.isinf(fallback).any()
        and ((n == 0) | (n >= 2)).all(),
        "bad target axis",
    )
    raw = np.column_stack([tape[k] for k in NAMES]).astype(float)
    require(
        raw.shape == (len(n), 3)
        and np.isnan(raw[n == 0]).all()
        and np.isfinite(raw[n > 0]).all()
        and (raw[n > 0] <= 0).all(),
        "bad likelihood",
    )
    return np.column_stack([raw, raw / np.maximum(n[:, None], 1)]), (n > 0) & np.isnan(fallback)


@dataclass(frozen=True)
class Field:
    slots: np.ndarray
    start: np.ndarray
    group: np.ndarray
    owners: np.ndarray
    # The product of two ragged arrays needs one offset per receiving slot.
    edge_start: np.ndarray
    partners: np.ndarray
    contrasts: np.ndarray

    @classmethod
    def build(cls, owner, formula, x, valid):
        require(
            owner.ndim == 1
            and owner.shape == valid.shape
            and len(owner)
            and owner.dtype.kind in "iu"
            and owner[0] == 0
            and np.isin(np.diff(owner.astype(np.int64)), [0, 1]).all()
            and valid.dtype == bool
            and x.shape == (len(owner), 6)
            and np.isfinite(x[valid]).all(),
            "invalid competitor roster",
        )
        slots = np.flatnonzero(valid)
        if formula is None:
            # The unrestricted arm lets every supported candidate compete.
            code = owner[slots]
        else:
            require(
                formula.shape == (len(owner), 16)
                and formula.dtype.kind in "iu"
                and (formula[valid] >= 0).all()
                and formula[valid].any(1).all(),
                "missing composition",
            )
            _, code = np.unique(np.column_stack([owner[slots], formula[slots]]), axis=0, return_inverse=True)
            code = code.ravel()
        order = np.argsort(code, kind="stable")
        count = np.unique(code, return_counts=True)[1]
        # Singletons can neither change their own probability nor influence another slot.
        use = count > 1
        slots = slots[order][np.repeat(use, count)]
        count = count[use]
        start = count.cumsum() - count
        group = np.repeat(np.arange(len(start)), count)
        degree = count[group]
        edge_start = degree.cumsum() - degree
        src = np.repeat(np.arange(len(group)), degree)
        dst = start[group[src]] + np.arange(len(src)) - edge_start[src]
        # Store one row per channel. This keeps each weighted reduction contiguous.
        contrast = np.empty((x.shape[1], len(src)))
        for col, z in enumerate(x[slots].T):
            np.subtract(z[src], z[dst], out=contrast[col])
        np.arcsinh(contrast, out=contrast)
        contrast *= 0.5
        return cls(slots, start, group, owner[slots[start]], edge_start, dst, contrast)

    def weights(self, score):
        local = score[self.slots]
        require(np.isfinite(local).all(), "missing base")
        return np.exp(origin_tilt._normalized(local, self.start, self.group))

    def pool(self, p):
        require(
            p.shape == self.slots.shape
            and np.isfinite(p).all()
            and (p >= 0).all()
            and np.allclose(np.add.reduceat(p, self.start), 1, rtol=0, atol=1e-10),
            "invalid rival weights",
        )
        weights = p[self.partners]
        return np.column_stack([np.add.reduceat(gap * weights, self.edge_start) for gap in self.contrasts])

    @cached_property
    def uniform(self):
        return self.pool(1.0 / np.diff(np.r_[self.start, len(self.group)])[self.group])

    def local(self, use):
        select = use[self.owners]
        count = np.diff(np.r_[self.start, len(self.group)])[select]
        return select[self.group], count.cumsum() - count, np.zeros(count.sum(), dtype=np.int64)

    def train_and_apply(self, logits, truth, train, held, arms):
        """Train only on supervised comparisons. Apply without a chosen formula."""
        require(
            logits.ndim == 1
            and truth.shape == logits.shape
            and truth.dtype == bool
            and train.shape == held.shape
            and train.dtype == held.dtype == bool
            and not (train & held).any()
            and np.isfinite(logits).all(),
            "invalid partitions",
        )
        keep, starts, blocks = self.local(train)
        test, target_starts, target_blocks = self.local(held)
        base = logits[self.slots]
        contrasts = self.pool(self.weights(logits))
        updates, fits = {}, {}
        for name in arms:
            require(name in ARMS, "unknown arm")
            x = contrasts
            if name == "uniform":
                x = self.uniform
            elif name in ("native", "prior"):
                j = NAMES.index(name)
                x = x[:, [j, j + len(NAMES)]]
            # Every group has the same origin label. Fit one pooled slope.
            fitted = origin_tilt.fit(starts, blocks, base[keep], x[keep], truth[self.slots[keep]])
            prediction = origin_tilt.apply(fitted, target_starts, target_blocks, base[test], x[test])
            if len(prediction):
                new_mass = np.logaddexp.reduceat(prediction, target_starts)
                old_mass = np.logaddexp.reduceat(base[test], target_starts)
                drift = abs(new_mass - old_mass).max()
                require(drift < 1e-10, "formula mass drift")
            else:
                drift = 0.0
            updates[name] = prediction
            fits[name] = dict(model=asdict(fitted), drift=float(drift))
        return self.slots[test], updates, fits


def fields(menu, formula, tape):
    x, valid = evidence(tape, menu.fallback)
    return (
        (Field.build(menu.owner, formula, x, valid), ARMS[:-1]),
        (Field.build(menu.owner, None, x, valid), ARMS[-1:]),
    )


def crossfit(menu, designs, truth, family, inner, axis, active, fixed=None, cache=None):
    """Fit nested Direct offsets. Cache the base fit only for identical training rows."""
    owner = menu.owner
    require(
        family.shape == inner.shape == axis.shape == active.shape == menu.start.shape
        and active.dtype == bool
        and active.any()
        and not np.isin(family[~active], family[active]).any()
        and truth.dtype == bool
        and truth.shape == owner.shape
        and (np.add.reduceat(truth.astype(int), menu.start) <= 1).all()
        and tuple(a for _, stack in designs for a in stack) == ARMS,
        "invalid fit inputs",
    )
    counts = np.diff(np.r_[menu.start, len(owner)])
    out = {k: np.zeros(len(owner)) for k in ("direct", *ARMS)}
    seen = np.zeros(len(active), bool)
    fits = {}
    if cache is None:
        cache = {}

    def fit(selected):
        # The caller owns a single menu. Bind targets as well as membership.
        rows = selected[owner]
        target = truth[rows]
        key = (id(menu), selected.tobytes(), target.tobytes())
        if key not in cache:
            cache[key] = choice_model.fit(
                menu.x["direct"][rows],
                menu.outside["direct"][selected],
                origin_density._starts(counts, selected),
                target,
            )
        return cache[key]

    for label in np.unique(axis[active]):
        train, held, outer = origin_density._partition(family, axis, active, label)
        require(not seen[held].any(), "overlapping receiver")
        seen |= held
        beta = fit(train)
        if fixed is not None:
            certified = fixed[str(label)]
            ref = np.asarray(certified["weights"]["direct"])
            require(
                all(certified[k] == v for k, v in outer.items())
                and ref.shape == beta.shape
                and np.allclose(beta, ref, rtol=0, atol=1e-7),
                "Direct fit mismatch",
            )
            beta = ref
        base = np.zeros(len(owner))
        base[held[owner]] = origin_density._direct(menu, held[owner], beta)
        assigned = np.zeros(len(train), bool)
        inner_fits = {}
        for fold in np.unique(inner[train]):
            learn, receive, readout = origin_density._partition(family, inner, train, fold)
            require(not assigned[receive].any() and not (learn & held).any(), "inner overlap")
            assigned |= receive
            rows = receive[owner]
            base[rows] = origin_density._direct(menu, rows, fit(learn))
            inner_fits[str(fold)] = readout
        require(np.array_equal(assigned, train), "missing inner Direct prediction")
        for values in out.values():
            values[held[owner]] = base[held[owner]]
        params = {}
        for field, stack in designs:
            positions, updates, coef = field.train_and_apply(base, truth, train, held, stack)
            require(held[owner[positions]].all(), "nonreceiver update")
            for k, update in updates.items():
                out[k][positions] = update
            params.update(coef)
        fits[str(label)] = dict(outer=outer, inner=inner_fits, models=params)
    require(np.array_equal(seen, active) and all(np.isfinite(v).all() for v in out.values()), "missing score")
    return out, fits
