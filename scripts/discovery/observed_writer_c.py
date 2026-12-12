"""Portable C completion from measured queries, a raw sweep and a mounted fragment bank."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from casmi.inverse import completion_calibration as calibration
from casmi.inverse import completion_raw, completion_raw_rank
from scripts.discovery.observed_bundle import require

WIDTH = 128


def seeds(sid, groups, score, route):
    """Best joint and strongest other native survivor within the attempted formulas."""
    out = np.full((len(route), 2), -1, np.int64)
    valid = np.flatnonzero((sid >= 0) & np.isin(groups, route))
    if len(valid):
        top = valid[score[valid].argmax()]
        for col, pos in enumerate([top, *valid[valid != top][:1]]):
            out[np.flatnonzero(route == groups[pos])[0], col] = sid[pos]
    return out


def prepare(search):
    """Retain only sufficient statistics of the full native catalogue per attempted inventory."""
    r, layout, z, menu = search.routes, search.layout, search.z, search.menu
    x = completion_raw.select(r)
    n = len(search.ids)
    ptr = np.searchsorted(x.owner, np.arange(n + 1))
    seed = np.full((len(x.group), 2), -1, np.int64)
    db = np.zeros((len(x.group), 6))
    require(z.shape == (layout.offsets[-1],) and menu.sid.shape == (n, WIDTH), "incorrect native sweep")
    for i in np.flatnonzero(np.diff(ptr)):
        sl = slice(*ptr[i : i + 2])
        a, b = layout.route_off[i : i + 2]
        active = layout.routes[a:b]
        pos = np.searchsorted(active, x.route[sl])
        require(np.array_equal(active[pos], x.route[sl]), "unknown attempted composition")
        prior = completion_raw_rank.evidence(
            z[slice(*layout.offsets[i : i + 2])], r.visible[active], r.probability[active]
        )
        seed[sl] = seeds(menu.sid[i], menu.groups[i], menu.scores[i], x.group[sl])
        for j, k in enumerate(pos, sl.start):
            scores = z[slice(*layout.slot[a + k : a + k + 2])]
            db[j] = (prior[k], len(scores), *calibration.describe(scores)[1:])
    return SimpleNamespace(seed=seed, db=db, ptr=ptr, owner=x.owner, group=x.group, budget=x.budget)


def observations(db, raw, splice, mass, duplicate):
    """Exactly calibration.observations after reducing the entire catalogue to five numbers."""
    from scipy.special import logsumexp

    n, z, peak, gap, entropy = db
    live = ~duplicate
    weights = completion_raw_rank.measures(mass, True)
    require(
        (weights[:, 0] > 0).all()
        and (weights[:, 1] >= weights[:, 0]).all()
        and weights[:, 1].sum() <= 1 + 1e-9,
        "invalid complement probability",
    )
    native = raw[live].astype(np.float64)
    adjusted = native + splice[live]
    q, _, _, new_gap, new_entropy = calibration.describe(adjusted)
    best = int(q.argmax())
    gen_z = logsumexp(native)
    coverage = min(1.0, weights[live, 0].sum())
    x = np.array(
        [
            gen_z - z,
            q[best] + gen_z - peak,
            peak,
            new_gap,
            gap,
            new_entropy - entropy,
            np.log1p(len(q)) - np.log1p(n),
            np.log1p(n),
            coverage,
            weights[live, 1].sum() - coverage,
            weights[duplicate, 1].sum(),
            splice[live][best],
            weights[live, 0][best],
        ]
    )
    require(np.isfinite(x).all(), "invalid learned evidence")
    return x, q


def price(db, raw, splice, mass, duplicate, cut, models):
    """Price both retained branches, with each branch relative to its own DB volume."""
    from scipy.special import expit

    source, retention = models
    priors = completion_raw_rank.PRIORS
    indexed = 1 - np.asarray(priors)
    out = np.full((2, len(raw)), -np.inf)
    for j, (prior, *summary) in enumerate(db):
        sl = slice(*cut[j : j + 2])
        fresh = ~duplicate[sl]
        if not (prior and fresh.any()):
            continue
        x, q = observations(summary, raw[sl], splice[sl], mass[sl], duplicate[sl])
        prediction = np.array([source.logits(x), expit(retention.logits(x))])
        event = np.stack([calibration.events(prediction, p) for p in priors])
        indexed += prior * (np.exp(event[:, 0]) - (1 - np.asarray(priors)))
        out[:, sl][:, fresh] = q + (np.log(prior) + event[:, 1])[:, None]
    require((indexed > 0).all() and np.isfinite(indexed).all(), "empty indexed mass")
    return out - np.log(indexed)[:, None]


class Projection:
    """Fold formula blocks into exact Structure tiles and scatter costs back into request order."""

    def __init__(self, req, scorer, tile=8192):
        self.owner = req.owner
        self.scorer = scorer
        self.buffer = np.empty((tile, 1152), np.uint8)
        self.used = 0
        self.pending = []
        self.output = [np.empty(0, np.float32)] * len(req.owner)

    def flush(self):
        if not self.used:
            return
        rows = np.concatenate([slots for _, slots, _ in self.pending])
        owners = np.repeat(
            [self.owner[j] for j, _, _ in self.pending], [len(slots) for _, slots, _ in self.pending]
        )
        costs = self.scorer(self.buffer[: self.used], owners, rows)
        start = 0
        for _, slots, dest in self.pending:
            dest[:] = costs[start : start + len(slots)]
            start += len(slots)
        self.pending.clear()
        self.used = 0

    def __call__(self, packed, result):
        for j, (slots, _) in result.items():
            self.output[j] = np.empty(len(slots), np.float32)
        first = 0
        while first < len(packed):
            stop = min(len(packed), first + len(self.buffer) - self.used)
            self.buffer[self.used : self.used + stop - first] = packed[first:stop]
            for j, (slots, _) in result.items():
                if not len(slots):
                    continue
                if first == 0 and stop == len(packed):
                    region = slice(None)
                else:
                    region = slice(*np.searchsorted(slots, [first, stop]))
                if len(slots[region]):
                    self.pending.append((j, slots[region] + (self.used - first), self.output[j][region]))
            self.used += stop - first
            first = stop
            if self.used == len(self.buffer):
                self.flush()

    def finish(self):
        self.flush()
        return np.concatenate(self.output) if self.output else np.empty(0, np.float32)


def rank(grid, req, ledger, raw, models):
    """Acquire the p15 prefix before re-pricing its exact addresses under training odds."""
    from casmi.inverse.local_drawings import trim

    n = len(req.ptr) - 1
    index = np.zeros((n, WIDTH), np.int32)
    native = np.zeros(index.shape, np.float32)
    before = np.full(index.shape, -np.inf)
    formula = np.zeros((*index.shape, 16), np.int32)
    require(raw.shape == ledger.slots.shape and np.isfinite(raw).all(), "invalid native projection")
    for i in range(n):
        a, b = req.ptr[i : i + 2]
        if a == b:
            continue
        cut = ledger.cut[a : b + 1]
        sl = slice(cut[0], cut[-1])
        slots = ledger.slots[sl]
        values = price(
            req.db[a:b],
            raw[sl],
            ledger.splice[slots],
            ledger.mass[sl],
            ledger.duplicate[slots],
            cut - cut[0],
            models,
        )
        valid = np.flatnonzero(np.isfinite(values[1]))
        top = valid[np.argsort(-values[1, valid], kind="stable")[:WIDTH]]
        dst = slice(0, len(top))
        index[i, dst] = slots[top] + 1
        native[i, dst] = raw[sl][top]
        before[i, dst] = values[0, top]
        group = req.group[a + np.searchsorted(cut[1:], cut[0] + top, side="right")]
        formula[i, dst] = grid.formula[group]
    selected, reverse = np.unique(np.r_[np.int32(0), index.ravel()], return_inverse=True)
    words, widths = trim(ledger.raw, ledger.off, selected[1:].astype(np.int64) - 1)
    return SimpleNamespace(
        raw=words,
        off=np.r_[0, widths.cumsum(dtype=np.int64)],
        index=reverse.ravel()[1:].reshape(index.shape).astype(np.int32),
        formula=formula,
        native=native,
        before=before,
        gain=np.zeros_like(before),
    )


def propose(root, pins, grid, search, scorer, inventory, workers):
    """Produce one spelling-independent C menu from the live measured state."""
    from scripts.discovery import analog_memory_portable_plan as planner
    from scripts.discovery import observed_writer_c_graph as graph

    folder = root / "completion"
    pin = pins["completion"]
    lex = planner.bank.fragments(folder, pin)
    req = prepare(search)
    plan = planner.plan(lex, grid, [search])
    values = planner.project(folder, pin, plan, scorer)
    projection = Projection(req, scorer)
    ledger = graph.build(lex, req, plan, values, inventory, workers, projection)
    native = projection.finish()
    require(native.shape == ledger.slots.shape, "incomplete native projection")
    return rank(grid, req, ledger, native, lex.models)
