"""Summary of acquisition state and conserved ion evidence in physical formula order."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from casmi import chem
from casmi.compile_cache import grant
from casmi.inverse import observed_search as search
from casmi.inverse import observed_search_lattice as lattice
from scripts.discovery import observed_search_training as training
from scripts.discovery.refit_model_data import require

CONTEXT = (
    "scans",
    "precursors",
    "peaks",
    "positive",
    "protonated",
    "deprotonated",
    "sodium",
    "multimer",
    "charged",
    "neutral_mass",
)
WIDTH = len(CONTEXT)
CHANNELS = lattice.FEATURES


def context(batch):
    n = len(batch.owner_offsets) - 1
    q, ad, pmz = search.measurements(batch)
    names = batch._vocab
    degree = np.bincount(q, minlength=n)
    count = np.diff(batch.owner_offsets)
    charges = np.array([chem.parse_adduct(name).charge for name in names])
    mult = np.array([chem.parse_adduct(name).n_mol for name in names])
    sodium = np.array([dict(chem.parse_adduct(name).delta).get("Na", 0) > 0 for name in names])
    kinds = np.array(names)
    neutral = np.empty(len(q), np.float64)
    for a in np.unique(ad):
        z = ad == a
        neutral[z] = chem.parse_adduct(names[a]).neutral_mass(pmz[z])

    def avg(values):
        return np.bincount(q, weights=values, minlength=n) / degree

    return np.column_stack(
        (
            count,
            degree,
            np.diff(batch.peak_off[batch.owner_offsets]),
            avg(charges[ad] > 0),
            avg(kinds[ad] == "[M+H]+"),
            avg(kinds[ad] == "[M-H]-"),
            avg(sodium[ad]),
            avg(mult[ad] > 1),
            avg(np.abs(charges[ad]) > 1),
            avg(neutral),
        )
    ).astype("<f4")


@dataclass(frozen=True, slots=True)
class Scores:
    values: np.ndarray
    context: np.ndarray

    def validate(self, q, n):
        require(
            self.values.shape == (q, len(CHANNELS))
            and self.context.shape == (n, WIDTH)
            and self.context.dtype == self.values.dtype == np.float32
            and np.isfinite(self.values).all()
            and np.isfinite(self.context).all()
            and (self.values >= 0).all()
            and (self.values <= 1.00001).all(),
            "inconsistent spectrum response",
        )
        return self


def project(batch, grid, owner, group):
    evidence, counters = lattice.project(batch, grid, owner, group)
    value = Scores(evidence.astype("<f4"), context(batch))
    return value.validate(len(group), len(batch.owners)), counters


def workers():
    return min(8, grant())


def split_batches(batch, route_counts, work=2_000_000):
    """Partition owner-complete ranges by product-branch pairs."""
    extent = np.diff(batch.peak_off[batch.owner_offsets])
    cumulative = np.r_[0, np.cumsum(extent * route_counts, dtype=np.int64)]
    left = 0
    while left < len(route_counts):
        right = np.searchsorted(cumulative, cumulative[left] + work, side="right") - 1
        right = max(left + 1, int(right))
        yield left, right
        left = right


def incremental(panel, batch, grid, prior_counts):
    """Project only acquisition changes. Untouched rows are loaded from their parent."""
    changed = panel.counts > prior_counts
    require((panel.counts >= prior_counts).all(), "non-monotone acquisition scope")
    active = np.flatnonzero(changed)
    widths = np.diff(panel.routes.offsets)
    route = panel.routes
    select = np.repeat(active, widths[active])
    starts = np.r_[0, np.cumsum(widths[active])]
    result = Scores(
        np.empty((len(select), len(CHANNELS)), np.float32),
        np.empty((len(active), WIDTH), np.float32),
    )
    stats = np.zeros(3, np.int64)
    if not len(active):
        return result, stats
    measured = np.flatnonzero(panel.counts)
    local = np.searchsorted(measured, active)
    if not np.array_equal(measured, active):
        batch = training.take(batch, local)
    require(np.array_equal(np.diff(batch.owner_offsets), panel.counts[active]), "changed exposure")
    indices = np.flatnonzero(changed[route.owner])
    require(np.array_equal(select, route.owner[indices]), "altered order")
    compact = np.searchsorted(active, select)
    order = np.arange(len(active))

    def calculate(bounds):
        left, right = bounds
        sub = training.take(batch, order[left:right])
        r = slice(starts[left], starts[right])
        values, count = project(sub, grid, compact[r] - left, route.group[indices[r]])
        result.context[left:right] = values.context
        result.values[r] = values.values
        return count

    ranges = list(split_batches(batch, widths[active]))
    # Largest blocks first. Workers only write disjoint owner-complete intervals.
    pairs = np.r_[0, np.cumsum(widths[active] * np.diff(batch.peak_off[batch.owner_offsets]))]
    ranges.sort(key=lambda span: pairs[span[0]] - pairs[span[1]])
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        for counter in pool.map(calculate, ranges):
            stats += counter
    return result.validate(len(select), len(active)), stats


def merge(values, panel, delta, previous):
    """Rebuild a role in signed incidence order, including owners with zero branches."""
    previous_counts = np.zeros_like(panel.counts) if previous is None else previous.counts
    require((panel.counts >= previous_counts).all(), "non-monotone release")
    changed = panel.counts > previous_counts
    r = panel.routes
    rows = changed[r.owner]
    baseline = values is None
    context = np.zeros((len(changed), WIDTH), np.float32) if baseline else values.context.copy()
    evidence = np.empty((len(r.owner), len(CHANNELS)), np.float32)
    delta.validate(int(rows.sum()), int(changed.sum()))
    context[changed] = delta.context
    evidence[rows] = delta.values
    require(not baseline or rows.all(), "missing prior branch")
    if not baseline:
        old = previous.routes
        keep = ~changed[old.owner]
        require(
            np.array_equal(previous.ids, panel.ids)
            and np.array_equal(old.owner[keep], r.owner[~rows])
            and np.array_equal(old.group[keep], r.group[~rows]),
            "other acquisition or formula order",
        )
        evidence[~rows] = values.values[keep]
    return Scores(evidence, context).validate(len(r.owner), len(changed))
