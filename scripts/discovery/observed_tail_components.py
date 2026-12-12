"""In-memory reader of 39916 unanchored components for raw paired interventions.

The source incidence rows in this interface are authenticated by their original
loaders. Marker ids, powers, candidate identities and acquisition owners retain
the original ungraded 39332 physical order. Filtering `eligible` affects all
three mass displacements together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.discovery import observed_tail_contrast_audit as raw
from scripts.discovery.refit_model_data import require

# Aggregate parity from 39916. Number of components and joint memberships at
# the three matched windows prior to stricter shoulder eligibility.
COUNTS = {
    "history": (52758, 273274, 133950, 123212),
    "prospective": (402498, 1477736, 780524, 724571),
}


@dataclass(frozen=True, slots=True, eq=False)
class Components:
    axis: np.ndarray
    mark: np.ndarray
    eligible: np.ndarray
    active: np.ndarray
    anchored: np.ndarray
    core: np.ndarray


def markers(ids, n, batch):
    """Stable minimum physical occurrence and all-mark displacement eligibility."""
    i = np.flatnonzero(ids >= 0).astype(np.int32)
    label = ids[i]
    first = np.full(n, len(ids), np.int32)
    np.minimum.at(first, label, i)
    require((first < len(ids)).all() and (np.diff(first) > 0).all(), "invalid component identity")
    parent = batch.precursor_mz[np.searchsorted(batch.peak_off[1:], i, side="right")]
    m = batch.mz[i]
    eligible = np.ones(n, bool)
    valid = (m > raw.windows.SHIFT) & (m + raw.windows.SHIFT <= parent - 0.55)
    eligible[label[~valid]] = False
    return first, eligible


def build(role, v, two, inc, *, x=None, batch=None, owners=None):
    """Project the exact history or prospective products menu, including null windows."""
    require(role in COUNTS and v.source.role == role and v.source.policy == "products", "other menu")
    if x is None:
        require(batch is None and owners is None, "incomplete supplied physical source")
        x, batch, owners = raw.prior.observations.observed(role)
    require(
        batch is not None
        and np.array_equal(v.source.owners, owners)
        and np.array_equal(x.peaks, batch.peak_off)
        and np.array_equal(inc.base_occurrences, x.retained[v.owner])
        and np.array_equal(inc.bridge.index, v.index[inc.origin])
        and (np.diff(inc.origin) >= 0).all(),
        "crossed acquisition or component axis",
    )
    _, diag, info = raw.calibration.load(raw.CALIBRATION, role)
    require(raw.metadata.sha(np.diff(x.scans)) == info["axes"]["scans"], "unbound calibration scans")
    carriers = raw.prior.tag.observations._adducts(batch._vocab)[batch.adduct_id]
    ids, axis, ptr, links, _ = raw.plan(x, batch, carriers)
    mark, eligible = markers(ids, axis[-1], batch)
    values = raw._measurements(batch, carriers, diag)
    reach = raw.windows.SHIFT + 5e-6 * values[:, 0] + 0.00001 + np.abs(values[:, 2])
    require(
        np.all((ids < 0) | (reach < np.maximum(0.020, 50e-6 * values[:, 1]))),
        "missing mass range for displaced component",
    )
    base = raw._incidence(v, two, inc.base_occurrences, v.isotope, v.channel, values)
    added = raw._incidence(inc.bridge, inc.two, inc.occurrences, inc.isotope, inc.channel, values)
    starts = np.searchsorted(inc.origin, np.arange(len(v.owner) + 1))
    demand = np.zeros_like(v.index)
    delta = (np.diff(inc.bridge.hit_off) + np.diff(inc.two.off)).reshape(inc.bridge.index.shape)
    np.add.at(demand, inc.origin, delta)
    core, active, anchored = raw.contrast(
        x.peaks[x.scans],
        v.owner,
        v.position,
        ids,
        axis,
        ptr,
        links,
        values,
        starts,
        base,
        added,
        int(demand.max()),
    )
    counts = (len(mark), *(np.count_nonzero(active & bit) for bit in (4, 8, 16)))
    require(counts == COUNTS[role], "changed 39916 support")
    require(not core[v.source.groups < 0].any() and not np.any(anchored & ~active), "invalid support")
    return Components(axis, mark, eligible, active, anchored, core)
