"""Expand measured precursor ions into a ragged inventory of physical formula groups.

Selection is a union of indexed mass intervals. Scoring is a different operation.
For each admitted formula we marginalize the alternative channels of each distinct
measurement, including channels that did not originally retrieve the formula.
This keeps the energy continuous across assignment and window boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from casmi.chem import ELEMENT_INDEX, parse_adduct
from casmi.physics import precursor_iso_ppm as isotope

# The isomer index contains four historical two-representative aliases.
# Each pair describes one answer key. See docs/data.md, isomers / job 19925.
ALIASES = np.array(
    [[32661968, 32662086], [32662088, 32662240], [37652557, 37652610], [37652676, 37653091]], dtype=np.int64
)


def exclusions(removed, aliases=ALIASES):
    """Return all disallowed physical rows, closing the mask over equivalent rows."""
    rows = np.asarray(removed, dtype=np.int64)
    if rows.ndim != 1 or np.any(rows < 0):
        raise ValueError("invalid excluded positions")
    return np.unique(np.r_[rows, aliases[:, 1], aliases[np.isin(aliases, rows).any(1), 0]])


@dataclass(frozen=True, slots=True, eq=False)
class Inventory:
    mass: np.ndarray
    formula: np.ndarray
    off: np.ndarray
    reps: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Routes:
    """One row per owner/formula in physical order with no per-structure expansion.

    Probability is conditional on a represented inventory being correct. Unknown
    marks no visible inventory. This is not a posterior on an answer being present.
    """

    owner: np.ndarray
    group: np.ndarray
    start: np.ndarray
    size: np.ndarray
    visible: np.ndarray
    evidence: np.ndarray
    probability: np.ndarray
    declared: np.ndarray
    narrow: np.ndarray
    distance: np.ndarray
    channels: np.ndarray
    unknown: np.ndarray

    @property
    def active(self):
        return self.visible > 0

    @property
    def offsets(self):
        return np.r_[0, np.bincount(self.owner, minlength=len(self.unknown)).cumsum()]

    def select(self, cost, *, exponent=1.0):
        """Smallest prefix reaching a work target, without splitting any formula.

        At exponent one, order by estimated mass captured per candidate scored.
        At exponent zero, order by marginal formula probability. Use the actual
        count of retained representative comparisons when comparing policies.
        """
        if not 0 <= exponent <= 1 or not np.isfinite(cost) or cost < 0:
            raise ValueError("invalid selection budget")
        live = np.flatnonzero(self.active)
        priority = self.probability[live] / self.visible[live] ** exponent
        ix = live[np.lexsort((self.group[live], -priority, self.owner[live]))]
        cum = self.visible[ix].cumsum(dtype=np.int64)
        before = cum - self.visible[ix]
        starts = np.flatnonzero(np.r_[True, np.diff(self.owner[ix]) != 0]) if len(ix) else ix
        base = np.repeat(before[starts], np.diff(np.r_[starts, len(ix)]))
        keep = np.zeros(len(self.owner), bool)
        keep[ix] = before - base < cost
        return keep

    def layout(self, keep=None):
        """Return kept incidence indices, compact formula IDs and visible starts."""
        selected = self.active if keep is None else self.active & keep
        indices = np.flatnonzero(selected)
        _, witnesses, groups = np.unique(self.group[indices], return_index=True, return_inverse=True)
        off = np.r_[0, self.visible[indices[witnesses]].cumsum(dtype=np.int64)]
        return indices, groups.ravel().astype(np.int64), off

    def check(self, n):
        length = len(self.owner)
        if any(getattr(self, f.name).shape != (n if f.name == "unknown" else length,) for f in fields(self)):
            raise ValueError("different physical axes")
        if (
            np.any(self.owner < 0)
            or np.any(self.owner >= n)
            or np.any(self.group < 0)
            or np.any(self.start < 0)
            or np.any(self.visible < 0)
            or np.any(self.visible > self.size)
            or np.any(np.diff(self.owner) < 0)
            or np.any((np.diff(self.owner) == 0) & (np.diff(self.group) <= 0))
            or not np.isfinite(self.evidence).all()
            or not np.isfinite(self.probability).all()
            or np.any(self.probability[self.active] <= 0)
            or np.any(self.probability[~self.active] != 0)
            or not np.allclose(
                np.bincount(self.owner, weights=self.probability, minlength=n) + self.unknown,
                1.0,
                rtol=1e-10,
                atol=1e-12,
            )
        ):
            raise ValueError("inconsistent physical routes or probabilities")


@dataclass(frozen=True, slots=True)
class Channel:
    adduct: str
    shift: float
    log_prior: float
    element: str = ""
    required: int = 0

    def allowed(self, formula):
        if not self.required:
            return np.ones(len(formula), bool)
        ad = parse_adduct(self.adduct)
        # Isotope choices require atoms in the ion, including any carrier.
        return (
            formula[:, ELEMENT_INDEX[self.element]].astype(np.int32) * ad.n_mol
            + dict(ad.delta).get(self.element, 0)
        ) >= self.required


@lru_cache(maxsize=64)
def channels(adduct):
    """Declared M0, carrier reassignment, and exact isotope-resolved precursor picks.

    Alternative prior odds are the existing Stage-1 engineering prior. They are
    not estimated error frequencies. Divide each family's odds over its channels.
    """
    ion = parse_adduct(adduct)
    if ion is None or not ion.charge or ion.n_mol < 1:
        raise ValueError("unsupported carrier")
    result = [Channel(adduct, 0.0, 0.0)]
    if ion.n_mol == abs(ion.charge) == 1:
        radical = "[M]+" if ion.charge > 0 else "[M]-"
        if radical != adduct:
            result.append(Channel(radical, 0.0, -6.0))
        others = (
            ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+")
            if ion.charge > 0
            else ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
        )
        swaps = [k for k in others if k != adduct]
        result += [Channel(k, 0.0, -6.0 - np.log(len(swaps))) for k in swaps]
    result.extend(
        (
            Channel(adduct, isotope.DM_C13, -7.5, "C", 1),
            Channel(adduct, isotope.DM_C13_2, -8.25, "C", 2),
            Channel(adduct, isotope.DM_CL37, -6.0 - np.log(3.0), "Cl", 1),
            Channel(adduct, isotope.DM_BR81, -6.0 - np.log(3.0), "Br", 1),
            Channel(adduct, isotope.DM_S34, -6.0 - np.log(3.0), "S", 1),
        )
    )
    return tuple(result)


def intervals(mass, centers, ppm=20.0, floor=0.004):
    width = np.maximum(centers * (ppm * 1e-6), floor)
    lo = np.searchsorted(mass, centers - width)
    hi = np.searchsorted(mass, centers + width, side="right")
    lengths = hi - lo
    j = np.repeat(np.arange(len(centers)), lengths)
    return j, np.arange(len(j)) + (hi - lengths.cumsum())[j]


def measurements(batch):
    """A repeated CE on the same reported adduct and mass is one precursor observation."""
    q = np.repeat(np.arange(len(batch.owner_offsets) - 1), np.diff(batch.owner_offsets))
    pmz = batch.precursor_mz
    ad = batch.adduct_id
    if (
        pmz.ndim != 1
        or q.shape != pmz.shape
        or ad.shape != pmz.shape
        or not np.isfinite(pmz).all()
        or np.any(pmz <= 0)
        or np.any(ad < 0)
        or np.any(ad >= len(batch._vocab))
    ):
        raise ValueError("invalid precursor axis")
    order = np.lexsort((pmz, ad, q))
    q, ad, pmz = q[order], ad[order], pmz[order]
    keep = np.r_[True, (np.diff(q) != 0) | (np.diff(ad) != 0) | (np.diff(pmz) != 0)]
    return q[keep], ad[keep], pmz[keep]


def retrieve(grid, q, ad, pmz, names):
    """Collect all physical intervals with exact charge, multiplicity and shift."""
    codes, channels_seen = [], []
    for a in np.unique(ad):
        origin = np.flatnonzero(ad == a)
        for c, ch in enumerate(channels(names[a])):
            carrier = parse_adduct(ch.adduct)
            centers = carrier.neutral_mass(pmz[origin]) - ch.shift / carrier.n_mol
            local, g = intervals(grid.mass, centers)
            allowed = ch.allowed(grid.formula[g])
            rows = origin[local[allowed]]
            codes.append(q[rows] * len(grid.mass) + g[allowed])
            channels_seen.append(np.full(len(rows), 1 << c, np.uint16))
    unique, inverse = np.unique(np.concatenate(codes), return_inverse=True)
    flags = np.zeros(len(unique), np.uint16)
    np.bitwise_or.at(flags, inverse.ravel(), np.concatenate(channels_seen))
    return *np.divmod(unique, len(grid.mass)), flags


def evidence(grid, owner, group, q, ad, pmz, names):
    """Log opinion pool over unique reported pairs. Marginalize within each pair."""
    n = q.max() + 1
    off = np.r_[0, np.bincount(owner, minlength=n).cumsum()]
    lengths = (off[1:] - off[:-1])[q]
    measurement = np.repeat(np.arange(len(q)), lengths)
    position = np.arange(len(measurement)) + (off[q + 1] - lengths.cumsum())[measurement]
    score = np.zeros(len(group))
    distance = np.full(len(group), np.inf)
    narrow = np.zeros(len(group), bool)
    for a in np.unique(ad):
        i = np.flatnonzero(ad[measurement] == a)
        lookup = position[i]
        idx = group[lookup]
        mass = grid.mass[idx]
        formula = grid.formula[idx]
        observed = pmz[measurement[i]]
        center = parse_adduct(names[a]).neutral_mass(observed)
        err = np.abs(mass - center)
        np.minimum.at(distance, lookup, err / np.maximum(3e-6 * center, 0.001))
        np.logical_or.at(narrow, lookup, err <= np.maximum(5e-6 * center, 0.001))
        ll = np.full(len(i), -np.inf)
        prior = np.full(len(i), -np.inf)
        for ch in channels(names[a]):
            carrier = parse_adduct(ch.adduct)
            predicted = carrier.ion_mz(mass) + ch.shift / abs(carrier.charge)
            weight = np.where(ch.allowed(formula), ch.log_prior, -np.inf)
            np.logaddexp(prior, weight, out=prior)
            np.logaddexp(ll, weight + isotope.log_p_ppm(observed, predicted), out=ll)
        np.add.at(score, lookup, ll - prior)
    return score / np.bincount(q)[owner], distance, narrow


def enumerate_routes(batch, grid, banned):
    n = len(batch.owner_offsets) - 1
    q, ad, pmz = measurements(batch)
    owner, group, flags = retrieve(grid, q, ad, pmz, batch._vocab)
    ll, distance, narrow = evidence(grid, owner, group, q, ad, pmz, batch._vocab)
    start, size = grid.off[group].astype(np.int64), grid.reps[group].astype(np.int32)
    visible = size - (np.searchsorted(banned, start + size) - np.searchsorted(banned, start))
    weight = visible * np.exp(ll)
    normalizer = np.bincount(owner, weights=weight, minlength=n)
    probability = np.divide(weight, normalizer[owner], out=np.zeros_like(weight), where=normalizer[owner] > 0)
    routes = Routes(
        owner.astype(np.int32),
        group.astype(np.int32),
        start,
        size,
        visible.astype(np.int32),
        ll,
        probability,
        (flags & 1) != 0,
        narrow,
        distance,
        flags,
        normalizer == 0,
    )
    routes.check(n)
    return routes
