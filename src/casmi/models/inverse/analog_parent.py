"""Measured parent equations, exact disjoint agreement and private acquisition.

Only admitted representative addresses enter parent grouping. Each equation is
a physical parent and a signed composition displacement. A query may share its
expansion with another query but never its score or source votes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logit, logsumexp

from casmi.inverse import analog_memory_quartets, convergent, convergent_rank, convergent_support
from casmi.inverse import local_parent as law
from casmi.inverse import local_spans

LOG_ODDS = float(logit(446 / 18038))
WIDTH = len(law.SHIFT)


@dataclass(frozen=True, slots=True)
class Routes:
    sid: np.ndarray
    first: np.ndarray
    width: np.ndarray
    shift: np.ndarray
    evidence: np.ndarray
    ptr: np.ndarray

    @property
    def owners(self):
        return np.repeat(np.arange(len(self.ptr) - 1, dtype=np.int32), np.diff(self.ptr))


def routes(admitted, grid, projection):
    """Invert observed channels only. An unsupported or empty composition keeps its owner."""
    parents = law.inventory(grid, admitted, projection.banned)
    parts = []
    counts = np.zeros(len(projection), np.int32)
    for x in law.routes(grid, parents, projection.observed, projection.batch, depth=128):
        counts += np.bincount(x.owner[x.branch], minlength=len(counts)).astype(np.int32)
        parts.append((parents.off[x.parent].astype(np.int32), x.costs.astype(np.int32),
                      x.shift.astype(np.int16), x.evidence[x.branch].astype(np.float32)))
    if not parts:
        parts = [tuple(np.empty(0, d) for d in (np.int32, np.int32, np.int16, np.float32))]
    return Routes(parents.sid, *(np.concatenate(a) for a in zip(*parts, strict=True)), np.r_[0, counts.cumsum()])


def spans(plans, tile):
    """Group queries sharing parent rows across all requested panels for one Structure call."""
    active = []
    for p in plans:
        # A displacement can recur for one parent across many owners. Mark its interval once.
        use = np.zeros(len(p.sid) + 1, np.int32)
        np.add.at(use, p.first, 1)
        np.add.at(use, p.first + p.width, -1)
        active.append(np.flatnonzero(use[:-1].cumsum() > 0))
    physical = np.unique(np.concatenate([p.sid[i] for p, i in zip(plans, active, strict=True)]))
    if not len(physical):
        return physical, None
    groups = []
    row_base = q_base = 0
    for p, i in zip(plans, active, strict=True):
        column = np.zeros(len(p.sid), np.int32)
        column[i] = np.searchsorted(physical, p.sid[i])
        groups.append((column, row_base + p.first, p.width, q_base + p.owners))
        q_base += len(p.ptr) - 1
        row_base += len(column)
    args = (np.concatenate(a) for a in zip(*groups, strict=True))
    return physical, local_spans.index(*args, q_base, len(physical), tile)


def _top(score, candidates, k):
    if len(candidates) > k:
        values = score[candidates]
        candidates = candidates[values >= np.partition(values, -k)[-k]]
    return candidates[np.argsort(-score[candidates], kind="stable")[:k]]


def nominate(plan, values, skeleton, natural):
    """Choose a 16+8 equation prefix and 512+256 distinct-skeleton expansion independently."""
    off = np.r_[0, plan.width.cumsum()]
    if values.shape != (off[-1],) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("missing parent scores")
    if skeleton.shape != natural.shape or skeleton.shape != plan.sid.shape:
        raise ValueError("different admission addresses")
    count = np.zeros(len(plan.ptr) - 1, np.int32)
    singleton = np.zeros_like(count)
    selected = []
    for i, (a, b) in enumerate(zip(plan.ptr[:-1], plan.ptr[1:], strict=True)):
        if a == b:
            continue
        start = off[a]
        routes = np.repeat(np.arange(a, b), plan.width[a:b])
        score = values[start : off[b]]
        slot = np.arange(len(score)) + (plan.first[routes] - off[routes] + start)
        precursor = plan.evidence[routes]
        combined = score + precursor
        np_only = natural[slot]
        wide, _ = convergent.choose(combined, skeleton[slot], np_only, 512, 256)
        primary = _top(combined, np.arange(len(score)), 16)
        np_only[primary] = False
        narrow = np.r_[primary, _top(combined, np.flatnonzero(np_only), 8)]
        count[i], singleton[i] = len(wide), len(narrow)
        chosen = np.r_[wide, narrow]
        key = convergent.physical(plan.sid[slot[chosen]], plan.shift[routes[chosen]], WIDTH)
        selected.append((key, score[chosen], precursor[chosen], np.arange(len(chosen)) < len(wide)))
    if not selected:
        selected.append(tuple(np.empty(0, d) for d in (np.int64, np.float32, np.float32, bool)))
    key, score, evidence, broad = (np.concatenate(x) for x in zip(*selected, strict=True))
    return dict(
        code=key[broad], score=score[broad], evidence=evidence[broad], ptr=np.r_[0, count.cumsum()],
        narrow_code=key[~broad], narrow_evidence=evidence[~broad], narrow_ptr=np.r_[0, singleton.cumsum()],
    )


def combine(nominations, admitted, classes):
    """Join physical expansions without merging masks or owner evidence."""
    rows = {}
    for key in nominations[0]:
        arrays = [item[key] for item in nominations]
        rows[key] = np.r_[0, np.concatenate([np.diff(a) for a in arrays]).cumsum()] if key.endswith("ptr") else np.concatenate(arrays)
    physical = np.union1d(rows["code"], rows["narrow_code"])
    sid, shift = np.divmod(physical, WIDTH)
    at = np.searchsorted(admitted, sid)
    if len(at) and (at[-1] >= len(admitted) or not np.array_equal(admitted[at], sid)):
        raise ValueError("unadmitted parent equation")
    for prefix in ("", "narrow_"):
        rows[prefix + "eq"] = np.searchsorted(physical, rows.pop(prefix + "code")).astype(np.int32)
    rows.update(sid=sid.astype(np.int32), shift=shift.astype(np.int16), skeleton=classes[at])
    return rows


@njit(cache=True, nogil=True)
def _incidence(ptr, eq, graph_ptr, slots):
    size = 0
    for e in eq:
        size += graph_ptr[e + 1] - graph_ptr[e]
    key = np.empty(size, np.int64)
    requests = np.empty(size, np.int32)
    pos = 0
    for owner in range(len(ptr) - 1):
        for r in range(ptr[owner], ptr[owner + 1]):
            for k in range(graph_ptr[eq[r]], graph_ptr[eq[r] + 1]):
                key[pos] = owner * (1 << 32) + slots[k]
                requests[pos] = r
                pos += 1
    return key, requests


@njit(cache=True, nogil=True)
def _votes(offsets, req, eq, score, skeleton, legal):
    result = np.empty(len(offsets) - 1, np.int32)
    for i in range(len(result)):
        support = req[offsets[i] : offsets[i + 1]]
        if len(support) > 1:
            graph = eq[support]
            count, _ = convergent_support.count(skeleton[graph], score[support], legal[graph])
            result[i] = count[-1]
        else:
            result[i] = len(support)
    return result


def agreements(rows, products):
    """Price verified owner-product classes using every original legal sibling count."""
    ptr, slots, legal = products["ptr"], products["slots"], products["legal"]
    broad, broad_req = _incidence(rows["ptr"], rows["eq"], ptr, slots)
    narrow, narrow_req = _incidence(rows["narrow_ptr"], rows["narrow_eq"], ptr, slots)
    key, inv = np.unique(np.r_[broad, narrow], return_inverse=True)
    inv = inv.ravel()
    idx, previous = inv[: len(broad)], inv[len(broad) :]
    has = np.zeros(len(key), bool)
    has[previous] = True
    count = np.bincount(idx, minlength=len(key))
    path = np.r_[0, count.cumsum()]
    req = broad_req[np.argsort(idx, kind="stable")]
    votes = _votes(path, req, rows["eq"], rows["score"], rows["skeleton"], legal)
    alive = has | (votes >= 2)

    # Keep only qualified path occurrences. Pair sibling frequencies include
    # currently listed drawings, since the catalogue veto comes after support.
    request = req[np.repeat(alive, count)]
    path = np.r_[0, count[alive].cumsum()]
    votes = votes[alive]
    pairs, codes, mass, _ = convergent_rank.representatives(
        path, request, rows["eq"], rows["skeleton"], rows["score"], rows["sid"], legal, votes,
    )
    fallback = np.bincount(previous, weights=1.0 / legal[rows["narrow_eq"][narrow_req]], minlength=len(key))
    mass[votes == 0] = np.minimum(1.0, fallback[alive][votes == 0])
    evidence = np.full(len(key), -np.inf)
    np.maximum.at(evidence, idx, rows["evidence"][broad_req])
    np.maximum.at(evidence, previous, rows["narrow_evidence"][narrow_req])
    _, ix, frequency = np.unique(codes, return_inverse=True, return_counts=True)
    shared = np.bincount(np.repeat(np.arange(len(votes)), np.diff(pairs)),
                         weights=1.0 / frequency[ix.ravel()], minlength=len(votes))
    if len(codes):
        four, six = analog_memory_quartets.disjoint(pairs, codes, len(rows["eq"]), votes, shared)
        gain = np.log1p((four + six) / (mass + shared))
    else:
        gain = np.zeros(len(mass))
    if not np.all(mass > 0) or not np.isfinite(evidence[alive] + gain).all():
        raise ValueError("unsupported private position")

    owner, graph = np.divmod(key[alive], 1 << 32)
    # The original narrow beam resolves ties by first physical occurrence,
    # with digest order for the wider additions.
    old = has[alive]
    tie = np.where(old, products["first"][graph], products["digest"][graph])
    order = np.lexsort((tie, ~old, owner))
    return dict(
        ptr=np.r_[0, np.bincount(owner, minlength=len(rows["ptr"]) - 1).cumsum()],
        slots=graph[order].astype(np.int32), precursor=evidence[alive][order], log_mass=np.log(mass + shared)[order],
        gain=gain[order], corroborated=int((votes >= 2).sum()), pairs=len(codes),
    )


def prefix(ptr, structure, precursor, log_mass, gain, width):
    """Private source log probabilities with the unobserved tail left in the denominator."""
    if width <= 0 or len(structure) != ptr[-1] or structure.dtype != np.float32:
        raise ValueError("invalid writer score axis")
    price = (structure + precursor) + log_mass
    n = len(ptr) - 1
    selected = np.full((n, width), -1, np.int32)
    before = np.full((n, width), -np.inf)
    native = np.zeros((n, width), np.float32)
    log_gain = np.zeros((n, width))
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        live = np.flatnonzero(np.isfinite(price[a:b]))
        if not len(live):
            continue
        top = _top(price[a:b], live, width) + a
        sl = slice(0, len(top))
        selected[i, sl] = top
        before[i, sl] = price[top] - logsumexp(price[a:b]) + LOG_ODDS
        native[i, sl] = structure[top]
        log_gain[i, sl] = gain[top]
    return selected, dict(before=before, gain=log_gain, structure=native)
