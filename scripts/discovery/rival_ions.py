"""Keep one rival across the observed ions before pooling a Direct contest.

Only the listwise head learns coefficients. Its input is the full native v8
per-acquisition tape, the matched comparative E, and formula equivalences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from scripts.v35 import common_forward

FORWARD = "879662f99ef89d5bc97ae2bd9610f17425f9c43c2f7aec994bd74a6dbc5c30ea"
NAMES = (
    "ion_hard_miss",
    "ion_intense_miss",
    "ion_surprise",
    "ion_profile",
    "ion_recurrence",
    "ion_witness",
    "ion_breadth",
    "ion_isomer",
    "ion_agreement",
)
SCALE = np.array([0.04, 0.10, 0.08, 0.10, 0.08, 1.5, 2.0, 1.5, 0.3])


@dataclass(frozen=True)
class Bag:
    obs: np.ndarray  # candidate × observed centroid × native channel
    off: np.ndarray  # start of each scan plus terminal
    mz: np.ndarray
    precursor: np.ndarray
    adduct: np.ndarray
    formula: np.ndarray
    energy: np.ndarray


def bags(menu, tape, common_e, d, sp):
    """Yield just one measurement table at a time. Sort by graph to avoid origin-order ties."""
    n = len(menu.owner)
    ll = common_e["ll_fwd"]
    energy = common_e["log_L_E"]
    formula = tape["formula"]
    require(
        np.array_equal(d["owner"], menu.owner)
        and np.array_equal(d["start"], menu.start)
        and np.array_equal(d["slots"][:, 0].astype(np.float32), ll)
        and energy.shape == (n,)
        and np.isfinite(energy).all()
        and formula.shape == (n, 16)
        and formula.dtype.kind in "ui"
        and (formula >= 0).all(),
        "unmatched v8 candidate projection",
    )
    order = d["slot_instance"]
    ptr = d["slot_off"]
    for q, (a, b) in enumerate(zip(menu.start, np.r_[menu.start[1:], n], strict=True)):
        local = np.argsort(d["mol_rows"][a:b], kind="stable")
        ix = order[ptr[a] : ptr[b]].reshape(b - a, -1)[local]
        sid = d["scan_ids"][ix[0]]
        slot = a + local
        require(
            np.all(d["scan_ids"][ix] == sid)
            and np.all(d["rows"][ix] == d["mol_rows"][slot, None])
            and np.all(d["scan_owner"][sid] == q),
            "unaligned measurement axis",
        )
        offsets, peaks = common_forward.ordered_starts(sp.off, sid)
        _, take = common_forward.ordered_starts(d["off"], ix.ravel())
        obs = d["obs"][take].reshape(len(slot), len(peaks), 5)
        yield (
            slot,
            Bag(
                obs,
                offsets,
                sp.mz[peaks],
                sp.precursor_mz[sid],
                sp.adduct_id[sid],
                formula[slot],
                energy[slot],
            ),
        )


def _nearest(x, y):
    """Nearest neighbor in a sorted spectrum. Prefer the lower mass at a tie."""
    loc = np.searchsorted(y, x)
    lo = np.maximum(loc - 1, 0)
    hi = np.minimum(loc, len(y) - 1)
    return np.where(x - y[lo] <= y[hi] - x, lo, hi)


def links(bag, live):
    """Mutual nearest observed fragments, restricted to like adducts and Forward tolerance."""
    rows = [np.flatnonzero(live[a:b]) + a for a, b in zip(bag.off[:-1], bag.off[1:], strict=True)]
    edges = []
    for i, left in enumerate(rows):
        if not len(left):
            continue
        for j in range(i):
            right = rows[j]
            if not len(right) or bag.adduct[i] != bag.adduct[j]:
                continue
            x, y = bag.mz[left], bag.mz[right]
            iy = _nearest(x, y)
            ix = _nearest(y, x)
            tol = np.maximum(MATCH_ABS, MATCH_PPM * 1e-6 * np.minimum(x, y[iy]))
            keep = (ix[iy] == np.arange(len(x))) & (abs(x - y[iy]) <= tol)
            edges.append(np.stack((left[keep], right[iy[keep]])))
    return np.concatenate(edges, axis=1) if edges else np.empty((2, 0), np.int64)


def _contrast(value, w, degree):
    """Signed support divided by the size of its individual ion contributions.

    Sum(g_a-g_b)/sqrt(sum(degree*(g_a-g_b)**2)+floor), g=w*value.
    Equal independent positive differences scale with sqrt(count). A clique
    of exact repeats counts as one. The floor discounts tiny differences.
    """
    g = w * value
    # Cancel common values before squaring, including fully shared peaks.
    g -= g.mean(axis=0)
    margin = g.sum(axis=1)
    gram = (g * degree) @ g.T
    diag = gram.diagonal()
    norm2 = diag[:, None] + diag[None, :] - gram - gram.T
    floor = 0.05**2 * np.dot(w * w, degree)
    return (margin[:, None] - margin[None, :]) / np.sqrt(np.maximum(0.0, norm2) + floor)


def _against(z, rival):
    total = rival.sum(axis=1)
    return np.divide((z * rival).sum(axis=1), total, out=np.zeros_like(total), where=total > 0)


def raw(bag):
    """Five coverage/profile contrasts and four contests, all higher-is-better."""
    k = len(bag.energy)
    matched, p, llr, ll, safe = np.moveaxis(bag.obs.astype(np.float64, copy=False), -1, 0)
    # The tiny rounding differences in measured weights must carry no candidate identity.
    w = safe.mean(axis=0)
    emitted = (bag.mz > 1) & (bag.mz < np.repeat(bag.precursor - 1.5, np.diff(bag.off)))
    w[~emitted] = 0.0
    live = w > 0
    if not live.any() or k == 1:
        return np.zeros((k, len(NAMES)))
    scans = [slice(a, b) for a, b in zip(bag.off[:-1], bag.off[1:], strict=True) if live[a:b].any()]
    w /= len(scans)
    left, right = links(bag, live)
    degree = 1.0 + np.bincount(np.r_[left, right], minlength=len(w))
    # The capped mixed log-odds are a proxy for signal above the noise floor.
    value = 0.5 * (p + np.arcsinh(np.logaddexp(0.0, llr) / 4.0) * matched)
    # Every row competes against the same probability measure. Each self
    # vote is zero. Dropping self mass from the denominator would let E
    # distinguish two identical explanations with different external scores.
    rival = np.broadcast_to(np.exp(-2 * np.arcsinh((bag.energy.max() - bag.energy) / 5.0)), (k, k))
    same = (bag.formula[:, None] == bag.formula[None, :]).all(axis=2) & bag.formula.any(axis=1)[:, None]
    # Keep the rival index through the whole sum. A collection of unrelated
    # single-ion winners does not constitute one alternative drawing.
    hard = ((1.0 - matched) * w) @ p.T
    intense = ((1.0 - p) * w**2) @ p.T / (w @ w)
    np.fill_diagonal(intense, 0.0)
    rarity = np.log((1.0 + k) / (1.0 + p.sum(axis=0)))
    covered = p @ (w * rarity)
    repeated = np.sqrt(p[:, left] * p[:, right]) @ (
        2 * np.sqrt(w[left] * w[right]) / np.maximum(degree[left], degree[right])
    )
    # Compare normalized signal density at the measured fragments to their
    # observed intensity profile. Absent signal gives zero affinity.
    affinity = np.zeros(k)
    votes = []
    for s in scans:
        select = w[s] > 0
        post = p[:, s][:, select]
        density = ll[:, s][:, select]
        ws = w[s][select]
        signal = post * np.exp(density - density.max(axis=1, keepdims=True))
        denom = np.sqrt(signal.sum(axis=1) * ws.sum())
        overlap = np.sqrt(signal) @ np.sqrt(ws)
        affinity += np.divide(overlap, denom, out=np.zeros(k), where=denom > 0)
        if len(scans) > 1:
            votes.append(np.tanh(_contrast(value[:, s], w[s], degree[s])))
    # For each challenger average positive co-wins minus negative co-losses
    # over distinct scan pairs using the difference-of-squares identity.
    consensus = np.zeros(k)
    if votes:
        v = np.stack(votes)
        pair = v.sum(axis=0) * abs(v).sum(axis=0) - (v * abs(v)).sum(axis=0)
        consensus = _against(pair, rival) / (len(votes) * (len(votes) - 1))
    strength = _contrast(value, w, degree)
    breadth = _contrast(value, np.sqrt(w), degree)
    metrics = np.column_stack(
        (
            -np.sqrt(_against(hard**2, rival)),
            -intense.max(axis=1),
            covered,
            affinity / len(scans),
            repeated,
            _against(strength, rival),
            _against(breadth, rival),
            _against(strength, rival * same),
            consensus,
        )
    )
    metrics[:, :5] -= metrics[:, :5].max(axis=0)
    return metrics


def transform(menu, tape, common_e, d, sp):
    x = np.empty((len(menu.owner), len(NAMES)), np.float64)
    for slots, bag in bags(menu, tape, common_e, d, sp):
        x[slots] = 0.5 * np.arcsinh(raw(bag) / SCALE)
    require(np.isfinite(x).all(), "nonfinite rival evidence")
    return x, NAMES


def features(menu, tape, common_e):
    """Frozen v8 only. Return ridge coordinates in the caller's original slot order."""
    return transform(menu, tape, common_e, *common_forward.load(FORWARD))
