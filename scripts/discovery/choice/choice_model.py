"""Listwise logit with key-specific chemical comparisons to search and writer rivals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from casmi.metric import grouped_rr
from scripts.discovery.arbitrate import fit

ARMS = ("competitors", "direct", "protected", "global", "weak_competitors", "weak_global")
DIRECT = (
    "retrieval",
    "embedding",
    "bit_score",
    "agreement",
    "evidence",
    "ppm",
    "isotope",
    "new_retrieval",
    "both_retrieval",
    "both_evidence",
)
PAIR = (
    "search_support",
    "writer_support",
    "beat_search",
    "beat_writer",
    "close_search",
    "close_writer",
    "new_search_support",
    "new_writer_support",
    "both_search_support",
    "both_writer_support",
    "new_concordance",
    "both_concordance",
    "new_concentration",
    "both_concentration",
    "new_inverse_confidence",
    "both_inverse_confidence",
)


def relative(x, scale):
    good = np.isfinite(x)
    require(good.any(), "absent evidence source")
    return np.where(good, np.arcsinh((x - np.max(x[good])) / scale), 0)


def direct(data, search, origin):
    """Relative inverse evidence for every key, physical search terms only where available."""
    ret = relative(data[:, 0], 4.0)
    embedding = relative(data[:, 1], 0.10)
    bits = relative(data[:, 2], 55.0)
    agreement = relative(data[:, 3], 0.12)
    e = relative(search[:, 2], 5.0)
    ppm = relative(search[:, 0], 3.0)
    isotope = relative(search[:, 1], 4.0)
    novel, both = origin[:, 2], origin[:, 4]
    return 0.5 * np.column_stack(
        (ret, embedding, bits, agreement, e, ppm, isotope, novel * ret, both * ret, both * e)
    )


def relations(data, intersection, union):
    n = len(data)
    u, v = np.triu_indices(n, 1)
    require(
        len(u) == len(intersection) == len(union) and (union > 0).all() and (union >= intersection).all(),
        "invalid pairs",
    )
    k = np.eye(n)
    k[u, v] = k[v, u] = intersection.astype(float) / union
    # Shared fingerprint bits cancel in the difference of log likelihoods.
    # Normalize by the square root of distinguishing bit count.
    b = np.zeros((n, n))
    odds = data[:, 2].astype(float)
    b[u, v] = np.tanh((odds[u] - odds[v]) / (4 * np.sqrt(1.0 + union - intersection)))
    b[v, u] = -b[u, v]
    return k, b


def interactions(geometry, confidence, search, writer, origin):
    kernel, bit = geometry
    s = np.where(np.isfinite(search), search, -np.inf)
    weights = np.exp(s - s.max())
    weights /= weights.sum()
    vote = np.nan_to_num(writer)
    vote /= max(vote.sum(), 1.0)
    beliefs = np.column_stack((weights, vote))
    # Exclude self from all six competitor summaries. Smooth a collapsed
    # rival distribution so a single remote key cannot dominate by default.
    other = np.maximum(0.15, 1 - beliefs)
    support = ((kernel**2) @ beliefs - beliefs) / other
    beat = (bit @ beliefs) / other
    close = ((bit * kernel) @ beliefs) / other
    concordance = weights @ kernel @ vote
    concentration = vote @ kernel @ vote
    novel, both = origin[:, 2], origin[:, 4]
    return np.column_stack(
        (
            support,
            beat,
            close,
            support * novel[:, None],
            support * both[:, None],
            (concordance - 0.5) * novel,
            (concordance - 0.5) * both,
            (concentration - 0.5) * novel,
            (concentration - 0.5) * both,
            (confidence - 0.5) * novel,
            (confidence - 0.5) * both,
        )
    )


@dataclass
class Menu:
    owner: np.ndarray
    start: np.ndarray
    x: dict[str, np.ndarray]
    outside: dict[str, np.ndarray]
    fallback: np.ndarray


def menus(d, physical, observations):
    owner = d.owner[d.retain]
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    origin = d.x[d.retain, :6].copy()
    search = d.base[d.retain]
    writer = d.writer[d.retain]
    require(len(start) == len(d.start) and len(physical) == len(owner), "changed owner count")
    require(
        np.array_equal(np.isfinite(physical), np.broadcast_to(np.isfinite(search)[:, None], physical.shape)),
        "invalid physical coverage",
    )
    weak = np.where(np.isfinite(search), origin[:, 0], np.nan)
    alt = origin.copy()
    alt_out = d.outside.copy()
    data = observations["direct"].astype(float)
    require(len(data) == len(owner) and np.isfinite(data).all(), "invalid direct evidence")
    direct_terms = np.empty((len(owner), len(DIRECT)))
    pair = np.empty((len(owner), len(PAIR)))
    weak_pair = np.empty_like(pair)
    offset = 0
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], len(owner)], strict=True)):
        sl = slice(a, b)
        stop = offset + (b - a) * (b - a - 1) // 2
        terms = relations(
            data[sl], observations["intersection"][offset:stop], observations["union"][offset:stop]
        )
        offset = stop
        confidence = data[sl, 3].max()
        direct_terms[sl] = direct(data[sl], physical[sl], origin[sl])
        pair[sl] = interactions(terms, confidence, search[sl], writer[sl], origin[sl])
        weak_pair[sl] = interactions(terms, confidence, weak[sl], writer[sl], origin[sl])
        # A separate stress removes incumbent score gaps. Rebuild both the
        # candidate logits and outside features from ordinal rankings only.
        ranks = np.sort(weak[sl][np.isfinite(weak[sl])])[::-1]
        gap = ranks[0] - weak[sl]
        alt[sl, 1] = -np.log1p(np.nan_to_num(gap))
        alt_out[i, 1] = np.log1p(ranks[0] - ranks[min(1, len(ranks) - 1)])
        alt_out[i, 2] = np.log(np.exp(ranks[:25] - ranks[0]).sum())
    require(offset == len(observations["intersection"]) == len(observations["union"]), "extra pairs")
    writer_mask = np.isfinite(writer)[:, None]
    extra = np.column_stack((direct_terms, pair))
    x = {
        "global": origin,
        "direct": np.column_stack((origin, direct_terms)),
        "competitors": np.column_stack((origin, extra)),
        "protected": np.column_stack((origin, extra * writer_mask)),
        "weak_competitors": np.column_stack((alt, direct_terms, weak_pair)),
        "weak_global": alt,
    }
    has_writer = np.logical_or.reduceat(writer_mask.ravel(), start)[owner]
    require(all(np.isfinite(v).all() for v in x.values()), "non-finite evidence")
    return Menu(
        owner,
        start,
        x,
        {k: alt_out if k.startswith("weak_") else d.outside for k in x},
        np.where(has_writer, np.nan, search),
    )


def crossfit(menu, truth, families, folds, active, arms=ARMS):
    """Separate family exclusions for each receiving fold, including libraries."""
    keep = active[menu.owner]
    counts = np.diff(np.r_[menu.start, len(menu.owner)])
    issued = {name: np.full(keep.sum(), np.nan) for name in arms}
    fits = {}
    for fold in np.unique(folds[active]):
        held = active & (folds == fold)
        train = active & ~np.isin(families, families[held])
        require(train.any() and not np.any(train & held), "invalid partition")
        train_key = train[menu.owner]
        held_key = held[menu.owner]
        start = counts[train].cumsum() - counts[train]
        labels = truth[train_key]
        fit_info = {
            "train": int(train.sum()),
            "test": int(held.sum()),
            "purged": int(active.sum() - train.sum() - held.sum()),
            "weights": {},
        }
        for name in arms:
            x = menu.x[name]
            beta = fit(x[train_key], menu.outside[name][train], start, labels)
            fit_info["weights"][name] = beta.tolist()
            issued[name][held_key[keep]] = x[held_key] @ beta[: x.shape[1]]
        fits[str(fold)] = fit_info
    out = {}
    for name, v in issued.items():
        require(np.isfinite(v).all(), "incomplete crossfit")
        score = np.where(np.isfinite(menu.fallback[keep]), menu.fallback[keep], v)
        rr = grouped_rr(counts[active].cumsum() - counts[active], truth[keep], score)
        out[name] = np.nan_to_num(rr, nan=0.0)
    return out, fits
