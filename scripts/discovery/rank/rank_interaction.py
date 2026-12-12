"""Compare each expert with the very same alternative before pooling a vote."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from scripts.discovery import common_choice as base
from scripts.discovery.arbitrate import fit

PRIMARY = "isomers"
ARMS = ("conditional", "one_product", "all_products", "reliability", PRIMARY)
PAIRS = tuple((a, ARMS[0]) for a in ARMS[1:]) + (
    (PRIMARY, "reliability"),
    (PRIMARY, "all_products"),
    ("reliability", "all_products"),
)
SOURCES = ("search", "writer", "inverse", "sequence", "physical")


def _readings(x):
    """Measured logits and missingness, not a policy for omitted proposals."""
    names = base.ORIGIN + base.choice_model.DIRECT + base.SEQUENCE + ("forward", "common_e") + base.BATTLES
    v = dict(zip(names, x.T, strict=True))
    y = np.column_stack(
        (
            v["search_rank"] + v["search_gap"],
            v["new_rank"] + v["shared_rank"],
            0.5 * (v["retrieval"] + v["embedding"] + v["bit_score"] + v["agreement"]),
            v["native"] + v["free"],
            2 * v["common_e"],
        )
    )
    seen = np.ones_like(y, dtype=bool)
    seen[:, 0] = v["new"] == 0
    seen[:, 1] = (v["new"] + v["shared"]) > 0
    seen[:, 3] = v["missing"] == 0
    return y, seen


def _contests(values, seen, formula):
    """Candidate i vs j. Trust depends on how much *other* evidence favors j.

    A reader abstains unless it measured both. Each reader can nominate a
    rival via normalized support. A concentrated slate and a flat slate with
    identical i-vs-j contrast can then support different prices for that vote.
    """
    peak = np.maximum(np.where(seen, values, -np.inf).max(axis=0), -1.0e100)
    p = np.exp(np.where(seen, values - peak, -np.inf))
    p /= np.maximum(p.sum(axis=0), 1.0)
    eligible = seen[:, None, :] & seen[None, :, :]
    signed = np.tanh(values[:, None, :] - values[None, :, :]) * eligible
    strength = np.abs(signed)
    others = np.maximum(eligible.sum(axis=2, keepdims=True) - 1, 1)
    # The second feature shrinks a vote if the other experts cannot
    # distinguish this particular opponent. Keep orientation antisymmetric.
    confirmation = signed * (strength.sum(axis=2, keepdims=True) - strength) / others
    mean = signed.sum(axis=2, keepdims=True)
    counter = ((mean - signed) / others) * strength
    edge = np.concatenate((signed, confirmation, counter), axis=2)
    weight = p.sum(axis=1)
    importance = weight / weight.sum()
    same = (formula[:, None, :] == formula[None, :, :]).all(axis=2) & (formula != 0).any(axis=1)[:, None]

    def summarize(weights):
        w = weights.copy()
        np.fill_diagonal(w, 0.0)
        denom = w.sum(axis=1)
        w /= np.where(denom > 0, denom, 1.0)[:, None]
        pooled = np.einsum("ij,ijf->if", w, edge)
        concentration = (w * w).sum(axis=1)
        return np.column_stack((pooled, concentration[:, None] * pooled[:, : len(SOURCES)]))

    return summarize(np.broadcast_to(importance, same.shape)), summarize(importance * same)


def _products(x):
    """Compute symmetric products in row tiles, bounding gather temporaries."""
    n, width = x.shape
    u, v = np.triu_indices(width)
    out = np.empty((n, width + len(u)))
    out[:, :width] = x
    for i in range(0, n, 512):
        part = x[i : i + 512]
        np.multiply(part[:, u], part[:, v], out=out[i : i + 512, width:])
    out[:, width:] /= np.sqrt(width)
    return out, u, v


def design(menu, tape, common_e):
    data = base.design(menu, tape, common_e)
    raw = data.x["conditional"]
    labels = data.names["conditional"]
    require(
        len(labels) == 29 and labels[6] == "retrieval" and labels[22] == "common_e", "unexpected interactions"
    )
    across, within = (np.empty((len(raw), 4 * len(SOURCES))) for _ in range(2))
    y, seen = _readings(raw)
    for a, b in zip(data.start, np.r_[data.start[1:], len(raw)], strict=True):
        across[a:b], within[a:b] = _contests(y[a:b], seen[a:b], tape["formula"][a:b])
    pairs, u, v = _products(raw)
    x = {
        "conditional": raw,
        "one_product": np.column_stack((raw, raw[:, 6] * raw[:, 22])),
        "all_products": pairs,
        "reliability": np.column_stack((raw, across)),
        PRIMARY: np.column_stack((raw, across, within)),
    }
    terms = tuple(f"{name}_{kind}" for kind in ("vote", "backed", "counter", "focused") for name in SOURCES)
    require(all(np.isfinite(v).all() for v in x.values()), "nonfinite observations")
    names = {
        "conditional": labels,
        "one_product": labels + ("retrieval*common_e",),
        "all_products": labels + tuple(f"{labels[i]}*{labels[j]}" for i, j in zip(u, v, strict=True)),
        "reliability": labels + terms,
        PRIMARY: labels + terms + tuple(f"same_{s}" for s in terms),
    }
    return base.Design(
        data.owner, data.start, data.fallback, x, dict.fromkeys(ARMS, data.outside["conditional"]), names
    )


def fit_partition(data, train, truth):
    require(
        train.dtype == truth.dtype == bool
        and train.shape == data.start.shape
        and train.any()
        and truth.shape == data.owner.shape,
        "invalid training masks",
    )
    keep = train[data.owner]
    require(
        not truth[~keep].any() and (np.add.reduceat(truth.astype(int), data.start) <= 1).all(),
        "outcome not in fitting support",
    )
    sizes = np.diff(np.r_[data.start, len(keep)])[train]
    offsets = sizes.cumsum() - sizes
    predictions, info = {}, {}
    for arm in ARMS:
        x = data.x[arm]
        beta = fit(x[keep], data.outside[arm][train], offsets, truth[keep])
        k = x.shape[1]
        score = x @ beta[:k]
        predictions[arm] = np.where(np.isfinite(data.fallback), data.fallback, score)
        info[arm] = {
            "slopes": dict(zip(data.names[arm], beta[:k].tolist(), strict=True)),
            "outside": beta[k:].tolist(),
        }
    return predictions, info
