"""Coherent slate utility from anonymous single-acquisition physical arrays.

All alternatives see the same measured peaks. No candidate identity, original
slot, other spectrum, nomination marker or acquisition metadata reaches predict.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("raw", "pair", "complete", "nominee", "independent", "selection")
FIT_SCHEMA = "casmi.v34.nomination.fit.v1"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(fit_path_or_str, sha256):
    path = Path(fit_path_or_str)
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == sha256, "changed nomination fit")
    receipt = json.loads(payload)
    _require(
        receipt["schema"] == FIT_SCHEMA
        and receipt["issuer"] == sha(__file__)
        and receipt["role"] == "fit"
        and receipt["folds"] == [1, 2, 3, 4]
        and tuple(receipt["model"]) == ARMS[1:],
        "wrong nomination fit or scorer",
    )
    return receipt["model"]


def _block(start, off, obs, raw):
    """Reduce ions in a bounded collection of slates, never across acquisitions."""
    width = np.diff(start)
    which = np.repeat(np.arange(len(width)), width)
    n = np.diff(off)
    _require(np.array_equal(n, n[start[:-1]][which]), "unequal peak counts")
    slot = np.repeat(np.arange(len(n)), n)
    scan = which[slot]
    # Replicas of a measured peak across all alternatives share this index.
    n_ions = n[start[:-1]]
    pos = (np.cumsum(n_ions) - n_ions)[scan] + (np.arange(len(obs)) - off[slot])
    n_shared = n_ions.sum()

    def per_slot(a):
        return np.bincount(slot, weights=a, minlength=len(n)).astype(float, copy=False)

    def per_ion(a):
        return np.bincount(pos, weights=a, minlength=n_shared)

    _require(
        np.isfinite(obs).all()
        and np.array_equal(obs[:, 14:], raw[slot, 1::-1])
        and np.array_equal(obs[:, 6], obs[:, 4] == 0)
        and (obs[:, 4] >= 0).all()
        and (obs[:, 7] >= 0).all(),
        "wrong measured peak layout",
    )
    m, post, llr, ll, p, _, missing, weight, gain, res, water, nl, cuts, entropy = obs[:, :14].astype(float).T
    weight0 = per_ion(weight)[pos] / width[scan]
    _require(np.allclose(weight, weight0, rtol=1e-5, atol=1e-6), "candidate-dependent observations")
    usable = weight0 > 0
    valid = (m > 0) & (missing == 0) & usable
    mass = weight0 / np.sqrt(per_slot(weight0**2)[slot].clip(min=1e-16))
    count = usable / np.sqrt(per_slot(usable)[slot].clip(min=1))
    coverage = per_ion(valid)[pos]
    # For two candidates these split exclusive and common support exactly.
    # For larger sets one supporting graph is distinctive, full coverage is shared.
    shared = np.maximum(coverage - 1, 0) / np.maximum(1, width[scan] - 1)
    distinctive = (coverage > 0) - shared
    # A common intensity offset is estimated across supported explanations
    # of the observed ions. It is shared by the whole slate.
    base = valid * post * np.sqrt(weight0)

    def pool(a):
        return np.add.reduceat(per_slot(a), start[:-1]) / width

    shift = pool(base * np.clip(res, -5, 5)) / (0.25 + pool(base))
    centered = res - shift[scan]
    peak_max = np.zeros(n_shared, dtype=float)
    np.maximum.at(peak_max, pos, post)
    best = peak_max[pos]
    terms = [
        m,
        post,
        llr.clip(-5, 12),
        gain,
        ll,
        entropy,
        cuts,
        water,
        nl,
        np.maximum(llr - 6, 0),
        np.minimum(llr, 1),
        post * entropy,
        post * water,
        valid * res,
        valid * np.abs(res),
        valid * np.maximum(res - np.log(8), 0),
        valid * np.maximum(-res - np.log(8), 0),
        valid * np.tanh(res / 2),
        valid * post * np.abs(res),
        valid * np.abs(centered),
        valid * np.tanh(centered / 2),
        valid * np.sqrt(p),
        valid * (weight0 - p) / (weight0 + p + 1e-8),
        np.maximum(best - post, 0) ** 2,
        best * post * valid,
    ]
    columns = list(raw.T)
    for share in (distinctive, shared):
        for scale in (count * share, mass * share):
            columns.extend(per_slot(v * scale) for v in terms)
    for support in (valid, valid * shared):
        for prob in (p, np.sqrt(p)):
            signal = support * prob
            norm = np.sqrt((per_slot(signal**2) * per_slot(weight0**2)).clip(min=1e-18))
            columns.append(per_slot(signal * weight0) / norm)
    x = np.column_stack(columns)
    _require(np.isfinite(x).all(), "nonfinite response")
    return x - (np.add.reduceat(x, start[:-1], axis=0) / width[:, None])[which]


def features(start, ion_off, obs, global_scores):
    _require(
        start.ndim == 1
        and start.dtype.kind == "i"
        and len(start) > 1
        and start[0] == 0
        and (np.diff(start) > 0).all()
        and start[-1] == len(global_scores)
        and global_scores.shape == (start[-1], 4)
        and np.isfinite(global_scores).all()
        and ion_off.shape == (start[-1] + 1,)
        and ion_off.dtype.kind == "i"
        and ion_off[0] == 0
        and (np.diff(ion_off) >= 0).all()
        and obs.shape == (ion_off[-1], 16),
        "invalid slate axes",
    )
    i = 0
    while i < len(start) - 1:
        j = max(i + 1, int(np.searchsorted(start, start[i] + 1024, side="right") - 1))
        a, b = start[i], start[j]
        part = _block(
            start[i : j + 1] - a,
            ion_off[a : b + 1] - ion_off[a],
            obs[ion_off[a] : ion_off[b]],
            global_scores[a:b].astype(float),
        )
        if not i:
            out = np.empty((start[-1], part.shape[1]), dtype=float)
        out[a:b] = part
        i = j
    return out


def design(values, scale):
    scale = np.asarray(scale)
    _require(
        scale.shape == (values.shape[1],) and np.isfinite(scale).all() and (scale > 0).all(),
        "bad training scale",
    )
    return (values / scale).clip(-8.0, 8.0)


def predict(model, start, ion_off, obs, global_scores):
    """One float64 score per slot. Scores are comparable only within a query."""
    _require(tuple(model) == ARMS[1:], "missing arm")
    x = features(start, ion_off, obs, global_scores)
    result = {"raw": global_scores[:, 0].astype(float)}
    for key, arm in model.items():
        values = design(x, arm["scale"])
        result[key] = result["raw"] + values @ np.asarray(arm["beta"])
        _require(np.isfinite(result[key]).all(), "nonfinite slate scores")
    return result
