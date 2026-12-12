"""Numeric conditional logits under different censoring rules.

The only new feature, in the optional offset arm, is whether the key lay
outside the original slate. Neither support depends on a training target.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from casmi.compile_cache import grant
from casmi.eval.replay import require
from scripts.discovery import arbitrate

WIDTH = 16
ARMS = ("old", "wide", "offset")


@dataclass(frozen=True)
class Menu:
    x: np.ndarray
    outside: np.ndarray
    start: np.ndarray
    owner: np.ndarray
    retain: np.ndarray
    fallback: np.ndarray

    def subset(self, active):
        rows = active[self.owner]
        counts = np.diff(np.r_[self.start, len(rows)])[active]
        return Menu(
            self.x[rows],
            self.outside[active],
            counts.cumsum() - counts,
            np.repeat(np.arange(len(counts)), counts),
            self.retain[rows],
            self.fallback[rows],
        )


def assemble(d, old, tail, centers, scale):
    """Keep the original menu intact, including its normalization references."""
    mask = ~d.retain
    require(old.shape == (d.retain.sum(), WIDTH) and tail.shape == (mask.sum(), 7), "missing features")
    require(np.array_equal(old[:, :6], d.x[d.retain, :6]), "inconsistent origins")
    require(np.all(d.x[mask, 2:6] == 0) and np.isfinite(d.base[mask]).all(), "invalid tail")
    x = np.zeros((len(d.owner), WIDTH + 1))
    x[d.retain, :WIDTH] = old
    x[mask, :6] = d.x[mask, :6]
    x[mask, 6:13] = 0.5 * np.arcsinh((tail - centers[d.owner[mask]]) / scale)
    x[mask, WIDTH] = 1.0
    require(np.isfinite(x).all(), "invalid Direct inputs")
    has_writer = np.logical_or.reduceat(np.isfinite(d.writer), d.start)
    fallback = np.where(has_writer[d.owner], np.nan, d.base)
    return Menu(x, d.outside, d.start, d.owner, d.retain, fallback)


def partition(families, split, fold):
    held = split == fold
    train = ~np.isin(families, families[held])
    require(held.any() and train.any() and not (held & train).any(), "invalid partition")
    return train, held


def estimate(menu, truth, train, arm):
    require(arm in ARMS, "unknown treatment")
    rows = train[menu.owner]
    if arm == "old":
        rows &= menu.retain
    counts = np.add.reduceat(rows.astype(int), menu.start)[train]
    require(counts.min() > 0, "training owner lost")
    width = WIDTH + int(arm == "offset")
    return arbitrate.fit(menu.x[rows, :width], menu.outside[train], counts.cumsum() - counts, truth[rows])


def crossfit(menu, truth, families, split):
    """Train with purged owners, then score every key of each held owner."""
    n = len(menu.start)
    require(len(families) == len(split) == n, "roster mismatch")
    require(truth.dtype == bool and truth.shape == menu.owner.shape, "invalid targets")
    require((np.add.reduceat(truth.astype(int), menu.start) <= 1).all(), "duplicate answer")

    def fit_one(fold):
        train, held = partition(families, split, fold)
        params = {arm: estimate(menu, truth, train, arm) for arm in ARMS}
        return (
            str(fold),
            held,
            dict(
                train=int(train.sum()),
                test=int(held.sum()),
                purged=int((~train & ~held).sum()),
                training_mask=hashlib.sha256(np.packbits(train)).hexdigest(),
                weights={arm: v.tolist() for arm, v in params.items()},
            ),
        )

    score = {arm: np.full(len(truth), np.nan) for arm in ARMS}
    outside = {arm: np.full(n, np.nan) for arm in ARMS}
    rank_coef = {arm: np.zeros((n, 2)) for arm in ARMS}
    fits = {}
    with ThreadPoolExecutor(max_workers=min(2, grant())) as executor:
        for key, held, fit in executor.map(fit_one, np.unique(split)):
            fits[key] = fit
            rows = held[menu.owner]
            x = menu.x[rows]
            for arm, beta in fit["weights"].items():
                p = len(beta) - menu.outside.shape[1]
                score[arm][rows] = x[:, :p] @ beta[:p]
                outside[arm][held] = menu.outside[held] @ beta[p:]
                rank_coef[arm][held] = beta[:2]
    for k in ARMS:
        require(np.isfinite(score[k]).all() and np.isfinite(outside[k]).all(), "incomplete held scores")
    return score, outside, rank_coef, fits


def losses(start, truth, score, outside):
    """Log loss on the same full universe, including the outside outcome."""
    peak = np.maximum(np.maximum.reduceat(score, start), outside)
    counts = np.diff(np.r_[start, len(score)])
    z = np.add.reduceat(np.exp(score - np.repeat(peak, counts)), start) + np.exp(outside - peak)
    actual = np.where(
        np.logical_or.reduceat(truth, start),
        np.maximum.reduceat(np.where(truth, score, -np.inf), start),
        outside,
    )
    return peak - actual + np.log(z)
