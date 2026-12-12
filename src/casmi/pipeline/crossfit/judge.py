"""The headline: out-of-fold reciprocal rank by real cell, mixed by stated weights, with cluster-bootstrap intervals.

A judged value is one bag's RR@25 under scores whose every learned input was fitted on `folds.fit_mask` of the bag's
fold. The judge does not know how a score was made; `crossfit.tests` hold the invariants that make it out-of-fold.

Cells are facts of the roster (presence in the catalogue x NP-likeness, on the test's instrument). The hidden test's
mixture over them is not observable, so the weights are an explicit argument and every report carries the per-cell
values: any other mixture is one dot product away. `MIX` is the repository's standing assumption (`casmi.data.splits`
CLASS_MIX: 39 % of truths in no catalogue; served receipts: 78 % NP), kept only so numbers are comparable; the
leaderboard calibration (`implied_absent_share`) says what a system's public score implies instead.

`casmi.eval.replay.paired` is not reused: it hard-codes the 0.85/0.15 member/masked mixture and its cell names. The
bootstrap here is the same one (one multinomial draw of clusters shared by every arm and cell, cells re-normalised
within a draw) over `folds` clusters rather than families.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import polars as pl

from casmi.metric import expected_rr

ABSENT, NP = 0.39, 0.78
MIX = {
    "present|np|timstof": (1 - ABSENT) * NP,
    "present|other|timstof": (1 - ABSENT) * (1 - NP),
    "absent|np|timstof": ABSENT * NP,
    "absent|other|timstof": ABSENT * (1 - NP),
}
SEED = 20261212


def rr_of(better: np.ndarray, tied: np.ndarray, listed: np.ndarray) -> np.ndarray:
    """RR@25 per bag from the count of distinct identities scored above the truth and level with it; 0 where the
    truth is not in the issued list (`listed` false: absent from the catalogue and not written, or cut upstream)."""
    return np.where(listed, expected_rr(np.asarray(better, np.int64), np.asarray(tied, np.int64)), 0.0)


def headline(
    clusters: np.ndarray,
    cells: np.ndarray,
    rr: Mapping[str, np.ndarray],
    weights: Mapping[str, float] = MIX,
    contrasts: tuple[tuple[str, str], ...] = (),
    draws: int = 4096,
) -> dict:
    """Per arm: mean RR by cell and the weighted headline, each with a 95 % cluster-bootstrap interval; per contrast
    (a, b): the paired difference a - b. `cells` names each bag's cell; bags of cells without weight are reported but
    not mixed. Every weighted cell must have bags."""
    names = list(rr)
    values = np.column_stack([np.asarray(rr[k], np.float64) for k in names])
    assert len(values) == len(clusters) == len(cells), "arms, clusters and cells are one roster"
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1, "RR in [0, 1]"
    total = sum(weights.values())
    _, group = np.unique(clusters, return_inverse=True)
    n = int(group.max()) + 1
    rng = np.random.default_rng(SEED)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)]).astype(np.float64)
    present = sorted(set(cells.tolist()))
    missing = [c for c in weights if c not in present]
    assert not missing, f"weighted cells without bags: {missing}"
    mean = {}
    for c in present:
        mask = cells == c
        by = np.zeros((n, len(names) + 1))
        np.add.at(by, group[mask], np.c_[values[mask], np.ones(mask.sum())])
        sums = counts @ by
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[c] = sums[:, :-1] / sums[:, -1:]  # a draw without the cell: NaN, ignored by nanquantile
    mixed = sum(weights[c] / total * np.nan_to_num(mean[c], nan=np.nanmean(mean[c][1:], axis=0)) for c in weights)

    def ci(x):
        return np.nanquantile(x[1:], [0.025, 0.975], axis=0)

    out = {"clusters": n, "draws": draws, "weights": {c: weights[c] / total for c in weights}, "cells": {}, "headline": {}, "contrasts": {}}
    for c in present:
        lo, hi = ci(mean[c])
        mask = cells == c
        out["cells"][c] = {"bags": int(mask.sum()), "clusters": int(np.unique(group[mask]).size),
                           "rr": {k: [float(mean[c][0, i]), float(lo[i]), float(hi[i])] for i, k in enumerate(names)}}
    lo, hi = ci(mixed)
    out["headline"] = {k: [float(mixed[0, i]), float(lo[i]), float(hi[i])] for i, k in enumerate(names)}
    for a, b in contrasts:
        i, j = names.index(a), names.index(b)
        rec = {}
        for c, x in [*((c, mean[c]) for c in present), ("headline", mixed)]:
            d = x[:, i] - x[:, j]
            rec[c] = [float(d[0]), *np.nanquantile(d[1:], [0.025, 0.975]).tolist()]
        out["contrasts"][f"{a} - {b}"] = rec
    return out


def implied_absent_share(cell_rr: Mapping[str, float], public: float, np_share: float = NP) -> float:
    """The absent share a at which the mixture of a system's cell means equals its public score, NP share fixed:
    public = (1 - a) * present + a * absent. Outside [0, 1] means no mixture of these cells gives the public score."""
    present = np_share * cell_rr["present|np|timstof"] + (1 - np_share) * cell_rr["present|other|timstof"]
    absent = np_share * cell_rr["absent|np|timstof"] + (1 - np_share) * cell_rr["absent|other|timstof"]
    return float((present - public) / (present - absent))


def table(report: dict) -> pl.DataFrame:
    rows = [{"cell": c, "bags": v["bags"], "clusters": v["clusters"], **{k: f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for k, (m, lo, hi) in v["rr"].items()}}
            for c, v in report["cells"].items()]
    rows.append({"cell": "headline", "bags": None, "clusters": report["clusters"],
                 **{k: f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for k, (m, lo, hi) in report["headline"].items()}})
    return pl.DataFrame(rows)
