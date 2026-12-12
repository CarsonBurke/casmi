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
    return np.where(listed, expected_rr(np.asarray(better, np.int64), np.asarray(tied, np.int64)), 0.0)


def headline(
    clusters: np.ndarray,
    cells: np.ndarray,
    rr: Mapping[str, np.ndarray],
    weights: Mapping[str, float] = MIX,
    contrasts: tuple[tuple[str, str], ...] = (),
    draws: int = 4096,
) -> dict:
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
            mean[c] = sums[:, :-1] / sums[:, -1:]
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
    present = np_share * cell_rr["present|np|timstof"] + (1 - np_share) * cell_rr["present|other|timstof"]
    absent = np_share * cell_rr["absent|np|timstof"] + (1 - np_share) * cell_rr["absent|other|timstof"]
    return float((present - public) / (present - absent))


def table(report: dict) -> pl.DataFrame:
    rows = [{"cell": c, "bags": v["bags"], "clusters": v["clusters"], **{k: f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for k, (m, lo, hi) in v["rr"].items()}}
            for c, v in report["cells"].items()]
    rows.append({"cell": "headline", "bags": None, "clusters": report["clusters"],
                 **{k: f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for k, (m, lo, hi) in report["headline"].items()}})
    return pl.DataFrame(rows)
