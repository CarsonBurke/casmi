from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import polars as pl

from casmi.core.metric import expected_rr

CELLS = ("present|np|timstof", "present|other|timstof", "absent|np|timstof", "absent|other|timstof")


def mixture(absent: float, natural: float) -> dict[str, float]:
    return dict(zip(CELLS, ((1 - absent) * natural, (1 - absent) * (1 - natural), absent * natural, absent * (1 - natural)), strict=True))


SEED = 20261212


def rr_of(better: np.ndarray, tied: np.ndarray, listed: np.ndarray) -> np.ndarray:
    return np.where(listed, expected_rr(np.asarray(better, np.int64), np.asarray(tied, np.int64)), 0.0)


def headline(
    clusters: np.ndarray,
    cells: np.ndarray,
    rr: Mapping[str, np.ndarray],
    mixtures: Mapping[str, Mapping[str, float]],
    declared: Mapping[str, Mapping[str, float]] | None = None,
    contrasts: tuple[tuple[str, str], ...] = (),
    draws: int = 4096,
) -> dict:
    names = list(rr)
    declared = declared or {}
    values = np.column_stack([np.asarray(rr[k], np.float64) for k in names])
    assert len(values) == len(clusters) == len(cells)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    _, group = np.unique(clusters, return_inverse=True)
    n = int(group.max()) + 1
    rng = np.random.default_rng(SEED)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)]).astype(np.float64)
    measured = sorted(set(cells.tolist()))
    assert not set(measured) & set(declared), "a declared cell has measured bags"
    mean = {}
    for c in measured:
        mask = cells == c
        by = np.zeros((n, len(names) + 1))
        np.add.at(by, group[mask], np.c_[values[mask], np.ones(mask.sum())])
        sums = counts @ by
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[c] = sums[:, :-1] / sums[:, -1:]
        mean[c] = np.where(np.isfinite(mean[c]), mean[c], mean[c][0])
    for c, given in declared.items():
        mean[c] = np.tile(np.array([given[k] for k in names]), (draws + 1, 1))

    def ci(x):
        return np.quantile(x[1:], [0.025, 0.975], axis=0)

    out = {"clusters": n, "draws": draws, "cells": {}, "declared": {c: dict(v) for c, v in declared.items()}, "mixtures": {}, "contrasts": {}}
    for c in measured:
        lo, hi = ci(mean[c])
        mask = cells == c
        out["cells"][c] = {"bags": int(mask.sum()), "clusters": int(np.unique(group[mask]).size),
                           "rr": {k: [float(mean[c][0, i]), float(lo[i]), float(hi[i])] for i, k in enumerate(names)}}
    mixed = {}
    for label, weights in mixtures.items():
        missing = [c for c in weights if c not in mean]
        assert not missing, f"{label}: weighted cells neither measured nor declared: {missing}"
        assert abs(sum(weights.values()) - 1) < 1e-9, f"{label}: weights sum to {sum(weights.values())}"
        mixed[label] = sum(w * mean[c] for c, w in weights.items())
        lo, hi = ci(mixed[label])
        out["mixtures"][label] = {"weights": dict(weights), "rr": {k: [float(mixed[label][0, i]), float(lo[i]), float(hi[i])] for i, k in enumerate(names)}}
    for a, b in contrasts:
        i, j = names.index(a), names.index(b)
        rec = {}
        for c, x in [*((c, mean[c]) for c in measured), *mixed.items()]:
            d = x[:, i] - x[:, j]
            rec[c] = [float(d[0]), *np.quantile(d[1:], [0.025, 0.975]).tolist()]
        out["contrasts"][f"{a} - {b}"] = rec
    return out


def implied_absent_share(present: float, absent: float, public: float) -> float:
    return float((present - public) / (present - absent))


def table(report: dict) -> pl.DataFrame:
    def cut(rr):
        return {k: f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for k, (m, lo, hi) in rr.items()}

    rows = [{"cell": c, "bags": v["bags"], "clusters": v["clusters"], **cut(v["rr"])} for c, v in report["cells"].items()]
    rows += [{"cell": f"declared {c}", "bags": 0, "clusters": 0, **{k: f"{x:.4f}" for k, x in v.items()}} for c, v in report["declared"].items()]
    rows += [{"cell": f"mixture {c}", "bags": None, "clusters": report["clusters"], **cut(v["rr"])} for c, v in report["mixtures"].items()]
    return pl.DataFrame(rows)
