"""Conditional rank composition checks for the historical v7 rank-moment analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog

from casmi.eval import deltas
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.metric import MAX_RANK

SCORES = "tmp/serve_errors_20261128/w1_v7fix_oof_rr.parquet"
INDICES = "splits/queries.parquet"
RANK = np.arange(1, MAX_RANK + 1)


def decode_rr(rr):
    """Invert an archive's expected RR under a single uniform tie block.

    For fixed first rank i, a block ending before 25 has only 25-i choices.
    All longer blocks have credit sum(1/r, i..25) / length. Check the nearest
    length analytically and its neighbors, rejecting any ambiguous placement.
    A zero has zero mass at every observed rank whatever the tie block.
    """
    rr = np.asarray(rr)
    require(np.all(np.isfinite(rr) & (rr >= 0) & (rr <= 1)), "invalid original credit")
    values, inverse = np.unique(rr, return_inverse=True)
    rows = np.zeros((len(values), MAX_RANK))
    for i in np.flatnonzero(values > 0):
        hits = []
        for start in RANK:
            sums = (1.0 / RANK[start - 1 :]).cumsum()
            estimate = max(len(sums), round(sums[-1] / values[i]))
            lengths = np.r_[np.arange(1, len(sums)), np.arange(max(len(sums), estimate - 1), estimate + 2)]
            credit = sums[np.minimum(lengths, len(sums)) - 1] / lengths
            for size in lengths[np.abs(credit - values[i]) < 1e-12]:
                hits.append((start, size))
        require(len(hits) == 1, f"non-unique archive tie block for credit {values[i]} ({len(hits)} choices)")
        start, size = hits[0]
        rows[i, start - 1 : start - 1 + size] = 1 / size
    prob = rows[inverse]
    np.testing.assert_allclose(prob @ (1 / RANK), rr, atol=1e-12, rtol=0)
    return prob


def w1_ranks(data=Path("data")):
    """Project only original v7 RR from the registered W1 exact roster."""
    panel, masks, _ = deltas.exact_roster(*roster(data))
    indices = pl.read_parquet(checked(data / INDICES, deltas.SOURCES[INDICES]), columns=["mol_id"])
    grades = pl.read_parquet(checked(data / SCORES, deltas.SOURCES[SCORES]), columns=["qid", "rr_score_oof"])
    rows = (
        panel.select(pl.col("uid").str.split(":").list.get(1).cast(pl.Int64).alias("mol_id"))
        .join(indices.with_row_index("qid"), on="mol_id", how="left", validate="1:1", maintain_order="left")
        .join(grades, on="qid", how="left", validate="1:1", maintain_order="left")
    )
    require(rows.height == 845 and not any(rows.null_count().row(0)), "incomplete W1 v7 roster")
    return decode_rr(rows["rr_score_oof"].to_numpy()), masks


def min_tv(histograms, low, high):
    """Smallest total variation to any convex mixture of conditional tails.

    The null can freely split each rank across channels, so only the conditional
    tail mean RR constrains its shape. A compatible hidden mean can always be
    achieved by a convex combination of the endpoint full distributions.
    Replace their aggregate tail shape with any other having that mean and set
    the generated share at each rank to generated credit / total credit.
    """
    hist = np.atleast_2d(histograms)
    n, k = hist.shape
    require(n > 0 and k == MAX_RANK - 1 and np.all(hist >= 0), "invalid conditional histogram")
    np.testing.assert_allclose(hist.sum(axis=1), 1, atol=1e-10, rtol=0)
    require(0 <= low <= high <= 1, "incompatible interval")
    # x = [hidden tail law, mixture weights, absolute deviations].
    mean = np.r_[1 / RANK[1:], np.zeros(n + k)]
    change = np.column_stack([np.eye(k), -hist.T])
    out = linprog(
        np.r_[np.zeros(n + k), np.full(k, 0.5)],
        np.vstack([mean, -mean, np.block([[change, -np.eye(k)], [-change, -np.eye(k)]])]),
        np.r_[high, -low, np.zeros(2 * k)],
        [
            np.r_[np.ones(k), np.zeros(n + k)],
            np.r_[np.zeros(k), np.ones(n), np.zeros(k)],
        ],
        [1, 1],
    )
    require(out.success, "unresolved conditional shape comparison")
    hidden, weights = out.x[:k], out.x[k : k + n]
    np.testing.assert_allclose(0.5 * np.abs(hidden - weights @ hist).sum(), out.fun, atol=1e-9)
    return {"min_tv": float(out.fun), "one_witness": weights.tolist(), "mean": float(mean @ out.x)}


def composition(prob, masks, intervals, public, detailed=False):
    require(prob.shape == (845, MAX_RANK), "wrong rank projection")
    classes = {"member": masks["v13_C1C2"], "masked": masks["c3"]}
    weight = 0.85 / 607 * classes["member"] + 0.15 / 238 * classes["masked"]
    require(np.all(classes["member"] ^ classes["masked"]), "nonpartition")
    mixes = {"fixed": ["fixed"], "two": list(classes)}
    if detailed:
        cells = ["v13_C1", "v13_C2_np", "v13_C2_nonnp", "c3"]
        classes.update({k: masks[k] for k in cells})
        mixes["four"] = cells
    laws = {"fixed": weight @ prob}
    laws.update({k: prob[m].mean(axis=0) for k, m in classes.items()})
    # Empty classes supply no conditional tail distribution.
    hist = {k: p[1:] / p[1:].sum() for k, p in laws.items() if p[1:].sum() > 0}
    return {
        "summary": {
            k: {
                "rr": float(p @ (1 / RANK)),
                "head": float(p[0]),
                "tail": float(p[1:].sum()),
                "mean_tail_rr": float(hist[k] @ (1 / RANK[1:])) if k in hist else None,
            }
            for k, p in laws.items()
        },
        "full_distribution": {
            label: {
                name: {
                    "classes": cells,
                    **pop.full_tv([laws[c] for c in cells]),
                }
                for name, cells in mixes.items()
            }
            for label, pop in public.items()
        },
        "fits": {
            label: {
                name: {
                    "classes": [c for c in cells if c in hist],
                    **min_tv([hist[c] for c in cells if c in hist], *limits),
                }
                for name, cells in mixes.items()
            }
            for label, limits in intervals.items()
        },
    }
