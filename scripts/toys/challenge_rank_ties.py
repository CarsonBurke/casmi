"""Measure exact expected reciprocal rank for score-tied within-formula permutations of W1 slots."""

import json
from math import comb
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import expected_rr
from casmi.usage import Scope, process

SOURCE = Path("data/tmp/c2rank_20261119/headroom")
OUT = Path("data/tmp/toys_20261119/astra/challenge")
SCORES = {"c2": "c2_canon", "F": "fwd_readout", "inv": "joint_mean", "c2prior": "c2_prior", "c2pmi": "c2_pmi"}


def win_probability(all_scores, outside_truth, slots, score, truth):
    # Random truth assignments inside each scorer tie block and an independent uniform order
    # within each globally tied W1 score. Integrate the chance of no positive up to rank r.
    def choose(n, k):
        return comb(n, k) if 0 <= k <= n else 0

    blocks = []
    for val in np.unique(score[truth]):
        k = int((score[truth] == val).sum())
        lo, length = int((score > val).sum()), int((score == val).sum())
        blocks.append((slots[lo : lo + length], length, k, comb(length, k)))
    no_hit = 1.0
    rr = 0.0
    for j, val in enumerate(all_scores[:25]):
        if (outside_truth < val).any():
            rr += no_hit / (j + 1)
            break
        fixed = int((outside_truth == val).sum())
        start, end = np.searchsorted(all_scores, val, "left"), np.searchsorted(all_scores, val, "right")
        total, take = int(end - start), int(j + 1 - start)
        prob = np.ones(1)
        for z, n, k, den in blocks:
            h, e = int(np.searchsorted(z, val, "left")), int((z == val).sum())
            if h == 0 and e == 0:
                continue
            sub = [choose(e, count) * choose(n - h - e, k - count) / den for count in range(min(k, e) + 1)]
            prob = np.convolve(prob, sub)
        survival = sum(pr * choose(total - i - fixed, take) / comb(total, take) for i, pr in enumerate(prob))
        rr += (no_hit - survival) / (j + 1)
        no_hit = survival
        if no_hit == 0:
            break
    return rr


def read():
    h = pl.read_parquet(SOURCE / "headroom.parquet").filter(cls="C2")
    frame = (
        pl.scan_parquet(SOURCE / "serving.parquet")
        .filter(pl.col("qid").is_in(h["qid"].implode()))
        .select("qid", "group", "is_true", "rank_score", *SCORES.values())
        .collect()
    )
    output = []
    for (qid,), sub in frame.group_by("qid"):
        truth = sub["is_true"].to_numpy()
        if not truth.any():
            continue
        grp = sub["group"].fill_null(False).to_numpy()
        assert (grp & truth).any()
        w = sub["rank_score"].to_numpy().astype(float)
        all_ranks = np.sort(-w)
        w1_slots = np.sort(-w[grp])
        lo = np.searchsorted(all_ranks, w1_slots, "left")
        hi = np.searchsorted(all_ranks, w1_slots, "right")
        values = expected_rr(lo, hi - lo - 1)
        t = truth[grp]
        for arm, col in SCORES.items():
            s = sub[col].to_numpy().astype(float)[grp]
            s[np.isnan(s)] = -np.inf
            ts = s[t].max()
            better = (s > ts).sum()
            tied = (s == ts).sum()
            assert tied > 0
            if truth.sum() == 1:
                ev = values[better : better + tied].mean()
            else:
                ev = win_probability(all_ranks, -w[~grp & truth], w1_slots, s, t)
            output.append(dict(qid=qid, arm=arm, exact=ev, tie=int(tied), n_true=int(truth.sum())))
    x = pl.DataFrame(output)
    result = []
    for arm in SCORES:
        side = (
            h.select("qid", "pool", as_reported="rr_" + arm)
            .join(x.filter(arm=arm), on="qid", how="left")
            .with_columns(pl.col("as_reported", "exact").fill_null(0))
            .with_columns(d=pl.col("exact") - pl.col("as_reported"))
        )
        result += (
            side.group_by("pool")
            .agg(
                pl.len().alias("n"),
                pl.col("exact", "as_reported", "d").mean(),
                any_tie=(pl.col("tie") > 1).sum(),
                multi=(pl.col("n_true") > 1).sum(),
                changed_single=((pl.col("d").abs() > 1e-8) & (pl.col("n_true") == 1)).sum(),
                changed=(pl.col("d").abs() > 1e-8).sum(),
                max_abs=pl.col("d").abs().max(),
            )
            .with_columns(arm=pl.lit(arm))
            .to_dicts()
        )
    return result


if __name__ == "__main__":
    with Scope(whole=True) as scope:
        result = read()
    (OUT / "rank_ties.json").write_text(
        json.dumps(dict(result=result, scope=scope.report(), process=process()), indent=2)
    )
