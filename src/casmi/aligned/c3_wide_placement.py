"""Aggregate-only placement for the score-routed C3 suffix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.aligned.c3_placement import (
    ACTIONS,
    SLOTS,
    WIDTHS,
    _vector,
    conditional_p,
    decide,
    positions,
    risk_basis,
    standardize,
    top_candidates,
)

FORMAT = "casmi-c3-wide-placement-v1"
WIDTH = 16
READERS = ("omni", "e2e")
KEYS = ("qid", "key")


def feature_names(readers: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if tuple(r for r in READERS if r in readers) != readers:
        raise ValueError("unknown, repeated, or out-of-order C3 verifier channels")
    channels = ("writer", *readers)
    return (
        ("p_absent", "log_draw_count", "draw_share", *(f"{s}_{f}" for s in channels for f in ("z", "rank"))),
        ("p_absent", "num_candidates", "draw_entropy", "draw_peak",
         *(f"{s}_{f}" for s in channels for f in ("top", "gap"))),
    )


def feature_arrays(rows: pl.DataFrame, requests: pl.DataFrame,
                   readers: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Use the same retained-key features for held replay and live inference."""
    cand_names, query_names = feature_names(readers)
    channels = ("writer", *readers)
    rows = rows.with_columns(
        *(pl.when(pl.col(s).is_finite()).then(pl.col(s).cast(pl.Float64)).alias(s) for s in channels),
        log_draw_count=pl.col("draw_count").log1p(),
        draw_share=pl.col("draw_count") / pl.col("draw_count").sum().over("qid"),
    )
    q_summary = [
        pl.len().alias("num_candidates"),
        (-pl.col("draw_share") * pl.col("draw_share").log()).sum().alias("draw_entropy"),
        pl.col("draw_share").max().alias("draw_peak"),
    ]
    values = []
    for name in channels:
        score = pl.col(name)
        center = score.mean().over("qid")
        scale = score.std(ddof=0).over("qid").clip(lower_bound=1e-8)
        count = score.count().over("qid")
        rank = score.rank(method="average", descending=True).over("qid")
        values.extend([
            ((score - center) / scale).alias(f"{name}_z"),
            ((count - rank) / (count - 1).clip(lower_bound=1)).alias(f"{name}_rank"),
        ])
        top = score.sort(descending=True, nulls_last=True)
        q_summary.extend([top.first().alias(f"{name}_top"),
                          (top.first() - top.get(1, null_on_oob=True)).alias(f"{name}_gap")])
    agg = requests.select("qid", "p_absent").join(
        rows.group_by("qid").agg(*q_summary), on="qid", how="left",
        validate="1:1", maintain_order="left",
    )
    return rows.with_columns(*values).select(cand_names).to_numpy(), agg.select(query_names).to_numpy()


class WidePlacement:
    """Issue calibrated keys with aggregate coefficients and no fitted query bank."""

    def __init__(self, config: dict):
        if config.get("format") != FORMAT or config.get("width") != WIDTH:
            raise ValueError("invalid widened C3 placement format or candidate width")
        self.readers = tuple(config["readers"])
        c, q = feature_names(self.readers)
        if tuple(config["candidate_features"]) != c or tuple(config["query_features"]) != q:
            raise ValueError("C3 calibration feature contract changed")
        self.risk = float(config["risk"])
        if self.risk not in (1., 2.):
            raise ValueError("unsupported calibrated placement risk")
        n, m = len(c), len(q)
        self.candidate_mean = _vector(config, "candidate_mean", (n,))
        self.candidate_scale = _vector(config, "candidate_scale", (n,))
        self.candidate_w = _vector(config, "candidate_w", (1 + 2 * n,))
        self.query_mean = _vector(config, "query_mean", (m,))
        self.query_scale = _vector(config, "query_scale", (m,))
        self.query_w = _vector(config, "query_w", (risk_basis(np.zeros((1, 2 * m))).shape[1], len(ACTIONS)))
        if (self.candidate_scale <= 0).any() or (self.query_scale <= 0).any() or self.query_w[:, 0].any():
            raise ValueError("invalid C3 calibration scales or skip price")

    @classmethod
    def load(cls, path: Path) -> WidePlacement:
        return cls(json.loads(path.read_text()))

    def predict(self, cx: np.ndarray, owner: np.ndarray, qx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = standardize(cx, self.candidate_mean, self.candidate_scale)
        logits = np.column_stack((np.ones(len(z)), z)) @ self.candidate_w
        p, log_z = conditional_p(logits, owner, len(qx))
        query = standardize(qx, self.query_mean, self.query_scale)
        cost = np.clip(risk_basis(query) @ self.query_w, 0., 1.)
        return p, cost, log_z

    def plan(self, candidates: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
        """Use signed runtime admissions and intact incumbent tie boundaries."""
        if candidates.select(KEYS).is_duplicated().any() or requests["qid"].is_duplicated().any():
            raise ValueError("C3 plan requires unique query/key pairs")
        query = requests.sort("qid")
        candidates = candidates.sort(KEYS)
        if not candidates.join(query.select("qid"), on="qid", how="anti").is_empty():
            raise ValueError("C3 candidate is outside its signed request set")
        expected = candidates.join(query.select("qid", p_route=pl.col("p_absent")), on="qid", validate="m:1")
        if (not expected["p_absent"].equals(expected["p_route"], check_names=False, check_dtypes=False)
                or (candidates.group_by("qid").len()["len"].max() or 0) > WIDTH
                or not candidates["writer"].is_finite().fill_null(False).all()
                or not (candidates["draw_count"] > 0).fill_null(False).all()):
            raise ValueError("C3 proposals change calibrated route scores, counts or width")
        arrival = query["qid"].to_numpy()
        owner = np.searchsorted(arrival, candidates["qid"].to_numpy())
        cx, qx = feature_arrays(candidates, query, self.readers)
        p, cost, _ = self.predict(cx, owner, qx)
        top, probs, counts = top_candidates(candidates["key"].to_numpy(), owner, p, len(query))
        gaps = query.select(*(f"gap_{s}" for s in SLOTS)).to_numpy()
        actions = decide(probs, positions(gaps), self.risk * cost, counts, query["admit"].to_numpy())
        return pl.DataFrame({
            "qid": query["qid"],
            "keys": pl.Series([top[i, :WIDTHS[a]].tolist() for i, a in enumerate(actions)], dtype=pl.List(pl.String)),
            "slots": pl.Series([list(ACTIONS[a]) for a in actions], dtype=pl.List(pl.Int32)),
        })
