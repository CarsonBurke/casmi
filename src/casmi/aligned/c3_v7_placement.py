"""Width-invariant 3-engine Stage-3 C3 placement calibrator (`active-v7`).

Drop-in replacement for `WidePlacement` inside `casmi.aligned.c3_issuance.issue(...)`.
Fixes K=48/64 mean/std dilution by using top-referenced score gaps `(sc - top1) / std`
and reciprocal ranks `1 / (1 + rank)` alongside separate orthogonal writer channels
(`v5_canon`, `v4_canon`, `v5_pmi`), blind DB canonical gaps (`v5_gap`, `v4_gap`),
and multi-engine consensus (`n_eng`, per-engine draw counts & inverse ranks).
"""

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

FORMAT = "casmi-c3-v7-3eng-placement-v1"
SUPPORTED_WIDTHS = (16, 48, 64)
READERS = ("omni", "e2e")
KEYS = ("qid", "key")
BASE_CAND_FEATURES = (
    "p_absent",
    "log_dc_v4",
    "log_dc_v5",
    "log_dc_cd2",
    "draw_share",
    "v5_gap_f",
    "v4_gap_f",
    "n_eng",
    "in_cd2",
    "inv_r_v4",
    "inv_r_v5",
    "inv_r_cd2",
)
BASE_QUERY_FEATURES = (
    "p_absent",
    "num_cands",
    "draw_entropy",
    "draw_peak",
    "max_v5_gap",
    "max_v4_gap",
    "max_n_eng",
)


def feature_names(readers: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if tuple(r for r in READERS if r in readers) != readers:
        raise ValueError(f"unknown, repeated, or out-of-order C3 v7 verifier channels: {readers}")
    channels = ("v5_canon", "v4_canon", "v5_pmi", *readers)
    cand = (*BASE_CAND_FEATURES, *(f"{s}_{f}" for s in channels for f in ("topz", "rr")))
    query = (*BASE_QUERY_FEATURES, *(f"{s}_{f}" for s in channels for f in ("top", "gap")))
    return cand, query


def feature_arrays(
    rows: pl.DataFrame,
    requests: pl.DataFrame,
    readers: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact width-invariant candidate & query feature matrices (100% blind)."""
    cand_names, query_names = feature_names(readers)
    channels = ("v5_canon", "v4_canon", "v5_pmi", *readers)
    rows = rows.with_columns(
        *(pl.when(pl.col(s).is_finite()).then(pl.col(s).cast(pl.Float64)).alias(s) for s in channels),
        in_v4=(pl.col("r_v4") < 999).cast(pl.Float64),
        in_v5=(pl.col("r_v5") < 999).cast(pl.Float64),
        in_cd2=(pl.col("r_cd2") < 999).cast(pl.Float64),
        log_dc_v4=pl.col("dc_v4").cast(pl.Float64).log1p(),
        log_dc_v5=pl.col("dc_v5").cast(pl.Float64).log1p(),
        log_dc_cd2=pl.col("dc_cd2").cast(pl.Float64).log1p(),
        draw_share=pl.col("draw_count").cast(pl.Float64) / pl.col("draw_count").cast(pl.Float64).sum().over("qid"),
        v5_gap_f=pl.when(pl.col("v5_gap").is_finite()).then(pl.col("v5_gap").cast(pl.Float64)).otherwise(None),
        v4_gap_f=pl.when(pl.col("v4_gap").is_finite()).then(pl.col("v4_gap").cast(pl.Float64)).otherwise(None),
        inv_r_v4=1.0 / (2.0 + pl.col("r_v4").cast(pl.Float64).clip(upper_bound=64.0)),
        inv_r_v5=1.0 / (2.0 + pl.col("r_v5").cast(pl.Float64).clip(upper_bound=64.0)),
        inv_r_cd2=1.0 / (2.0 + pl.col("r_cd2").cast(pl.Float64).clip(upper_bound=64.0)),
    ).with_columns(
        n_eng=pl.col("in_v4") + pl.col("in_v5") + pl.col("in_cd2"),
    )

    q_summary = [
        pl.len().cast(pl.Float64).alias("num_cands"),
        (-pl.col("draw_share") * pl.col("draw_share").clip(lower_bound=1e-12).log()).sum().alias("draw_entropy"),
        pl.col("draw_share").max().alias("draw_peak"),
        pl.col("v5_gap_f").max().alias("max_v5_gap"),
        pl.col("v4_gap_f").max().alias("max_v4_gap"),
        pl.col("n_eng").max().alias("max_n_eng"),
    ]
    values = []
    for name in channels:
        sc = pl.col(name)
        top1 = sc.max().over("qid")
        scale = sc.std(ddof=0).over("qid").clip(lower_bound=1e-8)
        rank = sc.rank(method="average", descending=True).over("qid")
        values.extend([
            ((sc - top1) / scale).alias(f"{name}_topz"),
            (1.0 / (1.0 + rank)).alias(f"{name}_rr"),
        ])
        s_ord = sc.sort(descending=True, nulls_last=True)
        q_summary.extend([
            s_ord.first().alias(f"{name}_top"),
            (s_ord.first() - s_ord.get(1, null_on_oob=True)).alias(f"{name}_gap"),
        ])
    agg = requests.select("qid", pl.col("p_absent").cast(pl.Float64)).join(
        rows.group_by("qid").agg(*q_summary),
        on="qid",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    return (
        rows.with_columns(*values).select(cand_names).to_numpy(),
        agg.select(query_names).to_numpy(),
    )


def model_config(
    fitted: dict,
    readers: tuple[str, ...],
    *,
    width: int,
    pool_name: str,
    risk: float = 1.0,
    router: str = "legacy",
) -> dict:
    if width not in SUPPORTED_WIDTHS:
        raise ValueError(f"unsupported v7 placement width: {width} (expected one of {SUPPORTED_WIDTHS})")
    c, q = feature_names(readers)
    return {
        **{
            k: fitted[k]
            for k in ("candidate_mean", "candidate_scale", "candidate_w", "query_mean", "query_scale", "query_w")
        },
        "format": FORMAT,
        "width": int(width),
        "pool": str(pool_name),
        "router": str(router),
        "readers": list(readers),
        "risk": float(risk),
        "candidate_features": list(c),
        "query_features": list(q),
    }


class V7Placement:
    """Aggregate-only width-invariant 3-engine C3 placement (no query bank serialized)."""

    def __init__(self, config: dict):
        if config.get("format") != FORMAT:
            raise ValueError(f"invalid v7 placement format: {config.get('format')}")
        self.width = int(config["width"])
        if self.width not in SUPPORTED_WIDTHS:
            raise ValueError(f"unsupported v7 placement width: {self.width}")
        self.pool = str(config.get("pool", f"w{self.width}"))
        self.router = str(config.get("router", "legacy"))
        self.readers = tuple(config["readers"])
        c, q = feature_names(self.readers)
        if tuple(config["candidate_features"]) != c or tuple(config["query_features"]) != q:
            raise ValueError("v7 placement feature contract mismatch")
        self.risk = float(config["risk"])
        if self.risk not in (1.0, 2.0):
            raise ValueError(f"unsupported v7 placement risk multiplier: {self.risk}")
        n, m = len(c), len(q)
        self.candidate_mean = _vector(config, "candidate_mean", (n,))
        self.candidate_scale = _vector(config, "candidate_scale", (n,))
        self.candidate_w = _vector(config, "candidate_w", (1 + 2 * n,))
        self.query_mean = _vector(config, "query_mean", (m,))
        self.query_scale = _vector(config, "query_scale", (m,))
        self.query_w = _vector(config, "query_w", (risk_basis(np.zeros((1, 2 * m))).shape[1], len(ACTIONS)))
        if (self.candidate_scale <= 0).any() or (self.query_scale <= 0).any() or self.query_w[:, 0].any():
            raise ValueError("invalid v7 placement scales or non-zero skip cost")

    @classmethod
    def load(cls, path: Path) -> V7Placement:
        return cls(json.loads(path.read_text()))

    def predict(self, cx: np.ndarray, owner: np.ndarray, qx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = standardize(cx, self.candidate_mean, self.candidate_scale)
        logits = np.column_stack((np.ones(len(z)), z)) @ self.candidate_w
        p, log_z = conditional_p(logits, owner, len(qx))
        query = standardize(qx, self.query_mean, self.query_scale)
        cost = np.clip(risk_basis(query) @ self.query_w, 0.0, 1.0)
        return p, cost, log_z

    def plan(self, candidates: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
        """Exact `c3_issuance.issue`-compatible placement plan on admitted queries."""
        if candidates.select(KEYS).is_duplicated().any() or requests["qid"].is_duplicated().any():
            raise ValueError("v7 C3 plan requires unique query/key pairs")
        query = requests.sort("qid")
        candidates = candidates.sort(KEYS)
        if not candidates.join(query.select("qid"), on="qid", how="anti").is_empty():
            raise ValueError("v7 C3 candidate is outside its signed request set")
        if (candidates.group_by("qid").len()["len"].max() or 0) > self.width:
            raise ValueError(f"v7 C3 candidate pool exceeds calibrated width {self.width}")
        if not candidates["v5_canon"].is_finite().fill_null(False).all():
            raise ValueError("v7 C3 candidates require finite v5_canon scores")
        if not candidates["v4_canon"].is_finite().fill_null(False).all():
            raise ValueError("v7 C3 candidates require finite v4_canon scores")
        for r in self.readers:
            if r not in candidates.columns or not candidates[r].is_finite().fill_null(False).all():
                raise ValueError(f"v7 C3 candidates require finite {r} verifier scores")

        arrival = query["qid"].to_numpy()
        owner = np.searchsorted(arrival, candidates["qid"].to_numpy())
        if "p_absent" in candidates.columns:
            cp = candidates["p_absent"].cast(pl.Float64).to_numpy()
            qp = query["p_absent"].cast(pl.Float64).to_numpy()[owner]
            if not np.allclose(cp, qp, rtol=0.0, atol=1e-12, equal_nan=False):
                raise ValueError("v7 C3 candidate p_absent disagrees with signed route p_absent")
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
