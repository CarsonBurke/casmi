"""Dense, ID-free inference for the guarded multi-key C3 policy."""

from __future__ import annotations

import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import MAX_RANK

SLOTS = (1, 2, 3, 5)
CAP = 3
ACTIONS = [()] + [a for k in range(1, CAP + 1) for a in combinations_with_replacement(SLOTS, k)]
WIDTHS = np.asarray([len(a) for a in ACTIONS])
FEATURES = (
    "p_absent", "formula_posterior", "draw_count", "draw_share", "formula_draw_share",
    "draw_entropy", "formula_draw_entropy", "writer_pmi", "writer_canon_gap",
)
KEYS = ("qid", "key")
FORMAT = "casmi-c3-placement-v1"


def feature_arrays(data: pl.DataFrame, requests: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    posterior = np.maximum(data["formula_posterior"].to_numpy(), np.finfo(float).tiny)
    values = [data["p_absent"].to_numpy(), np.log(posterior), np.log1p(data["draw_count"].to_numpy())]
    values.extend(data[c].to_numpy() for c in FEATURES[3:])
    aggregate = data.group_by("qid").agg(
        pl.col("formula_posterior", "draw_share", "writer_pmi", "writer_canon_gap").max(),
        pl.col("draw_entropy", "formula_draw_entropy").first(),
    ).select("qid", "formula_posterior", "draw_share", "draw_entropy", "formula_draw_entropy",
             "writer_pmi", "writer_canon_gap")
    query = requests.select("qid", "p_absent").join(aggregate, on="qid", how="left", validate="1:1",
                                                    maintain_order="left")
    return np.column_stack(values), query.drop("qid").to_numpy()


def standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(x)
    count = finite.sum(0)
    mean = np.divide(np.where(finite, x, 0.).sum(0), count, out=np.zeros(x.shape[1]), where=count > 0)
    scale = np.where(finite, x, mean).std(axis=0)
    scale[scale < 1e-8] = 1
    return mean, scale


def standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    observed = np.isfinite(x)
    centered = np.where(observed, (x - mean) / scale, 0.)
    return np.concatenate((centered, (~observed).astype(float)), axis=1)


def conditional_p(v: np.ndarray, owner: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Give exact keys a shared normalizer with an unissued state of logit zero."""
    max_per = np.zeros(n)
    np.maximum.at(max_per, owner, v)
    exp = np.exp(v - max_per[owner])
    log_z = max_per + np.log(np.exp(-max_per) + np.bincount(owner, weights=exp, minlength=n))
    return np.exp(v - log_z[owner]), log_z


def risk_basis(z: np.ndarray) -> np.ndarray:
    """Bound squared and cross features for robust, compact displacement regression."""
    h = np.tanh(z)
    a, b = np.triu_indices(h.shape[1])
    return np.column_stack((np.ones(len(h)), h, h[:, a] * h[:, b]))


def positions(gaps: np.ndarray) -> np.ndarray:
    """Map requested incumbent slots to final ranks, accounting for earlier insertions."""
    ranks = np.zeros((len(gaps), len(ACTIONS), CAP), dtype=np.int32)
    for i, a in enumerate(ACTIONS[1:], 1):
        ranks[:, i, :len(a)] = gaps[:, [SLOTS.index(s) for s in a]] + np.arange(len(a))
    return ranks


def top_candidates(keys: np.ndarray, owner: np.ndarray, p: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(owner, minlength=n)
    order = np.lexsort((keys, -p, owner))
    start = np.r_[0, np.cumsum(counts)]
    top = np.full((n, CAP), None, dtype=object)
    probs = np.zeros((n, CAP))
    for i, (lo, hi) in enumerate(zip(start[:-1], start[1:], strict=True)):
        take = order[lo:min(hi, lo + CAP)]
        top[i, :len(take)] = keys[take]
        probs[i, :len(take)] = p[take]
    return top, probs, counts


def decide(p: np.ndarray, ranks: np.ndarray, loss: np.ndarray, counts: np.ndarray, admit: np.ndarray) -> np.ndarray:
    rr = np.divide(1, ranks, out=np.zeros_like(ranks, dtype=float), where=(ranks > 0) & (ranks <= MAX_RANK))
    value = (rr * p[:, None]).sum(-1) - loss
    width = np.where(admit, np.minimum(counts, CAP), 0)
    return np.where(WIDTHS[None] <= width[:, None], value, -np.inf).argmax(1)


def _vector(d: dict, name: str, shape: tuple[int, ...]) -> np.ndarray:
    x = np.asarray(d[name], dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"invalid C3 calibration array {name}")
    return x


class Placement:
    """The deployable artifact stores aggregate fitted coefficients without calibration queries."""

    def __init__(self, config: dict):
        if config.get("format") != FORMAT or tuple(config.get("features", ())) != FEATURES:
            raise ValueError("invalid C3 calibration feature contract")
        n, nq = len(FEATURES), 7
        self.candidate_mean = _vector(config, "candidate_mean", (n,))
        self.candidate_scale = _vector(config, "candidate_scale", (n,))
        self.candidate_w = _vector(config, "candidate_w", (1 + 2 * n,))
        self.query_mean = _vector(config, "query_mean", (nq,))
        self.query_scale = _vector(config, "query_scale", (nq,))
        shape = (risk_basis(np.zeros((1, 2 * nq))).shape[1], len(ACTIONS))
        self.query_w = _vector(config, "query_w", shape)
        if (self.candidate_scale <= 0).any() or (self.query_scale <= 0).any() or self.query_w[:, 0].any():
            raise ValueError("invalid C3 calibration scales or skip price")

    @classmethod
    def load(cls, path: Path) -> Placement:
        return cls(json.loads(path.read_text()))

    def predict(self, cx: np.ndarray, owner: np.ndarray, qx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = standardize(cx, self.candidate_mean, self.candidate_scale)
        logits = self.candidate_w[0] + z @ self.candidate_w[1:]
        p, _ = conditional_p(logits, owner, len(qx))
        w = standardize(qx, self.query_mean, self.query_scale)
        loss = np.clip(risk_basis(w) @ self.query_w, 0., 1.)
        return p, loss

    def plan(self, candidates: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
        """Select exact keys and slots for a validated single-acquisition roster."""
        if candidates.select(KEYS).is_duplicated().any() or requests["qid"].is_duplicated().any():
            raise ValueError("C3 plan requires unique query/key pairs")
        query = requests.sort("qid")
        candidates = candidates.sort(KEYS)
        if not candidates.join(query.select("qid"), on="qid", how="anti").is_empty():
            raise ValueError("C3 candidate is outside its signed request set")
        expected = candidates.join(query.select("qid", p_route=pl.col("p_absent")), on="qid", validate="m:1")
        if not expected["p_absent"].equals(expected["p_route"], check_names=False, check_dtypes=False):
            raise ValueError("C3 proposal absence probability differs from routing")
        owner = np.searchsorted(query["qid"].to_numpy(), candidates["qid"].to_numpy())
        cx, qx = feature_arrays(candidates, query)
        p, loss = self.predict(cx, owner, qx)
        top, probs, counts = top_candidates(candidates["key"].to_numpy(), owner, p, len(query))
        gaps = query.select(*(f"gap_{s}" for s in SLOTS)).to_numpy()
        actions = decide(probs, positions(gaps), loss, counts, query["admit"].to_numpy())
        return pl.DataFrame({
            "qid": query["qid"],
            "keys": pl.Series([top[i, :WIDTHS[k]].tolist() for i, k in enumerate(actions)], dtype=pl.List(pl.String)),
            "slots": pl.Series([list(ACTIONS[k]) for k in actions], dtype=pl.List(pl.Int32)),
        })
