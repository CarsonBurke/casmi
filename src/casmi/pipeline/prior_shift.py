"""Test-time prior adaptation: transductive label-shift estimation over candidate prior patterns.

The rankers read candidate-side prior evidence (database membership, popularity, generation provenance, how
natural-product-typical its structural environments are), so their posteriors carry the training population's
prior over *what kind of molecule the truth is*. On a target population with a different mix (label shift),
Saerens, Latinne and Decaestecker (2002) re-estimate the class prior from unlabelled target posteriors by EM.
Here the "class" of a query is the prior *pattern* of its true candidate, and the prior is log-linear in a few
categorical factors read from candidate attributes only (`FACTORS`; never from truths):

    q_t(c | x) ∝ p_s(c | x) · exp(θ · φ(c)),          null ("truth not shortlisted") ∝ p_s(null | x) · exp(θ_0)

with p_s the calibrated source posterior and φ(c) the dummy coding of c's pattern. One-hot patterns make this
the original EM's w_b = π_t(b) / π_s(b); main effects keep the parameter count small (12 tilts plus the null
with the default factors) for about 400 test queries. θ maximises the target marginal likelihood (the EM fixed
point) under a Gaussian prior toward no shift:

    L(θ) = Σ_q log(Σ_p M_qp e^{θ·φ_p} + P_q0 e^{θ_0}) − Q log Z(θ) − ridge/2 |θ|²,
    Z(θ) = Σ_p m_p e^{θ·φ_p} + m_0 e^{θ_0},

where M_qp is query q's calibrated posterior mass on pattern p, P_q0 its null mass, and m the source's mean
posterior mass per pattern (so Z normalises the density ratio to mean one on the source, and θ = 0 is the
stationary point when target and source agree). The adapted ranking is the calibrated logit plus θ·φ(c).

Calibration (`fit_calibration`) is bias-corrected temperature scaling (Alexandari et al. 2020) with a null
candidate, fitted by weighted listwise likelihood on out-of-fold eval scores: logit = a·(s − max_q s) + γ·φ(c),
null logit b0. At the optimum the source's posterior mass per factor level equals its truth frequency.

Serving (`PriorShift.adapt`) reads only the shortlisted candidates' attributes and Stage-2 scores; it fits θ
on all served queries at once with no labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.eval.report import POPULARITY_EDGES, prior_score

FORMAT = "casmi-prior-shift"
MAX_TILT = 4.0  # a fitted |θ| beyond this (a 55x prior ratio) is treated as a failed fit: serve unadapted
VERSION = 1
ARTIFACT_NAME = "prior_shift.json"
ROUTE_EDGES = (1, 2, 5)  # route-count levels: 0, 1, 2-4, >= 5
# `casmi.envprior` env_ratio levels: synthetic-typical (< -0.5), neither, natural-product-typical (>= 0.5). The
# eval's e180 truths sit near -0.9, its np/pub truths near +0.9.
ENV_EDGES = (-0.5, 0.5)


def _origin() -> pl.Expr:
    """0 COCONUT/LOTUS member, 1 PubChem-only, 2 in no database but edit-generated, 3 guided-only or none."""
    f = lambda c: pl.col(c).fill_null(False)  # noqa: E731
    return (pl.when(f("in_coconut") | f("in_lotus")).then(0).when(f("in_pubchem")).then(1)
            .when(f("generated")).then(2).otherwise(3))


def _popularity() -> pl.Expr:
    """`casmi.eval.report.prior_score` bin (`POPULARITY_EDGES`)."""
    x = prior_score()
    return pl.sum_horizontal((x >= e).cast(pl.Int32) for e in POPULARITY_EDGES[1:])


def _routes() -> pl.Expr:
    """Generation routes (edit plus guided) reaching the candidate, binned by `ROUTE_EDGES`."""
    n = pl.col("n_routes").cast(pl.Int64).fill_null(0) + pl.col("guided_routes").cast(pl.Int64).fill_null(0)
    return pl.sum_horizontal((n >= e).cast(pl.Int32) for e in ROUTE_EDGES)


def _environment() -> pl.Expr:
    """Mean log NP/background frequency of the candidate's environments; no environments reads as neutral."""
    x = pl.col("env_ratio").cast(pl.Float64).fill_null(0.0).fill_nan(0.0)
    return pl.sum_horizontal((x >= e).cast(pl.Int32) for e in ENV_EDGES)


def _library() -> pl.Expr:
    return pl.col("in_library").fill_null(False).cast(pl.Int32)


# name -> (level expression, level count, columns read). Level 0 of each factor is the reference.
FACTORS: dict[str, tuple] = {
    "origin": (_origin, 4, ("in_coconut", "in_lotus", "in_pubchem", "generated")),
    "popularity": (_popularity, len(POPULARITY_EDGES), ("pc_literature", "pc_patents", "pc_synonyms")),
    "routes": (_routes, len(ROUTE_EDGES) + 1, ("n_routes", "guided_routes")),
    "library": (_library, 2, ("in_library",)),
    "environment": (_environment, len(ENV_EDGES) + 1, ("env_ratio",)),
}
DEFAULT_FACTORS = ("origin", "popularity", "routes", "library", "environment")


@dataclass(frozen=True)
class Patterns:
    """The prior patterns of `factors`: mixed-radix codes over their levels, and each pattern's dummy coding."""
    factors: tuple[str, ...]

    @property
    def sizes(self) -> list[int]:
        return [FACTORS[f][1] for f in self.factors]

    @property
    def count(self) -> int:
        return int(np.prod(self.sizes))

    @property
    def dims(self) -> int:
        return sum(k - 1 for k in self.sizes)

    def levels(self, codes: np.ndarray) -> np.ndarray:
        """(n, factors) level indices of pattern `codes`."""
        out = np.empty((len(codes), len(self.factors)), np.int64)
        rest = np.asarray(codes, np.int64)
        for j, k in reversed(list(enumerate(self.sizes))):
            out[:, j], rest = rest % k, rest // k
        return out

    def design(self) -> np.ndarray:
        """(patterns, dims) dummy coding, level 0 of each factor the reference."""
        lv = self.levels(np.arange(self.count))
        cols = [(lv[:, j] == level) for j, k in enumerate(self.sizes) for level in range(1, k)]
        return np.column_stack(cols).astype(np.float64) if cols else np.zeros((self.count, 0))

    def names(self) -> list[str]:
        return [f"{f}={level}" for f, k in zip(self.factors, self.sizes, strict=True) for level in range(1, k)]

    def columns(self) -> list[str]:
        return sorted({c for f in self.factors for c in FACTORS[f][2]})

    def codes(self, cands: pl.DataFrame) -> np.ndarray:
        """Each candidate's pattern code, from its attributes only (missing columns read as unset)."""
        df = cands.with_columns(pl.lit(None, pl.Null).alias(c) for c in self.columns() if c not in cands.columns)
        code = pl.lit(0, pl.Int64)
        for f, k in zip(self.factors, self.sizes, strict=True):
            code = code * k + FACTORS[f][0]().cast(pl.Int64)
        return df.select(code.alias("code"))["code"].to_numpy().astype(np.int64)


def query_starts(qid: np.ndarray) -> np.ndarray:
    """Start offsets of each query's rows (rows sorted by query), with the end appended."""
    qid = np.asarray(qid)
    if len(qid) and (np.diff(qid.astype(np.int64)) < 0).any():
        raise ValueError("rows must be sorted by query")
    return np.r_[np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]]), len(qid)] if len(qid) else np.zeros(1, np.int64)


def _segment_max(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.maximum.reduceat(x, starts[:-1])


def _softmax_parts(logits: np.ndarray, null: float, starts: np.ndarray):
    """Per row posterior (with a null candidate of logit `null` in every query) and per query null posterior."""
    m = np.maximum(_segment_max(logits, starts), null)
    seg = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    e = np.exp(logits - m[seg])
    e0 = np.exp(null - m)
    z = np.add.reduceat(e, starts[:-1]) + e0
    return e / z[seg], e0 / z, np.log(z) + m, seg


@dataclass
class Calibration:
    """Bias-corrected temperature scaling with a null candidate, and the source's posterior pattern mass."""
    patterns: Patterns
    scale: float
    bias: np.ndarray
    null: float
    source_mass: np.ndarray  # (patterns,)
    source_null: float
    info: dict = field(default_factory=dict)

    def logits(self, scores: np.ndarray, codes: np.ndarray, starts: np.ndarray) -> np.ndarray:
        rel = scores - np.repeat(_segment_max(scores, starts), np.diff(starts))
        return self.scale * rel + (self.patterns.design() @ self.bias)[codes]

    def posterior(self, scores: np.ndarray, codes: np.ndarray, starts: np.ndarray):
        """(row posterior, per-query null posterior, logits)."""
        logits = self.logits(scores, codes, starts)
        p, p0, _, _ = _softmax_parts(logits, self.null, starts)
        return p, p0, logits


def pattern_mass(p: np.ndarray, codes: np.ndarray, starts: np.ndarray, n_patterns: int) -> np.ndarray:
    """(queries, patterns): each query's posterior mass on each pattern."""
    nq = len(starts) - 1
    seg = np.repeat(np.arange(nq), np.diff(starts))
    return np.bincount(seg * n_patterns + codes, weights=p, minlength=nq * n_patterns).reshape(nq, n_patterns)


def fit_calibration(scores: np.ndarray, codes: np.ndarray, starts: np.ndarray, truth: np.ndarray,
                    weights: np.ndarray, patterns: Patterns, bias_ridge: float = 1e-3,
                    bias: bool = True) -> Calibration:
    """Weighted listwise maximum likelihood of (log scale, pattern biases, null logit); `bias=False` fixes the
    pattern biases at zero (temperature scaling with a null only, which leaves the score order as it is).

    `truth` is per query the row offset of its true candidate (global row index), or -1 when the truth is not
    among the rows (the null candidate is then the label). `weights` are per query (the source population)."""
    scores = np.asarray(scores, np.float64)
    nq = len(starts) - 1
    if len(truth) != nq or len(weights) != nq:
        raise ValueError("truth and weights are per query")
    keep = weights > 0
    phi = patterns.design()
    rel = scores - np.repeat(_segment_max(scores, starts), np.diff(starts))
    phi_rows = phi[codes]
    present = truth >= 0
    w = weights / weights[keep].sum()
    D = phi.shape[1]

    def objective(x: np.ndarray):
        a, gamma, b0 = np.exp(x[0]), x[1:1 + D], x[1 + D]
        logits = a * rel + phi_rows @ gamma
        p, p0, logz, seg = _softmax_parts(logits, b0, starts)
        lab = np.where(present, logits[np.maximum(truth, 0)], b0)
        nll = float(np.sum(w * (logz - lab))) + 0.5 * bias_ridge * float(gamma @ gamma)
        # Gradients: expected minus observed sufficient statistics.
        wr = w[seg] * p
        g_a = np.sum(wr * rel) - np.sum((w * present) * rel[np.maximum(truth, 0)])
        g_gamma = wr @ phi_rows - (w * present) @ phi_rows[np.maximum(truth, 0)] + bias_ridge * gamma
        g_b0 = np.sum(w * p0) - np.sum(w * ~present)
        return nll, np.r_[g_a * a, g_gamma, g_b0]

    x0 = np.zeros(D + 2)
    fixed = [(None, None)] + [(None, None) if bias else (0.0, 0.0)] * D + [(None, None)]
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=fixed, options={"maxiter": 500})
    a, gamma, b0 = float(np.exp(res.x[0])), res.x[1:1 + D], float(res.x[1 + D])
    rel_sd = np.sqrt(np.add.reduceat((rel - np.repeat(np.add.reduceat(rel, starts[:-1]) / np.diff(starts),
                                                     np.diff(starts))) ** 2, starts[:-1]) / np.diff(starts))
    cal = Calibration(patterns, a, gamma, b0, np.zeros(patterns.count), 0.0,
                      {"nll": float(res.fun), "converged": bool(res.success), "queries": int(keep.sum()),
                       "bias": bias, "score_sd_median": float(np.median(rel_sd[keep]))})
    p, p0, _ = cal.posterior(scores, codes, starts)
    mass = pattern_mass(p, codes, starts, patterns.count)
    cal.source_mass = w @ mass
    cal.source_null = float(w @ p0)
    return cal


def _lists(rows: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the lists `rows` (list indices) and their starts."""
    n = np.diff(starts)[rows]
    offsets = np.r_[0, np.cumsum(n)]
    return np.repeat(starts[rows] - offsets[:-1], n) + np.arange(offsets[-1]), offsets


def cross_fit(scores: np.ndarray, codes: np.ndarray, starts: np.ndarray, truth: np.ndarray, weights: np.ndarray,
              folds: np.ndarray, patterns: Patterns, **kwargs):
    """Calibrations fitted without each fold, and every list's held-out (logits, pattern mass, null mass).

    A served test query is unseen by the calibration, so the source mass the tilt normalises by should be the
    mean held-out posterior: the in-sample mass matches the source truth frequencies by construction (the
    likelihood optimum), held-out posteriors do not, and the gap would read as a shift on any target."""
    logits = np.zeros(len(scores))
    mass, null = np.zeros((len(starts) - 1, patterns.count)), np.zeros(len(starts) - 1)
    cals = {}
    for k in np.unique(folds):
        fit_rows, fit_starts = _lists(np.flatnonzero(folds != k), starts)
        fit_truth = truth[folds != k]
        fit_truth = np.where(fit_truth >= 0, np.searchsorted(fit_rows, np.maximum(fit_truth, 0)), -1)
        cals[int(k)] = fit_calibration(scores[fit_rows], codes[fit_rows], fit_starts, fit_truth,
                                       weights[folds != k], patterns, **kwargs)
        held = np.flatnonzero(folds == k)
        rows, held_starts = _lists(held, starts)
        p, null[held], logits[rows] = cals[int(k)].posterior(scores[rows], codes[rows], held_starts)
        mass[held] = pattern_mass(p, codes[rows], held_starts, patterns.count)
    return cals, logits, mass, null


@dataclass
class Shift:
    """A fitted target tilt: θ over the pattern dummies, θ_0 for the null, and what it implies."""
    theta: np.ndarray
    theta_null: float
    target_mass: np.ndarray  # tilted source pattern distribution (patterns,)
    target_null: float
    info: dict


def fit_shift(mass: np.ndarray, null: np.ndarray, cal: Calibration, ridge: float,
              weights: np.ndarray | None = None) -> Shift:
    """MAP tilt on target queries from their calibrated pattern masses `mass` (queries, patterns) and null
    masses; Gaussian prior of precision `ridge` toward θ = 0 (the source prior)."""
    phi = cal.patterns.design()
    D = phi.shape[1]
    w = np.ones(len(mass)) if weights is None else np.asarray(weights, np.float64)
    W = float(w.sum())
    m, m0 = cal.source_mass, cal.source_null

    def objective(x: np.ndarray):
        theta, t0 = x[:D], x[D]
        u = phi @ theta
        shift = max(float(u.max()), t0)
        e, e0 = np.exp(u - shift), np.exp(t0 - shift)
        num = mass * e  # (Q, P)
        den = num.sum(1) + null * e0
        zs = m * e
        Z = zs.sum() + m0 * e0
        ll = float(w @ np.log(np.maximum(den, 1e-300))) - W * np.log(Z) - 0.5 * ridge * float(x @ x)
        r = num / den[:, None]
        r0 = null * e0 / den
        g = np.r_[(w @ r) @ phi - W * (zs / Z) @ phi, w @ r0 - W * m0 * e0 / Z] - ridge * x
        return -ll, -g

    res = minimize(objective, np.zeros(D + 1), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    theta, t0 = res.x[:D], float(res.x[D])
    u = phi @ theta
    top = max(float(u.max()), t0)  # stabilised like the objective: a runaway tilt must not overflow
    e = m * np.exp(u - top)
    e0 = m0 * np.exp(t0 - top)
    Z = e.sum() + e0
    finite = bool(np.isfinite(res.x).all() and np.isfinite(res.fun))
    return Shift(theta, t0, e / Z, float(e0 / Z), {"converged": bool(res.success) and finite, "loglik": float(-res.fun),
                                                   "queries": int(len(mass)), "ridge": ridge})


def falls_back(shift: Shift, max_tilt: float = MAX_TILT) -> bool:
    """Whether serving keeps the unadapted scores: the fit failed or a tilt exceeds `max_tilt` (an unidentified
    level running away, as unregularised fits on a few hundred queries do)."""
    tilt = max(float(np.abs(shift.theta).max(initial=0.0)), abs(shift.theta_null))
    return not shift.info["converged"] or tilt > max_tilt


def marginals(patterns: Patterns, mass: np.ndarray, null: float) -> dict[str, list[float]]:
    """Per factor, the share of each level (over shortlisted truths), plus the null share."""
    lv = patterns.levels(np.arange(patterns.count))
    out = {f: [float(mass[lv[:, j] == level].sum()) for level in range(k)]
           for j, (f, k) in enumerate(zip(patterns.factors, patterns.sizes, strict=True))}
    out["absent"] = [float(null)]
    return out


class PriorShift:
    """A serving artifact: calibration of one Stage-2 combiner's scores and the adaptation's regulariser."""

    def __init__(self, manifest: dict):
        if not isinstance(manifest, dict) or (manifest.get("format"), manifest.get("version")) != (FORMAT, VERSION):
            raise ValueError("unsupported prior-shift artifact")
        factors = tuple(manifest["factors"])
        if not factors or set(factors) - set(FACTORS):
            raise ValueError(f"unknown prior-shift factors: {factors}")
        patterns = Patterns(factors)
        cal = manifest["calibration"]
        bias, mass = np.asarray(cal["bias"], np.float64), np.asarray(cal["source_mass"], np.float64)
        if bias.shape != (patterns.dims,) or mass.shape != (patterns.count,):
            raise ValueError("prior-shift calibration does not match its factors")
        values = [cal["scale"], cal["null"], cal["source_null"], manifest["ridge"], *bias, *mass]
        if not np.isfinite(values).all() or cal["scale"] <= 0 or manifest["ridge"] < 0 or (mass < 0).any():
            raise ValueError("invalid prior-shift calibration")
        if abs(mass.sum() + cal["source_null"] - 1) > 1e-6:
            raise ValueError("prior-shift source mass must sum to one")
        self.calibration = Calibration(patterns, float(cal["scale"]), bias, float(cal["null"]), mass,
                                       float(cal["source_null"]))
        self.ridge = float(manifest["ridge"])
        self.max_tilt = float(manifest.get("max_tilt", MAX_TILT))
        self.top = manifest.get("top")
        if self.top is not None and (type(self.top) is not int or self.top < 1):
            raise ValueError("invalid prior-shift shortlist size")
        self.manifest = manifest

    @classmethod
    def load(cls, path: str | Path) -> PriorShift:
        path = Path(path)
        return cls(json.loads((path / ARTIFACT_NAME if path.is_dir() else path).read_text()))

    @property
    def required_columns(self) -> list[str]:
        return self.calibration.patterns.columns()

    def adapt(self, cands: pl.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, Shift]:
        """Adapted ranking scores (calibrated log-posterior plus the fitted tilt) for `cands`, the complete
        Stage-2 shortlist of every served query, in any row order, with `scores` its Stage-2 scores. A fit that
        fails to converge or exceeds `max_tilt` returns `scores` unchanged (`info["fallback"]`)."""
        scores = np.asarray(scores, np.float64)
        if len(scores) != cands.height or not np.isfinite(scores).all():
            raise ValueError("prior shift needs one finite Stage-2 score per candidate")
        if missing := set(self.required_columns) - set(cands.columns):
            raise ValueError(f"prior shift requires candidate attributes: {sorted(missing)}")
        order = np.argsort(cands["qid"].to_numpy(), kind="stable")
        sorted_cands = cands[order]
        cal = self.calibration
        codes = cal.patterns.codes(sorted_cands)
        starts = query_starts(sorted_cands["qid"].to_numpy())
        p, p0, logits = cal.posterior(scores[order], codes, starts)
        shift = fit_shift(pattern_mass(p, codes, starts, cal.patterns.count), p0, cal, self.ridge)
        rel = scores[order] - np.repeat(_segment_max(scores[order], starts), np.diff(starts))
        n = np.diff(starts)
        mean = np.add.reduceat(rel, starts[:-1]) / n
        sd = np.sqrt(np.add.reduceat((rel - np.repeat(mean, n)) ** 2, starts[:-1]) / n)
        # Served scores should spread like the calibration's (fold-mean versus single-fold scores differ).
        shift.info["score_sd_median"] = float(np.median(sd))
        shift.info["source_score_sd_median"] = self.manifest.get("fit", {}).get("score_sd_median")
        shift.info["fallback"] = falls_back(shift, self.max_tilt)
        if shift.info["fallback"]:
            return scores.copy(), shift
        adapted = np.empty_like(scores)
        adapted[order] = logits + (cal.patterns.design() @ shift.theta)[codes]
        return adapted, shift

    def describe(self, shift: Shift) -> dict:
        patterns = self.calibration.patterns
        return {"theta": dict(zip(patterns.names(), map(float, shift.theta), strict=True)),
                "theta_absent": shift.theta_null,
                "source": marginals(patterns, self.calibration.source_mass, self.calibration.source_null),
                "target": marginals(patterns, shift.target_mass, shift.target_null), **shift.info}


def manifest(cal: Calibration, ridge: float, provenance: dict, top: int | None = None) -> dict:
    return {"format": FORMAT, "version": VERSION, "factors": list(cal.patterns.factors), "ridge": float(ridge),
            "max_tilt": MAX_TILT, "top": top,
            "calibration": {"scale": cal.scale, "bias": cal.bias.tolist(), "null": cal.null,
                            "source_mass": cal.source_mass.tolist(), "source_null": cal.source_null},
            "feature_names": cal.patterns.names(), "fit": cal.info, "provenance": provenance}


# --- Fitting a release artifact from out-of-fold eval scores ---------------------------------------------------

# What `casmi.rank.as_non_np` clears on a truth row, as far as the factors read it.
CLEARED = {"in_coconut": False, "in_lotus": False, "generated": False, "n_routes": 0}


def instances(rows: pl.DataFrame, queries: pl.DataFrame, cleared_share: float) -> pl.DataFrame:
    """Calibration instances: each query as is, and each query whose truth is a PubChem and COCONUT/LOTUS member
    also with that truth's NP annotations cleared (score `s_c`), the two sharing the query's weight
    (1 - share, share). `rows`: qid, is_true, s, s_c and the factor columns; `queries`: qid, weight and
    optionally `member` (whether the query's truth is such a member, also when it is not among `rows`; by
    default read from its shortlisted truth row)."""
    if "member" in queries.columns:
        q = queries.select("qid", "weight", pl.col("member").fill_null(False).alias("m"))
    else:
        member = (rows.filter("is_true")
                  .group_by("qid").agg(m=((pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False)
                                          & pl.col("in_pubchem").fill_null(False)).any()))
        q = queries.select("qid", "weight").join(member, on="qid", how="left").with_columns(pl.col("m").fill_null(False))
    asis = rows.join(q, on="qid").with_columns(
        inst=pl.col("qid").cast(pl.Int64) * 2, w=pl.col("weight") * pl.when("m").then(1 - cleared_share).otherwise(1.0))
    clr = rows.join(q.filter("m"), on="qid")
    truth = pl.col("is_true")
    clr = clr.with_columns(pl.when(truth).then(pl.lit(v)).otherwise(pl.col(c)).alias(c) for c, v in CLEARED.items())
    clr = clr.with_columns(s=pl.col("s_c"), inst=pl.col("qid").cast(pl.Int64) * 2 + 1,
                           w=pl.col("weight") * cleared_share)
    return pl.concat([asis, clr], how="diagonal_relaxed").drop("m", "weight").sort("inst", "s", descending=[False, True])


def one_truth(inst: pl.DataFrame) -> pl.DataFrame:
    """`inst` (sorted by instance, then score descending) with one true row per instance, its best-scored:
    further true rows (equivalent spellings of the answer) are dropped, not counted as rivals."""
    if inst["s"].null_count() or inst["s"].is_nan().any():
        raise ValueError("calibration rows need finite scores")
    return inst.filter(~pl.col("is_true") | (pl.int_range(pl.len()).over("inst", "is_true") == 0))


def list_arrays(inst: pl.DataFrame, patterns: Patterns):
    """(scores, codes, starts, truth row per instance, weight per instance) of an `instances` table, with one
    true row per instance (`one_truth`)."""
    inst = one_truth(inst)
    starts = query_starts(inst["inst"].to_numpy())
    truth_rows = np.flatnonzero(inst["is_true"].to_numpy())
    truth = np.full(len(starts) - 1, -1, np.int64)
    truth[np.searchsorted(starts, truth_rows, side="right") - 1] = truth_rows
    weight = inst["w"].to_numpy()[starts[:-1]]
    return inst["s"].to_numpy().astype(np.float64), patterns.codes(inst), starts, truth, weight


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fit"])
    ap.add_argument("--rows", type=Path, required=True,
                    help="out-of-fold Stage-2 rows: qid, ik14, is_true, s, s_c and the factor columns")
    ap.add_argument("--queries", type=Path, required=True,
                    help="qid, source weight (column --weight) and member (truth in PubChem and COCONUT/LOTUS, "
                         "C1/C2 only), as scripts/prior_shift/simulate.py source_queries builds them, and the "
                         "query's cross-validation fold")
    ap.add_argument("--top", type=int, default=500, help="the Stage-2 shortlist size the rows were cut at")
    ap.add_argument("--weight", default="weight")
    ap.add_argument("--cleared-share", type=float, default=0.22)
    ap.add_argument("--factors", nargs="+", default=list(DEFAULT_FACTORS))
    ap.add_argument("--ridge", type=float, required=True, help="selected on simulated shifts, never on LB scores")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    patterns = Patterns(tuple(args.factors))
    rows = pl.read_parquet(args.rows).sort("qid")
    queries = pl.read_parquet(args.queries).select("qid", pl.col(args.weight).fill_null(0.0).alias("weight"), "member",
                                                   "fold")
    inst = one_truth(instances(rows, queries.drop("fold"), args.cleared_share))
    arrays = list_arrays(inst, patterns)
    cal = fit_calibration(*arrays, patterns)
    # The source mass the tilt normalises by: held-out posteriors under the query folds (`cross_fit`).
    folds = (pl.DataFrame({"qid": (inst["inst"].to_numpy()[arrays[2][:-1]] // 2).astype(np.uint32)})
             .join(queries.select(pl.col("qid").cast(pl.UInt32), "fold"), on="qid", how="left", maintain_order="left"))
    if folds["fold"].null_count():
        raise ValueError("every query needs a fold")
    _, _, mass, null = cross_fit(*arrays, folds["fold"].to_numpy(), patterns)
    w = arrays[4] / arrays[4].sum()
    cal.source_mass, cal.source_null = w @ mass, float(w @ null)
    cal.info["source_mass"] = "cross-fitted by query fold"
    out = args.out / ARTIFACT_NAME if args.out.suffix != ".json" else args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    made = manifest(cal, args.ridge, {"rows": {str(args.rows.resolve()): file_hash(args.rows)},
                                      "queries": {str(args.queries.resolve()): file_hash(args.queries)},
                                      "weight": args.weight, "cleared_share": args.cleared_share}, args.top)
    PriorShift(made)  # validates
    out.write_text(json.dumps(made, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"out": str(out), "scale": cal.scale, "null": cal.null, **cal.info,
                      "source": marginals(patterns, cal.source_mass, cal.source_null)}, indent=1))


if __name__ == "__main__":
    main()
