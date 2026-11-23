"""How much a verifier reads from the spectrum: the truth's rank information among a query's candidate pool, read
through the query's own spectra and through another query's (the permuted-spectrum control), and the paired
difference. A verifier's score on the wrong spectra is what its chemistry prior alone ranks; the right read less that
one is the information the spectrum carries for this verifier on this pool
(`docs/experiments/2026-11-22_omnirow_verifier-information.md`).

    partners = permutation_partners(queries, identity="ik14")  # same stratum; same formula if any, else nearest mass
    swapped = permute_spectra(queries, partners)               # score the same candidates with these spectra
    info = spectrum_information(right_scores, permuted_scores, "score")
    summarise(info["spectrum"])                                # median [95%], mean +- se, share positive
    compare(info_a, info_b)                                    # arm A minus arm B, paired per query

Score tables hold one row per (query, candidate): `qid`, the candidate `key` (unique within a query), a boolean
`is_true` (exactly one per query) and the verifier's score (null or NaN where it did not score the candidate; both
mean unscored everywhere here). Higher scores rank first.

Definitions (per query, over the candidates the verifier scored; a query whose truth is unscored is dropped):
  N        1 + the scored decoys
  r        1 + decoys above the truth + half the decoys tied with it (mid-rank)
  info     ln(N / r) nats; censored at ln N where r = 1 (report `rank1` beside it)
  margin   truth's score less the best decoy's; margin_z the same over the decoys' (population) standard deviation
  soft     ln N + ln p_truth under softmax(score / T), T fitted by maximum likelihood on the other fold
           (`soft_information`): uncensored, calibrated to the pool rather than absolute
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar


def _prep(scores: pl.DataFrame, score: str, qid: str, is_true: str, key: str | None) -> pl.DataFrame:
    """qid, key, is_true (boolean, no nulls) and `_s` (Float64, NaN as null), over queries with exactly one truth;
    raises on duplicate (qid, key) rows or null truth flags."""
    if scores[is_true].null_count():
        raise ValueError(f"{scores[is_true].null_count()} null {is_true} flags")
    cols = [qid, *([key] if key else [])]
    if key and scores.select(cols).is_duplicated().any():
        raise ValueError(f"duplicate ({qid}, {key}) rows")
    s = scores.select(*cols, pl.col(is_true).cast(pl.Boolean),
                      pl.col(score).cast(pl.Float64).fill_nan(None).alias("_s"))
    return s.filter(pl.col(is_true).sum().over(qid) == 1)


def truth_ranks(scores: pl.DataFrame, score: str, *, qid: str = "qid", is_true: str = "is_true",
                key: str | None = "ik14") -> pl.DataFrame:
    """Per query with one truth, scored: N, r, info, rank1, margin, margin_z (`key=None` skips the duplicate check)."""
    s = _prep(scores, score, qid, is_true, key)
    t = pl.col("_s").filter(pl.col(is_true)).first().over(qid)
    s = s.filter(t.is_not_null()).with_columns(_t=t)
    dec = ~pl.col(is_true) & pl.col("_s").is_not_null()
    d = pl.col("_s").filter(dec)
    margin = pl.col("_t").first() - d.max()
    return s.group_by(qid).agg(
        N=1 + dec.sum(),
        r=1 + (dec & (pl.col("_s") > pl.col("_t"))).sum() + 0.5 * (dec & (pl.col("_s") == pl.col("_t"))).sum(),
        margin=margin,
        margin_z=pl.when(d.std(ddof=0) > 0).then(margin / d.std(ddof=0)),
    ).select(
        qid, "N", "r",
        info=(pl.col("N") / pl.col("r")).log(),
        rank1=pl.col("r") == 1,
        margin="margin", margin_z="margin_z",
    ).sort(qid)


def permutation_partners(queries: pl.DataFrame, *, qid: str = "qid", stratum: str | None = "stratum",
                         formula: str | None = "formula", mass: str | None = "mass",
                         identity: str | None = None) -> pl.DataFrame:
    """Each query's partner for the permuted-spectrum control: another query of the same stratum, of the same formula
    where one exists (the first such in qid order), else the one whose truth mass is nearest; never itself, nor (with
    `identity`, e.g. the truth's ik14) a query of the same truth, whose spectra would be the right ones again.

    Columns: qid, partner, same_formula, mass_gap. Without `stratum` the whole table is one stratum; without `mass`
    a query with no same-formula partner takes the next eligible query in qid order. A partner may serve several."""
    cols = [c for c in (qid, stratum, formula, mass, identity) if c]
    q = queries.select(cols).sort(qid)
    if q[qid].is_duplicated().any():
        raise ValueError(f"duplicate {qid} in queries")
    if mass and not q[mass].cast(pl.Float64).is_finite().fill_null(False).all():
        raise ValueError(f"null or non-finite {mass}")
    ids_out, partner, same_out, gap_out = [], [], [], []
    for g in q.partition_by(stratum, maintain_order=True) if stratum else [q]:
        ids = g[qid].to_list()
        n = len(ids)
        f = g[formula].to_list() if formula else [None] * n
        who = g[identity].to_list() if identity else list(range(n))
        by_formula: dict = {}
        for i, x in enumerate(f):
            if x is not None:
                by_formula.setdefault(x, []).append(i)
        m = g[mass].cast(pl.Float64).to_numpy() if mass else None
        for i in range(n):
            ok = np.array([w != who[i] and j != i for j, w in enumerate(who)])
            if not ok.any():
                raise ValueError(f"{qid} {ids[i]}: no eligible partner in its stratum")
            same = [j for j in by_formula.get(f[i], ()) if ok[j]]
            if same:
                j = same[0]
            elif m is not None:
                j = int(np.argmin(np.where(ok, np.abs(m - m[i]), np.inf)))
            else:
                j = next(k % n for k in range(i + 1, i + n) if ok[k % n])
            ids_out.append(ids[i])
            partner.append(ids[j])
            same_out.append(bool(same))
            gap_out.append(float(abs(m[j] - m[i])) if m is not None else None)
    dtype = queries.schema[qid]
    return pl.DataFrame({qid: ids_out, "partner": partner, "same_formula": same_out, "mass_gap": gap_out},
                        schema={qid: dtype, "partner": dtype, "same_formula": pl.Boolean, "mass_gap": pl.Float64})


def permute_spectra(queries: pl.DataFrame, partners: pl.DataFrame, *, qid: str = "qid",
                    spectra: str = "spectra") -> pl.DataFrame:
    """`queries` with each query's `spectra` replaced by its partner's (`permutation_partners`); every other column,
    the candidate pool included, stays the query's own. Every query and every partner must be in `queries`."""
    own = queries.select(pl.col(qid).alias("partner"), pl.col(spectra).alias("_p"), _found=pl.lit(True))
    out = queries.join(partners.select(qid, "partner"), on=qid, how="left", validate="1:1")
    if out["partner"].null_count():
        raise ValueError(f"{out['partner'].null_count()} queries have no partner")
    out = out.join(own, on="partner", how="left", validate="m:1")
    if out["_found"].null_count():
        raise ValueError(f"{out['_found'].null_count()} partners are not among the queries")
    return out.with_columns(pl.col("_p").alias(spectra)).select(queries.columns)


def spectrum_information(right: pl.DataFrame, permuted: pl.DataFrame, score: str, *, qid: str = "qid",
                         is_true: str = "is_true", key: str = "ik14") -> pl.DataFrame:
    """Per query: the right read's info, the permuted read's, and `spectrum` = right - permuted (nats), with N and
    rank1 for each. The two reads must score the same candidates, with the same truth, for every query."""
    a, b = (_prep(x, score, qid, is_true, key).filter(pl.col("_s").is_not_null()).select(qid, key, is_true)
            for x in (right, permuted))
    n = a.join(b, on=[qid, key, is_true], how="anti").height + b.join(a, on=[qid, key, is_true], how="anti").height
    if n:
        raise ValueError(f"{n} candidates scored (or flagged true) in one read and not the other: not the same pool")
    r = truth_ranks(right, score, qid=qid, is_true=is_true, key=key)
    p = truth_ranks(permuted, score, qid=qid, is_true=is_true, key=key)
    return (r.select(qid, "N", "rank1", right="info")
            .join(p.select(qid, permuted="info", rank1_permuted="rank1"), on=qid, how="full", coalesce=True,
                  validate="1:1")
            .with_columns(spectrum=pl.col("right") - pl.col("permuted")).sort(qid))


def summarise(x, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median with a bootstrap 95% interval, mean +- se, share positive and n, over finite values."""
    v = np.asarray(x.to_numpy() if isinstance(x, pl.Series) else x, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": None, "lo": None, "hi": None, "mean": None, "se": None, "positive": None}
    rng = np.random.default_rng(seed)
    chunk = max(1, 2**24 // len(v))  # resample rows held at once: ~128 MB of indices
    med = np.concatenate([np.median(v[rng.integers(0, len(v), (min(chunk, n_boot - i), len(v)))], axis=1)
                          for i in range(0, n_boot, chunk)])
    return {"n": int(len(v)), "median": float(np.median(v)), "lo": float(np.quantile(med, 0.025)),
            "hi": float(np.quantile(med, 0.975)), "mean": float(v.mean()),
            "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
            "positive": float((v > 0).mean())}


def compare(a: pl.DataFrame, b: pl.DataFrame, column: str = "spectrum", *, qid: str = "qid", **kw) -> dict:
    """Arm `a` minus arm `b` on `column` (default: spectrum information), paired over the queries both read; `a` and
    `b` are each arm's medians over those queries.

    Medians of per-query differences are often 0 where both arms rank the truth first; read the mean beside it."""
    j = a.select(qid, pl.col(column).alias("_a")).join(b.select(qid, pl.col(column).alias("_b")), on=qid,
                                                        validate="1:1").drop_nulls()
    return summarise((j["_a"] - j["_b"]).to_numpy(), **kw) | {"a": summarise(j["_a"], **kw)["median"],
                                                             "b": summarise(j["_b"], **kw)["median"]}


def _log_p_first(s: np.ndarray, t: float) -> float:
    x = s / t
    m = x.max()
    return float(x[0] - m - np.log(np.exp(x - m).sum()))


def fit_temperature(lists: list[np.ndarray]) -> float:
    """T maximising the mean ln p_truth under softmax(s / T); each list holds the truth's score first. The search
    spans e^-8..e^8 times the lists' typical within-query spread, so it is scale-free; a fit on that bound warns."""
    lists = [v for v in lists if len(v) > 1]
    if not lists:
        raise ValueError("no query with a decoy to fit a temperature on")
    spread = float(np.median([v.std() for v in lists]))
    c = np.log(spread) if spread > 0 else 0.0
    res = minimize_scalar(lambda lt: -np.mean([_log_p_first(s, np.exp(lt)) for s in lists]), bounds=(c - 8, c + 8),
                          method="bounded")
    if min(res.x - (c - 8), (c + 8) - res.x) < 1e-3:
        warnings.warn(f"temperature fit on its bound (T = {np.exp(res.x):.3g}); scores carry no or perfect ranking",
                      stacklevel=2)
    return float(np.exp(res.x))


def stratified_folds(queries: pl.DataFrame, *, qid: str = "qid", stratum: str | None = "stratum",
                     seed: int = 0) -> dict:
    """qid -> fold 0 or 1, alternating over a seeded shuffle within each stratum (strata and qids in sorted order, so
    the split is reproducible)."""
    rng = np.random.default_rng(seed)
    q = queries.select([c for c in (qid, stratum) if c]).unique().sort([c for c in (stratum, qid) if c])
    folds = {}
    for g in q.partition_by(stratum, maintain_order=True) if stratum else [q]:
        ids = g[qid].to_list()
        folds |= {ids[k]: i % 2 for i, k in enumerate(rng.permutation(len(ids)))}
    return folds


def soft_information(scores: pl.DataFrame, score: str, folds: dict, *, qid: str = "qid", is_true: str = "is_true",
                     key: str | None = "ik14") -> pl.DataFrame:
    """Per query with one truth, scored: ln N + ln p_truth under softmax(score / T), T fitted on the queries of the
    other fold (`folds`: qid -> 0 or 1, e.g. `stratified_folds`). Columns: qid, soft, T. The same queries as
    `truth_ranks`."""
    s = _prep(scores, score, qid, is_true, key)
    s = s.filter(pl.col("_s").filter(pl.col(is_true)).first().over(qid).is_not_null()).drop_nulls("_s")
    g = s.sort([qid, is_true], descending=[False, True]).group_by(qid, maintain_order=True).agg("_s")
    lists = dict(zip(g[qid].to_list(), (np.asarray(v, np.float64) for v in g["_s"].to_list()), strict=True))
    bad = [q for q in lists if folds.get(q) not in (0, 1)]
    if bad:
        raise ValueError(f"{len(bad)} queries without a fold of 0 or 1, e.g. {bad[:3]}")
    out = []
    for f in (0, 1):
        held = [q for q in lists if folds[q] == f]
        if not held:
            continue
        temp = fit_temperature([v for q, v in lists.items() if folds[q] != f])
        out += [{qid: q, "soft": float(np.log(len(lists[q])) + _log_p_first(lists[q], temp)), "T": temp}
                for q in held]
    return pl.DataFrame(out, schema={qid: scores.schema[qid], "soft": pl.Float64, "T": pl.Float64}).sort(qid)
