"""Cross-fit a same-formula reader on one plain W1 drawing per competition key."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import usage
from casmi.metric import MAX_RANK
from scripts.rerank.allocate import MANIFEST, provenance

EVIDENCE = Path("data/tmp/c2rank_20261119/headroom/serving.parquet")
LIBRARY = Path("data/eval_v2/scores/library_k.parquet")
F0 = MANIFEST / "f0_step4737/scores.parquet"
SPECTRAL = ("q_cond", "f0", "fwd_readout", "joint_mean", "lib_sim_max", "lib_sim_mean")
SOURCES = ("reference", "natural_product_db", "pubchem", "generated")
ARMS = ("spectral", "catalogue", "additive", "conditional")
FOLDS = 5
RIDGE = .015


def clean(column):
    v = pl.col(column)
    return pl.when(v.is_finite()).then(v.cast(pl.Float32))


def read_rows(queries):
    batches = (read_batch(queries.slice(i, 250)) for i in range(0, len(queries), 250))
    return pl.concat(batches, rechunk=True)


def read_batch(queries):
    qids = pl.col("qid").is_between(queries["qid"].min(), queries["qid"].max())
    rows = (
        pl.scan_parquet(MANIFEST / "rows.parquet")
        .filter(qids & (pl.col("source") == "listed") & pl.col("metric_key").is_not_null())
        .select("qid", "formula", "is_true", "metric_key", "ik14", "w1_raw_rank", "drawing_id",
                "q_drawing_matches_key", "q_cond", "pc_literature", "pc_patents", "pc_synonyms", origin=provenance())
        .sort("qid", "w1_raw_rank", "ik14")
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns(slot=pl.col("qid").cum_count().over("qid"))
        .drop("metric_key", "w1_raw_rank")
    )
    native = pl.scan_parquet(F0).filter(qids).select("qid", "drawing_id", "n_views", "n_scored", "f0_sum")
    legacy = pl.scan_parquet(EVIDENCE).filter(qids).select("qid", "ik14", "fwd_readout", "joint_mean")
    library = pl.scan_parquet(LIBRARY).filter(qids).select("qid", "ik14", "lib_sim_max", "lib_sim_mean")
    bags = queries.lazy().select("qid", bag_views=pl.col("spectra").list.len())
    rows = (rows.join(native, on=["qid", "drawing_id"], how="left", validate="m:1")
            .join(bags, on="qid", validate="m:1")
            .join(legacy, on=["qid", "ik14"], how="left", validate="1:1")
            .join(library, on=["qid", "ik14"], how="left", validate="1:1"))
    rows = rows.with_columns(
        invalid_f0=(pl.col("n_views") != pl.col("bag_views")) | (pl.col("n_scored") > pl.col("n_views"))
        | (pl.col("f0_sum").is_finite().fill_null(False) & ((pl.col("n_scored") != pl.col("n_views")) | (pl.col("n_views") == 0))),
        q_cond=pl.when("q_drawing_matches_key").then(clean("q_cond")),
        f0=pl.when("q_drawing_matches_key").then(clean("f0_sum") / pl.col("n_views")),
    )
    rows = (rows.select("qid", "formula", "slot", "is_true", "origin", "invalid_f0", *SPECTRAL,
                        "pc_literature", "pc_patents", "pc_synonyms")
            .sort("qid", "formula", "slot").collect(engine="streaming"))
    if rows["invalid_f0"].fill_null(True).any() or rows["formula"].null_count():
        raise ValueError(
            f"F0 receipt: {rows['invalid_f0'].sum()} invalid and {rows['invalid_f0'].null_count()} missing; "
            f"candidate formulas: {rows['formula'].null_count()} missing"
        )
    return rows.drop("invalid_f0")


def within_group(values, starts, group, sizes):
    """A scaled margin and an explicit supported-candidate flag."""
    finite = np.isfinite(values)
    count = np.add.reduceat(finite.astype(np.int32), starts)
    x = np.where(finite, values, 0)
    average = np.add.reduceat(x, starts, dtype=np.float64) / np.maximum(count, 1)
    delta = np.where(finite, x - average[group], 0)
    var = np.add.reduceat(delta * delta, starts) / np.maximum(count, 1)
    scale = np.sqrt(np.maximum(var, 1e-12))
    z = np.arcsinh(delta / scale[group]).astype(np.float32)
    return z, (finite & (count[group] < sizes[group])).astype(np.float32)


def features(rows, starts, group, sizes, *, full=True):
    ns = 2 * len(SPECTRAL) + 2
    na = ns + 3 + (2 * len(SOURCES) if full else 0)
    nx = na + (len(SOURCES) * len(SPECTRAL) if full else 0)
    x = np.empty((len(rows), nx), dtype=np.float32, order="F")
    names = []

    def add(name, values):
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite input feature {name}")
        x[:, len(names)] = values
        names.append(name)

    for channel in SPECTRAL:
        values = rows[channel].cast(pl.Float32).to_numpy()
        z, supported = within_group(values, starts, group, sizes)
        add(channel + "_margin", z)
        add(channel + "_supports", supported)
    for channel in ("lib_sim_max", "lib_sim_mean"):
        # Explicit near-exact reference evidence and a smooth magnitude, in addition to group margins.
        sim = np.nan_to_num(rows[channel].cast(pl.Float32).to_numpy(), nan=0)
        add(channel + "_strength", sim)
    for channel in ("pc_literature", "pc_patents", "pc_synonyms"):
        raw = np.log1p(rows[channel].cast(pl.Float32).fill_null(0).to_numpy())
        add(channel, raw / 3)
    for source in SOURCES if full else ():
        indicator = (rows["origin"] == source).to_numpy().astype(np.float32)
        freq = np.add.reduceat(indicator, starts) / sizes
        add(source, indicator)
        add(source + "_log_share", indicator * np.log(np.maximum(freq[group], .002)))
    for source in SOURCES if full else ():
        indicator = x[:, names.index(source)]
        for col, name in enumerate(names[:ns]):
            if name.endswith("_margin"):
                add(name + "__" + source, x[:, col] * indicator)
    if len(names) != nx:
        raise ValueError("Feature matrix width differs from its schema")
    columns = {"spectral": slice(0, ns), "catalogue": slice(ns, na), "additive": slice(0, na),
               "conditional": slice(0, x.shape[1])}
    return x, names, columns


@dataclass
class Lists:
    qid: np.ndarray
    slot: np.ndarray
    truth: np.ndarray
    start: np.ndarray
    group: np.ndarray
    size: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        qid = rows["qid"].to_numpy()
        slot = rows["slot"].to_numpy()
        truth = rows["is_true"].to_numpy()
        formula = rows["formula"].to_numpy()
        start = np.flatnonzero(np.r_[True, (qid[1:] != qid[:-1]) | (formula[1:] != formula[:-1])])
        size = np.diff(np.r_[start, len(rows)])
        return cls(qid, slot, truth, start, np.repeat(np.arange(len(start)), size), size)

    def rr(self, scores, query_count):
        """Expected RR over the existing formula slots when two finite scores tie."""
        scores = np.asarray(scores)
        scored = np.isfinite(scores)
        safe = np.where(scored, scores, -np.inf)
        sorted_rows = np.lexsort((self.slot, -safe, self.group))
        rank = self.slot
        values = np.where(rank <= MAX_RANK, 1. / rank, 0.)
        # Each formula occupies one contiguous array slice, with ascending W1 slots inside that slice.
        sorted_score, sorted_group = safe[sorted_rows], self.group[sorted_rows]
        tied = (sorted_score[1:] == sorted_score[:-1]) & (sorted_group[1:] == sorted_group[:-1])
        start = np.flatnonzero(np.r_[True, ~tied])
        size = np.diff(np.r_[start, len(rank)])
        rr = np.empty(len(rank))
        rr[sorted_rows] = np.repeat(np.add.reduceat(values, start) / size, size)
        return np.bincount(self.qid[self.truth], weights=(rr * scored)[self.truth], minlength=query_count)


def fit(x, lists, fit_queries):
    truth_count = np.add.reduceat(lists.truth.astype(np.int32), lists.start)
    training_groups = (truth_count == 1) & (lists.size > 1) & fit_queries[lists.qid[lists.start]]
    included = training_groups[lists.group]
    y = lists.truth[included]
    ng = int(training_groups.sum())
    if ng == 0:
        raise ValueError("No informative held-in groups")
    train = np.empty((len(y), x.shape[1]), dtype=np.float64, order="F")
    for column in range(x.shape[1]):
        train[:, column] = x[included, column]
    sizes = lists.size[training_groups]
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(ng), sizes)
    positive = train[y].sum(axis=0, dtype=np.float64) / ng

    def objective(coef):
        score = train @ coef
        shift = np.maximum.reduceat(score, starts)
        relative = score - shift[group]
        prob = np.exp(relative)
        denom = np.add.reduceat(prob, starts, dtype=np.float64)
        loss = np.mean(np.log(denom) - relative[y]) + .5 * RIDGE * (coef @ coef)
        prob /= denom[group]
        gradient = (train.T @ prob) / ng - positive + RIDGE * coef
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 140, "gtol": 4e-6, "ftol": 1e-9})
    if not result.success:
        raise RuntimeError(f"Fit failed: {result.message}, max gradient {np.abs(result.jac).max():g}")
    return result.x, {"groups": ng, "rows": len(y), "iterations": int(result.nit), "loss": float(result.fun),
                      "gradient_max": float(np.abs(result.jac).max())}


def held_out(queries):
    qform = queries["formula"].to_numpy()
    split = (queries["formula"].hash(seed=0) % FOLDS).to_numpy()
    source = queries["pool"].to_numpy()
    # Removing a held-out source also removes every formula in that source from training.
    return split, {
        "formula": [(str(f), split != f, split == f) for f in range(FOLDS)],
        "source_formula": [(s, (source != s) & ~np.isin(qform, qform[source == s]), source == s)
                           for s in sorted(set(source))],
    }


def cross_fit(x, columns, names, lists, queries):
    split, assignments = held_out(queries)
    models, scores = {}, {}
    for setup, partitions in assignments.items():
        for arm in ARMS:
            cols = columns[arm]
            a = x[:, cols]
            predictions = np.full(len(x), np.nan, dtype=np.float32)
            for label, train_q, test_q in partitions:
                coef, receipt = fit(a, lists, train_q)
                mask = test_q[lists.qid]
                predictions[mask] = a[mask] @ coef.astype(np.float32)
                models[f"{setup}/{arm}/{label}"] = receipt | {
                    "coefficients": dict(zip(names[cols], coef.tolist(), strict=True)),
                    "test_queries": int(test_q.sum()),
                }
            if not np.isfinite(predictions).all():
                raise ValueError(f"Unscored predictions in {setup}/{arm}")
            scores[f"{setup}_{arm}"] = lists.rr(predictions, len(queries))
    return scores, models, split


def summarize(results, names, *, contrasts=True):
    _, cluster = np.unique(results["formula"].to_numpy(), return_inverse=True)
    pools, classes = results["pool"].to_numpy(), results["cls"].to_numpy()
    tier = results["tier"].to_numpy()
    baseline = results["w1"].to_numpy()
    d = np.stack([results[name].to_numpy() - baseline for name in names], axis=1)
    compare = (
        ("conditional_minus_additive", "formula_conditional", "formula_additive"),
        ("additive_minus_spectral", "formula_additive", "formula_spectral"),
        ("source_conditional_minus_additive", "source_formula_conditional", "source_formula_additive"),
    )
    compare = compare if contrasts else ()
    delta = [d] + [(results[a].to_numpy() - results[b].to_numpy())[:, None] for _, a, b in compare]
    d = np.concatenate(delta, axis=1)
    names = [*names, *(name for name, *_ in compare)]
    ones = np.ones(len(results), bool)
    cells = {"all": ones, **{p: pools == p for p in sorted(set(pools))},
             **{c: classes == c for c in sorted(set(classes))}}
    cells.update({f"{p}/{c}": (pools == p) & (classes == c) for p in sorted(set(pools))
                  for c in sorted(set(classes)) if ((pools == p) & (classes == c)).any()})
    cells.update({f"W1/{t}": tier == t for t in sorted(set(tier))})
    weights = {"uniform": np.ones(len(results)), "judge": results["judge_weight"].fill_null(0).to_numpy(),
               "central_public_sensitivity": results["central"].fill_null(0).to_numpy()}
    rng = np.random.default_rng(0)
    nf = int(cluster.max()) + 1
    counts = rng.multinomial(nf, np.full(nf, 1. / nf), size=4096).astype(np.float32)
    summaries = []
    for cell, selection in cells.items():
        for panel, base_weight in weights.items():
            w = base_weight * selection
            if not w.any():
                continue
            wd = np.bincount(cluster, weights=w, minlength=nf)
            num = np.stack([np.bincount(cluster, weights=w * v, minlength=nf) for v in d.T], axis=1)
            denom = counts @ wd.astype(np.float32)
            samples = (counts @ num.astype(np.float32))[denom > 0] / denom[denom > 0, None]
            lo, hi = np.quantile(samples, [.025, .975], axis=0)
            norm = w.sum()
            for j, name in enumerate(names):
                summaries.append({
                    "cell": cell, "weight": panel, "arm": name, "n": int(np.count_nonzero(w)),
                    "formulas": int(np.count_nonzero(wd)), "mass": norm, "effective_n": norm**2 / (w @ w),
                    "w1": (w @ baseline) / norm, "delta": (w @ d[:, j]) / norm,
                    "lower": lo[j], "upper": hi[j], "gross_gain": (w @ np.maximum(d[:, j], 0)) / norm,
                    "displacement": (w @ np.maximum(-d[:, j], 0)) / norm,
                })
    return pl.DataFrame(summaries)


def run(out):
    q = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    if q["qid"].to_list() != list(range(len(q))) or q["formula"].null_count():
        raise ValueError("Expected dense qids and full truth formulas")
    rows = read_rows(q)
    lists = Lists.from_rows(rows)
    saved = pl.read_parquet(out / "allocation_queries.parquet").filter(pl.col("arm") == "w1")
    truth = rows.filter("is_true").select("qid", "formula")
    audit = truth.join(q.select("qid", truth_formula="formula"), on="qid", validate="1:1")
    mismatch = audit.filter(pl.col("formula") != pl.col("truth_formula"))
    if len(mismatch):
        raise ValueError(f"Truth and listed formula differ; cross-fit must purge both: {mismatch}")
    w1 = lists.rr(-lists.slot.astype(np.float64), len(q))
    if not np.allclose(w1, saved.sort("qid")["rr"].to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Reader W1 order does not match the allocation")
    results = {"c2": lists.rr(rows["q_cond"].to_numpy(), len(q)),
               "f0": lists.rr(rows["f0"].to_numpy(), len(q))}
    coverage = {name: rows[name].is_finite().fill_null(False).mean() for name in SPECTRAL}
    x, names, columns = features(rows, lists.start, lists.group, lists.size)
    del rows
    cross, models, split = cross_fit(x, columns, names, lists, q)
    del x
    results.update(cross)
    output = (
        saved.sort("qid").select("qid", "formula", "pool", "cls", "tier", "judge_weight", "central")
        .with_columns(pl.Series("w1", w1), pl.Series("fold", split),
                      *[pl.Series(name, rr) for name, rr in results.items()])
    )
    output.write_parquet(out / "reader_queries.parquet")
    summarize(output, list(results)).write_csv(out / "reader.csv")
    return {"coverage": coverage, "n_rows": len(lists.qid), "n_formula_groups": len(lists.start),
            "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    receipt = {}
    try:
        with usage.Scope() as scope:
            receipt = run(args.out)
    finally:
        receipt.update(scope=scope.report(), process=usage.process())
        (args.out / "reader_usage.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
