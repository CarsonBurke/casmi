"""Bootstrap feedback with a frozen CPU listwise read of measured C5 conditional and prior likelihoods.

Train a small judge first on previously retained easy rivals, then on the actual feedback observations
published by that judge. Its held-out controls are formulas from the same admitted TRAIN-only corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import hardneg
from casmi.cache import locked, write_part
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg.judge import IDENTITY, PHYSICAL, feedback

FEATURES = ["conditional", "prior", "log1p_conditional_nll", "log1p_prior_nll"]
L2 = 0.01


def write_json(path, obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if path.exists() and not path.name.startswith("fit"):
        if path.read_text() != data:
            raise ValueError(f"conflicting fit artifact at {path}")
        return
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def write_roster(rows, path):
    if path.exists():
        if not rows.equals(pl.read_parquet(path)):
            raise ValueError(f"a different physical fit roster already exists at {path}")
        return
    write_part(rows, path)


def features(frame):
    raw = frame.select("canon", "prior").to_numpy().astype(np.float64)
    return np.column_stack((raw, np.log1p(np.maximum(-raw, 0))))


def boundaries(rows):
    ids = rows["bag_id"].to_numpy()
    if not len(ids) or not rows["bag_id"].is_sorted():
        raise ValueError("require nonempty contiguous, sorted bag lists")
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    groups = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))
    target = rows["is_true"].to_numpy()
    if not np.all(np.add.reduceat(target.astype(int), starts) == 1):
        raise ValueError("each fitted list needs exactly one measured positive")
    return starts, groups, target


def objective(w, x, starts, groups, target, l2):
    logits = x @ w
    high = np.maximum.reduceat(logits, starts)
    exp = np.exp(logits - high[groups])
    sums = np.add.reduceat(exp, starts)
    loss = np.mean(high + np.log(sums) - logits[target])
    grad = x.T @ (exp / sums[groups] - target) / len(starts)
    return loss + 0.5 * l2 * (w @ w), grad + l2 * w


def fit(rows, scaling=None):
    x = features(rows)
    center, scale = (x.mean(axis=0), x.std(axis=0).clip(1e-6, None)) if scaling is None else scaling
    x = (x - center) / scale
    bounds = boundaries(rows)
    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        args=(x, *bounds, L2),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 160, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"listwise fit failed: {result.message}")
    return dict(
        features=FEATURES,
        center=center.tolist(),
        scale=scale.tolist(),
        weights=result.x.tolist(),
        l2=L2,
        objective=float(result.fun),
        optimizer_steps=int(result.nit),
    )


def apply_model(rows, model):
    return (
        (features(rows) - np.asarray(model["center"]))
        / np.asarray(model["scale"])
        @ np.asarray(model["weights"])
    )


def metric(rows, scores):
    starts, groups, target = boundaries(rows)
    high = np.maximum.reduceat(scores, starts)
    normalizer = high + np.log(np.add.reduceat(np.exp(scores - high[groups]), starts))
    true = scores[target]
    keys = rows["metric_key"].to_numpy()
    outranks = (scores > true[groups]) | ((scores == true[groups]) & (keys < keys[target][groups]))
    ranks = 1 + np.add.reduceat(outranks.astype(int), starts)
    return dict(
        bags=len(starts),
        pairs=len(rows),
        mean_list_loss=float(np.mean(normalizer - true)),
        rr25=float(np.mean((ranks <= 25) / ranks)),
        top1=float(np.mean(ranks == 1)),
    )


def held_formula(formula):
    return int.from_bytes(hashlib.sha256(formula.encode()).digest()[:8], "big") % 5 == 0


def roster(store, pool_path, own_path):
    native = pl.scan_parquet(pool_path).filter("full_pool").collect()
    if not len(native):
        raise ValueError("no full, outcome-independent native search pools")
    ids = native["bag_id"].unique().to_list()
    cols = [
        *PHYSICAL,
        "is_true",
        "source",
        "canon",
        "prior",
        "candidate_formula",
        "native_hypothesis_formula",
        "native_row",
    ]
    own = (
        pl.scan_parquet(own_path)
        .filter(pl.col("bag_id").is_in(ids))
        .with_columns(
            smiles=pl.col("scored_smiles"),
            source=pl.lit("own_write"),
            native_row=pl.col("archive_row"),
        )
        .select(cols)
        .collect()
    )
    if own.filter("is_true")["bag_id"].n_unique() != len(ids):
        raise ValueError("missing native C5 own-draw truth for a full reservoir bag")
    native = pl.concat([native.select(cols), own], how="vertical_relaxed")
    bags = hardneg.training_bags(store, [0], ids).collect()
    base = hardneg.training_pairs(store, [0], ids).collect()
    if len(ids) != len(bags):
        raise ValueError("unpublished or forbidden bag in native search pool")
    excl, _ = hardneg.training_exclusions(store)
    raw = native.join(
        bags.select("bag_id", "truth_key", "truth_smiles", "formula"), on="bag_id", validate="m:1"
    )
    if raw.filter(pl.col("is_true") != (pl.col("metric_key") == pl.col("truth_key"))).height:
        raise ValueError("candidate drawing truth flag disagrees with registered metric identity")
    clean = raw.filter(
        ~pl.col("metric_key").is_in(excl) & pl.col("canon").is_finite() & pl.col("prior").is_finite()
    )
    # Archive re-batching permits small FP roundoff even on the identical native positive.
    conflicts = (
        clean.group_by(PHYSICAL)
        .agg(spread=pl.max_horizontal([pl.col(c).max() - pl.col(c).min() for c in ("canon", "prior")]))
        .filter(pl.col("spread") > 1e-3)
    )
    if conflicts.height:
        raise ValueError("source observers disagree on a shared physical drawing")
    prior = base.select(*IDENTITY, ledger_smiles="smiles")
    rows = clean.join(prior, on=IDENTITY, how="left", validate="m:1").with_columns(
        retained=pl.col("ledger_smiles").is_not_null(),
        same_drawing=(pl.col("smiles") == pl.col("ledger_smiles")).fill_null(False),
    )
    origins = clean.group_by(IDENTITY).agg(pl.col("source").unique().sort().str.join("+").alias("origins"))
    # One representative spelling per metric identity, chosen independently of measured scores/label.
    rows = rows.sort(
        [*IDENTITY, "same_drawing", "smiles", "source", "native_row"],
        descending=[False, False, True, False, False, False],
    ).unique(IDENTITY, keep="first", maintain_order=True)
    rows = rows.join(origins, on=IDENTITY, validate="1:1")
    rows = rows.filter(
        (pl.col("is_true").sum().over("bag_id") == 1)
        & ((pl.col("retained") & ~pl.col("is_true")).sum().over("bag_id") > 0)
    )
    formulas = rows.select("formula").unique()
    split = formulas.with_columns(held=pl.Series([held_formula(s) for s in formulas["formula"]]))
    rows = rows.join(split, on="formula", validate="m:1").sort(IDENTITY)
    return rows, dict(
        full_native_bags=len(bags),
        signed_source_rows=len(raw),
        removed_forbidden_or_nonfinite=len(raw) - len(clean),
        eligible_bags=rows["bag_id"].n_unique(),
        source_metric_identities=len(rows),
        scored_truth_other_spelling=rows.filter(pl.col("is_true") & ~pl.col("same_drawing")).height,
    )


def source_counts(rows):
    return dict(rows.filter(~pl.col("is_true")).group_by("origins").len().sort("origins").iter_rows())


def fit_round(store, pool_path, own_path, out, iteration):
    if iteration not in (0, 1):
        raise ValueError("this bootstrap experiment defines fits for initial and first refreshed rounds")
    out.mkdir(exist_ok=True, parents=True)
    with locked(out / ".fit.lock"):
        return _fit_frozen(store, pool_path, own_path, out, iteration)


def _fit_frozen(store, pool_path, own_path, out, iteration):
    initial = hardneg.verify_round(store, 0)
    producers = initial["inputs"].get("producers", [])
    native_inputs = {"pool": file_digest(pool_path), "source_rows": file_digest(own_path)}
    for name, expected in native_inputs.items():
        if not any(receipt.get("outputs", {}).get(name) == expected for receipt in producers):
            raise ValueError(f"training round producer failed to bind its native {name} candidate scores")
    rows, coverage = roster(store, pool_path, own_path)
    if native_inputs != {"pool": file_digest(pool_path), "source_rows": file_digest(own_path)}:
        raise ValueError("native candidate scores changed during roster construction")
    train, held = rows.filter(~pl.col("held")), rows.filter("held")
    if not len(held) or not len(train):
        raise ValueError("formula split needs both fit and control queries")
    base = (
        train.filter(pl.col("retained") & ~pl.col("is_true"))
        .sort("bag_id", "canon", "metric_key")
        .group_by("bag_id", maintain_order=True)
        .head(8)
    )
    base = pl.concat([train.filter("is_true"), base]).sort(IDENTITY)
    extra = None
    if iteration:
        from scripts.hardneg.loop import score_binding

        prev = out / "model0.json"
        model0 = json.loads(prev.read_text())
        expected = score_binding(
            store=store,
            trained_through=0,
            judge="c5-listwise:" + file_digest(prev)["sha256"],
            model=prev,
            pool=out / "pool.parquet",
            scores=out / "scores.parquet",
        )
        if json.loads((out / "score_binding.json").read_text()) != expected:
            raise ValueError("first fit score binding changed")
        r1 = hardneg.verify_round(store, 1)
        if r1["inputs"].get("judge") != expected["judge"]:
            raise ValueError("refit requires feedback actually published by first fit judge")
        found = hardneg.observations(store, [1]).filter(pl.col("source") == "judge_search").collect()
        if found.filter(pl.col("producer") != expected["judge"]).height:
            raise ValueError("adversarial observations from wrong judge in this refresh")
        extra = train.join(found.select(PHYSICAL).unique(), on=PHYSICAL, how="semi")
        if len(extra) != len(found.select(PHYSICAL).unique()):
            raise ValueError("refresh contains unseen-source or internal-control draws")
        if model0["pool_input"] != file_digest(pool_path) or model0["own_input"] != file_digest(own_path):
            raise ValueError("native feature source changed between fits")
        train_rows = pl.concat([base, extra]).unique(IDENTITY).sort(IDENTITY)
        scaling = [np.asarray(model0[c]) for c in ("center", "scale")]
    else:
        train_rows, scaling = base, None
    model = fit(train_rows, scaling)
    split = rows.select("bag_id", "formula", "held").unique().sort("bag_id")
    if not iteration:
        write_roster(split, out / "split.parquet")
    elif not split.equals(pl.read_parquet(out / "split.parquet")):
        raise ValueError("control split changed between fits")
    model.update(
        fitting_round=iteration,
        archive="C5 step 3000 native conditional/prior totals",
        pool_input=file_digest(pool_path),
        own_input=file_digest(own_path),
        fit_pairs=len(train_rows),
        fit_bags=train_rows["bag_id"].n_unique(),
        split=file_digest(out / "split.parquet"),
        round_manifest=file_digest(store / "rounds" / f"{iteration:08d}" / "manifest.json"),
    )
    model_path = out / f"model{iteration}.json"
    write_json(model_path, model)
    model_id = "c5-listwise:" + file_digest(model_path)["sha256"]
    # Reload the immutable bytes that will be named in scored observations.
    model = json.loads(model_path.read_text())
    held_score, train_score = apply_model(held, model), apply_model(train, model)
    score_frame = train.select(PHYSICAL).with_columns(score=pl.Series(train_score), model_id=pl.lit(model_id))
    ranked = feedback(train, score_frame, model_id)
    fresh = ranked.filter(~pl.col("is_true") & (pl.col("score_margin") >= 0)).join(
        train.filter("retained").select(IDENTITY), on=IDENTITY, how="anti"
    )
    search = train.select(*PHYSICAL, "is_true", "candidate_formula", "native_hypothesis_formula")
    search_path = out / "pool.parquet"
    if not iteration:
        write_roster(search, search_path)
    elif not search.equals(pl.read_parquet(search_path)):
        raise ValueError("scored physical search roster changed between fits")
    scores_path = out / ("scores.parquet" if not iteration else "scores_next.parquet")
    signed = ranked.sort(IDENTITY).select(
        *PHYSICAL, "model_id", "score", "true_score", "score_margin", "rank"
    )
    write_roster(signed, scores_path)
    from scripts.hardneg.loop import score_binding

    binding = score_binding(
        store=store,
        trained_through=iteration,
        judge=model_id,
        model=model_path,
        pool=search_path,
        scores=scores_path,
    )
    write_json(out / ("score_binding.json" if not iteration else "score_binding_next.json"), binding)
    outside = train.filter(~pl.col("retained") & ~pl.col("is_true"))
    report = dict(
        model_id=model_id,
        coverage=coverage,
        fit_rivals_by_origin=source_counts(train_rows),
        control_rivals_by_origin=source_counts(held),
        search_errors_by_origin=source_counts(
            train.join(ranked.filter(pl.col("score_margin") >= 0).select(IDENTITY), on=IDENTITY, how="semi")
        ),
        admitted_feedback_by_origin={} if extra is None else source_counts(extra),
        held_formulas=held["formula"].n_unique(),
        fit_formulas=train["formula"].n_unique(),
        fit_pairs=len(train_rows),
        measured=metric(held, held_score),
        control_at_native_c5=metric(held, held["canon"].to_numpy()),
        search=metric(train, train_score),
        easy_fit=metric(base, apply_model(base, model)),
        fresh_searchable_keys=len(outside),
        bags_with_fresh_searchable_keys=outside["bag_id"].n_unique(),
        fresh_rival_errors=len(fresh),
        bags_with_fresh_rival_errors=fresh["bag_id"].n_unique(),
        admitted_feedback=0 if extra is None else len(extra),
        fit_rows_added=len(train_rows) - len(base),
    )
    if iteration:
        # Draw the same number of additional competitors per fit bag from its same measured reserve.
        # The permutation is independent of model scores and permits chance overlap with judge mistakes.
        added = extra.join(base.select(IDENTITY), on=IDENTITY, how="anti")
        counts = added.group_by("bag_id").len().rename({"len": "n"})
        candidates = train.filter(~pl.col("is_true")).join(base.select(IDENTITY), on=IDENTITY, how="anti")
        random = (
            candidates.join(counts, on="bag_id", validate="m:1")
            .sort("bag_id", pl.struct(IDENTITY).hash(seed=6207), "metric_key")
            .filter(pl.int_range(pl.len()).over("bag_id") < pl.col("n"))
            .drop("n")
        )
        if (
            not random.group_by("bag_id")
            .len()
            .sort("bag_id")
            .equals(added.group_by("bag_id").len().sort("bag_id"))
        ):
            raise ValueError("matched random control has different per-bag extra counts")
        random_rows = pl.concat([base, random]).sort(IDENTITY)
        control = fit(random_rows, scaling)
        control.update(
            round1_binding=model["round_manifest"],
            split=model["split"],
            selection="stable Polars struct(bag_id,metric_key) hash, seed 6207",
            pool_input=model["pool_input"],
            own_input=model["own_input"],
        )
        write_json(out / "random_control.json", control)
        report["equal_count_random"] = dict(
            fit_pairs=len(random_rows),
            added=len(random),
            accidental_overlap=len(random.join(added.select(IDENTITY), on=IDENTITY, how="semi")),
            measured=metric(held, apply_model(held, control)),
            rivals_by_origin=source_counts(random),
        )
        first = pl.read_parquet(out / "scores.parquet")
        both = feedback(train, first, "c5-listwise:" + file_digest(out / "model0.json")["sha256"]).select(
            *IDENTITY, margin_first="score_margin"
        )
        change = ranked.join(both, on=IDENTITY).filter(~pl.col("is_true"))
        report["new_errors_after_refit"] = change.filter(
            (pl.col("margin_first") < 0) & (pl.col("score_margin") >= 0)
        ).height
        report["previous_errors_resolved"] = change.filter(
            (pl.col("margin_first") >= 0) & (pl.col("score_margin") < 0)
        ).height
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--own", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    with Scope(interval=0.05, whole=True) as scope:
        report = fit_round(args.store, args.pool, args.own, args.out, args.iteration)
    report["scope"] = scope.report()
    write_json(args.out / f"fit{args.iteration}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
