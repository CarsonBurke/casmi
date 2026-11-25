"""Read family-OOF source posterior policies on the sealed W1 live requests."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi import receipt, usage
from casmi.absent.posterior import (
    absence_features,
    candidate_log_mass,
    fit_absence,
    fit_inverse_temperature,
    in_catalogue_gauge,
)
from casmi.metric import TIE_RTOL
from scripts.iso_unified.evaluate import expected_rr, paired

POLICIES = ("raw_mass", "affine_mass", "calibrated_mass", "calibrated_temperature", "protect_top1")
NATIVE = ("original", "retained_original", "retained_rescored", "native")
KEY = ("qid", "key")


@dataclass(frozen=True)
class PackedScores:
    scores: np.ndarray
    truth: np.ndarray
    query: np.ndarray
    slot: np.ndarray

    def unpack(self, data: np.ndarray) -> np.ndarray:
        return data[self.query, self.slot]


def pack_scores(qids: np.ndarray, rows: pl.DataFrame) -> PackedScores:
    """Pack scores in query-major order while retaining the physical row scatter."""
    row_qids = rows["qid"].to_numpy()
    query = np.searchsorted(qids, row_qids)
    if (query >= len(qids)).any() or not np.array_equal(qids[query], row_qids):
        raise ValueError("candidate rows do not bind to the signed query roster")
    sizes = np.bincount(query, minlength=len(qids))
    slot = np.arange(len(rows)) - (sizes.cumsum() - sizes)[query]
    dims = (len(qids), int(sizes.max(initial=0)))
    scores = np.full(dims, -np.inf)
    truth = np.zeros(dims, bool)
    scores[query, slot] = rows["score"].to_numpy()
    truth[query, slot] = rows["is_true"].to_numpy()
    return PackedScores(scores, truth, query, slot)


def physical_rows(queries: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    return (rows.join(queries.select("qid", "truth_key"), on="qid", how="left", validate="m:1")
            .with_columns(is_true=pl.col("key") == pl.col("truth_key")).drop("truth_key")
            .sort("qid", "rank"))


def _marginals(
    queries: pl.DataFrame, db: PackedScores, gen: PackedScores,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    fit_rows = queries.filter("guarded")
    for key in ("family", "truth_key"):
        if (fit_rows.group_by(key).agg(pl.col("fold_family").n_unique().alias("n"))["n"] != 1).any():
            raise ValueError(f"signed W1 folds split a {key} across calibration folds")
    folds = queries["fold_family"].to_numpy()
    if len(set(folds)) != 5:
        raise ValueError("expected all five signed W1 folds")
    strict = queries["guarded"].to_numpy()
    requested = queries["requested"].to_numpy()
    has_gen = np.isfinite(gen.scores).any(axis=1)
    has_db = np.isfinite(db.scores).any(axis=1)
    absent = ~(db.truth & np.isfinite(db.scores)).any(axis=1)
    gen_hit = (gen.truth & np.isfinite(gen.scores)).any(axis=1)
    if np.any(has_gen & ~requested) or np.any(gen_hit & ~absent):
        raise ValueError("a generated exact-key truth overlaps the original scoreable slate or request support")
    x = absence_features(db.scores, queries["z_absent"].to_numpy())
    raw = x[:, 0]
    p_native = queries["p_absent"].to_numpy()
    comparable = has_db & np.isfinite(p_native) & np.isfinite(raw)
    if not np.array_equal(comparable, has_db) or not np.allclose(expit(raw[comparable]), p_native[comparable], atol=5e-7,
                                                                rtol=1e-6):
        raise ValueError("the signed pre-beam absent probability does not reproduce")
    logits = {"raw": raw, "affine": raw.copy(), "calibrated": raw.copy()}
    hit = np.zeros(len(queries))
    metadata = {}
    params = {}
    for fold in sorted(set(folds)):
        train, test = strict & (folds != fold), strict & (folds == fold)
        ok_train, ok_test = train & has_db, test & has_db
        fits = {"affine": fit_absence(x[ok_train, :1], absent[ok_train]),
                "calibrated": fit_absence(x[ok_train], absent[ok_train])}
        for name, fit in fits.items():
            features = x[ok_test, :len(fit.mean)]
            logits[name][ok_test] = fit.log_odds(features)
        eligible = train & requested & absent & has_gen
        count, found = int(eligible.sum()), int((eligible & gen_hit).sum())
        phit = (found + 1) / (count + 2)
        hit[test & has_gen] = phit
        beta_db = fit_inverse_temperature(db.scores[train], db.truth[train])
        beta_gen = fit_inverse_temperature(gen.scores[eligible], gen.truth[eligible])
        params[int(fold)] = (test, beta_db, beta_gen)
        metadata[str(fold)] = {
            "fit": int(train.sum()), "held": int(test.sum()), "conditional_hit_fit": count,
            "conditional_hit_positives": found, "conditional_hit_probability": phit,
            "beta_catalogue": beta_db, "beta_generated": beta_gen,
            "calibration": {name: {k: v.tolist() for k, v in asdict(fit).items()} for name, fit in fits.items()},
        }
    return absent, gen_hit, {"logits": logits, "hit": hit, "params": params, "metadata": metadata}, x


def protect_leaders(catalogue: np.ndarray, generated: np.ndarray) -> np.ndarray:
    leader = catalogue.max(axis=1, initial=-np.inf)
    finite = np.isfinite(leader)
    guard = np.full(len(leader), np.inf)
    # Leave room below both the incumbent's full tie block and the metric tolerance.
    guard[finite] = leader[finite] - 3. * TIE_RTOL * np.maximum(1., np.abs(leader[finite]))
    gen_leader = generated.max(axis=1, initial=-np.inf)
    return generated - np.maximum(gen_leader - guard, 0.)[:, None]


def _mass_columns(queries: pl.DataFrame, db: PackedScores, gen: PackedScores, fit: dict) -> tuple[dict, dict]:
    strict = queries["guarded"].to_numpy()
    changed = queries["changed"].to_numpy()
    logits, hit = fit["logits"], fit["hit"]
    db_arms, gen_arms = {}, {}
    extensions = {
        "raw_mass": "raw", "affine_mass": "affine", "calibrated_mass": "calibrated",
        "calibrated_temperature": "calibrated", "protect_top1": "calibrated",
    }
    for arm, model in extensions.items():
        use_temperature = arm in ("calibrated_temperature", "protect_top1")
        gen_values = np.full(gen.scores.shape, -np.inf)
        for test, beta_db, beta_gen in fit["params"].values():
            use = test & changed
            if not use.any():
                continue
            dist_db, dist_gen, _outside = candidate_log_mass(
                db.scores[use], gen.scores[use], logits[model][use], hit[use],
                beta_db if use_temperature else 1., beta_gen if use_temperature else 1.,
            )
            mapped_gen = in_catalogue_gauge(db.scores[use], dist_db, dist_gen,
                                            beta_db if use_temperature else 1.)
            if arm == "protect_top1":
                mapped_gen = protect_leaders(db.scores[use], mapped_gen)
            gen_values[use] = mapped_gen
        if np.isfinite(gen_values[~(strict & changed)]).any():
            raise ValueError("posterior scored a generated row outside the strict observed support")
        db_arms[arm], gen_arms[arm] = db.unpack(db.scores), gen.unpack(gen_values)
    return db_arms, gen_arms


def _native_columns(queries: pl.DataFrame, control: pl.DataFrame, mixed: pl.DataFrame) -> pl.DataFrame:
    retained = mixed.filter(~pl.col("generated")).select(*KEY, "ik14", mixed="score")
    db = control.join(retained, on=[*KEY, "ik14"], how="left", validate="1:1", maintain_order="left")
    db = db.join(queries.select("qid", "changed"), on="qid", validate="m:1", maintain_order="left")
    return db.with_columns(
        original=pl.col("score"),
        retained_original=pl.when(~pl.col("changed") | pl.col("mixed").is_not_null()).then(pl.col("score")),
        retained_rescored=pl.when(pl.col("changed")).then(pl.col("mixed")).otherwise(pl.col("score")),
        native=pl.when(pl.col("changed")).then(pl.col("mixed")).otherwise(pl.col("score")),
    )


def _binary_quality(logits: np.ndarray, truth: np.ndarray) -> dict:
    p = expit(logits)
    eps = np.finfo(np.float64).eps
    p_log = p.clip(eps, 1. - eps)
    bins = np.minimum(np.floor(10 * p).astype(int), 9)
    return {
        "queries": len(p), "absent_rate": float(truth.mean()),
        "brier": float(np.mean((p - truth)**2)),
        "nll": float(-np.mean(np.where(truth, np.log(p_log), np.log1p(-p_log)))),
        "reliability": [
            {"bin": int(b), "n": int((bins == b).sum()), "p": float(p[bins == b].mean()),
             "frequency": float(truth[bins == b].mean())}
            for b in np.unique(bins)
        ],
    }


def _compare(per: pl.DataFrame) -> dict:
    groups = {
        "strict": pl.col("guarded"),
        "requested": pl.col("guarded") & pl.col("requested"),
        "requested_present": pl.col("guarded") & pl.col("requested") & ~pl.col("db_absent"),
        "requested_absent": pl.col("guarded") & pl.col("requested") & pl.col("db_absent"),
        "strict_nonmember_np": pl.col("guarded") & ~pl.col("member") & (pl.col("pool") == "np"),
        "strict_nonmember_pub": pl.col("guarded") & ~pl.col("member") & (pl.col("pool") == "pub"),
    }
    sections = {}
    for group, mask in groups.items():
        subset = per.filter(mask)
        if subset.is_empty():
            sections[group] = {"queries": 0}
            continue
        family = subset["family"].to_numpy()
        before = subset["original"].to_numpy()
        sections[group] = {
            "queries": len(subset), "absent": int(subset["db_absent"].sum()),
            "generated_hits": int(subset["generated_hit"].sum()),
            "mrr_at_25": {a: subset[a].mean() for a in NATIVE + POLICIES},
            "delta_vs_original": {a: paired(subset[a].to_numpy() - before, family) for a in (*NATIVE[1:], *POLICIES)},
            "native_damage_decomposition": {
                "eviction": (subset["retained_original"] - subset["original"]).mean(),
                "retained_rescore": (subset["retained_rescored"] - subset["retained_original"]).mean(),
                "generated_competition": (subset["native"] - subset["retained_rescored"]).mean(),
            },
        }
    return sections


def replay(queries: pl.DataFrame, control: pl.DataFrame, mixed: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Keep every query in the archival reproduction and use only guarded OOF scores for inference."""
    queries = queries.sort("qid")
    qids = queries["qid"].to_numpy()
    control = physical_rows(queries, control)
    mixed = physical_rows(queries, mixed)
    extra = mixed.filter("generated")
    db, gen = pack_scores(qids, control), pack_scores(qids, extra)
    absent, gen_hit, fit, _features = _marginals(queries, db, gen)
    db_cols, gen_cols = _mass_columns(queries, db, gen, fit)
    rank_cols = ("bag_id", "ik14", "key", "is_true", *NATIVE, *POLICIES)
    first = (_native_columns(queries, control, mixed)
             .with_columns(pl.Series(a, s) for a, s in db_cols.items()).select(rank_cols))
    second = (extra.with_columns(
        pl.col("score").alias("native"), *(pl.lit(None, dtype=pl.Float64).alias(a) for a in NATIVE[:-1]),
        *(pl.Series(a, s) for a, s in gen_cols.items()),
    ).select(rank_cols))
    rows = pl.concat([first, second], how="vertical_relaxed")
    per = expected_rr(queries.with_columns(
        db_absent=pl.Series(absent), generated_hit=pl.Series(gen_hit),
        p_affine=pl.Series(expit(fit["logits"]["affine"])),
        p_calibrated=pl.Series(expit(fit["logits"]["calibrated"])),
        p_generated_hit_given_absent=pl.Series(fit["hit"]),
    ), rows, NATIVE + POLICIES)
    native = float((per["native"] - per["original"]).mean())
    if len(per) != 2750 or not np.isclose(native, .00831042, atol=1e-7, rtol=0.):
        raise ValueError(f"expected exact archived live replay, got W1 delta {native}")
    strict = queries["guarded"].to_numpy()
    requested = queries["requested"].to_numpy()
    return per, {
        "archival": {"queries": len(per), "original_mrr": per["original"].mean(), "native_mrr": per["native"].mean(),
                     "delta": native},
        "metrics": _compare(per),
        "calibration": {
            name: {
                "strict": _binary_quality(values[strict], absent[strict]),
                "requested": _binary_quality(values[strict & requested], absent[strict & requested]),
            }
            for name, values in fit["logits"].items()
        },
        "folds": fit["metadata"],
    }


def run(data: Path, out: Path) -> None:
    from scripts.bayes_posterior.beam_inputs import load

    with usage.Scope() as scope:
        pack = load(data)
        per, result = replay(pack.queries, pack.control, pack.mixed)
        out.mkdir(parents=True, exist_ok=True)
        predictions = out / "per-query.parquet"
        per.drop("truth_key").write_parquet(predictions)
        report = receipt.receipt(pack.sources, result | {"usage": scope.report()})
        report["outputs"] = {predictions.name: receipt.file_digest(predictions)}
        receipt.write(out / "read.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
