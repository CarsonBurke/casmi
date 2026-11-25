"""Cross-fit generated-source recognition and a rank-loss budget on signed W1 requests."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logsumexp

from casmi import receipt, usage
from casmi.absent.posterior import (
    absence_features,
    candidate_log_mass,
    fit_absence,
    fit_inverse_temperature,
    in_catalogue_gauge,
)
from casmi.metric import grouped_rr
from scripts.bayes_posterior.beam_inputs import load
from scripts.bayes_posterior.beam_read import _compare, pack_scores, physical_rows, replay
from scripts.iso_unified.evaluate import paired

PRICES = np.array([0., .5, 1., 2., 3., 5., np.inf])
POLICIES = ("post_evidence", "post_donor", "post_guard")


@dataclass(frozen=True)
class RequestScores:
    db: np.ndarray
    db_truth: np.ndarray
    gen: np.ndarray
    gen_truth: np.ndarray
    absent: np.ndarray
    hit: np.ndarray
    gate_features: np.ndarray
    hit_features: np.ndarray
    donor_features: np.ndarray
    original_rr: np.ndarray
    fold: np.ndarray


def score_gaps(db: np.ndarray, gen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare co-scored sources on the same realized mixed score gauge."""
    count_db, count_gen = np.isfinite(db).sum(axis=1), np.isfinite(gen).sum(axis=1)
    if (count_db == 0).any() or (count_gen == 0).any():
        raise ValueError("mixed evidence requires a scoreable candidate in both sources")
    db, gen = np.where(np.isfinite(db), db, -np.inf), np.where(np.isfinite(gen), gen, -np.inf)
    gap = gen.max(axis=1) - db.max(axis=1)
    log_mean = (logsumexp(gen, axis=1) - np.log(count_gen)) - (logsumexp(db, axis=1) - np.log(count_db))
    return gap, log_mean


def _requests(per: pl.DataFrame, original: pl.DataFrame, mixed: pl.DataFrame) -> tuple[pl.DataFrame, RequestScores]:
    queries = per.filter(pl.col("changed") & pl.col("guarded")).sort("qid")
    qids = queries["qid"].to_numpy()
    original = physical_rows(queries, original.join(queries.select("qid"), on="qid", how="semi"))
    mixed = physical_rows(queries, mixed.join(queries.select("qid"), on="qid", how="semi"))
    db = pack_scores(qids, original)
    gen = pack_scores(qids, mixed.filter("generated"))
    kept = pack_scores(qids, mixed.filter(~pl.col("generated")))
    if ((db.truth.sum(axis=1) + gen.truth.sum(axis=1)) > 1).any():
        raise ValueError("rank-price calculation expects one exact metric key per candidate")
    max_gap, mean_gap = score_gaps(kept.scores, gen.scores)
    donor = queries["donor_sim"].to_numpy()
    gate = np.column_stack((absence_features(db.scores, queries["z_absent"].to_numpy()), max_gap))
    donor_features = np.column_stack((gate, np.where(np.isfinite(donor), donor, 0.), np.isfinite(donor)))
    return queries, RequestScores(db.scores, db.truth, gen.scores, gen.truth, queries["db_absent"].to_numpy(),
                                  queries["generated_hit"].to_numpy(), gate, np.column_stack((max_gap, mean_gap)),
                                  donor_features, queries["original"].to_numpy(), queries["fold_family"].to_numpy())


def _masses(view: RequestScores, train: np.ndarray, test: np.ndarray, *, donor: bool = False) -> tuple:
    use = train & view.absent
    gate = view.donor_features if donor else view.gate_features
    absence_fit = fit_absence(gate[train], view.absent[train], penalty=.02)
    hit_fit = fit_absence(view.hit_features[use], view.hit[use], penalty=.05)
    log_odds = absence_fit.log_odds(gate[test])
    prob = expit(hit_fit.log_odds(view.hit_features[test]))
    beta_db = fit_inverse_temperature(view.db[train], view.db_truth[train])
    beta_gen = fit_inverse_temperature(view.gen[use], view.gen_truth[use])
    db, gen, _ = candidate_log_mass(view.db[test], view.gen[test], log_odds, prob, beta_db, beta_gen)
    mapped = in_catalogue_gauge(view.db[test], db, gen, beta_db)
    calibration = {name: {k: v.tolist() for k, v in asdict(fit).items()}
                   for name, fit in (("absence", absence_fit), ("generated_hit", hit_fit))}
    return view.db[test], mapped, log_odds, prob, {
        "beta_db": beta_db, "beta_gen": beta_gen, "train": int(train.sum()),
        "train_generated_hits": int(view.hit[use].sum()), "calibration": calibration,
    }


def _ranks(view: RequestScores, test: np.ndarray, db: np.ndarray, gen: np.ndarray, price: float) -> np.ndarray:
    scores = np.concatenate((db, gen - price), axis=1)
    truth = np.concatenate((view.db_truth[test], view.gen_truth[test]), axis=1)
    starts = np.arange(len(scores)) * scores.shape[1]
    return np.nan_to_num(grouped_rr(starts, truth.ravel(), np.where(np.isfinite(scores), scores, np.nan).ravel()))


def _choose_price(view: RequestScores, outer_train: np.ndarray) -> tuple[float, list[dict]]:
    held_ranks = np.zeros((len(view.fold), len(PRICES)))
    for fold in np.unique(view.fold[outer_train]):
        train, test = outer_train & (view.fold != fold), outer_train & (view.fold == fold)
        db, gen, _, _, info = _masses(view, train, test)
        for i, price in enumerate(PRICES):
            held_ranks[test, i] = _ranks(view, test, db, gen, price / info["beta_db"])
    present = outer_train & ~view.absent
    delta = held_ranks - view.original_rr[:, None]
    gains = delta[outer_train].mean(axis=0)
    harm = delta[present].mean(axis=0)
    # The no-beam endpoint is the raw original score tape, including its tie gauge.
    gains[-1], harm[-1] = 0., 0.
    feasible = np.flatnonzero(harm >= -.001)
    winner = max(feasible, key=lambda i: (gains[i], PRICES[i]))
    ledger = [{"price": None if not np.isfinite(price) else price, "lift": gain, "present_lift": h}
              for price, gain, h in zip(PRICES, gains, harm, strict=True)]
    return float(PRICES[winner]), ledger


def _categorical_quality(absent: np.ndarray, hit: np.ndarray, q_abs: np.ndarray, q_hit: np.ndarray) -> dict:
    values = np.column_stack((1. - q_abs, q_abs * q_hit, q_abs * (1. - q_hit)))
    category = np.where(absent, np.where(hit, 1, 2), 0)
    actual = np.eye(3)[category]
    true_p = values[np.arange(len(values)), category]
    return {"queries": len(values), "nll": float(-np.log(true_p.clip(np.finfo(np.float64).eps, 1.)).mean()),
            "brier": float(((values - actual)**2).sum(axis=1).mean()),
            "state_prevalence": actual.mean(axis=0).tolist(), "state_probability": values.mean(axis=0).tolist()}


def cross_fit(view: RequestScores) -> tuple[dict, dict, dict]:
    count = len(view.fold)
    rank = dict.fromkeys(POLICIES)
    for arm in rank:
        rank[arm] = view.original_rr.copy()
    odds = np.full((count, 2), np.nan)
    prob = np.full((count, 2), np.nan)
    notes = {}
    for fold in np.unique(view.fold):
        train, test = view.fold != fold, view.fold == fold
        price, inner = _choose_price(view, train)
        db, gen, odds[test, 0], prob[test, 0], info = _masses(view, train, test)
        rank["post_evidence"][test] = _ranks(view, test, db, gen, 0.)
        if np.isfinite(price):
            rank["post_guard"][test] = _ranks(view, test, db, gen, price / info["beta_db"])
        db_donor, gen_donor, odds[test, 1], prob[test, 1], donor_info = _masses(view, train, test, donor=True)
        rank["post_donor"][test] = _ranks(view, test, db_donor, gen_donor, 0.)
        notes[str(fold)] = info | {"donor": donor_info, "held": int(test.sum()), "inner": inner,
                                  "selected_price": price if np.isfinite(price) else None}
    diag = {
        "post_evidence": _categorical_quality(view.absent, view.hit, expit(odds[:, 0]), prob[:, 0]),
        "post_donor": _categorical_quality(view.absent, view.hit, expit(odds[:, 1]), prob[:, 1]),
    }
    return rank, notes, diag


def _metrics(per: pl.DataFrame) -> dict:
    groups = {
        "strict": pl.col("guarded"),
        "requested_present": pl.col("guarded") & pl.col("requested") & ~pl.col("db_absent"),
        "requested_absent": pl.col("guarded") & pl.col("requested") & pl.col("db_absent"),
        "strict_np_nonmember": pl.col("guarded") & (pl.col("pool") == "np") & ~pl.col("member"),
        "strict_pub_nonmember": pl.col("guarded") & (pl.col("pool") == "pub") & ~pl.col("member"),
    }
    out = {}
    for key, mask in groups.items():
        group = per.filter(mask)
        original = group["original"].to_numpy()
        family = group["family"].to_numpy()
        out[key] = {arm: paired(group[arm].to_numpy() - original, family) for arm in POLICIES}
        out[key]["queries"] = len(group)
    return out


def run(data: Path, out: Path) -> None:
    from scripts.bayes_posterior.donor_inputs import load as load_donors

    with usage.Scope() as scope:
        pack = load(data)
        per, _ = replay(pack.queries, pack.control, pack.mixed)
        don, sources = load_donors(data, pack.queries)
        per = per.join(don, on="qid", how="left", validate="1:1", maintain_order="left")
        query, view = _requests(per, pack.control, pack.mixed)
        rank, notes, quality = cross_fit(view)
        held = query.select("qid").with_columns(pl.Series(a, v) for a, v in rank.items())
        per = per.join(held, on="qid", how="left", validate="1:1", maintain_order="left")
        per = per.with_columns(pl.col(arm).fill_null(pl.col("original")) for arm in POLICIES)
        eligible = per.filter(pl.col("changed") & pl.col("guarded"))
        quality["pre_calibrated"] = _categorical_quality(eligible["db_absent"].to_numpy(),
            eligible["generated_hit"].to_numpy(), eligible["p_calibrated"].to_numpy(),
            eligible["p_generated_hit_given_absent"].to_numpy())
        results = {"mixed": _metrics(per), "corrected_leader": {k: v["delta_vs_original"]["protect_top1"]
                                                                for k, v in _compare(per).items()},
                   "calibration": quality, "folds": notes, "scored_contexts": len(held)}
        out.mkdir(parents=True, exist_ok=True)
        predictions = out / "per-query.parquet"
        per.drop("truth_key").write_parquet(predictions)
        report = receipt.receipt(pack.sources | sources, results | {"usage": scope.report()})
        report["outputs"] = {predictions.name: receipt.file_digest(predictions)}
        receipt.write(out / "read.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
