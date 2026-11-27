"""Family-held C3 absence prediction and exact fixed-budget archive replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.metric import MAX_RANK
from scripts.editsearch.c3_w1_oof_placement import ACTIONS, SLOTS, exact_geometry, placements
from scripts.editsearch.c3_w1_writer_issue import read
from scripts.frontier_autopsy.sources import pinned
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.four_engine_regime.route_inputs import FOUR, mass_support, native_scores, parent_scope, route_guard

ROUTE_ROOT = Path("data/tmp/codex_4eng_regime_20261126/route")
TAPE = Path("tmp/writer_analog_20261124/w1_c3_rescue_v4_24k")
TAPE_SHA = {
    "blind_top1_reach.parquet": "8b6cc177b2f487a57ceb295c23a9e42c0b4e8ead72b83ef456f667c431f898bf",
    "blind_top1_canon.parquet": "7abc123d8a762865038868fd395e748aaf3477a3eaffffd8e5d7aa5ef7cf107f",
    "w1_rescue_meta.parquet": "f47827988981d7d0a76905313535b13aefa250333d7b53af9eb60d0faf725d4a",
    "decode_summary.json": "9d2b36c3286d2c1917226d4b2c79f7c0e7e6f20737eddf082eca2884a63d2635",
    "prep_summary.json": "594935c27bc516a9f6ae4d03ecba9ec1cfc379513e115f5b26eb5ae20ede2e7d",
    "rescore_summary.json": "c7a0f776a43dc7c91929c226552e1961b3cb2031940dce0175cff1dee1382b9c",
}
WIDE_REPORT = Path("tmp/c3_rerank_20261126/widened-w1/report/report.json")
WIDE_SHA = "66a8f6d2d0b04eb74cb175bb6e61d46b689b7035d5a850f896a46d98bd3c3568"
BUDGETS = (550, 1375)
DRAWS = 512
SLOT = 5
RIDGE = .10
FEATURES = (
    "e2e_margin", "treecross_margin", "forward_margin", "writer_margin",
    "e2e_entropy", "treecross_entropy",
    "all_four_disagreement", "core_three_disagreement", "model_unexplained", "raw_tic_unexplained",
)
ARMS = ("stage2_margin", "legacy_absence", "physics_oof", "physics_core_oof")
CORE = tuple(c for c in FEATURES if c not in {"writer_margin", "all_four_disagreement"})


def aggregates(rows: pl.DataFrame) -> pl.DataFrame:
    """Canonical top-score summaries with no labels or structural features."""
    required = {"qid", "ik14", "key", *FOUR}
    if set(rows.columns) != required:
        raise ValueError("routing summaries require scores and identity coordinates only")
    keyed = (rows.with_columns(key=pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")))
             .group_by("qid", "key").agg(*(pl.when(pl.col(c).is_finite()).then(pl.col(c)).max().alias(c)
                                            for c in FOUR))
             .sort("qid", "key"))
    qids = keyed["qid"].to_numpy()
    edges = np.r_[0, np.flatnonzero(qids[1:] != qids[:-1]) + 1, len(qids)]
    matrix = keyed.select(FOUR).to_numpy()
    out = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        row = {"qid": int(qids[a])}
        wins = {}
        for j, c in enumerate(FOUR):
            scores = matrix[a:b, j]
            support = np.flatnonzero(np.isfinite(scores))
            row[f"{c}_margin"] = None
            if c in {"e2e", "treecross"}:
                row[f"{c}_entropy"] = None
            if len(support) < 2:
                continue
            x = scores[support]
            ordered = np.partition(x, -2)
            gap = ordered[-1] - ordered[-2]
            scale = x.std()
            row[f"{c}_margin"] = float(gap / scale) if scale > 1.e-12 else 0.
            if gap > 1.e-12:
                wins[c] = int(support[x.argmax()])
            if c in {"e2e", "treecross"}:
                z = (x - x.mean()) / scale if scale > 1.e-12 else np.zeros_like(x)
                logp = z - logsumexp(z)
                row[f"{c}_entropy"] = float(-np.dot(np.exp(logp), logp) / np.log(len(x)))
        for name, engines in (("all_four_disagreement", FOUR), ("core_three_disagreement", FOUR[:3])):
            row[name] = None
            if all(c in wins for c in engines):
                ordered = [wins[c] for c in engines]
                discord = sum(x != y for i, x in enumerate(ordered) for y in ordered[i + 1:])
                row[name] = discord / (len(engines) * (len(engines) - 1) / 2.)
        out.append(row)
    return pl.DataFrame(out, infer_schema_length=None).cast({"qid": rows.schema["qid"]})


def stage2_priority(shelf: pl.DataFrame, bags: pl.DataFrame) -> np.ndarray:
    """Negative top-1-to-top-2 Stage 2 logit gap over distinct parent metric keys."""
    k = (shelf.filter(pl.col("stage2").is_finite())
         .with_columns(key=pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")))
         .group_by("qid", "key").agg(pl.col("stage2").max())
         .sort("qid", "stage2", descending=[False, True])
         .group_by("qid").agg(score=pl.col("stage2").get(1, null_on_oob=True) - pl.col("stage2").first()))
    return bags.select("qid").join(k, on="qid", how="left", validate="1:1", maintain_order="left").get_column(
        "score").fill_null(0.).to_numpy()


def family_oof(x: np.ndarray, y: np.ndarray, folds: np.ndarray, strict: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Fit each held group using label-free feature normalization on its other groups."""
    out = np.full(len(x), np.nan)
    audits = []
    for held in np.unique(folds):
        test = folds == held
        train = strict & ~test
        observed = np.isfinite(x)
        size = observed[train].sum(0)
        center = np.divide(np.where(observed[train], x[train], 0.).sum(0), size,
                           out=np.zeros(x.shape[1]), where=size > 0)
        f = np.where(observed, x - center, 0.)
        scale = np.sqrt(np.mean(f[train] ** 2, axis=0))
        scale[scale < 1.e-12] = 1.
        z = np.column_stack((np.ones(len(f)), f / scale))
        n = int(train.sum())
        xx, yy = z[train], y[train]
        penalty = np.r_[0., np.full(x.shape[1], RIDGE)]

        def objective(w):
            scores = xx @ w
            loss = np.mean(np.logaddexp(0., scores) - yy * scores) + .5 * np.dot(penalty, w * w)
            return loss, xx.T @ (expit(scores) - yy) / n + penalty * w

        fitted = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
        if not fitted.success:
            raise ValueError(f"C3 fold {held} failed to converge: {fitted.message}")
        # Upstream score vetoed cells stay neutral and are never supplied as missing indicators.
        out[test] = expit(z[test] @ fitted.x)
        audits.append({"fold": int(held), "train": n, "test": int(test.sum()), "positives": int(yy.sum()),
                       "center": center.tolist(), "scale": scale.tolist(), "weights": fitted.x.tolist()})
    if not np.isfinite(out).all():
        raise ValueError("predictions are missing from the family-held C3 routes")
    return out, audits


def route_order(priority: np.ndarray, qid: np.ndarray, budget: int) -> np.ndarray:
    if not np.isfinite(priority).all() or not 0 < budget <= len(qid) or len(np.unique(qid)) != len(qid):
        raise ValueError("route budget requires a complete finite unique query roster")
    order = np.lexsort((qid, -priority))[:budget]
    mask = np.zeros(len(qid), dtype=bool)
    mask[order] = True
    return mask


def load_tape(data: Path, bags: pl.DataFrame, shelf: pl.DataFrame, native: pl.DataFrame
              ) -> tuple[pl.DataFrame, list[Path]]:
    paths = {name: pinned(data / TAPE / name, sha) for name, sha in TAPE_SHA.items()}
    if (read(paths["decode_summary.json"])["queries"] != 892
            or read(paths["prep_summary.json"])["blind_top1"]["parent_absent"]["hits_512"] != 399
            or read(paths["rescore_summary.json"])["step"] != 24000):
        raise ValueError("unexpected blind analog_v4 512-draw archive")
    meta = pl.read_parquet(paths["w1_rescue_meta.parquet"], columns=["qid", "truth_key", "cohort", "blind_f1"])
    reach = (pl.read_parquet(paths["blind_top1_reach.parquet"], columns=["qid", "rank_cond", "cohort"])
             .cast({"qid": bags.schema["qid"]})
             .with_columns(pl.when(pl.col("rank_cond") > 0).then("rank_cond").alias("rank_cond")))
    labels = bags.select("qid", "truth_key", "guarded", "has_parent")
    check = (meta.join(reach, on=["qid", "cohort"], validate="1:1")
             .join(labels.rename({"truth_key": "read_key"}), on="qid", validate="1:1"))
    if (len(check) != len(reach) or len(check) != 892 or not check["guarded"].all()
            or not check["truth_key"].equals(check["read_key"], check_names=False)
            or not (check["cohort"] == "parent_absent").equals(~check["has_parent"], check_names=False)
            or check.filter(pl.col("cohort") == "parent_absent").height != 531
            or check.filter(pl.col("cohort") == "k128_pruned").height != 111
            or check.filter((pl.col("cohort") == "parent_absent") & (pl.col("rank_cond") <= DRAWS)).height != 399):
        raise ValueError("blind top1 writer archive does not reproduce all strict full-parent misses")
    source = pl.read_parquet(paths["blind_top1_canon.parquet"],
                             columns=["qid", "ik14", "formula", "writer_canon"]).cast({"qid": bags.schema["qid"]})
    if (source.select("qid", "ik14").is_duplicated().any() or source.join(meta, on="qid", how="anti").height
            or source.filter(~pl.col("ik14").str.contains(r"^[A-Z]{14}$")).height):
        raise ValueError("sealed top-48 writer candidates contain duplicate or out-of-tape identities")
    novel = (source.rename({"ik14": "key"}).filter(pl.col("writer_canon").is_finite())
             .join(meta.select("qid", "blind_f1"), on="qid", validate="m:1")
             .filter(pl.col("formula") == pl.col("blind_f1"))
             .join(shelf.select("qid", "key"), on=["qid", "key"], how="anti")
             .sort("qid", "writer_canon", "key", descending=[False, True, False])
             .unique("qid", keep="first"))
    # Fixed writer-consistency check. If a guarded writer has no finite DB score,
    # the action abstains instead of interpreting absent evidence as a positive.
    max_parent = native.filter(pl.col("writer").is_finite()).group_by("qid").agg(parent_writer=pl.col("writer").max())
    action = (novel.join(max_parent, on="qid", validate="1:1")
              .filter(pl.col("writer_canon") > pl.col("parent_writer")).select("qid", issue_key="key"))
    return check.select("qid", "rank_cond", "cohort").join(action, on="qid", how="left", validate="1:1"), list(paths.values())


def fixed_replay(bags: pl.DataFrame, shelf: pl.DataFrame) -> tuple[dict[str, np.ndarray], pl.DataFrame]:
    """Exact single slot-5 issue RR, plus tight bounds when selected draws were never archived."""
    strict = bags.filter("guarded")
    base = strict["legacy_2q"].to_numpy()
    geometry = exact_geometry(shelf.join(strict.select("qid"), on="qid", how="semi"), strict).sort("qid")
    rank, cost = placements(geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
                            geometry["truth_level"].fill_null(0).to_numpy(), geometry["truth_width"].to_numpy(), base)
    rule = ACTIONS.index((SLOT,))
    issue = strict["issue_key"].is_not_null().to_numpy() & strict["admit"].to_numpy()
    correct = (strict["issue_key"] == strict["truth_key"]).fill_null(False).to_numpy() & issue
    damaging = base - cost[:, rule]
    positions = rank[:, rule, 0]
    outcome = np.where(issue, damaging, base)
    outcome[correct] = np.where(positions[correct] <= MAX_RANK, 1. / positions[correct], 0.)
    unseen = strict["cohort"].is_null().to_numpy() & strict["admit"].to_numpy()
    if (~strict["has_parent"].to_numpy() & unseen).any():
        raise ValueError("some unobserved archived writer actions can recover a parent absence")
    lower = np.where(unseen, damaging, outcome)
    upper = outcome.copy()  # unseen truth already in parent, so a new key can only cost RR
    return {"exact": outcome, "lower": lower, "upper": upper, "issue": issue, "correct": correct,
            "unseen": unseen}, strict


def wide_reference(data: Path, bags: pl.DataFrame) -> tuple[pl.DataFrame, list[Path]]:
    source = pinned(data / WIDE_REPORT, WIDE_SHA)
    report = read(source)
    qfile = signed(source.with_name("query.parquet"), report["outputs"]["query.parquet"])
    tape = pl.read_parquet(qfile, columns=["qid", "legacy_2q", "e2e_rrf_at16_guarded",
                                          "verifier_50_e2e_rrf_at16_guarded"]).sort("qid")
    if not tape.select("qid", "legacy_2q").equals(bags.filter("guarded").select("qid", "legacy_2q")):
        raise ValueError("archival 80+512 verifier actions changed canonical strict parent RR")
    return tape, [source, qfile]


def metrics(strict, priorities, replay, wide, masks):
    """Read exact routed gains and bounds without extrapolating the sampled present controls."""
    base = strict["legacy_2q"].to_numpy()
    pa = ~strict["has_parent"].to_numpy()
    reached = strict["rank_cond"].is_not_null().to_numpy() & (strict["rank_cond"].fill_null(513).to_numpy() <= DRAWS)
    top48 = reached & (strict["rank_cond"].fill_null(513).to_numpy() <= 48)
    admit = strict["admit"].to_numpy()
    fam = strict["family"].to_numpy()
    legacy_available = masks[(1375, "legacy_absence")]
    conditional_tape = {}
    summarize = {}
    for view, use in (("strict", np.ones(len(strict), bool)),
                      ("disjoint", ~strict["any_candidate_identity_donor"].to_numpy())):
        measured = {"parent": float(base[use].mean()), "queries": int(use.sum()), "parent_absent": int((use & pa).sum()),
                    "roc_auc": {arm: roc_auc_score(pa[use], v[use]) for arm, v in priorities.items()},
                    "average_precision": {arm: average_precision_score(pa[use], v[use]) for arm, v in priorities.items()}}
        for budget in BUDGETS:
            arms = {}
            base_route = masks[budget, "stage2_margin"]
            pairs_delta = np.where(base_route, replay["exact"] - base, 0.)
            for arm in ARMS:
                route = masks[budget, arm]
                selected = route & use
                selected_pa = selected & pa
                n = int(selected.sum())
                tp = int(selected_pa.sum())
                after = np.where(route, replay["exact"], base)
                lower, upper = (np.where(route, replay[k], base) for k in ("lower", "upper"))
                delta = after - base
                wide_ref = wide["e2e_rrf_at16_guarded" if budget == 550 else "verifier_50_e2e_rrf_at16_guarded"].to_numpy()
                have = masks[550, "legacy_absence"] if budget == 550 else legacy_available
                switched = np.where(route & have, wide_ref, base)
                contrast_lower = np.where(route & ~base_route, lower - base,
                                          np.where(base_route & ~route, base - replay["upper"], 0.))
                contrast_upper = np.where(route & ~base_route, upper - base,
                                          np.where(base_route & ~route, base - replay["lower"], 0.))
                arms[arm] = {
                    "requested": n, "guard_admitted": int((selected & admit).sum()),
                    "parent_absent": tp, "precision": tp / n, "recall": tp / int((use & pa).sum()),
                    "parent_absent_reached_512": int((selected_pa & reached).sum()),
                    "parent_absent_reached_48": int((selected_pa & top48).sum()),
                    "guard_admitted_parent_absent_reached_512": int((selected_pa & reached & admit).sum()),
                    "guard_admitted_parent_absent_reached_48": int((selected_pa & top48 & admit).sum()),
                    "new_truth_slot_one_ceiling": float(base[use].mean() + (selected_pa & top48 & admit).sum() / use.sum()),
                    "fixed_issue_queries": int((selected & replay["issue"]).sum()),
                    "fixed_issue_truths": int((selected & replay["correct"]).sum()),
                    "fixed_mrr_archive_fallback": float(after[use].mean()),
                    "fixed_mrr_partially_identified": [float(lower[use].mean()), float(upper[use].mean())],
                    "vs_stage2_archive_fallback": paired((delta - pairs_delta)[use], fam[use]),
                    "vs_stage2_partially_identified": [float(contrast_lower[use].mean()), float(contrast_upper[use].mean())],
                    "no_action_tape_selected_and_admitted": int((selected & replay["unseen"]).sum()),
                    "guard_admitted_reached_increment_vs_stage2": int(((route.astype(np.int8)-base_route.astype(np.int8))
                                                                        * use * pa * reached * admit).sum()),
                    "archived_legacy_verifier_overlap": int((selected & have).sum()),
                    "archived_legacy_verifier_overlap_mrr": float(switched[use].mean()),
                }
                conditional_tape[(budget, arm)] = after
            measured[str(budget)] = arms
        summarize[view] = measured
    return summarize, conditional_tape


def campaign(data: Path, out: Path) -> dict:
    with usage.Scope() as scope:
        bags, shelf, inputs = parent_scope(data)
        native, notes, source = native_scores(data, bags, shelf)
        mass, geometry = mass_support(data, native, bags)
        permit, guard = route_guard(data, bags)
        features = aggregates(native.select("qid", "ik14", "key", *FOUR)).join(mass, on="qid", validate="1:1")
        covariates = bags.select("qid").join(features, on="qid", how="left", validate="1:1", maintain_order="left")
        target = ~bags["has_parent"].to_numpy()
        strict = bags["guarded"].to_numpy()
        priority, audit = {}, {}
        for name, cols in (("physics_oof", FEATURES), ("physics_core_oof", CORE)):
            priority[name], audit[name] = family_oof(covariates.select(cols).to_numpy(), target,
                                                   bags["fold_family"].to_numpy(), strict)
        priority["stage2_margin"] = stage2_priority(shelf, bags)
        # The historical router skips non-finite probabilities before ranking.
        p_absent = bags["p_absent"].to_numpy()
        priority["legacy_absence"] = np.where(np.isfinite(p_absent), p_absent, -1.)
        qid = bags["qid"].to_numpy()
        routes = {(budget, name): route_order(priority[name], qid, budget) for budget in BUDGETS for name in ARMS}
        tape, paths = load_tape(data, bags, shelf, native)
        joined = (bags.join(permit, on="qid", validate="1:1")
                  .join(tape, on="qid", how="left", validate="1:1").sort("qid"))
        strict_2q = joined.filter("guarded")
        parent = expected_rr(strict_2q.drop("legacy_2q"), shelf.join(strict_2q.select("qid"), on="qid", how="semi"),
                             ("legacy_2q",)).sort("qid")
        if not np.array_equal(parent["legacy_2q"].to_numpy(), strict_2q["legacy_2q"].to_numpy()):
            raise ValueError("full Stage 2 +2q RR does not exactly replay the archived baseline")
        wide, refs = wide_reference(data, joined)
        baseline, use = fixed_replay(joined, shelf)
        routed = {k: v[strict] for k, v in routes.items()}
        scores = {k: v[strict] for k, v in priority.items()}
        result, _ = metrics(use, scores, baseline, wide, routed)
        out.mkdir(exist_ok=True, parents=True)
        per = (joined.select("qid", "guarded", "family", "fold_family", "has_parent", "any_candidate_identity_donor",
                             "admit", "cohort", "rank_cond", "issue_key")
               .join(covariates, on="qid", validate="1:1", maintain_order="left")
               .with_columns(*(pl.Series(name, score) for name, score in priority.items()),
                             *(pl.Series(f"{name}_{cut}", mask) for (cut, name), mask in routes.items())))
        tapefile = out / "routes.parquet"
        per.write_parquet(tapefile)
        proof = receipt.receipt({"signed_sources": list(dict.fromkeys([*inputs, *source, *geometry, *guard, *paths, *refs])),
                                 "code": [Path(__file__), Path(__file__).with_name("route_inputs.py")]}, {
            "population": "2750 immutable requests, 2736 strict, 1713 disjoint",
            "budgets": BUDGETS, "matched_draws_per_request": DRAWS, "fixed_issue_slot": SLOT,
            "features": FEATURES, "ridge": RIDGE,
            "formula_policy": "frozen blind_top1 512-draw top-48 candidate tape",
            "support": notes, "fold_models": audit, "results": result,
            "coverage": covariates.select(pl.all().is_not_null().sum()).row(0, named=True),
        })
        proof["outputs"] = {tapefile.name: receipt.file_digest(tapefile)}
    proof["usage"] = scope.report()
    receipt.write(out / "report.json", proof)
    return proof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=ROUTE_ROOT)
    args = ap.parse_args()
    print(json.dumps(campaign(args.data.resolve(), args.out)["config"]["results"]), flush=True)


if __name__ == "__main__":
    main()
