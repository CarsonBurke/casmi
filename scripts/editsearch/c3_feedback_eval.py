"""Seal label-free C3 feedback issuance, then evaluate it on the signed queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.__main__ import paired_intervals
from casmi.metric import MAX_RANK, expected_rr, key_counts
from scripts.editsearch.c3_evolve_inputs import _verified_output
from scripts.editsearch.c3_inputs import SIZES

BAG = ["panel", "qid"]
DRAW = [*BAG, "mkey", "smiles"]
CANDIDATE = [*DRAW, "formula", "ik14"]
LANES = ("round1", "empty", "writer", "verifier")
POOLS = ("z_np", "z_other")
HEADS = ("spectral", "explained")
CONTRASTS = (("empty", "round1"), ("writer", "empty"), ("verifier", "empty"), ("verifier", "writer"))
FORBIDDEN = {"is_true", "truth", "truth_key", "truth_smiles", "true", "ground_truth", "is_target"}
FORMAT = "c3-feedback-eval-v1"
TIE = {"mrr25": "expected at cutoff", "reach25": "expected at cutoff", "issued25": "stable metric-key order"}


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _signed(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed C3 feedback input changed: {path}")
    return path


def _label_free(path: Path, columns: list[str]) -> pl.DataFrame:
    schema = pl.scan_parquet(path).collect_schema()
    if FORBIDDEN & set(schema):
        raise ValueError(f"label in a feedback staging input: {path}")
    if not schema["qid"].is_integer():
        raise ValueError(f"feedback query ordinals must be integers: {path}")
    return pl.read_parquet(path, columns=columns).cast({"qid": pl.Int64})


def _drawn() -> pl.Expr:
    return pl.all_horizontal(
        pl.col("mkey").str.contains(r"^[A-Z]{14}$"),
        pl.col("smiles").str.len_chars() > 0,
        pl.col("formula").str.len_chars() > 0,
        pl.col("ik14").str.len_chars() > 0,
    ).fill_null(False)


def _panels(inputs: Path, pools: tuple[str, ...]) -> tuple[pl.DataFrame, Path, dict]:
    root = inputs.resolve()
    seal = root / "panels.json"
    manifest = _json(root / "manifest.json")
    if manifest["inputs"].get(str(seal)) != receipt.file_digest(seal):
        raise ValueError("the C3 seal does not bind the signed panel receipt")
    metadata = _json(seal)
    queries_path = _verified_output(root, metadata, "queries.parquet")
    queries = _label_free(queries_path, [*BAG, "pool", "formula", "stratum"])
    queries = queries.filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(pools)).sort(BAG)
    # The clean-z roster has no strata. Treat a wholly unstratified pool as one
    # bootstrap group while still rejecting a partially annotated stratum column.
    queries = queries.with_columns(pl.when(pl.col("stratum").is_null().all().over("pool")).then(0)
                                   .otherwise(pl.col("stratum")).alias("stratum"))
    if (dict(queries.group_by("pool").len().iter_rows()) != {pool: SIZES[pool] for pool in pools}
            or queries.select(BAG).is_duplicated().any() or any(queries.null_count().row(0))):
        raise ValueError("the selected signed C3 query denominator changed")
    return queries, queries_path, metadata


def validate_attempts(queries: pl.DataFrame, attempts: pl.DataFrame, budgets: dict[str, int],
                      inactive: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Verify actual decoder emissions, including failures, on each frozen physical query."""
    lane = [*BAG, "lane"]
    if (not attempts.schema["draw"].is_integer()
            or any(attempts.select(*lane, "draw").null_count().row(0))
            or attempts.select(*lane, "draw").is_duplicated().any()
            or not attempts["lane"].is_in(list(budgets)).all()
            or attempts.join(queries.select(BAG), on=BAG, how="anti").height):
        raise ValueError("feedback draws need unique integer ordinals on the signed lanes and queries")
    if (inactive.select(BAG).is_duplicated().any() or any(inactive.null_count().row(0))
            or (inactive["reason"].str.len_chars() == 0).any()
            or inactive.join(queries.select(BAG), on=BAG, how="anti").height):
        raise ValueError("inactive queries need one explicit signed reason")
    full = queries.select(BAG).join(pl.DataFrame({"lane": list(budgets), "expected": list(budgets.values())}), how="cross")
    full = full.join(inactive, on=BAG, how="left", validate="m:1").with_columns(
        pl.when(pl.col("reason").is_null()).then(pl.col("expected")).otherwise(0).alias("expected"))
    observed = attempts.group_by(lane).agg(n_draws=pl.len(), minimum=pl.col("draw").min(), maximum=pl.col("draw").max())
    actual = full.join(observed, on=lane, how="left", validate="1:1").with_columns(pl.col("n_draws").fill_null(0))
    if actual.filter((pl.col("n_draws") != pl.col("expected")) | (
        (pl.col("n_draws") > 0) & ((pl.col("minimum") != 0) | (pl.col("maximum") != pl.col("n_draws") - 1))
    )).height:
        raise ValueError("feedback raw draws differ from the matched per-query budgets or ordinals")
    valid = attempts.filter(_drawn())
    wrong_formula = valid.join(queries.select(*BAG, "formula"), on=BAG, validate="m:1", suffix="_query")
    if wrong_formula.filter(pl.col("formula") != pl.col("formula_query")).height:
        raise ValueError("a feedback drawing violates its fixed query formula")
    counts = valid.group_by(lane).agg(n_valid=pl.len(), n_unique=pl.col("mkey").n_unique(),
                                       n_drawings=pl.struct("mkey", "smiles").n_unique())
    actual = (actual.select(*lane, "n_draws", "reason").join(counts, on=lane, how="left", validate="1:1")
              .with_columns(pl.col("n_valid", "n_unique", "n_drawings").fill_null(0)))
    return valid, actual


def frozen_scores(drawings: pl.DataFrame, candidates: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Bind one independent score per exact drawing and normalize on the common union once."""
    exact = drawings.select(CANDIDATE).unique()
    if (candidates.select(DRAW).is_duplicated().any() or candidates.select(*BAG, "ik14").is_duplicated().any()
            or any(candidates.null_count().row(0))
            or len(candidates) != len(exact) or candidates.join(exact, on=CANDIDATE, how="anti").height):
        raise ValueError("common scoring candidates must be exactly the distinct drawn structures")
    if (scores.select(DRAW).is_duplicated().any() or any(scores.select(DRAW).null_count().row(0))
            or scores.join(candidates.select(DRAW), on=DRAW, how="anti").height):
        raise ValueError("common scores must bind exact drawing identities without additions or duplicates")
    joined = candidates.join(scores, on=DRAW, how="left", validate="1:1").with_columns(
        pl.when(pl.col(head).is_finite()).then(pl.col(head).cast(pl.Float64)).alias(head) for head in HEADS)
    percentile = [(pl.col(head).rank(method="average").over(BAG) - .5) / pl.col(head).count().over(BAG)
                  for head in HEADS]
    return joined.with_columns(score=pl.when(pl.any_horizontal(pl.col(*HEADS).is_not_null())).then(
        .75 * percentile[0].fill_null(.5) + .25 * percentile[1].fill_null(.5)))


def parent_controls(queries: pl.DataFrame, draws: pl.DataFrame, parents: pl.DataFrame | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    lane = [*BAG, "lane"]
    scopes = queries.select(BAG)
    if parents is None:
        return scopes.with_columns(matched_parent=pl.lit(None, pl.Boolean), parent_changed=pl.lit(None, pl.Boolean)), pl.DataFrame()
    if (parents.select(lane).is_duplicated().any() or any(parents.select(*DRAW, "lane").null_count().row(0))
            or not parents["lane"].is_in(["writer", "verifier"]).all()
            or parents.join(draws.filter(lane="round1").select(DRAW).unique(), on=DRAW, how="anti").height):
        raise ValueError("feedback scaffolds must be exact observed round-one draws")
    writer = parents.filter(lane="writer").drop("lane")
    verifier = parents.filter(lane="verifier").drop("lane")
    other = writer.join(verifier, on=BAG, how="inner", suffix="_verifier", validate="1:1")
    if len(other) != len(writer) or len(other) != len(verifier):
        raise ValueError("writer and verifier parent availability differs")
    condition = other.select(*BAG, matched_parent=pl.lit(True), parent_changed=(
        (pl.col("mkey") != pl.col("mkey_verifier")) | (pl.col("smiles") != pl.col("smiles_verifier"))))
    if "n_measured" in parents.columns:
        if other.filter(pl.col("n_measured").is_null() | (pl.col("n_measured") < 0) | (
            pl.col("n_measured") != pl.col("n_measured_verifier")
        ).fill_null(True)).height:
            raise ValueError("matched feedback context has different measured-donor counts")
        condition = condition.with_columns(other["n_measured"])
    emitted = (draws.join(parents.select(*lane, "mkey", parent="smiles"), on=[*lane, "mkey"], how="inner", validate="m:1")
               .group_by(lane).agg(parent_reemissions=pl.len(),
                                  parent_drawing_reemissions=(pl.col("smiles") == pl.col("parent")).sum()))
    scopes = scopes.join(condition, on=BAG, how="left", validate="1:1").with_columns(
        pl.col("matched_parent", "parent_changed").fill_null(False))
    return scopes, emitted


def stage(inputs: Path, draws: Path, common: Path, out: Path) -> dict:
    draws_path, score_path = draws / "draws.json", common / "scores.json"
    draw_meta, score_meta = _json(draws_path), _json(score_path)
    config = draw_meta["config"]
    pools = tuple(config.get("pools", ("z_np",)))
    if pools not in (("z_np",), POOLS):
        raise ValueError("feedback scope must contain full z_np with optional full z_other")
    queries, query_path, _ = _panels(inputs, pools)
    authority = {"queries": receipt.file_digest(query_path), "c3": receipt.file_digest(inputs / "manifest.json")}
    draw_digest = receipt.file_digest(draws_path)
    if any(draw_meta["inputs"].get(k) != v for k, v in authority.items()) or score_meta["inputs"]["draws"] != draw_digest:
        raise ValueError("draw and common score receipts do not bind the signed query or attempt ledger")
    if score_meta.get("config", {}).get("independent") is not True:
        raise ValueError("common issuance needs a declared independent scorer")
    first, second = (config[k] for k in ("round1_draws", "round2_draws"))
    if any(type(n) is not int or n <= 0 for n in (first, second)):
        raise ValueError("registered round budgets must be positive integers")
    budgets = dict(zip(LANES, (first, second, second, second), strict=True))
    draw_outputs = draw_meta["outputs"]
    attempts = _label_free(_signed(draws / "attempts.parquet", draw_outputs["attempts.parquet"]), [
        *CANDIDATE, "lane", "draw"])
    if "inactive.parquet" in draw_outputs:
        inactive = _label_free(_signed(draws / "inactive.parquet", draw_outputs["inactive.parquet"]), [*BAG, "reason"])
    else:
        inactive = queries.select(*BAG, reason=pl.lit(None, pl.String)).head(0)
    valid, counts = validate_attempts(queries, attempts, budgets, inactive)
    scores_out = score_meta["outputs"]
    if draw_outputs["candidates.parquet"] != scores_out["candidates.parquet"]:
        raise ValueError("independent scoring used a different signed candidate drawing file")
    candidates = _label_free(_signed(common / "candidates.parquet", scores_out["candidates.parquet"]), CANDIDATE)
    scores = _label_free(_signed(common / "scores.parquet", scores_out["scores.parquet"]), [*DRAW, *HEADS])
    ranked = frozen_scores(valid, candidates, scores)
    members = valid.select(*DRAW, "lane").unique().join(ranked.select(*DRAW, *HEADS, "score"), on=DRAW,
                                                       how="left", validate="m:1").sort(*BAG, "lane", "mkey", "smiles")
    parents = None
    if "parents.parquet" in draw_outputs:
        path = _signed(draws / "parents.parquet", draw_outputs["parents.parquet"])
        cols = [*DRAW, "lane"]
        if "n_measured" in pl.scan_parquet(path).collect_schema():
            cols.append("n_measured")
        parents = _label_free(path, cols)
    scopes, emitted = parent_controls(queries, valid, parents)
    if parents is not None:
        counts = counts.join(emitted, on=[*BAG, "lane"], how="left", validate="1:1").with_columns(
            pl.col("parent_reemissions", "parent_drawing_reemissions").fill_null(0))
    files = {"members.parquet": members, "draw_counts.parquet": counts.sort(*BAG, "lane"), "conditions.parquet": scopes}
    output = {}
    for name, table in files.items():
        path = out / name
        table.write_parquet(path)
        output[name] = receipt.file_digest(path)
    return {"format": FORMAT, "inputs": authority | {"panels": receipt.file_digest(inputs / "panels.json"),
                                         "draws": draw_digest, "scores": receipt.file_digest(score_path)},
            "outputs": output, "config": {"pools": pools, "budgets": budgets, "score_rule": {
                "heads": dict(zip(HEADS, (.75, .25), strict=True)), "reference": "exact common drawing union",
                "percentile": "(average rank - 0.5) / finite count", "missing_one_head": .5}},
            "counts": {"queries": len(queries), "inactive": len(inactive), "draws": len(attempts),
                       "valid_draws": len(valid), "distinct_drawings": len(ranked),
                       "finite_spectral": ranked["spectral"].is_not_null().sum(),
                       "finite_explained": ranked["explained"].is_not_null().sum(),
                       "scored_drawings": ranked["score"].is_not_null().sum()}}


def _rank_metrics(keys: pl.DataFrame, truth: np.ndarray, starts: np.ndarray, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = keys[column].to_numpy()
    finite = np.isfinite(values)
    score, better, tied, _ = key_counts(starts, truth, np.where(finite, values, -np.inf), counted=finite)
    scored_truth = np.isfinite(score)
    rr = np.where(scored_truth, expected_rr(better, tied), 0.)
    reach = np.where(scored_truth, np.clip(MAX_RANK - better, 0, tied + 1) / (tied + 1), 0.)
    return rr, reach, scored_truth


def rank_arm(queries: pl.DataFrame, members: pl.DataFrame, arm: str, *, continuation: bool = True) -> pl.DataFrame:
    """Rank the original round one plus one continuation, keeping all held queries."""
    legal = ["round1", arm] if continuation and arm != "round1" else [arm]
    rows = (members.filter(pl.col("lane").is_in(legal)).group_by(*BAG, "mkey")
            .agg(pl.col("score", "spectral").max())
            .join(queries.select(*BAG, "truth_key"), on=BAG, validate="m:1")
            .sort([*BAG, "score", "mkey"], descending=[False, False, True, False], nulls_last=True))
    if not len(rows):
        return queries.select(BAG).with_columns(
            arm=pl.lit(arm), raw_support=pl.lit(False), scored_truth=pl.lit(False), mrr25=pl.lit(0.),
            reach25=pl.lit(0.), rank_issued=pl.lit(None, pl.Int64), issued25=pl.lit(False),
            spectral_mrr25=pl.lit(0.), n_candidates=pl.lit(0, pl.Int64), n_scored=pl.lit(0, pl.Int64))
    panel, qid = (rows[c].to_numpy() for c in BAG)
    starts = np.flatnonzero(np.r_[True, (panel[1:] != panel[:-1]) | (qid[1:] != qid[:-1])])
    sizes = np.diff(np.r_[starts, len(rows)])
    truth = (rows["mkey"] == rows["truth_key"]).to_numpy()
    rr, reach, scored_truth = _rank_metrics(rows, truth, starts, "score")
    spectral_rr, _, _ = _rank_metrics(rows, truth, starts, "spectral")
    finite = np.isfinite(rows["score"].to_numpy())
    ranks = np.arange(1, len(rows) + 1) - np.repeat(starts, sizes)
    none = np.iinfo(np.int64).max
    stable = np.minimum.reduceat(np.where(truth & finite, ranks, none), starts)
    per = rows[starts].select(BAG).with_columns(
        raw_support=pl.Series(np.logical_or.reduceat(truth, starts)), scored_truth=pl.Series(scored_truth),
        mrr25=pl.Series(rr), reach25=pl.Series(reach), rank_issued=pl.Series(stable).replace(none, None),
        issued25=pl.Series(stable <= MAX_RANK), spectral_mrr25=pl.Series(spectral_rr), n_candidates=pl.Series(sizes),
        n_scored=pl.Series(np.add.reduceat(finite.astype(np.int64), starts)))
    return (queries.select(BAG).join(per, on=BAG, how="left", validate="1:1").with_columns(
        pl.lit(arm).alias("arm"), pl.col("raw_support", "scored_truth", "issued25").fill_null(False),
        pl.col("mrr25", "reach25", "spectral_mrr25", "n_candidates", "n_scored").fill_null(0)))


def summarize(ranks: pl.DataFrame, draws: int) -> dict:
    single = (ranks.group_by("pool", "arm").agg(
        *([pl.col("parent_reemissions", "parent_drawing_reemissions").sum()]
          if "parent_reemissions" in ranks.columns else []),
        queries=pl.len(), raw_support=pl.col("raw_support").sum(), raw_support_rate=pl.col("raw_support").mean(),
        scored_truths=pl.col("scored_truth").sum(), mrr25=pl.col("mrr25").mean(), reach25=pl.col("reach25").mean(),
        issued25=pl.col("issued25").mean(), spectral_mrr25=pl.col("spectral_mrr25").mean(),
        reach25_given_support=pl.col("reach25").filter(pl.col("raw_support")).mean(),
        mrr25_given_support=pl.col("mrr25").filter(pl.col("raw_support")).mean(),
        queries_unscored=(pl.col("n_scored") == 0).sum(), queries_without_draws=(pl.col("total_draws") == 0).sum(),
        attempted_draws=pl.col("n_draws").sum(), valid_draws=pl.col("n_valid").sum(),
        unique_drawn_keys=pl.col("n_unique").sum(), unique_drawings=pl.col("n_drawings").sum(),
        new_truths_beyond_round1=(pl.col("raw_support") & ~pl.col("round1_support")).sum(),
        keys_beyond_round1=pl.col("new_keys_beyond_round1").sum(),
        mean_unique_issued_keys=pl.col("n_candidates").mean(),
    ).sort("pool", "arm").to_dicts())
    outcomes = ["mrr25", "reach25", "raw_support", "issued25"]
    reports = []
    for treatment, reference in CONTRASTS:
        anchor = ranks.filter(arm=reference).select(*BAG, *(pl.col(k).alias("ref_" + k) for k in outcomes))
        pair = ranks.filter(arm=treatment).join(anchor, on=BAG, validate="1:1").sort(BAG)
        for (pool,), part in pair.group_by("pool", maintain_order=True):
            miss = ~pl.col("round1_support")
            scopes = [("all", part), ("round1_misses", part.filter(miss))]
            if part["matched_parent"].is_not_null().any():
                scopes += [("matched_parent_round1_misses", part.filter(miss & pl.col("matched_parent"))),
                           ("changed_parent_round1_misses", part.filter(miss & pl.col("parent_changed")))]
            if "n_measured" in part.columns:
                scopes.append(("donor_free_matched_parent_round1_misses", part.filter(
                    miss & pl.col("matched_parent") & (pl.col("n_measured") == 0))))
            for scope, group in scopes:
                line = {"pool": pool, "treatment": treatment, "reference": reference, "scope": scope, "queries": len(group)}
                if group.is_empty():
                    reports.append(line)
                    continue
                delta = group.select((pl.col(name).cast(pl.Float64) - pl.col("ref_" + name).cast(pl.Float64)).alias(name)
                                     for name in outcomes).to_numpy()
                ci = paired_intervals(delta, group["stratum"].to_numpy(), draws)
                line["delta"] = dict(zip(outcomes, delta.mean(axis=0).tolist(), strict=True))
                line["ci95"] = dict(zip(outcomes, ci.tolist(), strict=True))
                for name, field in (("support", "raw_support"), ("issued25", "issued25")):
                    new, old = group[field], group["ref_" + field]
                    gains, losses = int((new & ~old).sum()), int((~new & old).sum())
                    line.update({f"{name}_rescues": gains, f"{name}_losses": losses, f"{name}_net_new": gains - losses})
                reports.append(line)
    return {"arms": single, "contrasts": reports}


def evaluate(inputs: Path, staged: Path, out: Path, z_other: bool, bootstrap: int) -> dict:
    seal = staged / "stage.json"
    ready = _json(seal)
    pools = POOLS if z_other else ("z_np",)
    if ready["format"] != FORMAT or not set(pools).issubset(ready["config"]["pools"]):
        raise ValueError("the stage did not seal the requested complete C3 pools")
    queries, query_path, panels = _panels(inputs, pools)
    authority = {"queries": query_path, "panels": inputs / "panels.json", "c3": inputs / "manifest.json"}
    if any(ready["inputs"].get(k) != receipt.file_digest(p) for k, p in authority.items()):
        raise ValueError("the label-free stage belongs to another C3 query manifest")
    files = {name: _signed(staged / name, ready["outputs"][name]) for name in (
        "members.parquet", "draw_counts.parquet", "conditions.parquet")}

    # All candidate membership, score normalization and resource checks precede opening labels.
    truth_path = _verified_output(inputs.resolve(), panels, "truths.parquet")
    truth = (pl.read_parquet(truth_path).select(*BAG, "pool", "formula", truth_key="mkey")
             .filter(pl.col("pool").is_in(pools)).sort(BAG))
    if not truth.select(*BAG, "pool", "formula").equals(queries.select(*BAG, "pool", "formula")) or not (
        truth["truth_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
    ):
        raise ValueError("held metric-key truth labels do not match the complete signed query denominator")
    queries = queries.join(truth.select(*BAG, "truth_key"), on=BAG, validate="1:1")
    qids = queries.select(BAG)
    members, counts, scopes = (pl.read_parquet(p).join(qids, on=BAG, how="semi") for p in files.values())
    ranks = pl.concat([rank_arm(queries, members, arm) for arm in LANES])
    counts = counts.rename({"lane": "arm"})
    first = ranks.filter(arm="round1").select(*BAG, round1_support="raw_support", round1_candidates="n_candidates")
    ranks = (ranks.join(queries.select(*BAG, "pool", "stratum"), on=BAG, validate="m:1")
             .join(counts, on=[*BAG, "arm"], validate="1:1")
             .join(first, on=BAG, validate="m:1").join(scopes, on=BAG, validate="m:1")
             .with_columns(new_keys_beyond_round1=pl.col("n_candidates") - pl.col("round1_candidates"),
                           total_draws=pl.col("n_draws") + pl.when(pl.col("arm") != "round1").then(
                 pl.col("n_draws").filter(pl.col("arm") == "round1").first().over(BAG)).otherwise(0))
             .sort(*BAG, "arm"))
    if len(ranks) != len(queries) * len(LANES):
        raise ValueError("feedback ranking dropped a signed query or arm")
    if ranks.filter(pl.col("round1_support") & ~pl.col("raw_support")).height:
        raise ValueError("a continuation lost raw round-one support")
    path = out / "per_query.parquet"
    ranks.write_parquet(path)
    return {"format": FORMAT, "inputs": {"stage": receipt.file_digest(seal), "truths": receipt.file_digest(truth_path)},
            "outputs": {path.name: receipt.file_digest(path)}, "config": {"pools": pools, "cutoff": MAX_RANK,
                       "tie_policy": TIE, "bootstrap_draws": bootstrap, "bootstrap_unit": "query within stratum",
                       "missing_pool_strata": "one stratum for a wholly unstratified pool"},
            "staged_counts": ready["counts"], **summarize(ranks, bootstrap)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("stage", help="validate raw matched draws and freeze a common independent score")
    prep.add_argument("--draws", type=Path, required=True)
    prep.add_argument("--common", type=Path, required=True)
    read = commands.add_parser("read", help="join held truth keys and score the sealed arms")
    read.add_argument("--stage", type=Path, required=True)
    read.add_argument("--z-other", action="store_true")
    read.add_argument("--bootstrap", type=int, default=2000)
    for command in (prep, read):
        command.add_argument("--inputs", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "read" and args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".c3-feedback-") as tmp:
        target = Path(tmp) / "product"
        target.mkdir()
        with usage.Scope() as scope:
            if args.command == "stage":
                report = stage(args.inputs, args.draws, args.common, target)
            else:
                report = evaluate(args.inputs, args.stage, target, args.z_other, args.bootstrap)
        name = "stage.json" if args.command == "stage" else "read.json"
        receipt.write(target / name, report | {"usage": scope.report(), "source": receipt.source_digests()})
        target.rename(args.out)
    print(json.dumps(report["counts"] if args.command == "stage" else report["arms"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
