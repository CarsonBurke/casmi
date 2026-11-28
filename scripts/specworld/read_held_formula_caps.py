"""Measure Top3 catalogue recall and source order on exact held slate prefixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from scripts.frag_physics.roster import Inputs
from scripts.specworld.build_union_reduced_held import NOMINATION_SHA, PARTS
from scripts.specworld.held_formula_top3 import POLICY, RESERVE, ROOT, SLATE_FORMAT
from scripts.specworld.pack_union_ranker import SELECTION_FORMAT, SELECTION_OWNERS, SELECTION_SHA
from scripts.specworld.substructure_nominate_w1 import CHEMISTRY, CHEMISTRY_SHA

TRUTH_FORMAT = "casmi.specworld.formula-picker-truth-panels.v1"
TRUTH_SHA256 = "24e82f08542defe36c87f8f55d5087ef4a0c2ebf400d93026c217f36d744bbfd"
CAPS = (16, 32, 64, 96, 128, 256, 512)
FIXED_CONTROLS = {
    "h1-k128": ("h1", "e70079512cb355a829659e98c45f9d05ddcb1f364f914c750f611b7d2598532e"),
    "w1": ("w1-disj", "419104a81119219653ce8d03bfda80857fced0a6ddb93dc16c9ecac689eabcbf"),
    "np500-k128": (None, "4d5fa682bb4a90e82669b764e497fefdaa8394badc6645dc5a5a7745af0ceacd"),
}


def _caps(queries: pl.DataFrame, rows: pl.DataFrame, limit: int) -> pl.DataFrame:
    if (rows.filter(~pl.col("source_rank").is_between(1, limit)).height
            or rows.group_by("qid").agg(pl.col("source_rank").max().alias("last"), pl.len())
            .filter(pl.col("last") != pl.col("len")).height):
        raise ValueError("issued source ranks must be contiguous and satisfy the registered cap")
    # One full-key join suffices: a prefix either preserves the truth's initial rank or misses it.
    full = query_outcomes(queries, rows, rank_column="source_rank")
    hits = rows.join(queries.select("qid", pl.col("truth_key").alias("metric_key")),
                     on=["qid", "metric_key"], how="semi").select("qid", "source_rank")
    terms = queries.select("qid", "cls", "pool").join(full.select("qid", "rr"), on="qid", validate="1:1").join(
        hits, on="qid", how="left", validate="1:1",
    )
    results = []
    for cap in sorted({limit, *(k for k in CAPS if k <= limit)}):
        fixed = terms.with_columns(
            reached=pl.col("source_rank").le(cap).fill_null(False),
            rr=pl.when(pl.col("source_rank") <= cap).then(pl.col("rr")).otherwise(0.),
        )
        stats = (pl.len().alias("queries"), pl.col("reached").sum(), pl.col("rr").mean().alias("mrr25"))
        cells = fixed.group_by("cls", "pool").agg(*stats)
        whole = fixed.select(pl.lit("all").alias("cls"), pl.lit("all").alias("pool"), *stats)
        result = pl.concat([whole, cells])
        results.append(result.with_columns(cap=pl.lit(cap), recall=pl.col("reached") / pl.col("queries")))
    return pl.concat(results).sort("cap", "cls", "pool")


def _fixed_hedge_report(data: Path, panel: str, queries: pl.DataFrame, candidates: pl.DataFrame,
                        limit: int, *, ordinal: pl.DataFrame | None = None) -> dict:
    """Pair the new formula hedge with the old raw picker and first-legacy-formula V7."""
    if panel not in FIXED_CONTROLS:
        raise ValueError("fixed V7 hedge controls exist on W1 disjoint, H1 and NP500")
    cohort, stock_sha = FIXED_CONTROLS[panel]
    inputs = Inputs()
    stock = data / ROOT / "matched-formula-stack/held" / panel / "slate"
    stock_seal = json.loads(inputs.bind(stock / "manifest.json", stock_sha).read_text())
    if (stock_seal["panel"] != panel or stock_seal["policy"] != POLICY
            or stock_seal["queries"] != len(queries) or stock_seal["limit"] < limit):
        raise ValueError("the fixed V7 controls must cover the signed roster and cap")
    cols = ("qid", "metric_key", "source_rank")
    tables = {"old_picker_top3": inputs.bind(stock / "slate.parquet", stock_seal["outputs"]["slate.parquet"])}
    if cohort is not None:
        legacy = data / ROOT / PARTS[cohort][1] / "score"
        legacy_seal = json.loads(inputs.bind(legacy / "nomination.json", NOMINATION_SHA[cohort]).read_text())
        if legacy_seal["queries"] != len(queries) or legacy_seal["limit"] < limit:
            raise ValueError("legacy V7 control must cover the signed roster and cap")
        tables["legacy_first_formula"] = inputs.bind(legacy / "nominations.parquet", legacy_seal["nominations"])
    controls = {name: pl.scan_parquet(path).select(cols).filter(pl.col("source_rank") <= limit).collect()
                for name, path in tables.items()}
    if ordinal is not None:
        controls["posterior_ordinal"] = ordinal
    weighted = cohort == "w1-disj"
    weights = pl.read_parquet(inputs.bind(data / CHEMISTRY.relative_to("data"), CHEMISTRY_SHA)) if weighted else None
    report = paired_report(queries, candidates, controls, chemistry_weights=weights, board_class_mix=weighted,
                           cohort=cohort, rank_columns=dict.fromkeys(("candidate", *controls), "source_rank"))
    return {"cap": limit, "inputs": inputs.digests, "report": report}


def _calibrated_slates(plan: dict) -> tuple[dict[str, pl.DataFrame], dict]:
    from scripts.specworld.held_formula_top3 import PREP_FORMAT
    from scripts.specworld.substructure_multiformula import V7_LISTWISE_TEMPERATURE, allocate_scores

    inputs = Inputs()
    references = {}
    for name in ("prep.json", "nomination.json"):
        matches = [(Path(path), sha) for path, sha in plan["inputs"].items() if Path(path).name == name]
        if len(matches) != 1:
            raise ValueError(f"held ordinal receipt must bind exactly one {name}")
        path, stamp = matches[0]
        references[name] = inputs.bind(check_unsealed(path), stamp)
    prep, nom = (json.loads(references[name].read_text()) for name in references)
    limit = plan["limit"]
    if (plan.get("formula_limit") != 5 or prep.get("format") != PREP_FORMAT
            or prep["panel"] != plan["panel"] or prep["formula_limit"] != 5
            or prep["global_limit"] != limit or nom["limit"] != limit
            or prep["formula_lanes"] != nom["queries"]
            or nom["inputs"].get(str(references["prep.json"])) != plan["inputs"][str(references["prep.json"])]):
        raise ValueError("calibrated replay requires the exact held five-lane nomination")
    prepared = references["prep.json"].parent
    lanes = pl.read_parquet(inputs.bind(prepared / "queries.parquet", prep["outputs"]["queries.parquet"]))
    mask = pl.read_parquet(inputs.bind(prepared / "catalogue-exclusions.parquet",
                                       prep["outputs"]["catalogue-exclusions.parquet"]))
    offers = pl.read_parquet(inputs.bind(references["nomination.json"].parent / "nominations.parquet",
                                         nom["nominations"]))
    if (len(offers) != nom["offers"] or len(lanes) != prep["formula_lanes"]
            or offers.join(mask, on=["panel", "qid", "bag_id", "metric_key"], how="semi").height):
        raise ValueError("calibrated nomination changed the signed rows or included a masked exact key")
    return allocate_scores(lanes, offers, limit=limit), {
        "inputs": inputs.digests, "temperature": V7_LISTWISE_TEMPERATURE, "per_lane_depth": limit,
    }


def read(slate_root: Path, truth: Path, out: Path, *, compare_controls: bool = False,
         calibrated: bool = False, data: Path = Path("data")) -> dict:
    with usage.Scope() as scope:
        slate_root, truth, out = map(check_unsealed, (slate_root, truth, out))
        manifest = check_unsealed(slate_root / "manifest.json")
        plan = json.loads(manifest.read_text())
        labels = json.loads(truth.read_text())
        cohort = plan["panel"]
        reserve = cohort == RESERVE
        label_file = "keys.parquet" if reserve else "queries.parquet"
        files = {
            "truth": check_unsealed(truth.parent / label_file),
            "queries": check_unsealed(slate_root / "queries.parquet"),
            "slate": check_unsealed(slate_root / "slate.parquet"),
        }
        stamps = {name: receipt.file_digest(path) for name, path in files.items()}
        truth_ok = (labels["format"] == SELECTION_FORMAT and labels["counts"]["owners"] == SELECTION_OWNERS
                    and labels["inputs"]["selection_manifest"]["sha256"] == SELECTION_SHA) if reserve else (
                        labels["format"] == TRUTH_FORMAT and stamps["truth"]["sha256"] == TRUTH_SHA256)
        if (plan["format"] != SLATE_FORMAT or plan["policy"] != POLICY or not truth_ok
                or stamps["truth"] != labels["outputs"][label_file]
                or any(stamps[name] != plan["outputs"][f"{name}.parquet"] for name in ("slate", "queries"))):
            raise ValueError("held slate or truth roles differ from their verified inputs")
        queries = pl.read_parquet(files["truth"]).sort("qid")
        if reserve:
            keys = ["qid"]
            queries = queries.rename({"metric_key": "truth_key"}).with_columns(cls=pl.lit("reserve"),
                                                                                  pool=pl.lit("reserve"))
        else:
            keys = ["qid", "bag_id"]
            queries = queries.filter(pl.col("panel") == cohort)
        physical = pl.read_parquet(files["queries"], columns=keys).sort("qid")
        candidates = pl.read_parquet(files["slate"], columns=["qid", "metric_key", "source_rank"])
        if (not queries.select(keys).equals(physical)
                or (len(queries), len(candidates)) != (plan["queries"], plan["rows"])):
            raise ValueError("held cap read changed the signed owner or candidate denominator")
        result = {
            "panel": cohort, "scope": "catalogue proposal and fixed source order", "inputs": stamps,
            "slate_manifest": receipt.file_digest(manifest), "truth_manifest": receipt.file_digest(truth),
            "prefixes": _caps(queries, candidates, plan["limit"]).to_dicts(),
        }
        if compare_controls:
            result["paired"] = _fixed_hedge_report(check_unsealed(data), cohort, queries, candidates, plan["limit"])
        if calibrated:
            slates, provenance = _calibrated_slates(plan)
            result["calibrated"] = provenance | {"arms": {
                name: _fixed_hedge_report(check_unsealed(data), cohort, queries, rows, plan["limit"], ordinal=candidates)
                for name, rows in slates.items()
            }}
        result["usage"] = scope.report()
        receipt.write(out, result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("slate-root", "truth", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--compare-controls", action="store_true")
    parser.add_argument("--calibrated", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data"))
    print(json.dumps(read(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
