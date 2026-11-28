"""Read paired incumbent-plus all-W1 predictors on exact external shelves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS
from casmi.stage2_v5.serve import Stage2V5Ranker
from casmi.stage2_v5.union_features import FEATURE_VERSION
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.fit_union_incumbent_plus import ARCHIVE, ARCHIVE_SHA, EXPORT_FORMAT, RECIPE
from scripts.specworld.read_union_incumbent import DRAW, KEY, ROOT, _artifact, _read

SHELF_FORMAT = "casmi-union-incumbent-transfer-v1"
PANEL_COUNTS = {"h1-k128": (154, 19_703), "np500-table": (500, 24_787)}
RELEASES = {"active-v7", "v7-fix"}


def _predictor(inputs: Inputs, root: Path, variant: str, panel: str):
    spec = _read(inputs, root / "manifest.json")
    version = FEATURE_VERSION if variant == "extended" else None
    if (spec["format"] != EXPORT_FORMAT or spec["variant"] != variant or spec["recipe"] != RECIPE
            or spec["training_cohort"] != "W1 disjoint 1,713" or panel not in spec["evaluation_only_panels"]
            or spec["feature_extension"] != version or spec["release_approved"]):
        raise ValueError(f"{variant} needs the exact all-W1 transfer predictor")
    for name in ("model.txt", "stage2_v5.json"):
        _artifact(inputs, root, spec, name)
    model = Stage2V5Ranker(root)
    if model.feature_extension != version:
        raise ValueError("model header differs from the outer feature extension receipt")
    return model, spec


def _score(model: Stage2V5Ranker, rows: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    if rows.select(DRAW).is_duplicated().any() or rows["qid"].n_unique() != len(queries):
        raise ValueError("transfer candidate drawings or external coverage changed")
    if {"is_true", "truth_key", "target"}.intersection(rows.columns):
        raise ValueError("the transfer model must receive target-free candidate rows")
    scores = model.score_frame(rows, queries.select("qid", *ACQ_CONTEXT_COLS))
    return rows.select(*KEY).with_columns(score=pl.Series(scores)).group_by(KEY).agg(pl.col("score").max()).sort(KEY)


def _issued_outputs(inputs: Inputs, queries: pl.DataFrame, releases) -> dict[str, pl.DataFrame]:
    found = {}
    for name, path, digest in releases:
        if name not in RELEASES or name in found:
            raise ValueError("expected at most one issued active-v7 and v7-fix output")
        path = inputs.bind(check_unsealed(Path(path)), digest)
        rows = pl.read_parquet(path, columns=[*KEY, "rank"]).cast({"qid": queries.schema["qid"]})
        if rows["qid"].n_unique() != len(queries):
            raise ValueError(f"{name}: complete issued cohort is required")
        found[name] = rows
    return found


def run(data: Path, shelf: Path, expected: str, control: Path, extended: Path, out: Path, releases=()) -> dict:
    data, shelf, control, extended, out = map(check_unsealed, (data, shelf, control, extended, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        spec = _read(inputs, shelf / "manifest.json", expected)
        panel = spec["panel"]
        if spec["format"] != SHELF_FORMAT or panel not in PANEL_COUNTS:
            raise ValueError("expected a signed H1 or NP500 incumbent transfer shelf")
        queries = pl.read_parquet(_artifact(inputs, shelf, spec, "queries.parquet")).sort("qid")
        rows = pl.read_parquet(_artifact(inputs, shelf, spec, "features.parquet")).sort(DRAW)
        if rows["from_incumbent"].null_count():
            raise ValueError("incumbent and extended drawings need an explicit source witness")
        old = rows.filter("from_incumbent")
        if (len(queries), len(old)) != PANEL_COUNTS[panel] or len(rows) <= len(old):
            raise ValueError("held shelf is missing original drawings or blind extension")
        training = data / ROOT / ARCHIVE
        train_spec = _read(inputs, training / "manifest.json", ARCHIVE_SHA)
        train_q = pl.read_parquet(_artifact(inputs, training, train_spec, "queries.parquet"),
                                  columns=["truth_key", "family"])
        if queries["truth_key"].is_in(train_q["truth_key"].implode()).any():
            raise ValueError("a transfer target occurs in the signed W1 ranker training targets")
        queries = queries.with_columns(meta_family_seen=pl.col("family").is_in(train_q["family"].implode()))
        label = "H1" if panel == "h1-k128" else "NP500"
        base_model, base_spec = _predictor(inputs, control, "control", label)
        ext_model, ext_spec = _predictor(inputs, extended, "extended", label)
        if base_spec["shelf"] != ext_spec["shelf"] or base_spec["source"] != ext_spec["source"]:
            raise ValueError("the transfer models require the same W1 evidence and implementation")
        old_scores = _score(base_model, old, queries)
        scores = _score(ext_model, rows, queries)
        issued = _issued_outputs(inputs, queries, releases)
        report = paired_report(queries, scores, {"all_w1_control": old_scores, **issued}, cohort=panel,
                               rank_columns=dict.fromkeys(issued, "rank"), draws=5000)
        seen = queries["meta_family_seen"].sum()
        unseen = queries.filter(~pl.col("meta_family_seen"))
        family_report = None
        if seen and not unseen.is_empty():
            filtered = {name: tape.join(unseen.select("qid"), on="qid", how="semi")
                        for name, tape in {"candidate": scores, "all_w1_control": old_scores, **issued}.items()}
            family_report = paired_report(unseen, filtered.pop("candidate"), filtered, cohort=panel,
                                          rank_columns=dict.fromkeys(issued, "rank"), draws=5000)
        old_scores.write_parquet(stage / "control-keys.parquet")
        scores.write_parquet(stage / "extended-keys.parquet")
        keys = queries.select("qid", "family", "truth_key", "meta_family_seen")
        for name, tape in (("control", old_scores), ("extended", scores)):
            terms = query_outcomes(queries, tape)
            keys = keys.with_columns(terms["rr"].alias(f"{name}_rr"), terms["found"].alias(f"{name}_found"))
        keys.write_parquet(stage / "paired-queries.parquet")
        result = {
            "format": "casmi-union-incumbent-transfer-read-v1", "panel": panel,
            "incumbent_formula_scope": spec["incumbent_formula_scope"], "v7_formula_scope": spec["v7_formula_scope"],
            "released_controls": sorted(issued), "rows": {"control": len(old), "extended": len(rows)},
            "report": report, "w1_meta_family_overlap": seen, "w1_meta_family_disjoint_report": family_report,
            "inputs": inputs.digests, "usage": scope.report(),
            "outputs": {path.name: receipt.file_digest(path) for path in stage.iterdir()},
        }
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--shelf", type=Path, required=True)
    parser.add_argument("--shelf-sha", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--extended", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--issued", action="append", nargs=3, metavar=("NAME", "PARQUET", "SHA256"), default=[])
    args = parser.parse_args()
    result = run(args.data, args.shelf, args.shelf_sha, args.control, args.extended, args.out, args.issued)
    print(json.dumps({name: result[name] for name in ("panel", "rows", "report", "usage")}, indent=2))


if __name__ == "__main__":
    main()
