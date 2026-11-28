"""Bind and evaluate the H1 proposal-slate shift for the joint formula ranker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_held_features import _scores
from scripts.specworld.assemble_union_plateau_features import _artifact, _read
from scripts.specworld.held_formula_top3 import PANEL_SPEC, POLICY, ROOT, _publish
from scripts.specworld.score_union_forward_v4 import PAIRED_SCORED
from scripts.specworld.union_native_stock import QUERY_EXPORT_SHA, STOCK_RELEASES

PANEL = "h1-k128"
SCOPE = "stock_external_h1"
CAP = 128
OWNERS = 154
KEY = ("qid", "metric_key")
DRAWING = (*KEY, "isomer_row")
NOMINEE = (*DRAWING, "bag_id", "formula", "source_rank", "substructure_ll")
FORMAT = "casmi-h1-top5-union-shift-v1"
ARCHIVE = "2f19d74a350299522e2c789049aa3d029deae2cf3ac89a99361516e12f3d711f"
LEGACY = "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c"
TRUTH = "046cb8f1a9b1ffef5648c392834c52a365bbe627b1dd85241b69eabec80c99cc"
STOCK_H1 = "e70079512cb355a829659e98c45f9d05ddcb1f364f914c750f611b7d2598532e"
PHYSICS = {
    "native-k128": "f96dcd8c0b5e49bf5449c2fb3da4803a8d63c227de33d8403785c859f9429b47",
    "legacy-delta-native": "e069711a11f58914f40a08be484fb37cd13dec3ccde97b10634a0a4613dab997",
}


def _nominees(rows: pl.DataFrame, physical: pl.DataFrame) -> pl.DataFrame:
    rows = rows.filter(pl.col("source_rank") <= CAP).select(NOMINEE)
    invalid = (pl.col("formula").str.len_bytes() == 0) | ~pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
    invalid |= (pl.col("isomer_row") < 0) | (pl.col("source_rank") < 1) | ~pl.col("substructure_ll").is_finite()
    if (rows.filter(invalid.fill_null(True)).height or rows.select(KEY).is_duplicated().any()
            or rows.select("qid", "source_rank").is_duplicated().any()
            or rows.join(physical.select("qid", "bag_id"), on=["qid", "bag_id"], how="anti").height):
        raise ValueError("H1 nominee must preserve exact draws, capped ranks, and signed acquisition owners")
    return rows.sort(KEY)


def slates(top5: pl.DataFrame, legacy: pl.DataFrame, posterior: pl.DataFrame, owners: pl.DataFrame):
    """Keep the original Top5 drawing in a collision, with both sources witnessed."""
    top5, legacy = (_nominees(rows, owners) for rows in (top5, legacy))
    if (posterior.select("qid", "formula").is_duplicated().any()
            or posterior.select("qid", "formula_rank").is_duplicated().any()
            or posterior.filter(~((pl.col("formula_rank") >= 1) & pl.col("posterior").is_finite()
                                  & pl.col("posterior").is_between(0, 1, closed="right")).fill_null(False)).height):
        raise ValueError("each hypothesis needs a unique rank and its positive full-menu probability")
    both = top5.join(legacy.select(*KEY, legacy_isomer_row="isomer_row", legacy_source_rank="source_rank"),
                     on=KEY, how="left", validate="1:1").with_columns(from_formula_top5=pl.lit(True))
    tail = legacy.join(top5.select(KEY), on=KEY, how="anti").with_columns(
        legacy_isomer_row="isomer_row", legacy_source_rank=pl.col("source_rank"),
        from_formula_top5=pl.lit(False),
    )
    union = (
        pl.concat([both, tail], how="vertical_relaxed")
        .join(posterior, on=["qid", "formula"], how="left", validate="m:1")
        .with_columns(from_legacy_first=pl.col("legacy_isomer_row").is_not_null(),
                      formula_logp=pl.col("posterior").log())
        .rename({"source_rank": "substructure_rank"}).sort(KEY)
    )
    if union.filter(pl.col("from_formula_top5")
                    & (~pl.col("formula_rank").is_between(1, 5) | ~pl.col("formula_logp").is_finite())
                    .fill_null(True)).height:
        raise ValueError("an issued Top5 formula is missing its full-menu hypothesis")
    return union, legacy


def _inputs(data: Path, inputs: Inputs):
    root = data / ROOT
    held = root / "matched-formula-stack/held" / PANEL
    stock = _read(inputs, held / "slate/manifest.json", STOCK_H1)
    if (stock["panel"] != PANEL or stock["policy"] != POLICY or stock["limit"] < CAP
            or stock["queries"] != OWNERS):
        raise ValueError("stock H1 manifest changed the paired owner roster or policy")
    physical = _artifact(inputs, held / "slate", stock, "queries.parquet")
    owners = pl.read_parquet(physical).sort("qid")
    query_root = root / "formula-picker-panels/score"
    query_export = _read(inputs, query_root / "manifest.json", QUERY_EXPORT_SHA)
    pic = query_export["panels"][PANEL]
    signed = _artifact(inputs, query_root / PANEL, pic, "queries.parquet")
    raw_cols = ["qid", "bag_id", "spectra"]
    if (len(owners) != OWNERS or owners["qid"].n_unique() != OWNERS
            or not pl.read_parquet(signed, columns=raw_cols).sort("qid").equals(owners.select(raw_cols))):
        raise ValueError("H1 proposal shift requires every original ordered acquisition")
    archive = root / "h1-multiformula"
    archived = _read(inputs, archive / "read/manifest.json", ARCHIVE)
    top5 = pl.read_parquet(_artifact(inputs, archive / "read", archived, "posterior_rank.parquet"))
    legacy_root = root / "h1-nomination/score"
    legacy = _read(inputs, legacy_root / "nomination.json", LEGACY)
    if legacy["mask_queries"] or legacy["queries"] != OWNERS:
        raise ValueError("archived H1 legacy result changed its owners or mask")
    legacy_rows = pl.read_parquet(inputs.bind(legacy_root / "nominations.parquet", legacy["nominations"]))
    folder, digest, _, _ = PANEL_SPEC[PANEL]
    ranks = root / "formula-picker" / folder
    formula = _read(inputs, ranks / "prediction.json", digest)
    posterior = pl.read_parquet(_artifact(inputs, ranks, formula, "ranks.parquet")).select(
        "qid", "formula", "posterior", formula_rank="rank",
    )
    verified = top5.select("qid", "formula", "formula_rank", posterior="formula_posterior").unique()
    if verified.join(posterior, on=verified.columns, how="anti").height:
        raise ValueError("archived H1 Top5 offers must carry the frozen full-menu scores")
    return stock, physical, held, signed, archive, archived, slates(top5, legacy_rows, posterior, owners)


def _cached_physics(data: Path, held: Path, physical: Path, inputs: Inputs) -> pl.DataFrame:
    directory, stamp = STOCK_RELEASES["physics-v5"]
    release = _read(inputs, data / directory / "held-scores/scores.json", stamp)["binding"]
    sources = []
    for name, digest in PHYSICS.items():
        folder = held / name / "score-physics-v5/part-000000/score"
        report = _read(inputs, folder / "manifest.json", digest)
        bindings = report["inputs"]
        raw = bindings["queries"]
        if (report["format"] != PAIRED_SCORED or report["checkpoint_scope"] != SCOPE
                or report["producer"] != "physics-v5" or report["matching_law"] != "isotope"
                or bindings["checkpoint"] != release["checkpoint"] or bindings["proof"] != release["guard"]
                or inputs.bind(Path(raw["path"]), {k: raw[k] for k in ("sha256", "bytes")}) != physical):
            raise ValueError("archived stock Physics changed the held checkpoint or physical acquisitions")
        rows = pl.read_parquet(inputs.bind(folder / "scores.parquet", report["outputs"]["scores"])).select(
            *DRAWING, physics_v5="right_physics_v5",
        )
        if len(rows) != report["candidates"]:
            raise ValueError("archived Physics coverage changed")
        sources.append(rows)
    cached = pl.concat(sources)
    if (cached.select(DRAWING).is_duplicated().any()
            or not cached["physics_v5"].is_finite().fill_null(False).all()):
        raise ValueError("archived exact-drawing Physics tiles must be distinct and finite")
    return cached


def prepare(data: Path, out: Path) -> dict:
    """Prepare a label-free H1 union and a stock Physics request for its uncovered drawings."""
    data, out = map(check_unsealed, (data, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    stock, physical, held, raw, archive, archived, (union, legacy) = _inputs(data, inputs)
    cached = _cached_physics(data, held, raw, inputs)
    if legacy.join(cached, on=DRAWING, how="anti").height:
        raise ValueError("the archived legacy control lacks matching-stock Physics drawings")
    union = union.join(cached, on=DRAWING, how="left", validate="1:1", maintain_order="left")
    missing = union.filter(pl.col("physics_v5").is_null())
    # The original Top5 lane nomination provides the exact catalogue binding for this delta.
    nomination = check_unsealed(archive / "score/nomination.json")
    delta_inputs = Inputs()
    delta_inputs.bind(nomination, archived["inputs"][str(nomination)])
    delta_inputs.bind(physical, stock["outputs"]["queries.parquet"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "h1"
        stage.mkdir()
        (stage / "queries.parquet").symlink_to(physical)
        union.write_parquet(stage / "union.parquet")
        legacy.select(*KEY, "source_rank").write_parquet(stage / "legacy-first.parquet")
        if missing.height:
            _publish(delta_inputs, {**stock, "global_limit": CAP, "formula_limit": 5}, physical,
                     missing.select(*DRAWING, source_rank="substructure_rank"),
                     stage / "physics-delta", "h1_top5_union_physics_delta")
        scans = pl.read_parquet(physical).select("qid", n=pl.col("spectra").list.len())
        report = {
            "format": FORMAT, "panel": PANEL, "queries": OWNERS, "cap_per_source": CAP, "union_cap": 2 * CAP,
            "scope": "signed archived posterior-ordinal Top5 versus append of first-legacy-formula V7",
            "top5_rows": union["from_formula_top5"].sum(), "legacy_rows": len(legacy), "union_rows": len(union),
            "shared_different_drawing": union.filter(pl.col("from_formula_top5") & pl.col("from_legacy_first")
                                                    & (pl.col("isomer_row") != pl.col("legacy_isomer_row"))).height,
            "physics_missing_rows": len(missing), "physics_missing_terms": missing.join(scans, on="qid")["n"].sum(),
            "inputs": inputs.digests,
            "outputs": {name: receipt.file_digest(stage / name)
                        for name in ("queries.parquet", "union.parquet", "legacy-first.parquet")},
        }
        if missing.height:
            report["physics_delta"] = receipt.file_digest(stage / "physics-delta/manifest.json")
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def assemble(data: Path, prepared: Path, out: Path, native: Path | None = None) -> dict:
    """Export both raw-feature slates using the same score for every shared drawing."""
    data, prepared, out = map(check_unsealed, (data, prepared, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    plan = _read(inputs, prepared / "manifest.json")
    if plan["format"] != FORMAT or plan["panel"] != PANEL or plan["queries"] != OWNERS:
        raise ValueError("expected the prepared complete H1 proposal-shift receipt")
    rows = pl.read_parquet(_artifact(inputs, prepared, plan, "union.parquet")).sort(KEY)
    physical = _artifact(inputs, prepared, plan, "queries.parquet")
    owners = pl.read_parquet(physical, columns=["qid"])
    uncovered = rows.filter(pl.col("physics_v5").is_null()).select(DRAWING)
    if len(rows) != plan["union_rows"] or len(uncovered) != plan["physics_missing_rows"]:
        raise ValueError("the prepared H1 Physics projection no longer matches the exact union")
    if uncovered.height:
        if native is None:
            raise ValueError("the held shift needs stock Physics on its exact uncovered drawings")
        native = check_unsealed(native)
        native_plan = _read(inputs, native / "manifest.json")
        delta_root = prepared / "physics-delta"
        delta_path = inputs.bind(delta_root / "manifest.json", plan["physics_delta"])
        delta = _read(inputs, delta_path)
        offered = pl.read_parquet(_artifact(inputs, delta_root, delta, "slate.parquet")).sort(KEY)
        if (native_plan["inputs"].get(str(delta_path)) != plan["physics_delta"]
                or native_plan["checkpoint_scope"] != SCOPE or native_plan["cap"] != CAP
                or not pl.read_parquet(_artifact(inputs, delta_root, delta, "queries.parquet"),
                                       columns=["qid"]).equals(owners)
                or not offered.select(DRAWING).equals(uncovered)):
            raise ValueError("stock Physics must score only the signed H1 delta and preserve all owners")
        score, _ = _scores(inputs, data, native, native_plan, "physics-v5", owners, uncovered)
        rows = rows.join(uncovered.with_columns(score.alias("_fresh")), on=DRAWING,
                         how="left", validate="1:1", maintain_order="left").with_columns(
                             physics_v5=pl.coalesce("physics_v5", "_fresh"),
                         ).drop("_fresh")
    elif native is not None:
        raise ValueError("the signed H1 union already has complete stock Physics coverage")
    if not rows["physics_v5"].is_finite().fill_null(False).all():
        raise ValueError("every ranked H1 drawing needs a finite stock Physics score")
    legacy = _artifact(inputs, prepared, plan, "legacy-first.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "h1"
        stage.mkdir()
        rows.write_parquet(stage / "union.parquet")
        rows.filter("from_formula_top5").write_parquet(stage / "top5.parquet")
        (stage / "queries.parquet").symlink_to(physical)
        (stage / "legacy-first.parquet").symlink_to(legacy)
        report = {
            "format": FORMAT, "panel": PANEL, "queries": len(owners), "scope": plan["scope"],
            "cap_per_source": plan["cap_per_source"], "union_cap": plan["union_cap"],
            "top5_rows": plan["top5_rows"], "union_rows": len(rows), "physics_added_rows": len(uncovered),
            "inputs": inputs.digests, "outputs": {path.name: receipt.file_digest(path) for path in stage.iterdir()},
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def _score(inputs: Inputs, path: Path, slate: Path, rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    report = _read(inputs, path.with_suffix(".json"))
    if report["slate"] != receipt.file_digest(slate):
        raise ValueError("ranker did not score the same admitted H1 slate")
    scores = pl.read_parquet(inputs.bind(path, report["output"])).sort(KEY)
    if not scores.select(KEY).equals(rows.select(KEY).sort(KEY)):
        raise ValueError("H1 prediction omitted or substituted an offered metric key")
    return scores, report["checkpoint"]


def read(data: Path, features: Path, top5_scores: Path, union_scores: Path, out: Path) -> dict:
    """Report paired exact-key effects of the shift after scoring, on every H1 owner."""
    data, features, top5_scores, union_scores, out = map(
        check_unsealed, (data, features, top5_scores, union_scores, out),
    )
    inputs = Inputs()
    plan = _read(inputs, features / "manifest.json")
    if (plan["format"] != FORMAT or plan["panel"] != PANEL or plan["queries"] != OWNERS
            or plan["cap_per_source"] != CAP or plan["union_cap"] != 2 * CAP):
        raise ValueError("expected both prepared H1 feature slates")
    physical = pl.read_parquet(_artifact(inputs, features, plan, "queries.parquet"))
    root = data / ROOT / "formula-picker-panels/truth"
    held = _read(inputs, root / "manifest.json", TRUTH)
    queries = pl.read_parquet(_artifact(inputs, root, held, "queries.parquet")).filter(pl.col("panel") == PANEL)
    witness = ["qid", "bag_id"]
    if not queries.select(witness).sort("qid").equals(physical.select(witness).sort("qid")):
        raise ValueError("paired evaluation requires the complete signed H1 truth and acquisition roster")
    union = _artifact(inputs, features, plan, "union.parquet")
    top5 = _artifact(inputs, features, plan, "top5.parquet")
    union_rows, top5_rows = pl.read_parquet(union), pl.read_parquet(top5)
    if not union_rows.filter("from_formula_top5").equals(top5_rows):
        raise ValueError("overlapping H1 candidates changed drawing or evidence")
    new, checkpoint = _score(inputs, union_scores, union, union_rows)
    old, control_checkpoint = _score(inputs, top5_scores, top5, top5_rows)
    if checkpoint != control_checkpoint:
        raise ValueError("both H1 feature geometries require the same plateau-qualified checkpoint")
    legacy = pl.read_parquet(_artifact(inputs, features, plan, "legacy-first.parquet"))
    report = paired_report(
        queries, new, {"training_style": old, "external_legacy_first_v7": legacy}, cohort="h1",
        rank_columns={"external_legacy_first_v7": "source_rank"}, draws=5000,
    )
    true_offer = union_rows.join(queries.select("qid", metric_key="truth_key"), on=KEY, how="semi")
    result = {
        "format": FORMAT, "panel": PANEL, "scope": plan["scope"], "checkpoint": checkpoint,
        "comparison": report,
        "channel_counts": {
            "training_style_candidates": len(top5_rows), "serving_union_candidates": len(union_rows),
            "added_candidates": len(union_rows) - len(top5_rows),
            "added_candidates_without_full_menu_formula": union_rows.filter(
                ~pl.col("from_formula_top5") & pl.col("formula_logp").is_null(),
            ).height,
            "added_truth_keys": true_offer.filter(~pl.col("from_formula_top5")).height,
        },
        "inputs": inputs.digests,
    }
    receipt.write(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for stage in ("prepare", "assemble", "read"):
        mode = modes.add_parser(stage)
        mode.add_argument("--data", default=Path("data"), type=Path)
        mode.add_argument("--out", required=True, type=Path)
        if stage == "assemble":
            mode.add_argument("--prepared", required=True, type=Path)
            mode.add_argument("--native", type=Path)
        if stage == "read":
            for arg in ("features", "top5-scores", "union-scores"):
                mode.add_argument(f"--{arg}", required=True, type=Path)
    args = vars(parser.parse_args())
    action = {"prepare": prepare, "assemble": assemble, "read": read}[args.pop("mode")]
    print(json.dumps(action(**args)), flush=True)


if __name__ == "__main__":
    main()
