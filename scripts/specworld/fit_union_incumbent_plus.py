"""Fit and read two incumbent-plus W1 arms using the historical Stage 2 recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5 import union_features
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, build_features
from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.modifinder_align.read import family_folds
from scripts.specworld.build_union_incumbent_plus import CONTROLS, FORMAT, REPLAY, REPLAY_SHA
from scripts.specworld.read_union_incumbent import (
    DRAW,
    FLAGS,
    KEY,
    MASK,
    REPORT,
    ROOT,
    WEIGHTS,
    _artifact,
    _read,
)
from scripts.stage2_v5 import export_bundle, train_eval

FIT_FORMAT = "casmi-union-incumbent-plus-oof-v1"
READ_FORMAT = "casmi-union-incumbent-plus-paired-v1"
EXPORT_FORMAT = "casmi-union-incumbent-plus-held-predictor-v1"
ARCHIVE = Path("incumbent-shelf-replay/archive")
ARCHIVE_SHA = "831ccb78b1e12f274ff72d423a043c919e4610b4aa4e0ce07541db9a39291d9e"
W1_EVAL = Path("tmp/iso_unified_20261124/eval/w1/eval.json")
FOLD_COUNTS = {0: 126, 1: 662, 2: 133, 3: 661, 4: 131}
RECIPE = dict(arm="capped_prior", include_s1=True, include_shelf_flag=True, rounds=300, num_leaves=31,
              min_child_samples=80, lr=.04, non_np_share=.45, writer_drop_share=.50)
VARIANTS = ("old", "extended")
DRAW_KEY = (*DRAW, "metric_key")
ARCHIVE_EMPTY_KEY = "!archive-empty"


def _manifest(path: Path) -> Path:
    path = check_unsealed(path)
    return path if path.name == "manifest.json" else path / "manifest.json"


def _bound_archive(data: Path, inputs: Inputs):
    root = data / ROOT / ARCHIVE
    archive = _read(inputs, root / "manifest.json", ARCHIVE_SHA)
    replay_root = data / ROOT / REPLAY
    replay = _read(inputs, replay_root / "manifest.json", REPLAY_SHA)
    report_file = (data / REPORT).resolve()
    report = _read(inputs, report_file, replay["inputs"][str(report_file)])
    config = report["config"]
    if any(config[name] != RECIPE[name] for name in ("rounds", "lr", "non_np_share", "writer_drop_share")):
        raise ValueError("the recipe differs from the exact Stage2-v5.3 capped-prior archive")
    q = pl.read_parquet(_artifact(inputs, root, archive, "queries.parquet")).sort("qid")
    labels = _read(inputs, data / W1_EVAL, archive["inputs"][str((data / W1_EVAL).resolve())])
    columns = ("qid", "bag_id", "truth_key", "pool", "cls", "legacy_family")
    folds = (pl.read_parquet(_artifact(inputs, (data / W1_EVAL).parent, labels, "bags.parquet"),
                             columns=[*columns[:-1], "family", "fold_family", "variant"])
             .filter(variant="primary").rename({"family": "legacy_family"}))
    q = q.join(folds.select(*columns, "fold_family"), on=columns, how="left", validate="1:1", maintain_order="left")
    fold_ids, fold_source = family_folds(q)
    if (q["truth_key"].eq(ARCHIVE_EMPTY_KEY).any()
            or q.group_by("truth_key").agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1
            or fold_source != "archived" or dict(enumerate(np.bincount(fold_ids))) != FOLD_COUNTS):
        raise ValueError("the five frozen family folds changed")
    weights_path = (data / WEIGHTS).resolve()
    weights_path = inputs.bind(weights_path, archive["inputs"][str(weights_path)])
    score_path = _artifact(inputs, replay_root, replay, "incumbent-scores.parquet")
    return q, weights_path, score_path, replay


def _attach_target(rows: pl.DataFrame, queries: pl.DataFrame, mask: pl.DataFrame) -> pl.DataFrame:
    if rows.join(queries.select("qid"), on="qid", how="anti").height:
        raise ValueError("an issued drawing lies outside the signed W1 roster")
    # Later curated membership annotations alone do not establish a historical proposal route.
    catalogue = pl.any_horizontal(pl.col(list(FLAGS)).fill_null(False))
    generated = pl.col("generated").fill_null(False) | pl.col("guided").fill_null(False)
    if rows.join(mask.select(KEY), on=KEY, how="semi").filter(
        ~pl.col("from_incumbent") | catalogue | ~generated,
    ).height:
        raise ValueError("a C3 truth drawing lacks the required independent generated route")
    return (rows.join(queries.select("qid", "truth_key"), on="qid", how="left", validate="m:1", maintain_order="left")
            .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)).drop("truth_key"))


def _open_shelf(data: Path, shelf: Path, inputs: Inputs, *, expected=None):
    shelf = _manifest(shelf)
    spec = _read(inputs, shelf, expected)
    q, weights, baseline, replay = _bound_archive(data, inputs)
    replay_path = (data / ROOT / REPLAY / "manifest.json").resolve()
    if ((spec["format"], spec["panel"], spec["owners"]) != (FORMAT, "w1", len(q))
            or spec["counts"]["catalogue_masked_incumbent_rows"] != 0
            or spec["inputs"][str(replay_path)] != inputs.digests[str(replay_path)]):
        raise ValueError("the shelf does not bind the replay-verified W1 archive and legal sidecar")
    acq = pl.read_parquet(_artifact(inputs, shelf.parent, spec, "queries.parquet"))
    if not acq.select("qid").equals(q.select("qid")) or set(acq.columns) != {"qid", *ACQ_CONTEXT_COLS}:
        raise ValueError("the signed feature shelf must preserve the exact W1 owners and acquisition fields")
    features = _artifact(inputs, shelf.parent, spec, "features.parquet")
    control = _artifact(inputs, shelf.parent, spec, "incumbent-control.parquet")
    return q.hstack(acq.select(ACQ_CONTEXT_COLS)), weights, baseline, replay, features, control, spec, shelf


def _load_fit_rows(data: Path, shelf: Path, inputs: Inputs, variant: str, *, expected=None):
    q, _, baseline, replay, features, control, spec, shelf = _open_shelf(data, shelf, inputs, expected=expected)
    rows = pl.scan_parquet(features)
    if variant == "old":
        rows = rows.filter("from_incumbent")
    rows = rows.collect(engine="streaming").sort(DRAW)
    if (rows.height != spec["counts"]["legal_incumbent_rows" if variant == "old" else "output_rows"]
            or set(rows.columns).intersection(CONTROLS | {"is_true", "truth_key", "truth_formula", "target"})
            or rows.select(DRAW_KEY).null_count().row(0) != (0, 0, 0)
            or rows.select(DRAW).n_unique() != len(rows)
            or not rows["key"].equals(rows["metric_key"], check_names=False)):
        raise ValueError("the shelf lacks an exact drawing, contains a score/target, or changed row counts")
    archived = pl.read_parquet(baseline, columns=[*DRAW_KEY, "formula", "is_true", "score"])
    issued = pl.read_parquet(control)
    if (not issued.equals(archived.select(*DRAW, "score"))
            or not rows.filter("from_incumbent").select(*DRAW_KEY, "formula").equals(
                archived.select(*DRAW_KEY, "formula"))):
        raise ValueError("issued incumbent drawings or scores differ from the primary control")
    if not np.array_equal(query_outcomes(q, _key_scores(archived))["rr"].to_numpy(), q["incumbent_rr"].to_numpy()):
        raise ValueError("the draw-to-key projection must reproduce the archived reciprocal ranks")
    old_keys = archived.select(KEY).unique()
    appended = rows.filter(~pl.col("from_incumbent")).select(KEY)
    if appended.n_unique() != len(appended) or appended.join(old_keys, on=KEY, how="semi").height:
        raise ValueError("append must contain one row for each added metric key")
    mask = pl.read_parquet(inputs.bind(data / ROOT / "w1-archive-union/c3-mask.parquet", MASK))
    if not mask.select("qid", "bag_id", "metric_key").equals(
        q.filter(cls="C3").select("qid", "bag_id", metric_key="truth_key"),
    ):
        raise ValueError("the legal C3 catalogue mask changed")
    rows = _attach_target(rows, q, mask)
    if not rows.filter("from_incumbent")["is_true"].equals(archived["is_true"]):
        raise ValueError("recomputed exact-key labels differ on the historical drawings")
    root = data / ROOT / ARCHIVE
    archive = _read(inputs, root / "manifest.json", ARCHIVE_SHA)
    witness = pl.read_parquet(_artifact(inputs, root, archive, "c3-truth-drawings.parquet")).sort(DRAW)
    if not rows.join(mask.select(KEY), on=KEY, how="semi").select(witness.columns).sort(DRAW).equals(witness):
        raise ValueError("C3 credits differ from the exact archived edit-route witnesses")
    return rows, q, replay, shelf


def _key_scores(drawings: pl.DataFrame) -> pl.DataFrame:
    return eval_metric_keys(drawings.group_by(KEY).agg(pl.col("score").max()))


def eval_metric_keys(rows: pl.DataFrame) -> pl.DataFrame:
    """Preserve Layout's one unnamed rival per query in the metric ledger."""
    if rows["metric_key"].eq(ARCHIVE_EMPTY_KEY).any():
        raise ValueError("raw metric keys collide with the unnamed archived rival")
    return rows.with_columns(pl.col("metric_key").replace("", ARCHIVE_EMPTY_KEY))


def _fit(data: Path, shelf: Path, out: Path, variant: str, expected=None) -> dict:
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        rows, q, replay, shelf = _load_fit_rows(data, shelf, inputs, variant, expected=expected)
        threads = min(4, grant())
        fit = train_eval.fit_oof_panel(
            rows, q, **RECIPE, threads=threads, extra_features=union_features.augment_features,
        )
        if (fit["folds_source"] != "archived" or not np.isfinite(fit["scores"]).all()
                or len(fit["spec"].names) != replay["archive_parity"]["feature_count"] + len(union_features.UNION_FEATURE_NAMES)):
            raise ValueError("OOF scores or the original feature geometry changed")
        draws = rows.select(DRAW_KEY).with_columns(pl.Series("score", fit["scores"]))
        raw = stage / "oof-drawings.parquet"
        draws.write_parquet(raw)
        keyed = _key_scores(draws)
        try:
            terms = query_outcomes(q, keyed)
            if not np.array_equal(terms["rr"].to_numpy(), fit["rr"]):
                raise ValueError("serialized metric-key scores changed OOF reciprocal ranks")
        except ValueError:
            recovered = out.with_name(f"{out.name}-raw-after-read-failure.parquet")
            recovered.hardlink_to(raw)
            raise
        keyed.sort(KEY).write_parquet(stage / "oof-keys.parquet")
        q.select("qid", "fold_family").hstack(terms.select("found", "rr")).write_parquet(stage / "rr.parquet")
        result = {
            "format": FIT_FORMAT, "panel": "w1", "variant": variant, "recipe": RECIPE, "threads": threads,
            "shelf": inputs.digests[str(shelf)], "queries": len(q), "fold_counts": FOLD_COUNTS,
            "drawings": len(draws), "keys": len(keyed), "feature_extension": union_features.FEATURE_VERSION,
            "feature_names": list(fit["spec"].names), "top_features": fit["top_features"],
            "mrr25": terms["rr"].mean(), "recall": terms["found"].mean(), "inputs": inputs.digests,
            "source": _source(), "outputs": _outputs(stage),
        }
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
    return result


def _source() -> dict:
    return {name: receipt.file_digest(Path(module.__file__)) for name, module in (
        ("train_eval", train_eval), ("export_bundle", export_bundle), ("union_features", union_features),
    )} | {"fit_union_incumbent_plus": receipt.file_digest(Path(__file__))}


def _outputs(stage: Path) -> dict:
    return {path.name: receipt.file_digest(path) for path in sorted(stage.iterdir())}


def _load_oof(path: Path, shelf_digest: dict, variant: str, inputs: Inputs) -> tuple[pl.DataFrame, dict]:
    manifest = _manifest(path)
    fit = _read(inputs, manifest)
    if ((fit["format"], fit["panel"], fit["variant"], fit["shelf"], fit["recipe"], fit["feature_extension"])
            != (FIT_FORMAT, "w1", variant, shelf_digest, RECIPE, union_features.FEATURE_VERSION)
            or fit["fold_counts"] != {str(fold): n for fold, n in FOLD_COUNTS.items()}):
        raise ValueError("paired fit differs from the registered W1 shelf, feature transform or recipe")
    return pl.read_parquet(_artifact(inputs, manifest.parent, fit, "oof-keys.parquet")), fit


def _shortcut_controls(features: Path) -> dict[str, pl.DataFrame]:
    labels = ("native_availability", *union_features.SOURCE_FLAGS)
    scores = (pl.scan_parquet(features).select(
        *KEY, pl.sum_horizontal(*(pl.col(name).is_finite().fill_null(False).cast(pl.UInt8)
                                 for name in union_features.NATIVE_NUMERIC)).alias("native_availability"),
        *union_features.SOURCE_FLAGS,
    ).group_by(KEY).agg(pl.col(labels).max()).collect(engine="streaming"))
    scores = eval_metric_keys(scores)
    return {name: scores.select(*KEY, score=pl.col(name).cast(pl.Float64)) for name in labels}


def _paired_reads(q: pl.DataFrame, weights: pl.DataFrame, baseline: pl.DataFrame, old: pl.DataFrame,
                  extended: pl.DataFrame, shortcuts: dict[str, pl.DataFrame]) -> dict:
    if (not np.array_equal(query_outcomes(q, baseline)["rr"].to_numpy(), q["incumbent_rr"].to_numpy())
            or not baseline.select(KEY).sort(KEY).equals(old.select(KEY).sort(KEY))
            or baseline.join(extended.select(KEY), on=KEY, how="anti").height):
        raise ValueError("paired controls do not retain the exact archived W1 shelf and reciprocal ranks")

    def read(subset: pl.DataFrame, candidate: pl.DataFrame, controls: dict, board: bool) -> dict:
        def keep(tape):
            return tape if board else tape.join(subset.select("qid"), on="qid", how="semi")

        return paired_report(
            subset, keep(candidate), {key: keep(tape) for key, tape in controls.items()},
            chemistry_weights=weights if board else None, board_class_mix=board,
            cohort="w1-disj" if board else None, draws=5000,
        )

    arms = {
        "covered_row_ranking": (old, {"archive": baseline}),
        "full_intervention": (extended, {"archive": baseline, "old_shelf_new_features": old}),
    }
    result = {}
    for name, (candidate, controls) in arms.items():
        result[name] = read(q, candidate, controls, True)
        result[name]["by_class"] = {cls: read(q.filter(cls=cls), candidate, controls, False)["plain"]
                                    for cls in ("C1", "C2", "C3")}
    result["provenance_and_availability_only"] = read(q, extended, shortcuts, True)
    return result


def _read_pair(data: Path, shelf: Path, old: Path, extended: Path, out: Path, expected=None) -> dict:
    inputs = Inputs()
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        q, weight_file, baseline_file, _, features, _, spec, shelf = _open_shelf(data, shelf, inputs, expected=expected)
        digest = inputs.digests[str(shelf)]
        base = _key_scores(pl.read_parquet(baseline_file, columns=[*KEY, "score"]))
        old_keys, old_fit = _load_oof(old, digest, "old", inputs)
        extended_keys, extended_fit = _load_oof(extended, digest, "extended", inputs)
        if any(old_fit[name] != extended_fit[name] for name in ("feature_names", "source", "threads")):
            raise ValueError("the two arms differ in feature implementation, version or thread count")
        shortcuts = _shortcut_controls(features)
        if not shortcuts["native_availability"].select(KEY).sort(KEY).equals(extended_keys.select(KEY).sort(KEY)):
            raise ValueError("the extended key scores differ from the complete issued shelf")
        readout = _paired_reads(q, pl.read_parquet(weight_file), base, old_keys, extended_keys, shortcuts)
        comparisons = q.select("qid", "family", "cls", "pool", "fold_family")
        for name, tape in (("archive", base), ("old", old_keys), ("extended", extended_keys)):
            terms = query_outcomes(q, tape)
            comparisons = comparisons.with_columns(terms["rr"].alias(f"{name}_rr"),
                                                   terms["found"].alias(f"{name}_found"))
        comparisons.write_parquet(stage / "paired-queries.parquet")
        result = {
            "format": READ_FORMAT, "panel": "w1", "recipe": RECIPE, "shelf": digest,
            "feature_extension": union_features.FEATURE_VERSION,
            "feature_names": old_fit["feature_names"], "coverage": spec["counts"],
            "reads": readout, "inputs": inputs.digests, "source": _source(), "outputs": _outputs(stage),
        }
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
    return result


def _export(data: Path, shelf: Path, paired: Path, out: Path, variant: str, expected=None) -> dict:
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        paired = _manifest(paired)
        readout = _read(inputs, paired)
        shelf = _manifest(shelf)
        if expected is not None:
            inputs.bind(shelf, expected)
        if ((readout["format"], readout["panel"], readout["recipe"], readout["feature_extension"])
                != (READ_FORMAT, "w1", RECIPE, union_features.FEATURE_VERSION)
                or readout["source"]["union_features"] != _source()["union_features"]):
            raise ValueError("all-W1 export requires the signed paired OOF measurement and same transform")
        _artifact(inputs, paired.parent, readout, "paired-queries.parquet")
        use_extension = variant == "extended"
        extra = union_features.augment_features if use_extension else None
        rows, q, _, shelf = _load_fit_rows(data, shelf, inputs, "extended" if use_extension else "old",
                                           expected=readout["shelf"])
        booster, spec, floors = export_bundle.fit_full_booster(
            rows, q, **RECIPE, threads=min(4, grant()), extra_features=extra,
        )
        expected_names = readout["feature_names"]
        if not use_extension:
            expected_names = expected_names[:-len(union_features.UNION_FEATURE_NAMES)]
        if list(spec.names) != expected_names:
            raise ValueError("full-fit feature geometry differs from both paired OOF fits")
        version = union_features.FEATURE_VERSION if use_extension else None
        export_stage2_bundle(
            stage, booster, spec, floors, tag=f"incumbent-plus-{variant}-w1-1713-held-only",
            feature_extension=version,
            inputs={"paired_w1_oof": paired, "signed_w1_shelf": shelf},
        )
        # Compare the whole slate for one owner, as the transforms are query-relative.
        owners = q.head(1)
        candidates = rows.filter(pl.col("qid") == owners["qid"][0]).drop("is_true")
        acquisitions = owners.select("qid", *ACQ_CONTEXT_COLS)
        X, inference_spec = build_features(candidates, acquisitions, floors, arm=RECIPE["arm"], include_s1=True,
                                           include_shelf_flag=True)
        if extra is not None:
            X, inference_spec = extra(candidates, X, inference_spec)
        observed = Stage2V5Ranker(stage).score_frame(candidates, acquisitions)
        if inference_spec != spec or not np.array_equal(observed, booster.predict(X)):
            raise ValueError("serialized all-W1 predictor changed its scoring geometry")
        result = {
            "format": EXPORT_FORMAT, "variant": variant, "recipe": RECIPE,
            "training_cohort": "W1 disjoint 1,713", "evaluation_only_panels": ["H1", "NP500"],
            "release_approved": False, "feature_extension": version,
            "shelf": inputs.digests[str(shelf)], "inputs": inputs.digests,
            "source": _source(), "outputs": _outputs(stage), "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "read", "export"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--shelf", type=Path, required=True)
    parser.add_argument("--shelf-sha")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=(*VARIANTS, "control"))
    parser.add_argument("--old", type=Path)
    parser.add_argument("--extended", type=Path)
    parser.add_argument("--paired", type=Path)
    a = parser.parse_args()
    data, shelf, out = map(check_unsealed, (a.data, a.shelf, a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.phase == "fit" and a.variant in VARIANTS:
        result = _fit(data, shelf, out, a.variant, a.shelf_sha)
        observed = {name: result[name] for name in ("variant", "queries", "keys", "mrr25", "recall", "usage")}
    elif a.phase == "read" and a.old and a.extended:
        result = _read_pair(data, shelf, a.old, a.extended, out, a.shelf_sha)
        observed = {name: result["reads"][name]["plain"]["metrics"]
                    for name in ("covered_row_ranking", "full_intervention")}
    elif a.phase == "export" and a.paired and a.variant in ("control", "extended"):
        observed = _export(data, shelf, a.paired, out, a.variant, a.shelf_sha)
    else:
        parser.error("fit needs --variant old|extended, read needs --old and --extended, "
                     "export needs --paired and --variant control|extended")
    print(json.dumps(observed), flush=True)


if __name__ == "__main__":
    main()
