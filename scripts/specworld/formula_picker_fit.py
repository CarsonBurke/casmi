"""Refit the deployed formula posterior on a signed V4 fold complement.

The candidate geometry and deterministic spectrum features come from the
original formula posterior. Both its coefficient-fit and model-selection
owners are restricted before reading formula targets. The resulting full.txt
and manifest use the stock raw-scan predictor's format.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_fit_features import PPM
from scripts.editsearch.c3_formula_fit_inputs import FORMAT as ROSTER_FORMAT
from scripts.editsearch.c3_formula_fit_read import (
    FEATURE_FORMAT,
    FIT_FORMAT,
    FIT_POOLS,
    GROUP,
    KEY,
    MAX_ROUNDS,
    MODEL_PARAMS,
    PATIENCE,
    _assert_geometry,
    _feature_sets,
    _label,
    _learn,
)
from scripts.specworld.union_family_routes import COPY_RECEIPT_SHA256, FOLDS, SCAFFOLD_SHA256
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import OUT as ROUTE_ROOT
from scripts.specworld.union_selection_roles import FORMAT as PLATEAU_FORMAT
from scripts.specworld.union_selection_roles import OUT as PLATEAU_ROOT
from scripts.specworld.union_selection_roles import SELECTED_OWNERS, SELECTION_SHA256

DOSE_FORMAT = "casmi-specworld-formula-picker-complement-v1"
ARCHIVE = Path("tmp/c3_formula_fit_20261125")
ROLES = ["qid", "metric_key", "group", "family", "fold"]


def admitted_roles(receipts: pl.DataFrame, routes: pl.DataFrame, plateau: pl.DataFrame, held_fold: int) -> pl.DataFrame:
    """Preserve the archived supervision split inside the active complement."""
    _assert_geometry(receipts, ["qid"], "Formula archive owner roles")
    _assert_geometry(routes, ["qid"], "V4 owner roles")
    _assert_geometry(plateau, ["qid"], "Plateau owner roles")
    if (set(receipts["pool"].unique()) != set(FIT_POOLS) or held_fold not in set(routes["fold"].unique())
            or any(routes.select(ROLES).null_count().row(0)) or any(plateau.select(ROLES).null_count().row(0))):
        raise ValueError("incomplete archived, V4, or plateau formula roles")
    assigned = receipts.join(routes.select(ROLES), on="qid", how="left", validate="1:1")
    if any(assigned.null_count().row(0)):
        raise ValueError("archived formula fitting owner lacks a signed V4 role")
    allowed = pl.col("fold") != held_fold
    for col in ("qid", "metric_key", "group", "family"):
        allowed &= ~pl.col(col).is_in(plateau[col].unique().implode())
    held = routes.filter(pl.col("fold") == held_fold)
    admitted = assigned.filter(allowed).sort(*GROUP)
    train, select = (admitted.filter(pool=pool) for pool in FIT_POOLS)
    if train.is_empty() or select.is_empty():
        raise ValueError("both formula learning and selection need admitted owners")
    for col in ("group", "family"):
        if (admitted[col].is_in(held[col].unique().implode()).any()
                or train[col].is_in(select[col].unique().implode()).any()):
            raise ValueError(f"formula fit, selection, or recipient fold leaks {col}")
    return admitted


def _signed_file(root: Path, stamp: dict, name: str) -> Path:
    return require_digest(check_unsealed(root / name), stamp["outputs"][name])


def _admit(data: Path, held_fold: int) -> tuple[pl.DataFrame, dict, dict]:
    archive = check_unsealed(data / ARCHIVE)
    roster_root, feature_root = archive / "roster", archive / "features"
    features, route, plateau = feature_root / "manifest.json", data / ROUTE_ROOT, data / PLATEAU_ROOT
    manifest_inputs = {name: check_unsealed(path) for name, path in {
        "features": features, "roster": roster_root / "manifest.json",
        "family_routes": route / "manifest.json", "plateau_roles": plateau / "manifest.json",
    }.items()}
    tape, roster, roles, hold = (read_json(path) for path in manifest_inputs.values())
    if (tape["config"]["format"] != FEATURE_FORMAT or tape["config"]["ppm"] != PPM
            or "isotope_base" in tape["inputs"] or "drift_base" in tape["inputs"] or "competition_base" in tape["inputs"]
            or roster["config"]["format"] != ROSTER_FORMAT
            or tape["inputs"]["roster"] != receipt.file_digest(manifest_inputs["roster"])):
        raise ValueError("the stock formula predictor requires its native, deterministic baseline tape")
    if (held_fold not in range(FOLDS) or roles["format"] != ROUTE_FORMAT or any(roles["overlap"].values())
            or any(roles["inherited_v4_overlap"].values())
            or roles["inputs"]["copy_manifest"]["sha256"] != COPY_RECEIPT_SHA256
            or roles["inputs"]["scaffolds"]["sha256"] != SCAFFOLD_SHA256
            or hold["format"] != PLATEAU_FORMAT or hold["fold"] != FOLDS
            or hold["counts"]["owners"] != SELECTED_OWNERS
            or hold["inputs"]["family_routes"] != receipt.file_digest(manifest_inputs["family_routes"])
            or hold["inputs"]["selection_manifest"]["sha256"] != SELECTION_SHA256):
        raise ValueError("formula training needs the signed family/copy and plateau-role receipts")
    file_inputs = {
        "archive_queries": _signed_file(roster_root, roster, "queries.parquet"),
        "archive_scans": _signed_file(roster_root, roster, "scans.parquet"),
        "right": _signed_file(feature_root, tape, "features-right.parquet"),
        "truths": _signed_file(feature_root, tape, "fit_truths.parquet"),
        "route_keys": _signed_file(route, roles, "keys.parquet"),
        "route_scans": _signed_file(route, roles, "routes.parquet"),
        "plateau_keys": _signed_file(plateau, hold, "keys.parquet"),
        "plateau_queries": _signed_file(plateau, hold, "queries.parquet"),
    }
    archived = pl.read_parquet(file_inputs["archive_queries"], columns=[*GROUP, "spectra"])
    v4 = pl.read_parquet(file_inputs["route_keys"], columns=ROLES)
    excluded = pl.read_parquet(file_inputs["plateau_keys"], columns=ROLES)
    if len(v4) != roles["counts"]["owners"] or len(excluded) != SELECTED_OWNERS:
        raise ValueError("signed formula roster counts changed")
    admitted = admitted_roles(archived.select(GROUP), v4, excluded, held_fold)
    expected = archived.join(admitted.select(GROUP), on=GROUP, how="semi").select("qid", "spectra").explode(
        "spectra", empty_as_null=False,
    ).rename({"spectra": "spectrum_row"})
    physical = (
        pl.read_parquet(file_inputs["archive_scans"], columns=["qid", "spectrum_row"])
        .join(admitted.select("qid"), on="qid", how="semi")
    )
    plateau_scans = pl.read_parquet(file_inputs["plateau_queries"], columns=["spectra"])["spectra"].explode(
        empty_as_null=True,
    )
    _assert_geometry(physical, ["spectrum_row"], "Admitted formula scans")
    if (not physical.sort("spectrum_row").equals(expected.sort("spectrum_row"))
            or physical["spectrum_row"].is_in(plateau_scans.implode()).any()):
        raise ValueError("the formula archive changed physical scans or overlaps plateau scans")
    owners = (
        pl.scan_parquet(file_inputs["route_scans"])
        .select(pl.col("scan").alias("spectrum_row"), pl.col("mol_id").alias("qid"), "fold")
        .join(physical.lazy(), on="spectrum_row", how="semi").collect()
    )
    if (len(owners) != len(physical) or owners["fold"].is_in([held_fold, FOLDS]).any()
            or not owners.select(physical.columns).sort("spectrum_row").equals(physical.sort("spectrum_row"))):
        raise ValueError("admitted formula spectra do not bind the exact owner and complement scan route")
    return admitted, file_inputs, manifest_inputs


def _training_views(right: Path, truth: Path, admitted: pl.DataFrame) -> tuple[dict, tuple[str, ...]]:
    roles = admitted.select(GROUP)
    if not set(FIT_POOLS).issubset(roles["pool"].unique()):
        raise ValueError("formula fit and selection both need signed roles")
    labels = (pl.scan_parquet(truth).select(KEY).join(roles.lazy(), on=GROUP, how="semi").collect())
    _assert_geometry(labels, GROUP, "Admitted formula labels")
    if labels["formula"].null_count() or not labels.select(GROUP).sort(GROUP).equals(roles.sort(GROUP)):
        raise ValueError("formula target rows differ from signed fit and selection owners")
    columns = _feature_sets(pl.read_parquet_schema(right))["full"]
    features = (
        pl.scan_parquet(right).select(*KEY, *columns)
        .join(roles.lazy(), on=GROUP, how="semi").collect().sort(*GROUP, "abs_ppm", "formula")
    )
    _assert_geometry(features, KEY, "Admitted formula hypotheses")
    train, select = (_label(features, labels, pool) for pool in FIT_POOLS)
    return {"fit": train.filter(pl.len().over(GROUP) > 1), "select": select}, columns


def fit(data: Path, held_fold: int, out: Path) -> dict:
    data, out = (check_unsealed(path) for path in (data, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        roles, inputs, manifests = _admit(data, held_fold)
        sides, columns = _training_views(inputs["right"], inputs["truths"], roles)
        threads = min(4, grant())
        selection_total = roles.filter(pool="select").height
        model, report = _learn(sides["fit"], sides["select"], columns, selection_total, threads)
        if report["rounds"] > MAX_ROUNDS - PATIENCE:
            raise RuntimeError(f"formula Recall@5 selection reached its budget before the patience window: {report}")
        model_path = stage / "full.txt"
        model.save_model(str(model_path))
        sha = receipt.file_digest(model_path)["sha256"]
        roles.write_parquet(stage / "roles.parquet")
        roles.select("group", "family").unique().sort("group", "family").with_columns(
            checkpoint=pl.lit(sha),
        ).write_parquet(stage / "ancestry.parquet")
        config = {
            "format": FIT_FORMAT, "recipe": DOSE_FORMAT, "held_fold": held_fold, "initializer": None,
            "fit": {"full": {"columns": list(columns), **report}}, "winner": "full", "params": MODEL_PARAMS,
            "max_rounds": MAX_ROUNDS, "patience": PATIENCE, "threads": threads, "mass_error_balance": False,
            "selection_total": selection_total, "training_total": len(roles) - selection_total,
            "selection_policy": "best covered-menu formula Recall@5 with full admitted denominator and patience",
            "posterior_scope": "conditional on the same native 20 ppm formula menu as the baseline",
        }
        result = receipt.receipt(manifests | inputs, config)
        result["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())}
        receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--held-fold", type=int, choices=range(FOLDS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = fit(args.data, args.held_fold, args.out)
    print(result["config"]["fit"], flush=True)


if __name__ == "__main__":
    main()
