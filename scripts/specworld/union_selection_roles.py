"""Publish the guarded plateau-selection families outside V4 fit and source calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.specworld.union_family_routes import FOLDS, SCAFFOLD_SHA256, SCAFFOLDS
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import OUT as ROUTES

FORMAT = "casmi.specworld.union-v4-selection-roles.v1"
OUT = Path("tmp/ranker_union_20261128/selection-roles")
SELECTION = Path("tmp/iso_rag_20261124/selection")
SELECTION_SHA256 = "3b16a288f8700935fb45e8343400a01364c56f3c209f3d769586eebb4b687c05"
SELECTED_OWNERS = 134


def project(
    reserve: pl.DataFrame,
    scaffolds: pl.DataFrame,
    fit: pl.DataFrame,
    scans: pl.DataFrame,
    copy_veto_rows: np.ndarray,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Keep signed selection owners whose families appear in neither fit nor calibration."""
    witnessed = (
        reserve.join(scaffolds.cast({"mol_id": reserve.schema["mol_id"]}), on="mol_id",
                     how="left", validate="1:1")
        .with_columns(
            pl.col("mol_id").cast(pl.Int64),
            family=pl.when(pl.col("scaffold") != "")
            .then(pl.concat_str(pl.lit("murcko:"), "scaffold"))
            .otherwise(pl.concat_str(pl.lit("acyclic:"), "metric_key")),
        )
    )
    if (witnessed["scaffold"].null_count() or not reserve["metric_key"].is_unique().all()
            or not reserve["qid"].is_unique().all()):
        raise ValueError("invalid selection/calibration identity or scaffold witness")
    selection = witnessed.filter(lane="selection")
    calibration = witnessed.filter(lane="calibration")
    if selection.is_empty() or calibration.is_empty() or len(selection) + len(calibration) != len(reserve):
        raise ValueError("the guarded reserve needs both named lanes")
    if (selection["metric_key"].is_in(fit["metric_key"].implode()).any()
            or selection["mol_id"].is_in(fit["qid"].implode()).any()
            or selection["component"].is_in(calibration["component"].implode()).any()):
        raise ValueError("signed reserve identity or acquisition component crosses roles")

    fit_shared = selection["family"].is_in(fit["family"].unique().implode())
    calibration_shared = selection["family"].is_in(calibration["family"].unique().implode())
    selected = selection.filter(~(fit_shared | calibration_shared)).sort("mol_id")
    if selected.is_empty() or selected["spectra"].list.len().min() < 1:
        raise ValueError("no competitive plateau reserve with signed physical spectra")

    physical = (
        selected.select("mol_id", spec_row="spectra").explode("spec_row", empty_as_null=False)
        .join(scans, on=["mol_id", "spec_row"], how="left", validate="1:1", maintain_order="left")
    )
    if (physical["spec_id"].null_count() or physical["spec_row"].n_unique() != len(physical)
            or not physical["kept_for_lane"].fill_null(False).all()
            or physical["fit_copy"].fill_null(True).any()
            or not np.isin(physical["spec_row"].to_numpy(), copy_veto_rows).all()):
        raise ValueError("a plateau query scan lacks its copy-veto and physical identity witnesses")
    scan_ids = physical.group_by("mol_id", maintain_order=True).agg(spec_ids=pl.col("spec_id"))

    keys = selected.select(
        pl.col("mol_id").alias("qid"), "metric_key",
        group=pl.concat_str(pl.lit("reserve:"), "component"),
        family="family", fold=pl.lit(FOLDS, dtype=pl.UInt8),
    )
    queries = selected.select("mol_id", "spectra", reserve_qid="qid").join(
        scan_ids, on="mol_id", validate="1:1", maintain_order="left",
    ).rename({"mol_id": "qid"})
    return keys, queries, {
        "selection_owners": len(selection), "calibration_owners": len(calibration),
        "selection_shared_fit_family": int(fit_shared.sum()),
        "selection_shared_calibration_family": int(calibration_shared.sum()),
        "owners": len(keys), "families": keys["family"].n_unique(),
        "formulas": selected["formula"].n_unique(), "scans": len(physical),
    }


def build(data: Path, stage: Path) -> dict:
    selection_dir = data / SELECTION
    selection_path = selection_dir / "manifest.json"
    routes_dir = data / ROUTES
    routes_path = routes_dir / "manifest.json"
    scaffold_path = data / SCAFFOLDS
    bindings = {
        "family_routes": receipt.file_digest(routes_path),
        "selection_manifest": receipt.file_digest(selection_path),
        "scaffolds": receipt.file_digest(scaffold_path),
    }
    if (bindings["selection_manifest"]["sha256"] != SELECTION_SHA256
            or bindings["scaffolds"]["sha256"] != SCAFFOLD_SHA256):
        raise ValueError("pinned selection or scaffold source changed")
    routes = json.loads(routes_path.read_text())
    selection = json.loads(selection_path.read_text())
    if (routes["format"] != ROUTE_FORMAT or any(routes["overlap"].values())
            or any(routes["inherited_v4_overlap"].values())
            or routes["inputs"]["scaffolds"] != bindings["scaffolds"]
            or selection["format"] != "iso-rag-selection-v1"):
        raise ValueError("V4 family and selection receipts are incompatible")

    sources = {
        "family_keys": (routes_dir / "keys.parquet", routes["outputs"]["keys.parquet"]),
        **{name: (selection_dir / file, selection["outputs"][file]) for name, file in (
            ("selection_roster", "roster.parquet"), ("selection_scan_decisions", "scan-decisions.parquet"),
            ("selection_copy_veto", "reserved-copy-rows.npy"),
        )},
    }
    for name, (path, expected) in sources.items():
        bindings[name] = receipt.file_digest(path)
        if bindings[name] != expected:
            raise ValueError(f"input content changed for {name}")

    reserve = pl.read_parquet(sources["selection_roster"][0],
                              columns=["qid", "mol_id", "metric_key", "formula", "spectra", "component", "lane"])
    scaffolds = pl.read_parquet(scaffold_path, columns=["mol_id", "scaffold"])
    fit = pl.read_parquet(sources["family_keys"][0], columns=["qid", "metric_key", "family"])
    scans = pl.read_parquet(sources["selection_scan_decisions"][0],
                            columns=["mol_id", "spec_row", "spec_id", "kept_for_lane", "fit_copy"])
    copy_veto = np.load(sources["selection_copy_veto"][0], allow_pickle=False)
    keys, queries, counts = project(reserve, scaffolds, fit, scans, copy_veto)
    if counts["owners"] != SELECTED_OWNERS or len(fit) != routes["counts"]["owners"]:
        raise ValueError("plateau reserve or parent V4 role count changed")
    tables = {"keys.parquet": keys, "queries.parquet": queries}
    for name, table in tables.items():
        table.write_parquet(stage / name)
    return {
        "format": FORMAT, "fold": FOLDS, "counts": counts,
        "scope": "plateau selection outside all V4 fit and v7 calibration families",
        "qid": "signed corpus mol_id",
        "spectra": "row indices in the signed corpus spectrum store, with aligned physical spec_ids",
        "inputs": bindings, "outputs": {name: receipt.file_digest(stage / name) for name in tables},
        "source": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp)
        with usage.Scope() as scope:
            report = build(args.data, stage)
        receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
        stage.rename(out)
    print(json.dumps(report["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
