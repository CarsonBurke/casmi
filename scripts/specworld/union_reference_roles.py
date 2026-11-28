"""Freeze library-present, catalogue-present and generated training roles on signed V4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.splits import CLASS_MIX
from casmi.forward.refit import require_reference_prefix
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_library import KEY, acquisition_conditions, matched_pairs
from scripts.ceiling_audit.identifiability import versioned_ce
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_plateau_features import ROOT, _artifact, _read
from scripts.specworld.score_union_forward_v4 import RECIPIENT_SHA
from scripts.specworld.union_family_routes import COPY_RECEIPT_SHA256, FOLDS
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT

FORMAT = "casmi-union-reference-roles-v1"
ROUTE = "166df7f11aea7267e1d4d0eb927dbddfc3524ae36c2f94b8212c30a55d12828e"
C1_SCOPE = "independent_public_high_res_same_adduct_comparable_ce"
PRECISE_SCOPE = "independent_public_accurate_mz_same_adduct_comparable_ce"


def accurate_mz(data: Path, library: Path, inputs: Inputs) -> pl.Series:
    stamp = (library / "mz.npy").stat()
    version = data / "libmatch/store/k128" / f"mz.npy.{stamp.st_size}.{stamp.st_mtime_ns}"
    return pl.Series("accurate_mz", np.load(inputs.bind(version / "accurate.npy"), mmap_mode="r"))


def measured_reference_rows(meta: pl.DataFrame) -> pl.DataFrame:
    accurate = pl.col("high_res")
    if "accurate_mz" in meta.columns:
        accurate = accurate | pl.col("accurate_mz")
    return (meta.filter(accurate & ~pl.col("lib").str.starts_with("enveda") & ~pl.col("lib").eq("unknown"))
            .select(pl.col("spec_row").alias("ref_scan")))


def independent_references(scans: pl.DataFrame, query_bags: pl.DataFrame) -> pl.DataFrame:
    """Remove every recipient scan's component before admitting same-key references."""
    selected = query_bags.select("qid", pl.col("spectra").alias("scan")).explode("scan", empty_as_null=False)
    if selected.is_empty() or selected["scan"].n_unique() != len(selected) or selected.null_count().row(0) != (0, 0):
        raise ValueError("right-view recipients must have distinct signed physical acquisitions")
    exact = selected.join(scans.select("scan", "qid", "copy_root"), on=["scan", "qid"], validate="1:1")
    if len(exact) != len(selected):
        raise ValueError("right-view recipient acquisition does not belong to its signed V4 owner")
    seen = exact.select("copy_root").unique()
    # One representative of each independent reference acquisition component.
    return (scans.join(seen, on="copy_root", how="anti")
            .sort("qid", "scan").unique(["qid", "copy_root"], keep="first", maintain_order=True))


def assign_classes(owners: pl.DataFrame, eligible: pl.DataFrame) -> pl.DataFrame:
    """Select the C1 quota among physically eligible owners before any similarity scoring."""
    result = []
    for _, group in owners.partition_by("fold", as_dict=True, maintain_order=True).items():
        count = len(group)
        library, generated = round(count * CLASS_MIX["C1"]), round(count * CLASS_MIX["C3"])
        admits = (group.join(eligible.select("qid").unique(), on="qid", how="semi")
                  .sort(pl.col("qid").hash(seed=20261128), "qid").head(library).select("qid"))
        if len(admits) != library:
            raise ValueError("not enough physically independent C1 references for the declared class mixture")
        absent = (group.join(admits, on="qid", how="anti")
                  .sort(pl.col("qid").hash(seed=20261129), "qid").head(generated).select("qid"))
        result.append(group.with_columns(
            cls=pl.when(pl.col("qid").is_in(admits["qid"].implode())).then(pl.lit("C1"))
            .when(pl.col("qid").is_in(absent["qid"].implode())).then(pl.lit("C3")).otherwise(pl.lit("C2")),
        ))
    return pl.concat(result).sort("qid")


def comparable_references(
    data: Path, first: dict, scans: pl.DataFrame, queries: pl.DataFrame, eligible: pl.DataFrame, inputs: Inputs,
    *, accept_accurate: bool,
) -> pl.DataFrame:
    """Qualify only on physical acquisition conditions, before any spectral comparison."""
    library = check_unsealed(data / "library/spectra_store")
    meta = (pl.read_parquet(inputs.bind(library / "meta.parquet"),
                            columns=["spec_id", "mol_id", "lib", "high_res", "adduct", "mode", "precursor_mz"])
            .with_row_index("spec_row").cast({"spec_row": pl.Int64}))
    raw_meta = pl.read_parquet(inputs.bind(Path(first["raw"]) / "meta.parquet"), columns=["spec_id", "mol_id"])
    require_reference_prefix(raw_meta, meta.select("spec_id", "mol_id"))
    if accept_accurate:
        meta = meta.with_columns(accurate_mz(data, library, inputs))
    energy = versioned_ce(library, data, inputs)
    acquired = (queries.select("qid", condition_scan="spectra").explode("condition_scan", empty_as_null=False)
                .join(scans.select("qid", condition_scan="scan", condition_copy="copy_root"),
                      on=["qid", "condition_scan"], validate="1:1")
                .with_columns(peak_scan=pl.col("condition_scan"), peak_copy=pl.col("condition_copy")))
    measured = acquisition_conditions(meta, acquired, "condition_scan", energy)
    references = acquisition_conditions(meta, eligible.select("qid", "metric_key", ref_scan="scan", ref_copy="copy_root")
                                        .join(measured_reference_rows(meta), on="ref_scan", how="semi"), "ref_scan", energy)
    pairs = matched_pairs(eligible.select(KEY).unique(), measured, references)
    return eligible.join(pairs.select(*KEY, scan="ref_scan").unique(), on=[*KEY, "scan"], how="semi")


def build(data: Path, out: Path, *, accept_accurate: bool = False) -> dict:
    data, out = map(check_unsealed, (data, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    root = data / ROOT
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        route_path = root / "family-routes"
        routing = _read(inputs, route_path / "manifest.json", ROUTE)
        roster_path = root / "formula-recipients"
        first = _read(inputs, roster_path / "manifest.json", RECIPIENT_SHA)
        if (routing["format"] != ROUTE_FORMAT or any(routing["overlap"].values())
                or any(routing["inherited_v4_overlap"].values())
                or routing["inputs"]["copy_manifest"]["sha256"] != COPY_RECEIPT_SHA256
                or first["inputs"][str(route_path / "manifest.json")] != receipt.file_digest(route_path / "manifest.json")):
            raise ValueError("expected the same copy-closed reference and recipient routes")
        owners = pl.read_parquet(_artifact(inputs, route_path, routing, "keys.parquet"))
        scans = (pl.read_parquet(_artifact(inputs, route_path, routing, "routes.parquet"),
                                 columns=["scan", "mol_id", "copy_root", "fold", "metric_key"])
                 .rename({"mol_id": "qid"}))
        views = []
        for fold in range(FOLDS):
            name = f"fold{fold}.parquet"
            declaration = first["outputs"][name]
            part = pl.read_parquet(inputs.bind(roster_path / name, declaration["digest"]),
                                   columns=["qid", "spectra"])
            if not part["qid"].equals(owners.filter(pl.col("fold") == fold).sort("qid")["qid"]):
                raise ValueError("selected reference owners do not cover the exact held fold")
            views.append(part)
        queries = pl.concat(views)
        if len(scans) != routing["counts"]["scans"] or len(owners) != len(queries):
            raise ValueError("full V4 acquisition denominator changed")
        eligible = independent_references(scans, queries)
        comparable = comparable_references(data, first, scans, queries, eligible, inputs, accept_accurate=accept_accurate)
        counts = comparable.select("qid", "fold").unique().group_by("fold").len().sort("fold").to_dicts()
        print(json.dumps({"comparable_public_owners": counts}), flush=True)
        simulated = assign_classes(owners, comparable)
        c1 = simulated.filter(pl.col("cls") == "C1")
        same = comparable.join(c1.select("qid"), on="qid", how="semi")
        c3 = simulated.filter(pl.col("cls") == "C3").select("qid", "metric_key")
        stage = Path(scratch) / "roles"
        stage.mkdir()
        simulated.write_parquet(stage / "queries.parquet")
        same.write_parquet(stage / "c1-references.parquet")
        c3.write_parquet(stage / "c3-catalogue-mask.parquet")
        stats = simulated.group_by("fold", "cls").len().sort("fold", "cls").to_dicts()
        result = {"format": FORMAT, "class_mix": CLASS_MIX, "counts": stats, "owners": len(queries),
                  "right_scans": queries["spectra"].list.len().sum(), "v4_reference_scans": len(scans),
                  "independent_owners": eligible["qid"].n_unique(), "c1_eligible": comparable["qid"].n_unique(),
                  "c1_eligibility": PRECISE_SCOPE if accept_accurate else C1_SCOPE, "c1_reference_scans": len(same),
                  "strict_oof_truth_reference_support": 0, "inputs": inputs.digests,
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()},
                  "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accept-accurate", action="store_true", help="also admit the shared libmatch accurate-m/z records")
    print(json.dumps(build(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
