"""Production-only measured inventory. No local grade, role-specific data or query metadata."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import prospective_frame
from scripts.discovery import reference_portable_stage as stage
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_production_20261212")
RAW = Path("data/raw/competition/train.parquet")
TRAIN = "d4cdfca99986768f6fc95bad56041a44716f072d0a488ab0af05bca98d0d917c"
base = stage.mask.clean
b4 = stage.mask.contradiction
LIB = base.LIB
PINS = {
    **{
        p: base.PINS[p]
        for p in (LIB.parent / "library.json", LIB / "meta.parquet", LIB.parent / "structures.parquet")
    },
    **{p: pin for p, pin in b4.EXTRA.items() if p.parent == b4.B4},
}


def verify():
    require(
        prospective_frame.physical_digest(RAW) == (TRAIN, 2998584255), "changed raw competition measurements"
    )
    for path, pin in PINS.items():
        require(path.resolve() == path.absolute() and digest(path) == pin, f"changed public input {path}")
    report = json.loads((b4.B4 / "build_report.json").read_text())
    require(
        all(
            report[k] == 0
            for k in (
                "v4_leak_check",
                "h2_mask_leak_check",
                "h2_alias_closure_leak_check",
                "contradictory_scan_leak_check",
            )
        ),
        "unclean measurement source",
    )
    doc = json.loads((LIB.parent / "library.json").read_text())
    require(
        doc["first_added_row"] == base.ROW
        and doc["first_new_mol_id"] == base.PREFIX
        and doc["provenance_audit"]["hmdb"]["refused"]["nist_origin"] > 0,
        "unbound source manifest",
    )


def roster():
    verify()
    fields = ["scan_id", "mol_id", "lib", "domain", "adduct"]
    vetted = pl.scan_parquet(b4.B4 / "scan_meta.parquet").select(fields)
    raw = pl.scan_parquet(LIB / "meta.parquet").with_row_index("scan_id")
    records = raw.join(vetted, on=fields, how="inner", validate="1:1").collect()
    require(
        len(records) == 1547387 and records["high_res"].all() and records["mol_id"].n_unique() == 242552,
        "B4 source alignment",
    )
    names = records["lib"].unique().sort().to_list()
    require(
        not any(any(s in nm.lower() for s in ("nist", "proprietary", "vendor")) for nm in names),
        "closed source name",
    )
    mode = stage.issued.match.modes(records["mode"])
    pos = records["adduct"].str.ends_with("+").fill_null(False).to_numpy()
    neg = records["adduct"].str.ends_with("-").fill_null(False).to_numpy()
    coherent = ((mode > 0) & pos) | ((mode < 0) & neg)
    active = (
        coherent
        & (records["adduct_id"].to_numpy() >= 0)
        & (records["lib"].to_numpy() != "gnps-multiplex_ext")
    )
    scans = records.filter(active).sort("precursor_mz", "scan_id")
    original = scans.filter(pl.col("scan_id") < base.ROW)
    source = (
        pl.scan_parquet(RAW).select("ingest_lib", "ionization_mode", "precursor_mz").with_row_index("spec_id")
    )
    checked = (
        original.lazy()
        .select("spec_id", "lib", "mode", "precursor_mz")
        .join(source, on="spec_id", how="left", validate="1:1")
        .select(
            (pl.col("lib") == pl.col("ingest_lib")).sum().alias("origin"),
            (pl.col("mode") == pl.col("ionization_mode")).sum().alias("mode"),
            (pl.col("precursor_mz") == pl.col("precursor_mz_right")).sum().alias("mass"),
        )
        .collect()
        .row(0)
    )
    print("source", len(original), checked, flush=True)
    require(checked == (len(original),) * 3, "raw observation mismatch")
    owners = base.owners().select("mol_id", "smiles")
    canonical = owners.join(
        chem.MetricKeys().held(owners["smiles"]),
        on="smiles",
        how="left",
        validate="m:1",
        maintain_order="left",
    )["key"].cast(pl.String)
    require(
        not canonical.null_count() and canonical.str.contains(r"^[A-Z]{14}$").all(), "uncertified identities"
    )
    keys = canonical.to_numpy().astype("S14")[scans["mol_id"].to_numpy()]
    stats = dict(
        scans=len(scans),
        owners=scans["mol_id"].n_unique(),
        keys=len(np.unique(keys)),
        sources=dict(scans.group_by("lib").len().sort("lib").iter_rows()),
        n_peaks=int(scans["n_peaks"].sum()),
        original=len(original),
        measurements=sha(scans["scan_id"].to_numpy()),
        canonical=sha(keys),
    )
    print(stats, usage.process(), flush=True)
    return scans, keys, stats


if __name__ == "__main__":
    with usage.Scope() as scope:
        scans, keys, stats = roster()
        stage.metadata(scans, keys, True)
    print(scope.report(), usage.process())
