"""Publish the W1 measurement file separately from the acquisition-veto sidecar."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked

DATA = Path("data")
ROOT = DATA / "tmp/discovery_system_queries_20261211"
QUERY = "query/test.parquet"
DOMAINS = "custody/domains.parquet"
STORE = DATA / "corpus/spectra_store"
QUERIES_SHA = "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f"
META_SHA = "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790"


def order_digest(owner_ids):
    return hashlib.sha256("\n".join(owner_ids).encode()).hexdigest()


def roster(raw, names, queries):
    """Intersect signed W1 identifiers with the signed raw roster, without reading class columns."""
    from scripts.v33.masked_policy import opaque

    ids = raw["molecule_id"].unique(maintain_order=True)
    require(ids.is_sorted() and not ids.null_count(), "unexpected owner order")
    owners = (
        names.with_columns(pl.Series("molecule_id", [opaque(uid) for uid in names["uid"]]))
        .filter(pl.col("molecule_id").is_in(ids.implode()))
        .select("molecule_id", mol_id=pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64))
        .sort("molecule_id")
        .join(queries, on="mol_id", how="left", validate="1:1", maintain_order="left")
    )
    require(
        owners["molecule_id"].equals(ids)
        and not owners["spectra"].null_count()
        and (owners["spectra"].list.len() > 0).all(),
        "missing owner mapping",
    )
    scans = owners.explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    require(
        scans["molecule_id"].equals(raw["molecule_id"])
        and not scans["scan"].null_count()
        and scans["scan"].n_unique() == len(raw)
        and raw["spectrum_id"].to_list() == [f"r{i}" for i in range(len(raw))],
        "scan order or multiplicity",
    )
    return scans


def verify(raw, scans, metadata, read):
    """Verify every selected measurement against the original indexed arrays, including energies."""
    rows = scans["scan"].to_numpy()
    require(
        scans["scan"].equals(metadata["scan"])
        and scans["mol_id"].equals(metadata["mol_id"])
        and metadata["precursor_mz"].equals(raw["precursor_mz"])
        and metadata["adduct"].equals(raw["adduct"])
        and metadata["domain"].equals(raw["instrument_type"]),
        "scan metadata mismatch",
    )
    off = read("peak_off")
    require(rows.min() >= 0 and rows.max() + 1 < len(off), "scan index")
    start = off[rows]
    lengths = off[rows + 1] - start
    require(
        (lengths > 0).all() and np.array_equal(lengths, metadata["n_peaks"].to_numpy()),
        "peak counts",
    )
    positions = np.arange(lengths.sum()) + np.repeat(start - (lengths.cumsum() - lengths), lengths)
    for col, key in (("ms2_mzs", "mz"), ("ms2_normalized_intensities", "intensity")):
        values = raw[col].explode(empty_as_null=False).to_numpy()
        require(
            np.array_equal(lengths, raw[col].list.len().to_numpy())
            and np.isfinite(values).all()
            and np.array_equal(values, read(key)[positions]),
            f"{key} mismatch",
        )
    ce = read("ce")[rows].astype(np.float64)
    energies = [v[np.isfinite(v) & (v >= 0)].tolist() or None for v in ce]
    require(energies == raw["collision_energy_ev"].to_list(), "collision energy mismatch")
    return len(positions)


def domains(raw, libraries):
    """One union over all scans per owner, using the original far-panel naming rule."""
    from scripts.discovery.far_proposer_source import family

    require(len(raw) == len(libraries) and all(libraries), "missing source")
    table = (
        raw.select("molecule_id", "instrument_type")
        .with_columns(libraries.alias("lib"))
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("lib").unique().sort(), pl.col("instrument_type").unique().sort())
    )
    tags = [sorted({family(s) for s in names}) for names in table["lib"].to_list()]
    return table.with_columns(pl.Series("source", tags))


def measured(raw, schema):
    from scripts.discovery.far_panel import OBS, identifier

    query = raw.select("spectrum_id", "molecule_id", *OBS.values()).with_columns(
        pl.Series("spectrum_id", [identifier("scan/" + s) for s in raw["spectrum_id"]])
    )
    require(query.schema == schema and query["spectrum_id"].n_unique() == len(raw), "schema or ID drift")
    return query


def build():
    from scripts.discovery.far_panel_release import BUNDLE
    from scripts.discovery.far_panel_scope import RELEASE
    from scripts.discovery.prepare_blind import RAW, RAW_SHA, read
    from scripts.v33.masked_policy import PANEL

    far = json.loads(checked(BUNDLE / "release.json", RELEASE).read_bytes())
    schema = pl.read_parquet_schema(checked(BUNDLE / QUERY, far["outputs"][QUERY]["sha256"]))
    raw = pl.read_parquet(checked(RAW / "test.parquet", RAW_SHA))
    require(len(raw) == 2053 and raw["molecule_id"].n_unique() == 845, "W1 count")
    names = pl.read_parquet(
        checked(DATA / "tmp/reach_vs_order_20261211/panel.parquet", PANEL), columns=["uid"]
    )
    queries = pl.read_parquet(
        checked(DATA / "splits/queries.parquet", QUERIES_SHA), columns=["mol_id", "spectra"]
    )
    scans = roster(raw, names, queries)
    ids = scans["scan"].cast(pl.UInt32)
    metadata = (
        pl.scan_parquet(checked(STORE / "meta.parquet", META_SHA), row_index_name="scan")
        .filter(pl.col("scan").is_in(ids.implode()))
        .select("scan", "mol_id", "lib", "domain", "adduct", "n_peaks", "precursor_mz")
        .collect()
        .sort("scan")
    )
    require(len(metadata) == len(scans), "incomplete provenance")
    metadata = metadata[np.searchsorted(metadata["scan"].to_numpy(), ids.to_numpy())]
    peaks = verify(raw, scans, metadata, lambda name: read(STORE, name))
    query = measured(raw, schema)
    labels = domains(raw, metadata["lib"])
    owners = query["molecule_id"].unique(maintain_order=True)
    require(labels["molecule_id"].equals(owners), "domain ordering")
    report = {
        "inputs": {"raw": RAW_SHA, "panel": PANEL, "queries": QUERIES_SHA, "meta": META_SHA, "far": RELEASE},
        "order_sha256": order_digest(owners),
        "owners": len(owners),
        "scans": len(query),
        "peaks": peaks,
        "groups": labels["source"].n_unique(),
        "multi_source": int((labels["source"].list.len() > 1).sum()),
        "allow_promotion": False,
    }
    return {QUERY: query, DOMAINS: labels}, report


def main():
    require(not ROOT.exists(), "already published")
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=ROOT.parent, prefix=".system-") as folder:
        files, report = build()
        stage = Path(folder) / "release"
        for name, frame in files.items():
            dest = stage / name
            dest.parent.mkdir(parents=True)
            frame.write_parquet(dest)
            require(frame.equals(pl.read_parquet(dest)), "changed serialization")
        report.update(
            outputs={name: receipt.file_digest(stage / name) for name in files},
            script=receipt.file_digest(Path(__file__)),
            process=usage.process(),
            usage=scope.report(),
        )
        receipt.write(stage / "release.json", report)
        stage.rename(ROOT)
    print(report, receipt.file_digest(ROOT / "release.json"))


if __name__ == "__main__":
    main()
