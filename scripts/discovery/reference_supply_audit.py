"""Resolve the old COCONUT primary cohort through a public-identifier-only join."""

import hashlib
import io
import json
import mmap
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from casmi import usage
from scripts.discovery import reference_supply as profile

PIN = "7cad362d07b606bddc38e22be9541118c5a338e8e1d82824ebcb740df35f5d6b"
PATH = profile.ROOT
RAW = Path("data/raw/coconut/coconut_csv-10-2026.csv")
PROVENANCE = ("source_organism_curated", "reference_doi")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore():
    path = PATH / "supply.json"
    if digest(path) != PIN:
        raise ValueError("changed public profile")
    manifest = json.loads(path.read_bytes())
    if digest(profile.__file__) != manifest["script"]:
        raise ValueError("changed reader")
    d = manifest["receipts"]
    tail = profile.fetch(profile.SIZE - profile.FOOTER, profile.SIZE, [])
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail))
    receipts = []
    sparse = mmap.mmap(-1, profile.SIZE)
    for r in d:
        lo = r["offset"]
        data = tail if lo == profile.SIZE - profile.FOOTER else profile.fetch(lo, lo + r["size"], receipts)
        if hashlib.sha256(data).hexdigest() != r["sha"]:
            raise ValueError("upstream sample changed")
        sparse[lo : lo + len(data)] = data
    extra = []
    for k in PROVENANCE:
        c = meta.row_group(0).column(meta.schema.names.index(k))
        if c.path_in_schema != k:
            raise ValueError("wrong field")
        lo = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        data = profile.fetch(lo, lo + c.total_compressed_size, extra)
        sparse[lo : lo + len(data)] = data
    reader = pq.ParquetFile(sparse, metadata=meta)
    fields = list(profile.FIELDS + PROVENANCE)
    frame = pl.from_arrow(reader.read_row_group(0, columns=fields, use_threads=False))
    valid = (
        (pl.col("source_db") == "COCONUT")
        & (pl.col("all_sources") == "COCONUT")
        & pl.col("license_tier").is_in(["CC BY 4.0", "CC0"])
    )

    def present(field):
        return ~pl.col(field).fill_null("").str.strip_chars().str.to_lowercase().is_in(
            ["", "na", "n.a.", "none", "unknown", "not available", "nan", "null", "unresolved"]
        )

    result = frame.filter(valid).select(
        "inchikey",
        "mw",
        "kingdom",
        ik14=pl.col("inchikey").str.head(14),
        neutral=pl.col("inchikey").str.ends_with("-N"),
        organism=present(PROVENANCE[0]),
        doi=pl.col(PROVENANCE[1]).fill_null("").str.contains(r"10\.\d{4,9}/"),
    )
    if result.is_empty():
        raise ValueError("unsupported provenance")
    return result, extra


def local(keys):
    db = pq.ParquetFile("data/db/structures.parquet")
    batches = db.iter_batches(
        batch_size=262144, columns=["ik14", "in_coconut", "in_lotus", "in_pubchem"], use_threads=False
    )
    hits = pl.concat([pl.from_arrow(t).filter(pl.col("ik14").is_in(keys)) for t in batches])
    col = ["standard_inchi_key", "formal_charge", "molecular_formula"]
    source = csv.open_csv(
        RAW,
        read_options=csv.ReadOptions(block_size=2**22, use_threads=False),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(include_columns=col, column_types=dict.fromkeys(col, pa.string())),
    )

    def select(t):
        return (
            pl.from_arrow(t).with_columns(ik14=pl.col(col[0]).str.head(14)).filter(pl.col("ik14").is_in(keys))
        )

    raw = pl.concat([select(t) for t in source])
    fresh = raw.group_by("ik14").agg(in_raw=pl.lit(True), charge=(pl.col("formal_charge") != "0").any())
    aliases = pl.read_parquet("data/library_open_v2/structures.parquet", columns=["key", "train_ik14s"])
    lib = (
        pl.concat([aliases["key"], aliases["train_ik14s"].explode(empty_as_null=False)]).drop_nulls().unique()
    )
    return hits.with_columns(db=pl.lit(True)), fresh, lib


def counts(t):
    flags = [
        "neutral",
        "organism",
        "doi",
        "in_raw",
        "charge",
        "lib",
        "in_coconut",
        "in_pubchem",
        "in_lotus",
        "db",
    ]
    return dict(
        rows=t.height, keys=t["ik14"].n_unique(), **{k: t.filter(pl.col(k))["ik14"].n_unique() for k in flags}
    )


def main():
    x, extra = restore()
    db, fresh, lib = local(x["ik14"].unique().implode())
    x = (
        x.join(db, on="ik14", how="left", validate="m:1")
        .join(fresh, on="ik14", how="left", validate="m:1")
        .with_columns(db=pl.col("db").fill_null(False), lib=pl.col("ik14").is_in(lib.implode()))
    )
    sample = PATH / "coconut.parquet"
    with sample.open("xb") as f:
        x.write_parquet(f)
    plant = x.filter((pl.col("kingdom") == "plant") & pl.col("mw").is_between(100, 800))
    extra_plant = plant.filter(~pl.col("db") & ~pl.col("lib"))
    data = dict(
        all=counts(x),
        plant=counts(plant),
        common=counts(plant.filter(pl.col("db"))),
        missing=counts(extra_plant),
        neutral_missing=counts(extra_plant.filter(pl.col("neutral"))),
    )
    print(data, flush=True)
    return dict(profile=PIN, extra=extra, sample=digest(sample), data=data)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = main()
    result.update(script=digest(__file__), process=usage.process(), scope=scope.report())
    path = PATH / "provenance.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2)
    print(digest(path), result["process"], result["scope"])
