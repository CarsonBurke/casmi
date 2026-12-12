"""Bounded chemistry-identifier census. No inputs from CASMI panels or submitted orders."""

import hashlib
import io
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import requests

from casmi import usage

ROOT = Path("data/tmp/discovery_reference_supply_20261212")
REV = "3542d95b8d0908f61aa35c4af57e44ca9c201c05"
URL = f"https://huggingface.co/datasets/ThorKl/theobroma/resolve/{REV}/data/compounds.parquet"
SIZE = 148893133
FOOTER = 358789
FIELDS = ("source_db", "kingdom", "license_tier", "all_sources", "mw", "inchikey")


def fetch(lo, hi, receipts):
    if not 0 <= lo < hi <= SIZE or sum(x["size"] for x in receipts) + hi - lo > 1_420_000:
        raise ValueError("metadata outside transfer budget")
    expected = f"bytes {lo}-{hi - 1}/{SIZE}"
    headers = {"Range": f"bytes={lo}-{hi - 1}", "Accept-Encoding": "identity"}
    with requests.get(URL, stream=True, headers=headers, timeout=9) as response:
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("upstream range or version mismatch")
        block = response.raw.read(hi - lo + 1)
    if len(block) != hi - lo:
        raise ValueError("incomplete response")
    receipts.append(dict(offset=lo, size=hi - lo, sha=hashlib.sha256(block).hexdigest()))
    return block


def identifiers():
    receipts = []
    tail = fetch(SIZE - FOOTER, SIZE, receipts)
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail))
    if meta.num_rows != 1132805 or meta.num_row_groups != 23:
        raise ValueError("different snapshot")
    chunks = {SIZE - FOOTER: tail}
    for field in FIELDS:
        c = meta.row_group(0).column(meta.schema.names.index(field))
        if c.path_in_schema != field:
            raise ValueError("column address drift")
        lo = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        chunks[lo] = fetch(lo, lo + c.total_compressed_size, receipts)
    # Parquet readers may request padding for old writers. Only explicit fields
    # are available. The anonymous mapping faults in just the pages written.
    import mmap

    sparse = mmap.mmap(-1, SIZE)
    for pos, chunk in chunks.items():
        sparse[pos : pos + len(chunk)] = chunk
    reader = pq.ParquetFile(sparse, metadata=meta)
    frame = pl.from_arrow(reader.read_row_group(0, columns=list(FIELDS), use_threads=False))
    return frame, receipts


# Positive source notation from the release manifest. No inferred restrictions
# treated as grants. Riskier tiers are left out even in this metadata screen.
ALLOWED = {
    "COCONUT",
    "COCONUT 2.0",
    "LOTUS",
    "NPAtlas",
    "NPASS",
    "NPASS 3.0",
    "FooDB",
    "MIBiG",
    "EMNPD",
    "MeFSAT",
    "CyanoMetDB",
    "NaturAr",
    "AMDB",
    "AfroDb",
    "SANCDB",
    "CMAUPv2",
    "ANPDB",
    "StreptomeDB",
    "MycoCentral",
    "Phyto4Health",
}
LICENSES = {"CC0", "CC0 1.0", "CC BY 4.0", "CC BY-NC 4.0"}


def mask(frame):
    known = pl.col("source_db").is_in(ALLOWED)
    licensed = pl.col("license_tier").is_in(LICENSES)
    sources = pl.col("all_sources").str.split("|")
    whole = sources.list.eval(pl.element().is_in(ALLOWED)).list.all()
    return frame.filter(known & licensed & whole & sources.list.contains(pl.col("source_db")))


def count(frame):
    return dict(
        rows=frame.height,
        keys=frame["ik14"].n_unique(),
        outside_db=frame.filter(~pl.col("db"))["ik14"].n_unique(),
        outside_both=frame.filter(~pl.col("db") & ~pl.col("lib"))["ik14"].n_unique(),
        extra_np=frame.filter(pl.col("db") & ~pl.col("np"))["ik14"].n_unique(),
    )


def summarize(frame, receipts):
    vocab = {name: sorted(frame[name].drop_nulls().unique().to_list()) for name in FIELDS[:3]}
    print(vocab, flush=True)
    approved = mask(frame)
    if approved.is_empty() or not approved["inchikey"].str.contains("^[A-Z]{14}-[A-Z]{10}-[A-Z]$").all():
        raise ValueError("no usable sample or malformed public identifier")
    approved = approved.with_columns(ik14=pl.col("inchikey").str.head(14))
    keys = approved["ik14"].unique().implode()
    db = (
        pl.scan_parquet("data/db/structures.parquet")
        .filter(pl.col("ik14").is_in(keys))
        .select("ik14", np=pl.col("in_coconut") | pl.col("in_lotus"), db=pl.lit(True))
        .collect(engine="streaming")
    )
    names = pl.read_parquet("data/library_open_v2/structures.parquet", columns=["key", "train_ik14s"])
    lib = pl.concat([names["key"], names["train_ik14s"].explode()]).drop_nulls().unique()
    x = approved.join(db, on="ik14", how="left", validate="m:1").with_columns(
        lib=pl.col("ik14").is_in(lib.implode()),
        db=pl.col("db").fill_null(False),
        np=pl.col("np").fill_null(False),
    )
    plant = x.filter(
        pl.col("kingdom").str.to_lowercase().is_in(["plant", "plantae", "plants"])
        & pl.col("mw").is_between(100, 800)
    )

    def breakdown(a):
        return {k: count(b) for (k,), b in a.partition_by("source_db", as_dict=True).items()}

    print(count(x), count(plant), flush=True)
    return dict(
        rows=frame.height,
        receipts=receipts,
        revision=REV,
        vocabulary=vocab,
        all=count(x),
        plant=count(plant),
        sources=breakdown(x),
        plant_sources=breakdown(plant),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        output = summarize(*identifiers())
    output.update(
        process=usage.process(),
        scope=scope.report(),
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "supply.json"
    with path.open("x") as f:
        json.dump(output, f, indent=2, sort_keys=True)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), output["process"], output["scope"])
