"""Opaque exposed pilot only. Use the frozen v13 overlay for scan and reference conversion."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from casmi import usage
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

from .. import prospective
from ..v13.v13_domain_data import OVERLAY, check, publish, sha

ROOT = Path("data/tmp/discovery_cross_v13_20261212")
TEST = ROOT / "test"
ASSETS = Path("data/kaggle/assets/data")
INDEX = OVERLAY / "data/analog_reference"
PIN = "8e63cdd28de8edad1666bf800fb717a62c3a34cceef095080dbf177b5e6176c2"
DB = ASSETS / "db/structures.parquet"
PROFILE = 12


def source():
    import duckdb

    from casmi.data import test_set
    from casmi.eval.candidates import query_masses, window_buckets

    raw = pl.read_parquet(prospective.load(PIN))
    tims = pl.col("instrument_type").str.to_lowercase().eq("timstof").fill_null(False)
    raw = raw.filter(tims.all().over("molecule_id"))
    assert raw["molecule_id"].n_unique() == 738
    ROOT.mkdir(exist_ok=True)
    raw.write_parquet(ROOT / "tims.parquet")
    with (
        patch.object(test_set, "CORPUS", ASSETS / "corpus"),
        patch.object(sys, "argv", ["convert", "--src", str(ROOT / "tims.parquet"), "--out", str(TEST)]),
    ):
        test_set.main()
    q = read_queries(TEST / "queries.parquet")
    qs = SpectrumStore(TEST / "spectra_store")
    m = query_masses(q, qs.meta.select("adduct", "precursor_mz"))
    m.write_parquet(ROOT / "masses.parquet")
    w = window_buckets(
        m.with_columns(lo=pl.col("query_mass") * (1 - 1e-5), hi=pl.col("query_mass") * (1 + 1e-5))
    )
    with duckdb.connect(config={"threads": 4}) as con:
        con.register("windows_", w.to_arrow())
        counts = con.execute(f"""SELECT qid,count(*) n FROM read_parquet('{DB}') d JOIN windows_ w
            ON CAST(floor(d.mono * 100) AS BIGINT) = w.bucket WHERE d.mono BETWEEN w.lo AND w.hi
            GROUP BY qid ORDER BY qid""").pl()
    q = q.join(counts, on="qid", how="left").with_columns(pl.col("n").fill_null(0)).sort("qid")
    q.write_parquet(ROOT / "query.parquet")
    assert len(q) == 730
    return dict(
        panel=PIN,
        owners=len(q),
        scans=q["spectra"].list.len().sum(),
        rows=q["n"].sum(),
        pairs=(q["n"] * q["spectra"].list.len()).sum(),
        max_rows=q["n"].max(),
        queries=sha(ROOT / "query.parquet"),
        masses=sha(ROOT / "masses.parquet"),
        store={p.name: sha(p) for p in (TEST / "spectra_store").iterdir()},
        code=sha(__file__),
    )


def analog(mode, pin):
    from casmi import analogs

    src = json.loads(check(ROOT / "source.json", pin).read_text())
    q = pl.read_parquet(check(ROOT / "query.parquet", src["queries"]))
    q = q.head(PROFILE) if mode == "profile" else q.slice(PROFILE)
    store = SpectrumStore(TEST / "spectra_store")
    assert analogs.index_ready(INDEX, np.ones(len(SpectrumStore(ASSETS / "corpus/spectra_store")), bool))
    hits = analogs.search_analogs(q.select("qid", "spectra"), store, INDEX, 4, rows=True)
    out = ROOT / f"{mode}.parquet"
    hits.write_parquet(out)
    return dict(
        parent=pin,
        hits=sha(out),
        owners=len(q),
        scans=q["spectra"].list.len().sum(),
        rows=len(hits),
        code=sha(__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("source", "profile", "remaining"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    assert Path(usage.__file__).resolve().is_relative_to(OVERLAY.resolve())
    with usage.Scope() as scope:
        data = source() if args.mode == "source" else analog(args.mode, args.pin)
    print(data, flush=True)
    publish(ROOT / f"{args.mode}.json", scope, **data)
