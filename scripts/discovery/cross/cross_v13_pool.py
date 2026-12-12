"""Stream the release DB join once. Replay native unguided chemistry by owner block."""

import argparse
import json
from unittest.mock import patch

import duckdb
import numpy as np
import polars as pl

from casmi import usage
from casmi.eval import candidates
from casmi.eval.pool import merge_generated
from casmi.generate import pipeline
from casmi.structure.featurise import ensure

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_source import ASSETS, DB, PROFILE, ROOT

SOURCE = "4efc02e9c5a28cb98d2451c04aabe29d4a1da9dc59b03bcb8b24c31125b30dd6"
STARTS = [0, *range(PROFILE, 730, 32)]


def tables():
    src = json.loads(check(ROOT / "source.json", SOURCE).read_text())
    return (
        pl.read_parquet(check(ROOT / "query.parquet", src["queries"])),
        pl.read_parquet(check(ROOT / "masses.parquet", src["masses"])),
    )


def bounds(m):
    return candidates.window_buckets(
        m.with_columns(lo=pl.col("query_mass") * (1 - 10e-6), hi=pl.col("query_mass") * (1 + 10e-6))
    )


def windows(m):
    w = bounds(m).with_columns(
        part=pl.Series(np.array(STARTS)[np.searchsorted(STARTS, bounds(m)["qid"], side="right") - 1])
    )
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as con:
        con.register("w", w.to_arrow())
        con.execute(f"""COPY (SELECT w.qid,w.part,d.* FROM read_parquet('{DB}') d JOIN w
            ON CAST(floor(d.mono * 100) AS BIGINT) = w.bucket WHERE d.mono BETWEEN w.lo AND w.hi)
            TO '{ROOT / "db"}' (FORMAT PARQUET, PARTITION_BY (part), ROW_GROUP_SIZE 32768)""")
    seeds = pipeline.find_seeds(m, 10, 4)
    seeds.write_parquet(ROOT / "seeds.parquet")
    print("seeds", len(seeds), flush=True)


def primary(q, m, start, stop):
    ids = pl.col("qid").is_between(start, stop - 1)
    subset = m.filter(ids)
    library = pl.read_parquet(
        ASSETS / "corpus/structures.parquet", columns=["mol_id", "smiles", "formula", "mass", "train_ik14s"]
    ).rename({"mass": "mono", "mol_id": "lib_mol_id"})
    db = pl.read_parquet(ROOT / "db" / f"part={start}" / "*.parquet", hive_partitioning=False)
    assert len(db) == q.filter(ids)["n"].sum()
    with duckdb.connect(config={"threads": 4}) as con:
        con.register("q", bounds(subset).to_arrow())
        con.register("lib", library.drop("train_ik14s").to_arrow())
        lib = con.execute("""SELECT q.qid,l.smiles,l.formula,l.mono,l.lib_mol_id FROM lib l JOIN q
            ON CAST(floor(l.mono * 100) AS BIGINT) = q.bucket WHERE l.mono BETWEEN q.lo AND q.hi""").pl()
    with patch.object(candidates, "retrieve", return_value=(db, lib)):
        c = candidates.build_candidates(subset, library, 10, threads=4)
    s = pl.scan_parquet(ROOT / "seeds.parquet").filter(ids).collect()
    with patch.object(pipeline, "find_seeds", return_value=s):
        g = pipeline.generate(subset, 10, 4)
    p = merge_generated(c.with_columns(is_true=pl.lit(False)), g, None, 4).drop("is_true")
    assert p["qid"].is_sorted() and not p.select("qid", "ik14").is_duplicated().any()
    return p


def emit(p, start, kind, scope, **parents):
    path = ROOT / f"{kind}-{start:03d}.parquet"
    p.write_parquet(path)
    print(path, len(p), flush=True)
    store = ensure(p["smiles"], ["fp", "molgraph"], workers=4)
    idx = path.with_suffix(".npy")
    np.save(idx, np.stack([store[k] for k in ("fp", "molgraph")]))
    publish(
        path.with_suffix(".json"),
        scope,
        source=SOURCE,
        code=sha(__file__),
        rows=len(p),
        pool=sha(path),
        addresses=sha(idx),
        **parents,
    )


def run(mode):
    q, m = tables()
    with usage.Scope() as scope:
        if mode == "profile":
            windows(m)
        for start, stop in zip(STARTS, [*STARTS[1:], 730], strict=True):
            if (start == 0) == (mode == "profile"):
                emit(primary(q, m, start, stop), start, "pool", scope)
    print(scope.report(), usage.process())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "remaining"))
    run(parser.parse_args().mode)
