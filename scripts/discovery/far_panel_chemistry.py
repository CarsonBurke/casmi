"""Complete the first availability census from shared, exact-drawing scaffold stores."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE, cached_values
from casmi.eval.transfer import checked
from scripts.discovery.far_panel import OPEN_SHA, PLAN, ROOT, SHARDS, VETO_SHA, qualify, summary
from scripts.discovery.lineage import CORPUS, DATA, SCAFFOLDS, SCAFFOLDS_SHA, base_inputs
from scripts.discovery.writer_offers import _signed
from scripts.v33.masked_policy import population

CENSUS = "e131cc68721d4d7aa1b7a3656acb5e71b4aa275d2388f8f6e194e4a963f3eb46"


def cache_missing(smiles):
    """Called by the shared value store once per uncached input drawing."""
    from scripts.bench.refit_rank_data import structure_chunk

    return [(core,) for core, _ in structure_chunk(smiles)]


def fill(q):
    from casmi.chem import morgan_cache

    i, *_ = base_inputs()
    corpus = pl.read_parquet(
        i.bind(CORPUS, _signed(i.roles["inputs"], CORPUS)), columns=["mol_id", "key", "smiles"]
    )
    stored = corpus.join(
        pl.read_parquet(checked(DATA / SCAFFOLDS, SCAFFOLDS_SHA)), on=["mol_id", "key"], validate="1:1"
    ).select("smiles", "scaffold")
    joined = q.join(stored, on="smiles", how="left", maintain_order="left", validate="m:1", suffix="_stored")
    check = (joined["scaffold"] != joined["scaffold_stored"]).fill_null(False)
    if check.any():
        raise ValueError("incompatible scaffold definitions")
    merged = joined.with_columns(pl.coalesce("scaffold", "scaffold_stored").alias("scaffold")).drop(
        "scaffold_stored"
    )
    missing = merged.filter(pl.col("scaffold").is_null() & pl.col("approved"))["smiles"]
    support = {"first_store": q["scaffold"].is_not_null().sum(), "extra_needed": len(missing)}
    if len(missing):
        cache = CACHE / "murcko_scaffolds_stereo_free"
        extra = cached_values(
            cache, missing.to_list(), cache_missing, {"scaffold": pl.String}, workers=1, chunk=256
        )
        merged = (
            merged.join(
                extra, on="smiles", how="left", maintain_order="left", validate="m:1", suffix="_extra"
            )
            .with_columns(pl.coalesce("scaffold", "scaffold_extra").alias("scaffold"))
            .drop("scaffold_extra")
        )
    old = population(DATA)
    previous = old.join(stored, on="smiles", how="left", validate="1:1")
    if previous["scaffold"].null_count():
        raise ValueError("missing previous scaffold")
    fp = morgan_cache().found(merged["smiles"])["smiles"]
    ready = pl.col("scaffold").is_not_null() & (pl.col("skeleton") > 0) & pl.col("smiles").is_in(fp.implode())
    family = (pl.col("scaffold") != "") & pl.col("scaffold").is_in(previous["scaffold"].implode())
    return merged.with_columns(
        ready.alias("complete"), family.fill_null(False).alias("old_scaffold")
    ), support


def main(census=CENSUS):
    scope = usage.Scope()
    source = json.loads(checked(ROOT / "census.json", census).read_bytes())
    if (source["plan"], source["quarantine"], source["fold"], source["open"]) != (
        PLAN,
        VETO_SHA,
        SHARDS,
        OPEN_SHA,
    ):
        raise ValueError("unbound inventory")
    rows = pl.read_parquet(checked(ROOT / "custody.parquet", source["custody"]["sha256"]))
    qualified, count = fill(rows)
    q = qualify(qualified)
    tables = summary(q)
    path = ROOT / "population.parquet"
    if path.exists():
        raise FileExistsError(path)
    q.write_parquet(path)
    record = {
        "census": census,
        "population": receipt.file_digest(path),
        "tables": tables,
        "coverage": count,
        "source": receipt.file_digest(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "population.json", record)
    print(count, record["process"])
    for k in ("panel", "natural", "deleted", "controls"):
        print(k, tables[k])


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--census", default=CENSUS)
    main(cli.parse_args().census)
