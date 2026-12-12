"""Freeze truth-side COCONUT and LOTUS membership for historical bench reads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.cache import locked

BENCH = Path("bench/v3")
MEMBERSHIP = BENCH / "np-membership-v1"
IDENTITY = ("qid", "mol_id", "truth_key")
DEFINITION = "any standard IK14 recorded for the truth owner has COCONUT or LOTUS provenance"


def classify(queries: pl.DataFrame, owners: Path, database: Path) -> pl.DataFrame:
    measured = (
        pl.scan_parquet(owners).select(pl.col("mol_id").cast(queries.schema["mol_id"]),
                                       pl.col("key").alias("truth_key"), "train_ik14s")
        .join(queries.select("mol_id", "truth_key").unique().lazy(), on=["mol_id", "truth_key"],
              how="semi").collect(engine="streaming")
    )
    linked = queries.select(*IDENTITY).join(measured, on=["mol_id", "truth_key"], how="left", validate="m:1",
                                           maintain_order="left")
    if linked["train_ik14s"].null_count():
        raise ValueError("a bench truth is absent from the measured owner registry")
    # The standard keys and source flags are static and independent of any scored candidate roster.
    spellings = linked.select("qid", "train_ik14s").explode("train_ik14s", empty_as_null=False).drop_nulls()
    keys = spellings["train_ik14s"].unique().implode()
    members = (
        pl.scan_parquet(database)
        .filter((pl.col("in_coconut") | pl.col("in_lotus")) & pl.col("ik14").is_in(keys))
        .select("ik14").collect(engine="streaming")["ik14"]
    )
    member_queries = spellings.filter(pl.col("train_ik14s").is_in(members.implode()))["qid"].unique()
    return linked.select(*IDENTITY, pl.col("qid").is_in(member_queries.implode()).alias("np_member"))


def build(data: Path) -> dict:
    bench = data / BENCH
    out = data / MEMBERSHIP
    with locked(bench / ".np-membership-v1.lock"):
        if out.exists():
            queries = pl.read_parquet(bench / "dev/queries.parquet").select(*IDENTITY)
            read(data, queries)
            return json.loads((out / "binding.json").read_text())
        with usage.Scope(whole=True) as scope, TemporaryDirectory(dir=bench) as scratch:
            folder = Path(scratch) / out.name
            folder.mkdir()
            pack = bench / "binding.json"
            query = bench / "dev/queries.parquet"
            owners = data / "corpus/structures.parquet"
            db = data / "db/structures.parquet"
            inputs = {str(p.relative_to(data)): receipt.file_digest(p) for p in (pack, query, owners, db)}
            if inputs[str(query.relative_to(data))] != json.loads(pack.read_text())["dev"]["outputs"][query.name]:
                raise ValueError("bench truth rows have changed")
            queries = pl.read_parquet(query).select(*IDENTITY, "pool", "cls")
            members = classify(queries, owners, db)
            dest = folder / "queries.parquet"
            members.write_parquet(dest)
            counts = (queries.join(members, on=list(IDENTITY), validate="1:1")
                      .group_by("pool", "cls", "np_member").len().sort("pool", "cls", "np_member"))
            result = {"definition": DEFINITION, "inputs": inputs, "output": receipt.file_digest(dest),
                      "counts": counts.to_dicts(), "builder": receipt.file_digest(Path(__file__)),
                      "usage": scope.report()}
            receipt.write(folder / "binding.json", result)
            folder.rename(out)
    return result


def read(data: Path, queries: pl.DataFrame) -> tuple[pl.Series, dict]:
    """Attach the frozen truth-side flag to any exact subset of historical bench queries."""
    out = data / MEMBERSHIP
    binding = out / "binding.json"
    if not binding.exists():
        raise ValueError(f"missing bench membership release, build with python -m casmi.bench.membership {data}")
    saved = json.loads(binding.read_text())
    if receipt.file_digest(data / BENCH / "binding.json") != saved["inputs"][str(BENCH / "binding.json")]:
        raise ValueError("NP membership is bound to another historical bench")
    file = out / "queries.parquet"
    if receipt.file_digest(file) != saved["output"]:
        raise ValueError("NP membership table differs from its binding")
    members = pl.read_parquet(file)
    attached = queries.select(*IDENTITY).join(members, on=list(IDENTITY), how="left", validate="1:1",
                                              maintain_order="left")["np_member"]
    if attached.null_count():
        raise ValueError("NP membership release has no exact match for a query")
    return attached, receipt.file_digest(binding)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.data.resolve()), indent=2))


if __name__ == "__main__":
    main()
