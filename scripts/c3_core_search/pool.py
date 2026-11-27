"""Bind the v4-24k / CoreDecorator generated union to admitted physical scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import native
from scripts.c3_rerank.exposure import OMNI
from scripts.c3_rerank.pool import ID, PORTFOLIO, RAW, numeric
from scripts.c3_rerank.report import check

BASE = Path("data/tmp/c3_rerank_20261126")
CORE = Path("data/tmp/writer_analog_20261124/eval/core_decorator_v1")
SCRATCH = Path("data/tmp/c3_core_search_20261126")
PANELS = {"np500": ("np500", 500), "clean_z": ("z_np", 204)}
DEPTH = 48


def union(archive: pl.DataFrame, core: pl.DataFrame) -> pl.DataFrame:
    fields = ["qid", "ik14", "smiles", "formula", "writer"]
    extra = core.select(fields).sort("qid", "writer", "ik14", descending=[False, True, False], nulls_last=True)
    extra = (extra.with_columns(core_rank=pl.col("ik14").cum_count().over("qid"))
             .filter(pl.col("core_rank") <= DEPTH))
    ids = ["qid", "ik14"]
    base = (archive.select(*fields, original_rank=pl.col("writer_rank"))
            .join(extra.select(*ids, "core_rank"), on=ids, how="left", validate="1:1"))
    added = extra.join(base, on=ids, how="anti").with_columns(
        original_rank=pl.lit(None, dtype=base.schema["original_rank"]))
    rows = pl.concat([base, added.select(base.columns)]).sort(
        "qid", "writer", "ik14", descending=[False, True, False], nulls_last=True)
    if rows.select(ids).is_duplicated().any():
        raise ValueError("frozen union repeats an exact key")
    return rows.with_columns(key=pl.col("ik14"), writer_rank=pl.col("ik14").cum_count().over("qid"))


def build(out: Path) -> None:
    signed = BASE / "pool/pool.json"
    previous = json.loads(signed.read_text())
    exposure = BASE / "exposure.json"
    audit = json.loads(exposure.read_text())
    keys = check(BASE / "pool/pool.parquet", previous["outputs"]["pool.parquet"])
    bags = check(BASE / "pool/queries.parquet", previous["outputs"]["queries.parquet"])
    if any(audit["inputs"][role] != receipt.file_digest(path)
           for role, path in (("pool", signed), ("candidates", keys), ("queries", bags), ("omni", OMNI))):
        raise ValueError("original physical proposal and exposure seals disagree")
    rows = pl.read_parquet(keys)
    q = pl.read_parquet(bags)
    inputs = {"parent_pool": signed, "parent_rows": keys, "parent_queries": bags, "exposure": exposure}
    result, roster, counts = [], [], {}
    with usage.Scope() as scope:
        for panel, (family, total) in PANELS.items():
            label = check(Path("data") / PORTFOLIO / f"{panel}_meta.parquet",
                          previous["inputs"][f"{panel}_meta"])
            formulas = pl.read_parquet(label, columns=["qid", "pool", "formula"]).cast({"qid": pl.UInt32})
            if panel == "clean_z":
                formulas = formulas.filter(pool=family)
            formulas = formulas.select("qid", "formula")
            physical = q.filter(panel=panel).join(formulas.select("qid"), on="qid", how="semi")
            archive = rows.filter(panel=panel).join(formulas.select("qid"), on="qid", how="semi")
            core_path = CORE / f"{family}_core_edit.parquet"
            card = CORE / f"{family}_canon_summary.json"
            core = (pl.read_parquet(core_path, columns=["qid", "ik14", "smiles", "writer_canon"])
                    .with_columns(pl.col("qid").cast(pl.UInt32), writer=numeric(pl.col("writer_canon")))
                    .join(formulas, on="qid", how="left", validate="m:1"))
            if (len(physical) != total or core["formula"].null_count()
                    or core.select("qid", "ik14").is_duplicated().any()
                    or not core["ik14"].str.contains(r"^[A-Z]{14}$").all()
                    or archive.join(formulas, on=["qid", "formula"], how="anti").height):
                raise ValueError(f"{family} changed admitted query, key or formula coordinates")
            combined = union(archive, core).with_columns(panel=pl.lit(panel))
            result.append(combined)
            roster.append(physical)
            inputs |= {f"{panel}_coordinates": label, f"{panel}_core_scores": core_path, f"{panel}_core_card": card}
            counts[panel] = {"queries": total, "baseline": archive.height, "union": combined.height,
                             "core_only": combined["original_rank"].null_count()}
        out.mkdir(parents=True)
        all_rows, all_queries = pl.concat(result), pl.concat(roster)
        if all_rows.select(ID).is_duplicated().any():
            raise ValueError("duplicate physical candidate")
        all_rows.write_parquet(out / "pool.parquet")
        all_queries.write_parquet(out / "queries.parquet")
        proof = receipt.receipt(inputs, {
            "format": "frozen-c3-proposals-v1", "native_width": 2 * DEPTH, "panels": counts,
            "scope": scope.report(), "formula": "supplied", "qualification": "subset of signed physical roster",
        })
        proof["outputs"] = {n: receipt.file_digest(out / n) for n in ("pool.parquet", "queries.parquet")}
        receipt.write(out / "pool.json", proof)
    print(json.dumps(counts), flush=True)


def stage(directory: Path, out: Path, workers: int) -> None:
    for panel in PANELS:
        native.pack(directory, panel, Path("data") / RAW[panel], out / panel, workers=workers)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("pool", "native"))
    p.add_argument("--root", type=Path, default=SCRATCH)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.operation == "pool":
        build(a.root / "pool")
    else:
        stage(a.root / "pool", a.root / "native", a.workers)


if __name__ == "__main__":
    main()
