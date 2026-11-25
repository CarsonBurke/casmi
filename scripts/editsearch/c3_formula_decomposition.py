"""Issue bounded, catalogue-free formula hypotheses and read exact clean-z formula recall."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import parse_formula
from casmi.generate.formula import CAPS, HALOGEN_CAPS, HALOGENS, HEAVY, Decomposer
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_formula_diagnose import FORMAT as DIAGNOSIS_FORMAT
from scripts.editsearch.c3_formula_diagnose import _inside, _mass_of
from scripts.editsearch.c3_neighbor_inputs import C3

PPM = (10, 30)
ARMS = ("guarded", "open", "interleaved")
FORMAT = "c3-formula-decomposition-v1"
CHUNK = 24
SCHEMA = {"qid": pl.Int64, "formula": pl.String, "rank": pl.UInt32, "mass": pl.Float64}
NON_H_CAPS = dict(zip((*HEAVY, *HALOGENS), (*CAPS, *HALOGEN_CAPS), strict=True))


def _alternatives(guarded: pl.DataFrame, open_rows: pl.DataFrame, ppm: int) -> pl.DataFrame:
    """Symmetric rank interleave with the served rank-one guarded slot preserved."""
    guarded = (guarded.filter(_inside(ppm, mass="mass")).select(*SCHEMA).sort("qid", "rank")
               .with_columns(rank=pl.col("formula").cum_count().over("qid"), lane=pl.lit(0)))
    open_rows = open_rows.with_columns(lane=pl.lit(1))
    both = pl.concat([guarded, open_rows]).sort("qid", "rank", "lane").unique(["qid", "formula"], maintain_order=True)
    both = both.with_columns(rank=pl.col("formula").cum_count().over("qid"), lane=pl.lit(2))
    return (pl.concat([guarded, open_rows, both]).with_columns(
        arm=pl.col("lane").replace_strict(dict(enumerate(ARMS))), ppm=pl.lit(ppm)).drop("lane"))


def _members(decomposer: Decomposer, queries: pl.DataFrame, guarded: pl.DataFrame) -> pl.DataFrame:
    records = {ppm: [] for ppm in PPM}
    for qid, mass in queries.select("qid", "query_mass").drop_nulls().iter_rows():
        largest = decomposer.interval(mass, mass * max(PPM) * 1e-6)
        for ppm in PPM:
            selected = ((formula, exact) for formula, exact in largest if abs(exact - mass) <= mass * ppm * 1e-6)
            records[ppm].extend((qid, formula, rank, exact) for rank, (formula, exact) in enumerate(selected, 1))
    return pl.concat([_alternatives(guarded, pl.DataFrame(records[ppm], schema=SCHEMA, orient="row"), ppm)
                      for ppm in PPM]).sort("ppm", "arm", "qid", "rank")


def stage(diagnosis: Path, out: Path) -> None:
    stamp = diagnosis / "stage.json"
    signed = read_json(stamp)
    if signed["config"]["format"] != DIAGNOSIS_FORMAT:
        raise ValueError("unexpected formula diagnosis ledger format")
    query_path = require_digest(diagnosis / "queries.parquet", signed["outputs"]["queries.parquet"])
    window_path = require_digest(diagnosis / "windows.parquet", signed["outputs"]["windows.parquet"])
    queries = pl.read_parquet(query_path, columns=["qid", "pool", "query_mass"])
    guarded = (pl.read_parquet(window_path, columns=["qid", "formula", "rank", "neutral_mass"])
               .rename({"neutral_mass": "mass"}).cast(SCHEMA)
               .join(queries.select("qid", "query_mass"), on="qid", how="left", validate="m:1"))
    if (dict(queries.group_by("pool").len().iter_rows()) != {"z_np": 204, "z_other": 534}
            or queries["qid"].is_duplicated().any() or guarded.select("qid", "formula").is_duplicated().any()
            or guarded.join(queries.select("qid"), on="qid", how="anti").height):
        raise ValueError("formula decomposition requires the signed clean-z query and guarded formula ledgers")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        path = dest / "members.parquet"
        with usage.Scope() as measured:
            decomposer = Decomposer()
            chunks = iter(queries.iter_slices(CHUNK))
            first = next(chunks)
            table = _members(decomposer, first, guarded.join(first.select("qid"), on="qid", how="semi")).to_arrow()
            with pq.ParquetWriter(path, table.schema, compression="zstd") as writer:
                writer.write_table(table)
                del table
                for chunk in chunks:
                    local = guarded.join(chunk.select("qid"), on="qid", how="semi")
                    writer.write_table(_members(decomposer, chunk, local).to_arrow())
        manifest = receipt.receipt({"diagnosis": stamp}, {"format": FORMAT, "ppm": PPM, "caps": NON_H_CAPS,
                                   "halogen_species": 1, "queries": len(queries), "scope": measured.report()})
        manifest["outputs"] = {"members.parquet": receipt.file_digest(path)}
        receipt.write(dest / "stage.json", manifest)


def _open_admissible(formula: str) -> bool:
    if "+" in formula or "-" in formula:
        return False
    counts = parse_formula(formula)
    allowed = counts.get("C", 0) > 0 and all(e == "H" or count <= NON_H_CAPS.get(e, 0)
                                             for e, count in counts.items())
    halogen = [counts.get(e, 0) for e in HALOGENS]
    twice_dbe = (2 + 2 * counts.get("C", 0) + counts.get("N", 0) + 3 * counts.get("P", 0)
                 + 4 * counts.get("S", 0) - sum(halogen) - counts.get("H", 0))
    return allowed and sum(count > 0 for count in halogen) <= 1 and twice_dbe >= 0 and twice_dbe % 2 == 0


def read(data: Path, diagnosis: Path, stage_dir: Path, out: Path) -> None:
    stamp = stage_dir / "stage.json"
    manifest = read_json(stamp)
    if manifest["config"]["format"] != FORMAT:
        raise ValueError("unexpected formula decomposition ledger format")
    diagnosis_stamp = require_digest(diagnosis / "stage.json", manifest["inputs"]["diagnosis"])
    signed = read_json(diagnosis_stamp)
    require_digest(data / C3 / "manifest.json", signed["inputs"]["c3"])
    query_path = require_digest(diagnosis / "queries.parquet", signed["outputs"]["queries.parquet"])
    member_path = require_digest(stage_dir / "members.parquet", manifest["outputs"]["members.parquet"])
    truth_path = _truth_path(data / C3)
    with usage.Scope() as measured:
        queries = pl.read_parquet(query_path, columns=["qid", "pool", "query_mass"])
        truth = (pl.scan_parquet(truth_path).filter(panel="clean_z").filter(pl.col("pool").is_in(["z_np", "z_other"]))
                 .select("qid", "pool", "formula")
                 .cast({"qid": pl.Int64}).collect())
        labelled = queries.join(truth, on=["qid", "pool"], validate="1:1")
        if len(labelled) != len(queries) or labelled["formula"].null_count():
            raise ValueError("sealed formula labels differ from the blind query roster")
        recipes = labelled["formula"].to_list()
        labelled = labelled.with_columns(allowed_open=pl.Series([_open_admissible(f) for f in recipes]),
                                         truth_mass=pl.Series([_mass_of(f) for f in recipes], dtype=pl.Float64))
        rows = pl.scan_parquet(member_path)
        hit_rank = rows.join(labelled.select("qid", "formula").lazy(), on=["qid", "formula"])
        counts = rows.group_by("qid", "arm", "ppm").len(name="issued").collect(engine="streaming")
        geometry = pl.DataFrame({"arm": ARMS}).join(pl.DataFrame({"ppm": PPM}, schema={"ppm": pl.Int32}), how="cross")
        groups = ["qid", "arm", "ppm"]
        per_query = (labelled.join(geometry, how="cross").join(counts, on=groups, how="left", validate="1:1")
                     .join(hit_rank.select(*groups, "rank").collect(engine="streaming"),
                           on=groups, how="left", validate="1:1")
                     .with_columns(pl.col("issued").fill_null(0),
                                   physical_window=((pl.col("truth_mass") - pl.col("query_mass")).abs()
                                                    <= pl.col("query_mass") * pl.col("ppm") * 1e-6).fill_null(False))
                     .sort("pool", *groups))
        support = (per_query.filter(arm="open").group_by("pool", "ppm", "physical_window", "allowed_open")
                   .agg(queries=pl.len(), hits=pl.col("rank").is_not_null().sum()).sort("pool", "ppm", "physical_window",
                                                                                       "allowed_open").to_dicts())
        report = (per_query.group_by("pool", "arm", "ppm").agg(
            queries=pl.len(), reach_all=pl.col("rank").is_not_null().sum(),
            **{f"reach_{k}": (pl.col("rank") <= k).sum() for k in (1, 3, 5, 8, 16, 32)},
            mean_menu=pl.col("issued").mean(), median_menu=pl.col("issued").median(),
            p95_menu=pl.col("issued").quantile(.95), max_menu=pl.col("issued").max())
            .sort("pool", "ppm", "arm").to_dicts())
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        per_query.write_parquet(dest / "per-query.parquet")
        readout = receipt.receipt({"stage": stamp, "diagnosis": diagnosis_stamp, "truth": truth_path},
                                  {"format": FORMAT, "report": report, "physical_support": support,
                                   "scope": measured.report()})
        readout["outputs"] = {"per-query.parquet": receipt.file_digest(dest / "per-query.parquet")}
        receipt.write(dest / "read.json", readout)
    for row in report:
        print(row, flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--diagnosis", type=Path, required=True)
    sub = cli.add_subparsers(dest="mode", required=True)
    issue = sub.add_parser("stage")
    issue.add_argument("--out", type=Path, required=True)
    evaluate = sub.add_parser("read")
    evaluate.add_argument("--stage", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.mode == "stage":
        stage(args.diagnosis.resolve(), args.out.resolve())
    else:
        read(args.data.resolve(), args.diagnosis.resolve(), args.stage.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
