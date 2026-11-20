"""Trace exact .510 absences through the frozen evaluation and current index."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.eval.candidates import _hill, eval_masses
from casmi.usage import Scope, process

BASE = "tmp/denovo_writer_bench_20261120/baseline.parquet"
QUERIES = "eval_lists/v1/queries.parquet"
ROWS = "eval_lists/v1/rows.parquet"
RAW = "eval_v2/candidates.parquet"
POOL = "eval_v2g/pool.parquet"
RERANK = "tmp/rerank_20261119"


def selected_db(path, rows):
    """Read only columns in row groups containing exact catalogue witnesses."""
    source = pq.ParquetFile(path, memory_map=True)
    starts = np.cumsum([0] + [source.metadata.row_group(i).num_rows for i in range(source.num_row_groups)])
    buckets = defaultdict(list)
    for row in sorted(set(rows)):
        at = int(np.searchsorted(starts, row, side="right") - 1)
        if not 0 <= row < starts[-1]:
            raise ValueError("Catalogue source row outside the bound database")
        buckets[at].append(row)
    columns = ["ik14", "formula", "mono", "in_pubchem", "in_coconut", "in_lotus"]
    found = []
    for at, idx in buckets.items():
        selected = source.read_row_group(at, columns=columns, use_threads=False).take(np.array(idx) - starts[at])
        found.append(pl.from_arrow(selected).with_columns(db_row=pl.Series(idx, dtype=pl.Int64)))
    return pl.concat(found)


def index_read(data, queries):
    from scripts.rerank.catalogue_c3 import memberships

    iso = data / "e2s/isomers"
    meta = json.loads((iso / "meta.json").read_text())
    c3_receipt = json.loads((data / RERANK / "catalogue_c3_usage.json").read_text())
    if meta["build"] != c3_receipt["store_build"]:
        raise ValueError("Rerank's C3 witnesses belong to another index")
    c3 = queries.filter(pl.col("cls") == "C3")
    old = pl.read_parquet(data / RERANK / "catalogue_c3.parquet").join(
        c3.select("qid", "key", "mol_id"), on=["qid", "key", "mol_id"], how="semi",
    )
    if old.height != c3.height:
        raise ValueError("Rerank's membership rows do not match the signed C3 identities")
    extra = queries.filter(pl.col("cls") != "C3")
    other, receipt = memberships(extra.select("qid", "mol_id", "key", "smiles"))
    fields = ["qid", "catalogue", "verification", "match_row"]
    index = pl.concat([old.select(fields), other.select(fields)], how="vertical_relaxed")
    db = data / "db/structures.parquet"
    if db.stat().st_size != meta["database"]["size"] or db.stat().st_mtime_ns != meta["database"]["mtime_ns"]:
        raise ValueError("Current index no longer names this DB")
    hit = index.filter(pl.col("match_row").is_not_null())
    db_rows = np.load(iso / "db_row.npy", mmap_mode="r")[hit["match_row"].to_numpy()].astype(np.int64)
    selected = selected_db(db, db_rows)
    hit = hit.select("qid").with_columns(db_row=pl.Series(db_rows)).join(selected, on="db_row", validate="m:1")
    hit = hit.rename({"formula": "db_formula", "mono": "db_mono", "ik14": "witness_ik14"})
    return index.join(hit, on="qid", how="left", validate="1:1"), receipt


def source_hits(data, path, qids, witnesses, generation):
    cols = ["qid", "ik14", "query_mass", "is_true", "in_pubchem", "in_coconut", "in_lotus", "in_library"]
    if generation:
        cols.append("generated")
    plan = pl.scan_parquet(data / path).select(cols).filter(pl.col("qid").is_in(qids))
    masses = plan.group_by("qid").agg(pl.col("query_mass").first(), pl.col("query_mass").n_unique().alias("masses"))
    matches = plan.join(witnesses.lazy(), on=["qid", "ik14"], how="left").filter(
        pl.col("is_true") | pl.col("exact_witness").fill_null(False),
    )
    matches, masses = pl.collect_all([matches, masses], engine="streaming")
    if masses.filter(pl.col("masses") != 1).height:
        raise ValueError(f"Multiple effective retrieval masses in {path}")
    return matches, masses.drop("masses")


def run(data, out):
    baseline = pl.read_parquet(data / BASE).filter(~pl.col("stock_present"))
    q = pl.read_parquet(data / QUERIES, columns=["qid", "key", "formula", "mol_id", "w1_formula", "smiles", "mass"])
    q = baseline.join(q, on=["qid", "key", "formula"], validate="1:1")
    if q.height != 151 or abs(q["judge_weight"].sum() - .08912723264531909) > 1e-12:
        raise ValueError("Unexpected exact .510 miss population")
    index, receipt = index_read(data, q)
    q = q.join(index, on="qid", validate="1:1")
    qids = q["qid"].to_list()
    witnesses = q.filter(pl.col("witness_ik14").is_not_null()).select(
        "qid", ik14="witness_ik14",
    ).with_columns(exact_witness=pl.lit(True))
    raw, raw_masses = source_hits(data, RAW, qids, witnesses, False)
    pool, pool_masses = source_hits(data, POOL, qids, witnesses, True)
    masses = raw_masses.join(pool_masses, on="qid", how="full", coalesce=True, suffix="_pool", validate="1:1")
    if masses.filter((pl.col("query_mass") - pl.col("query_mass_pool")).abs() > 1e-8).height:
        raise ValueError("Archived W1 and raw catalogue windows disagree")
    missing = q.select("qid").join(masses, on="qid", how="left").filter(
        pl.coalesce("query_mass_pool", "query_mass").is_null(),
    )
    # The pub jitter draws from the full native query panel, never a subset.
    if missing.height:
        native = pl.read_parquet(data / QUERIES, columns=["qid", "pool", "mass", "spectra"])
        meta = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["adduct", "precursor_mz"])
        reconstructed = eval_masses(native, meta).join(missing.select("qid"), on="qid", how="semi")
        masses = masses.join(reconstructed.rename({"query_mass": "query_mass_estimated"}), on="qid",
                             how="full", coalesce=True, validate="1:1")
    else:
        masses = masses.with_columns(query_mass_estimated=pl.lit(None, dtype=pl.Float64))
    rows = (
        pl.scan_parquet(data / ROWS).select("qid", "metric_key", "source", "eligible", "admitted50")
        .join(q.select("qid", metric_key="key").lazy(), on=["qid", "metric_key"], how="semi").collect(engine="streaming")
    )
    if rows.filter(pl.col("source") == "listed").height:
        raise ValueError("An exact .510 miss is present in its full W1 roster")
    q = q.join(masses, on="qid", how="left", validate="1:1").with_columns(
        query_mass=pl.coalesce("query_mass_pool", "query_mass"),
        truth_formula=pl.col("formula").map_elements(_hill, return_dtype=pl.String),
        issued_formula=pl.col("w1_formula").map_elements(_hill, return_dtype=pl.String),
        witness_formula=pl.col("db_formula").map_elements(_hill, return_dtype=pl.String),
        raw_hit=pl.col("qid").is_in(raw["qid"].unique().to_list()),
        pool_hit=pl.col("qid").is_in(pool["qid"].unique().to_list()),
        generated_pool_hit=pl.col("qid").is_in(pool.filter("generated")["qid"].unique().to_list()),
        writer_hit=pl.col("qid").is_in(rows["qid"].unique().to_list()),
        writer_eligible=pl.col("qid").is_in(rows.filter("eligible")["qid"].unique().to_list()),
        writer_admitted50=pl.col("qid").is_in(rows.filter("admitted50")["qid"].unique().to_list()),
    ).with_columns(
        truth_ppm=(pl.col("mass") / pl.col("query_mass") - 1) * 1e6,
        witness_ppm=(pl.col("db_mono") / pl.col("query_mass") - 1) * 1e6,
        w1_formula_ok=pl.col("issued_formula") == pl.col("truth_formula"),
        witness_formula_ok=pl.col("witness_formula") == pl.col("truth_formula"),
    ).with_columns(
        truth_in_window=pl.col("truth_ppm").abs() <= 10,
        witness_in_window=pl.col("witness_ppm").abs() <= 10,
        fate=pl.when(pl.col("raw_hit")).then(pl.lit("retrieved_then_dropped"))
        .when((pl.col("cls") == "C3") & (pl.col("catalogue") == "present"))
        .then(pl.lit("present_c3_simulated_deletion"))
        .when(pl.col("catalogue") == "present").then(pl.lit("present_no_retrieval_witness"))
        .when(pl.col("catalogue") == "absent").then(pl.lit("indexed_absent"))
        .otherwise(pl.lit("unresolved")),
    ).drop("smiles", "query_mass_pool").sort("qid")
    if q.filter(pl.coalesce("query_mass", "query_mass_estimated").is_null()).height:
        raise ValueError("Missing both archive and reconstructed retrieval mass")
    q.write_parquet(out / "misses.parquet")
    raw.write_parquet(out / "raw_hits.parquet")
    pool.write_parquet(out / "pool_hits.parquet")
    q.group_by("pool", "cls", "fate", "w1_formula_ok", "truth_in_window", "witness_in_window").agg(
        queries=pl.len(), native_mass=pl.col("judge_weight").sum(),
        pool_hits=pl.col("pool_hit").sum(), generated_pool_hits=pl.col("generated_pool_hit").sum(),
        writer_hits=pl.col("writer_hit").sum(),
    ).sort("pool", "cls", "fate", "w1_formula_ok", "truth_in_window", "witness_in_window").write_csv(
        out / "by_source.tsv", separator="\t",
    )
    return receipt | {"queries": q.height, "native_mass": q["judge_weight"].sum(), "raw_hits": raw.height,
                      "pool_match_rows": pool.height, "pool_match_queries": pool["qid"].n_unique(),
                      "unobserved_masses": missing.height}



def check_aliases(data, out):
    """Resolve the mass window over every certified alias for the two positive C2 misses."""
    from scripts.toys.peptide_absence import canonical_keys

    iso = data / "e2s/isomers"
    q = pl.read_parquet(out / "misses.parquet").filter(pl.col("fate") == "present_no_retrieval_witness")
    if q.is_empty():
        raise ValueError("No missed indexed candidate requires alias confirmation")
    hashes = np.load(iso / "skel.npy", mmap_mode="r")
    target = hashes[q["match_row"].to_numpy()]
    if np.any(target == 0):
        raise ValueError("A positive witness lacks a skeleton certificate")
    possible = []
    uncertified = 0
    for lo in range(0, len(hashes), 1 << 19):
        block = hashes[lo:lo + (1 << 19)]
        uncertified += np.count_nonzero(block == 0)
        possible.append(lo + np.flatnonzero(np.isin(block, target)))
    rows = np.concatenate(possible)
    keys = canonical_keys(rows, iso)
    source_rows = np.load(iso / "db_row.npy", mmap_mode="r")
    data_rows = []
    for query, digest in zip(q.iter_rows(named=True), target, strict=True):
        for row in rows[hashes[rows] == digest]:
            key = keys[int(row)]
            if key == query["key"] or key is None:
                data_rows.append((query["qid"], int(row), int(source_rows[row]), key is not None))
    refs = pl.DataFrame(data_rows, schema={"qid": pl.UInt32, "index_row": pl.Int64, "db_row": pl.Int64,
                                          "exact_key": pl.Boolean}, orient="row")
    result = refs.join(selected_db(data / "db/structures.parquet", refs["db_row"]), on="db_row", validate="m:1")
    result = result.join(q.select("qid", "key", "query_mass"), on="qid", validate="m:1").with_columns(
        ppm=(pl.col("mono") / pl.col("query_mass") - 1) * 1e6,
    ).with_columns(in_window=pl.col("ppm").abs() <= 10).sort("qid", "index_row")
    if result.filter("exact_key")["qid"].n_unique() != q.height:
        raise ValueError("Alias check disagrees with the archived positive membership witnesses")
    result.write_parquet(out / "alias_mass_check.parquet")
    return {"queries": q.height, "candidate_rows_checked": len(rows), "exact_alias_rows": result["exact_key"].sum(),
            "unkeyed_rows": result.filter(~pl.col("exact_key")).height, "uncertified_index_rows": int(uncertified)}


def protocol_fate():
    """Use the eval mask before considering current-index membership."""
    return (
        pl.when(pl.col("cls") == "C3").then(pl.lit("absent_by_protocol"))
        .when(pl.col("raw_hit")).then(pl.lit("retrieved_then_dropped"))
        .when(pl.col("catalogue") == "present").then(pl.lit("present_no_retrieval_witness"))
        .when(pl.col("catalogue") == "absent").then(pl.lit("indexed_absent"))
        .otherwise(pl.lit("unresolved"))
    )


def protocol_composition(data, out):
    baseline = pl.read_parquet(data / BASE, columns=["qid", "pool", "cls", "nn_lib", "judge_weight", "stock_present"])
    columns = ["qid", "catalogue", "raw_hit", "w1_formula_ok", "truth_in_window", "witness_in_window"]
    ledger = pl.read_parquet(out / "misses.parquet", columns=columns)
    missed = baseline.filter(~pl.col("stock_present"))
    rows = missed.join(ledger, on="qid", validate="1:1").with_columns(fate=protocol_fate())
    if len(rows) != len(missed) or len(rows) != len(ledger):
        raise ValueError("Protocol regrouping requires the same complete .510 miss ledger")
    cuts = ["pool", "cls", "fate", "w1_formula_ok", "truth_in_window", "witness_in_window"]
    rows.group_by(cuts).agg(queries=pl.len(), native_mass=pl.col("judge_weight").sum()).sort(cuts).write_csv(
        out / "protocol_by_source.tsv", separator="\t",
    )
    writer = (pl.col("cls") == "C3") & (pl.col("nn_lib") < .7)
    by_fate = rows.group_by("cls", "fate").agg(queries=pl.len(), native_mass=pl.col("judge_weight").sum())
    by_fate.sort("cls", "fate").write_csv(out / "protocol_summary.tsv", separator="\t")
    return {
        "queries": len(baseline), "misses": len(rows),
        "writer_slice": {"queries": baseline.filter(writer).height, "misses": rows.filter(writer).height,
                         "missing_native_mass": rows.filter(writer)["judge_weight"].sum()},
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--aliases", action="store_true")
    modes.add_argument("--protocol", action="store_true")
    args = parser.parse_args()
    with Scope(interval=.1) as scope:
        if args.aliases:
            receipt, name = check_aliases(args.data, args.out), "alias_receipt.json"
        elif args.protocol:
            receipt, name = protocol_composition(args.data, args.out), "protocol_receipt.json"
        else:
            receipt, name = run(args.data, args.out), "receipt.json"
    receipt.update(scope=scope.report(), process=process())
    (args.out / name).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
