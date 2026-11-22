"""Resolve saved writer metric keys against the representatives of their given-formula DB buckets.

Input is the original emitted drawing. The independent DB key lookup uses the storage SMILES
of only the rows with a matching skeleton, raw key or independently stored metric key.
Run with the main checkout's src on PYTHONPATH (indexed CSRCache and current DigestStore).
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import locked, write_part
from casmi.chem import metric_key
from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE
from casmi.structure.digests import DigestStore, skeletons
from casmi.structure.graph import graph_cache
from casmi.structure.skeleton import check_skeleton


def writer_skeletons(written, l2, digests):
    # fread's graph is reconstructed from the writer's canonical drawing for this candidate.
    issued = written.select("writer_key", "smiles").unique()
    graphs = (
        pl.read_parquet(l2 / "fread/rows.parquet", columns=["ik14", "graph"])
        .drop_nulls("graph")
        .unique()
        .rename({"ik14": "writer_key"})
    )
    assert graphs["writer_key"].n_unique() == len(graphs)
    issued = issued.join(graphs, on="writer_key", how="left")
    present = issued.filter(pl.col("graph") < len(digests))
    missing = issued.filter(pl.col("graph").is_null() | (pl.col("graph") >= len(digests)))
    present = present.with_columns(skel=pl.Series(digests.skeleton[present["graph"].to_numpy()]))
    missing = missing.with_columns(
        skel=pl.Series(skeletons(missing["smiles"].to_list(), workers=1, extend=False))
    )
    keys = pl.concat([present, missing]).select("writer_key", "smiles", "skel")
    return written.join(keys, on=["writer_key", "smiles"], validate="m:1"), len(missing)


def touched_db(root, written, mmap, accounting):
    cached_rows, cached_keys = mmap("key_rows"), mmap("key")
    skel, raw = mmap("skel"), mmap("ik14")
    all_qids = written["qid"].unique().sort().to_numpy()
    touched, independently_matched = [], []
    source = pl.scan_parquet(root / "data/aligned/cands_holdout/table.parquet").filter("bucket")
    for qids in np.array_split(all_qids, 16):
        qfilter = pl.col("qid").is_between(int(qids[0]), int(qids[-1])) & pl.col("qid").is_in(qids.tolist())
        db = (
            source.filter(qfilter)
            .select("qid", pl.col("row").alias("db_row"), pl.col("ik14").alias("db_key"))
            .collect()
        )
        rows = db["db_row"].to_numpy()
        assert np.array_equal(raw[rows], np.asarray(db["db_key"].to_list(), dtype="S14"))
        w = written.filter(qfilter)
        db = db.with_columns(skel=pl.Series(skel[rows]))
        cand = db.join(
            w.select("qid", "skel").unique().filter(pl.col("skel") > 0), on=["qid", "skel"], how="semi"
        )
        raw_hits = db.join(
            w.select("qid", pl.col("writer_key").alias("db_key")), on=["qid", "db_key"], how="semi"
        )
        pos = np.minimum(np.searchsorted(cached_rows, rows), len(cached_rows) - 1)
        known = rows == cached_rows[pos]
        independent = db.filter(pl.Series(known)).with_columns(
            writer_key=pl.Series(cached_keys[pos[known]].astype(str))
        )
        independent = independent.join(
            w.select("qid", "writer_key", pl.col("skel").alias("writer_skel")), on=["qid", "writer_key"]
        )
        independently_matched.append(independent)
        touched.append(pl.concat([cand, raw_hits, independent.select(db.columns)]).unique(["qid", "db_row"]))
        accounting["bucket_rows"] += len(db)
        accounting["independent_known_rows"] += int(known.sum())
    independ = pl.concat(independently_matched)
    accounting["independent_matches"] = len(independ)
    accounting["independent_matches_skeleton_disagreements"] = len(
        independ.filter(pl.col("skel") != pl.col("writer_skel"))
    )
    return pl.concat(touched)


def db_metric_keys(mmap, touched, accounting, max_new):
    rows = np.unique(touched["db_row"].to_numpy())
    cached_rows, cached_keys = mmap("key_rows"), mmap("key")
    pos = np.minimum(np.searchsorted(cached_rows, rows), len(cached_rows) - 1)
    stored = cached_rows[pos] == rows
    ids = pl.DataFrame({"db_row": rows[stored], "writer_key": cached_keys[pos[stored]].astype(str)})
    off, heap = mmap("smiles_off"), mmap("smiles_heap")
    need = pl.DataFrame(
        {
            "db_row": rows[~stored],
            "smiles": [heap[off[i] : off[i + 1]].tobytes().decode() for i in rows[~stored]],
        }
    )
    wanted = need["smiles"].unique()
    # The scalar cache has no indexed lookup. Filter each file on the small requested set,
    # serializing its tiny missing tail with other users of the same scalar cache.
    with locked(KEY_CACHE / "lock"):
        have = (
            pl.scan_parquet(sorted(KEY_CACHE.glob("*.parquet")))
            .filter(pl.col("smiles").is_in(wanted.implode()))
            .collect(engine="streaming")
        )
        todo = wanted.to_frame().join(have.select("smiles"), on="smiles", how="anti")["smiles"]
        accounting.update(
            touched_distinct_rows=len(rows), isomer_cache=len(ids), scalar_cache=len(have), new_keys=len(todo)
        )
        if len(todo) > max_new:
            raise RuntimeError(f"{len(todo)} new keys exceed the cost estimate; reprice before proceeding")
        if len(todo):
            new = todo.to_frame().with_columns(key=pl.Series([metric_key(s) for s in todo], dtype=pl.String))
            write_part(new, KEY_CACHE / f"{time.time_ns():020d}.parquet")
            have = pl.concat([have, new])
    other = need.join(have, on="smiles", validate="m:1").select("db_row", pl.col("key").alias("writer_key"))
    assert len(ids) + len(other) == len(rows)
    return pl.concat([ids, other])


def validate(root, out):
    """Independent joins from original drawings and scalar-cache keys, bypassing skeleton selection."""
    iso = root / "data/e2s/isomers"
    l2 = root / "data/tmp/basin_20261119/l2"
    digests = DigestStore()
    check_skeleton(digests.meta["skeleton"], digests.root)
    written = pl.read_parquet(l2 / "written.parquet", columns=["qid", "ik14", "smiles"]).rename(
        {"ik14": "writer_key"}
    )
    mapped = (
        pl.read_parquet(out / "writer_db_keys.parquet")
        .drop_nulls("db_row")
        .select("qid", "writer_key", "db_row")
    )
    graphs = graph_cache()
    key_list = written["writer_key"].unique().implode()
    # A cache lookup by its output key, including alternative source spellings. Every
    # literal database SMILES present in this result tests the possible match directly.
    cached = (
        pl.scan_parquet(sorted(KEY_CACHE.glob("*.parquet")))
        .filter(pl.col("key").is_in(key_list))
        .select("smiles", pl.col("key").alias("writer_key"))
        .collect(engine="streaming")
    )
    direct = cached.join(graphs.found(cached["smiles"]), on="smiles")
    original = written.select("writer_key", "smiles").unique()
    by_key, _ = writer_skeletons(original, l2, digests)
    common = by_key.join(
        direct.filter(pl.col("row") < len(digests)).select("smiles", "writer_key", "row"),
        on=["smiles", "writer_key"],
    )
    original_skel = digests.skeleton[common["row"].to_numpy()]
    disagreed = int(np.count_nonzero(original_skel != common["skel"].to_numpy()))
    # For a source string shared across DB rows its CSR id resolves to one actual
    # drawn row. Expose the collapse onto DB representatives without relying on a skeleton.
    ident = np.load(iso / "ident.npy", mmap_mode="r")
    from_db = direct.filter(pl.col("row") < len(ident))
    from_db = from_db.with_columns(db_row=pl.Series(ident[from_db["row"].to_numpy()].astype(np.int64)))
    candidates = written.select("qid", "writer_key").join(
        from_db.select("writer_key", "db_row").unique(), on="writer_key"
    )
    coupled = candidates.join(
        pl.scan_parquet(root / "data/aligned/cands_holdout/table.parquet")
        .filter(pl.col("bucket") & pl.col("row").is_in(candidates["db_row"].unique().implode()))
        .select("qid", pl.col("row").alias("db_row"))
        .collect(),
        on=["qid", "db_row"],
        how="semi",
    )
    missing = coupled.join(mapped, on=mapped.columns, how="anti")
    formula = (
        pl.scan_parquet(root / "data/corpus/structures.parquet")
        .select(pl.col("mol_id").alias("qid"), "formula")
        .join(written.select("qid").unique().lazy(), on="qid", how="semi")
        .collect()
    )
    return dict(
        issued_unique_drawings=len(by_key),
        original_skeleton_checks=len(common),
        original_skeleton_disagreements=disagreed,
        scalar_cache_key_spellings=len(cached),
        independent_same_formula_hits=len(coupled),
        discovered_outside_lookup=len(missing),
        uncovered_examples=missing.head(12).to_dicts(),
        formulas=formula["formula"].n_unique(),
        elements=sorted(set(e for f in formula["formula"] for e in re.findall(r"[A-Z][a-z]?", f))),
    )


def run(root, out, max_new):
    iso = root / "data/e2s/isomers"

    def mmap(name):
        return np.load(iso / (name + ".npy"), mmap_mode="r")

    store = json.loads((iso / "meta.json").read_text())
    digests = DigestStore()
    check_skeleton(store["skeleton"], iso)
    check_skeleton(digests.meta["skeleton"], digests.root)
    assert digests.meta["store_build"] == store["build"]
    l2 = root / "data/tmp/basin_20261119/l2"
    written = pl.read_parquet(l2 / "written.parquet").rename({"ik14": "writer_key"})
    written, fallback = writer_skeletons(written, l2, digests)
    accounting = dict(
        writes=len(written),
        queries=written["qid"].n_unique(),
        bucket_rows=0,
        independent_known_rows=0,
        drawings_without_fread_sid=fallback,
        writer_skeleton_zeros=int((written["skel"] == 0).sum()),
        skeleton_definition=store["skeleton"],
        isomer_build=store["build"],
    )
    touched = touched_db(root, written, mmap, accounting)
    keys = db_metric_keys(mmap, touched, accounting, max_new)
    compared = touched.join(keys, on="db_row")
    hits = compared.filter(pl.col("writer_key").is_not_null() & (pl.col("writer_key") != "")).join(
        written.select("qid", "writer_key"), on=["qid", "writer_key"]
    )
    assert len(hits) == hits.unique(["qid", "writer_key"]).height
    assert len(hits) == hits.unique(["qid", "db_key"]).height
    unknown = (
        compared.filter(pl.col("writer_key").is_null() | (pl.col("writer_key") == ""))
        .select("qid", "skel")
        .unique()
    )
    raw_matched = touched.join(
        written.select("qid", pl.col("writer_key").alias("db_key")), on=["qid", "db_key"]
    )
    invalid_raw = raw_matched.join(keys, on="db_row").filter(pl.col("db_key") != pl.col("writer_key"))
    mapping = (
        written.join(
            hits.select("qid", "writer_key", "db_key", "db_row"), on=["qid", "writer_key"], how="left"
        )
        .join(unknown.with_columns(unknown=pl.lit(True)), on=["qid", "skel"], how="left")
        .with_columns(
            status=pl.when(pl.col("db_row").is_not_null())
            .then(pl.lit("matched"))
            .when((pl.col("skel") == 0) | pl.col("unknown").fill_null(False))
            .then(pl.lit("unresolved"))
            .otherwise(pl.lit("absent_same_formula"))
        )
    )
    assert mapping.filter(pl.col("is_true") & (pl.col("status") != "absent_same_formula")).is_empty()
    accounting.update(
        raw_hits=len(raw_matched),
        invalid_raw_key_hits=len(invalid_raw),
        metric_hits=len(hits),
        drawing_alias_hits=len(hits.filter(pl.col("db_key") != pl.col("writer_key"))),
        alias_queries=hits.filter(pl.col("db_key") != pl.col("writer_key"))["qid"].n_unique(),
        statuses=dict(mapping.group_by("status").len().iter_rows()),
    )
    mapping.select("qid", "writer_key", "db_key", "db_row", "status").sort("qid", "writer_key").write_parquet(
        out / "writer_db_keys.parquet"
    )
    return accounting


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-new", type=int, default=4000)
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    with usage.Scope(interval=0.1) as scope:
        result = validate(args.root, args.out) if args.validate else run(args.root, args.out, args.max_new)
    result.update(scope=scope.report(), process=usage.process())
    name = "writer_db_validation.json" if args.validate else "writer_db_keymap.json"
    (args.out / name).write_text(json.dumps(result, indent=2) + "\n")
