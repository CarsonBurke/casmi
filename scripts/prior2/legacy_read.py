"""Strict prior-only reads on bench-v3 C2 truth-formula eval_v2g rows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.cache import CACHE, FingerprintCache, cached_values
from casmi.chem import _morgan_bits_chunk, metric_key
from casmi.e2s.isomers import IsomerStore
from casmi.eval.report import POPULARITY_EDGES, prior_score
from casmi.metric import grouped_rr
from casmi.prior2.choice import score
from casmi.prior2.evaluation import frozen_rival_pairs, one_drawing_per_key
from casmi.prior2.packed_store import PackedStore
from scripts.prior2.read_prior import ARMS, annotated_aliases, describe, load_model
from scripts.prior2.v3_np_start import COUNTS, JOIN, KNOWN, MATCHED, NP

METADATA = ["qid", "ik14", "smiles", "formula", "in_pubchem", "in_coconut", "in_lotus",
            "in_library", *COUNTS, "is_true"]
REFIT = "tmp/bench_20261120/refit/whole-source-v2"


@njit(cache=True)
def cached_scores(ids, offsets, rows, model):
    out = np.zeros((len(rows), len(model)), dtype=np.float64)
    for i, row in enumerate(rows):
        lo, hi = offsets[row:row + 2]
        if lo == hi:
            out[i] = np.nan
        else:
            # CSR lists use Morgan's numeric bit order. The packed
            # store's np.packbits default reverses bits within a byte.
            for raw in ids[lo:hi]:
                bit = (raw & ~7) + (7 - (raw & 7))
                for head in range(len(model)):
                    out[i, head] += model[head, bit]
    return out


def keys_of(smiles):
    return [(metric_key(spelling),) for spelling in smiles]


def projected_keys(candidates, ordinals, metric_keys):
    at = candidates["ordinal"].to_numpy()
    positions = np.searchsorted(ordinals, at)
    bounded = np.minimum(positions, len(ordinals) - 1)
    found = (positions < len(ordinals)) & (ordinals[bounded] == at)
    labels = np.full(len(at), "", dtype="U14")
    labels[found] = metric_keys[positions[found]].astype("U14")
    frame = candidates.with_columns(pl.Series("metric_key", labels).replace("", None))
    return frame, frame.filter(pl.Series(~found))["smiles"].unique().drop_nulls()


def missing_keys(data, missing, workers):
    return cached_values(
        data / "cache" / CACHE.name / "metric_keys_nostereo",
        sorted(missing), keys_of, {"key": pl.String}, workers,
    ).rename({"key": "recovered"})


def restore_keys(candidates, fallback):
    return candidates.join(fallback, on="smiles", how="left", validate="m:1", maintain_order="left").with_columns(
        metric_key=pl.coalesce("metric_key", "recovered")
    ).drop("recovered")


def mapped_catalogue(candidates, store):
    q = candidates.filter(pl.col("db_member")).select("ik14", "formula").unique()
    rows = store.rows_by_key(q["ik14"].to_list(), q["formula"].to_list())
    known = q.with_columns(pl.Series("catalogue_row", rows)).filter(pl.col("catalogue_row") >= 0)
    return candidates.join(known, on=["ik14", "formula"], how="left",
                           validate="m:1", maintain_order="left")


def batch_scores(batches, scratch, store, packed, cache, model, workers):
    # Resolve all catalogue identities first. A source-cache row is then
    # scored once in physical storage order across the evaluation union.
    entries = {}
    catalogue_rows = []
    for arm, parts in batches.items():
        entries[arm] = []
        for path, panel in parts:
            part = mapped_catalogue(pl.read_parquet(path), store)
            output = scratch / f"mapped-{path.name}"
            part.write_parquet(output)
            catalogue_rows.append(part["catalogue_row"].drop_nulls().unique().to_numpy())
            entries[arm].append((output, panel))
    catalogue = np.unique(np.concatenate(catalogue_rows))
    del catalogue_rows

    files = [str(path) for parts in entries.values() for path, _ in parts]
    con = duckdb.connect(config={"threads": 2, "memory_limit": "900MB",
                                 "temp_directory": str(scratch / "spill")})
    lookup_path = scratch / "sparse-map.parquet"
    try:
        con.read_parquet(files).create_view("candidates")
        con.read_parquet(str(cache.root / "index/*.parquet")).create_view("fp_index")
        con.sql("""
            WITH wanted AS (
                SELECT DISTINCT smiles FROM candidates
                WHERE catalogue_row IS NULL AND smiles IS NOT NULL
            )
            SELECT wanted.smiles, min(fp_index.row) AS row
            FROM wanted LEFT JOIN fp_index USING (smiles)
            GROUP BY wanted.smiles
        """).write_parquet(str(lookup_path))
    finally:
        con.close()
    found = pl.read_parquet(lookup_path)
    novel = found.filter(pl.col("row").is_null())["smiles"].sort()
    print(f"Sparse Morgan scope: {len(found):,} distinct requests, {len(novel):,} cache misses", flush=True)
    cached = found.drop_nulls("row")
    if len(novel):
        new = cache.rows(novel, workers=workers)
        cached = pl.concat([cached, pl.DataFrame({"smiles": novel, "row": new}).cast(cached.schema)])
    del found
    # Score each packed catalogue row in increasing order, one bounded
    # transfer at a time. Bytes of the sparse cache are also walked once.
    utilities = np.empty((len(catalogue), len(model)), dtype=np.float64)
    for lo in range(0, len(catalogue), 1 << 17):
        hi = min(len(catalogue), lo + (1 << 17))
        utilities[lo:hi] = score(packed.take(catalogue[lo:hi]), model)
    resolved = scratch / "resolved-fp.parquet"
    cached.write_parquet(resolved)
    con = duckdb.connect(config={"threads": 2, "memory_limit": "900MB",
                                 "temp_directory": str(scratch / "cache-spill")})
    try:
        con.read_parquet(files).create_view("candidates")
        con.read_parquet(str(resolved)).create_view("resolved")
        matches = con.sql("""
            SELECT candidates.ordinal, resolved.row
            FROM candidates JOIN resolved USING (smiles)
            WHERE candidates.catalogue_row IS NULL
            ORDER BY candidates.ordinal
        """).fetchnumpy()
    finally:
        con.close()
    unique, back = np.unique(matches["row"], return_inverse=True)
    ids, _, offsets = cache.arrays()
    values = cached_scores(ids, offsets, unique, model)[back]
    return entries, (catalogue, utilities), (matches["ordinal"], values), {
        "distinct_morgan_requests": len(cached), "new_fingerprints": len(novel),
        "distinct_catalogue_candidates": len(catalogue),
    }


def attach_scores(frame, catalogue, sparse):
    values = np.full((len(frame), len(ARMS[2:])), np.nan)
    present = frame["catalogue_row"].is_not_null().to_numpy()
    rows = frame["catalogue_row"].drop_nulls().to_numpy()
    values[present] = catalogue[1][np.searchsorted(catalogue[0], rows)]
    ordinals = frame["ordinal"].to_numpy()
    indices = np.searchsorted(sparse[0], ordinals)
    if len(sparse[0]):
        bounded = np.minimum(indices, len(sparse[0]) - 1)
        matched = (indices < len(sparse[0])) & (sparse[0][bounded] == ordinals)
        values[matched] = sparse[1][indices[matched]]
    return frame.with_columns(pl.Series("plant", values[:, 0]), pl.Series("measurement", values[:, 1])).drop(
        "smiles", "formula", "db_member", "catalogue_row"
    )


def reference_cells(pairs):
    report = {}
    for value in (False, True):
        subset = pairs.filter(pl.col("referenced") == value)
        result = describe(subset)
        result["preferred_rival_fraction"] = {}
        for head in ARMS[2:]:
            a, b = pl.col(f"{head}_rival"), pl.col(f"{head}_truth")
            finite = subset.filter(a.is_finite() & b.is_finite())
            result["preferred_rival_fraction"][head] = {
                "n": len(finite), "fraction": finite.select((a > b).mean()).item(),
            }
        report[str(value)] = result
    return {"by_usable_reference": report, "bags_with_finite_inverse_rivals": len(pairs)}


def catalogue_truth_context(data, store, panel):
    witness = store.anchors.own[panel["mol_id"].to_numpy()]
    present = witness >= 0
    indexed = witness[present]
    db_rows = store.db_row[indexed]
    unique = np.unique(db_rows)
    database = data / "db/structures.parquet"
    root = store.meta["database"]
    info = database.stat()
    if (info.st_size, info.st_mtime_ns) != (root["bytes"], root["mtime_ns"]):
        raise ValueError("truth metadata database differs from the isomer release")
    counts = pl.from_arrow(take_rows(database, COUNTS, unique))
    popularity = counts.select(prior_score()).to_series().to_numpy()[np.searchsorted(unique, db_rows)]
    return panel.select("qid").with_columns(pl.Series("indexed", present)).filter("indexed").select(
        "qid", pl.Series("catalogue_annotation", annotated_aliases(store, indexed)),
        pl.Series("catalogue_obscurity", (popularity >= POPULARITY_EDGES[1]).astype(np.uint8)),
    )


def summarize_scope(subset, context, library_keys):
    if subset.is_empty():
        counts = pl.DataFrame(schema={"qid": pl.UInt32, "rows": pl.UInt32, "truth_drawings": pl.UInt32,
                                      "truth_keys": pl.UInt32, **dict.fromkeys((f"{a}_scored" for a in ARMS), pl.Boolean)})
        rank = pl.DataFrame(schema={"qid": pl.UInt32, **dict.fromkeys(ARMS, pl.Float64)})
    else:
        ids = subset["qid"].to_numpy()
        starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
        keys = subset["metric_key"].to_numpy()
        truth = subset["is_true"].to_numpy()
        scores = {arm: grouped_rr(starts, truth, subset[arm].to_numpy(), keys) for arm in ARMS}
        rank = pl.DataFrame({"qid": ids[starts], **scores})
        counts = subset.group_by("qid").agg(
            pl.len().alias("rows"), pl.col("is_true").sum().cast(pl.UInt32).alias("truth_drawings"),
            pl.col("metric_key").filter("is_true").drop_nulls().n_unique().alias("truth_keys"),
            *[pl.col(arm).filter("is_true").is_finite().any().alias(f"{arm}_scored") for arm in ARMS],
        )
    bound = (
        context.join(rank, on="qid", how="left", validate="1:1")
        .join(counts, on="qid", how="left", validate="1:1")
        .with_columns(
            pl.col(ARMS).fill_nan(None).fill_null(0.0),
            pl.col("rows", "truth_drawings", "truth_keys").fill_null(0),
            pl.col([f"{arm}_scored" for arm in ARMS]).fill_null(False),
        )
    )
    references = (
        frozen_rival_pairs(subset, bound, library_keys, ARMS[2:])
        if "guarded_inverse" in subset.columns and not subset.is_empty() else None
    )
    return bound, references


def describe_scores(rows, panel, reference_keys, catalogue_context, canonical):
    current = rows.group_by("qid").agg(
        pl.col("np").filter("is_true").any().alias("raw_annotation"),
        pl.col("is_true").any().alias("raw_truth"),
        pl.col("popularity").filter("is_true").max().alias("raw_pop"),
    )
    context = (
        panel.select("qid").join(catalogue_context, on="qid", how="left", validate="1:1")
        .join(current, on="qid", how="left", validate="1:1").select(
            "qid",
            (pl.col("catalogue_annotation").fill_null(False)
             | pl.col("raw_annotation").fill_null(False)).alias("annotated"),
            pl.coalesce((pl.col("raw_pop") >= POPULARITY_EDGES[1]).cast(pl.UInt8),
                        "catalogue_obscurity").alias("popularity_bin"),
            (pl.col("catalogue_annotation").is_not_null() | pl.col("raw_truth").fill_null(False))
            .alias("annotation_supported"),
        )
    )
    context = context.with_columns(pl.when("annotation_supported").then("annotated").alias("annotated"))
    frame = rows.with_columns(np_first=pl.col("popularity") + 1000 * pl.col("np").cast(pl.UInt8))
    admission = frame.filter(pl.col("known") | pl.col("is_true")).select(JOIN).unique()
    result = {}
    for name, subset in (
        ("known", frame.join(admission, on=JOIN, how="semi", maintain_order="left")),
        ("all", frame),
    ):
        result[name] = summarize_scope(subset, context, reference_keys)
        if canonical:
            result[f"{name}_canonical"] = summarize_scope(one_drawing_per_key(subset), context, reference_keys)
    return result


def build(data, model, workers, scratch, prepared, sidecars):
    files = {}

    def bind(path, signature):
        files[str(path)] = receipt.file_digest(data / path)
        if files[str(path)] != signature:
            raise ValueError(f"{path} differs from the bench binding")
        return data / path

    prior = load_model(model)
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    packed = PackedStore(store.path / "fp.npy", workers)
    cache = FingerprintCache(data / "cache" / CACHE.name / "morgan2-2048", _morgan_bits_chunk, val_dtype=None)
    bench = "bench/v3/dev"
    manifest = json.loads((data / bench / "binding.json").read_text())
    raw = pl.read_parquet(bind(f"{bench}/queries.parquet", manifest["outputs"]["queries.parquet"]))
    panels = raw.filter((pl.col("cls") == "C2") & pl.col("pool").is_in(["np", "pub"])).select(
        pl.col("qid").cast(pl.UInt32), "pool", "mol_id", pl.col("truth_formula").alias("formula")
    )
    key_dir = "bench/full_c2_keys/v1"
    key_manifest = json.loads((data / key_dir / "binding.json").read_text())
    pool = bind("eval_v2g/pool.parquet", key_manifest["inputs"]["eval_v2g/pool.parquet"])
    ordinals, metric_keys = [
        np.load(bind(f"{key_dir}/{name}", key_manifest["outputs"][name]), mmap_mode="r")
        for name in ("pool_rows.npy", "metric_keys.npy")
    ]
    np_header = json.loads((data / MATCHED / "np/result.json").read_text())
    np_rows = pl.read_parquet(bind(f"{MATCHED}/np-roster.parquet", np_header["roster"]), columns=["qid", "ordinal", "ik14"])
    np_rows = np_rows.with_row_index("inverse_row")
    reference_path = f"{REFIT}/reference"
    ref_header = json.loads((data / reference_path / "manifest.json").read_text())
    usable = pl.read_parquet(bind(f"{reference_path}/usable-library-owners.parquet",
                                  ref_header["outputs"]["usable-library-owners.parquet"]))
    bind("corpus/spectra_store/meta.parquet", ref_header["library-meta"])
    library = "corpus/structures.parquet"
    files[library] = receipt.file_digest(data / library)
    library_keys = (pl.read_parquet(data / library, columns=["mol_id", "key"])
                    .join(usable, on="mol_id", how="semi")["key"].unique())
    inverse_header = f"{MATCHED}/np/score-0000/manifest.json"
    score_header = json.loads(bind(
        inverse_header, np_header["scoring"]["np/score-0000/manifest.json"]
    ).read_text())
    if score_header["checkpoint"] != np_header["checkpoint"]:
        raise ValueError("referenced-rival anchor does not use the matched guarded inverse")
    inverse_name = f"{MATCHED}/np/score-0000/inverse.parquet"
    inverse = pl.read_parquet(
        bind(inverse_name, score_header["outputs"]["inverse.parquet"]),
        columns=["qid", "ik14", "joint_mean"],
    )

    if not inverse.select("qid", "ik14").equals(np_rows.select("qid", "ik14")):
        raise ValueError("NP reference diagnostic rows differ from the matched inverse archive")

    truth_context = catalogue_truth_context(data, store, panels)
    batches = {}
    all_misses = set()
    for arm in ("np", "pub"):
        panel = panels.filter(pl.col("pool") == arm).drop("pool").sort("qid")
        batches[arm] = []
        for offset in range(0, len(panel), 24):
            keys = panel.slice(offset, 24)
            if prepared is not None:
                path = prepared / f"{arm}-{offset}.parquet"
                files[f"prepared/{path.name}"] = receipt.file_digest(path)
                projection = pl.scan_parquet(path).select("qid", "metric_key", "smiles")
                if (not projection.select(pl.col("qid").is_in(keys["qid"].implode()).all()).collect().item()):
                    raise ValueError(f"unexpected query in {path}")
                all_misses.update(projection.filter(pl.col("metric_key").is_null())
                                  .select(pl.col("smiles").drop_nulls().unique()).collect().to_series().to_list())
                batches[arm].append((path, keys))
                continue
            qids = keys["qid"]
            if arm == "np":
                source = np_rows.filter(pl.col("qid").is_in(qids.implode())).sort("ordinal")
                ordinals_for_batch = source["ordinal"].to_numpy()
                candidates = pl.from_arrow(take_rows(pool, METADATA, ordinals_for_batch)).with_columns(
                    pl.Series("ordinal", ordinals_for_batch), inverse["joint_mean"][source["inverse_row"]]
                    .alias("guarded_inverse"),
                )
            else:
                candidates = (
                    pl.scan_parquet(pool, row_index_name="ordinal")
                    .filter(pl.col("qid").is_between(qids.min(), qids.max()))
                    .filter(pl.col("qid").is_in(qids.implode()))
                    .select("ordinal", *METADATA)
                    .join(keys.lazy(), on=["qid", "formula"], how="semi")
                    .collect(engine="streaming")
                )
            candidates = candidates.with_columns(
                NP.alias("np"), KNOWN.alias("known"),
                pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus").fill_null(False).alias("db_member"),
                prior_score().alias("popularity"),
            ).drop(*COUNTS, "in_pubchem", "in_coconut", "in_lotus", "in_library").sort("qid", "ordinal")
            candidates, misses = projected_keys(candidates, ordinals, metric_keys)
            all_misses.update(misses.to_list())
            path = scratch / f"{arm}-{offset}.parquet"
            candidates.write_parquet(path)
            batches[arm].append((path, keys))
    fallback = missing_keys(data, all_misses, workers)
    mapped, catalogue_scores, sparse_scores, input_counts = batch_scores(
        batches, scratch, store, packed, cache, prior, workers
    )
    scores_by_part = scratch / "utilities"
    scores_by_part.mkdir()
    # Spool small, scored query parts and release the global literal
    # lookup before running grouped metrics and alias reductions.
    for arm, parts in mapped.items():
        for path, _ in parts:
            candidates = restore_keys(pl.read_parquet(path), fallback)
            if arm == "np":
                ordered = candidates["ordinal"].sort()
                priority = pl.from_arrow(take_rows(pool, ["pc_n_cids"], ordered.to_numpy())).with_columns(
                    ordered.alias("ordinal")
                )
                candidates = candidates.join(priority, on="ordinal", validate="1:1", maintain_order="left")
            rows = attach_scores(candidates, catalogue_scores, sparse_scores)
            rows.write_parquet(scores_by_part / path.name)
    del catalogue_scores, sparse_scores, rows, candidates

    report = {}
    for arm, parts in mapped.items():
        scopes = ("known", "all", "known_canonical", "all_canonical") if arm == "np" else ("known", "all")
        outcomes = {scope: [] for scope in scopes}
        reference = {scope: [] for scope in scopes}
        total_rows = keyless_rows = 0
        for path, keys in parts:
            rows = pl.read_parquet(scores_by_part / path.name)
            rows.select("qid", "ordinal", "plant", "measurement").write_parquet(sidecars / path.name)
            for scope, (pairs, rivals) in describe_scores(
                rows, keys, library_keys, truth_context, canonical=arm == "np"
            ).items():
                outcomes[scope].append(pairs)
                if rivals is not None:
                    reference[scope].append(rivals)
            total_rows += len(rows)
            keyless_rows += rows["metric_key"].null_count()
        report[arm] = {}
        for scope, parts in outcomes.items():
            total = pl.concat(parts)
            statistics = describe(total)
            statistics["candidate_coverage"] = total.select(
                (pl.col("rows") == 0).sum().alias("missing_roster_bags"),
                (pl.col("truth_drawings") == 0).sum().alias("missing_truth_bags"),
                (pl.col("truth_keys") > 1).sum().alias("multi_metric_key_bags"),
                (pl.col("truth_drawings") > 1).sum().alias("multi_drawing_bags"),
                (~pl.col("annotation_supported")).sum().alias("unknown_annotation_bags"),
                *[((pl.col("truth_drawings") > 0) & ~pl.col(f"{name}_scored")).sum().alias(f"{name}_unscored_truth")
                  for name in ARMS],
            ).row(0, named=True)
            report[arm][scope] = statistics
        for scope, parts in reference.items():
            if parts:
                report[arm][scope]["reference_diagnostic"] = reference_cells(pl.concat(parts))
        report[arm].update(candidate_rows=total_rows, keyless_rows=keyless_rows)
    sidecar_files = {path.name: receipt.file_digest(path) for path in sorted(sidecars.glob("*.parquet"))}
    return {"panels": report, "inputs": files, "fit": receipt.file_digest(model / "fit.json"),
            "sidecars": sidecar_files, "distinct_key_fallback_requests": len(all_misses), "input_counts": input_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    scores = args.out.with_suffix(".scores")
    if scores.exists():
        raise FileExistsError(scores)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".legacy-") as scratch:
        projected = Path(scratch) / "projected"
        saved = Path(scratch) / "scores"
        projected.mkdir()
        saved.mkdir()
        with usage.Scope(whole=True, interval=.05) as scope:
            result = build(args.data.resolve(), args.model, args.workers, projected, args.prepared, saved)
        saved.rename(scores)
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    receipt.write(args.out, result | {
        "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
        "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
    })


if __name__ == "__main__":
    main()
