"""Strict prior-only reads on bench-v3 C2 truth-formula eval_v2g rows."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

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
from casmi.prior2.packed_store import PackedStore
from scripts.prior2.read_prior import ARMS, describe, load_model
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


def add_scores(candidates, store, packed, cache, model, workers):
    # Resolve catalogue rows by standard key and actual formula.
    # Generated and library-only drawings join the shared sparse cache.
    q = candidates.filter(pl.col("db_member")).select("ik14", "formula").unique()
    rows = store.rows_by_key(q["ik14"].to_list(), q["formula"].to_list())
    available = rows >= 0
    unique = np.unique(rows[available])
    utilities = score(packed.take(unique), model)
    known = q.with_columns(pl.Series("row", rows)).filter(pl.col("row") >= 0).with_columns(
        pl.Series("plant", utilities[np.searchsorted(unique, rows[available]), 0]),
        pl.Series("measurement", utilities[np.searchsorted(unique, rows[available]), 1]),
    ).drop("row")
    frame = candidates.join(known, on=["ik14", "formula"], how="left",
                            validate="m:1", maintain_order="left")
    missing = frame.filter(pl.col("plant").is_null())["smiles"].drop_nulls().unique().sort()
    if not len(missing):
        return frame, 0, 0
    cached = cache.found(missing)
    novel = missing.filter(~missing.is_in(cached["smiles"].implode()))
    matches = cached
    if len(novel):
        new = cache.rows(novel, workers=workers)
        matches = pl.concat([cached, pl.DataFrame({"smiles": novel, "row": new}).cast(cached.schema)])
    cache_ids = matches["row"].to_numpy()
    index, _, offsets = cache.arrays()
    unique, back = np.unique(cache_ids, return_inverse=True)
    values = cached_scores(index, offsets, unique, model)[back]
    generated = pl.DataFrame({
        "smiles": matches["smiles"], "_plant": values[:, 0], "_measurement": values[:, 1],
    })
    return (
        frame.join(generated, on="smiles", how="left", validate="m:1", maintain_order="left").with_columns(
            plant=pl.coalesce("plant", "_plant"), measurement=pl.coalesce("measurement", "_measurement"),
        ).drop("_plant", "_measurement"),
        len(missing), len(novel),
    )


def reference_pairs(frame, per_query, library_keys):
    rival = (
        frame.filter(~pl.col("is_true") & pl.col("guarded_inverse").is_finite())
        .sort("qid", "guarded_inverse", "metric_key", descending=[False, True, False], nulls_last=True)
        .unique("qid", keep="first")
        .select("qid", pl.col("metric_key").is_in(library_keys.implode()).fill_null(False).alias("referenced"),
                pl.col("plant", "measurement").name.suffix("_rival"))
    )
    truth = frame.filter("is_true").group_by("qid").agg(
        pl.col("plant", "measurement").max().name.suffix("_truth")
    )
    return per_query.join(rival, on="qid", validate="1:1").join(truth, on="qid", validate="1:1")


def reference_cells(pairs):
    report = {}
    for value in (False, True):
        subset = pairs.filter(pl.col("referenced") == value)
        result = describe(subset)
        result["preferred_rival_fraction"] = subset.select(
            *[(pl.col(f"{head}_rival") > pl.col(f"{head}_truth")).mean().alias(head) for head in ARMS[2:]]
        ).row(0, named=True)
        report[str(value)] = result
    return {"by_usable_reference": report, "bags_with_finite_inverse_rivals": len(pairs)}


def describe_scores(rows, panel, library_keys):
    frame = rows.with_columns(
        annotated=pl.col("np").filter("is_true").any().over("qid"),
        truth_pop=pl.col("popularity").filter("is_true").max().over("qid"),
    ).with_columns(
        popularity_bin=(pl.col("truth_pop") >= POPULARITY_EDGES[1]).cast(pl.UInt8),
        np_first=pl.col("popularity") + 1000 * pl.col("np").cast(pl.UInt8),
    )
    # Match the established known-roster admission at (qid, standard key).
    admission = frame.filter(pl.col("known") | pl.col("is_true")).select(JOIN).unique()
    result = {}
    for name, subset in (
        ("known", frame.join(admission, on=JOIN, how="semi", maintain_order="left")),
        ("all", frame),
    ):
        ids = subset["qid"].to_numpy()
        starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
        keys = subset["metric_key"].to_numpy()
        truth = subset["is_true"].to_numpy()
        columns = {arm: grouped_rr(starts, truth, subset[arm].to_numpy(), keys) for arm in ARMS}
        pairs = (
            pl.DataFrame({"qid": ids[starts], **columns})
            .join(frame.select("qid", "annotated", "popularity_bin").unique(), on="qid", validate="1:1")
        )
        bound = panel.select("qid").join(pairs, on="qid", how="left", validate="1:1")
        if bound["annotated"].null_count():
            raise ValueError("a panel bag was lost from the fixed truth-formula roster")
        references = reference_pairs(subset, bound, library_keys) if "guarded_inverse" in subset.columns else None
        result[name] = bound, references
    return result


def build(data, model, workers, scratch):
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
        pl.col("qid").cast(pl.UInt32), "pool", pl.col("truth_formula").alias("formula")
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
    library = "library/structures.parquet"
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

    batches = {}
    all_misses = set()
    for arm in ("np", "pub"):
        panel = panels.filter(pl.col("pool") == arm).drop("pool").sort("qid")
        batches[arm] = []
        for offset in range(0, len(panel), 24):
            keys = panel.slice(offset, 24)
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

    report = {}
    for arm, parts in batches.items():
        outcomes = {"known": [], "all": []}
        reference = {"known": [], "all": []}
        lookups = new_fingerprints = total_rows = keyless_rows = 0
        for path, keys in parts:
            candidates = restore_keys(pl.read_parquet(path), fallback)
            score_parts = []
            for offset in range(0, len(candidates), 1 << 17):
                scored, distinct, novel = add_scores(
                    candidates.slice(offset, 1 << 17), store, packed, cache, prior, workers
                )
                score_parts.append(scored.drop("smiles", "ordinal", "formula", "db_member"))
                lookups += distinct
                new_fingerprints += novel
            rows = pl.concat(score_parts)
            for scope, (pairs, rivals) in describe_scores(rows, keys, library_keys).items():
                outcomes[scope].append(pairs)
                if rivals is not None:
                    reference[scope].append(rivals)
            total_rows += len(rows)
            keyless_rows += rows["metric_key"].null_count()
        report[arm] = {scope: describe(pl.concat(parts)) for scope, parts in outcomes.items()}
        for scope, parts in reference.items():
            if parts:
                report[arm][scope]["reference_diagnostic"] = reference_cells(pl.concat(parts))
        report[arm].update(candidate_rows=total_rows, keyless_rows=keyless_rows,
                           fingerprint_lookup_requests=lookups, new_fingerprints=new_fingerprints)
    return {"panels": report, "inputs": files, "fit": receipt.file_digest(model / "fit.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".legacy-") as scratch:
        with usage.Scope(whole=True, interval=.05) as scope:
            result = build(args.data.resolve(), args.model, args.workers, Path(scratch))
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    receipt.write(args.out, result | {
        "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
        "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
    })


if __name__ == "__main__":
    main()
