"""Spectrum-guided generation: edits of the database structures that resemble a query's best candidates.

Stage-A MakeFast v2 overlay:
- Pre-fetches Morgan2 fingerprints for all reference SMILES once across chunks.
- Uses fused single-parse `identities_and_featurise` + `chunk=256` edits in `guided_products`.
- Respects `CASMI_ISOMERS_DIR` when set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from numba import njit

from casmi.cache import cached_values
from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, morgan_cache, pack_morgan
from casmi.eval.candidates import BUCKET, window_buckets
from casmi.fingerprint_bits import _bits, _popcount
from casmi.generate import pipeline
from casmi.generate.edits import EDITS
from casmi.generate.morgan_rows import STORE, MorganRows, open_bound
from casmi.generate.pipeline import _identities, _products, c3_seed_exclusions
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
ISOMERS = ROOT / "data/e2s/isomers"
COMPACT_BATCH = 1 << 16  # at most 16 MiB of packed bits plus the bounded fallback for one gather
SPARE = 4
GUIDED_EDITS = tuple(
    i
    for i, e in enumerate(EDITS)
    if e.name
    in {
        "attach:methyl",
        "attach:hydroxyl",
        "attach:methoxy",
        "attach:acetyl",
        "redox:reduce_CC",
        "redox:oxidise_CC",
        "redox:alcohol_to_ketone",
        "redox:ketone_to_alcohol",
        "move:methyl",
        "move:hydroxyl",
        "move:methoxy",
    }
)


def reference_smiles(pool: pl.LazyFrame, ranked: pl.LazyFrame, refs: int, score: str = "rank_score") -> pl.DataFrame:
    """(qid, smiles) of each query's top `refs` candidates of `pool` (qid, ik14, smiles) by the stage-1 `score`
    of `ranked` (qid, ik14, score)."""
    top = (
        ranked.select("qid", "ik14", score)
        .sort(score, descending=True)
        .group_by("qid", maintain_order=True)
        .head(refs)
        .collect()
    )
    smiles = pool.select("qid", "ik14", "smiles").join(top.lazy(), on=["qid", "ik14"], how="semi")
    return smiles.collect().select("qid", "smiles").sort("qid")


def window_seeds(windows: pl.DataFrame, threads: int, *, indexed: bool = False) -> pl.DataFrame:
    """(qid, edit, seed_ik14, seed_smiles, seed_literature) of every database structure in each window
    (qid, edit, lo, hi)."""
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.register("w", window_buckets(windows).to_arrow())
    row = ", first(d.file_row_number) AS db_row" if indexed else ""
    option = ", file_row_number=true" if indexed else ""
    return con.execute(f"""
        SELECT w.qid, w.edit, d.ik14 AS seed_ik14, first(d.smiles) AS seed_smiles,
               max(coalesce(d.pc_literature, 0)) AS seed_literature {row}
        FROM read_parquet('{pipeline.DB}'{option}) d JOIN w ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = w.bucket
        WHERE d.mono BETWEEN w.lo AND w.hi
        GROUP BY w.qid, w.edit, d.ik14""").pl()


def catalogue_fingerprints(path: Path, compact: Path | None = None) -> MorganRows | tuple[np.ndarray, np.ndarray] | None:
    """The pinned compact store, or packed isomer fingerprints with their physical database row map."""
    header = path / "meta.json"
    if not header.is_file() and (compact is None or not (compact / "meta.json").is_file()):
        return None
    with pipeline.DB.open("rb") as db:
        sha = hashlib.file_digest(db, "sha256").hexdigest()
    if compact is not None and (store := open_bound(compact, sha)) is not None:
        print(f"guided Morgan: {store.rows} precomputed rows bound to database {sha[:8]}", flush=True)
        return store
    if not header.is_file():
        return None
    meta = json.loads(header.read_text())
    if meta.get("fingerprint") != f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits":
        raise ValueError(f"incompatible fingerprint definition at {path}")
    source = meta["database"]
    if sha != source["sha256"]:
        return None
    fp = np.asarray(np.load(path / "fp.npy", mmap_mode="r"))
    rows = np.asarray(np.load(path / "db_to_row.npy", mmap_mode="r"))
    if fp.shape != (meta["rows"], MORGAN_BITS // 64) or fp.dtype != np.uint64:
        raise ValueError(f"invalid packed fingerprints at {path}")
    if rows.shape != (source["rows"],) or rows.dtype != np.int32:
        raise ValueError(f"invalid database row map at {path}")
    return fp, rows


def _prefetch_ref_anchors(refs: pl.DataFrame, workers: int) -> dict[str, np.ndarray]:
    """Fetch packed Morgan2 fingerprints for all unique reference SMILES once across chunks."""
    if refs.is_empty():
        return {}
    uniq = refs["smiles"].unique()
    cache = morgan_cache()
    packed = np.empty((len(uniq), MORGAN_BITS // 64), np.uint64)
    morgan_rows = cache.rows(uniq, workers=workers)
    idx, _, off = cache.arrays()
    for start in range(0, len(uniq), 8192):
        stop = min(start + 8192, len(uniq))
        packed[start:stop] = pack_morgan(idx, off, morgan_rows[start:stop])
    return {s: packed[i] for i, s in enumerate(uniq.to_list())}


def seed_similarities(
    seeds: pl.DataFrame,
    refs: pl.DataFrame,
    catalogue,
    workers: int,
    *,
    ref_fp_map: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Read DB fingerprints by physical row, resolving only the uncovered drawings through the Morgan cache."""
    sim = np.zeros(seeds.height, np.float32)
    if seeds.is_empty() or refs.is_empty():
        return sim
    if isinstance(catalogue, MorganRows):
        qids = seeds["qid"].to_numpy()
        scored = np.flatnonzero(np.isin(qids, refs["qid"].to_numpy()))
        positions = scored[np.argsort(seeds["db_row"].to_numpy()[scored], kind="stable")]
        for start in range(0, len(positions), COMPACT_BATCH):
            part = positions[start : start + COMPACT_BATCH]
            part = part[np.argsort(qids[part], kind="stable")]
            subset = seeds[part]
            try:
                fp, ok = catalogue.packed(subset["db_row"].to_numpy(), subset["seed_smiles"])
            except (OSError, IndexError, ValueError):
                fp, ok = np.empty((0, MORGAN_BITS // 64), np.uint64), np.zeros(len(part), bool)
            rows = np.full(len(part), -1, np.int64)
            rows[ok] = np.arange(ok.sum())
            sub_refs = refs.filter(pl.col("qid").is_in(subset["qid"].unique().implode()))
            out = np.empty(len(part), np.float32)
            _seed_similarity_rows(subset, sub_refs, fp, rows, workers, out, ref_fp_map=ref_fp_map)
            sim[part] = out
        return sim
    if catalogue is None:
        fp = np.empty((0, MORGAN_BITS // 64), np.uint64)
        rows = np.full(seeds.height, -1, np.int64)
    else:
        fp, row_map = catalogue
        rows = row_map[seeds["db_row"].to_numpy()]
        if rows.min(initial=-1) < -1 or rows.max(initial=-1) >= len(fp):
            raise ValueError("guided database rows map outside the packed fingerprint store")
    _seed_similarity_rows(seeds, refs, fp, rows, workers, sim, ref_fp_map=ref_fp_map)
    return sim


def _seed_similarity_rows(
    seeds,
    refs,
    fp,
    rows,
    workers,
    sim,
    *,
    ref_fp_map: dict[str, np.ndarray] | None = None,
):
    s_q, r_q = seeds["qid"].to_numpy(), refs["qid"].to_numpy()
    missing = (rows < 0) & np.isin(s_q, r_q)
    has_miss = bool(missing.any())
    if not has_miss and ref_fp_map is not None:
        fallback = np.empty((0, MORGAN_BITS // 64), np.uint64)
        anchors = np.stack([ref_fp_map[s] for s in refs["smiles"].to_list()], axis=0)
    else:
        requested = pl.concat([seeds["seed_smiles"].filter(missing).rename("smiles"), refs["smiles"]]).unique()
        cache = morgan_cache()
        fallback = np.empty((len(requested), MORGAN_BITS // 64), np.uint64)
        if len(requested):
            morgan_rows = cache.rows(requested, workers=workers)
            idx, _, off = cache.arrays()
            for start in range(0, len(requested), 8192):
                stop = min(start + 8192, len(requested))
                fallback[start:stop] = pack_morgan(idx, off, morgan_rows[start:stop])
        at = {s: i for i, s in enumerate(requested)}
        if has_miss:
            rows[missing] = [-at[s] - 1 for s in seeds["seed_smiles"].filter(missing)]
        anchors = fallback[[at[s] for s in refs["smiles"]]]

    for qid in np.unique(r_q):
        lo = int(np.searchsorted(s_q, qid, "left"))
        hi = int(np.searchsorted(s_q, qid, "right"))
        if lo < hi:
            _nearest_reference(fp, fallback, rows[lo:hi], anchors[r_q == qid], sim[lo:hi])


@njit(cache=True)
def _nearest_reference(fp, fallback, rows, refs, out):
    counts = np.empty(len(refs), np.uint64)
    for n in range(len(refs)):
        counts[n] = _bits(refs[n])
    n_words = refs.shape[1]
    for i in range(len(rows)):
        row = rows[i]
        table, index = (fp, row) if row >= 0 else (fallback, -row - 1)
        seed = table[index]
        count = _bits(seed)
        best = 0.0
        for n in range(len(refs)):
            ref = refs[n]
            shared = np.uint64(0)
            for w in range(n_words):
                shared += _popcount(seed[w] & ref[w])
            union = count + counts[n] - shared
            if union:
                val = shared / union
                if val > best:
                    best = val
        out[i] = best


def select_seeds(
    masses: pl.DataFrame,
    refs: pl.DataFrame,
    k: int,
    ppm: float,
    workers: int,
    chunk_queries: int = 64,
    *,
    isomers: Path | None = None,
) -> pl.DataFrame:
    """Per (query, guided edit), the `k` structures of the edit's mass window most similar (Morgan
    Tanimoto, max over the references) to the query's references; with that similarity (`seed_sim`).
    `masses` is (qid, query_mass), `refs` (qid, smiles)."""
    edits = pl.DataFrame(
        {
            "edit": np.array(GUIDED_EDITS, np.int64),
            "delta": [round(float(EDITS[i].mass), 6) for i in GUIDED_EDITS],
        }
    )
    deltas = (
        edits.select("delta")
        .unique()
        .sort("delta")
        .with_row_index("window")
        .with_columns(pl.col("window").cast(pl.Int64))
    )
    edits = edits.join(deltas, on="delta")
    windows = (
        masses.join(deltas, how="cross")
        .with_columns(target=pl.col("query_mass") - pl.col("delta"))
        .select(
            "qid",
            pl.col("window").alias("edit"),
            lo=pl.col("target") * (1 - ppm * 1e-6),
            hi=pl.col("target") * (1 + ppm * 1e-6),
        )
    )
    env_iso = os.environ.get("CASMI_ISOMERS_DIR")
    iso_path = isomers if isomers is not None else (Path(env_iso) if env_iso else ISOMERS)
    catalogue = catalogue_fingerprints(iso_path, STORE if isomers is None else None)
    ref_fp_map = _prefetch_ref_anchors(refs, workers)

    qids = masses.sort("query_mass", "qid")["qid"].unique(maintain_order=True).to_numpy()
    out, t0 = [], time.perf_counter()
    for c in range(0, len(qids), chunk_queries):
        part = qids[c : c + chunk_queries]
        seeds = window_seeds(windows.filter(pl.col("qid").is_in(part)), workers, indexed=catalogue is not None).sort(
            "qid", "edit"
        )
        r = refs.filter(pl.col("qid").is_in(part))
        sim = seed_similarities(seeds, r, catalogue, workers, ref_fp_map=ref_fp_map)
        if catalogue is not None:
            seeds = seeds.drop("db_row")
        top = (
            seeds.with_columns(seed_sim=pl.Series(sim))
            .sort(["seed_sim", "seed_literature", "seed_ik14"], descending=[True, True, False])
            .group_by("qid", "edit", maintain_order=True)
            .head(k)
            .rename({"edit": "window"})
            .join(edits.select("window", "edit"), on="window")
            .drop("window")
        )
        out.append(top)
        print(
            f"seeds: queries {c + len(part)}/{len(qids)}, {seeds.height} window structures, "
            f"{time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    return pl.concat(out)


def guided_products(seeds: pl.DataFrame, workers: int) -> pl.DataFrame:
    """One row per (qid, product) of the seeds' edits, with the best-placed seed's provenance."""
    tasks = seeds.select("seed_smiles", "edit").unique().with_columns(
        task=pl.concat_str(pl.col("edit").cast(pl.String), "seed_smiles", separator="\t")
    )
    done = cached_values(
        pipeline.EDIT_CACHE,
        tasks["task"].to_list(),
        _products,
        {"products": pl.List(pl.String)},
        workers,
        chunk=256,
        key="task",
    )
    products = (
        tasks.join(done, on="task")
        .select("seed_smiles", "edit", pl.col("products").alias("smiles"))
        .explode("smiles")
        .drop_nulls("smiles")
    )
    names = pl.DataFrame({"edit": np.arange(len(EDITS), dtype=np.int64), "edit_name": [e.name for e in EDITS]})
    gen = seeds.join(products, on=["seed_smiles", "edit"]).join(names, on="edit")
    try:
        from casmi.stage1_fast import identities_and_featurise

        ident = identities_and_featurise(
            gen["smiles"].unique().to_list(),
            workers=workers,
            identity_cache=pipeline.IDENTITY_CACHE,
        )
    except Exception:  # noqa: BLE001 - safe fallback to stock identity cache
        ident = cached_values(
            pipeline.IDENTITY_CACHE,
            gen["smiles"].unique().to_list(),
            _identities,
            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
            workers,
            chunk=256,
        )
    gen = gen.join(ident, on="smiles").filter(pl.col("ik14").is_not_null() & (pl.col("ik14") != pl.col("seed_ik14")))
    return (
        gen.sort(
            ["seed_sim", "seed_literature", "seed_ik14", "edit_name", "smiles"],
            descending=[True, True, False, False, False],
        )
        .group_by("qid", "ik14", maintain_order=True)
        .agg(
            pl.col("smiles").first(),
            pl.col("formula").first(),
            pl.col("mono").first(),
            pl.col("edit_name").first(),
            pl.col("seed_ik14").first(),
            pl.col("seed_sim").first(),
            pl.col("seed_literature").first(),
            pl.len().alias("n_routes"),
        )
        .sort("qid", "ik14")
    )


def guided(
    masses: pl.DataFrame,
    refs: pl.DataFrame,
    k: int,
    ppm: float,
    workers: int,
    c3_truth: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Guided products (`guided_products`) for every query of `masses` (qid, query_mass)."""
    seeds = select_seeds(masses, refs, k + (SPARE if c3_truth is not None else 0), ppm, workers)
    if c3_truth is not None:
        seeds = seeds.join(c3_seed_exclusions(seeds, c3_truth, workers), on=["qid", "seed_ik14"], how="anti")
    seeds = (
        seeds.sort(["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"], descending=[False, False, True, True, False])
        .group_by("qid", "edit", maintain_order=True)
        .head(k)
    )
    print(f"seeds: {seeds.height} (query, edit, seed) rows", flush=True)
    gen = guided_products(seeds, workers)
    per_q = gen.group_by("qid").len()["len"]
    print(
        f"guided products: {gen.height}; per query median {per_q.median()}, 90th percentile {per_q.quantile(0.9)}",
        flush=True,
    )
    return gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True, help="the pool stage 1 ranked (qid, ik14, smiles, query_mass)")
    ap.add_argument("--ranked", type=Path, required=True, help="its stage-1 ranking (rank_score)")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=20, help="seeds per (query, edit)")
    ap.add_argument("--refs", type=int, default=5, help="top stage-1 candidates the seeds are compared with")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    masses = pl.scan_parquet(args.pool).group_by("qid").agg(pl.col("query_mass").first()).collect().sort("qid")
    refs = reference_smiles(pl.scan_parquet(args.pool), pl.scan_parquet(args.ranked), args.refs)
    queries = read_queries(args.queries)
    c3 = None
    if "cls" in queries.columns:
        c3 = queries.filter(pl.col("cls") == "C3").select(pl.col("qid").cast(masses["qid"].dtype), "key", "smiles")
    gen = guided(masses, refs, args.k, args.ppm, args.workers, c3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gen.write_parquet(args.out)


if __name__ == "__main__":
    main()
