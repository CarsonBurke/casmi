"""Spectrum-guided generation: edits of the database structures that resemble a query's best candidates.

`casmi.generate.pipeline` seeds from COCONUT/LOTUS only. The C3 truths it misses are, for half of the
headline's, one edit away from a PubChem-only structure (`casmi.studies.c3_reach`), but an edit's mass
window holds thousands of database structures (median 7,009). The query's own stage-1 ranking finds the
seed: ranked by Morgan Tanimoto to the query's top stage-1 candidates, a true seed is within the window's
top 20 for 72 % of reachable truths (`casmi.studies.c3_seed_rank`). So per (query, edit) the `--k` window
structures most similar to the top `--refs` candidates are seeds, from any source, and their products
are added to the pool (`casmi.eval.pool --guided`).

At test time (`casmi.submit`, with a guided stage-1 ranker) the same runs after stage 1 on the retrieved
and NP-generated pool; then the new products are scored and stage 1 runs again, by the ranker trained on
the guided eval pool. On the eval, C3 queries drop the seeds that exist only because the
truth is known (`c3_seed_exclusions`), as the NP-seeded generator does.

    python -m casmi.generate.guided --pool data/eval_v2/pool.parquet \\
        --ranked data/eval_v2/ranked_v3_frag_hn_nosid.parquet --out data/eval_v2g/guided.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from casmi.generate.pipeline import _identities, _products, c3_seed_exclusions
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]
ISOMERS = ROOT / "data/e2s/isomers"
MORGAN_ROWS = ROOT / "data/e2s/morgan_rows"  # `casmi.generate.morgan_rows`: the catalogue shipped to Kaggle
SPARE = 4
# The edits whose seeds regenerate missed C3 truths (`c3_reach`: attach methyl, hydroxyl and methoxy, the
# redox pairs and the moves cover all but a handful). Detach is left out: its seed would be the truth with a
# group added, a derivative of it, which a novel compound does not have.
GUIDED_EDITS = tuple(i for i, e in enumerate(EDITS) if e.name in {
    "attach:methyl", "attach:hydroxyl", "attach:methoxy", "attach:acetyl",
    "redox:reduce_CC", "redox:oxidise_CC", "redox:alcohol_to_ketone", "redox:ketone_to_alcohol",
    "move:methyl", "move:hydroxyl", "move:methoxy"})


def reference_smiles(pool: pl.LazyFrame, ranked: pl.LazyFrame, refs: int, score: str = "rank_score") -> pl.DataFrame:
    """(qid, smiles) of each query's top `refs` candidates of `pool` (qid, ik14, smiles) by the stage-1 `score`
    of `ranked` (qid, ik14, score)."""
    top = (ranked.select("qid", "ik14", score).sort(score, descending=True)
           .group_by("qid", maintain_order=True).head(refs).collect())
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
        WHERE d.mono BETWEEN w.lo AND w.hi GROUP BY w.qid, w.edit, d.ik14""").pl()


class DenseRows:
    """`isomers/fp.npy` (packed, in the isomer store's order) through its database row map: the catalogue where the
    isomer store is (bound to the database by its SHA-256)."""

    def __init__(self, fp: np.ndarray, row_map: np.ndarray):
        self.fp, self.row_map = fp, row_map

    def lookup(self, db_rows: np.ndarray, smiles: pl.Series) -> tuple[np.ndarray, np.ndarray]:
        rows = self.row_map[db_rows].astype(np.int64)
        if rows.min(initial=-1) < -1 or rows.max(initial=-1) >= len(self.fp):
            raise ValueError("guided database rows map outside the packed fingerprint store")
        return self.fp, rows


class CompactRows:
    """`casmi.generate.morgan_rows`, the database's bits by physical row, each row bound to its drawing by its
    SMILES hash: the catalogue on Kaggle, which has no isomer store and another copy of the database file."""

    def __init__(self, store):
        self.store = store

    def lookup(self, db_rows: np.ndarray, smiles: pl.Series) -> tuple[np.ndarray, np.ndarray]:
        fp, ok = self.store.fingerprints(db_rows, smiles.to_arrow())
        # Rows it does not vouch for are exact through the cache, only slow: say how many, so a store that stopped
        # matching its database (every row through RDKit, hours on Kaggle) shows in the log.
        print(f"seeds: morgan-rows vouched for {int(ok.sum())}/{len(ok)} window structures", flush=True)
        return fp, np.where(ok, np.arange(len(db_rows)), -1)


def catalogue_fingerprints(path: Path, compact: Path | None = None) -> DenseRows | CompactRows | None:
    """The database's packed Morgan fingerprints by physical row: the isomer store's at `path` when it is of this
    database, else the morgan-rows store at `compact` (`MORGAN_ROWS`), else None (every seed through the cache)."""
    header = path / "meta.json"
    if header.is_file():
        meta = json.loads(header.read_text())
        if meta.get("fingerprint") != f"morgan{MORGAN_RADIUS}-{MORGAN_BITS} bits":
            raise ValueError(f"incompatible fingerprint definition at {path}")
        source = meta["database"]
        with pipeline.DB.open("rb") as db:
            if hashlib.file_digest(db, "sha256").hexdigest() == source["sha256"]:
                fp = np.asarray(np.load(path / "fp.npy", mmap_mode="r"))
                rows = np.asarray(np.load(path / "db_to_row.npy", mmap_mode="r"))
                if fp.shape != (meta["rows"], MORGAN_BITS // 64) or fp.dtype != np.uint64:
                    raise ValueError(f"invalid packed fingerprints at {path}")
                if rows.shape != (source["rows"],) or rows.dtype != np.int32:
                    raise ValueError(f"invalid database row map at {path}")
                return DenseRows(fp, rows)
    if compact is not None:
        from casmi.generate.morgan_rows import open_store

        store = open_store(compact)
        if store is not None:
            return CompactRows(store)
    return None


def seed_similarities(seeds: pl.DataFrame, refs: pl.DataFrame, catalogue, workers: int) -> np.ndarray:
    """Read DB fingerprints by physical row, resolving only the uncovered drawings through the Morgan cache."""
    sim = np.zeros(seeds.height, np.float32)
    if seeds.is_empty() or refs.is_empty():
        return sim
    s_q, r_q = seeds["qid"].to_numpy(), refs["qid"].to_numpy()
    scored = np.isin(s_q, r_q)
    rows = np.full(seeds.height, -1, np.int64)
    if catalogue is None:
        fp = np.empty((0, MORGAN_BITS // 64), np.uint64)
    else:
        fp, rows[scored] = catalogue.lookup(seeds["db_row"].to_numpy()[scored], seeds["seed_smiles"].filter(scored))
    missing = (rows < 0) & scored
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
    rows[missing] = [-at[s] - 1 for s in seeds["seed_smiles"].filter(missing)]
    anchors = fallback[[at[s] for s in refs["smiles"]]]
    for q in np.unique(r_q):
        lo, hi = np.searchsorted(s_q, q, "left"), np.searchsorted(s_q, q, "right")
        if lo < hi:
            _nearest_reference(fp, fallback, rows[lo:hi], anchors[r_q == q], sim[lo:hi])
    return sim


@njit(cache=True)
def _nearest_reference(fp, fallback, rows, refs, out):
    counts = np.array([_bits(ref) for ref in refs])
    for i, row in enumerate(rows):
        table, index = (fp, row) if row >= 0 else (fallback, -row - 1)
        seed = table[index]
        count = _bits(seed)
        best = 0.0
        for n, ref in enumerate(refs):
            shared = np.uint64(0)
            for w in range(len(seed)):
                shared += _popcount(seed[w] & ref[w])
            union = count + counts[n] - shared
            if union:
                best = max(best, shared / union)
        out[i] = best


def select_seeds(masses: pl.DataFrame, refs: pl.DataFrame, k: int, ppm: float, workers: int,
                 chunk_queries: int = 64, *, isomers: Path | None = None,
                 morgan_rows: Path | None = None) -> pl.DataFrame:
    """Per (query, guided edit), the `k` structures of the edit's mass window most similar (Morgan
    Tanimoto, max over the references) to the query's references; with that similarity (`seed_sim`).
    `masses` is (qid, query_mass), `refs` (qid, smiles). The window structures' fingerprints come from the
    catalogue (`catalogue_fingerprints`: `isomers`, default `ISOMERS`, else `morgan_rows`, default `MORGAN_ROWS`)
    and, for those it lacks, the Morgan cache; the result does not depend on which."""
    # Edits of one formula delta share a window (the moves; each redox pair): scanned and ranked once.
    edits = pl.DataFrame({"edit": np.array(GUIDED_EDITS, np.int64),
                          "delta": [round(float(EDITS[i].mass), 6) for i in GUIDED_EDITS]})
    deltas = edits.select("delta").unique().sort("delta").with_row_index("window").with_columns(pl.col("window").cast(pl.Int64))
    edits = edits.join(deltas, on="delta")
    windows = masses.join(deltas, how="cross").with_columns(target=pl.col("query_mass") - pl.col("delta")).select(
        "qid", pl.col("window").alias("edit"), lo=pl.col("target") * (1 - ppm * 1e-6), hi=pl.col("target") * (1 + ppm * 1e-6))
    catalogue = catalogue_fingerprints(isomers or ISOMERS, morgan_rows or MORGAN_ROWS)
    # Chunks of queries close in mass share window structures.
    qids = masses.sort("query_mass", "qid")["qid"].unique(maintain_order=True).to_numpy()
    out, t0 = [], time.perf_counter()
    for c in range(0, len(qids), chunk_queries):
        part = qids[c : c + chunk_queries]
        seeds = window_seeds(windows.filter(pl.col("qid").is_in(part)), workers, indexed=catalogue is not None).sort("qid", "edit")
        r = refs.filter(pl.col("qid").is_in(part))
        sim = seed_similarities(seeds, r, catalogue, workers)
        if catalogue is not None:
            seeds = seeds.drop("db_row")
        top = (seeds.with_columns(seed_sim=pl.Series(sim))
               .sort(["seed_sim", "seed_literature", "seed_ik14"], descending=[True, True, False])
               .group_by("qid", "edit", maintain_order=True).head(k)
               .rename({"edit": "window"}).join(edits.select("window", "edit"), on="window").drop("window"))
        out.append(top)
        print(f"seeds: queries {c + len(part)}/{len(qids)}, {seeds.height} window structures, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    return pl.concat(out)


def guided_products(seeds: pl.DataFrame, workers: int) -> pl.DataFrame:
    """One row per (qid, product) of the seeds' edits, with the best-placed seed's provenance: edit name,
    seed ik14, its similarity to the references and literature count, and the number of routes."""
    tasks = seeds.select("seed_smiles", "edit").unique().with_columns(
        task=pl.concat_str(pl.col("edit").cast(pl.String), "seed_smiles", separator="\t"))
    done = cached_values(pipeline.EDIT_CACHE, tasks["task"].to_list(), _products, {"products": pl.List(pl.String)}, workers,
                         chunk=64, key="task")
    products = (tasks.join(done, on="task").select("seed_smiles", "edit", pl.col("products").alias("smiles"))
                .explode("smiles").drop_nulls("smiles"))
    names = pl.DataFrame({"edit": np.arange(len(EDITS), dtype=np.int64), "edit_name": [e.name for e in EDITS]})
    gen = seeds.join(products, on=["seed_smiles", "edit"]).join(names, on="edit")
    ident = cached_values(pipeline.IDENTITY_CACHE, gen["smiles"].unique().to_list(), _identities,
                          {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
    # A route whose product is its own seed under another SMILES (a move back to the group's host, which
    # drops the stereo there) is no edit: without this, the references themselves would come out `guided`.
    gen = gen.join(ident, on="smiles").filter(pl.col("ik14").is_not_null() & (pl.col("ik14") != pl.col("seed_ik14")))
    # One row per (qid, ik14) (SMILES variants: stereo, tautomers), with the best-placed route's provenance.
    return (gen.sort(["seed_sim", "seed_literature", "seed_ik14", "edit_name", "smiles"],
                     descending=[True, True, False, False, False])
            .group_by("qid", "ik14", maintain_order=True).agg(
                pl.col("smiles").first(), pl.col("formula").first(), pl.col("mono").first(), pl.col("edit_name").first(),
                pl.col("seed_ik14").first(), pl.col("seed_sim").first(), pl.col("seed_literature").first(),
                pl.len().alias("n_routes"))
            .sort("qid", "ik14"))


def guided(masses: pl.DataFrame, refs: pl.DataFrame, k: int, ppm: float, workers: int,
           c3_truth: pl.DataFrame | None = None) -> pl.DataFrame:
    """Guided products (`guided_products`) for every query of `masses` (qid, query_mass) from the `k` seeds per
    (query, guided edit) most similar to its references `refs` (qid, smiles). With `c3_truth` (qid, key,
    smiles), those queries simulate class 3 as `casmi.generate.pipeline.generate`'s do: seeds that exist only
    because the truth is known are dropped (`c3_seed_exclusions`), from `SPARE` more per window, so that the
    test's databases, which lack those records, do not give a test query more seeds than an eval one."""
    seeds = select_seeds(masses, refs, k + (SPARE if c3_truth is not None else 0), ppm, workers)
    if c3_truth is not None:
        seeds = seeds.join(c3_seed_exclusions(seeds, c3_truth, workers), on=["qid", "seed_ik14"], how="anti")
    seeds = (seeds.sort(["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"], descending=[False, False, True, True, False])
             .group_by("qid", "edit", maintain_order=True).head(k))
    print(f"seeds: {seeds.height} (query, edit, seed) rows", flush=True)
    gen = guided_products(seeds, workers)
    per_q = gen.group_by("qid").len()["len"]
    print(f"guided products: {gen.height}; per query median {per_q.median()}, 90th percentile {per_q.quantile(0.9)}",
          flush=True)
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
