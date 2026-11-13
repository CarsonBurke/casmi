"""Repair round: isomers of each query's best-ranked candidates, as new candidates.

Generation (`casmi.generate.pipeline`, `casmi.generate.guided`) edits database seeds chosen before the final
ranking; a truth the pool lacks is often an isomer of what the final ranking puts on top instead
(`casmi.studies.repair_reach`). This round takes each query's top `--k` candidates of a ranking as seeds
and applies the isomerising edits (`casmi.generate.isomers`: re-attached substituents, re-wired rings,
shifted double bonds and carbonyls, and the vocabulary's moves). Every product keeps its seed's formula,
so it stays in the query's mass window (checked to `--ppm` of the query mass, as the pool's retrieval is).

Products are identified by the metric key (`casmi.chem.metric_key`): one row per (query, key), with the
best route's provenance (the seed's rank, the edit, its span) and the number of routes. A product already
a candidate of the query (same InChIKey14, or a tautomer of one: the same metric key) is dropped. The key
(tens of ms a structure) is computed only where a tautomer could share it (`tautomer_keys`); elsewhere the
InChIKey14 stands in, as in `casmi.eval.pool.dedupe_tautomers`. `--max-group`
and `--ring-reach` cap the round's size (`span` of `move:any` and `rewire:ring`).

    python -m casmi.generate.repair --pool data/eval_v2g/pool.parquet \\
        --ranked data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet --out data/eval_v2g/repair.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import resource
from collections.abc import Callable
from pathlib import Path

import polars as pl
from rdkit import RDLogger

from casmi import chem
from casmi.cache import CACHE, cached_values
from casmi.chem import metric_key
from casmi.eval.candidates import _hill
from casmi.generate import edits, isomers
from casmi.generate.pipeline import _identities
from casmi.queries import read_queries
from casmi.structure.digests import skeletons
from casmi.structure.skeleton import skeleton_digest

# Isomers depend on the edit definitions and the chemistry helpers they use: any change starts a new cache.
ISOMER_CACHE = CACHE / "isomers_{}".format(
    hashlib.sha1(b"".join(Path(m.__file__).read_bytes() for m in (isomers, edits, chem))).hexdigest()[:12])
MAX_GROUP = 8
# Heap per worker: RDKit's tautomer canonicalisation (the metric key) of a few products with many tautomeric
# sites grows without bound; such a product gets no key (and is dropped) instead of exhausting the machine.
WORKER_HEAP = 5 << 29  # 2.5 GiB
RING_REACH = 3
OP_ORDER = {op: i for i, op in enumerate(isomers.OPS)}


def _bounded_key(smiles: str) -> str | None:
    try:
        return metric_key(smiles)
    except MemoryError:
        print(f"metric key: out of memory on {smiles}", flush=True)
        return None


def _identities_and_skeletons(smiles: list[str]) -> list[tuple[str | None, str | None, float | None, int]]:
    """(standard ik14, formula, monoisotopic mass, skeleton digest `casmi.structure.skeleton.skeleton_digest`;
    0: none) of each product. Computed here, not read from the structure stores: products are seen once."""
    RDLogger.DisableLog("rdApp.*")
    return [(*ident, skeleton_digest(s)) for ident, s in zip(_identities(smiles), smiles, strict=True)]


def _keys(smiles: list[str]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    return [_bounded_key(s) for s in smiles]


def _limit_heap() -> None:
    resource.setrlimit(resource.RLIMIT_DATA, (WORKER_HEAP, WORKER_HEAP))


def _map(fn: Callable[[list[str]], list], items: list[str], workers: int, chunk: int = 512) -> list:
    """`fn` over chunks of `items` in `workers` processes, results in order.

    Products are novel structures, seen once: unlike the identities and keys of database structures they are
    not worth the shared caches (`casmi.cache.cached_values`), whose lookups cost more than they save here."""
    chunks = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    with mp.get_context("forkserver").Pool(workers, initializer=_limit_heap, maxtasksperchild=50) as pool:
        return [r for part in pool.imap(fn, chunks, chunksize=1) for r in part]


def _isomer_lists(smiles: list[str]) -> list[tuple[list[str] | None, list[str] | None, list[int] | None]]:
    """(products, edits, spans) of each seed (`casmi.generate.isomers.isomers`); None when RDKit rejects it."""
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        try:
            iso = isomers.isomers(s)
        except (RuntimeError, ValueError, TypeError):  # TypeError: RDKit's Boost.Python argument errors
            out.append((None, None, None))
            continue
        out.append(([p for p, _, _ in iso], [op for _, op, _ in iso], [span for _, _, span in iso]))
    return out


def top_seeds(pool: pl.LazyFrame, ranked: pl.LazyFrame, k: int, score: str = "rank_score") -> pl.DataFrame:
    """(qid, seed_rank, seed_ik14, seed_smiles, query_mass): each query's top `k` candidates of `pool` (qid,
    ik14, smiles, query_mass) by `score` of `ranked` (qid, ik14, score); ties by ik14."""
    top = (ranked.select("qid", "ik14", score).sort(["qid", score, "ik14"], descending=[False, True, False])
           .group_by("qid", maintain_order=True).head(k)
           .with_columns(seed_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid")).collect())
    pool = pool.filter(pl.col("qid").is_in(top["qid"].unique().implode()))
    return (top.lazy().join(pool.select("qid", "ik14", "smiles", "query_mass"), on=["qid", "ik14"])
            .select("qid", "seed_rank", pl.col("ik14").alias("seed_ik14"), pl.col("smiles").alias("seed_smiles"),
                    "query_mass")
            .sort("qid", "seed_rank").collect())


def isomer_routes(seeds: pl.DataFrame, workers: int, max_group: int = MAX_GROUP,
                  ring_reach: int = RING_REACH) -> pl.DataFrame:
    """Every route (one per seed row and product) of `seeds` (qid, seed_rank, seed_ik14, seed_smiles, ...):
    the seed columns plus `smiles`, `edit_name` and `span`, within the caps."""
    done = cached_values(ISOMER_CACHE, seeds["seed_smiles"].unique().to_list(), _isomer_lists,
                         {"products": pl.List(pl.String), "ops": pl.List(pl.String), "spans": pl.List(pl.Int32)},
                         workers, chunk=8)
    rejected = done["products"].null_count()
    if rejected:
        print(f"isomers: {rejected} seeds rejected by RDKit", flush=True)
    routes = (seeds.join(done.rename({"smiles": "seed_smiles"}), on="seed_smiles")
              .explode("products", "ops", "spans").drop_nulls("products")
              .rename({"products": "smiles", "ops": "edit_name", "spans": "span"}))
    return routes.filter(((pl.col("edit_name") != "move:any") | (pl.col("span") <= max_group))
                         & ((pl.col("edit_name") != "rewire:ring") | (pl.col("span") <= ring_reach)))


def _with_hill(df: pl.DataFrame) -> pl.DataFrame:
    forms = df.select("formula").unique()
    forms = forms.with_columns(hill=pl.Series([_hill(f) for f in forms["formula"].to_list()], dtype=pl.String))
    return df.join(forms, on="formula")


def tautomer_keys(products: pl.DataFrame, pool: pl.LazyFrame, workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Metric keys where they can matter, as `casmi.eval.candidates.label_truth` computes them: tautomers share
    the formula and skeleton (`casmi.structure.skeleton`; the pool's by structure id), so the key (tens of ms a structure) is computed only for products
    (qid, ik14, smiles, formula, skel) sharing both with another product of the query or with a candidate of
    the query in `pool` (qid, smiles, formula), and for those candidates. Returns (qid, ik14, key) of those
    products and the (qid, key) of those candidates."""
    p = _with_hill(products)
    shared = (p.group_by("qid", "hill", "skel").agg(pl.col("ik14").n_unique().alias("n"))
              .filter(pl.col("n") > 1).drop("n"))
    pool = pool.filter(pl.col("qid").is_in(products["qid"].unique().implode()))
    pforms = _with_hill(pool.select("formula").unique().collect())
    wanted = p.select("qid", "hill").unique().join(pforms, on="hill").select("qid", "formula")
    rows = pool.select("qid", "smiles", "formula").join(wanted.lazy(), on=["qid", "formula"], how="semi").collect()
    rows = rows.join(pforms, on="formula")
    uniq = rows["smiles"].unique()
    rows = rows.join(pl.DataFrame({"smiles": uniq, "skel": skeletons(uniq.to_list(), workers, extend=False)}), on="smiles").filter(
        pl.col("skel") != 0)
    rows = rows.join(p.select("qid", "hill", "skel").unique(), on=["qid", "hill", "skel"], how="semi")
    keyed = p.join(pl.concat([shared, rows.select("qid", "hill", "skel")]).unique(), on=["qid", "hill", "skel"], how="semi")
    uniq = pl.concat([keyed["smiles"], rows["smiles"]]).unique()
    keys = pl.DataFrame({"smiles": uniq, "key": _map(_keys, uniq.to_list(), workers)},
                        schema={"smiles": pl.String, "key": pl.String})
    print(f"tautomer check: {keyed.height} of {p.height} products and {rows.height} pool rows share a formula and "
          f"skeleton", flush=True)
    return (keyed.join(keys, on="smiles").select("qid", "ik14", "key"),
            rows.join(keys, on="smiles").select("qid", "key").drop_nulls().unique())


def new_routes(seeds: pl.DataFrame, pool: pl.LazyFrame, ppm: float, workers: int, max_group: int = MAX_GROUP,
               ring_reach: int = RING_REACH) -> pl.DataFrame:
    """The routes (`isomer_routes`) of `seeds` (`top_seeds`) to products within `ppm` of the query mass that
    are not already candidates of the query in `pool` (qid, ik14, smiles, formula), with the product's
    identity (ik14, formula, mono, heavy-atom skeleton `skel`) and `key`: the metric key where a tautomer of
    another product or candidate could share it (`tautomer_keys`), else the ik14 (which then identifies it)."""
    pool = pool.filter(pl.col("qid").is_in(seeds["qid"].unique().implode()))  # the scans read these queries' rows only
    routes = isomer_routes(seeds, workers, max_group, ring_reach)
    print(f"routes: {routes.height} from {seeds.height} seeds over {seeds['qid'].n_unique()} queries", flush=True)
    uniq = routes["smiles"].unique().to_list()
    ident = pl.DataFrame([(s, *r) for s, r in zip(uniq, _map(_identities_and_skeletons, uniq, workers), strict=True)],
                         orient="row", schema={"smiles": pl.String, "ik14": pl.String, "formula": pl.String,
                                               "mono": pl.Float64, "skel": pl.UInt64})
    routes = (routes.join(ident, on="smiles").lazy()
              .filter(pl.col("ik14").is_not_null()
                      & ((pl.col("mono") - pl.col("query_mass")).abs() <= pl.col("query_mass") * ppm * 1e-6))
              .join(pool.select("qid", "ik14"), on=["qid", "ik14"], how="anti").collect())
    products = routes.select("qid", "ik14", "smiles", "formula", "skel").unique(["qid", "ik14"], keep="first")
    keys, pool_keys = tautomer_keys(products, pool, workers)
    routes = (routes.join(keys, on=["qid", "ik14"], how="left").with_columns(pl.coalesce("key", "ik14").alias("key"))
              .join(pool_keys, on=["qid", "key"], how="anti"))
    return routes


def best_routes(routes: pl.DataFrame) -> pl.DataFrame:
    """One row per (qid, key) of `routes` (`new_routes`), with the best route's provenance (lowest seed rank,
    then span, edit) and the number of routes; at most one per (qid, ik14), the pool's identity (distinct
    metric keys under one InChIKey14 are rare: the first is kept)."""
    gen = (routes.with_columns(op_order=pl.col("edit_name").replace_strict(OP_ORDER, return_dtype=pl.Int32))
           .sort(["qid", "seed_rank", "span", "op_order", "smiles"])
           .group_by("qid", "key", maintain_order=True).agg(
               pl.col("ik14", "smiles", "formula", "mono", "edit_name", "span", "seed_rank", "seed_ik14").first(),
               pl.len().alias("n_routes").cast(pl.UInt32)))
    return gen.unique(["qid", "ik14"], keep="first", maintain_order=True).sort("qid", "key")


def repair(seeds: pl.DataFrame, pool: pl.LazyFrame, ppm: float, workers: int, max_group: int = MAX_GROUP,
           ring_reach: int = RING_REACH, chunk: int = 250) -> pl.DataFrame:
    """The round's new candidates (`best_routes` of `new_routes`), `chunk` queries at a time (the pool's rows
    of a product's formula are tens of millions over all queries)."""
    qids = seeds["qid"].unique().sort()
    gen = pl.concat([best_routes(new_routes(seeds.filter(pl.col("qid").is_in(qids[c : c + chunk].implode())), pool, ppm,
                                            workers, max_group, ring_reach))
                     for c in range(0, len(qids), chunk)])
    per_q = gen.group_by("qid").len()["len"]
    print(f"repair products: {gen.height}; per query median {per_q.median()}, 90th percentile {per_q.quantile(0.9)}, "
          f"max {per_q.max()}", flush=True)
    return gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True, help="the ranked pool (qid, ik14, smiles, formula, query_mass)")
    ap.add_argument("--ranked", type=Path, required=True, help="its final ranking (rank_score)")
    ap.add_argument("--queries", type=Path, default=None, help="only these queries (by qid), optionally --pools of them")
    ap.add_argument("--pools", nargs="*", default=None, help="with --queries: only queries of these eval pools")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10, help="seeds per query: its top candidates")
    ap.add_argument("--max-group", type=int, default=MAX_GROUP, help="heavy atoms of a moved group (move:any)")
    ap.add_argument("--ring-reach", type=int, default=RING_REACH, help="bonds from a broken ring bond to its new end")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pool = pl.scan_parquet(args.pool)
    ranked = pl.scan_parquet(args.ranked)
    if args.queries is not None:
        q = read_queries(args.queries)
        if args.pools:
            q = q.filter(pl.col("pool").is_in(args.pools))
        qids = q["qid"].cast(pl.UInt32).implode()
        ranked = ranked.filter(pl.col("qid").is_in(qids))
    seeds = top_seeds(pool, ranked, args.k)
    gen = repair(seeds, pool, args.ppm, args.workers, args.max_group, args.ring_reach)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gen.write_parquet(args.out)


if __name__ == "__main__":
    main()
