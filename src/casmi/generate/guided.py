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
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from casmi.cache import cached_values
from casmi.chem import morgan_fingerprints, tanimoto
from casmi.eval.candidates import BUCKET, window_buckets
from casmi.generate import pipeline
from casmi.generate.edits import EDITS
from casmi.generate.pipeline import _identities, _products, c3_seed_exclusions
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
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


def window_seeds(windows: pl.DataFrame, threads: int) -> pl.DataFrame:
    """(qid, edit, seed_ik14, seed_smiles, seed_literature) of every database structure in each window
    (qid, edit, lo, hi)."""
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.register("w", window_buckets(windows).to_arrow())
    return con.execute(f"""
        SELECT w.qid, w.edit, d.ik14 AS seed_ik14, first(d.smiles) AS seed_smiles,
               max(coalesce(d.pc_literature, 0)) AS seed_literature
        FROM read_parquet('{pipeline.DB}') d JOIN w ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = w.bucket
        WHERE d.mono BETWEEN w.lo AND w.hi GROUP BY w.qid, w.edit, d.ik14""").pl()


def select_seeds(masses: pl.DataFrame, refs: pl.DataFrame, k: int, ppm: float, workers: int,
                 chunk_queries: int = 64) -> pl.DataFrame:
    """Per (query, guided edit), the `k` structures of the edit's mass window most similar (Morgan
    Tanimoto, max over the references) to the query's references; with that similarity (`seed_sim`).
    `masses` is (qid, query_mass), `refs` (qid, smiles)."""
    # Edits of one formula delta share a window (the moves; each redox pair): scanned and ranked once.
    edits = pl.DataFrame({"edit": np.array(GUIDED_EDITS, np.int64),
                          "delta": [round(float(EDITS[i].mass), 6) for i in GUIDED_EDITS]})
    deltas = edits.select("delta").unique().sort("delta").with_row_index("window").with_columns(pl.col("window").cast(pl.Int64))
    edits = edits.join(deltas, on="delta")
    windows = masses.join(deltas, how="cross").with_columns(target=pl.col("query_mass") - pl.col("delta")).select(
        "qid", pl.col("window").alias("edit"), lo=pl.col("target") * (1 - ppm * 1e-6), hi=pl.col("target") * (1 + ppm * 1e-6))
    # Chunks of queries close in mass share window structures, each fingerprinted once per chunk (most of the cost).
    qids = masses.sort("query_mass", "qid")["qid"].unique(maintain_order=True).to_numpy()
    out, t0 = [], time.perf_counter()
    for c in range(0, len(qids), chunk_queries):
        part = qids[c : c + chunk_queries]
        seeds = window_seeds(windows.filter(pl.col("qid").is_in(part)), workers).sort("qid", "edit")
        r = refs.filter(pl.col("qid").is_in(part))
        smiles = pl.concat([seeds["seed_smiles"], r["smiles"]]).unique()
        fp = morgan_fingerprints(smiles.to_list(), workers)
        at = dict(zip(smiles.to_list(), range(len(smiles)), strict=True))
        s_fp = fp[[at[s] for s in seeds["seed_smiles"].to_list()]]
        r_fp = fp[[at[s] for s in r["smiles"].to_list()]]
        sim = np.zeros(seeds.height, np.float32)
        s_q, r_q = seeds["qid"].to_numpy(), r["qid"].to_numpy()
        for q in part:
            lo, hi = np.searchsorted(s_q, q, "left"), np.searchsorted(s_q, q, "right")
            ref = np.flatnonzero(r_q == q)
            if lo < hi and len(ref):
                sim[lo:hi] = tanimoto(s_fp[lo:hi], r_fp[ref]).max(1)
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
