"""Generated decoys: for each corpus structure, the candidate generator's own products that compete with it.

A test query ranks its truth against the generator's products (`casmi.generate.pipeline`) as well as the
database's: 71 % of a natural-product query's same-formula competitors are generated, near-isomers made by
editing the truth's relatives, and against them the forward model ranks the truth first among its
same-formula shortlist candidates 14 % of the time, against 47 % with database candidates alone. No decoy
table holds one: the same-formula, hard and mined decoys are all database structures. Here the generator
runs for each structure as it would for a test query of the structure's exact mass, as a class-3 query
(`c3_seed_exclusions`: without the seeds that exist only because the structure is known, its other
records and its derivatives), and each structure keeps the `--per-mol` products of highest Morgan (radius
2, 2048 bits) Tanimoto to it, those of its formula first. Products are structures as the eval pool counts
them (one per standard ik14, `casmi.eval.pool.generated_structures`); the structure itself (its metric key)
is never its decoy, and whether the generator made it is recorded: the training structures' class-3
generation recall.

Owners are the neutral structures of mass 100-1500 with spectra: every one outside enveda-180 (or the
`--library` of them: the COCONUT/LOTUS members and a sample of the rest) and a sample of `--enveda` of
the enveda-180-only ones. Rows carry their metric key, so training excludes held-out structures exactly,
as for the hard decoys, whose layout this table shares.

Outputs: `--out`.parquet sorted by mol_id, then best first (mol_id, formula, key, smiles, tanimoto,
same_formula, edit_name: one of the edits that made it), `--out`_fp/ (inverse-model fingerprints, same row
order), their graphs in the graph cache, and `--out`_owners.parquet (mol_id, n_products and n_same_formula:
the structure's products before the cap, itself aside; regenerated: the generator made the structure).
Owners are worked through in chunks of neighbouring mass, which share seeds, each written to `--work` when
done: a rerun resumes after the last, and `--only` runs the chunks named and no more.

With `--far N` the table extends `--base` (a table of this module's) for the `--owners` given: the base's rows
as they are, then, by mol_id, a uniform sample of N of each owner's other products of its formula, distinct
and in no base row of it (`far`, the base rows not), so that a base row is the same row of either table; the
owners table records how many there were to sample from (`n_far_pool`, before keys). A test list's generated candidates are not a structure's most similar products
alone: the deployed stage 2 keeps a median 66 to 74 of them in a top 150, two thirds of them below Tanimoto
0.5 (`casmi.critic.realism`), which a cut of the most similar 32 lacks.

    python -m casmi.data.generated      (CPU)
    python -m casmi.data.generated --far 128 --owners data/tmp/v9/far_owners.parquet --out data/decoys/generated_far \
        --work data/tmp/gen_decoys_far
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import write_part
from casmi.chem import morgan_fingerprints, tanimoto
from casmi.eval.candidates import DB, label_truth, metric_keys
from casmi.eval.pool import generated_structures
from casmi.generate.pipeline import EDIT_CACHE, generate
from casmi.inverse.data import build_fp_store
from casmi.molgraph import graph_cache

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/decoys/generated"
WORK = ROOT / "data/tmp/gen_decoys"
MASS = (100.0, 1500.0)  # the eval queries' range (casmi.data.splits)
ENVEDA = "enveda-180"
COLUMNS = ("mol_id", "formula", "key", "smiles", "tanimoto", "same_formula", "edit_name")
OWNER_SCHEMA = {"mol_id": pl.UInt32, "n_products": pl.UInt32, "n_same_formula": pl.UInt32, "regenerated": pl.Boolean}
FAR_SCHEMA = {**OWNER_SCHEMA, "n_far_pool": pl.UInt32}


def owners(enveda: int, library: int | None, seed: int) -> pl.DataFrame:
    """Corpus structures to generate for (mol_id, key, smiles, formula, mass, enveda_only, np_member), by mass.

    `np_member`: one of the structure's records is in COCONUT or LOTUS, the generator's seeds. With
    `library`, the structures outside enveda-180 are cut to that many: every member and a sample of the rest.
    """
    s = (pl.read_parquet(ROOT / "data/corpus/structures.parquet",
                         columns=["mol_id", "key", "smiles", "formula", "mass", "charge", "train_ik14s", "libs"])
         .filter((pl.col("charge") == 0) & pl.col("mass").is_between(*MASS) & pl.col("libs").is_not_null())
         .with_columns(enveda_only=pl.col("libs") == [ENVEDA]))
    members = (pl.scan_parquet(DB).filter(pl.col("in_coconut") | pl.col("in_lotus")).select("ik14").collect()
               .join(s.select("mol_id", "train_ik14s").explode("train_ik14s"), left_on="ik14", right_on="train_ik14s"))
    s = s.with_columns(np_member=pl.col("mol_id").is_in(members["mol_id"].implode())).drop("charge", "train_ik14s", "libs")
    rng = np.random.default_rng(seed)

    def sample(part: pl.DataFrame, n: int) -> pl.DataFrame:
        ids = np.sort(part["mol_id"].to_numpy())
        return part.filter(pl.col("mol_id").is_in(rng.choice(ids, min(n, len(ids)), replace=False)))

    lib, env = s.filter(~pl.col("enveda_only")), sample(s.filter(pl.col("enveda_only")), enveda)
    if library is not None:
        member = lib.filter(pl.col("np_member"))
        lib = pl.concat([member, sample(lib.filter(~pl.col("np_member")), max(library - member.height, 0))])
    return pl.concat([lib, env]).sort("mass", "mol_id")


def rank_products(mol_id: np.ndarray, same_formula: np.ndarray, similarity: np.ndarray) -> np.ndarray:
    """Rank of each product among its structure's: those of the structure's formula first, then by
    similarity, descending; ties in the order given."""
    order = np.lexsort((-similarity, ~same_formula, mol_id))
    sorted_ids = mol_id[order]
    first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]] if len(order) else np.zeros(0, bool)
    start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order)) - start
    return rank


def distinct(products: pl.DataFrame, per_mol: int) -> pl.DataFrame:
    """The `per_mol` best-ranked products of each structure that are distinct under the metric: rows of
    (mol_id, rank, key, own_key, ...) with a key, other than the structure's own, one per key (tautomers
    of one another are one answer); sorted by mol_id, rank."""
    return (products.filter(pl.col("key").is_not_null() & (pl.col("key") != pl.col("own_key")))
            .sort("mol_id", "rank").unique(["mol_id", "key"], keep="first", maintain_order=True)
            .filter(pl.int_range(pl.len()).over("mol_id") < per_mol))


def keep(products: pl.DataFrame, per_mol: int, workers: int) -> pl.DataFrame:
    """`distinct` of ranked products (mol_id, rank, smiles, own_key, ...), keying only as deep into each
    structure's ranking as its `per_mol` distinct products lie: the metric key costs milliseconds a structure
    and a structure has thousands of products."""
    take, kept = per_mol + per_mol // 4, []
    while products.height:
        head = products.filter(pl.col("rank") < take)
        best = distinct(head.join(metric_keys(head["smiles"].unique().to_list(), workers), on="smiles", how="left"), per_mol)
        full = best.group_by("mol_id").len().filter(pl.col("len") == per_mol)["mol_id"]
        deeper = products.filter((pl.col("rank") >= take) & ~pl.col("mol_id").is_in(full.implode()))["mol_id"].unique()
        kept.append(best.filter(~pl.col("mol_id").is_in(deeper.implode())))
        products = products.filter(pl.col("mol_id").is_in(deeper.implode()))
        take *= 2
    return pl.concat(kept).sort("mol_id", "rank") if kept else products.with_columns(key=pl.lit(None, pl.String))


def structure_products(own: pl.DataFrame, ppm: float, workers: int) -> pl.DataFrame:
    """The generator's products for each structure of `own` as for a class-3 query of its mass: one row per
    (mol_id, ik14) with smiles, formula, edit_name, same_formula, tanimoto (to the structure), own_key and
    `own`: the product is the structure itself (its metric key)."""
    truth = own.select(qid="mol_id", key="key", smiles="smiles", formula="formula")
    gen = generate(own.select(qid="mol_id", query_mass="mass"), ppm, workers, truth.select("qid", "key", "smiles"))
    g = generated_structures(gen).select("qid", "ik14", "smiles", "formula", "edit_name").sort("qid", "ik14")
    del gen
    g = g.with_columns(own=label_truth(g, truth.select("qid", true_key="key", true_formula="formula", true_smiles="smiles"), workers))
    g = g.join(truth.select("qid", own_key="key", own_formula="formula"), on="qid", maintain_order="left").select(
        pl.col("qid").alias("mol_id"), "ik14", "smiles", "formula", "edit_name", "own", "own_key",
        same_formula=pl.col("formula") == pl.col("own_formula"))
    unique = g["smiles"].unique()
    fps = morgan_fingerprints(unique.to_list(), workers)
    fp_row = g.join(pl.DataFrame({"smiles": unique}).with_row_index("fp"), on="smiles", maintain_order="left")["fp"].to_numpy()
    own_fp = dict(zip(own["mol_id"].to_list(), morgan_fingerprints(own["smiles"].to_list()), strict=True))
    ids = g["mol_id"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True]) if len(ids) else np.zeros(1, np.int64)
    sim = np.zeros(len(ids), np.float32)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        sim[a:b] = tanimoto(own_fp[ids[a]][None], fps[fp_row[a:b]])[0]
    return g.with_columns(tanimoto=pl.Series(sim))


def far_products(products: pl.DataFrame, kept: pl.DataFrame, far: int, seed: int, workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(rows, pool): a uniform sample of `far` of each structure's products of its formula (ranked
    `products`, as `keep` takes them) outside `kept` (its rows, with their keys) and distinct under the
    metric, by mol_id, rank (`COLUMNS`); and per structure the products there were to sample (mol_id,
    n_far_pool). Keyed in rounds, a quarter more than wanted at first, doubling for the structures that
    tautomers and kept keys leave short."""
    rest = products.filter(pl.col("same_formula")).join(kept.select("mol_id", "smiles"), on=["mol_id", "smiles"], how="anti")
    pool = rest.group_by("mol_id").agg(n_far_pool=pl.len())
    taken = kept.select("mol_id", "key")
    rest = rest.with_columns(draw=pl.int_range(pl.len()).shuffle(seed).over("mol_id")).sort("mol_id", "draw")
    take, out = far + far // 4, []
    while rest.height:
        head = rest.filter(pl.col("draw") < take)
        keyed = head.join(metric_keys(head["smiles"].unique().to_list(), workers), on="smiles", how="left")
        best = (keyed.filter(pl.col("key").is_not_null() & (pl.col("key") != pl.col("own_key")))
                .join(taken, on=["mol_id", "key"], how="anti").unique(["mol_id", "key"], keep="first", maintain_order=True)
                .filter(pl.int_range(pl.len()).over("mol_id") < far))
        short = best.group_by("mol_id").len().filter(pl.col("len") < far)["mol_id"]
        deeper = rest.filter((pl.col("draw") >= take) & pl.col("mol_id").is_in(short.implode()))["mol_id"].unique()
        out.append(best.filter(~pl.col("mol_id").is_in(deeper.implode())))
        rest = rest.filter(pl.col("mol_id").is_in(deeper.implode()))
        take *= 2
    rows = pl.concat(out).sort("mol_id", "rank").select(COLUMNS) if out else kept.clear().select(COLUMNS)
    return rows, pool


def decoys(own: pl.DataFrame, ppm: float, per_mol: int, workers: int, far: int = 0,
           seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The decoy rows (`COLUMNS`, by mol_id, best first) and owner rows (`OWNER_SCHEMA`) of `own`; with `far`,
    the far rows (`far_products`) instead, and `FAR_SCHEMA` owner rows."""
    products = structure_products(own, ppm, workers)
    regenerated = products.filter(pl.col("own"))["mol_id"].unique()
    products = products.filter(~pl.col("own"))
    counts = products.group_by("mol_id").agg(n_products=pl.len(), n_same_formula=pl.col("same_formula").sum())
    stats = (own.select("mol_id").join(counts, on="mol_id", how="left")
             .with_columns(pl.col("n_products", "n_same_formula").fill_null(0),
                           regenerated=pl.col("mol_id").is_in(regenerated.implode()))
             .cast(OWNER_SCHEMA).sort("mol_id"))
    rank = rank_products(products["mol_id"].to_numpy(), products["same_formula"].to_numpy(), products["tanimoto"].to_numpy())
    products = products.with_columns(rank=pl.Series(rank))
    kept = keep(products, per_mol, workers)
    if not far:
        return kept.select(COLUMNS), stats
    rows, pool = far_products(products, kept, far, seed, workers)
    return rows, stats.join(pool, on="mol_id", how="left").with_columns(pl.col("n_far_pool").fill_null(0)).cast(FAR_SCHEMA)


def run(args: argparse.Namespace) -> None:
    own = owners(args.enveda, args.library, args.seed)
    if args.owners is not None:
        own = own.filter(pl.col("mol_id").is_in(pl.read_parquet(args.owners, columns=["mol_id"])["mol_id"].cast(own["mol_id"].dtype).implode()))
    # Parts are one configuration's: resuming under another would mix owner sets or cuts.
    config = {"per_mol": args.per_mol, "ppm": args.ppm, "chunk": args.chunk, "enveda": args.enveda, "library": args.library,
              "seed": args.seed, "owners": own.height, "edits": EDIT_CACHE.name, "far": args.far,
              "owner_ids": int(own["mol_id"].hash(args.seed).sum())}
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "config.json"
    assert not path.exists() or json.loads(path.read_text()) == config, f"{args.work} holds another configuration's parts"
    path.write_text(json.dumps(config))
    for kind in ("rows", "owners"):
        (args.work / kind).mkdir(exist_ok=True)
    n_chunks = -(-own.height // args.chunk)
    print(f"{own.height} structures ({(~own['enveda_only']).sum()} outside {ENVEDA}) in {n_chunks} chunks", flush=True)
    for i in range(n_chunks) if args.only is None else args.only:
        done = args.work / "owners" / f"{i:05d}.parquet"  # written last: the chunk's commit record
        if done.exists():
            continue
        t0 = time.time()
        part = own.slice(i * args.chunk, args.chunk)
        rows, stats = decoys(part, args.ppm, args.per_mol, args.workers, args.far, args.seed + i)
        write_part(rows, args.work / "rows" / f"{i:05d}.parquet")
        write_part(stats, done)
        print(f"chunk {i} of {n_chunks} (mass {part['mass'][0]:.2f}-{part['mass'][-1]:.2f}): {stats['n_products'].sum()} products, "
              f"{rows.height} kept, {time.time() - t0:.0f} s", flush=True)
    if args.only is None:
        finish(args, own, n_chunks)


def finish(args: argparse.Namespace, own: pl.DataFrame, n_chunks: int) -> None:
    """The table, its fingerprints and graphs, from the chunks' parts (with `--far`, after `--base`'s rows)."""
    parts = [f"{i:05d}.parquet" for i in range(n_chunks)]
    # Each structure's rows are one part's, already best first, which the stable sort keeps.
    out = pl.concat([pl.read_parquet(args.work / "rows" / p) for p in parts]).cast({"mol_id": pl.UInt32}).sort("mol_id", maintain_order=True)
    stats = pl.concat([pl.read_parquet(args.work / "owners" / p) for p in parts]).sort("mol_id")
    assert stats["mol_id"].equals(own["mol_id"].sort())
    if args.far:
        base = pl.read_parquet(args.base.with_suffix(".parquet")).select(COLUMNS)
        far = out.join(base.select("mol_id", "key"), on=["mol_id", "key"], how="anti")  # the base and the sample may keep a tautomer each
        print(f"far rows {far.height} for {far['mol_id'].n_unique()} of {stats.height} structures (of the base's: "
              f"{out.height - far.height}); per structure median {far.group_by('mol_id').len()['len'].median()}, pool median "
              f"{stats['n_far_pool'].median()}", flush=True)
        out = pl.concat([base.with_columns(far=pl.lit(False)), far.with_columns(far=pl.lit(True))])
        base_stats = pl.read_parquet(args.base.with_name(args.base.name + "_owners.parquet"))
        stats = base_stats.join(stats.select("mol_id", "n_far_pool"), on="mol_id", how="left").with_columns(
            pl.col("n_far_pool").fill_null(0)).cast(FAR_SCHEMA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out.with_suffix(".parquet"))
    stats.write_parquet(args.out.with_name(args.out.name + "_owners.parquet"))
    build_fp_store(out["smiles"].to_list(), args.out.with_name(args.out.name + "_fp"), args.workers)
    graph_cache().rows(out["smiles"], workers=args.workers)
    per = stats.join(out.group_by("mol_id").len(), on="mol_id", how="left")["len"].fill_null(0)
    if args.far:
        own = owners(args.enveda, args.library, args.seed)  # the base's, which the table covers
    groups = stats.join(own.select("mol_id", "enveda_only", "np_member"), on="mol_id").group_by("enveda_only", "np_member").agg(
        pl.len().alias("structures"), pl.col("regenerated").mean(), (pl.col("n_products") == 0).mean().alias("no_products"),
        pl.col("n_products").median().alias("median_products")).sort("enveda_only", "np_member")
    print(f"generated rows {out.height} ({out['smiles'].n_unique()} structures) for {(per > 0).sum()} of {stats.height} "
          f"structures; per structure median {per.median()}; same formula {out['same_formula'].mean():.3f}; tanimoto median "
          f"{out['tanimoto'].median():.3f}")
    print(groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--per-mol", type=int, default=32)
    ap.add_argument("--enveda", type=int, default=20000, help=f"{ENVEDA}-only structures sampled")
    ap.add_argument("--library", type=int, default=None,
                    help=f"structures outside {ENVEDA} kept: the COCONUT/LOTUS members and a sample of the rest (default: all)")
    ap.add_argument("--chunk", type=int, default=512, help="structures a generator run")
    ap.add_argument("--only", type=int, nargs="+", default=None, help="run these chunks only, without finishing")
    ap.add_argument("--far", type=int, default=0, help="extend --base: this many further products of each --owners structure's formula")
    ap.add_argument("--base", type=Path, default=OUT, help="--far: the table extended")
    ap.add_argument("--owners", type=Path, default=None, help="a parquet of the mol_ids to generate for (default: all)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
