"""Which database structures could have generated each C3 truth the pool misses, and from which source?

The generator (`casmi.generate.pipeline`) seeds only COCONUT/LOTUS structures, one edit away. Of the
C3 loss, most is truths that are never generated (ABLATIONS.md, "Where v3frag_s2 loses the headline").
Here, per missed C3 truth, the edits are run backwards from the truth (detach for attach, the opposite
redox, move for move) for one and two steps, and every product is looked up in the structure database.
A predecessor that exists is a seed the generator could have used. Each is then checked forwards: its
edit must regenerate the truth's ik14. Predecessors are never derivatives of the truth (attach is not
run backwards: a seed containing the truth is what `c3_seed_exclusions` drops) nor the truth itself.

Reported by pool: the share of missed truths with a verified one-step seed in COCONUT/LOTUS (the
generator should have found it, so a gap in recall elsewhere), only in PubChem (a PubChem-seeded
generator would find it), with two steps only, or none.

    CUDA_VISIBLE_DEVICES= python -m casmi.studies.c3_reach --eval-dir data/eval_v2
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import duckdb
import polars as pl
from rdkit import Chem, RDLogger

from casmi.generate.edits import EDITS, Edit, apply_edit
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
INVERSE_REDOX = {"reduce_CC": "oxidise_CC", "oxidise_CC": "reduce_CC",
                 "alcohol_to_ketone": "ketone_to_alcohol", "ketone_to_alcohol": "alcohol_to_ketone"}


def backward(edit: Edit) -> Edit | None:
    """The edit run backwards from a product to find the seeds `edit` makes it from (None for detach: those
    seeds would be the truth plus a group, derivatives of it)."""
    if edit.kind == "attach":
        return next(e for e in EDITS if e.kind == "detach" and e.target == edit.target)
    if edit.kind == "redox":
        return next(e for e in EDITS if e.kind == "redox" and e.target == INVERSE_REDOX[edit.target])
    if edit.kind == "move":
        return edit
    return None


def ik14(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    key = Chem.MolToInchiKey(mol) if mol is not None else ""
    return key[:14] or None


def _predecessors(task: tuple[int, str]) -> list[tuple[int, int, str, str]]:
    """(qid, forward edit index, predecessor SMILES, its ik14) one backward step from `smiles`."""
    RDLogger.DisableLog("rdApp.*")
    qid, smiles = task
    out = []
    for i, e in enumerate(EDITS):
        b = backward(e)
        if b is None:
            continue
        for p in apply_edit(smiles, b):
            k = ik14(p)
            if k is not None:
                out.append((qid, i, p, k))
    return out


def _verified(task: tuple[str, int, str]) -> bool:
    RDLogger.DisableLog("rdApp.*")
    seed, edit, truth_key = task
    return any(ik14(p) == truth_key for p in apply_edit(seed, EDITS[edit]))


def step(frontier: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, edit, smiles, ik14) predecessors of `frontier` (qid, smiles)."""
    with mp.get_context("forkserver").Pool(workers) as pool:
        rows = [r for part in pool.imap_unordered(_predecessors, frontier.iter_rows(), chunksize=4) for r in part]
    return pl.DataFrame(rows, schema={"qid": pl.Int64, "edit": pl.Int64, "smiles": pl.String, "ik14": pl.String},
                        orient="row").unique(["qid", "edit", "ik14"])


def in_db(keys: pl.Series) -> pl.DataFrame:
    con = duckdb.connect()
    con.register("k", pl.DataFrame({"ik14": keys.unique()}).to_arrow())
    return con.execute(f"""SELECT d.ik14, bool_or(d.in_coconut OR d.in_lotus) AS np, bool_or(d.in_pubchem) AS pub,
                                  first(d.smiles) AS db_smiles
                           FROM read_parquet('{DB}') d JOIN k USING (ik14) GROUP BY d.ik14""").pl()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "data/eval_v2")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None, help="parquet of the verified seeds")
    args = ap.parse_args()

    q = read_queries(args.queries).select("qid", "pool", "cls", "key", "smiles").filter(pl.col("cls") == "C3")
    q = q.with_columns(pl.col("qid").cast(pl.Int64), truth_key=pl.col("key").str.slice(0, 14))
    found = (pl.scan_parquet(args.eval_dir / "pool.parquet").filter(pl.col("is_true")).select(pl.col("qid").cast(pl.Int64))
             .unique().collect())
    missed = q.join(found, on="qid", how="anti")
    print(f"C3 queries {q.height}, truth missing from the pool {missed.height} "
          f"({', '.join(f'{p} {n}' for p, n in missed.group_by('pool').len().sort('pool').iter_rows())})", flush=True)

    one = step(missed.select("qid", "smiles"), args.workers)
    two = step(one.select("qid", "smiles").unique(), args.workers).rename({"edit": "edit2"})
    hits = []
    for n, preds in ((1, one), (2, two.rename({"edit2": "edit"}))):
        db = in_db(preds["ik14"])
        h = preds.join(db, on="ik14").join(missed.select("qid", "truth_key"), on="qid").filter(pl.col("ik14") != pl.col("truth_key"))
        hits.append(h.with_columns(steps=pl.lit(n)))
        print(f"{n} step(s): {preds.height} predecessors over {preds['qid'].n_unique()} truths, {h.height} in the database", flush=True)
    one_hits = hits[0]
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        ok = pool.map(_verified, list(zip(one_hits["db_smiles"].to_list(), one_hits["edit"].to_list(),
                                          one_hits["truth_key"].to_list(), strict=True)), chunksize=8)
    one_hits = one_hits.with_columns(verified=pl.Series(ok))
    print(f"one-step seeds verified forwards: {sum(ok)} of {len(ok)}", flush=True)

    v = one_hits.filter("verified")
    per = missed.select("qid", "pool").join(
        v.group_by("qid").agg(pl.col("np").any().alias("np1"), pl.col("pub").any().alias("pub1"),
                              pl.len().alias("n_seeds1")), on="qid", how="left").join(
        hits[1].group_by("qid").agg(pl.len().alias("n2")), on="qid", how="left").with_columns(
        pl.col("np1", "pub1").fill_null(False), pl.col("n_seeds1", "n2").fill_null(0))
    per = per.with_columns(reach=pl.when("np1").then(pl.lit("1-step NP seed"))
                           .when("pub1").then(pl.lit("1-step PubChem-only seed"))
                           .when(pl.col("n2") > 0).then(pl.lit("2-step (any source)"))
                           .otherwise(pl.lit("none")))
    with pl.Config(tbl_rows=-1):
        print(per.group_by("pool", "reach").len().sort("pool", "reach"))
        print(v.group_by(pl.col("edit").map_elements(lambda i: EDITS[i].name, return_dtype=pl.String).alias("edit"))
              .agg(pl.col("qid").n_unique().alias("truths")).sort("truths", descending=True))
    if args.out is not None:
        pl.concat([one_hits, hits[1].with_columns(verified=pl.lit(None, pl.Boolean))], how="diagonal").write_parquet(args.out)


if __name__ == "__main__":
    main()
