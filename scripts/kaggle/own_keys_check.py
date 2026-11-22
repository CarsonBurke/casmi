"""Checks of the overlay's `own_keys` narrowing at the kernel's scale: the full dev pools of 400 random queries
(about 6.4M rows, as many queries as the hidden set), their analogs from the eval analog search.

  keys TREE OUT   `own_keys` from the source tree TREE (4 workers, timed); writes (qid, smiles, key) per row to OUT.
                  Run on two trees and compare the outputs to show a change to the narrowing keys the same rows.
  structure       under the overlay's tree: the text gate's composition and ring count
                  (`casmi.structure.composition`) are each one known value within every `heavy_skeleton` group of a
                  500k-structure sample of the pool and corpus structures (main's exactness check against RDKit:
                  ABLATIONS "cpufast key gate").

    PYTHONPATH=TREE python scripts/kaggle/own_keys_check.py keys TREE OUT
    PYTHONPATH=TREE python scripts/kaggle/own_keys_check.py structure
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

D = Path("/home/marvin/Documents/repositories/casmi/data")
POOL = D / "eval_v2g/pool.parquet"
SEED = 20261121


def sample() -> tuple[pl.DataFrame, pl.DataFrame]:
    keep = pl.scan_parquet(POOL).select("qid").unique().sort("qid").collect().sample(400, seed=SEED)
    rows = pl.scan_parquet(POOL).join(keep.lazy(), on="qid", how="semi").select("qid", "smiles").collect()
    mols = pl.read_parquet(D / "library/structures.parquet", columns=["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    analogs = pl.read_parquet(D / "eval_v2/analogs_k.parquet").join(keep, on="qid", how="semi").join(mols, on="mol_id")
    return rows, analogs.select("qid", "smiles")


def keys(tree: Path, out: Path) -> None:
    import casmi.analogs as an

    assert Path(an.__file__).resolve().is_relative_to(tree.resolve()), an.__file__
    rows, analogs = sample()
    start = time.perf_counter()
    k = an.own_keys(rows["qid"], rows["smiles"], analogs["qid"], analogs["smiles"], 4)
    seconds = time.perf_counter() - start
    got = rows.with_columns(key=pl.Series(k.tolist(), dtype=pl.String))
    got.write_parquet(out)
    print(json.dumps({"tree": str(tree), "wall_s_4w": round(seconds, 1), "rows": got.height,
                      "keyed": int(got["key"].is_not_null().sum())}))


def structure() -> None:
    import casmi.analogs as an
    from casmi.structure.composition import composition_rings

    rows, _ = sample()
    corpus = pl.read_parquet(D / "corpus/structures.parquet", columns=["smiles"])
    u = pl.concat([rows["smiles"], corpus["smiles"]]).unique().drop_nulls()
    comp, rings = composition_rings(u)
    df = pl.DataFrame({"smiles": u, "comp": comp, "rings": rings})
    part = df.sample(500_000, seed=3)
    with an._pool(4) as ex:
        skel = an._tag(ex, an._skeleton_chunk, part["smiles"].to_list(), "skel", 4)
    known = part.join(skel, on="smiles").drop_nulls("skel")
    groups = known.group_by("skel").agg(
        comps=pl.col("comp").filter(pl.col("comp") != 0).n_unique(),
        ring_counts=pl.col("rings").filter(pl.col("rings") >= 0).n_unique(), members=pl.len())
    print(json.dumps({
        "unique": len(u), "composition_unknown": int((comp == 0).sum()), "ring_count_unknown": int((rings < 0).sum()),
        "skeleton_groups": groups.height, "multi_member_groups": groups.filter(pl.col("members") > 1).height,
        "groups_with_two_compositions": groups.filter(pl.col("comps") > 1).height,
        "groups_with_two_ring_counts": groups.filter(pl.col("ring_counts") > 1).height}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="check", required=True)
    k = sub.add_parser("keys")
    k.add_argument("tree", type=Path)
    k.add_argument("out", type=Path)
    sub.add_parser("structure")
    args = ap.parse_args()
    keys(args.tree, args.out) if args.check == "keys" else structure()


if __name__ == "__main__":
    main()
