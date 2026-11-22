"""Checks of the overlay's `own_keys` narrowing at the kernel's scale: the full dev pools of 400 random queries
(about 6.4M rows, as many queries as the hidden set), their analogs from the eval analog search.

  keys TREE OUT   `own_keys` from the source tree TREE (4 workers, timed); writes (qid, smiles, key) per row to OUT.
                  Run on two trees and compare the outputs to show a change to the narrowing keys the same rows.
  structure       under the overlay's tree: `heavy_composition_rings`' composition equals RDKit's
                  `heavy_composition` on every unique pool and corpus structure, and its ring count is one value
                  within each skeleton group of a 500k-structure sample.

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


def _rdkit_composition(smiles: list[str]) -> list[str | None]:
    from casmi.chem import heavy_composition

    return [heavy_composition(s) for s in smiles]


def structure() -> None:
    import casmi.analogs as an

    rows, _ = sample()
    corpus = pl.read_parquet(D / "corpus/structures.parquet", columns=["smiles"])
    u = pl.concat([rows["smiles"], corpus["smiles"]]).unique().drop_nulls().to_list()
    with an._pool(4) as ex:
        df = pl.DataFrame(an._map(ex, an._composition_chunk, u, 4), schema={"comp": pl.String, "rings": pl.Int32},
                          orient="row").with_columns(smiles=pl.Series(u, dtype=pl.String),
                                                     ref=pl.Series(an._map(ex, _rdkit_composition, u, 4), dtype=pl.String))
        part = df.sample(500_000, seed=3)
        skel = an._tag(ex, an._skeleton_chunk, part["smiles"].to_list(), "skel", 4)
    groups = (part.join(skel, on="smiles").drop_nulls(["skel", "rings"]).group_by("skel")
              .agg(pl.col("rings").n_unique().alias("ring_counts"), pl.len().alias("members")))
    print(json.dumps({
        "unique": len(u),
        "composition_mismatch_where_rdkit_parses": df.filter(pl.col("ref").is_not_null()
                                                             & pl.col("comp").ne_missing(pl.col("ref"))).height,
        "rdkit_unparsable_tokenizer_composition": df.filter(pl.col("ref").is_null() & pl.col("comp").is_not_null()).height,
        "ring_count_unknown": int(df["rings"].is_null().sum()),
        "skeleton_groups": groups.height, "multi_member_groups": groups.filter(pl.col("members") > 1).height,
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
