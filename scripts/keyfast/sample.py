"""Adversarial SMILES samples for metric-key profiling and parity, one parquet of (cls, smiles) per run.

Classes: random catalogue rows (`cat`) and, from the same row groups, charged/zwitterionic drawings, long SMILES,
50+ heavy atoms (`big`), peptide-like and glycoside-like ones (string heuristics, so the classes overlap a little);
crossover joins and writer draws (`data/tmp/writer_20261120/xover`); structural-edit products (the d3bcd99ef80a edit cache); corpus truths.
"""

from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from casmi.cache import CACHE, ROOT

CATALOGUE = ROOT / "data/db/structures.parquet"
XOVER = ROOT / "data/tmp/writer_20261120/xover/proposals.parquet"
EDITS = CACHE / "edit_products_d3bcd99ef80a"
TRUTHS = ROOT / "data/corpus/structures.parquet"


def take(df: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    return df.sample(min(n, df.height), seed=seed, shuffle=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every class size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups", type=int, default=30, help="catalogue row groups read")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    n = lambda k: int(k * a.scale)  # noqa: E731

    cat_file = pq.ParquetFile(CATALOGUE)  # row groups follow mass: every class is drawn across many of them
    groups = rng.sample(range(cat_file.metadata.num_row_groups), a.groups)
    s = pl.col("smiles")
    amides = s.str.count_matches(r"C\(=O\)N|NC\(=O\)|N\)C\(=O\)|C\(=O\)\[?N")
    classes = {
        "cat": (pl.lit(True), 30000),
        "charged": (s.str.contains(r"\[[^\]]*[+-]\d?\]"), 6000),
        "zwitterion": (s.str.contains(r"\[[^\]]*\+\d?\]") & s.str.contains(r"\[[^\]]*-\d?\]"), 3000),
        "large": (s.str.len_chars() > 100, 4000),
        "big": (s.str.count_matches(r"[A-Z]") >= 50, 3000),
        "peptide": (amides >= 4, 4000),
        "glycoside": ((s.str.count_matches("O") >= 12) & (s.str.count_matches(r"O[C\[]") >= 6), 3000),
    }
    out = []
    for g in groups:
        cat = pl.from_arrow(cat_file.read_row_group(g, columns=["smiles"]))
        out += [take(cat.filter(cond), -(-n(k) // len(groups)), a.seed + g).with_columns(cls=pl.lit(name))
                for name, (cond, k) in classes.items()]
        del cat
    x = pq.ParquetFile(XOVER)
    xg = rng.sample(range(x.metadata.num_row_groups), 8)
    xo = pl.from_arrow(x.read_row_groups(xg, columns=["smiles", "source"])).unique("smiles")
    out += [take(xo.filter(pl.col("source") == "cross"), n(8000), a.seed).select("smiles").with_columns(cls=pl.lit("xover")),
            take(xo.filter(pl.col("source") == "draw"), n(4000), a.seed).select("smiles").with_columns(cls=pl.lit("draw"))]
    parts = sorted(glob.glob(str(EDITS / "*.parquet")))
    edits = pl.read_parquet(rng.sample(parts, 4), columns=["products"]).explode("products", empty_as_null=False).rename({"products": "smiles"})
    out.append(take(edits.drop_nulls(), n(8000), a.seed).with_columns(cls=pl.lit("edit")))
    truths = pl.read_parquet(TRUTHS, columns=["smiles"])
    out.append(take(truths, n(10000), a.seed).with_columns(cls=pl.lit("truth")))
    df = pl.concat([d.select("cls", "smiles") for d in out])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    print(df.group_by("cls").len().sort("cls"))


if __name__ == "__main__":
    main()
