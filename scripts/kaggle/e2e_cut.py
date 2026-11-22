"""A test cut for the tiered local end-to-end check (`scripts/kaggle/tiered_check.sh`): the visible competition files
cut to N molecules, as the kernel's competition mount holds them (test.parquet, sample_submission.csv).

The cut holds the 16-molecule e2e's molecules (`data/tmp/kaggle_20261121/e2e/test`, chosen to reach every stage's
paths: rare adducts, one and many spectra, both polarities, the writer's placed writes, W1's misses). The rest are
the remaining molecules in sha256 order of their id, so the same N always gives the same cut and a larger cut holds a
smaller one.

usage: e2e_cut.py N OUT_DIR
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi/data")
VISIBLE = M / "raw/competition"
BASE = M / "tmp/kaggle_20261121/e2e/test/test.parquet"


def cut(n: int) -> list[str]:
    base = list(dict.fromkeys(pl.read_parquet(BASE, columns=["molecule_id"])["molecule_id"].to_list()))
    rest = sorted(set(pl.read_parquet(VISIBLE / "test.parquet", columns=["molecule_id"])["molecule_id"]) - set(base),
                  key=lambda m: hashlib.sha256(str(m).encode()).hexdigest())
    return (base + rest)[:n]


def main() -> None:
    n, out = int(sys.argv[1]), Path(sys.argv[2])
    keep = cut(n)
    out.mkdir(parents=True, exist_ok=True)
    test = pl.read_parquet(VISIBLE / "test.parquet").filter(pl.col("molecule_id").is_in(keep))
    sample = pl.read_csv(VISIBLE / "sample_submission.csv")
    key = next(c for c in sample.columns if c in test.columns)
    test.write_parquet(out / "test.parquet")
    sample.filter(pl.col(key).is_in(keep)).write_csv(out / "sample_submission.csv")
    print(f"{len(keep)} molecules, {test.height} spectra -> {out}")


if __name__ == "__main__":
    main()
