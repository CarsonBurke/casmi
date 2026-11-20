"""Select frozen W1 guided seeds using the registered packed catalogue."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl


def indexed_guided(masses: pl.DataFrame, refs: pl.DataFrame, isomers: Path,
                   workers: int, scratch: Path) -> pl.DataFrame:
    from casmi.chem import morgan_cache
    from casmi.generate import pipeline
    from casmi.generate.guided import guided_products

    # The seed picker comes from the checkout. Products and all other W1 stages
    # continue to use the frozen runtime.
    helper = Path(__file__).resolve()
    source = helper.parents[2] / "src"
    with TemporaryDirectory(dir=scratch, prefix="guided-seeds-") as tmp:
        path = Path(tmp)
        masses.write_parquet(path / "masses.parquet")
        refs.write_parquet(path / "refs.parquet")
        subprocess.run(
            [sys.executable, str(helper), str(path), str(pipeline.DB), str(isomers), str(morgan_cache().root),
             str(workers)],
            env={**os.environ, "PYTHONPATH": str(source)},
            check=True,
        )
        seeds = pl.read_parquet(path / "seeds.parquet")
    seeds = (seeds.sort(["qid", "edit", "seed_sim", "seed_literature", "seed_ik14"],
                        descending=[False, False, True, True, False])
             .group_by("qid", "edit", maintain_order=True).head(20))
    print(f"seeds: {seeds.height} (query, edit, seed) rows", flush=True)
    return guided_products(seeds, workers)


def main():
    from functools import partial

    from casmi.cache import FingerprintCache
    from casmi.chem import _morgan_bits_chunk
    from casmi.generate import guided, pipeline

    root, db, store, cache = map(Path, sys.argv[1:5])
    workers = int(sys.argv[5])
    pipeline.DB = db
    guided.morgan_cache = partial(FingerprintCache, cache, _morgan_bits_chunk, val_dtype=None)
    selected = guided.select_seeds(pl.read_parquet(root / "masses.parquet"), pl.read_parquet(root / "refs.parquet"),
                                   20, 10.0, workers, isomers=store)
    selected.write_parquet(root / "seeds.parquet")


if __name__ == "__main__":
    main()
