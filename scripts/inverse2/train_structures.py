"""The structures an inverse run trains on, by the trainer's own population (casmi.inverse.train.populations):
every structure with at least one training spectrum, with its metric key and training-spectrum count.

S1's arms share one split (the novel-z arm), so one list serves them all. gen flags its novel_z structures by
their nearest training neighbour from this list, the same way the trainer's split defines training.

    train_structures.py CONFIG OUT.parquet

Run with PYTHONPATH=<the trainer's src> from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.config import parse_config
from casmi.inverse.train import InverseTrainConfig, populations
from casmi.spectra import SpectrumStore


def main() -> None:
    config, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = parse_config(InverseTrainConfig(), ["--config", str(config)])
    if cfg.e180_share != 1.0:
        raise SystemExit("e180_share < 1 samples structures per epoch; the list would overstate training")
    spectra = SpectrumStore()
    _, pop = populations(cfg, spectra)
    mol, n = np.unique(spectra.mol_id[pop.train], return_counts=True)
    trained = pl.DataFrame({"mol_id": mol, "n_train_spectra": n})
    keys = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key"])
    table = (trained.join(keys, on="mol_id", how="left", maintain_order="left")
             .with_columns(ik14=pl.col("key").str.slice(0, 14)))
    if table["key"].null_count():
        raise ValueError("training structures without a corpus key")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    receipt.write(out.with_suffix(".json"), {
        "config": receipt.file_digest(config), "splits": str(cfg.splits), "structures": table.height,
        "spectra": int(n.sum()), "table": receipt.file_digest(out)})
    print(f"{table.height} training structures, {int(n.sum())} training spectra -> {out}")


if __name__ == "__main__":
    main()
