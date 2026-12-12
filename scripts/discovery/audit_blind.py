"""Independent diagnostics for donor owner aliases and legacy checkpoint metadata."""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.prepare_blind import BUNDLE, OUT, REF, REF_PINS, read
from scripts.discovery.writer_offers import ORIGIN, Inputs
from scripts.v33.masked_policy import alias_keys, population


def audit():
    manifest = json.loads(
        checked(
            OUT / "manifest.json", "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
        ).read_bytes()
    )
    source = Inputs()
    labels = alias_keys(population(Path("data")))
    base = ORIGIN + "roles-fit/pack/molecules.parquet"
    mol = pl.read_parquet(source.bind(base, source.guard["overlays"]["molecules.parquet"]), columns=["key"])
    keys = mol["key"].to_numpy().astype("S14")
    allowed = read(BUNDLE / "guard/analog", "clean_lib")
    clean = read(OUT / "analog", "clean_lib")
    excluded = allowed & ~clean
    forbidden = labels | set(keys[excluded].tolist())
    a, b = (np.load(checked(REF / f"{name}.npy", REF_PINS[name])) for name in ("mol_ik14", "mol_metric_key"))
    while True:
        hit = np.isin(a, sorted(forbidden)) | np.isin(b, sorted(forbidden))
        aliases = (set(a[hit]) | set(b[hit])) - {b""}
        if aliases <= forbidden:
            break
        forbidden.update(aliases)
    remaining = np.isin(keys[clean], sorted(forbidden)).sum()
    state = torch.load(
        checked(OUT / "fit/best.pt", manifest["files"]["fit/best.pt"]["sha256"]),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    metadata = json.dumps({k: v for k, v in state.items() if k != "model"}, default=str)
    exposure = labels & {s.encode() for s in re.findall("[A-Z]{14}", metadata)}
    print(
        {
            "affected": int(excluded.sum()),
            "remaining_aliases": int(remaining),
            "checkpoint_owners": len(exposure),
            "metadata_size": len(metadata),
            "metric_aliases": len(forbidden),
            "usage": process(),
        }
    )
    require(not exposure and not remaining and excluded.sum() == 5, "blocked alias in runtime")


if __name__ == "__main__":
    audit()
