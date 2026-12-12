"""Replay both locked 25-position listings from the unpadded routes, without labels."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage

ROOT = Path("data/tmp/discovery_system_measured_20261211")
RELEASE = "cf60fa59c2ca578ddce4bcf4f31038a4d436fc0991d2c0b029f9160f1e46f5bd"


def read():
    path = ROOT / "release.json"
    if receipt.file_digest(path)["sha256"] != RELEASE:
        raise ValueError("changed release")
    doc = json.loads(path.read_bytes())
    files = {**doc["outputs"], "routes.parquet": doc["routes"], "models.npz": doc["models"]}
    for name, digest in files.items():
        if receipt.file_digest(ROOT / name) != digest:
            raise ValueError(f"changed output {name}")
    with np.load(ROOT / "models.npz", allow_pickle=False) as data:
        shapes = {f"{k}_{g}": w for k, w in (("parent", 38), ("prior", 60), ("full", 92)) for g in (1, 7)}
        if set(data.files) != set(shapes) or not all(
            data[k].shape == (w,) and np.isfinite(data[k]).all() for k, w in shapes.items()
        ):
            raise ValueError("incomplete fitted models")
    routes = pl.read_parquet(ROOT / "routes.parquet")
    ids = routes["molecule_id"]
    if (
        len(ids) != ids.n_unique()
        or len(ids) != 845
        or hashlib.sha256("\n".join(ids).encode()).hexdigest() != doc["order_sha256"]
    ):
        raise ValueError("route order")
    results = {}
    for name in doc["outputs"]:
        table = pl.read_parquet(ROOT / name)
        if not table["molecule_id"].equals(ids):
            raise ValueError("listing order")
        results[name] = table["smiles"].to_list()
    counts = Counter()
    for (bridge, ring, swaps), parent, site in zip(
        routes.select("fit_bridge", "fit_ring", "site_bridge").iter_rows(),
        results["parent.parquet"],
        results["site.parquet"],
        strict=True,
    ):
        if len(bridge) != len(swaps):
            raise ValueError("changed quota")
        for proposed, listing in ((bridge, parent), (swaps, site)):
            tagged = [(i + i // 4, v) for i, v in enumerate(proposed[:20])]
            tagged.extend((i * 5 + 4, v) for i, v in enumerate(ring[:5]))
            reconstructed = [v or None for _, v in sorted(tagged)]
            if listing != reconstructed + [None] * (25 - len(reconstructed)):
                raise ValueError("slot drift")
        counts["bridge"] += min(len(bridge), 20)
        counts["ring"] += min(len(ring), 5)
        counts["changed"] += parent != site
        counts["position"] += sum(a != b for a, b in zip(parent, site, strict=True))
        additions = set(site) - set(parent) - {None}
        counts["owners_w_additions"] += bool(additions)
        counts["additions"] += len(additions)
        counts["short"] += None in parent
    return dict(counts)


if __name__ == "__main__":
    with usage.Scope() as scope:
        print(read(), usage.process())
    print(scope.report())
