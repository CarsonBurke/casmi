"""Read the paired 654-owner catalogue gate for the frozen slot-fill append."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.v7fix_clean_slotfill_h1 import FORMAT as H1_FORMAT
from scripts.kaggle.v7fix_slotfill_np500 import FORMAT as NP500_FORMAT
from scripts.specworld.read_union_incumbent import _artifact, _read

DRAWS = 5000


def panel_bootstrap(rows: pl.DataFrame, rng: np.random.Generator) -> np.ndarray:
    _, family = np.unique(rows["family"].to_numpy(), return_inverse=True)
    counts = np.bincount(family)
    delta = np.bincount(family, weights=(rows["append"] - rows["base"]).to_numpy())
    sample = rng.integers(len(counts), size=(DRAWS, len(counts)))
    return delta[sample].sum(axis=1) / counts[sample].sum(axis=1)


def run(root: Path) -> dict:
    inputs = Inputs()
    parts = []
    reports = {}
    for name, path, format_, tape, prefix, count in (
        ("h1", root / "h1/paired", H1_FORMAT, "paired-rr.parquet", "", 154),
        ("np500", root / "np500-paired", NP500_FORMAT, "paired-owners.parquet", "right_", 500),
    ):
        report = _read(inputs, path / "manifest.json")
        if report["format"] != format_ or report["queries"] != count:
            raise ValueError(f"{name} does not bind the expected frozen slot-fill panel")
        columns = [pl.col(prefix + arm + "_rr").alias(arm) for arm in ("base", "append")]
        rows = pl.read_parquet(_artifact(inputs, path, report, tape)).select("qid", "family", *columns).sort("qid")
        if (rows.height != count or rows["qid"].n_unique() != count or rows["family"].null_count()
                or not rows.select(pl.all_horizontal(pl.col("base", "append").is_between(0, 1))
                                   .fill_null(False).all()).item()):
            raise ValueError(f"{name} has invalid paired owners or reciprocal ranks")
        parts.append(rows)
        reports[name] = report
    rng = np.random.default_rng(0)
    n = sum(rows.height for rows in parts)
    base, append = [sum(rows[arm].sum() for rows in parts) / n for arm in ("base", "append")]
    boot = sum(rows.height * panel_bootstrap(rows, rng) for rows in parts) / n
    low, high = np.quantile(boot, (.025, .975)).tolist()
    delta = append - base
    gates = {
        "pooled_delta_ge_minus_0p005": delta >= -.005,
        "pooled_ci_low_ge_minus_0p01": low >= -.01,
        **{name: reports["np500"]["gates"][name] for name in
           ("perm_mrr_within_parent_noise", "fixed_rho_within_parent_noise")},
    }
    return {
        "format": "casmi-v7fix-slotfill-pooled-catalogue-v1",
        "scope": "Frozen slot-fill issued H1 and blind NP500 right; panel-stratified family bootstrap",
        "queries": n, "panels": {name: reports[name]["queries"] for name in reports},
        "base": base, "append": append, "delta": delta, "ci95": [low, high], "draws": DRAWS,
        "gates": gates, "passed": all(gates.values()), "inputs": inputs.digests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = check_unsealed(args.root)
    out = root / "catalogue-pooled.json"
    if out.exists():
        raise FileExistsError(out)
    receipt.write(out, run(root))


if __name__ == "__main__":
    main()
