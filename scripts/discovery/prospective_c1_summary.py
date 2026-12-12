"""Grade-only source support for a fixed, identity-independent acquisition veto."""

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_judge as judge
from scripts.discovery.prospective_frame import require, sha

PIN = "606d746372d8e3ce882ff01e898e1f8feb56cc21c3b1109ae9e2da45c8714501"


def run():
    path = cover.OUT.with_name("discovery_prospective_c1_scans_20261212.npy")
    require(sha(path) == PIN and sha(cover.META) == cover.panel_spectra.LIBRARY_META, "wrong receipt")
    denied = np.load(path, allow_pickle=False)
    owners, _ = judge.private(judge.PIN)
    subset = (
        pl.scan_parquet(cover.META)
        .with_row_index("scan")
        .filter(
            pl.col("mol_id").is_in(owners["mol_id"].implode()), pl.col("high_res"), pl.col("adduct_id") >= 0
        )
        .select("scan", "mol_id", "lib")
        .collect()
        .join(owners.select("mol_id", "source"), on="mol_id", validate="m:1")
    )
    allowed = subset.filter(~denied[subset["scan"].to_numpy()])
    require(not allowed["lib"].is_in(cover.custody.NAMES).any(), "source leak")
    counts = allowed.group_by("source").agg(pl.col("mol_id").n_unique()).sort("source")
    print(len(allowed), dict(counts.iter_rows()))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
