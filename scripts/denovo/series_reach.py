"""Compare archived writer reach on series-held-out structures and their controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process

ARMS = ("z", "mate")
METRICS = ("written", "reach_at25")
STRATA = ("lib", "np_like", "bag_bin", "size_bin")
MATES = "z_mate"


def bins(column, low, high):
    v = pl.col(column)
    return pl.when(v < low).then(0).when(v < high).then(1).otherwise(2)


def archived(data):
    from casmi.chem import ELEMENT_INDEX

    read = data / "tmp/aligned_20261116/agents/novel-read/read_rows.parquet"
    pack = data / "aligned/wpack2"
    refs = (
        pl.scan_parquet(read)
        .filter(pl.col("clean") & (pl.col("run") == "novel-z") & (pl.col("step") == 15000)
                & pl.col("pool").is_in(["z_np", "z_other", MATES]))
        .select("qid", "lib", "np_like", "n_spectra", *METRICS,
                arm=pl.when(pl.col("pool") == MATES).then(pl.lit("mate")).otherwise(pl.lit("z")))
        .collect()
    )
    counts = refs.group_by("arm").len()
    if dict(counts.iter_rows()) != {"z": 688, "mate": 625} or refs["qid"].n_unique() != len(refs):
        raise ValueError("Unexpected clean-cohort binding")
    rows = (
        pl.scan_parquet(pack / "molecules.parquet")
        .select("mol_id").with_row_index("pack_row")
        .select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "pack_row")
        .join(refs.select("qid").lazy(), on="qid", how="semi")
        .collect()
    )
    formulas = np.load(pack / "m_formula.npy", mmap_mode="r")[rows["pack_row"].to_numpy()]
    heavy = formulas.sum(1) - formulas[:, ELEMENT_INDEX["H"]]
    return refs.join(
        rows.with_columns(heavy=pl.Series(heavy)).select("qid", "heavy"), on="qid", validate="1:1"
    ).with_columns(bag_bin=bins("n_spectra", 2, 4), size_bin=bins("heavy", 20, 35))


def summarize(rows, min_cell=5):
    parts = [rows.filter(pl.col("arm") == arm) for arm in ARMS]
    strata = [
        part.group_by(*STRATA).agg(
            pl.len().alias(f"n_{arm}"), *(pl.col(name).sum().alias(f"{name}_{arm}") for name in METRICS)
        )
        for arm, part in zip(ARMS, parts, strict=True)
    ]
    matched = (
        strata[0].join(strata[1], on=list(STRATA), validate="1:1")
        .filter((pl.col("n_z") >= min_cell) & (pl.col("n_mate") >= min_cell))
        .with_columns(mass=pl.min_horizontal("n_z", "n_mate"))
    )
    common = matched["mass"].sum()
    if not common:
        raise ValueError("No common cells meet the fixed minimum")
    groups = {}
    for arm, part in zip(ARMS, parts, strict=True):
        sizes = matched[f"n_{arm}"]
        weights = matched["mass"] / common
        groups[arm] = dict(
            n=len(part),
            supported=int(sizes.sum()),
            effective_n=float(1 / ((weights ** 2 / sizes).sum())),
            raw={m: part[m].mean() for m in METRICS},
            standardized={m: float((weights * matched[f"{m}_{arm}"] / sizes).sum()) for m in METRICS},
        )
    return {
        "groups": groups,
        "common_cells": len(matched),
        "matched_cells": matched.sort(*STRATA).to_dicts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--area", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.05, whole=True) as scope:
        result = summarize(archived(args.data))
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.area / "series_reach.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
