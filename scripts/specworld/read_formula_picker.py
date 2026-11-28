"""Measure formula coverage and ranks after sealed, label-free issuance."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_formula_rank import _intervals

PRIMARY = (1, 3, 5, 10)
ARCHIVE_PANEL = {"w1-disj": "w1", "h1": "h1-k128", "np500": "np500-k128", "z_np": "z_np"}


def formula_report(truth: pl.DataFrame, ranks: pl.DataFrame, legacy: pl.DataFrame | None = None) -> dict:
    label = truth.select("qid", "family", pl.col("truth_formula").alias("formula"))
    if (label.is_empty() or label["qid"].is_duplicated().any() or any(label.null_count().row(0))
            or ranks.select("qid", "formula", "arm").is_duplicated().any()
            or ranks.select("qid", "arm", "rank").is_duplicated().any()
            or (ranks["rank"] <= 0).fill_null(True).any()
            or ranks.join(label.select("qid"), on="qid", how="anti").height):
        raise ValueError("formula arms must bind distinct ranked hypotheses to the signed roster")
    arms = ranks["arm"].unique().sort().to_list()
    if "right" not in arms or "precursor" not in arms:
        raise ValueError("read needs right-spectrum and precursor-only controls")
    ranked = (ranks.join(label.select("qid", "formula"), on=["qid", "formula"], how="semi")
              .select("qid", "arm", "rank").pivot(on="arm", index="qid", values="rank"))
    panel = label.join(ranked, on="qid", how="left", validate="1:1")
    for arm in arms:
        if arm not in panel.columns:
            panel = panel.with_columns(pl.lit(None, dtype=pl.Int64).alias(arm))
    if legacy is not None:
        if legacy["qid"].is_duplicated().any() or legacy.join(label.select("qid"), on="qid", how="anti").height:
            raise ValueError("legacy formulas lie outside the signed cohort")
        panel = panel.join(legacy.select("qid", legacy_formula="formula"), on="qid", how="left", validate="1:1")
        panel = panel.with_columns(legacy=pl.when(pl.col("legacy_formula") == pl.col("formula")).then(1))
        arms.append("legacy")

    def counts(rows, arm):
        return {"coverage": rows[arm].is_not_null().sum(),
                **{f"r{k}": (rows[arm] <= k).fill_null(False).sum() for k in PRIMARY}}

    result = {"queries": len(panel), "families": panel["family"].n_unique(),
              "counts": {arm: counts(panel, arm) for arm in arms if arm not in ("perm", "right_matched")},
              "right_vs_precursor": _intervals(panel, "right", "precursor")}
    if legacy is not None:
        result["right_vs_legacy_first"] = _intervals(panel, "right", "legacy")
    if ("perm" in arms) != ("right_matched" in arms):
        raise ValueError("wrong spectra need a matched-right control")
    if "perm" in arms:
        right_keys = ranks.filter(arm="right_matched").select("qid", "formula").sort("qid", "formula")
        wrong_keys = ranks.filter(arm="perm").select("qid", "formula").sort("qid", "formula")
        if not len(right_keys) or not right_keys.equals(wrong_keys):
            raise ValueError("matched acquisition methods need exactly the same keys")
        matched = panel.join(right_keys.select("qid").unique(), on="qid", how="semi")
        result["matched"] = {
            "queries_with_menu": len(matched), "counts": {arm: counts(matched, arm)
                                                         for arm in ("right_matched", "perm")},
            "right_vs_perm": _intervals(matched, "right_matched", "perm"),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=ARCHIVE_PANEL, required=True)
    for name in ("ranks", "truth", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--legacy", type=Path)
    args = parser.parse_args()
    inputs = {}
    tables = {}
    for name in ("ranks", "truth", "legacy"):
        if (path := getattr(args, name)) is None:
            continue
        path = check_unsealed(path)
        inputs[name] = receipt.file_digest(path)
        frame = pl.read_parquet(path)
        tables[name] = (
            frame.filter(pl.col("panel").is_in([args.panel, ARCHIVE_PANEL[args.panel]]))
            if "panel" in frame.columns else frame
        )
        if receipt.file_digest(path) != inputs[name]:
            raise ValueError(f"formula input changed during read: {name}")
    report = formula_report(**tables)
    receipt.write(check_unsealed(args.out), {"panel": args.panel, "inputs": inputs, "report": report})


if __name__ == "__main__":
    main()
