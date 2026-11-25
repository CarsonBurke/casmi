"""Check H1 readout transfer and count realized same-ion donor supervision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.omni_np.evaluate import (
    H1,
    H1_DOMINANT_ADDUCTS,
    ID,
    SIMDATA,
    frozen_panel,
    h1_query_conditions,
    query_rr,
    score_path,
    summaries,
)


def h1_transfer(data: Path, pack: Path, checkpoint: Path, score_name: str) -> tuple[dict, list[Path]]:
    frozen, query_path = frozen_panel(data / SIMDATA / "h1-compact")
    source = data / H1 / "tree/data/test/spectra_store/meta.parquet"
    archive = data / H1 / "stage2/3308800-0.parquet"
    score, binding = score_path(pack, score_name, checkpoint)
    kin_columns = ["omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "omni_spec_mean"]
    v2_columns = ["score", "ll", "r_cell", "r_list", "spec_mean"]
    kin = pl.read_parquet(archive, columns=[*ID, "smiles", "query_mass", "formula", *kin_columns])
    new = pl.read_parquet(score, columns=[*ID, *v2_columns]).rename({c: f"v2_{c}" for c in v2_columns})
    rows = (pl.read_parquet(frozen).select(*ID, "smiles", "mkey", "is_true")
            .join(kin, on=[*ID, "smiles"], validate="1:1").join(new, on=ID, validate="1:1"))
    if len(rows) != 76_600:
        raise ValueError("H1 channels do not span the frozen physical roster")
    queries = h1_query_conditions(pl.read_parquet(query_path), pl.read_parquet(source, columns=["adduct", "mol_id"]), kin)
    truth_formula = rows.filter("is_true").select("qid", "formula").unique()
    rows = rows.join(truth_formula, on=["qid", "formula"], how="semi")
    common = rows.filter(pl.all_horizontal(*(pl.col(c).is_finite() for c in [*kin_columns, *new.columns[2:]])))
    for total, ll, cell, lists in (kin_columns[:4], [f"v2_{c}" for c in v2_columns[:4]]):
        if not np.allclose(common[total].to_numpy(), common.select(pl.col(ll) + pl.col(cell) + pl.col(lists)).to_series(),
                           atol=1e-4, rtol=1e-5):
            raise ValueError(f"{total} is not reconstructed by its native components")
    core = common.with_columns(kin_r=pl.col("omni_r_cell") + pl.col("omni_r_list"),
                               v2_r=pl.col("v2_r_cell") + pl.col("v2_r_list"))
    mix = core.with_columns(
        half_r=pl.col("v2_ll") + .5 * pl.col("v2_r"),
        twice_r=pl.col("v2_ll") + 2 * pl.col("v2_r"),
        v2_ll_kin_r=pl.col("v2_ll") + pl.col("kin_r"),
        kin_ll_v2_r=pl.col("omni_ll") + pl.col("v2_r"),
    )
    columns = ("omni_total", "v2_score", "omni_ll", "v2_ll", "kin_r", "v2_r",
               "omni_spec_mean", "v2_spec_mean", "half_r", "twice_r", "v2_ll_kin_r", "kin_ll_v2_r")
    pairs = (("v2_spec_mean", "omni_spec_mean"), ("v2_ll", "omni_ll"), ("v2_r", "kin_r"), ("v2_score", "omni_total"),
             ("v2_score", "v2_ll"), ("v2_ll_kin_r", "v2_score"), ("half_r", "v2_ll"), ("kin_ll_v2_r", "omni_total"))
    rank = query_rr(queries, mix, columns)
    heavy = pl.col("query_mass") >= 550
    minor = ~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)
    masks = {"all": pl.lit(True), "heavy_minor": heavy & minor, "heavy_common": heavy & ~minor,
             "light_minor": ~heavy & minor, "light_common": ~heavy & ~minor}
    metrics = summaries(rank, masks, columns, pairs)

    # Each side of the comparison takes a single physical drawing chosen by the same likelihood score.
    channel = ("v2_ll", "v2_r", "kin_r")
    sorted_rows = core.sort(["qid", "v2_ll", "ik14"], descending=[False, True, False])
    chosen = [sorted_rows.filter(pl.col("is_true") == truth).unique("qid", keep="first").select("qid", *channel)
              for truth in (True, False)]
    best = (chosen[0].join(chosen[1], on="qid", suffix="_rival", validate="1:1")
            .select("qid", *((pl.col(c) - pl.col(f"{c}_rival")).alias(f"{c}_margin") for c in channel)))
    # Duplicate metric identities only contribute their highest likelihood drawing to the spread check.
    spreads = (sorted_rows.unique(["qid", "mkey"], keep="first").group_by("qid")
               .agg(*((pl.col(c).quantile(.9) - pl.col(c).quantile(.1)).alias(f"{c}_spread") for c in channel)))
    detail = rank.join(best, on="qid", how="left", validate="1:1").join(spreads, on="qid", how="left", validate="1:1")
    for name, mask in masks.items():
        d = detail.filter(mask)
        metrics[name]["ordering"] = d.select(
            comparable=pl.col("v2_ll_margin").is_not_null().sum(),
            r_penalizes=(pl.col("v2_r_margin") < 0).sum(), kin_r_penalizes=(pl.col("kin_r_margin") < 0).sum(),
            rr_worse_with_v2_r=(pl.col("v2_score") < pl.col("v2_ll")).sum(),
            rr_better_with_v2_r=(pl.col("v2_score") > pl.col("v2_ll")).sum(),
            **{f"median_{c}_{s}": pl.col(f"{c}_{s}").median() for c in channel for s in ("margin", "spread")},
        ).row(0, named=True)
    return {"groups": metrics, "same_formula_rows": len(rows), "common_finite_rows": len(common)}, [
        frozen, query_path, source, archive, score, binding, checkpoint,
    ]


def donor_support(plan: Path, spectra: pl.DataFrame, chemistry: pl.DataFrame) -> dict:
    with np.load(plan, allow_pickle=False) as arrays:
        scans, spec_off, members_off = (arrays[f"rank.{name}"] for name in ("spec", "spec_off", "m_off"))
        nll = arrays["nll.spec"]
    widths = np.diff(spec_off)
    if (widths <= 0).any() or len(widths) != members_off[-1] or widths.sum() != len(scans):
        raise ValueError("malformed donor membership offsets")
    members = np.repeat(np.arange(len(widths), dtype=np.int32), widths)
    units = np.repeat(np.arange(len(members_off) - 1, dtype=np.int32), np.diff(members_off))
    sampled = (spectra.select(pl.all().gather(pl.Series(scans, dtype=pl.UInt32)))
               .with_columns(member=pl.Series(members), unit=pl.Series(units[members]))
               .join(chemistry, on="mol_id", how="left", validate="m:1"))
    nll_rows = (spectra.select(pl.all().gather(pl.Series(nll, dtype=pl.UInt32)))
                .join(chemistry, on="mol_id", how="left", validate="m:1"))
    if sampled["mass"].null_count() or nll_rows["mass"].null_count():
        raise ValueError("planned scan owner missing from the formula mass ledger")
    heavy_minor = (pl.col("mass") >= 550) & ~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS) & (pl.col("lib") != "enveda-180")
    minor = sampled.filter(heavy_minor)
    pairable = (minor.group_by("unit", "adduct").agg(pl.col("member").n_unique().alias("members"))
                .filter(pl.col("members") >= 2))
    paired = minor.join(pairable.select("unit", "adduct"), on=["unit", "adduct"], how="semi")
    return {"rank_units": len(members_off) - 1, "rank_members": len(widths), "rank_scan_draws": len(scans),
            "heavy_minor_rank_draws": len(minor), "heavy_minor_units": minor["unit"].n_unique(),
            "same_ion_heavy_minor_units": paired["unit"].n_unique(),
            "same_ion_heavy_minor_members": paired["member"].n_unique(),
            "same_ion_heavy_minor_owners": paired["mol_id"].n_unique(),
            "nll_scan_draws": len(nll), "heavy_minor_nll_draws": nll_rows.filter(heavy_minor).height}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--score-name", required=True)
    ap.add_argument("--v1-plan", type=Path, required=True)
    ap.add_argument("--v2-plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = Path("data")
    with usage.Scope() as scope:
        result, inputs = h1_transfer(data, args.pack, args.checkpoint, args.score_name)
        scan_path, mol_path = data / "corpus/spectra_store/meta.parquet", data / "corpus/structures.parquet"
        scans = pl.read_parquet(scan_path, columns=["mol_id", "adduct", "lib"])
        masses = pl.read_parquet(mol_path, columns=["mol_id", "mass"])
        result["support"] = {label: donor_support(plan, scans, masses)
                             for label, plan in (("v1", args.v1_plan), ("v2", args.v2_plan))}
        paths = [*inputs, scan_path, mol_path, args.v1_plan, args.v2_plan]
        result["inputs"] = {str(path): receipt.file_digest(path) for path in paths}
    receipt.write(args.out, result | {"usage": scope.report()})
    print(json.dumps({"heavy_minor": result["groups"]["heavy_minor"], "support": result["support"]}))


if __name__ == "__main__":
    main()
