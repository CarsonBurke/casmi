"""Read frozen Spec2FP ranking, fusion, nomination, and spectrum-use gates on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.fusion import fused, z
from casmi.queries import read_queries
from casmi.setrank_nomination import nominate_many
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import H1, NP500, panel_inputs
from scripts.analog_ctx.eval_pack import W1_KEYS
from scripts.analog_ctx.report import S1P, W1_BASE, per_query_rho, read_summary, rr_table
from scripts.setrank.current_w1 import current_rows
from scripts.setrank.union_w1 import ARCHIVES, CHANNELS, hit_rows
from scripts.spec2fp.eval_pack import KEY

GENERIC = ("spec2fp", "contrast", "blend", "centered")
FUSION_WEIGHT = 0.5


def base_rows(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        blend=pl.when(pl.col("spec2fp").is_not_null() & pl.col("contrast").is_not_null())
        .then(z("spec2fp", ("qid",)) + 0.5 * z("contrast", ("qid",))),
        centered=pl.col("bit_projection") + pl.col("null_offset"),
    ).sort(KEY)


def model_arms(rows: pl.DataFrame) -> tuple[str, ...]:
    return GENERIC + tuple(c for c in ("prior_standardized", "v1") if c in rows.columns)


def model_pairs(rows: pl.DataFrame) -> tuple[tuple[str, str], ...]:
    return (("spec2fp", "v1"),) if "v1" in rows.columns else ()


def attach(rows: pl.DataFrame, scores: pl.DataFrame, keys: list[str] = KEY) -> pl.DataFrame:
    joined = rows.join(scores, on=keys, how="left", validate="1:1", maintain_order="left")
    for c in scores.columns:
        if c not in keys and joined[c].null_count():
            raise ValueError(f"frozen score {c} has missing roster rows")
    return joined


def conditional_fusion(rows: pl.DataFrame, incumbent: str) -> pl.DataFrame:
    adjusted = fused(rows.select("qid", "formula", incumbent, "spec2fp"), "spec2fp", FUSION_WEIGHT, [incumbent])
    return rows.with_columns(adjusted[incumbent].alias("fused"))


def section(queries, rows, cols, pairs):
    return read_summary(rr_table(queries, rows.sort(KEY), cols), cols, pairs)


def np500(data: Path, rows: pl.DataFrame) -> dict:
    incumbent = data / NP500
    kin = pl.read_parquet(incumbent / "table/scores/kin2_channels.parquet").select(*KEY, kin2="score")
    xe = pl.read_parquet(data / S1P).select(*KEY, s1p_xe="xe_mean", s1p_inv="inv_mean")
    rows = attach(attach(base_rows(rows), kin), xe).with_columns(
        baseline=z("kin2", ("qid",)) + 0.5 * z("s1p_xe", ("qid",)),
    ).with_columns(fused=pl.col("baseline") + FUSION_WEIGHT * z("spec2fp", ("qid",)))
    queries = read_queries(incumbent / "queries.parquet").select("qid")
    nearest = (pl.read_parquet(incumbent / "nn.parquet").filter(pl.col("pool") == "db")
               .select("qid", "nn_tanimoto"))
    queries = queries.join(nearest, on="qid", validate="1:1", how="left")
    arms = (*model_arms(rows), "spec2fp_perm", "spec2fp_shuffle", "contrast_perm", "contrast_shuffle",
            "kin2", "s1p_xe", "s1p_inv", "baseline", "fused")
    comparisons = (("fused", "baseline"), ("spec2fp", "s1p_inv"),
                   ("spec2fp", "spec2fp_perm"), ("spec2fp", "spec2fp_shuffle"),
                   ("contrast", "contrast_shuffle")) + model_pairs(rows)
    if "spec2fp_mass_scramble" in rows.columns:
        arms += ("spec2fp_mass_scramble", "contrast_mass_scramble")
        comparisons += (("spec2fp", "spec2fp_mass_scramble"),)
    per = rr_table(queries, rows.sort(KEY), arms)
    subsets = {"all": per, "tan_ge_06": per.filter(pl.col("nn_tanimoto") >= .6),
               "tan_ge_08": per.filter(pl.col("nn_tanimoto") >= .8)}
    right_q, store_path = panel_inputs(data, "np500", {})
    switched = read_queries(incumbent / "queries_perm.parquet").select("qid", swapped="spectra")
    both = right_q.select("qid", "spectra").join(switched, on="qid", validate="1:1")
    store = SpectrumStore(store_path)
    compatible = []
    for own, wrong in both.select("spectra", "swapped").iter_rows():
        a, b = np.asarray(own), np.asarray(wrong)
        compatible.append(bool(((store.adduct_id[a, None] == store.adduct_id[b])
                                & (abs(store.precursor_mz[a, None] - store.precursor_mz[b]) <= .02)).any()))
    def rho(a, b, table=rows):
        return per_query_rho(table.select("qid", analog_ctx=a, control=b), "control")
    compatible_rows = rows.join(both.filter(pl.Series(compatible)).select("qid"), on="qid", how="semi")
    same_formula_foreign = (right_q.group_by("formula").len().filter(pl.col("len") > 1)["len"].sum())
    return {s: read_summary(part, arms, comparisons) for s, part in subsets.items()} | {
        "right_perm": rho("spec2fp", "spec2fp_perm"),
        "right_shuffle": rho("spec2fp", "spec2fp_shuffle"),
        "contrast_right_perm": rho("contrast", "contrast_perm"),
        "contrast_right_shuffle": rho("contrast", "contrast_shuffle"),
        "permutation_acquisition_compatible": int(sum(compatible)),
        "permutation_acquisition_compatible_rho": rho("spec2fp", "spec2fp_perm", compatible_rows),
        "same_formula_foreign_queries": same_formula_foreign,
    } | ({"right_mass_scramble": rho("spec2fp", "spec2fp_mass_scramble"),
          "contrast_right_mass_scramble": rho("contrast", "contrast_mass_scramble")}
         if "spec2fp_mass_scramble" in rows.columns else {})


def h1(data: Path, rows: pl.DataFrame) -> dict:
    archive = pl.read_parquet(data / H1 / "run/stage2/3308800-0.parquet")
    columns = archive.select(*KEY, "formula", "omni_total", "inv_mean", "anb_wmean")
    rows = conditional_fusion(attach(base_rows(rows), columns, [*KEY, "formula"]), "omni_total")
    queries, _ = panel_inputs(data, "h1", {})
    queries = queries.select("qid", true_formula="formula")
    within = rows.join(queries.rename({"true_formula": "formula"}), on=["qid", "formula"], how="semi")
    arms = (*model_arms(rows), "omni_total", "inv_mean", "anb_wmean", "fused")
    pairs = (("spec2fp", "omni_total"), ("fused", "omni_total"), ("spec2fp", "inv_mean")) + model_pairs(rows)
    hypothesis = (rows.group_by("qid", "formula")
                  .agg(offset=(pl.col("spec2fp") - pl.col("bit_projection")).first(),
                       negative_mean=pl.col("null_offset").first()))
    offset = hypothesis.select("offset", "negative_mean",
                               expected_null=pl.col("offset") - pl.col("negative_mean")).to_numpy()
    return {"all": section(queries, rows, arms, pairs), "same_formula": section(queries, within, arms, pairs),
            "null_offsets": {"hypotheses": len(hypothesis), "quantiles_q25_median_q75": {
                k: np.nanquantile(offset[:, i], [.25, .5, .75]).tolist() for i, k in enumerate(
                    ("offset", "negative_mean", "expected_null"))}}}


def clean_z(data: Path, rows: pl.DataFrame) -> dict:
    queries, _ = panel_inputs(data, "clean-z", {})
    queries = queries.select("qid", "pool").cast({"qid": pl.UInt32})
    rows = base_rows(rows).with_columns(tie=pl.lit(0.0))
    arms = (*model_arms(rows), "tie")
    table = rr_table(queries, rows, arms)
    return {label: read_summary(part, arms, (("spec2fp", "tie"),) + model_pairs(rows)) for label, part in {
        "all": table, "z_np": table.filter(pl.col("pool") == "z_np"),
        "z_other": table.filter(pl.col("pool") == "z_other"),
    }.items()}


def nomination(data: Path, scores: pl.DataFrame) -> dict:
    queries, candidates, _, _ = current_rows(data)
    physical = pl.read_parquet(data / W1_KEYS, columns=KEY)
    for name, (relative, channels) in ARCHIVES.items():
        cache = pl.read_parquet(data / relative, columns=[*KEY, *channels])
        if not cache.select(KEY).equals(physical):
            raise ValueError(f"{name} nomination archive has another physical order")
        candidates = candidates.join(cache, on=KEY, how="left", validate="1:1")
    candidates = candidates.join(scores.select(*KEY, "spec2fp"), on=KEY, how="left", validate="1:1")
    candidates = candidates.with_columns(
        pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in ("anb_wmean", "lib_sim_max"))
    picks = nominate_many(candidates, {"baseline": CHANNELS, "spec2fp": (*CHANNELS, "spec2fp")}, limit=128)
    cells = queries.select("qid", "pool", "cls")
    for label, nominees in picks.items():
        hits = hit_rows(queries, nominees).with_columns(pl.lit(True).alias(label))
        cells = cells.join(hits, on="qid", how="left", validate="1:1").with_columns(pl.col(label).fill_null(False))
    markers = cells.with_columns(gained=pl.col("spec2fp") & ~pl.col("baseline"),
                                 lost=pl.col("baseline") & ~pl.col("spec2fp"))
    agg = (pl.len().alias("queries"), *[pl.col(c).sum() for c in ("baseline", "spec2fp", "gained", "lost")])
    return {"all": markers.select(*agg).row(0, named=True),
            "cells": markers.group_by("pool", "cls").agg(*agg).sort("pool", "cls").to_dicts()}


def w1(data: Path, rows: pl.DataFrame) -> dict:
    arm = data / W1_BASE / "arms/e-m1-noprov:mk-s1p"
    fit = json.loads((arm / "fit.json").read_text())
    values = np.load(arm / "oof.npy", mmap_mode="r")[fit["ladder"].index(300)]
    anchor = pl.read_parquet(data / W1_KEYS, columns=[*KEY, "is_true"])
    incumbent = anchor.select(KEY).with_columns(baseline=pl.Series(values))
    rows = conditional_fusion(attach(base_rows(rows), incumbent), "baseline")
    # Keep the signed hit labels used by the archived W1 ranker, including equivalent drawing rows.
    rows = rows.join(anchor.rename({"is_true": "archived_true"}), on=KEY, validate="1:1", maintain_order="left")
    rows = rows.with_columns(is_true=pl.col("is_true") | pl.col("archived_true"))
    queries = read_queries(data / W1_BASE / "queries.parquet").select("qid", "pool", "member", "family")
    arms = (*model_arms(rows), "baseline", "fused")
    per = rr_table(queries, rows.sort(KEY), arms)
    groups = {"all": per}
    for pool in ("np", "pub"):
        groups[f"{pool}_non_member"] = per.filter((pl.col("pool") == pool) & ~pl.col("member"))
    return {name: read_summary(part, arms, (("fused", "baseline"),) + model_pairs(rows)) for name, part in groups.items()} | {
        "setrank": nomination(data, rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--v1-small", type=Path)
    p.add_argument("--v1-large", type=Path)
    p.add_argument("--panels", choices=("h1", "np500", "clean-z", "w1"), nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    funcs = {"h1": h1, "np500": np500, "clean-z": clean_z, "w1": w1}
    results = {}
    binding = {}
    score_receipt = json.loads((args.scores / "score.json").read_text())
    with usage.Scope() as scope:
        for panel in args.panels:
            file = args.scores / f"{panel}.parquet"
            signed = score_receipt["panels"][panel]
            if (receipt.file_digest(file) != signed["output"]
                    or receipt.file_digest(args.eval / panel / "pack.json") != signed["pack"]):
                raise ValueError(f"{panel} result does not match the signed scoring and roster receipts")
            rows = pl.read_parquet(file)
            reference = args.v1_small if panel in ("h1", "np500") else args.v1_large
            if reference is not None:
                v1_report = json.loads((reference / "score.json").read_text())["panels"][panel]
                v1_path = reference / f"{panel}.parquet"
                if v1_report["pack"] != signed["pack"] or v1_report["output"] != receipt.file_digest(v1_path):
                    raise ValueError(f"{panel} v1 reference addresses another frozen roster")
                identities = (*KEY, "formula", "mkey", "is_true")
                v1 = pl.read_parquet(v1_path, columns=[*identities, "spec2fp"])
                if not rows.select(identities).equals(v1.select(identities)):
                    raise ValueError(f"{panel} v1 reference physical rows differ")
                rows = rows.with_columns(v1["spec2fp"].alias("v1"))
            results[panel] = funcs[panel](args.data, rows)
            binding[panel] = signed
    result = {"results": results, "binding": binding, "model": score_receipt["model"], "usage": scope.report(), "sources": receipt.source_digests()}
    receipt.write(args.out, result)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
