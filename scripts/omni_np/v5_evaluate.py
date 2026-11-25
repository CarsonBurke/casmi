"""Read Omni physics interventions on the registered physical candidates and acquisitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.omni_np.evaluate import (
    H1,
    H1_DOMINANT_ADDUCTS,
    ID,
    NP500,
    SIMDATA,
    clean_z_read,
    frozen_panel,
    h1_groups,
    h1_panel,
    h1_read,
    np500_query_metadata,
    query_rr,
    score_path,
    spearman,
    summaries,
)
from scripts.omni_np.kin2_audit import FIRST, JOINT, SEALED
from scripts.omni_np.v5_diagnose import PANELS, V4, strict_w1_copies
from scripts.setrank import current_w1

RUNS = {
    "v4": ("omni-v4-clean", V4),
    "kin": (current_w1.READER, JOINT / "ema_2822.pt"),
    "control": ("omni-v5-control", SEALED / "v5-control/ema_5176.pt"),
    "challengers": ("omni-v5-challengers", SEALED / "v5-challengers/ema_5176.pt"),
    "intensity": ("omni-v5-intensity", SEALED / "v5-intensity/ema_3072.pt"),
    "bilateral": ("omni-a-bilateral", SEALED / "engine-a-frozen/ema_15528.pt"),
    "bright": ("omni-a-bright", SEALED / "engine-a-bright/ema_15528.pt"),
    "early": ("omni-pathways-early", SEALED / "pathways-early/ema_3072.pt"),
    "late": ("omni-pathways-late", SEALED / "pathways-late/ema_3072.pt"),
}
POSITION = ("spec_mean", "spec_min", "spec_max", "n_spec")
PATHWAY_ARMS = ("late", "early")


def attach(rows, pack, arm, inputs, *, kin_name=None):
    name, checkpoint = RUNS[arm]
    score, meta = score_path(pack, kin_name or name, checkpoint)
    inputs.extend((score, meta, checkpoint))
    exported = ("score", "ll", "r_cell", "r_list", *(() if arm in ("kin", "intensity", "bilateral", "bright") else POSITION))
    read = pl.read_parquet(score, columns=[*ID, *exported]).with_columns(
        (pl.col("r_cell") + pl.col("r_list")).alias("r"), pl.lit(True).alias("found"),
    ).rename({k: f"{arm}_{k}" for k in (*exported, "r", "found")})
    matched = rows.join(read, on=ID, how="left", validate="1:1")
    if matched[f"{arm}_found"].null_count():
        raise ValueError(f"{pack}/{name} omits a frozen physical row")
    return matched.drop(f"{arm}_found")


def check_channels(rows, arms):
    result = {}
    for arm in arms:
        if arm in PATHWAY_ARMS:
            shared = ("n_spec",)
        else:
            shared = ("r_cell", "r_list") if arm in ("intensity", "bilateral", "bright") else POSITION
        cols = [(k, pl.col(f"{arm}_{k}"), pl.col(f"v4_{k}")) for k in shared]
        checks = rows.select(
            **{f"{k}_changed": a.ne_missing(b).sum() for k, a, b in cols},
            **{f"{k}_null_mask_changed": a.is_null().ne(b.is_null()).sum() for k, a, b in cols},
            **{f"{k}_max_abs": (a.cast(pl.Float64) - b.cast(pl.Float64)).abs().max() for k, a, b in cols},
        ).row(0, named=True)
        delta = (pl.col(f"{arm}_ll") - pl.col("v4_ll")).abs()
        max_ll_delta = rows.select(delta.max()).item()
        result[arm] = {"unchanged_head_columns": checks, "max_abs_ll_difference": max_ll_delta}
    return result


def fixed_pairs(rows, queries, groups, arms):
    selectors = rows.select(*ID, "is_true", "v4_ll").filter(pl.col("v4_ll").is_finite()).sort(
        ["qid", "v4_ll", "ik14"], descending=[False, True, False])
    cols = ["qid", *(f"{a}_{t}" for a in arms for t in ("score", "ll", "r"))]
    projection = rows.select("ik14", *cols)
    truth = selectors.filter("is_true").unique("qid", keep="first", maintain_order=True).select(ID)
    rival = selectors.filter(~pl.col("is_true")).unique("qid", keep="first", maintain_order=True).select(ID)
    truth = truth.join(projection, on=ID, validate="1:1").select(cols)
    rival = rival.join(projection, on=ID, validate="1:1").select(cols)
    pairs = truth.join(rival, on="qid", suffix="_rival", validate="1:1").join(queries, on="qid", validate="1:1")
    margins = pairs.with_columns(*((pl.col(k) - pl.col(f"{k}_rival")).alias(k) for k in cols[1:]))
    finite = margins.filter(pl.all_horizontal(pl.col(cols[1:]).is_finite()))
    return {group: finite.filter(mask).select(
        pl.lit(margins.filter(mask).height).alias("v4_selected_pairs"),
        pl.len().alias("common_finite_pairs"),
        **{f"{a}_{t}_adverse": (pl.col(f"{a}_{t}") < 0).sum() for a in arms for t in ("score", "ll", "r")},
        **{f"{a}_{t}_median": pl.col(f"{a}_{t}").median() for a in arms for t in ("score", "ll", "r")},
    ).row(0, named=True) for group, mask in groups.items()}


def native_read(rows, queries, groups, arms, *, kin_channels=True):
    invariants = check_channels(rows, arms)
    roles = ("kin", "v4", *arms) if kin_channels else ("v4", *arms)
    scores = tuple(f"{a}_{c}" for a in roles for c in ("score", "ll", "r"))
    comparisons = tuple((f"{a}_score", f"{b}_score") for a, b in pairings(arms) if b in roles)
    if "early" in arms:
        comparisons += (("early_ll", "v4_ll"),)
    if arms == PATHWAY_ARMS:
        comparisons += (("early_ll", "late_ll"),)
    ranks = query_rr(queries, rows.select("qid", "mkey", "is_true", *scores), scores)
    result = {"invariants": invariants, "cells": len(rows),
              "groups": summaries(ranks, groups, scores, comparisons),
              "v4_own_ll_rivals": fixed_pairs(rows, queries, groups, roles)}
    for a in ("intensity", "bilateral"):
        if a not in arms:
            continue
        by_role = rows.with_columns(mark=pl.col(f"{a}_ll") - pl.col("v4_ll"))
        truths = by_role.filter(pl.col("is_true") & pl.col("v4_ll").is_finite()).sort(
            ["qid", "v4_ll", "ik14"], descending=[False, True, False])
        name = "v4_reconstructed_mark" if a == "intensity" else "v4_reconstructed_bilateral"
        result[name] = {
            "v4_ll_selected_truth_mark_median": truths.unique("qid", keep="first")["mark"].median(),
            "all_finite_mark_median": by_role.select(pl.col("mark").filter(pl.col("mark").is_finite()).median()).item(),
            "groups": summaries(query_rr(queries, by_role, ("mark",)), groups, ("mark",)),
        }
    return result


def pairings(arms):
    pairs = tuple((a, b) for a in arms for b in ("kin", "v4"))
    matched = (("challengers", "control"), ("early", "late"), ("bright", "bilateral"))
    return pairs + tuple((a, b) for a, b in matched if a in arms and b in arms)


def energy_strata(queries: pl.DataFrame, bags: pl.DataFrame, path: Path, inputs: list[Path]):
    """Describe reported CE values on the same physical acquisition bags as the rank read."""
    ce = np.load(path, mmap_mode="r")
    n_values, spans = [], []
    for scans in bags["spectra"]:
        raw = ce[np.asarray(scans, dtype=np.int64)].reshape(-1)
        finite = raw[np.isfinite(raw)]
        n_values.append(len(np.unique(finite)))
        spans.append(float(np.ptp(finite)) if len(finite) else None)
    strata = bags.select("qid").with_columns(ce_values=pl.Series(n_values), raw_ce_span=pl.Series(spans))
    inputs.append(path)
    return queries.join(strata, on="qid", validate="1:1"), {
        "no_reported_energy": pl.col("ce_values") == 0,
        "one_reported_value": pl.col("ce_values") == 1,
        "multiple_reported_values": pl.col("ce_values") >= 2,
        "raw_energy_span_ge20": (pl.col("raw_ce_span") >= 20).fill_null(False),
    }


def np500(data, arms, inputs):
    home = data / NP500
    frozen, roster = frozen_panel(data / SIMDATA / "np500-native")
    rows = pl.read_parquet(frozen, columns=[*ID, "mkey", "is_true"])
    queries = pl.read_parquet(roster, columns=["qid"])
    if (len(queries), len(rows)) != PANELS["np500"]:
        raise ValueError("NP500 DB roster changed")
    inputs.extend((frozen, roster))
    result, paired = {}, rows.select(*ID, "mkey")
    queries, metadata = np500_query_metadata(home, roster)
    inputs.extend(metadata)
    groups = {"all": pl.lit(True), "near_ge08": pl.col("nn_tanimoto") >= .8,
              "heavy_ge550": pl.col("mass") >= 550, "heavy_ge650": pl.col("mass") >= 650}
    if arms == PATHWAY_ARMS:
        packed_right = FIRST / "eval/np500-db/right/queries.parquet"
        queries, energy = energy_strata(queries, pl.read_parquet(packed_right), data / "bench/np-series/input-v1/input/spectra_store/ce.npy", inputs)
        groups |= energy
    for view, old in (("right", "table"), ("perm", "table_perm")):
        pack = FIRST / "eval/np500-db" / view
        books = [home / old / "queries.parquet", pack / "queries.parquet"]
        if not pl.read_parquet(books[0]).sort("qid").equals(pl.read_parquet(books[1]).sort("qid")):
            raise ValueError("NP500 acquisitions changed")
        inputs.extend(books)
        joined = attach(rows, home / old, "kin", inputs, kin_name="kin2")
        for a in ("v4", *arms):
            joined = attach(joined, pack, a, inputs)
        result[view] = native_read(joined, queries, groups, arms)
        selected = joined.select(*ID, *(pl.col(f"{a}_score").alias(f"{a}_{view}") for a in ("kin", "v4", *arms)))
        paired = paired.join(selected, on=ID, validate="1:1")
    result["right_perm_spearman"] = {a: spearman(paired, (f"{a}_right", f"{a}_perm")) for a in ("kin", "v4", *arms)}
    return result


def w1(data, arms, inputs):
    queries, rows, known, _ = current_w1.current_rows(data)
    copies, exposure = strict_w1_copies(data)
    inputs.extend([*known.values(), exposure])
    qualified = ~pl.col("qid").is_in(sorted(copies))
    masks = {"all": pl.lit(True), "copy_qualified": qualified,
             "copy_qualified_multi_scan": qualified & (pl.col("scans").list.len() >= 3)}
    masks |= {pool: pl.col("pool") == pool for pool in ("np", "pub", "e180")}
    masks |= {f"{pool}/{cell}": (pl.col("pool") == pool) & (pl.col("cls") == cell)
              for pool, cell in queries.select("pool", "cls").unique().iter_rows()}
    if arms == PATHWAY_ARMS:
        queries, energy = energy_strata(queries, queries.select("qid", spectra="scans"),
                                       data / "corpus/spectra_store/ce.npy", inputs)
        masks |= {f"copy_qualified/{k}": qualified & v for k, v in energy.items()}
    parts = []
    for source in current_w1.SOURCES:
        pack = data / "e2s/omni" / source
        part = rows.filter(pl.col("source") == source).select(*ID, "mkey")
        for a in ("kin", "v4", *arms):
            part = attach(part, pack, a, inputs)
        parts.append(part)
    full = pl.concat(parts, rechunk=True).join(queries.select("qid", "metric_key"), on="qid", validate="m:1")
    full = full.with_columns(is_true=pl.col("mkey") == pl.col("metric_key")).drop("metric_key")
    if (len(queries), len(full), queries.filter(masks["copy_qualified"]).height) != (*PANELS["w1"], 2726):
        raise ValueError("W1 differs from the frozen full and common-copy-qualified populations")
    return native_read(full, queries, masks, arms)


def h1(data, arms, inputs):
    if arms in (PATHWAY_ARMS, ("bilateral", "bright")):
        pack = FIRST / "eval/h1"
        rows, queries, files = h1_panel(data, pack)
        inputs.extend(files)
        groups = h1_groups(queries) | {
            "heavy_minor": (pl.col("query_mass") >= 550) & ~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS)}
        if arms == PATHWAY_ARMS:
            queries, energy = energy_strata(queries, pl.read_parquet(pack / "queries.parquet"),
                                           data / H1 / "tree/data/test/spectra_store/ce.npy", inputs)
            groups |= energy
        for arm in ("v4", *arms):
            rows = attach(rows, pack, arm, inputs)
        return native_read(rows, queries, groups, arms, kin_channels=False)
    result = {}
    for arm in arms:
        name, ckpt = RUNS[arm]
        base_name, base = RUNS["control" if arm == "challengers" else "v4"]
        args = argparse.Namespace(data=data, score_name=name, checkpoint=ckpt, pack=[FIRST / "eval/h1"],
                                  compare_name=base_name, compare_checkpoint=base)
        result[arm], files = h1_read(args)
        inputs.extend([ckpt, base, *files])
    return result


def z_np(data, arms, inputs):
    name, ckpt = RUNS["v4"]
    args = argparse.Namespace(data=data, pool="z_np", score_name=name, checkpoint=ckpt,
                              pack=[FIRST / "eval/z-np"])
    variants = tuple((arm, *RUNS[arm]) for arm in arms)
    comparisons = tuple((arm, "omni_np") for arm in arms)
    if "challengers" in arms:
        comparisons += (("challengers", "control"),)
    if arms == PATHWAY_ARMS:
        comparisons += (("early", "late"),)
    if "bright" in arms:
        comparisons += (("bright", "bilateral"),)
    result, files = clean_z_read(args, variants, comparisons)
    inputs.extend([ckpt, *(p for _, _, p in variants), *files])
    return {"reference_arm": "omni_np = V4", **result}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", choices=("readout", "intensity", "bilateral", "pathways", "bright"), required=True)
    ap.add_argument("--set", choices=("nph1", "w1z"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = {"readout": ("control", "challengers"), "pathways": PATHWAY_ARMS,
            "bright": ("bilateral", "bright")}.get(args.fit, (args.fit,))
    data = Path("data")
    inputs = []
    with usage.Scope() as scope:
        if args.set == "nph1":
            report = {"np500": np500(data, arms, inputs), "h1": h1(data, arms, inputs)}
        else:
            report = {"w1": w1(data, arms, inputs), "z_np": z_np(data, arms, inputs)}
        digests = {str(path): receipt.file_digest(path) for path in dict.fromkeys(inputs)}
    receipt.write(args.out, {"fit": args.fit, "read": args.set, **report, "inputs": digests, "usage": scope.report()})


if __name__ == "__main__":
    main()
