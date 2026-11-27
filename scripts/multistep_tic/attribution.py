"""Paired recovery and net discrimination from the same observed peaks."""

from __future__ import annotations

import numpy as np
import polars as pl

from scripts.iso_unified.evaluate import paired
from scripts.multistep_tic.support import CARRIER_NAMES, PROPOSED

WINDOW_LABELS = ("broad", "tight")
PARTITIONS = ("truth_only", "blocker_only", "shared")
RECIPE = "structural_union"


def _weights(scan):
    all_products = scan.intensity / scan.intensity.sum()
    retained = all_products * scan.keep
    return np.stack((retained / retained.sum(), all_products))


def compare_scan(scan, truth: dict, blocker: dict) -> list[dict]:
    wt = _weights(scan)
    t0, r0 = truth["native"], blocker["native"]
    base_union = t0 | r0
    residual = ~base_union
    options = {key: (truth[key], blocker[key]) for key in truth}
    t2, r2 = options["two_cut"]
    options["native3_minus_native2"] = t0 & ~t2, r0 & ~r2
    options["retained_only"] = t0 & ~truth["carrier_lost"], r0 & ~blocker["carrier_lost"]
    options["lost_only"] = t0 & ~truth["carrier_retained"], r0 & ~blocker["carrier_retained"]
    structural = truth[RECIPE] | blocker[RECIPE]
    isotope = truth["isotope_extended"] | blocker["isotope_extended"]
    bare = truth["bare_carrier"] | blocker["bare_carrier"]
    formula = truth["formula_box"] | blocker["formula_box"]
    unique_contributors = np.sum([truth[name] | blocker[name] for name in PROPOSED], axis=0) == 1
    separate = {
        "structural": structural & residual,
        "isotope_companion": ~structural & isotope & residual,
        "free_carrier": ~(structural | isotope) & bare & residual,
        "valid_subformula": ~(structural | isotope | bare) & formula & residual,
        "no_mono_subformula": ~(structural | isotope | bare | formula) & residual,
    }
    if not np.array_equal(np.sum(list(separate.values()), axis=0), residual):
        raise ValueError("residual partition is not exhaustive")
    for name, mask in separate.items():
        options["partition_" + name] = mask, mask
    options["native"] = t0, r0

    output = []
    for window, name in enumerate(WINDOW_LABELS):
        initial = residual[window]
        for operator, (tm, rm) in options.items():
            t, r = tm[window], rm[window]
            truth_only, rival_only, shared = t & ~r, r & ~t, t & r
            recovered = initial & (t | r)
            marg_t = t & ~t0[window]
            marg_r = r & ~r0[window]
            retention = wt[0]
            unr = [[initial @ a, recovered @ a] for a in wt]
            output.append({
                "scan": scan.index, "operator": operator, "window": name,
                "carrier": CARRIER_NAMES.get(scan.ion.name, "other"),
                "base_leftover": float(unr[0][0]), "recovered": float(unr[0][1]),
                "raw_base_leftover": float(unr[1][0]), "raw_recovered": float(unr[1][1]),
                "truth_only": float((initial & truth_only) @ retention),
                "blocker_only": float((initial & rival_only) @ retention),
                "shared": float((initial & shared) @ retention),
                "raw_truth_only": float((initial & truth_only) @ wt[1]),
                "raw_blocker_only": float((initial & rival_only) @ wt[1]),
                "raw_shared": float((initial & shared) @ wt[1]),
                "unconditional_truth": float(t @ retention),
                "unconditional_blocker": float(r @ retention),
                "delta_net": float(marg_t @ retention - marg_r @ retention),
                "one_proposal_only": float((recovered & unique_contributors[window]) @ retention)
                if operator in (*PROPOSED, RECIPE) else None,
                "near_precursor": scan.near_precursor_tic, "above_precursor": scan.above_precursor_tic,
            })
    return output


FRACTIONS = (
    "base_leftover", "recovered", "raw_base_leftover", "raw_recovered",
    *PARTITIONS, *(f"raw_{part}" for part in PARTITIONS),
    "unconditional_truth", "unconditional_blocker", "delta_net", "one_proposal_only",
    "near_precursor", "above_precursor",
)
CASE_FIELDS = ["qid", "family", "shared_miss_5", "same_formula", "heavy", "truth_origin", "blocker_origin"]


def reduce_scans(scans: pl.DataFrame, stratify_carrier: bool = False) -> pl.DataFrame:
    fields = [*CASE_FIELDS, "operator", "window"]
    if stratify_carrier:
        fields.append("carrier")
    return (scans.group_by(fields).agg(pl.len().alias("n_scans"), *(pl.col(c).mean() for c in FRACTIONS))
            .with_columns(residual_net=pl.col("truth_only") - pl.col("blocker_only"))
            .sort("qid", "operator", "window"))


def summarize(pairs: pl.DataFrame, carrier_pairs: pl.DataFrame) -> dict:
    same = pl.col("same_formula")
    severe = pl.col("shared_miss_5")
    heavy = pl.col("heavy")
    groups = {
        "severe": pairs.filter(severe),
        "severe_same": pairs.filter(severe & same),
        "control_same": pairs.filter(~severe & same),
        "heavy_severe_same": pairs.filter(severe & same & heavy),
        "heavy_control_same": pairs.filter(~severe & same & heavy),
        "fallback_severe_same": pairs.filter(severe & same & (
            (pl.col("truth_origin") != "native") | (pl.col("blocker_origin") != "native")
        )),
    }
    for c in CARRIER_NAMES.values():
        carrier = carrier_pairs.filter((pl.col("carrier") == c) & same)
        if carrier.height:
            groups[f"carrier_{c}_severe_same"] = carrier.filter(severe)
            groups[f"carrier_{c}_control_same"] = carrier.filter(~severe)
    result = {}
    for key, subset in groups.items():
        table = {}
        for (op, window), group in subset.partition_by("operator", "window", as_dict=True).items():
            mean = group.select(*[pl.col(c).mean() for c in (*FRACTIONS, "residual_net")]).row(0, named=True)
            family = group["family"].to_numpy()
            table.setdefault(window, {})[op] = mean | {
                "queries": group.height, "physical_scans": int(group["n_scans"].sum()),
                "fraction_of_residue": mean["recovered"] / mean["base_leftover"] if mean["base_leftover"] else 0.,
                "residual_net_ci": paired(group["residual_net"].to_numpy(), family)["ci95"],
                "delta_net_ci": paired(group["delta_net"].to_numpy(), family)["ci95"],
            }
        if table:
            result[key] = table
    return result
