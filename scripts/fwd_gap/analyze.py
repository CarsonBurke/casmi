"""Exact signed pair strata and algebraic likelihood counterfactuals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.forward_v3.report import H1, LL, NP500, PAIR_ID, Inputs, read
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit import report as fixed
from scripts.path_ion_full.report import H1_CELLS

LEGACY = "fwd_native_ll"
V31 = Path("tmp/forward_v31_20261126")
PATHION = Path("tmp/path_ion_full_20261126/report")
AUDIT = Path("tmp/frag_physics_20261126")
CHECKPOINT = "7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca"
EXPECTED = {"W1_both_cleared": 1548, "W1_legacy_not_cleared": 541, "NP500_legacy_exposed": 475,
            "H1_enriched_pairs": 58}


def open_pairs(data, inputs):
    run = data / V31
    report = read(inputs.bind(run / "peak-mono-report/report.json"))
    if report["fit"]["checkpoint"]["sha256"] != CHECKPOINT:
        raise ValueError("matched archive is not the registered v3.1 native checkpoint")
    base = pl.read_parquet(inputs.bind(run / "peak-mono-report/pair_margins.parquet",
                                       report["outputs"]["pair_margins.parquet"]))
    legacy = read(inputs.bind(data / PATHION / "report.json"))
    pairs = pl.read_parquet(inputs.bind(data / PATHION / "pair_margins.parquet",
                                        legacy["outputs"]["pair_margins.parquet"]))
    raw = read(inputs.bind(data / AUDIT / "roster.json"))
    authority = pl.read_parquet(inputs.bind(data / AUDIT / "pairs.parquet", raw["pairs"]))
    identity = (*PAIR_ID, "spectra", "pool", "family_component", "fwd_query_exposure", "fwd_truth_exposure",
                "fwd_rival_exposure", "fwd_pair_clean")
    keys = list(PAIR_ID)
    def require_same_rows(left, right, label):
        right = right.cast({key: left.schema[key] for key in identity})
        fixed.exact_identity(left, right, keys, label)
        if not left.select(identity).sort(keys).equals(right.select(identity).sort(keys)):
            raise ValueError(f"{label}: signed pair metadata changed")

    require_same_rows(authority, pairs, "signed legacy pair roster")
    pairs = pairs.cast({k: base.schema[k] for k in identity})
    reference = pairs.filter((pl.col("panel") != "w1") | pl.col("fwd_pair_clean"))
    require_same_rows(base, reference, "v3.1 and v2 clipped pair scope")
    cols = [*keys, LEGACY, "fwd_equal_occupied", "omni_equal_occupied"]
    base = base.join(reference.select(cols).rename({LEGACY: "legacy_again"}), on=keys, validate="1:1")
    if not base[LEGACY].equals(base["legacy_again"], check_names=False):
        raise ValueError("legacy score in v3.1 pair report differs from signed source")
    base = base.drop("legacy_again").with_columns(
        pl.col("panel").replace_strict({"w1": "W1_both_cleared", NP500: "NP500_legacy_exposed", H1: "H1_enriched_pairs"})
        .alias("scope"))
    score_dir = run / "peak-mono-scores"
    score = read(inputs.bind(score_dir / "scores.json"))
    native = read(inputs.bind(score_dir / "w1.json", score["panels"]["w1"]))
    if (native["binding"]["checkpoint"] != report["fit"]["checkpoint"]
            or native["binding"]["matching_law"] != "monoisotopic"):
        raise ValueError("unexpected layout for legacy noncleared projected controls")
    cells = pl.read_parquet(inputs.bind(score_dir / "w1.parquet", native["output"]))
    extra = pairs.filter((pl.col("panel") == "w1") & ~pl.col("fwd_pair_clean"))
    for side in ("truth", "rival"):
        matched = extra.select(fixed.endpoint_columns(side)).join(
            cells.select(*fixed.PHYSICAL, LL), on=fixed.PHYSICAL, how="left", validate="1:1", maintain_order="left")
        if not matched[LL].is_finite().fill_null(False).all():
            raise ValueError(f"missing {side} score in the archived full W1 stage")
        extra = extra.with_columns(matched[LL].alias(f"{side}_{LL}"))
    extra = extra.with_columns(scope=pl.lit("W1_legacy_not_cleared"),
                               **{LL: pl.col(f"truth_{LL}") - pl.col(f"rival_{LL}")})
    frame = pl.concat((base, extra.select(*[x for x in base.columns if x in extra.columns])), how="diagonal_relaxed")
    if dict(frame.group_by("scope").len().iter_rows()) != EXPECTED:
        raise ValueError("held pair populations changed")
    np500, h1 = report[NP500]["primary"], report[H1]
    transfer = {H1: {cell: {arm: h1[cell]["mrr_at_25"][arm] for arm in (LL, "fwd_ll", "e2e_v7", "stage2_score")}
                     for cell in ("all", "heavy", "sodium", "chloride")},
                NP500: np500["mrr_at_25"], "w1_disjoint_1713": report["w1"]["disjoint_1713"]["mrr_at_25"]}
    ranks = pl.read_parquet(inputs.bind(run / "peak-mono-report/query_rr.parquet",
                                       report["outputs"]["query_rr.parquet"])).filter(panel=H1)
    tagged = ranks.join(base.filter(panel=H1).select("bag_id").with_columns(probed=pl.lit(True)),
                        on="bag_id", how="left", validate="1:1")
    for cell, condition in H1_CELLS.items():
        cuts = {"all": tagged.filter(condition), "fixed_pairs": tagged.filter(condition & pl.col("probed").fill_null(False)),
                "other_bags": tagged.filter(condition & ~pl.col("probed").fill_null(False))}
        for label, cut in cuts.items():
            if not len(cut):
                continue
            delta = (cut[LL] - cut["fwd_ll"]).to_numpy()
            transfer[H1][cell][label] = {"n": len(cut), "rr_delta_sum": float(delta.sum()),
                                         "improved": int((delta > 0).sum()), "regressed": int((delta < 0).sum()),
                                         "top1_v3": int((cut[LL] == 1).sum()), "top1_legacy": int((cut["fwd_ll"] == 1).sum())}
    return frame, transfer


def wins(values):
    return (values > 1e-12) + .5 * (np.abs(values) <= 1e-12)


def contrast(frame, a=LEGACY, b=LL):
    finite = frame.filter(pl.col(a).is_finite() & pl.col(b).is_finite())
    if not len(finite):
        return {"n": 0}
    x, y = wins(finite[a].to_numpy()), wins(finite[b].to_numpy())
    diff = x - y
    return {"n": len(finite), "a_rate": float(x.mean()), "b_rate": float(y.mean()),
            "delta": paired(diff, finite["family_component"].to_numpy()),
            "a_only": int(np.sum(diff > 0)), "b_only": int(np.sum(diff < 0)),
            "net_wins": float(diff.sum())}


def base_features(frame):
    return frame.with_columns(
        mass_band=pl.when(pl.col("mass") < 350).then(pl.lit("<350"))
        .when(pl.col("mass") < 550).then(pl.lit("350–549")).otherwise(pl.lit("550+")),
        scan_count=pl.when(pl.col("n_scans") == 1).then(pl.lit("single")).otherwise(pl.lit("multi")),
        fallback=pl.when((pl.col("truth_frag_status") != 0) | (pl.col("rival_frag_status") != 0))
        .then(pl.lit("either_fallback")).otherwise(pl.lit("both_full")),
        both_readers_equal_support=(pl.col("fwd_equal_occupied") & pl.col("omni_equal_occupied")),
    )


def cut_bins(frame):
    names = [name for name in ("truth_deep_tic", "rival_deep_tic", "truth_threecut_tic", "rival_threecut_tic",
                               "truth_nested_deep_tic", "rival_nested_deep_tic") if name in frame]
    return frame.with_columns(
        pl.when(pl.col(name).is_null()).then(None).when(pl.col(name) == 0).then(pl.lit("none"))
        .when(pl.col(name) < .05).then(pl.lit("0–5%")).otherwise(pl.lit("5%+")).alias(f"{name}_band")
        for name in names
    )


def intensity_bins(frame):
    primary = frame.filter(scope="W1_both_cleared")
    cuts = {}
    for name in ("peak_dynamic_log10", "peak_floor_log10", "peak_top3_product_tic", "peak_common4_tic"):
        if name not in primary or not primary[name].drop_nulls().len():
            continue
        lo, hi = (primary[name].quantile(q) for q in (.25, .75))
        frame = frame.with_columns(pl.when(pl.col(name).is_null()).then(None)
                                   .when(pl.col(name) <= lo).then(pl.lit("lower_quartile"))
                                   .when(pl.col(name) > hi).then(pl.lit("upper_quartile"))
                                   .otherwise(pl.lit("middle_half")).alias(f"{name}_band"))
        cuts[name] = [lo, hi]
    return frame, cuts


def mechanisms(frame):
    contrasts = (("fwd_v2_replayed_margin", LEGACY), ("v31_replayed_margin", LL),
                 ("fwd_v2_symgate_margin", "fwd_v2_replayed_margin"),
                 ("fwd_v2_v31gate_margin", "fwd_v2_replayed_margin"),
                 ("v31_fwd_v2gate_margin", "v31_replayed_margin"),
                 ("fwd_v2_v31gate_margin", "v31_replayed_margin"),
                 ("fwd_v2_common4_margin", "v31_common4_margin"),
                 ("fwd_v2_common4_conditional_margin", "v31_common4_conditional_margin"),
                 ("fwd_v2_gate25_margin", "v31_gate25_margin"),
                 ("fwd_v2_gate80_margin", "v31_gate80_margin"))
    output = {}
    for (scope,), panel in frame.partition_by("scope", as_dict=True).items():
        cross = panel.filter(pl.col("peak_cross_scans") == pl.col("n_scans"))
        result = {"complete_cross_pairs": len(cross), "complete_v2_pairs": int((panel["peak_v2_scans"] == panel["n_scans"]).sum())}
        for a, b in contrasts:
            if a not in panel or b not in panel:
                continue
            evidence = panel if a.startswith("fwd_v2") and b in (LEGACY, "fwd_v2_replayed_margin") and a != "fwd_v2_v31gate_margin" else cross
            result[f"{a} vs {b}"] = contrast(evidence, a, b)
        parts = [x for x in cross.columns if x.startswith(("fwd_v2_", "v31_")) and x.endswith("_margin")]
        for name, cut in (("all_complete", cross), ("only_legacy_wins", cross.filter(
            (pl.col(LEGACY) > 1e-12) & (pl.col(LL) < -1e-12),
        )), ("only_v31_wins", cross.filter((pl.col(LEGACY) < -1e-12) & (pl.col(LL) > 1e-12)))):
            result[name] = {"n": len(cut), "mean_margins": {x: cut[x].mean() for x in parts}}
        output[scope] = result
    return output


def grouped(frame, columns):
    return {"/".join(map(str, key)): contrast(cell)
            for key, cell in frame.partition_by(columns, as_dict=True).items()}


def summarize(frame):
    categories = ("pool", "legacy_exposure_cell", "guarded_exposure_cell", "mass_band", "adduct_class", "fallback",
                  "ce_state", "scan_count", "fwd_equal_occupied", "both_readers_equal_support", "is_sodium",
                  "is_chloride", "is_minor_adduct", "truth_max_cut", "rival_max_cut")
    categories += tuple(x for x in frame.columns if x.endswith("_band") and x != "mass_band")
    strata = {}
    for (name,), panel in frame.partition_by("scope", as_dict=True).items():
        details = {col: grouped(panel, [col]) for col in categories if col in panel}
        if name == "W1_both_cleared":
            for col in ("mass_band", "ce_state", "truth_nested_deep_tic_band"):
                if col in panel:
                    details[f"pool × {col}"] = grouped(panel, ["pool", col])
        if name != "W1_legacy_not_cleared":
            clean = panel.filter(pl.col("both_endpoint_clean"))
            details["v31_endpoint_cleared"] = contrast(clean)
        strata[name] = {"overall": contrast(panel), "strata": details}
    return strata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    from scripts.fwd_gap import complexity, exposure, intensity

    inputs = Inputs()
    with usage.Scope() as scope:
        frame, slate = open_pairs(args.data, inputs)
        frame = base_features(exposure.add(frame, args.data, inputs=inputs))
        frame = cut_bins(complexity.add(frame, args.data, inputs=inputs))
        frame = intensity.add(frame, args.data, inputs=inputs)
        frame, quantiles = intensity_bins(frame)
        strata = summarize(frame)
        controls = mechanisms(frame)
        args.out.mkdir(parents=True, exist_ok=False)
        frame.write_parquet(args.out / "pairs.parquet")
    result = {"strata": strata, "slate": slate, "mechanisms": controls, "intensity_cutoffs": quantiles,
              "inputs": inputs.digests, "usage": scope.report(),
              "outputs": {"pairs.parquet": receipt.file_digest(args.out / "pairs.parquet")}}
    receipt.write(args.out / "report.json", result)
    print(json.dumps({scope: value["overall"] for scope, value in strata.items()}), flush=True)


if __name__ == "__main__":
    main()
