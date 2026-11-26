"""Read the fixed generative PathIon endpoint on the signed held lanes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.path_ion_fit import report as fixed

H1 = "h1-k128"
NP500 = "np500-k128"
H1_STAGE2 = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
V2 = Path("tmp/path_ion_v2_20261126/report")
V2_RECEIPT = "e7e529d8a4533a12b00a8c57969b7c1a6086ea654748a40e4e459b42b8e306ad"
BAG_ID = ("bag_id", "qid")
QUERY_ID = ("panel", *BAG_ID)
H1_CELLS = {
    "all": pl.lit(True),
    "heavy": pl.col("mass") >= 550,
    "sodium": pl.col("adducts").list.contains("[M+Na]+"),
    "chloride": pl.col("adducts").list.contains("[M+Cl]-"),
}
H1_COUNTS = {"all": (154, 126), "heavy": (49, 40), "sodium": (21, 17), "chloride": (10, 9)}
FWD_ARMS = ("fwd_ll", "fwd_readout")


def bind_fit(run: Path, score_spec: Path, inputs: Inputs) -> dict:
    scores = read(inputs.bind(score_spec))
    finish = read(inputs.bind(run / "result.json", scores["fit_result"]))
    inputs.bind(run / "ema_fixed.pt", scores["checkpoint"])
    if (
        finish["recipe"] != "v3" or finish["initializer"] is not None
        or finish["checkpoint"] != scores["checkpoint"] or finish["guard"] != scores["guard"]
    ):
        raise ValueError("held scores are not bound to the fresh generative endpoint")
    if set(scores["panels"]) != {*fixed.PANELS, fixed.RIGHT_K64, fixed.PERM}:
        raise ValueError("held scores must include all three issued slates and true/perm K64")
    return {name: finish[name] for name in (
        "recipe", "step", "guard", "distinct_scans", "epoch_draws", "epoch_tape",
    )}


def archive_h1(data: Path, queries: pl.DataFrame, inputs: Inputs) -> dict:
    root = data / fixed.UNIFIED / "eval" / H1
    release = read(inputs.bind(root / "eval.json"))
    if release["format"] != 1 or release["panel"] != "h1" or release["nomination"]["limit"] != 128:
        raise ValueError("expected the independent H1 K128 issued slate")
    output = release["outputs"]
    bags = pl.read_parquet(inputs.bind(root / "bags.parquet", output["bags.parquet"])).filter(variant="primary")
    rows = pl.read_parquet(
        inputs.bind(root / "lists_s3.parquet", output["lists_s3.parquet"]),
        columns=[*fixed.SLATE, "ok", "is_true"],
    ).join(bags.select(*BAG_ID, "truth_key"), on=BAG_ID, how="inner", validate="m:1")
    if not rows["is_true"].equals(rows["key"] == rows["truth_key"], check_names=False):
        raise ValueError("H1 archived labels disagree with the signed truth metric key")
    legacy = pl.read_parquet(
        inputs.bind(data / H1_STAGE2, release["inputs"]["stage2"]),
        columns=["qid", "ik14", "formula", *FWD_ARMS],
    )
    rows = rows.join(
        legacy.rename({"formula": "archive_formula"}),
        on=["qid", "ik14"], how="left", validate="1:1",
    )
    if rows.height != 19_703 or not rows["archive_formula"].equals(rows["formula"], check_names=False):
        raise ValueError("H1 archive lacks the exact K128 drawing/formula coverage")
    for arm in FWD_ARMS:
        if not rows[arm].is_finite().fill_null(False).equals(rows["ok"], check_names=False):
            raise ValueError(f"H1 archive {arm} scored a different set of eligible drawings")

    per = expected_rr(bags, rows, FWD_ARMS)
    current = queries.filter(panel=H1, variant="primary")
    fixed.exact_identity(
        per, current, (*BAG_ID, "truth_key", "family", "spectra", "bag_has_truth"), "H1 issued acquisitions",
    )
    per = per.join(current.select(*BAG_ID, "pathion", "e2e_v9"), on=BAG_ID, validate="1:1")
    result = {}
    for cell, condition in H1_CELLS.items():
        subset = per.filter(condition)
        reachable = int(subset["bag_has_truth"].sum())
        if (subset.height, reachable) != H1_COUNTS[cell]:
            raise ValueError(f"H1 archived {cell} denominator or reach changed")
        result[cell] = {
            **fixed.summarize_ranks(
                subset, (*FWD_ARMS, "pathion", "e2e_v9"),
                (("pathion", "fwd_ll"), ("pathion", "fwd_readout"), ("pathion", "e2e_v9")),
            ),
            "truth_reachable": reachable,
        }
    return result


def compare_v2(data: Path, queries: pl.DataFrame, out: Path, inputs: Inputs) -> dict:
    old = data / V2
    spec = read(inputs.bind(old / "report.json", V2_RECEIPT))
    outputs = spec["outputs"]
    scopes = {
        "w1_disjoint_1713": (pl.col("panel") == "w1") & pl.col("guarded") & ~pl.col("any_candidate_identity_donor"),
        "np500_k128": (pl.col("panel") == NP500) & (pl.col("variant") == "primary"),
    }
    h1_primary = (pl.col("panel") == H1) & (pl.col("variant") == "primary")
    scopes.update({f"h1_{cell}": h1_primary & condition for cell, condition in H1_CELLS.items()})
    query_cols = (*QUERY_ID, "truth_key", "spectra", "family", "bag_has_truth", "variant")
    scope_cols = ("mass", "adducts", "guarded", "any_candidate_identity_donor")
    rank_arms = ("pathion", "pathion_ll", "held_family_fusion", "fixed_e2e_v9_plus_pathion")
    prior = pl.read_parquet(inputs.bind(old / "query_rr.parquet", outputs["query_rr.parquet"]),
                            columns=[*query_cols, *scope_cols, *rank_arms])
    result = {}
    for name, condition in scopes.items():
        current = queries.filter(condition)
        v2 = prior.filter(condition)
        fixed.exact_identity(current, v2, query_cols, f"v2/v3 {name} issued acquisitions")
        fusion = "held_family_fusion" if name == "w1_disjoint_1713" else "fixed_e2e_v9_plus_pathion"
        arms = ("pathion", "pathion_ll", fusion)
        prior_arms = {arm: f"v2_{arm}" for arm in arms}
        matched = current.join(v2.select(*QUERY_ID, *arms).rename(prior_arms), on=QUERY_ID, validate="1:1")
        result[name] = fixed.summarize_ranks(
            matched, (*arms, *prior_arms.values()), tuple(prior_arms.items()),
        )

    pair_id = (*QUERY_ID, "truth_ik14", "rival_ik14", "truth_row", "rival_row")
    pair_cols = (*pair_id, "family_component", "fwd_pair_clean", "pathion", "pathion_ll")
    baseline = pl.read_parquet(inputs.bind(old / "pair_margins.parquet", outputs["pair_margins.parquet"]),
                               columns=pair_cols).rename({"pathion": "v2_pathion", "pathion_ll": "v2_pathion_ll"})
    current = pl.read_parquet(out / "pair_margins.parquet", columns=pair_cols)
    clean = (pl.col("panel") == "w1") & pl.col("fwd_pair_clean")
    keys = (*pair_id, "family_component")
    baseline, current = baseline.filter(clean), current.filter(clean)
    fixed.exact_identity(baseline, current, keys, "v2/v3 W1 clean fixed pairs")
    matched = current.join(baseline.select(*keys, "v2_pathion", "v2_pathion_ll"), on=keys, validate="1:1")
    wins = {}
    for arm in ("pathion", "v2_pathion", "v2_pathion_ll"):
        margins = matched[arm].to_numpy()
        wins[arm] = (margins > 1e-12) + .5 * (np.abs(margins) <= 1e-12)
    result["w1_1548_clean_pairs"] = {
        "pairs": matched.height,
        "win_rate": {name: float(values.mean()) for name, values in wins.items()},
        "pathion-v2_pathion": paired(wins["pathion"] - wins["v2_pathion"],
                                     matched["family_component"].to_numpy()),
        "pathion-v2_pathion_ll": paired(wins["pathion"] - wins["v2_pathion_ll"],
                                        matched["family_component"].to_numpy()),
    }
    return result


def gates(result: dict) -> dict:
    pairs = result["pairs"]
    heavy = result["h1_archived_forward"]["heavy"]["mrr_at_25"]
    np500 = result[NP500]
    primary = np500["primary"]["mrr_at_25"]
    return {
        "w1_matches_or_beats_archived_fwd_pairs": pairs["w1_1548_clean"]["pass"],
        "w1_positive_held_family_fusion_vs_full_2q": result["w1"]["disjoint_positive_lift"],
        "h1_heavy_beats_matched_archival_forward": heavy["pathion"] > max(heavy["fwd_ll"], heavy["fwd_readout"]),
        "h1_heavy_beats_e2e_v9": heavy["pathion"] > heavy["e2e_v9"],
        "h1_heavy_reaches_requested_reference": heavy["pathion"] >= .167,
        "h1_sodium_pairs_beat_omni_and_e2e_v9": pairs["h1_sodium"]["beats_omni_and_v9"],
        "h1_chloride_pairs_reach_45pct": pairs["h1_chloride"]["pass_45pct"],
        "np500_standalone_reaches_0.64": primary["pathion"] >= .64,
        "np500_fixed_fusion_reaches_0.64": primary["fixed_e2e_v9_plus_pathion"] >= .64,
        "np500_positive_fixed_fusion_lift": np500["positive_fixed_fusion_lift"],
        "np500_permutation_le_0.10": result[fixed.PERM]["gate_pass"],
    }


def run(
    data: Path, fit_dir: Path, scores: Path, score_spec: Path, eval_inputs: tuple[Path, ...], out: Path,
) -> dict:
    if not eval_inputs:
        raise ValueError("the report requires every staged evaluation input")
    inputs = Inputs()
    fit = bind_fit(fit_dir, score_spec, inputs)
    result = fixed.run(data, scores, out, score_spec, eval_inputs)
    queries = pl.read_parquet(out / "query_rr.parquet")
    result["fit"] = fit
    result["h1_archived_forward"] = archive_h1(data, queries, inputs)
    result["v2_matched_comparison"] = compare_v2(data, queries, out, inputs)
    result["gates"] = gates(result)
    result["bindings"]["inputs"].update(inputs.digests)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-receipt", type=Path, required=True)
    parser.add_argument("--eval-inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.data, args.run, args.scores, args.score_receipt, tuple(args.eval_inputs), args.out)
        result["usage"] = scope.report()
    report_path = args.out / "report.json"
    receipt.write(report_path, result)
    print(json.dumps({
        "report": str(report_path),
        "w1_clean_pair_win": result["pairs"]["w1_1548_clean"]["win_rate"]["pathion"],
        "w1_disjoint_mrr": result["w1"]["disjoint_1713"]["mrr_at_25"],
        "h1_heavy_mrr": result["h1_archived_forward"]["heavy"]["mrr_at_25"],
        "np500_k128_mrr": result[NP500]["primary"]["mrr_at_25"],
        "np500_perm_mrr": result[fixed.PERM]["mrr_at_25"],
        "gates": result["gates"],
    }, indent=2))


if __name__ == "__main__":
    main()
