"""Reduce frozen full-spectrum readouts on the native Forward-v3.1 held slates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.forward_v3 import report as native
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import expected_rr, paired, signed_compact
from scripts.path_ion_fit import report as fixed
from scripts.w1_autopsy.inputs import load as load_w1_archive

LL, H1, NP500 = native.LL, native.H1, native.NP500
RIGHT, PERM = native.RIGHT, native.PERM
SLOT, SLATE, PHYSICAL = native.SLOT, native.SLATE, native.PHYSICAL
V7, V7_RAG = native.V7, native.V7_RAG
REFERENCE_CHECKPOINT = "7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca"
FEATURE_DOSE = .5
FUSION_DOSE = .5
LL_ATOL, LL_RTOL = 1e-4, 1e-5


def ll_plus(feature: str) -> str:
    return f"ll_plus_{feature}"


def fusion(base: str, name: str) -> str:
    return f"{base}_plus_{name}_fixed"


def with_combined(frame: pl.DataFrame, features: tuple[str, ...]) -> pl.DataFrame:
    baseline = pl.col(LL)
    native_scale = fixed.zscore(LL)
    return frame.with_columns(
        pl.when(~baseline.is_finite().fill_null(False)).then(None)
        .when(pl.col(feature).drop_nulls().n_unique().over("bag_id") <= 1).then(baseline)
        .otherwise(native_scale + FEATURE_DOSE * fixed.zscore(feature)).alias(ll_plus(feature))
        for feature in features
    )


def verify_scores(scores: Path, reference: Path, data: dict, original: dict, features: tuple[str, ...],
                  inputs: Inputs) -> dict:
    """Bind the archived checkpoint and require the unchanged forward branch to replay."""
    for folder in (scores, reference):
        binding = read(inputs.bind(folder / "scores.json"))["binding"]
        if binding["checkpoint"]["sha256"] != REFERENCE_CHECKPOINT or binding["matching_law"] != "monoisotopic":
            raise ValueError(f"{folder}: expected native peak Forward-v3.1 with monoisotopic matching")
    parity = {}
    for panel in data:
        left = data[panel]
        right = original[panel]
        fixed.exact_identity(left, right, PHYSICAL, f"{panel} native comparator drawing identity")
        a = read(inputs.bind(scores / f"{panel}.json"))
        b = read(inputs.bind(reference / f"{panel}.json"))
        if (a["binding"]["peaks"] != b["binding"]["peaks"]
                or a["binding"]["stage"] != b["binding"]["stage"]
                or a["matching"] != b["matching"]):
            raise ValueError(f"{panel}: native LL control changed peak sidecar or geometry")
        for name in features:
            if (name not in left or not left.schema[name].is_float()
                    or not left[name].is_finite().fill_null(False).all()):
                raise ValueError(f"{panel}: missing or nonfinite full-spectrum arm {name}")
        paired_rows = left.select(*PHYSICAL, LL, "scan_count").join(
            right.select(*PHYSICAL, LL, "scan_count"), on=PHYSICAL, validate="1:1", suffix="_archive",
        )
        if not paired_rows["scan_count"].equals(paired_rows["scan_count_archive"], check_names=False):
            raise ValueError(f"{panel}: native LL control changed per-candidate scan counts")
        got, expected = (paired_rows[name].to_numpy() for name in (LL, f"{LL}_archive"))
        max_delta = float(np.max(np.abs(got - expected)))
        if not np.allclose(got, expected, atol=LL_ATOL, rtol=LL_RTOL):
            raise ValueError(f"{panel}: Forward LL control differs from archived score (max abs {max_delta})")
        if max_delta > 0:
            data[panel] = left.drop(LL).join(right.select(*PHYSICAL, LL), on=PHYSICAL, validate="1:1",
                                             maintain_order="left")
        parity[panel] = {"rows": left.height, "max_absolute_ll_difference": max_delta}
    return parity


def k64_read(data: Path, panel: str, scores: pl.DataFrame, keyed: pl.DataFrame, arms: tuple[str, ...],
             inputs: Inputs) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """Project every arm onto the same signed nominees and frozen below-nominee tail."""
    folder = data / fixed.NP / panel.removeprefix("np500-")
    score_digest, table_digest, query_digest = fixed.K64_DIGESTS[panel]
    archived = inputs.bind(data / fixed.ISO / f"{panel}-k64.parquet", score_digest)
    table = inputs.bind(folder / "table.parquet", table_digest)
    queries = inputs.bind(folder / "queries.parquet", query_digest)
    rows = pl.read_parquet(table).filter(pool="db").with_columns(bag_id=pl.col("qid"))
    compare = pl.read_parquet(archived).with_columns(bag_id=pl.col("qid"))
    fixed.exact_identity(rows, compare, SLOT, f"{panel} K64 DB membership")
    canonical = ("qid", "ik14", "is_true")
    fixed.exact_identity(rows, keyed, canonical, f"{panel} exact key and truth projection")
    rows = rows.join(keyed, on=canonical, validate="1:1").join(
        compare.select(*SLOT, "scored_by_iso", pl.col("score").alias("e2e_v9")), on=SLOT, validate="1:1",
    )
    score = scores.select(*[pl.col(c).cast(rows.schema[c], strict=True) for c in PHYSICAL], *arms)
    nominated = rows.filter("scored_by_iso")
    fixed.exact_identity(nominated, score, PHYSICAL, f"{panel} nominated physical rows")
    bags = pl.read_parquet(queries).with_columns(bag_id=pl.col("qid"))
    if nominated.height != 24787 or bags.height != 500 or nominated["bag_id"].n_unique() != bags.height:
        raise ValueError(f"{panel} K64 nominees or queries changed")
    rows = rows.join(score, on=PHYSICAL, how="left", validate="1:1")
    tail_max = pl.when(~pl.col("scored_by_iso")).then(pl.col("e2e_v9")).max().over("bag_id")
    tails = tuple(f"{name}_with_frozen_tail" for name in arms)
    rows = rows.with_columns(pl.col(name).fill_null(
        pl.col(name).min().over("bag_id") - 10. + pl.col("e2e_v9") - tail_max,
    ).alias(tail) for name, tail in zip(arms, tails, strict=True))
    rank_arms = (*arms, *tails, "e2e_v9")
    rr = expected_rr(bags, rows, rank_arms)
    return {"queries": bags.height, "nominated_drawings": nominated.height,
            "mrr_at_25": {name: rr[name].mean() for name in rank_arms}}, rr, score


def perm_read(data: Path, frames: dict, arms: tuple[str, ...], inputs: Inputs) -> tuple[dict, list[pl.DataFrame]]:
    _, key_path = signed_compact(data, "np500-native")
    keyed = pl.read_parquet(inputs.bind(key_path), columns=["qid", "ik14", "mkey", "is_true"]).rename({"mkey": "key"})
    reads, rr, nominated = {}, [], {}
    for name in (RIGHT, PERM):
        reads[name], query, nominated[name] = k64_read(data, name, frames[name], keyed, arms, inputs)
        rr.append(query.with_columns(panel=pl.lit(name)))
    correlation, gates = {}, {}
    perm = reads[PERM]["mrr_at_25"]
    for name in arms:
        rank = [nominated[panel].select("qid", "ik14", pl.col(name).alias(LL)) for panel in (RIGHT, PERM)]
        rho = native.within_query_spearman(*rank)
        correlation[name] = rho
        gates[name] = {"perm_mrr_le_0.100": max(perm[name], perm[f"{name}_with_frozen_tail"]) <= .100,
                       "median_spearman_le_0.25": rho["median_rho"] is not None and rho["median_rho"] <= .25}
    return reads | {"right_vs_perm": correlation, "gates": gates}, rr


def add_fusions(rows: pl.DataFrame, bases: tuple[str, ...], arms: tuple[str, ...]) -> pl.DataFrame:
    sources = (*bases, *arms)
    z_names = {name: f"_z_{name}" for name in sources}
    scaled = rows.with_columns(fixed.zscore(name).alias(z_names[name]) for name in sources)
    return scaled.with_columns(
        pl.when(pl.col("ok")).then(pl.col(z_names[base]) + FUSION_DOSE * pl.col(z_names[name]))
        .alias(fusion(base, name)) for base in bases for name in arms
    ).drop(z_names.values())


def rank_panel(data: Path, panel: str, bags: pl.DataFrame, rows: pl.DataFrame, stage: dict,
               arms: tuple[str, ...], inputs: Inputs) -> tuple[dict, pl.DataFrame]:
    if panel == "w1":
        archive = load_w1_archive(data)
        for path in archive.sources.values():
            inputs.bind(path)
        identity = ("bag_id", "qid", "truth_key", "family", "fold_family")
        fixed.exact_identity(bags, archive.queries, identity, "W1 held family folds")
        bags = bags.join(archive.queries.select("bag_id", "guarded", "any_candidate_identity_donor"),
                         on="bag_id", validate="1:1")
        fixed.exact_identity(rows, archive.rows, SLATE, "W1 archived incumbent")
        rows = rows.join(archive.rows.select(*SLATE, "full", "full_2q"), on=SLATE, validate="1:1")
        anchors = ("full", "full_2q")
        fusions = ("full_2q", V7, V7_RAG)
    elif panel == H1:
        # The native reader validates the legacy Fwd-v2 drawing match, native
        # reach, and CE availability before supplying its frozen comparator RR.
        native_read, baseline_rr = native.transfer(data, panel, bags, rows, stage, inputs)
        anchors = ("stage2_score",)
        fusions = (V7,)
    else:
        anchors = ("kin2",)
        fusions = (V7, V7_RAG)
    rows = add_fusions(rows, fusions, arms)
    rank_arms = (*arms, *anchors, V7, V7_RAG, *(fusion(base, name) for base in fusions for name in arms))
    comparisons = tuple((name, LL) for name in arms if name != LL) + tuple(
        (fusion(base, arm), base) for base in fusions for arm in arms
    ) + tuple((fusion(base, arm), fusion(base, LL)) for base in fusions for arm in arms if arm != LL)
    rr = expected_rr(bags, rows, rank_arms)
    if panel == "w1":
        strict = rr.filter("guarded")
        disjoint = strict.filter(~pl.col("any_candidate_identity_donor"))
        if (strict.height, disjoint.height) != (2736, 1713) or not np.isclose(
            disjoint["full_2q"].mean(), .5851964, rtol=0, atol=1e-7,
        ):
            raise ValueError("W1 archived strict and disjoint counts or full_2q baseline changed")
        result = {key: fixed.summarize_ranks(q, rank_arms, comparisons)
                  for key, q in (("strict_2736", strict), ("disjoint_1713", disjoint))}
    elif panel == H1:
        anchors = ("fwd_ll", "fwd_readout")
        rr = rr.join(baseline_rr.select("bag_id", *anchors), on="bag_id", validate="1:1")
        result = {key: fixed.summarize_ranks(rr.filter(cond), (*rank_arms, *anchors), comparisons)
                  for key, cond in native.H1_CELLS.items()}
        result |= {key: native_read[key] for key in ("recorded_ce_scans", "physical_scans")}
    else:
        if rr.height != 500:
            raise ValueError("NP500 K128 denominator changed")
        result = {"primary": fixed.summarize_ranks(rr, rank_arms, comparisons)}
    return result, rr


def pair_read(data: Path, rows: dict, endpoints: Path, arms: tuple[str, ...], inputs: Inputs
              ) -> tuple[dict, pl.DataFrame]:
    baseline, raw = native.pairs_read(data, rows, endpoints, inputs)
    extras = tuple(name for name in arms if name != LL)
    pieces = []
    for panel in native.NATIVE:
        pairs = raw.filter(panel=panel)
        scores = rows[panel].select(*PHYSICAL, *extras)
        for side in ("truth", "rival"):
            values = pairs.select(fixed.endpoint_columns(side)).join(
                scores, on=PHYSICAL, how="left", validate="1:1", maintain_order="left",
            )
            if any(not values[name].is_finite().fill_null(False).all() for name in extras):
                raise ValueError(f"{panel}: missing {side} on signed pair readout")
            pairs = pairs.hstack([values[name].alias(f"{side}_{name}") for name in extras])
        pieces.append(pairs.with_columns((pl.col(f"truth_{name}") - pl.col(f"rival_{name}")).alias(name)
                                         for name in extras))
    pairs = pl.concat(pieces)
    clean = pl.col("both_endpoint_clean")
    masks = {"w1_clean_1548": (pl.col("panel") == "w1") & clean,
             "np500_both_endpoint_clean": (pl.col("panel") == NP500) & clean,
             "np500_all_diagnostic": pl.col("panel") == NP500}
    for key, cond in native.H1_CELLS.items():
        masks[f"h1_{key}_matched"] = (pl.col("panel") == H1) & cond
        masks[f"h1_{key}_both_endpoint_clean"] = masks[f"h1_{key}_matched"] & clean
    for label, mask in masks.items():
        subset = pairs.filter(mask)
        cell = baseline[label]
        if subset.height != cell["pairs"]:
            raise ValueError(f"{label}: fixed-pair denominator changed")
        family = subset["family_component"].to_numpy()
        names = (*arms, "fwd_native_ll", "pathion_v3")
        margin = {name: subset[name].to_numpy() for name in names}
        wins = {name: (x > 1e-12) + .5 * (np.abs(x) <= 1e-12) for name, x in margin.items()}
        cell["win_rate"].update({name: float(wins[name].mean()) for name in extras})
        cell["readout_delta"] = {
            name: {base: paired(wins[name] - wins[base], family) for base in (LL, "fwd_native_ll", "pathion_v3")}
            for name in extras
        }
    return baseline, pairs


def run(data: Path, fit: Path, audit: Path, endpoints: Path, scores: Path, reference: Path,
        stages: tuple[Path, ...], features: tuple[str, ...], out: Path) -> dict:
    arms = (LL, *features, *(ll_plus(name) for name in features))
    reserved = {*PHYSICAL, "panel", "scan_count", "ok", "full_2q", "full", "kin2", "stage2_score", V7, V7_RAG}
    if not features or len(set(arms)) != len(arms) or reserved.intersection(arms):
        raise ValueError("provide unique feature names disjoint from native score, identities and baselines")
    inputs = Inputs()
    inputs.bind(Path(__file__))
    inputs.bind(Path(native.__file__))
    inputs.bind(Path(fixed.__file__))
    frames, stages_by_name, finish = native.open_scores(scores, stages, fit, audit, endpoints, native.PANELS, inputs)
    original, _, _ = native.open_scores(reference, stages, fit, audit, endpoints, native.PANELS, inputs)
    parity = verify_scores(scores, reference, frames, original, features, inputs)
    result, queries = perm_read(data, {key: with_combined(frames[key], features) for key in (RIGHT, PERM)}, arms, inputs)
    result["ll_replay"] = parity
    result["coverage"] = {panel: read(inputs.bind(scores / f"{panel}.json")).get("coverage", {}) for panel in frames}
    checkpoint = receipt.file_digest(inputs.bind(data.resolve().parent / native.V7_CKPT, native.V7_SHA))
    rows = {}
    for name in native.NATIVE:
        bags, candidates = native.native_panel(data, name, frames[name], inputs, checkpoint)
        extra = frames[name].select(*[pl.col(c).cast(candidates.schema[c], strict=True) for c in PHYSICAL], *features)
        rows[name] = with_combined(candidates.join(extra, on=PHYSICAL, how="left", validate="1:1"), features)
        result[name], rr = rank_panel(data, name, bags, rows[name], stages_by_name[name], arms, inputs)
        queries.append(rr.with_columns(panel=pl.lit(name)))
    result["pairs"], margins = pair_read(data, rows, endpoints, arms, inputs)

    w1 = result["pairs"]["w1_clean_1548"]["win_rate"]
    disjoint = result["w1"]["disjoint_1713"]["mrr_at_25"]
    h1 = result[H1]["all"]["mrr_at_25"]
    for name, gates in result["gates"].items():
        gates.update(w1_clean_above_0_68=w1[name] > .68,
                     w1_clean_matches_legacy=w1[name] >= w1["fwd_native_ll"],
                     w1_disjoint_improves_full_2q=disjoint[fusion("full_2q", name)] > disjoint["full_2q"],
                     h1_improves_native_ll=h1[name] > h1[LL])
    out.mkdir(parents=True, exist_ok=False)
    pl.concat(queries, how="diagonal_relaxed").write_parquet(out / "query_rr.parquet")
    margins.write_parquet(out / "pair_margins.parquet")
    return result | {"fit": {key: finish[key] for key in ("checkpoint", "guard", "step", "epoch_draws")},
                     "policy": {"readouts": list(features), "feature_dose": FEATURE_DOSE,
                                "fusion_dose": FUSION_DOSE, "tie_policy": "expected reciprocal rank",
                                "ll_source": "Frozen native scores after measured replay parity."},
                     "code": {path.name: receipt.file_digest(path) for path in
                              (Path(__file__), Path(native.__file__))},
                     "inputs": inputs.digests,
                     "outputs": {path.name: receipt.file_digest(path) for path in out.glob("*.parquet")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--reference-scores", type=Path, required=True)
    parser.add_argument("--stages", type=Path, nargs="+", required=True)
    parser.add_argument("--feature", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.data, args.run, args.audit, args.endpoints, args.scores, args.reference_scores,
                     tuple(args.stages), tuple(args.feature), args.out)
    result["usage"] = scope.report()
    receipt.write(args.out / "report.json", result)
    print(result["gates"], flush=True)


if __name__ == "__main__":
    main()
