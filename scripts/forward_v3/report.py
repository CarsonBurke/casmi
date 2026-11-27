"""Read signed Forward-v3 likelihood scores without changing held slates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.forward_v3.score import FORMAT, LL
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.path_ion_fit import report as fixed
from scripts.path_ion_full.report import H1_CELLS, H1_COUNTS, H1_STAGE2
from scripts.w1_autopsy.inputs import load as load_w1_archive

NATIVE = fixed.PANELS
RIGHT, PERM = fixed.RIGHT_K64, fixed.PERM
H1, NP500 = "h1-k128", "np500-k128"
V7 = "e2e_v7"
V7_RAG = "e2e_v7_rag"
SLOT, SLATE, PHYSICAL = fixed.SLOT, fixed.SLATE, fixed.PHYSICAL
PANELS = {*NATIVE, RIGHT, PERM}
PAIR_ID = ("panel", "bag_id", "qid", "truth_ik14", "rival_ik14", "truth_row", "rival_row")
V7_FOLDER = Path("tmp/gemini_20261125/e2e_v7")
V7_CKPT = Path("runs/isoformer/e2e-v7-omni-v4-rdrop50-scalar-qstrip/ema_fixed.pt")
V7_SHA = "c535c1edda803170b5ed490d23c4499ec8903dd74dc046621b59f4e98b3506bc"
PATHION = Path("tmp/path_ion_full_20261126/report")


def open_scores(scores: Path, stages: tuple[Path, ...], run: Path, audit: Path,
                endpoints: Path, panels: set[str], inputs: Inputs) -> tuple[dict, dict, dict]:
    finish = read(inputs.bind(run / "result.json"))
    checkpoint = inputs.bind(run / "ema_fixed.pt", finish["checkpoint"])
    inputs.bind(audit, finish["guard"])
    inputs.bind(endpoints / "receipt.json")
    sealed = read(inputs.bind(scores / "scores.json"))
    release = sealed["binding"]
    if (sealed["format"] != FORMAT or release["checkpoint"] != receipt.file_digest(checkpoint)
            or release["guard"] != finish["guard"]
            or release["fit_result"] != inputs.digests[str((run / "result.json").resolve())]
            or release["endpoint_admission"] != inputs.digests[str((endpoints / "receipt.json").resolve())]):
        raise ValueError("held score tape has a different fit, corpus or endpoint audit")
    stage_map, score_map = {}, {}
    for directory in stages:
        stage_path = inputs.bind(directory / "manifest.json")
        stage = read(stage_path)
        name = stage["panel"]
        if name not in panels or name in stage_map or stage["format"] != "path-ion-eval-input-v1":
            raise ValueError(f"{name}: invalid or duplicate staged evaluation")
        panel_path = inputs.bind(scores / f"{name}.json", sealed["panels"][name])
        panel = read(panel_path)
        expected = release | {"panel": name, "stage": inputs.digests[str(stage_path)]}
        if panel["format"] != FORMAT or any(panel["binding"].get(key) != value for key, value in expected.items()):
            raise ValueError(f"{name}: stage and score tape disagree")
        scored = pl.read_parquet(inputs.bind(scores / f"{name}.parquet", panel["output"]))
        expected_counts = stage["counts"]
        count = int(scored["scan_count"].sum())
        if (len(scored) != expected_counts["candidates"] or len(scored) != panel["rows"]
                or count != expected_counts["instances"] or count != panel["instances"]
                or not (scored["panel"] == name).all() or not scored[LL].is_finite().all()):
            raise ValueError(f"{name}: held score tape dropped a signed candidate or acquisition")
        fixed.validate_keys(scored, SLOT, f"{name} likelihood tape")
        stage_map[name] = stage
        score_map[name] = scored
    if set(stage_map) != panels:
        raise ValueError(f"missing held lanes: {sorted(panels - set(stage_map))}")
    return score_map, stage_map, finish


def native_panel(data: Path, panel: str, got: pl.DataFrame, inputs: Inputs, checkpoint: dict
                 ) -> tuple[pl.DataFrame, pl.DataFrame]:
    folder = data / fixed.WIDE / f"{panel}-input"
    stamp = read(inputs.bind(folder / "input.json"))
    labelled = data / fixed.UNIFIED / "eval" / panel
    slate = read(inputs.bind(labelled / "eval.json"))
    if stamp["format"] != "iso-rag-input-v1":
        raise ValueError(f"{panel}: unknown candidate format")

    def table(key: str, columns=None, *, native=False):
        if native:
            entry = stamp["tables"][key]
            return pl.read_parquet(inputs.bind(folder / entry["path"], entry["digest"]), columns=columns)
        return pl.read_parquet(inputs.bind(labelled / key, slate["outputs"][key]), columns=columns)

    bags = table("bags.parquet").sort("bag_id")
    native_bags = table("bags", ["bag_id", "spectra"], native=True).sort("bag_id")
    if not native_bags.equals(bags.select("bag_id", "spectra")):
        raise ValueError(f"{panel}: mismatched registered spectrum bags")
    rows = table("candidates", [*SLATE, "row", "ok"], native=True)
    fixed.exact_identity(rows, table("lists_s3.parquet", list(SLATE)), SLATE, f"{panel} metric-key labels")
    rows = rows.join(bags.select("bag_id", "qid", "truth_key"), on=["bag_id", "qid"], validate="m:1")
    rows = rows.with_columns(is_true=pl.col("truth_key") == pl.col("key"))

    def v7(kind: str, name: str):
        tape = data / V7_FOLDER / f"{panel}{kind}.parquet"
        witness = read(inputs.bind(tape.with_suffix(".receipt.json")))
        if (witness["inputs"]["checkpoint"] != checkpoint
                or witness["inputs"]["bags"] != stamp["tables"]["bags"]["digest"]
                or witness["inputs"]["candidates"] != stamp["tables"]["candidates"]["digest"]
                or witness["config"]["library_ablated"] != bool(kind)):
            raise ValueError(f"{panel}: v7 comparator changed model, physical input or RAG mode")
        result = pl.read_parquet(inputs.bind(tape, witness["output"]), columns=[*SLOT, "score", "ll_weighted"])
        fixed.exact_identity(rows, result, SLOT, f"{panel} {name}")
        return result.rename({"score": name, "ll_weighted": f"{name}_ll"})

    rows = rows.join(v7("", V7_RAG), on=SLOT, validate="1:1")
    if panel in {"w1", NP500}:
        rows = rows.join(v7("-norag", V7), on=SLOT, validate="1:1")
    else:
        rows = rows.with_columns(pl.col(V7_RAG).alias(V7), pl.col(f"{V7_RAG}_ll").alias(f"{V7}_ll"))
    incumbent = {H1: "stage2_score", NP500: "kin2"}.get(panel)
    if incumbent is not None:
        base = table("baselines.parquet", [*SLOT, incumbent])
        fixed.exact_identity(rows, base, SLOT, f"{panel} frozen incumbent")
        rows = rows.join(base, on=SLOT, validate="1:1")
    bags = bags.filter(variant="primary")
    rows = rows.join(bags.select("bag_id"), on="bag_id", how="semi")
    typed = got.select(*[pl.col(c).cast(rows.schema[c], strict=True) for c in PHYSICAL],
                       pl.col(LL).cast(pl.Float64), "scan_count")
    fixed.exact_identity(rows.filter("ok"), typed, PHYSICAL, f"{panel} scored physical rows")
    rows = rows.join(typed, on=PHYSICAL, how="left", validate="1:1", maintain_order="left")
    for arm in (LL, V7, V7_RAG):
        if not rows[arm].is_finite().fill_null(False).equals(rows["ok"], check_names=False):
            raise ValueError(f"{panel}: {arm} differs from signed coverage")
    return bags, rows


def fuse(rows: pl.DataFrame, base: str, label: str) -> pl.DataFrame:
    return rows.with_columns(pl.when(pl.col("ok")).then(
        fixed.zscore(base) + .5 * fixed.zscore(LL)
    ).alias(label))


def w1_read(data: Path, bags: pl.DataFrame, rows: pl.DataFrame, inputs: Inputs) -> tuple[dict, pl.DataFrame]:
    archive = load_w1_archive(data)
    for path in archive.sources.values():
        inputs.bind(path)
    identity = ("bag_id", "qid", "truth_key", "family", "fold_family")
    fixed.exact_identity(bags, archive.queries, identity, "W1 archived held family folds")
    bags = bags.join(archive.queries.select("bag_id", "guarded", "any_candidate_identity_donor"),
                     on="bag_id", validate="1:1")
    fixed.exact_identity(rows, archive.rows, SLATE, "W1 archived incumbent")
    rows = rows.join(archive.rows.select(*SLATE, "full", "full_2q"), on=SLATE, validate="1:1")
    comparisons = []
    for base in ("full_2q", V7, V7_RAG):
        fixed_arm = f"{base}_plus_fwd_fixed"
        rows = fuse(rows, base, fixed_arm)
        comparisons.append((fixed_arm, base))
    arms = ("full", "full_2q", LL, V7, V7_RAG, *(a for a, _ in comparisons))
    rr = expected_rr(bags, rows, arms)
    strict = rr.filter("guarded")
    disjoint = strict.filter(~pl.col("any_candidate_identity_donor"))
    if (strict.height, disjoint.height) != (2736, 1713) or not np.isclose(
        disjoint["full_2q"].mean(), .5851964, rtol=0, atol=1e-7,
    ):
        raise ValueError("W1 strict or disjoint denominator or incumbent replay changed")
    return {
        "forward_weight": .5,
        "strict_2736": fixed.summarize_ranks(strict, arms, tuple(comparisons)),
        "disjoint_1713": fixed.summarize_ranks(disjoint, arms, tuple(comparisons)),
        "v7_scope": "Primary v7 library-ablated; retrieved-library arm also reported.",
    }, rr


def transfer(data: Path, panel: str, bags: pl.DataFrame, rows: pl.DataFrame,
             stage: dict, inputs: Inputs) -> tuple[dict, pl.DataFrame]:
    fixed_arm, rag_arm = f"{V7}_plus_fwd_fixed", f"{V7_RAG}_plus_fwd_fixed"
    rows = fuse(fuse(rows, V7, fixed_arm), V7_RAG, rag_arm)
    incumbent = "stage2_score" if panel == H1 else "kin2"
    arms = (LL, V7, V7_RAG, incumbent, fixed_arm, rag_arm)
    comparisons = ((LL, V7), (LL, incumbent), (fixed_arm, V7), (rag_arm, V7_RAG))
    if panel == NP500:
        rr = expected_rr(bags, rows, arms)
        if rr.height != 500:
            raise ValueError("NP500 original denominator changed")
        return {"primary": fixed.summarize_ranks(rr, arms, comparisons),
                "v7_scope": "Primary v7 library-ablated; retrieved-library arm also reported."}, rr
    resolution = read(inputs.bind(data / fixed.UNIFIED / "eval" / H1 / "eval.json"))
    archival = pl.read_parquet(inputs.bind(data / H1_STAGE2, resolution["inputs"]["stage2"]),
                               columns=["qid", "ik14", "formula", "fwd_ll", "fwd_readout"])
    rows = rows.join(archival.rename({"formula": "legacy_formula"}), on=["qid", "ik14"], how="left", validate="1:1")
    if rows.height != 19_703 or not rows["formula"].equals(rows["legacy_formula"], check_names=False):
        raise ValueError("H1 archived Forward-v2 rows do not bind to the exact K128 frame")
    for field in ("fwd_ll", "fwd_readout"):
        if not rows[field].is_finite().fill_null(False).equals(rows["ok"], check_names=False):
            raise ValueError(f"H1 {field}: archival eligible coverage differs")
    ce_file = inputs.bind(Path(stage["spectra"]) / "ce.npy")
    ce = np.load(ce_file, mmap_mode="r", allow_pickle=False)
    physical_scans = bags["spectra"].explode().drop_nulls().unique().to_numpy()
    if np.isfinite(ce[physical_scans]).any():
        raise ValueError("H1 held acquisition unexpectedly has recorded CE")
    arms += ("fwd_ll", "fwd_readout")
    comparisons += ((LL, "fwd_ll"), (LL, "fwd_readout"))
    rr = expected_rr(bags, rows, arms)
    result = {"v7_scope": "Only the archived retrieved-library v7 H1 comparator is available.",
              "recorded_ce_scans": 0, "physical_scans": len(physical_scans)}
    for cell, condition in H1_CELLS.items():
        subset = rr.filter(condition)
        if (len(subset), int(subset["bag_has_truth"].sum())) != H1_COUNTS[cell]:
            raise ValueError(f"H1 {cell}: frozen denominator or reach changed")
        result[cell] = fixed.summarize_ranks(subset, arms, comparisons)
    return result, rr


def within_query_spearman(right: pl.DataFrame, perm: pl.DataFrame) -> dict:
    """Evaluate matched real drawing scores, with average rank for ties."""
    keys = ("qid", "ik14")
    fixed.validate_keys(right, keys, "NP500 right")
    fixed.validate_keys(perm, keys, "NP500 perm")
    common = right.select(*keys, LL).join(
        perm.select(*keys, pl.col(LL).alias("perm_ll")), on=keys, validate="1:1",
    ).filter(pl.col(LL).is_finite(), pl.col("perm_ll").is_finite())
    groups = common.group_by("qid").agg(
        rows=pl.len(), rho=pl.corr(LL, "perm_ll", method="spearman"),
    ).filter(pl.col("rows") >= 2, pl.col("rho").is_finite())
    return {"common_finite_rows": len(common), "queries_with_common_rows": common["qid"].n_unique(),
            "usable_queries": len(groups), "median_rho": groups["rho"].median(),
            "rank_policy": "Average ties within each query on the common nominated score rows."}


def perm_read(data: Path, frames: dict, inputs: Inputs, *, spearman_max: float = .30) -> tuple[dict, list[pl.DataFrame]]:
    result, rr = {}, []
    for name in (RIGHT, PERM):
        frame = frames[name].with_columns(score=pl.col(LL), ll=pl.col(LL))
        row, query = fixed.score_k64(data, name, frame, inputs)
        measures = row["mrr_at_25"]
        result[name] = {"queries": row["queries"], "nominated_drawings": row["nominated_drawings"],
                        "mrr_at_25": {LL: measures["pathion"], "forward_v3_with_frozen_tail": measures["pathion_with_tail"],
                                      "e2e_v9_archive": measures["e2e_v9"]}}
        rr.append(query.rename({"pathion": LL, "pathion_with_tail": "forward_v3_with_frozen_tail"}).drop(
            "pathion_ll"
        ).with_columns(panel=pl.lit(name)))
    rho = within_query_spearman(frames[RIGHT], frames[PERM])
    result["right_vs_perm"] = rho
    perm = result[PERM]["mrr_at_25"]
    result["gates"] = {
        "np500_table_perm_mrr_le_0.100": max(perm[LL], perm["forward_v3_with_frozen_tail"]) <= .100,
        f"np500_right_vs_perm_median_spearman_le_{spearman_max:.2f}": (
            rho["median_rho"] is not None and rho["median_rho"] <= spearman_max),
    }
    return result, rr


def pairs_read(data: Path, rows: dict, endpoint_dir: Path, inputs: Inputs) -> tuple[dict, pl.DataFrame]:
    folder = data / fixed.CASES
    roster = read(inputs.bind(folder / "roster.json"))
    raw = pl.read_parquet(inputs.bind(folder / "pairs.parquet", roster["pairs"]))
    endpoint = read(inputs.bind(endpoint_dir / "receipt.json"))
    flags = pl.read_parquet(inputs.bind(endpoint_dir / "endpoint-flags.parquet",
                                        endpoint["outputs"]["endpoint-flags.parquet"]))
    # The endpoint audit contains the registered clean-W1 comparison and all H1/NP500 pairs.
    raw = raw.filter((pl.col("panel") != "w1") | pl.col("fwd_pair_clean"))
    fixed.exact_identity(raw, flags.cast({name: raw.schema[name] for name in PAIR_ID}),
                         PAIR_ID, "independent endpoint exposure flags")
    raw = raw.join(flags.cast({name: raw.schema[name] for name in PAIR_ID}).select(
        *PAIR_ID, "truth_fit_scans", "rival_fit_scans", "both_endpoint_clean"
    ), on=PAIR_ID, validate="1:1")
    archived = read(inputs.bind(data / PATHION / "report.json"))
    base = pl.read_parquet(inputs.bind(data / PATHION / "pair_margins.parquet",
                          archived["outputs"]["pair_margins.parquet"]),
                          columns=[*PAIR_ID, "fwd_native_ll", "omni_native_ll", "pathion"])
    raw = raw.join(base.cast({name: raw.schema[name] for name in PAIR_ID}).rename({"pathion": "pathion_v3"}),
                   on=PAIR_ID, validate="1:1")
    parts = []
    for name in NATIVE:
        pair = raw.filter(panel=name)
        for side in ("truth", "rival"):
            selected = pair.select(fixed.endpoint_columns(side)).join(
                rows[name].select(*PHYSICAL, LL, V7, V7_RAG),
                on=PHYSICAL, how="left", validate="1:1", maintain_order="left",
            )
            if not selected[LL].is_finite().fill_null(False).all():
                raise ValueError(f"{name}: missing physical {side} scoring rows")
            pair = pair.hstack([selected[arm].alias(f"{side}_{arm}") for arm in (LL, V7, V7_RAG)])
        parts.append(pair.with_columns(
            (pl.col(f"truth_{arm}") - pl.col(f"rival_{arm}")).alias(arm) for arm in (LL, V7, V7_RAG)
        ))
    pairs = pl.concat(parts)
    if (pairs["truth_fit_scans"] != 0).any():
        raise ValueError("held truth was present in the audited forward fit")
    clean = pairs.filter("both_endpoint_clean")
    arms = (LL, "fwd_native_ll", "omni_native_ll", "pathion_v3", V7, V7_RAG)

    def summarize(query: pl.DataFrame, n: int) -> dict:
        if len(query) != n:
            raise ValueError("fixed-pair denominator changed")
        wins = {}
        for arm in arms:
            x = query[arm].to_numpy()
            if not np.isfinite(x).all():
                raise ValueError(f"missing {arm} fixed pair scores")
            wins[arm] = (x > 1e-12) + .5 * (np.abs(x) <= 1e-12)
        families = query["family_component"].to_numpy()
        return {
            "pairs": n, "win_rate": {arm: float(x.mean()) for arm, x in wins.items()},
            "delta": {arm: paired(wins[LL] - wins[arm], families) for arm in arms if arm != LL},
        }

    result = {"w1_clean_1548": summarize(clean.filter(panel="w1"), 1548),
              "np500_both_endpoint_clean": summarize(clean.filter(panel=NP500), 455),
              "np500_all_diagnostic": summarize(pairs.filter(panel=NP500), 475)}
    for cell, (n, clean_n) in {"all": (58, 57), "heavy": (40, 40), "sodium": (17, 16), "chloride": (9, 9)}.items():
        cond = (pl.col("panel") == H1) & H1_CELLS[cell]
        result[f"h1_{cell}_matched"] = summarize(pairs.filter(cond), n)
        result[f"h1_{cell}_both_endpoint_clean"] = summarize(clean.filter(cond), clean_n)
    return result, pairs


def run(data: Path, fit: Path, audit: Path, endpoints: Path, scores: Path, stages: tuple[Path, ...],
        out: Path, *, permutation_only: bool = False, spearman_max: float = .30) -> dict:
    inputs = Inputs()
    frames, manifests, finish = open_scores(scores, stages, fit, audit, endpoints,
                                             {RIGHT, PERM} if permutation_only else PANELS, inputs)
    result, queries = perm_read(data, frames, inputs, spearman_max=spearman_max)
    pair_rows = None
    if not permutation_only:
        checkpoint = receipt.file_digest(inputs.bind(data.resolve().parent / V7_CKPT, V7_SHA))
        rows = {}
        for name in NATIVE:
            bags, rows[name] = native_panel(data, name, frames[name], inputs, checkpoint)
            if name == "w1":
                result[name], rr = w1_read(data, bags, rows[name], inputs)
            else:
                result[name], rr = transfer(data, name, bags, rows[name], manifests[name], inputs)
            queries.append(rr.with_columns(panel=pl.lit(name)))
        result["pairs"], pair_rows = pairs_read(data, rows, endpoints, inputs)
        w1 = result["pairs"]["w1_clean_1548"]
        d = result["w1"]["disjoint_1713"]["mrr_at_25"]
        np500 = result[NP500]["primary"]["mrr_at_25"]
        h1 = result[H1]
        result["gates"].update({
            "w1_clean_matches_forward_v2": w1["win_rate"][LL] >= w1["win_rate"]["fwd_native_ll"],
            "w1_clean_above_0.68": w1["win_rate"][LL] > .68,
            "w1_clean_above_0.72": w1["win_rate"][LL] > .72,
            "w1_clean_decisively_above_pathion": w1["delta"]["pathion_v3"]["ci95"][0] > 0,
            "w1_disjoint_positive_fixed_vs_full_2q": d["full_2q_plus_fwd_fixed"] > d["full_2q"],
            "w1_disjoint_positive_fixed_vs_v7": d[f"{V7}_plus_fwd_fixed"] > d[V7],
            "np500_positive_fixed_fusion_vs_v7": np500[f"{V7}_plus_fwd_fixed"] > np500[V7],
            "h1_overall_above_legacy_ll": h1["all"]["mrr_at_25"][LL] > h1["all"]["mrr_at_25"]["fwd_ll"],
            "h1_heavy_above_legacy_ll": h1["heavy"]["mrr_at_25"][LL] > h1["heavy"]["mrr_at_25"]["fwd_ll"],
            **{f"h1_{tag}_clean_pairs_above_legacy": (
                result["pairs"][f"h1_{tag}_both_endpoint_clean"]["win_rate"][LL]
                > result["pairs"][f"h1_{tag}_both_endpoint_clean"]["win_rate"]["fwd_native_ll"]
            ) for tag in ("heavy", "sodium", "chloride")},
        })
    out.mkdir(parents=True, exist_ok=False)
    pl.concat(queries, how="diagonal_relaxed").write_parquet(out / "query_rr.parquet")
    if pair_rows is not None:
        pair_rows.write_parquet(out / "pair_margins.parquet")
    result["fit"] = {key: finish[key] for key in ("checkpoint", "guard", "step", "epoch_draws")}
    result["inputs"] = inputs.digests
    result["outputs"] = {path.name: receipt.file_digest(path) for path in out.glob("*.parquet")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--stages", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--permutation-only", action="store_true")
    parser.add_argument("--spearman-max", type=float, choices=(.25, .30), default=.30)
    a = parser.parse_args()
    with usage.Scope() as scope:
        result = run(a.data, a.run, a.audit, a.endpoints, a.scores, tuple(a.stages), a.out,
                     permutation_only=a.permutation_only, spearman_max=a.spearman_max)
    result["usage"] = scope.report()
    receipt.write(a.out / "report.json", result)
    print(result["gates"], flush=True)


if __name__ == "__main__":
    main()
