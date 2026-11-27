"""Evaluate frozen Forward-v3.1 acquisition interventions on signed held slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from scripts.compset_align.read import _rhos
from scripts.frontier_autopsy.ranking import Layout, values
from scripts.frontier_autopsy.sources import FORWARD, forward_fit
from scripts.iso_unified.evaluate import paired
from scripts.multistep_tic.inputs import lanes
from scripts.w1_autopsy.inputs import GUARD_ID, WIDE_GUARD

ARMS = ("constant_ll", "ce_ll", "tta_ll")
ARCHIVED = "archived"
NATIVE = "forward_v3_ll"
PANELS = {"h1-k128", "np500-table", "np500-table_perm", "w1-disjoint"}
PHYSICAL = ("panel", "bag_id", "qid", "row", "ik14", "scan_count")
DRAWINGS = ("bag_id", "qid", "row", "ik14")
BINDING = ("checkpoint", "fit_result", "guard", "matching_law", "endpoint_admission", "stage", "peaks")
REPLAY_FORMAT = "forward-v31-tta-held-v1"
PARITY_ABS = 2.e-5
PARITY_REL = 2.e-6
E180_MIN_DELTA = -.002


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def bind_replay(native: pl.DataFrame, replay: pl.DataFrame, lane: str) -> tuple[pl.DataFrame, dict]:
    """Match every packed score cell to the unchanged native score tape."""
    old = native.select(*PHYSICAL, pl.col(NATIVE).alias(ARCHIVED)).sort(PHYSICAL)
    new = replay.select(*PHYSICAL, NATIVE, *ARMS).sort(PHYSICAL)
    old_physical, new_physical = old.select(PHYSICAL), new.select(PHYSICAL)
    if (not old_physical.equals(new_physical) or old.select(DRAWINGS).is_duplicated().any()
            or old.is_empty() or not (old["panel"] == lane).all() or (old["scan_count"] <= 0).any()):
        raise ValueError(f"{lane}: replay changed the signed candidate or physical scan roster")
    before, after = old[ARCHIVED].to_numpy(), new[NATIVE].to_numpy()
    if not np.isfinite(before).all() or not np.isfinite(new.select(NATIVE, *ARMS).to_numpy()).all():
        raise ValueError(f"{lane}: nonfinite archived or replayed score")
    diff = np.abs(before - after)
    if not np.allclose(after, before, atol=PARITY_ABS, rtol=PARITY_REL):
        worst = int(np.argmax(diff))
        raise ValueError(f"{lane}: native replay score parity failed at {old_physical.row(worst)} "
                         f"({before[worst]} -> {after[worst]}, absolute error {diff[worst]:.6g})")
    stats = {
        "candidate_rows": old.height, "candidate_scan_instances": int(old["scan_count"].sum()),
        "native_mae": float(diff.mean()), "native_p95_abs": float(np.quantile(diff, .95)),
        "native_max_abs": float(diff.max()), "native_bitwise_equal_rows": int((before == after).sum()),
    }
    return new.with_columns(old[ARCHIVED]), stats


def _guarded_e180(data: Path, stage_path: Path, stage: dict, scores: pl.DataFrame):
    root = data / "tmp/iso_unified_20261124/eval/w1"
    evaluation = root / "eval.json"
    bags_path = signed(root / "bags.parquet", _json(evaluation)["outputs"]["bags.parquet"])
    guard = data / WIDE_GUARD / "manifest.json"
    config = _json(guard)
    if config["format"] != "iso-rag-fit-impact-v1" or config["inputs"]["w1_bags"] != receipt.file_digest(bags_path):
        raise ValueError("guarded E180 query scope is outside the frozen W1 acquisition ledger")
    name = "w1-query-flags.parquet"
    flags_path = signed(guard.with_name(name), config["outputs"][name])
    accepted = pl.read_parquet(flags_path, columns=[*GUARD_ID, "exclude_from_strict_w1"]).filter(
        (pl.col("pool") == "e180") & ~pl.col("exclude_from_strict_w1")
    )
    queries = (pl.read_parquet(bags_path, columns=[*GUARD_ID, "family", "variant"])
               .filter(variant="primary").join(accepted.select(GUARD_ID), on=GUARD_ID,
                                                how="inner", validate="1:1").sort("qid"))
    if queries.height != accepted.height or not queries.height or queries["qid"].n_unique() != queries.height:
        raise ValueError("guarded E180 roster did not bind exactly to the original W1")
    candidate_path = stage_path.with_name("rows.parquet")
    if sealed_stamp(candidate_path) != stage["outputs"]["rows.parquet"]:
        raise ValueError("the E180 candidate ordinal tape changed")
    expected = (pl.scan_parquet(candidate_path).select(*DRAWINGS, "key")
                .join(queries.select("bag_id", "qid", "truth_key").lazy(), on=["bag_id", "qid"], validate="m:1")
                .collect().with_columns(is_true=pl.col("key") == pl.col("truth_key")))
    actual = scores.join(queries.select("bag_id"), on="bag_id", how="semi")
    if not expected.select(DRAWINGS).sort(DRAWINGS).equals(actual.select(DRAWINGS).sort(DRAWINGS)):
        raise ValueError("guarded E180 physical candidate scores have incomplete support")
    rows = expected.join(actual, on=DRAWINGS, validate="1:1").sort("qid", "ik14")
    diagnostic = panel_metrics(rows, queries, "w1-e180-guarded")
    return diagnostic, [evaluation, bags_path, guard, flags_path, candidate_path]


def _open_lane(
    data: Path, root: Path, panel, archive: dict, replay: dict,
) -> tuple[pl.DataFrame, dict, list[Path], tuple | None]:
    lane = "w1" if panel.name == "w1-disjoint" else panel.name
    native_root = data / FORWARD
    native_meta = signed(native_root / f"{lane}.json", archive["panels"][lane])
    replay_meta = signed(root / f"{lane}.json", replay["panels"][lane])
    native_seal, replay_seal = _json(native_meta), _json(replay_meta)
    bound, changed = native_seal["binding"], replay_seal["binding"]
    if (replay_seal["format"] != REPLAY_FORMAT or changed["panel"] != lane or bound["panel"] != lane
            or any(bound[k] != changed[k] for k in BINDING)):
        raise ValueError(f"{lane}: replay checkpoint, matching rule, fit guard or signed inputs changed")
    if any(
        native_seal["binding"][name] != value
        for name, value in archive["binding"].items()
    ):
        raise ValueError(f"{lane}: native lane does not match the archived Forward release")
    stage_kind = "eval" if lane == "w1" else "eval-bounded"
    stage_path = signed(data / "tmp/path_ion_fit_20261126" / stage_kind / lane / "manifest.json", bound["stage"])
    archived_path = signed(native_root / f"{lane}.parquet", native_seal["output"])
    replay_path = signed(root / f"{lane}.parquet", replay_seal["output"])
    table, parity = bind_replay(pl.read_parquet(archived_path), pl.read_parquet(replay_path), lane)
    stage = _json(stage_path)
    if (parity["candidate_rows"] != stage["counts"]["candidates"]
            or parity["candidate_scan_instances"] != stage["counts"]["instances"]):
        raise ValueError(f"{lane}: native archive does not cover its staged candidate/scan census")
    sources = [*panel.inputs, native_meta, replay_meta, stage_path, archived_path, replay_path]
    extra = None
    if lane == "w1":
        extra, paths = _guarded_e180(data, stage_path, stage, table)
        sources.extend(paths)
    table = table.join(panel.queries.select("bag_id"), on="bag_id", how="semi")
    slots = panel.rows.select(DRAWINGS).sort(DRAWINGS)
    if not slots.equals(table.select(DRAWINGS).sort(DRAWINGS)):
        raise ValueError(f"{lane}: registered evaluation panel differs from the replay drawing slate")
    rows = panel.rows.drop(NATIVE, strict=False).join(table.select(*DRAWINGS, ARCHIVED, NATIVE, *ARMS), on=DRAWINGS,
                           validate="1:1").sort("qid", "ik14")
    return rows, parity, sources, extra


def panel_metrics(rows: pl.DataFrame, queries: pl.DataFrame, lane: str) -> tuple[dict, pl.DataFrame]:
    """Keep every held query and rank each normalized key at its best drawing."""
    queries = queries.sort("qid")
    arms = (ARCHIVED, NATIVE, *ARMS)
    ledger = Layout.from_rows(rows, queries)
    rankings = {arm: ledger.read(values(rows, arm)) for arm in arms}
    rr = {arm: read[0] for arm, read in rankings.items()}
    parents = queries["family"].to_numpy()
    slices = {"all": np.ones(len(queries), dtype=bool)}
    if lane == "w1-disjoint":
        pool = queries["pool"].to_numpy()
        if np.count_nonzero(pool == "e180") != 810 or not np.isin(pool, ("e180", "pub", "np")).all():
            raise ValueError("W1 no longer has the registered 810-query E180 safety population")
        slices |= {"e180": pool == "e180", "non_e180": pool != "e180", "np": pool == "np", "pub": pool == "pub"}
    result = {}
    for name, take in slices.items():
        size = int(take.sum())
        if not size:
            raise ValueError(f"{lane}: empty registered evaluation slice {name}")
        result[name] = {
            "queries": size,
            "mrr_at_25_expected_ties": {arm: float(score[take].mean()) for arm, score in rr.items()},
            "scored_truth_queries": {arm: int(read[3][take].sum()) for arm, read in rankings.items()},
            "delta_vs_archive": {arm: paired((rr[arm] - rr[ARCHIVED])[take], parents[take]) for arm in arms[1:]},
            "delta_vs_constant": {arm: paired((rr[arm] - rr["constant_ll"])[take], parents[take])
                                  for arm in ("ce_ll", "tta_ll")},
        }
    per = queries.select("qid", "family", "pool").with_columns(pl.lit(lane).alias("panel"),
                                                               *(pl.Series(name, v) for name, v in rr.items()))
    return result, per


def promotion_gates(panels: dict, correlations: dict) -> dict:
    """Apply fixed selection thresholds to each arm independently."""
    return {
        arm: {
            "h1_positive_delta": panels["h1-k128"]["all"]["delta_vs_archive"][arm]["delta"] > 0.,
            "w1_nonnegative_delta": panels["w1-disjoint"]["all"]["delta_vs_archive"][arm]["delta"] >= 0.,
            "w1_e180_delta_ge_minus_0p002": (
                panels["w1-disjoint"]["e180"]["delta_vs_archive"][arm]["delta"] >= E180_MIN_DELTA
            ),
            "np500_perm_mrr_le_0p100": panels["np500-table_perm"]["all"]["mrr_at_25_expected_ties"][arm] <= .100,
            "np500_median_rho_le_0p25": correlations[arm]["median_rho"] is not None
            and correlations[arm]["median_rho"] <= .25,
        }
        for arm in ARMS
    }


def read(data: Path, scores: Path, out: Path, *, h1_only: bool = False) -> dict:
    archive, sources = forward_fit(data)
    replay_manifest = scores / "scores.json"
    replay = _json(replay_manifest)
    if h1_only and "h1-k128" not in replay["panels"]:
        raise ValueError("replay has no H1 stage")
    if not h1_only and set(replay["panels"]) != {"h1-k128", "np500-table", "np500-table_perm", "w1"}:
        raise ValueError("replay does not contain the complete registered four-lane set")
    out.mkdir(parents=True, exist_ok=True)
    sources.append(replay_manifest)
    panel_results, parities, per, np500 = {}, {}, [], {}
    for panel in lanes(data, {"h1-k128"} if h1_only else PANELS):
        rows, parity, paths, extra = _open_lane(data, scores, panel, archive, replay)
        parities[panel.name] = parity
        sources.extend(paths)
        panel_results[panel.name], query_scores = panel_metrics(rows, panel.queries, panel.name)
        per.append(query_scores)
        if extra is not None:
            panel_results["w1-e180-guarded"], all_e180 = extra
            per.append(all_e180)
        if panel.name.startswith("np500"):
            cols = ["qid", "ik14", "key", ARCHIVED, NATIVE, *ARMS]
            np500[panel.name] = rows.select(cols), panel.queries.sort("qid")
    query_output = out / "query_rr.parquet"
    pl.concat(per, how="vertical_relaxed").sort("panel", "qid").write_parquet(query_output)
    outputs = [query_output]
    config = {
        "panels": panel_results,
        "archive_parity": parities,
        "native_parity": {"atol": PARITY_ABS, "rtol": PARITY_REL},
        "gates": None,
        "gate_status": "H1 only, full gate not evaluated" if h1_only else "all registered panes evaluated",
    }
    if not h1_only:
        right, q_right = np500["np500-table"]
        swap, q_swap = np500["np500-table_perm"]
        identifiers = ["qid", "family", "truth_key"]
        if not q_right.select(identifiers).equals(q_swap.select(identifiers)):
            raise ValueError("NP500 right and independent swap have different query populations")
        stats, q_rho = _rhos(right, swap, (ARCHIVED, NATIVE, *ARMS), q_right)
        gates = promotion_gates(panel_results, stats)
        config |= {
            "np500_right_swap_spearman": stats,
            "gates": {key: outcome | {"passed_all": all(outcome.values())} for key, outcome in gates.items()},
            "e180_scope": "810 E180 bags within registered W1 disjoint_1713",
        }
        rho_output = out / "np500_query_rho.parquet"
        q_right.select("qid", "family").with_columns(
            *(pl.Series(name, v) for name, v in q_rho.items())
        ).write_parquet(rho_output)
        outputs.append(rho_output)
    return receipt.receipt({"signed_inputs": sorted(set(sources)), "outputs": outputs}, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=("h1-k128",), help="read only H1 without a promotion gate")
    args = parser.parse_args()
    with usage.Scope() as measured:
        result = read(args.data.resolve(), args.scores.resolve(), args.out.resolve(), h1_only=args.panel is not None)
    receipt.write(args.out / "report.json", result | {"usage": measured.report()})
    print(args.out / "report.json", flush=True)


if __name__ == "__main__":
    main()
