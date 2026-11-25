"""Replay preregistered W1 request policies from the signed pre-injection Stage 3 V2 tape."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_w1_inject import ID, NATIVE, TOP, labels, open_stage, support
from scripts.editsearch.c3_w1_inject_score import PRECISION, admit
from scripts.iso_unified.evaluate import expected_rr
from scripts.iso_unified.score import evidence_stamps

FORMAT = "c3-w1-absence-policy-replay-v1"
GATE = "c3-w1-baseline-absence-gate-v1"
INJECTION = Path("tmp/c3_w1_inject_20261125")
NATIVE_INPUT = Path("tmp/iso_rag_20261124/eval-w1-input")
NATIVE_EVIDENCE = Path("tmp/iso_unified_20261124/scorer-input-v2/w1/evidence.json")
BASELINE = Path("tmp/gemini_20261124/stage3_v2_eval/w1_norag.parquet")
APPROVAL = Path("tmp/iso_kaggle_20261124/stage3-v2-corrected-gate-binding.json")
PERM = Path("tmp/gemini_20261124/true_perm_check/s3v2_true_perm_report.json")
CHECKPOINT = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BACKBONE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")
BASE_SETTINGS = {"bag_lane": None, "candidates": 128, "ctx_k": 32, "hits": 32, "library_ablated": True, "p_max": 160}
THRESHOLDS = (.05, .10, .20, .35, .50, .65, .80, .90, .95, .99)
BUDGET_PERCENT = (5, 10, 15, 20, 25, 30, 40, 50)
N_W1, N_ISSUED = 2750, 470


def baseline_predictions(scores: pl.DataFrame, control: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    """Each readable bag must expose one finite probability from the exact control coordinates."""
    if not scores.select(ID).equals(control.select(ID)) or scores.select(ID).is_duplicated().any():
        raise ValueError("baseline scores do not bind the exact original W1 candidate order")
    live = scores.join(bags.select("bag_id", readable=pl.col("spectra").list.len() > 0),
                       on="bag_id", how="left", validate="m:1")
    if (live["readable"].null_count() or not live["readable"].equals(live["score"].is_finite().fill_null(False))
            or not live["readable"].equals(live["p_absent"].is_finite().fill_null(False))
            or live.filter(pl.col("readable") & ~pl.col("p_absent").is_between(0., 1.)).height):
        raise ValueError("baseline scores and absence probabilities do not cover exactly the readable rows")
    q = live.group_by("bag_id").agg(
        n=pl.col("p_absent").filter(pl.col("readable")).n_unique(),
        p_absent=pl.col("p_absent").filter(pl.col("readable")).first(),
    )
    if (q["n"] > 1).any():
        raise ValueError("a baseline bag supplied conflicting absence probabilities")
    return bags.select("bag_id").join(q.drop("n"), on="bag_id", how="left", validate="1:1")


def _baseline(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    path = {"native_evidence": data / NATIVE_EVIDENCE, "baseline": data / BASELINE,
            "native_stage": data / NATIVE_INPUT / "input.json", "approval": data / APPROVAL,
            "perm_gate": data / PERM, "checkpoint": data.parent / CHECKPOINT, "backbone": data.parent / BACKBONE}
    path["baseline_receipt"] = path["baseline"].with_suffix(".receipt.json")
    baseline, evidence, rekeyed, approval = (read_json(path[name]) for name in
                                            ("baseline_receipt", "native_evidence", "native_stage", "approval"))
    bi = baseline["inputs"]
    if (baseline["config"] != BASE_SETTINGS or approval["backbone"] != bi["backbone"]
            or admit(path["checkpoint"], path["approval"], path["perm_gate"]) != bi["checkpoint"]):
        raise ValueError("the baseline does not bind the admitted Stage 3 V2 no-RAG reader")
    require_digest(path["backbone"], bi["backbone"])
    require_digest(path["baseline"], baseline["output"])
    table = Path(evidence["table"])
    path["baseline_build"] = require_digest(table / "build.json", bi["default/table"])
    if (receipt.file_digest(path["native_evidence"]) != rekeyed["native_evidence"]
            or evidence["table_files"] != evidence_stamps(table)):
        raise ValueError("baseline geometry differs from the signed four-reader W1 prefix")
    for name in ("bags", "candidates"):
        spec = rekeyed["tables"][name]
        if spec["digest"] != bi[name]:
            raise ValueError("baseline receipt refers to different native inputs")
        path[f"native_{name}"] = require_digest(path["native_stage"].parent / spec["path"], bi[name])
    if bi["bags"] != evidence["outputs"]["bags.parquet"]:
        raise ValueError("baseline does not bind the exact native acquisition ledger")
    packed = read_json(path["baseline_build"])
    path["physical_queries"] = require_digest(table / "queries.parquet", packed["outputs"]["queries.parquet"])
    bags = pl.read_parquet(path["physical_queries"]).with_columns(bag_id=pl.col("qid")).select("bag_id", "qid", "spectra")
    control = pl.read_parquet(path["native_candidates"], columns=[*NATIVE, "key"])
    if (len(bags) != N_W1 or bags["qid"].is_duplicated().any() or not bags.select("bag_id", "spectra")
            .equals(pl.read_parquet(path["native_bags"])) or not control["qid"].equals(control["bag_id"])):
        raise ValueError("native query or acquisition order no longer projects to the exact W1 bag crosswalk")
    native_rows = require_digest(path["native_evidence"].with_name("lists_s3.parquet"),
                                 evidence["outputs"]["lists_s3.parquet"])
    if not control.select(NATIVE).equals(pl.read_parquet(native_rows)):
        raise ValueError("expanded baseline no longer projects to its signed native geometry")
    path["baseline_native_rows"] = native_rows
    scored = pl.read_parquet(path["baseline"], columns=[*ID, "p_absent", "score"])
    predicted = (baseline_predictions(scored, control, bags).join(bags.select("bag_id", "qid"),
                                                                    on="bag_id", validate="1:1")
                 .select("qid", "p_absent").sort("qid"))
    return bags, control, scored, predicted, path


def stage_gate(data: Path, out: Path) -> dict:
    with usage.Scope() as scope:
        _, _, _, gate, paths = _baseline(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        target = dest / "queries.parquet"
        gate.write_parquet(target)
        meta = receipt.receipt(paths, {
            "format": GATE, "label_free": True, "queries": len(gate), "finite_probabilities": gate["p_absent"].count(),
            "thresholds": THRESHOLDS, "request_budgets_pct": BUDGET_PERCENT, "budget_ties": "ascending qid",
            "missing_probability": "no request except all-request control", "usage": scope.report(),
        })
        meta["outputs"] = {target.name: receipt.file_digest(target)}
        receipt.write(dest / "gate.json", meta)
    return meta["config"]


def _inputs(data: Path, gate: Path) -> tuple[pl.DataFrame, dict[str, Path]]:
    bags, native, scored, predicted, path = _baseline(data)
    path["gate_stage"] = gate / "gate.json"
    staged = read_json(path["gate_stage"])
    path["gate_queries"] = require_digest(gate / "queries.parquet", staged["outputs"]["queries.parquet"])
    if (staged["config"]["format"] != GATE or staged["config"]["label_free"] is not True
            or staged["inputs"] != {k: receipt.file_digest(p) for k, p in path.items() if not k.startswith("gate_")}
            or not predicted.equals(pl.read_parquet(path["gate_queries"]))):
        raise ValueError("the late replay requires the independent baseline-only probability seal")
    root = data / INJECTION
    stage = root / "stage"
    path |= {"stage": stage / "injection.json", "exact_read": root / "stage3-v2-read/read.json",
             "injection_model": root / "stage3-v2-score/scores.json"}
    meta, stage_outputs = open_stage(stage)
    staged_bags, control, mixed, extra = (pl.read_parquet(stage_outputs[name]) for name in ("bags", "control", "injected", "added"))
    exact, reader = (read_json(path[name]) for name in ("exact_read", "injection_model"))
    ri, rc = reader["inputs"], reader["config"]
    for name, source in (("approval", "approval"), ("gate", "perm_gate"), ("checkpoint", "checkpoint"), ("backbone", "backbone")):
        require_digest(path[source], ri[name])
    shared = read_json(Path(meta["config"]["paths"]["base_build"]))
    prefix = receipt.file_digest(path["baseline_build"])
    if (BASE_SETTINGS["candidates"] != rc["cap"] or BASE_SETTINGS["ctx_k"] != rc["ctx_k"] or rc["read"] != PRECISION
            or exact["inputs"]["scores"] != receipt.file_digest(path["injection_model"])
            or exact["inputs"]["stage"] != ri["stage"] or ri["stage"] != receipt.file_digest(path["stage"])
            or exact["config"]["mode"] != "exact-changed-delta" or exact["config"]["cutoff"] != TOP
            or not bags.equals(staged_bags) or not control.select(*NATIVE, "key").equals(native)
            or shared["inputs"]["prefix"]["build"] != prefix
            or read_json(path["native_evidence"])["slate"] != meta["inputs"]["eval"]):
        raise ValueError("baseline and intervention do not bind the same admitted Stage 3 V2 no-RAG comparison")
    path["delta_rows"] = require_digest(path["exact_read"].with_name("per-query.parquet"),
                                        exact["outputs"]["per-query.parquet"])

    path["label_bags"] = Path(meta["config"]["paths"]["eval_bags"])
    path["eval"] = Path(meta["config"]["paths"]["eval"])
    held = read_json(path["eval"])
    path["incumbent"] = require_digest(path["eval"].with_name("baselines.parquet"), held["outputs"]["baselines.parquet"])
    w1 = pl.read_parquet(path["incumbent"], columns=[*ID, "w1_e_m1_2q"])
    if not w1.select(ID).equals(control.select(ID)):
        raise ValueError("family-OOF incumbent loss table differs from the frozen control candidates")

    q = labels(data, meta, bags)
    late = pl.read_parquet(path["delta_rows"])
    support_only = support(q, control, mixed, extra).select(late.columns[:-1]).sort("bag_id")
    if (len(q) != N_W1 or int(q["in_470"].sum()) != N_ISSUED
            or not support_only.equals(late.drop("rr_delta").sort("bag_id"))
            or not late["rr_delta"].is_between(0., 1.).fill_null(False).all()
            or late.filter((~pl.col("gained") | (pl.col("control_hit") & pl.col("changed"))) & (pl.col("rr_delta") != 0)).height
            or late.filter(pl.col("changed") & pl.col("control_hit")).height
            or abs(late["rr_delta"].mean() - exact["config"]["w1"]["paired_mrr25"]["delta"]) > 1e-12):
        raise ValueError("sealed injection gains differ from the complete exact-key replay")
    explain = (control.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
               .with_columns(is_true=pl.col("key") == pl.col("truth_key"))
               .join(scored.select(*ID, stage3_rr="score"), on=ID, validate="1:1")
               .join(w1.rename({"w1_e_m1_2q": "incumbent_rr"}), on=ID, validate="1:1"))
    per = (expected_rr(late, explain, ("stage3_rr", "incumbent_rr"))
           .join(predicted, on="qid", validate="1:1").sort("qid"))
    archived = held["baseline_rankings"]["primary"]["mrr_at_25_expected_ties"]["w1_e_m1_2q"]
    if abs(per["incumbent_rr"].mean() - archived) > 1e-12:
        raise ValueError("the exact expected-tie incumbent baseline changed")
    return per, path


def policies(per: pl.DataFrame) -> np.ndarray:
    p = per["p_absent"].to_numpy()
    finite = np.isfinite(p)
    keep = [finite & (p >= threshold) for threshold in THRESHOLDS]
    # qid resolves equal probabilities reproducibly and without late-label conditions.
    ids = np.flatnonzero(finite)
    order = ids[np.lexsort((per["qid"].to_numpy()[ids], -p[ids]))]
    for percent in BUDGET_PERCENT:
        route = np.zeros(len(per), bool)
        route[order[:len(per) * percent // 100]] = True
        keep.append(route)
    return np.column_stack([*keep, np.ones(len(per), bool)])


def policy_stats(q: pl.DataFrame, selected: np.ndarray) -> dict:
    n = len(q)
    if not n:
        raise ValueError("policy reporting needs its full signed denominator")
    issued = q["in_470"].to_numpy()
    hits = q["control_hit"].to_numpy()
    delta = q["rr_delta"].to_numpy()
    base = q["stage3_rr"].to_numpy()
    observed, unknown = selected & issued, selected & ~issued
    known_sum = float(delta[observed].sum())
    unknown_previous_sum = float(base[unknown].sum())
    bounds = [(known_sum - unknown_previous_sum) / n, (known_sum - unknown_previous_sum + unknown.sum()) / n]
    return {
        "queries": n, "triggered": int(selected.sum()), "known_470": int(observed.sum()),
        "offscreen_unknown": int(unknown.sum()), "offscreen_control_absent": int((unknown & ~hits).sum()),
        "false_requests_control_truth_present": int((selected & hits).sum()),
        "known_no_top25_gain": int((observed & (delta == 0.)).sum()),
        "known_new_support": int(q["gained"].to_numpy()[observed].sum()),
        "known_top25_gains": int((observed & (delta > 0)).sum()),
        "observed_replay_lift": known_sum / n, "partial_extension_lift_bounds": bounds,
    }


def report(q: pl.DataFrame, routing: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    observed = q["in_470"].to_numpy()
    rows = []
    names = [*(f"p_ge_{p:g}" for p in THRESHOLDS), *(f"budget_{n}pct" for n in BUDGET_PERCENT), "request_all"]
    for name, selected in zip(names, routing.T, strict=True):
        rows.append({"policy": name, "w1": policy_stats(q, selected),
                     "w1_470": policy_stats(q.filter("in_470"), selected[observed])})
    parts = {"all": q, "outside_470": q.filter(~pl.col("in_470")), "w1_470": q.filter("in_470")}
    correlations = {}
    for label, group in parts.items():
        p = group.filter(pl.col("p_absent").is_finite())
        rho = {}
        for col in ("stage3_rr", "incumbent_rr", "rr_delta"):
            target = p[col].to_numpy() if col == "rr_delta" else 1. - p[col].to_numpy()
            rho[col] = (None if p["p_absent"].n_unique() < 2 or np.all(target == target[0])
                        else float(spearmanr(p["p_absent"].to_numpy(), target).statistic))
        correlations[label] = {"finite_probabilities": len(p), "rho": rho,
                               "stage3_mrr25": group["stage3_rr"].mean(), "incumbent_mrr25": group["incumbent_rr"].mean(),
                               "control_truth_absent": int((~group["control_hit"]).sum())}
    return {"policies": rows, "correlations": correlations}


def replay(data: Path, gate: Path, out: Path) -> dict:
    with usage.Scope() as tracking:
        q, paths = _inputs(data, gate)
        routing = policies(q)
        summary = report(q, routing)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        q.write_parquet(dest / "per-query.parquet")
        policies_table = pl.DataFrame({"qid": q["qid"]} |
                                      {row["policy"]: selected for row, selected in zip(summary["policies"], routing.T, strict=True)})
        policies_table.write_parquet(dest / "routing.parquet")
        meta = receipt.receipt(paths, {"format": FORMAT, "cutoff": TOP, "request": "sealed baseline p_absent only",
                                       "uses_post_injection_p_absent": False, "tuning": False, "usage": tracking.report(),
                                       **summary})
        meta["outputs"] = {f.name: receipt.file_digest(f) for f in dest.iterdir()}
        receipt.write(dest / "replay.json", meta)
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="phase", required=True)
    baseline = commands.add_parser("stage")
    read = commands.add_parser("read")
    read.add_argument("--gate", type=Path, required=True)
    for cmd in (baseline, read):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    if a.phase == "stage":
        print(stage_gate(a.data.resolve(), a.out.resolve()), flush=True)
        return
    report = replay(a.data.resolve(), a.gate.resolve(), a.out.resolve())
    print(report["correlations"], flush=True)
    for row in report["policies"]:
        print(row, flush=True)


if __name__ == "__main__":
    main()
