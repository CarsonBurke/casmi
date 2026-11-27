"""Score all 5 sealed held panels and run full gate + W1-NP + 4-engine evaluation for Forward-v4-cascade."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.forward_v3 import report as native
from scripts.forward_v3 import score as scorer
from scripts.fwd_cascade.train import checked_endpoint
from scripts.fwd_cascade.train_disc import FORMAT as DISC_FORMAT
from scripts.fwd_cascade.train_disc import checked_disc_endpoint
from scripts.fwd_gap import fit_eval
from scripts.fwd_gap.analyze import CHECKPOINT as V31_CHECKPOINT
from scripts.fwd_gap.analyze import LEGACY, wins
from scripts.iso_unified.evaluate import paired

FORMAT = "forward-v4-cascade-held-report-v1"


def resolve_endpoint(run_dir: Path, audit: Path) -> tuple[dict, dict]:
    finish = json.loads((run_dir / "result.json").read_text())
    if finish.get("format") == DISC_FORMAT:
        return checked_disc_endpoint(run_dir, audit)
    return checked_endpoint(run_dir, audit)


def score_held(data: Path, run_dir: Path, out: Path, workers: int) -> None:
    _, stages, peaks, _ = fit_eval.registered_inputs(data, native.Inputs())
    scorer.score(
        run_dir,
        data / fit_eval.GUARD,
        stages,
        peaks,
        out,
        workers,
        endpoint_reader=resolve_endpoint,
    )


def report_held(data: Path, run_dir: Path, scores: Path, out: Path) -> dict:
    audit = data / fit_eval.GUARD
    saved, finish = resolve_endpoint(run_dir, audit)
    inputs = native.Inputs()
    with usage.Scope() as scope:
        stages = fit_eval.held_bindings(data, scores, run_dir, inputs)
        _, baseline_pairs, baseline_rr = fit_eval.read_report(data / fit_eval.REFERENCE_REPORT, inputs, V31_CHECKPOINT)
        result = native.run(data, run_dir, audit, data / fit_eval.ADMISSION, scores, stages, out, spearman_max=0.25)
        pair_rows = pl.read_parquet(out / "pair_margins.parquet")
        query_rows = pl.read_parquet(out / "query_rr.parquet")
        pairs = fit_eval.append_axis(baseline_pairs, pair_rows, native.PAIR_ID, fit_eval.PAIR_METAS, "arm")
        rr = fit_eval.append_axis(baseline_rr, query_rows, fit_eval.QUERY_ID, fit_eval.QUERY_METAS, "arm")
        summary = fit_eval.arm_metrics(pairs, rr, result)
        # Add W1 pool breakdown (Pub / NP / Enveda) against both v3.1 and legacy Fwd-v2.
        w1_clean = pairs.filter(pl.col("panel") == "w1", pl.col("both_endpoint_clean"))
        pool_breakdown = {}
        for pool in ("np", "pub", "e180"):
            sub = w1_clean.filter(pl.col("pool") == pool)
            if len(sub):
                p_v31 = wins(sub[fit_eval.LL].to_numpy())
                p_arm = wins(sub["arm"].to_numpy())
                p_v2 = wins(sub[LEGACY].to_numpy())
                fam = sub["family_component"].to_numpy()
                pool_breakdown[pool] = {
                    "pairs": len(sub),
                    "v31": float(p_v31.mean()),
                    "arm": float(p_arm.mean()),
                    "v2": float(p_v2.mean()),
                    "arm_minus_v31": paired(p_arm - p_v31, fam),
                    "arm_minus_v2": paired(p_arm - p_v2, fam),
                }
        summary["w1_pool_breakdown"] = pool_breakdown
        result["format"] = FORMAT
        result["model"] = saved["config"]["model"]
        result["optimizer"] = saved["config"]["optimizer"]
        result["cascade_summary"] = summary
    result["usage"] = scope.report()
    result["inputs"].update(inputs.digests)
    receipt.write(out / "report.json", result)
    print(json.dumps(summary, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", type=Path, default=Path("data"))
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=2)

    r = sub.add_parser("report")
    r.add_argument("--data", type=Path, default=Path("data"))
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--scores", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "score":
        score_held(args.data, args.run, args.out, args.workers)
    else:
        report_held(args.data, args.run, args.scores, args.out)


if __name__ == "__main__":
    main()
