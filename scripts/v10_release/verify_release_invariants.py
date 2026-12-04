"""CLI for the two-tier CASMI pre-submit & Kaggle receipt invariant checker.

Exit code:
  - ``0``: All Tier-1 structural / contract invariants PASS (Tier-2 warnings & incumbent diff are still printed).
  - ``1``: One or more Tier-1 structural / contract invariants FAILED (hard bug / contract violation).

Examples:
  python scripts/v10_release/verify_release_invariants.py \\
      --receipt data/tmp/v106_clean_fusion_20261203/kaggle_out_v2/v10_stage_receipt.json

  python scripts/v10_release/verify_release_invariants.py \\
      --benchmark-report data/tmp/v11_unify_20261203/fit_eval/v11_unify_gate_report.json \\
      --arm arm1b_cf_6m \\
      --dataset-dir data/kaggle/casmi-v10-release
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from casmi.v10_native.release_gate import (
    V8_RELEASE_INCUMBENT,
    ReleaseGateReport,
    check_benchmark_report,
    check_stage_receipt,
    check_staged_dataset,
    check_submission_csv,
)


def _load_ledger_events(path: Path) -> list[dict]:
    out: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", type=Path, default=None, help="Kaggle stage receipt JSON (v10_stage_receipt.json)")
    ap.add_argument("--ledger", type=Path, default=None, help="Optional Kaggle ledger.jsonl for fallback audit")
    ap.add_argument("--dev-eval", action="store_true", help="Check dev/eval mode (expects quarantine=True instead of False)")
    ap.add_argument("--submission", type=Path, default=None, help="Path to submission.csv")
    ap.add_argument("--sample", type=Path, default=None, help="Path to sample_submission.csv (required with --submission)")
    ap.add_argument("--scored-slate", type=Path, default=None, help="Optional scored_slate.parquet for hyp@1/5/25 diagnostic")
    ap.add_argument("--queries", type=Path, default=None, help="Optional test queries.parquet (used with --scored-slate)")
    ap.add_argument("--benchmark-report", type=Path, default=None, help="Multi-channel benchmark report JSON")
    ap.add_argument("--arm", type=str, default=None, help="Arm name inside multi-arm benchmark report")
    ap.add_argument("--dataset-dir", type=Path, default=None, help="Staged Kaggle dataset directory to audit")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip full-file SHA-256 hashing on --dataset-dir")
    ap.add_argument("--incumbent-receipt", type=Path, default=None, help="Optional incumbent stage receipt JSON for pi_p50 reference")
    ap.add_argument("--expected-rows", type=int, default=None, help="Optional expected row count in receipt")
    ap.add_argument("--max-vram-gib", type=float, default=None, help="Optional hard VRAM contract ceiling (GiB)")
    ap.add_argument("--max-wall-min", type=float, default=None, help="Optional hard stage wall contract ceiling (min)")
    ap.add_argument("--workers", type=int, default=4, help="Workers for RDKit metric_key verification")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to save structured JSON report")
    args = ap.parse_args(argv)

    if not any((args.receipt, args.submission, args.benchmark_report, args.dataset_dir)):
        ap.error("Provide at least one of --receipt, --submission, --benchmark-report, or --dataset-dir")

    prod_mode = not bool(args.dev_eval)
    inc_pi50 = V8_RELEASE_INCUMBENT["kaggle_pi_p50"]
    if args.incumbent_receipt is not None:
        inc_rec = json.loads(args.incumbent_receipt.read_text())
        inc_dec = inc_rec.get("decision") or {}
        if isinstance(inc_dec, dict):
            if isinstance(inc_dec.get("v12_common_key"), dict):
                inc_dec = inc_dec["v12_common_key"]
            elif isinstance(inc_dec.get("v11_unify"), dict):
                inc_dec = inc_dec["v11_unify"]
            if isinstance(inc_dec.get("pi_p50"), (int, float)):
                inc_pi50 = float(inc_dec["pi_p50"])

    combined = ReleaseGateReport()

    if args.receipt is not None:
        rec_data = json.loads(args.receipt.read_text())
        ledger_evs = _load_ledger_events(args.ledger) if args.ledger is not None and args.ledger.is_file() else None
        combined.merge(
            check_stage_receipt(
                rec_data,
                production_mode=prod_mode,
                incumbent_pi_p50=inc_pi50,
                max_vram_gib=args.max_vram_gib,
                max_wall_min=args.max_wall_min,
                expected_rows=args.expected_rows,
                ledger_events=ledger_evs,
            )
        )

    if args.submission is not None:
        if args.sample is None:
            ap.error("--sample is required when --submission is provided")
        combined.merge(
            check_submission_csv(
                args.submission,
                args.sample,
                workers=args.workers,
                scored_slate_path=args.scored_slate,
                queries_path=args.queries,
            )
        )

    if args.benchmark_report is not None:
        bench_data = json.loads(args.benchmark_report.read_text())
        combined.merge(check_benchmark_report(bench_data, arm_name=args.arm))

    if args.dataset_dir is not None:
        combined.merge(
            check_staged_dataset(
                args.dataset_dir,
                verify_sha256=not bool(args.skip_sha256),
                production_mode=prod_mode,
            )
        )

    print(combined.format_report(), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(combined.to_dict(), indent=2) + "\n")

    return 0 if combined.passed else 1


if __name__ == "__main__":
    sys.exit(main())
