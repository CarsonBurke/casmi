from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import bench_f0, perturb
from casmi.pipeline.crossfit.inference import InferenceAssets, ReferenceMask
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--subset", choices=("panel_f0_tims_np", "panel_f1_tims_np", "c2_np_bench_f0", "ext_bench_f0"), default="panel_f0_tims_np")
    ap.add_argument("--arm", choices=("all", "class"), default=None)
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--bags", type=Path, default=None)
    ap.add_argument("--remove-rows", type=Path, default=None)
    ap.add_argument("--max-bags", type=int, default=None)
    ap.add_argument("--perturbations", nargs="+", default=list(perturb.DEFAULT_PERTURBATIONS))
    ap.add_argument("--ref-issued", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--budget-minutes", type=float, default=180.0)
    ap.add_argument("--non-strict", action="store_true")
    ap.add_argument("--allow-fold-mismatch", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if (a.test is None) != (a.bags is None):
        raise ValueError("--test and --bags must be provided together")

    cfg = PipelineConfig.load(a.bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    fold_audit_flags: list[str] = []
    if a.test is None:
        inferred_fold = 1 if a.subset == "panel_f1_tims_np" else 0
        fold_audit_flags = bench_f0.enforce_bundle_fold(
            a.bundle, inferred_fold, cfg, allow_mismatch=a.allow_fold_mismatch
        )
    assets = InferenceAssets.load(a.bundle, a.static_root, cfg, device_name=a.device, strict=not a.non_strict)

    if a.test is not None and a.bags is not None:
        bags_df = pl.read_parquet(a.bags)
        df = pl.read_parquet(a.test)
        if a.remove_rows is not None or a.arm is not None:
            rem_rows = np.load(a.remove_rows) if a.remove_rows is not None else None
            eff_arm_custom = a.arm if a.arm is not None else "all"
            rem_keys = perturb.removed_keys_for_bags(bags_df, arm=eff_arm_custom)
            mask = ReferenceMask(removed_rows=rem_rows, removed_keys=rem_keys or None)
        else:
            mask = None
        if a.max_bags is not None and a.max_bags < bags_df.height:
            bags_df = bags_df.head(a.max_bags)
            want = set(bags_df["molecule_id"].cast(pl.String).to_list())
            df = df.filter(pl.col("molecule_id").cast(pl.String).is_in(list(want)))
        batches = [(df, mask)]
    else:
        eff_arm = a.arm if a.arm is not None else ("class" if a.subset in ("panel_f0_tims_np", "panel_f1_tims_np") else "all")
        batches, bags_df = perturb.load_subset(a.subset, arm=eff_arm, max_bags=a.max_bags)

    ref_issued = pl.read_parquet(a.ref_issued) if a.ref_issued is not None else None
    out = perturb.run_perturbation_suite(
        batches,
        bags_df,
        assets,
        cfg,
        perturbations=tuple(a.perturbations),
        ref_issued=ref_issued,
        strict=not a.non_strict,
        draws=a.draws,
        budget_minutes=a.budget_minutes,
    )
    if fold_audit_flags:
        out["flags"] = list(out.get("flags", [])) + list(fold_audit_flags)

    hdr = f"{'perturbation':18s} | {'RR':>6s} {'SE':>6s} {'top1':>5s} {'h25':>5s} | {'dClean':>7s} {'CI95':>17s} | {'ms/q':>7s} {'eSh':>3s} {'fb':>2s}"
    print(hdr)
    print("-" * len(hdr))
    for name, st in out["perturbations"].items():
        rr_s = f"{st['rr']:6.4f}" if st["rr"] is not None else "   n/a"
        se_s = f"{st['se']:6.4f}" if st["se"] is not None else "   n/a"
        if st["vs_clean"] is not None and st["vs_clean"]["delta"] is not None:
            vc = st["vs_clean"]
            d_s = f"{vc['delta']:+7.4f}"
            if vc["ci95"][0] is not None and vc["ci95"][1] is not None:
                ci_s = f"[{vc['ci95'][0]:+.4f},{vc['ci95'][1]:+.4f}]"
            else:
                ci_s = " " * 17
        else:
            d_s = " (base)"
            ci_s = " " * 17
        ms_q = st["wall"]["ms_per_query"]
        ms_s = f"{ms_q:7.1f}" if ms_q is not None else "    n/a"
        esh = "T" if st["resolved_electron_shift"] else "F"
        print(
            f"{name:18s} | {rr_s} {se_s} {st['top1']:5.3f} {st['hit25']:5.3f} | "
            f"{d_s} {ci_s} | {ms_s} {esh:>3s} {st['n_fallbacks']:2d}"
        )

    wc = out["wall_clean"]
    if wc is not None and wc["ms_per_query"] is not None:
        print(
            f"\nClean wall-time: {wc['elapsed_s']:.2f}s for {wc['n_queries']} queries "
            f"({wc['ms_per_query']:.1f} ms/q -> {wc['projected_5k_minutes']:.1f} min / 5000 queries)"
        )
    if out["parity"] is not None:
        pa = out["parity"]
        print(
            f"Serve-vs-eval parity ({pa['shared_mols']}/{pa['expected_mols']} mols, "
            f"miss_pred={pa['missing_in_pred']} miss_ref={pa['missing_in_ref']}): "
            f"top1={pa['top1_match_rate']} top5={pa['top5_exact_rate']} "
            f"top25_exact={pa['top25_exact_rate']} jac25={pa['mean_jaccard_at_25']}"
        )
    print("Flags:", ", ".join(out["flags"]) if out["flags"] else "NONE")

    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(perturb.json_sanitize(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
