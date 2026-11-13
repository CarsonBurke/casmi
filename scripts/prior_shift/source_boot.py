"""Source-fit uncertainty of `casmi.prior_shift` (CPU): each replicate refits the cross-fitted calibration and
the source mass with Poisson(1) weights per eval query (`simulate.System(source_boot=...)`), then on each
scenario population measures, separately, the calibration's effect (calibrated θ = 0 minus raw, on the whole
population) and the tilt's (adapted minus calibrated, the tilt fitted on N served draws at `--ridge` with
serving's fallback rule, scored on the whole population; `--draws` fits per replicate).

Writes <dir>/source_boot_<system>_<variant>.parquet and prints per-scenario mean and 5-95 % range.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import DIR, System, instance_meta, scenarios, truth_levels  # noqa: E402

from casmi.prior_shift import DEFAULT_FACTORS, Patterns, falls_back, fit_shift  # noqa: E402

SCENARIOS = ("none", "c3_heavy", "nonmember_0.5", "e180_0.3", "e180_0.5", "e180_0.5_nonmember")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--variant", choices=["bias", "temp"], default="bias")
    ap.add_argument("--ridge", type=float, required=True)
    ap.add_argument("--boots", type=int, default=12)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    patterns = Patterns(DEFAULT_FACTORS)
    q = pl.read_parquet(DIR / "queries.parquet")
    rng = np.random.default_rng(1)
    out = []
    for b in range(args.boots):
        sys_b = System(args.system, patterns, q, bias=args.variant == "bias", source_boot=rng)
        meta = instance_meta(q, sys_b)
        every = np.arange(len(sys_b.ids))
        for scen, wt in scenarios(meta, truth_levels(sys_b), patterns.factors).items():
            if scen not in SCENARIOS:
                continue
            tilt = []
            for _ in range(args.draws):
                idx = rng.choice(len(wt), size=args.n, replace=True, p=wt)
                sh = fit_shift(sys_b.mass[idx], sys_b.null[idx], sys_b.cal_x, args.ridge)
                adapted = sys_b.raw_rr if falls_back(sh) else sys_b.rr(every, sh.theta)
                tilt.append(float(wt @ adapted - wt @ sys_b.cal_rr))
            out.append({"system": args.system, "variant": args.variant, "boot": b, "scenario": scen,
                        "cal_raw": float(wt @ sys_b.cal_rr - wt @ sys_b.raw_rr), "tilt": float(np.mean(tilt)),
                        "null_est": float(wt @ sys_b.null), "null_true": float(wt @ (sys_b.truth_code < 0))})
        print(f"boot {b} done", flush=True)
    df = pl.DataFrame(out)
    df.write_parquet(DIR / f"source_boot_{args.system}_{args.variant}.parquet")
    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    print(df.group_by("scenario").agg(
        *(e for c in ("cal_raw", "tilt") for e in (pl.col(c).mean().alias(c), pl.col(c).quantile(.05).alias(f"{c}_p05"),
                                                     pl.col(c).quantile(.95).alias(f"{c}_p95"))),
        pl.col("null_est").mean(), pl.col("null_true").mean()).sort("scenario"))


if __name__ == "__main__":
    main()
