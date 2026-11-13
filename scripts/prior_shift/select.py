"""Ridge selection for `casmi.prior_shift` from `simulate.py` output only (never LB scores).

Rule, fixed before reading the simulation results:
  noise   = the SD over no-shift replicates of the raw MRR@25 of N served queries (bootstrap source and draw):
            what one 400-query leaderboard measurement of the unadapted ranker scatters by.
  (With 100 replicates the 95th percentile rests on about 5 tail points: the gate is a screen, not a proof
  of safety; its decisions near the boundary are uncertain.)
  safe    = in the no-shift scenario, for every system and the variant, the 95th percentile of the paired loss
            (raw - adapted) per replicate is at most noise / 2, and its mean at most noise / 10.
  choice  = among safe ridges, the largest mean paired gain (adapted - raw) over the shift scenarios the
            pattern bins describe only in part (equal weight per scenario and system). The pure bin
            label-shift scenarios are reported but do not select: there the model is right by construction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import DIR  # noqa: E402

PARTIAL = ("nonmember_0.5", "nonmember_0", "c3_heavy", "c3_light", "e180_0.3", "e180_0.5", "e180_0.5_nonmember")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=["A3", "P6", "W1"])
    ap.add_argument("--variant", default="bias")
    args = ap.parse_args()
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(250)
    df = pl.concat([pl.read_parquet(DIR / f"sim_{s}_{args.variant}.parquet") for s in args.systems], how="diagonal_relaxed")
    # A fit counts as failed when serving would fall back (not converged, or a tilt beyond max_tilt) or its
    # estimate is not finite; failed fits are scored as served (raw), and their rate is reported.
    df = df.filter(pl.col("variant") == args.variant).with_columns(
        gain=pl.col("adapted") - pl.col("raw"), failed=pl.col("fallback") | ~pl.col("tv_est").is_finite())
    noise = (df.filter(scenario="none", ridge=df["ridge"].min()).group_by("system").agg(noise=pl.col("raw").std()))
    none = (df.filter(scenario="none").join(noise, on="system").group_by("system", "ridge")
            .agg(pl.col("noise").first(), loss_mean=-pl.col("gain").mean(), loss_p95=(-pl.col("gain")).quantile(0.95),
                 cal_raw=(pl.col("cal") - pl.col("raw")).mean(), theta_max=pl.col("theta_max").median(),
                 failed=pl.col("failed").mean(), tv_est=pl.col("tv_est").filter(~pl.col("failed")).mean(),
                 tv_src=pl.col("tv_src").mean())
            .with_columns(safe=(pl.col("loss_p95") <= pl.col("noise") / 2) & (pl.col("loss_mean") <= pl.col("noise") / 10))
            .sort("system", "ridge"))
    print(f"variant {args.variant}: no-shift safety\n{none}")
    safe = none.group_by("ridge").agg(pl.col("safe").all()).filter("safe")["ridge"]
    per = (df.group_by("system", "scenario", "ridge")
           .agg(gain=pl.col("gain").mean(), gain_sd=pl.col("gain").std(), worse=(pl.col("gain") < 0).mean(),
                d_cal=(pl.col("adapted") - pl.col("cal")).mean(), cal_raw=(pl.col("cal") - pl.col("raw")).mean(),
                pop_em=(pl.col("pop_em") - pl.col("pop_raw")).drop_nans().mean(),
                oracle=(pl.col("pop_oracle") - pl.col("pop_raw")).drop_nans().mean(),
                failed=pl.col("failed").mean(), tv_est=pl.col("tv_est").filter(~pl.col("failed")).mean(),
                tv_src=pl.col("tv_src").mean())
           .sort("system", "scenario", "ridge"))
    print(per)
    score = (per.filter(pl.col("scenario").is_in(PARTIAL)).group_by("ridge").agg(partial_gain=pl.col("gain").mean())
             .join(per.filter(~pl.col("scenario").is_in([*PARTIAL, "none"])).group_by("ridge")
                   .agg(label_gain=pl.col("gain").mean()), on="ridge")
             .with_columns(safe=pl.col("ridge").is_in(safe.implode())).sort("ridge"))
    print(score)
    chosen = score.filter("safe").sort("partial_gain", descending=True)
    print(f"selected ridge: {chosen['ridge'][0] if chosen.height else 'none safe'}")


if __name__ == "__main__":
    main()
