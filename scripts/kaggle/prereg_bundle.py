"""Pre-registered public-board prediction for the S2o-nbL bundle (casmi-w1-writer v5) against .510.

The new submission differs from .510 in two places: stage 2 (S2o-nbL + 2q in place of W1's frozen stage 2 + 2q) and
the writer stage (slot_fill place_v3 in place of .510's INSERT rule). Writer's rebuild on bench v3 dev
(`data/tmp/writer_20261121/s2o_slotfill/per_query.parquet`) carries both on the same harness, per query:
  - `rr_w1_release`: W1's stage 2 fused with 2q, c2's writes inserted by the INSERT rule. That is .510's list; it is
    checked here against the exact .510 replay that `lb_power` pairs against.
  - `rr_s2o_release`: the same release on S2o-nbL's out-of-fold score.
  - `rr_A_lopo`: slot_fill place_v3 on S2o-nbL's score and release rank (read A), panel held out.
So the paired change is d = rr_A_lopo - rr510, the sum of the stage-2 swap (s2o_release - w1_release) and slot_fill
(A_lopo - s2o_release). The shipped S2o-nbL trained on 2,557 held rows the strict exclusion forbids, so its dev
reads overstate the strict model; omni-full's guarded refit puts that at -.0047 [-.0093, -.0009] on board mix.
The overstatement applies to the stage-2 swap and is added as a shift with its own uncertainty.

Calibration, as in the earlier board pre-registrations: offline per-query deltas, read per pool and at the hidden
population's posterior mix, anchored on the observed .510 through `lb_power`'s transfer fit (public = k x offline;
k = .23 +- .16 for near-incumbent arms, about .72 over all 23 arms), with the board's paired noise from the
per-query d over 133 draws, plus run-to-run jitter.

    python scripts/kaggle/prereg_bundle.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from lb_power import DATA, N_BOARD, load, mixes, paired  # noqa: E402

WRITER = DATA / "tmp/writer_20261121/s2o_slotfill/per_query.parquet"
INCUMBENT = 0.510
GUARD, GUARD_LO, GUARD_HI = -0.0047, -0.0093, -0.0009  # omni-full, guarded minus shipped S2o-nbL, board mix, 95%
K_NEAR, K_NEAR_SD, K_LARGE, K_LARGE_SD = 0.23, 0.16, 0.72, 0.10
JITTER_SD = 0.002  # run-to-run, identical code (rehearsal)
POSTERIOR = {"e180": 0.14, "pub": 0.43, "np": 0.43}  # population_posterior.py, np_head .390; pub/np split is its prior
DRAWS = 200_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261121/prereg_bundle")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, _ = load()
    writer = pl.read_parquet(WRITER).select(
        qid=pl.col("query_id").cast(pl.UInt32), w_cls="cls", w1_release="rr_w1_release",
        s2o_release="rr_s2o_release", s2o_no_insert="rr_s2o_2q_no_insert", A_lopo="rr_A_lopo", A_folds="rr_A")
    frame = df.select("qid", "pool", "cls", "judge_weight", "rel510").join(writer, on="qid", how="left", validate="1:1")
    assert frame["w1_release"].null_count() == 0
    agree = float(np.mean(np.isclose(frame["w1_release"], frame["rel510"])))
    print(f"writer's W1 release equals the .510 replay on {agree:.4f} of queries; "
          f"mean {frame['w1_release'].mean():.4f} vs {frame['rel510'].mean():.4f}")

    w_all = mixes(frame)
    pool_w = {p: w_all[p] for p in POSTERIOR}
    w_all["posterior"] = sum(POSTERIOR[p] * pool_w[p] for p in POSTERIOR)
    rel = frame["rel510"].to_numpy()
    parts = {"total": frame["A_lopo"].to_numpy() - rel,
             "stage2_swap": frame["s2o_release"].to_numpy() - frame["w1_release"].to_numpy(),
             "slot_fill": frame["A_lopo"].to_numpy() - frame["s2o_release"].to_numpy(),
             "harness": frame["w1_release"].to_numpy() - rel}
    rows = [{"part": part, "mix": mix, **paired(d, w)} for part, d in parts.items() for mix, w in w_all.items()]
    table = pl.DataFrame(rows)
    table.write_csv(args.out / "parts.csv")

    # Per-pool, per-class cells for the record (no mixing).
    cells = (frame.with_columns(**{p: pl.Series(d) for p, d in parts.items()}).group_by("pool", "cls")
             .agg(pl.len().alias("queries"), *[pl.col(p).mean() for p in parts]).sort("pool", "cls"))
    cells.write_csv(args.out / "cells.csv")

    # Prediction: offline delta at the posterior mix, plus the guard shift, through each transfer basis; the
    # interval draws the offline delta (query SE), the guard, k, the board's paired noise and jitter.
    post = paired(parts["total"], w_all["posterior"])
    se_offline = float(np.sqrt(np.sum(w_all["posterior"] ** 2 * (parts["total"] - post["delta"]) ** 2)))
    guard_sd = (GUARD_HI - GUARD_LO) / (2 * 1.96)
    rng = np.random.default_rng(20261121)
    bases = {}
    for name, (k, k_sd) in {"near": (K_NEAR, K_NEAR_SD), "large": (K_LARGE, K_LARGE_SD)}.items():
        offline = rng.normal(post["delta"], se_offline, DRAWS) + rng.normal(GUARD, guard_sd, DRAWS)
        public = (rng.normal(k, k_sd, DRAWS) * offline + rng.normal(0, post["sd_public"], DRAWS)
                  + rng.normal(0, JITTER_SD, DRAWS))
        lo, mid, hi = np.quantile(public, [0.05, 0.5, 0.95])
        bases[name] = {"k": k, "offline": post["delta"] + GUARD, "public_delta": float(mid),
                       "public_90": [float(lo), float(hi)], "lb": INCUMBENT + float(mid),
                       "lb_90": [INCUMBENT + float(lo), INCUMBENT + float(hi)]}
    pooled = np.concatenate([
        rng.normal(rng.normal(k, ks, DRAWS) * (rng.normal(post["delta"], se_offline, DRAWS)
                                               + rng.normal(GUARD, guard_sd, DRAWS)),
                   np.hypot(post["sd_public"], JITTER_SD))
        for k, ks in ((K_NEAR, K_NEAR_SD), (K_LARGE, K_LARGE_SD))])
    lo, mid, hi = np.quantile(pooled, [0.05, 0.5, 0.95])
    result = {"incumbent": INCUMBENT, "offline_posterior_mix": post["delta"], "offline_se": se_offline,
              "guard": [GUARD, GUARD_LO, GUARD_HI], "sd_public": post["sd_public"], "touched": post["touched"],
              "bases": bases, "point": INCUMBENT + float(mid), "lb_90": [INCUMBENT + float(lo), INCUMBENT + float(hi)],
              "posterior_mix": POSTERIOR, "n_board": N_BOARD, "harness_agreement": agree}
    (args.out / "prereg.json").write_text(json.dumps(result, indent=1) + "\n")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=220, float_precision=4):
        print(table.select("part", "mix", "delta", "touched", "help_share", "hurt_share", "sd_public"))
        print(cells)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
