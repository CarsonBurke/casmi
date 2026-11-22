"""Size the floor probe: .510's answers only on queries whose spectra look floored, the rest blank (CPU only).

A detection floor at tau (every peak below tau of the base peak dropped) leaves every scan's minimum relative
intensity at or above tau, so a query whose every scan has min >= t (t <= tau) passes the mask whatever its
chemistry. Unfloored acquisitions pass only when they are naturally sparse. The probe is then

    probe = phi * R_f + (1 - phi) * p0 * R_0

phi: the board's floored share (what the probe reads); p0, R_0: the natural pass rate and .510's mean RR inside the
mask on unfloored queries (eval's, by pool; the corpus store holds each scan's strongest 512 peaks, so its scan
minimum is at or above the raw one and p0 here is an upper bound on the raw-column pass rate the notebook would see);
R_f: .510's RR on floored queries, eval's mean RR less the floor's cost (omni2: ~.02 at 1% on W1).

For each mask rule (every scan's min >= .1% / .5% / 1%, and a peak-count rule, median peaks per scan <= 50) this
reports p0 and R_0 by pool, and the probe's prediction, board SD (per-query moments / sqrt 133) and separations for
phi in {0, .1, .25, .5, 1}, with the unfloored stratum at eval's pub mix and at the e180 mix.

    python scripts/kaggle/floor_probe.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
RR = DATA / "tmp/toys_20261119/astra/challenge_native_sim/binding/joint_incumbents_2750/queried.parquet"
N_BOARD = 133
FLOOR_COST = 0.02
PHIS = (0.0, 0.1, 0.25, 0.5, 1.0)
MIN_RULES = (0.001, 0.005, 0.01)
PEAK_RULE = 50


def scan_stats(spectra: pl.Series) -> pl.DataFrame:
    """Per query: the smallest and median scan minimum relative intensity, and median positive peaks per scan."""
    store = DATA / "corpus/spectra_store"
    off = np.load(store / "peak_off.npy", mmap_mode="r")
    inten = np.load(store / "intensity.npy", mmap_mode="r")
    worst, median, peaks = [], [], []
    for ids in spectra.to_list():
        mins, counts = [], []
        for i in ids:
            v = np.asarray(inten[off[i]:off[i + 1]], dtype=np.float64)
            v = v[np.isfinite(v) & (v > 0)]
            if len(v):
                mins.append(v.min() / v.max())
                counts.append(len(v))
        worst.append(min(mins) if mins else np.nan)
        median.append(float(np.median(mins)) if mins else np.nan)
        peaks.append(float(np.median(counts)) if counts else np.nan)
    return pl.DataFrame({"min_all": worst, "min_median": median, "peaks_median": peaks})


def board(rr: np.ndarray, kept: np.ndarray, phi: float) -> dict:
    """phi of the board floored (every query kept, RR less the floor's cost), the rest the stratum's natural mask."""
    n = len(rr)
    rr_f = np.clip(rr - FLOOR_COST, 0, 1)
    values = np.concatenate([rr_f, rr * kept])
    w = np.concatenate([np.full(n, phi / n), np.full(n, (1 - phi) / n)])
    mean = float(w @ values)
    return {"phi": phi, "probe": mean, "sd": float(np.sqrt(w @ values**2 - mean**2) / np.sqrt(N_BOARD)),
            "kept_share": float(phi + (1 - phi) * kept.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/population/floor_probe.json")
    args = ap.parse_args()
    q = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "spectra"])
    rr = pl.read_parquet(RR, columns=["qid", "rr510"]).with_columns(pl.col("qid").cast(q["qid"].dtype))
    q = q.join(rr, on="qid", validate="1:1")
    df = pl.concat([q.drop("spectra"), scan_stats(q["spectra"])], how="horizontal")
    rules = {f"all_scans_min_ge_{t}": pl.col("min_all") >= t - 1e-9 for t in MIN_RULES}
    rules[f"median_peaks_le_{PEAK_RULE}"] = pl.col("peaks_median") <= PEAK_RULE
    df = df.with_columns(**{k: v.fill_null(False) for k, v in rules.items()})
    pools = [("all", df), *((p, df.filter(pl.col("pool") == p)) for p in ("pub", "np", "e180"))]
    natural = {rule: {pool: {"n": x.height, "p0": float(x[rule].mean()),
                             "rr_inside": float(x.filter(pl.col(rule))["rr510"].mean()) if x[rule].any() else None,
                             "rr_outside": float(x.filter(~pl.col(rule))["rr510"].mean()),
                             "natural_probe": float((x["rr510"] * x[rule]).mean())}
                      for pool, x in pools} for rule in rules}
    probes = {}
    for rule in rules:
        for mix in ("pub", "e180"):
            x = df.filter(pl.col("pool") == mix)
            hyps = [board(x["rr510"].to_numpy(), x[rule].to_numpy(), phi) for phi in PHIS]
            sep = {f"{a['phi']}-{b['phi']}": abs(a["probe"] - b["probe"]) / np.hypot(a["sd"], b["sd"])
                   for a, b in combinations(hyps, 2)}
            probes[f"{rule}|{mix}"] = {"hypotheses": hyps, "separation_z": sep}
    quantiles = {pool: {c: [float(x[c].drop_nans().quantile(p)) for p in (0.1, 0.5, 0.9, 0.95)]
                        for c in ("min_all", "min_median", "peaks_median")} for pool, x in pools}
    report = {"floor_cost": FLOOR_COST, "quantiles_10_50_90_95": quantiles, "natural": natural, "probes": probes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    df.write_parquet(args.out.with_suffix(".parquet"))
    print(json.dumps(report, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
