"""Board probes that estimate hidden-population parameters, sized on the archived eval reads (CPU only).

Each probe is a variant of the .510 kernel's output whose score, read against .510, measures one property of the
hidden public set rather than a method's merit. Three kinds:

  - query mask: .510 lists on a runtime-observable subset of queries, the fallback elsewhere (the NP-head probe);
  - row mask: every .510 list kept at its positions, but rows lacking a runtime property replaced by placeholders
    that are never a truth, so probe(P) + probe(not P) = .510 exactly and the score is the .510 credit carried by
    truths that have P (a matching row has the truth's own identity, hence its catalogue flags);
  - rank band: only the .510 list's first answer (top1: the board's hit@1, with ranks 2-25 as .510 minus it), or the
    fused ranking's ranks 26-50 / 51-75 (truths in the pool but just out of reach).

For each probe: the eval prediction per source mix, its board SD (per-query SD / sqrt(133)), and for the depth probe the
two readings of the board's deficit against eval that the critic's mixture fit cannot separate:
  Z  a zero stratum (truths with no catalogue rank: absent, wrong formula, unreadable input), every probe scaled by
     the same factor;
  U  a ranking deficit: every listed truth is demoted at random, its parameter fitted so that the fused top-25 RR falls
     by the same factor, which moves credit from ranks 1-25 into ranks 26-50. Two shapes: geometric (r + X, X
     geometric with mean m; a few confusable rivals more per query) and multiplicative (r * exp(s|N(0,1)|), rounded;
     the same proportional loss at every depth).

    python scripts/kaggle/population_probes.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import erfinv

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ASTRA = DATA / "tmp/toys_20261119/astra"
N_BOARD = 133
BOARD = 0.510
PROTONATED = {"[M+H]+", "[M-H]-"}


def load() -> pl.DataFrame:
    queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet",
                              columns=["qid", "pool", "cls", "judge_weight", "formula", "w1_formula"])
    rr = pl.read_parquet(ASTRA / "challenge_native_sim/binding/joint_incumbents_2750/queried.parquet",
                         columns=["qid", "rr510"])
    rows = pl.scan_parquet(DATA / "eval_lists/v1/rows.parquet")
    truth = (rows.filter(pl.col("is_true"))
             .group_by("qid")
             .agg(fused_rank=pl.col("incumbent_rank").filter(pl.col("source") == "listed").min(),
                  truth_pubchem=pl.col("in_pubchem").fill_null(False).any(),
                  truth_library=pl.col("in_library").fill_null(False).any())
             .collect())
    # Runtime formula confidence: the gap between the best fused score in W1's first formula and in its second.
    best = (rows.filter(pl.col("source") == "listed")
            .group_by("qid", "formula").agg(top=pl.col("weight2_score").max())
            .sort("qid", "top", descending=[False, True])
            .group_by("qid", maintain_order=True)
            .agg(margin=(pl.col("top").first() - pl.col("top").get(1, null_on_oob=True)).fill_null(np.inf))
            .collect())
    scans = pl.read_parquet(DATA / "bench/v3/dev/scans.parquet", columns=["adduct"])["adduct"].to_list()
    off = np.load(DATA / "bench/v3/dev/scan_off.npy")
    protonated = [bool(set(scans[off[i]:off[i + 1]]) & PROTONATED) for i in range(len(off) - 1)]
    df = (queries.join(rr, on="qid", validate="1:1")
          .join(truth, on="qid", how="left", validate="1:1")
          .join(best, on="qid", how="left", validate="1:1")
          .with_columns(protonated=pl.Series(protonated),
                        formula_ok=(pl.col("formula") == pl.col("w1_formula")).fill_null(False),
                        truth_pubchem=pl.col("truth_pubchem").fill_null(False),
                        truth_library=pl.col("truth_library").fill_null(False)))
    assert df.height == 2750 and len(protonated) == 2750
    return df


def mixes(df: pl.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for pool in ("pub", "np", "e180"):
        w = (df["pool"] == pool).to_numpy().astype(float)
        out[pool] = w / w.sum()
    out["eval_uniform"] = np.full(df.height, 1 / df.height)
    jw = df["judge_weight"].fill_null(0.0).to_numpy()
    out["native_judge"] = jw / jw.sum()
    return out


def depth_rr(rank: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """RR of a list holding fused ranks lo..hi (one-based) for a truth at fused rank `rank` (NaN: not listed)."""
    r = np.nan_to_num(rank, nan=np.inf)
    return np.where((r >= lo) & (r <= hi), 1.0 / np.maximum(r - lo + 1, 1), 0.0)


DRAWS = 256


def demoted(rank: np.ndarray, shape: str, param: float, noise: np.ndarray) -> np.ndarray:
    """Draws x queries of demoted fused ranks; `noise` is a fixed Uniform(0,1) array so the fit is smooth in `param`."""
    r = rank[None, :]
    if shape == "geometric":
        q = param / (1 + param)  # mean param
        return r + (np.floor(np.log(noise) / np.log(q)) if q > 0 else 0.0)
    half_normal = np.sqrt(2) * erfinv(noise)
    return np.maximum(np.rint(r * np.exp(param * half_normal)), 1.0)


def fit_shape(rank: np.ndarray, w: np.ndarray, target: float, shape: str, noise: np.ndarray) -> float:
    """The demotion parameter whose expected fused top-25 RR (weights w) equals `target`, by bisection on a smooth
    expectation (common random numbers)."""
    def top(param: float) -> float:
        return float(w @ depth_rr(demoted(rank, shape, param, noise), 1, 25).mean(0))
    lo, hi = 0.0, 1.0
    while top(hi) > target:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if top(mid) > target else (lo, mid)
    return (lo + hi) / 2


def read(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    mean = float(w @ x)
    return mean, float(np.sqrt(max(w @ x**2 - mean**2, 0.0)) / np.sqrt(N_BOARD))


def absent_map(df: pl.DataFrame, rank: np.ndarray, w: np.ndarray, noise: np.ndarray, absent_credit: float,
               shares=np.arange(0.0, 0.61, 0.05), present_zero=(0.0, 0.1, 0.2, 0.3)) -> list[dict]:
    """The top1 probe's prediction over the hidden absent share a and a zero share z of the present truths (wrong
    formula, unreadable input, a present truth ranked past every list), given the board's absent credit (the
    rows_not_pubchem probe, a * RR_absent) and .510. The scored present truths carry .510 - absent_credit =
    (1 - a)(1 - z) RR_p, so each (a, z) fixes RR_p; one below eval's present RR is a ranking deficit (geometric demotion
    fitted to it, present truths only), one above it is not reachable. a < absent_credit would need RR_absent > 1 and
    is left out; `rr_absent` is what each a implies, against eval's. Absent truths keep eval's hit@1/MRR ratio for
    them. `sd_given_credit` is top1's board SD once .510 and rows_not_pubchem are read (eval moments, linear
    conditioning)."""
    present = df["truth_pubchem"].to_numpy()
    rr, hit = depth_rr(rank, 1, 25), depth_rr(rank, 1, 1)
    wp, wa = w * present, w * ~present
    rp_eval = float(wp @ rr / wp.sum())
    ra_eval = float(wa @ rr / wa.sum())
    ratio_absent = float(wa @ hit / (wa @ rr))
    cov = np.cov(np.stack([hit, rr, rr * ~present]), aweights=w)  # top1 given .510 and the absent credit
    sd_given = float(np.sqrt(cov[0, 0] - cov[0, 1:] @ np.linalg.solve(cov[1:, 1:], cov[1:, 0])) / np.sqrt(N_BOARD))
    out = []
    for z in present_zero:
        for a in shares:
            if a < absent_credit:
                continue
            rp = (BOARD - absent_credit) / ((1 - a) * (1 - z))
            row = {"present_zero": z, "a": round(float(a), 2), "rr_absent": absent_credit / a if a else None,
                   "rr_absent_eval": ra_eval, "rr_present": rp, "rr_present_eval": rp_eval, "sd_given_credit": sd_given}
            if rp > rp_eval + 1e-9:
                row["top1"] = None
            else:
                m = fit_shape(rank, wp / wp.sum(), rp, "geometric", noise)
                hp = float((wp / wp.sum()) @ depth_rr(demoted(rank, "geometric", m, noise), 1, 1).mean(0))
                row |= {"demotion": m, "top1": (1 - a) * (1 - z) * hp + absent_credit * ratio_absent}
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/population")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load()
    rr = df["rr510"].to_numpy()
    fused = df["fused_rank"].cast(pl.Float64).to_numpy()
    # The truth's rank in the issued .510 list where it is there; otherwise its fused rank past the boundary (a
    # truth inside the fused 25 that writes displaced sits just past it), or unlisted (NaN).
    rank = np.where(rr > 0, np.rint(1 / np.where(rr > 0, rr, 1)), np.where(np.isnan(fused), np.nan, np.maximum(fused, 26)))
    assert np.allclose(depth_rr(rank, 1, 25), rr)
    top = rr
    margin = df["margin"].to_numpy()
    confident = margin >= np.nanmedian(margin[np.isfinite(margin)])
    probes = {
        "top1": depth_rr(rank, 1, 1),
        "depth_26_50": depth_rr(rank, 26, 50),
        "depth_51_75": depth_rr(rank, 51, 75),
        "rows_not_pubchem": rr * ~df["truth_pubchem"].to_numpy(),
        "rows_library": rr * df["truth_library"].to_numpy(),
        "queries_protonated": rr * df["protonated"].to_numpy(),
        "queries_formula_confident": rr * confident,
    }
    noise = np.random.default_rng(0).uniform(1e-12, 1 - 1e-12, (DRAWS, df.height))
    out_rows, deficit = [], {}
    for mix, w in mixes(df).items():
        e510, efused = float(w @ rr), float(w @ top)
        c = BOARD / e510  # the board's deficit against eval, as a factor
        fitted = {shape: fit_shape(rank, w, c * efused, shape, noise) for shape in ("geometric", "multiplicative")}
        deficit[mix] = {"eval_rr510": e510, "factor": c, "zero_share_Z": 1 - c, "demotion_U": fitted,
                        "fused_top25": efused, "eval_formula_ok": float(w @ df["formula_ok"].to_numpy()),
                        "eval_unlisted": float(w @ np.isnan(rank)), "eval_beyond25": float(w @ (np.nan_to_num(rank, nan=0) > 25)),
                        "protonated_share": float(w @ df["protonated"].to_numpy()),
                        "library_share": float(w @ df["truth_library"].to_numpy()),
                        "not_pubchem_share": float(w @ ~df["truth_pubchem"].to_numpy())}
        for name, x in probes.items():
            mean, sd = read(x, w)
            row = {"probe": name, "mix": mix, "eval": mean, "board_Z": c * mean, "sd": sd}
            if name == "top1" or name.startswith("depth"):
                lo = 1 if name == "top1" else int(name.split("_")[1])
                hi = 1 if name == "top1" else lo + 24
                for shape, param in fitted.items():
                    draws = depth_rr(demoted(rank, shape, param, noise), lo, hi)
                    # Board SD under U: per-query second moment over draws, as one board of 133 sees one draw each.
                    mean_u = float(w @ draws.mean(0))
                    sd_u = float(np.sqrt(max(w @ (draws**2).mean(0) - mean_u**2, 0.0)) / np.sqrt(N_BOARD))
                    spread = max(sd_u, row["sd"] * np.sqrt(c))
                    row[f"board_U_{shape[:4]}"] = mean_u
                    row[f"z_{shape[:4]}"] = (mean_u - row["board_Z"]) / spread if spread else float("nan")
            out_rows.append(row)
    # The fork the board leaves open: few absent truths and degraded catalogue ranking, or many and eval-like ranking.
    maps = []
    for mix in ("pub", "native_judge", "eval_uniform"):
        w = mixes(df)[mix]
        for credit in (0.03, 0.05, 0.08, 0.12):
            maps += [{"mix": mix, "absent_credit": credit, **r} for r in absent_map(df, rank, w, noise, credit)]
    pl.DataFrame(maps).write_csv(args.out / "absent_map.csv")
    table = pl.DataFrame(out_rows)
    table.write_csv(args.out / "probes.csv")
    (args.out / "deficit.json").write_text(json.dumps(deficit, indent=2))
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_width_chars(200)
    print(json.dumps(deficit, indent=1))
    print(table.with_columns(pl.col(pl.Float64).round(4)))


if __name__ == "__main__":
    main()
