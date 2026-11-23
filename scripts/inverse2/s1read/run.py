"""S1's matched read (GPU scoring, then a CPU read): f844f216, S1-A and S1-P (each run's best.pt, the weights its
selection kept) scored on `scopes.py`'s rows by `s2ft/arm_read.Scorer` (np113 under its own domain and under qtof,
e517 under its own), RR per query as issued, then the registered contrasts:
- the S1-A reproduction check: S1-A - f844f216 on np113 and e517 (own), within +-.02;
- S1-P - S1-A served own on np113 and e517 (the primary), and S1-P - S1-A served qtof on np113 (does dropping the
  token buy what the qtof swap bought);
- np113 by the truth's heavy-atom band (<16, 16-25, >25), the bands of item 1.
f844f216's np113 scores must reproduce bench's read of it (`s2ft/run_arms.parity`'s gate).
Intervals: 90% and 95%, resampling npchem's clusters (np113) or queries (e517).
Output: OUT/{f844,s1-a,s1-p}.parquet (+ .json; a finished scoring is skipped on a rerun), OUT/read.json.
usage: run.py OUT [NAME=CHECKPOINT ...]   (default: the three above)"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "s2ft"))
import arm_read  # noqa: E402
from run_arms import F844, MATCH, PARITY, PARITY_QUERIES  # noqa: E402

D = Path("/home/marvin/Documents/repositories/casmi/data")
SCOPES = D / "tmp/inverse2_20261121/s1read/scopes.parquet"
RUNS = Path("/home/marvin/Documents/repositories/casmi/runs/inverse")
# best.pt: each run's selected weights (S1-A selected EMA-only at epochs 5 and 7, S1-P over raw and EMA at every
# epoch, so the selected pair is not like for like); -final: the EMA at the last step, the same procedure for both
# (the registered second verdict: no arm ships if the two verdicts differ)
# (ordered so the scorer builds one model per architecture: the domain-conditioned three, then the physics two)
CHECKPOINTS = {"f844": F844, "s1-a": RUNS / "inverse2-s1-a/best.pt", "s1-a-final": RUNS / "inverse2-s1-a/ema-step6685.pt",
               "s1-p": RUNS / "inverse2-s1-p/best.pt", "s1-p-final": RUNS / "inverse2-s1-p/ema-step6685.pt"}
# bench's own f844f216 e180 scores through this read's labels and per-query RR (red-team, CPU): .7944
BENCH_E517, E517_TOL = 0.7944, 0.005
BANDS = ((0, 16, "<16"), (16, 26, "16-25"), (26, 10_000, ">25"))


def parity(lab: pl.DataFrame, f844: pl.DataFrame) -> dict:
    """f844f216's np113 RR under our scorer against bench's read of the same rows."""
    ours = arm_read.per_query(lab, f844).filter(pl.col("scope") == "np113")
    roster = pl.read_parquet(MATCH / "np-roster.parquet", columns=["qid", "ik14", "smiles", "cat", "is_true"])
    bench = pl.read_parquet(MATCH / "np/score-0000/inverse.parquet", columns=["qid", "ik14", "smiles", "joint_mean"])
    assert bench.select("qid", "ik14", "smiles").equals(roster.select("qid", "ik14", "smiles"))
    b = bench.filter(pl.Series((roster["cat"] | roster["is_true"]).to_numpy())).sort("qid", maintain_order=True)
    rows = lab.filter(pl.col("scope") == "np113")
    assert b.height == rows.height and (b["qid"] == rows["qid"]).all() and (b["ik14"] == rows["ik14"]).all()
    theirs = arm_read.per_query(rows, b.select("qid", "ik14", pl.col("joint_mean").alias("joint_mean_own")))
    j = ours.join(theirs.select("qid", pl.col("joint_mean_own").alias("bench")), on="qid", validate="1:1")
    return {"ours": round(float(j["joint_mean_own"].mean()), 4), "bench": round(float(j["bench"].mean()), 4),
            "queries_differing": int((j["joint_mean_own"] - j["bench"]).abs().gt(1e-9).sum())}


def gate(out: Path) -> None:
    """f844f216 under this read must reproduce bench's: np113 (S2-ft's parity) and e517 (.7944)."""
    lab = arm_read.labels(SCOPES)
    f844 = pl.read_parquet(out / "f844.parquet")
    p = parity(lab, f844)
    print(json.dumps({"parity": p}), flush=True)
    assert abs(p["ours"] - p["bench"]) <= PARITY and p["queries_differing"] <= PARITY_QUERIES, p
    e = arm_read.per_query(lab, f844).filter(pl.col("scope") == "e517")
    e517 = round(float(e["joint_mean_own"].mean()), 4)
    print(json.dumps({"parity_e517": {"ours": e517, "bench": BENCH_E517}}), flush=True)
    assert abs(e517 - BENCH_E517) <= E517_TOL, f"our e517 read of f844f216 is not bench's: {e517}"


def read(out: Path, names: list[str]) -> dict:
    lab = arm_read.labels(SCOPES)
    heavy = pl.read_parquet(SCOPES, columns=["scope", "qid", "n_heavy"]).unique(["scope", "qid"])
    rr = {n: arm_read.per_query(lab, pl.read_parquet(out / f"{n}.parquet")).join(
        heavy, on=["scope", "qid"], validate="1:1", maintain_order="left") for n in names}
    rng = np.random.default_rng(0)
    on = lambda f, s: f.filter(pl.col("scope") == s)  # noqa: E731
    d = lambda a, b, s, col="joint_mean_own", col_b=None: arm_read.delta(  # noqa: E731
        on(rr[a], s), on(rr[b], s), col, rng, col_b=col_b, ci95=True)
    report = {"means": {n: {f"{s}:{c}": round(float(on(f, s)[c].mean()), 4)
                            for s in ("np113", "e517") for c in ("joint_mean_own", "joint_mean_qtof", "inv_mean_own",
                                                                 "xe_mean_own")
                            if c in f.columns and on(f, s)[c].null_count() < on(f, s).height}
                        for n, f in rr.items()}}
    if {"f844", "s1-a"} <= rr.keys():
        report["s1a_minus_f844"] = {s: d("s1-a", "f844", s) for s in ("np113", "e517")}
        report["s1a_reproduces"] = all(abs(v["mean"]) <= .02 for v in report["s1a_minus_f844"].values())
    if {"s1-a", "s1-p"} <= rr.keys():
        report["s1p_minus_s1a_own"] = {s: d("s1-p", "s1-a", s) for s in ("np113", "e517")}
        report["s1p_own_minus_s1a_qtof"] = {"np113": d("s1-p", "s1-a", "np113", col_b="joint_mean_qtof")}
        report["s1p_minus_s1a_channels"] = {f"{s}:{c}": d("s1-p", "s1-a", s, c) for s in ("np113", "e517")
                                            for c in ("inv_mean_own", "xe_mean_own")}
        # the paired delta joins on (scope, qid), so restricting S1-P's side restricts the pair to the band
        report["np113_by_heavy"] = {
            name: arm_read.delta(on(rr["s1-p"], "np113").filter(pl.col("n_heavy").is_between(lo, hi - 1)),
                                 on(rr["s1-a"], "np113"), "joint_mean_own", rng, ci95=True)
            for lo, hi, name in BANDS}
    if {"s1-a-final", "s1-p-final"} <= rr.keys():
        report["final_s1p_minus_s1a_own"] = {s: d("s1-p-final", "s1-a-final", s) for s in ("np113", "e517")}
        if "s1p_minus_s1a_own" in report:
            # the verdict of each read: the sign its 90% interval excludes, or 0
            side = lambda v: 1 if v["ci90"][0] > 0 else -1 if v["ci90"][1] < 0 else 0  # noqa: E731
            report["verdicts_agree"] = {s: side(report["s1p_minus_s1a_own"][s]) == side(v)
                                        for s, v in report["final_s1p_minus_s1a_own"].items()}
    return report


if __name__ == "__main__":
    out = Path(sys.argv[1])
    picks = dict(a.split("=", 1) for a in sys.argv[2:]) or {k: str(v) for k, v in CHECKPOINTS.items()}
    out.mkdir(parents=True, exist_ok=True)
    scorer = arm_read.Scorer(scopes=SCOPES)
    for name, path in picks.items():
        # best.pt holds the weights its run's selection kept (raw or EMA), so it is scored as stored
        print(json.dumps({"scored": name, **scorer.score(Path(path), False, out / f"{name}.parquet")}), flush=True)
        if name == "f844":
            gate(out)  # before any other checkpoint is scored
    names = list(picks)
    report = read(out, names)
    (out / "read.tmp").write_text(json.dumps(report, indent=1))
    (out / "read.tmp").replace(out / "read.json")
    print(json.dumps(report), flush=True)
