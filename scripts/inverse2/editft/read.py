"""The edit fine-tune's read, by the registered rule (docs/experiments/2026-11-23_inverse2_inverse-editft.md), on CPU.

Yardstick: each arm's and the control's rounds.parquet for probe seeds 0 and 1 (YARD/<arm>-s<seed>/), on the inner
rounds at depth >= 2. Per guide, the arm-minus-control difference of recall@1% and of the mean percentile, paired by
round (qid, depth) and averaged over the two seeds per round, with a 95% bootstrap interval over the rounds, plus each
seed's difference alone. The leakage check of every table.json must show no z truth trained, in validation or
decoy-eligible. S1 read: arm minus control on np113 and e517 (own) through s2ft/arm_read.delta (clusters for np113,
queries for e517), from S1READ/<arm>.parquet.

usage: read.py YARD S1READ OUT.json [ARM ...]   (default: switch bits)"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "s2ft"))
sys.path.insert(0, str(here.parent / "yardstick"))
import arm_read  # noqa: E402
import stats  # noqa: E402

SCOPES = Path("/home/marvin/Documents/repositories/casmi/data/tmp/inverse2_20261121/s1read/scopes.parquet")
GUIDES = ("b_edit_pmi", "inv_mean_own", "joint_mean_own")
SEEDS = (0, 1)
SPLIT = "inner_depth>=2"  # the registered read; depth1 (the rounds whose child is one edit from the seed) beside it
SPLITS = (SPLIT, "depth1")
NOISE = "control-seed1"  # the control under another training seed: the training-noise floor


def rounds(yard: Path, arm: str, seed: int, split: str = SPLIT) -> pl.DataFrame:
    return stats.split_of(pl.read_parquet(yard / f"{arm}-s{seed}" / "rounds.parquet"), split)


def paired(a: dict[int, pl.DataFrame], b: dict[int, pl.DataFrame], guide: str, rng) -> dict:
    """arm - control on `guide`'s recall@1% (`_r1`) and percentile, per round over the rounds every read has."""
    out = {}
    for col, name in ((guide + "_r1", "recall@1%"), (guide, "percentile")):
        frames = [f.select("qid", "depth", pl.col(col).alias(f"{side}{s}"))
                  for side, reads in (("a", a), ("b", b)) for s, f in reads.items()]
        j = frames[0]
        for f in frames[1:]:
            j = j.join(f, on=["qid", "depth"], validate="1:1")
        j = j.drop_nulls()
        per_seed = {s: (j[f"a{s}"] - j[f"b{s}"]).to_numpy() for s in SEEDS}
        d = np.mean([per_seed[s] for s in SEEDS], 0)
        out[name] = {"rounds": len(d), "arm": round(float(np.mean([j[f"a{s}"].mean() for s in SEEDS])), 4),
                     "control": round(float(np.mean([j[f"b{s}"].mean() for s in SEEDS])), 4),
                     "delta": round(float(d.mean()), 4), "ci95": stats.ci(d, rng),
                     "per_seed": {s: round(float(v.mean()), 4) for s, v in per_seed.items()}}
    return out


def leakage(yard: Path, arm: str) -> dict:
    checks = {s: json.loads((yard / f"{arm}-s{s}" / "table.json").read_text())["leakage"] for s in SEEDS}
    ok = all(not c["in_sample"] and not c["decoy_eligible"] and c["z_truths_trained"] == 0 for c in checks.values())
    return {"passes": ok, **checks[0]}


def verdict(edit: dict, s1: dict, noise: float) -> str:
    """The registered rule on b_edit_pmi recall@1% (edit), the S1 read (s1) and the training-noise floor (`noise`:
    the control-seed1 - control difference on the same read)."""
    r, p = edit["recall@1%"], edit["percentile"]
    gain = r["delta"] >= max(.03, abs(noise)) and r["ci95"][0] > 0 and all(v > 0 for v in r["per_seed"].values()) and p["delta"] >= 0
    cost = any(s1[s]["mean"] < -.01 for s in ("np113", "e517"))
    if gain and not cost:
        return "adopt"
    if r["delta"] <= -.03 or (cost and r["delta"] < .05):
        return "reject"
    if cost:
        return "trade: the lead decides"
    return "null at this budget" if r["delta"] < .03 else "gain short of the rule"


def main() -> None:
    yard, s1dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    arms = sys.argv[4:] or [NOISE, "switch", "bits"]
    rng = np.random.default_rng(0)
    lab = arm_read.labels(SCOPES)
    rr = {n: arm_read.per_query(lab, pl.read_parquet(s1dir / f"{n}.parquet")) for n in ["control", *arms]}
    on = lambda f, s: f.filter(pl.col("scope") == s)  # noqa: E731
    report = {"leakage": {"control": leakage(yard, "control")},
              "means": {n: {s: round(float(on(f, s)["joint_mean_own"].mean()), 4) for s in ("np113", "e517")}
                        for n, f in rr.items()}}
    noise = 0.0
    for arm in arms:
        both = {split: {g: paired({s: rounds(yard, arm, s, split) for s in SEEDS},
                                   {s: rounds(yard, "control", s, split) for s in SEEDS}, g, rng) for g in GUIDES}
                for split in SPLITS}
        edit = both[SPLIT]
        s1 = {s: arm_read.delta(on(rr[arm], s), on(rr["control"], s), "joint_mean_own", rng, ci95=True)
              for s in ("np113", "e517")}
        leak = leakage(yard, arm)
        report[arm] = {"yardstick": edit, "yardstick_depth1": both["depth1"], "s1_read": s1, "leakage": leak,
                       "verdict": verdict(edit["b_edit_pmi"], s1, noise) if leak["passes"] and report["leakage"]["control"][
                           "passes"] else "leakage check failed"}
        if arm == NOISE:
            noise = edit["b_edit_pmi"]["recall@1%"]["delta"]
            report[arm]["verdict"] = "the training-noise floor"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
