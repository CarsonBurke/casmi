"""Ex-post gain limits for unaltered slots. Nothing in this module selects predictions."""

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.discovery import ion_residual_oracle as oracle
from scripts.discovery.ion_transfer_policy import swapped
from scripts.v33 import response_transfer as judge
from scripts.v34.finalists import DEST, TRANSFER

OUTPUT = Path("data/tmp/v34_rank_limits_20261211/report.json")
TAPE = "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c"
READ = "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7"


def value(fixed, pairs):
    # Disjoint swaps exchange scores. A tied truth key may occur twice on an
    # owner, which would make the grouped-RR change non-additive.
    idx, x, y = pairs.T
    require(((idx >= 0) & (idx < len(fixed["start"]))).all(), "invalid owner")
    answer = fixed["truth"]
    hit = answer[x] | answer[y]
    require(len(np.unique(idx[hit])) == hit.sum(), "competing true-key moves")
    require((fixed["start"][idx] <= np.minimum(x, y)).all(), "slot before owner")
    stop = np.r_[fixed["start"][1:], len(answer)]
    require((np.maximum(x, y) < stop[idx]).all(), "slot after owner")
    both = swapped(fixed["score"], pairs, np.ones(len(idx), bool))
    diff = np.nan_to_num(grouped_rr(fixed["start"], answer, both)) - fixed["prior_rr"]
    return fixed["weight"][idx] * diff[idx] * hit


def limits(gap, ion, gain, generated, *, stress=False):
    require(generated.dtype == np.bool_ and generated.shape == gap.shape, "invalid source flags")
    lin = oracle.linear(gap, ion, gain)
    mono = oracle.monotone(gap, ion, gain)
    separate = sum(oracle.monotone(gap[sel], ion[sel], gain[sel]) for sel in (~generated, generated))
    good = (gain > 0) & (ion < 0)
    eligible = float(gain[good].sum())
    if not (-1e-12 <= lin["max_gain"] <= mono + 1e-12 and mono <= separate + 1e-12 <= eligible + 2e-12):
        raise ValueError("Inconsistent nested policy limits")
    out = dict(
        linear=lin,
        monotone=mono,
        by_source=separate,
        signed_perfect=eligible,
        all_perfect=float(gain[gain > 0].sum()),
        challenges=len(gain),
        recovered=int(good.sum()),
        lost=int(((gain < 0) & (ion < 0)).sum()),
    )
    if stress:
        out["shuffled_linear"] = oracle.shuffled(gap, ion, gain, generated)
    return out


def analyze():
    root = judge.ROOT
    meta = json.loads(checked(root / "receipt.json", TRANSFER).read_bytes())
    reference = json.loads(checked(root / f"score_{TAPE}_physics.json", READ).read_bytes())
    with np.load(checked(root / "judge.npz", meta["judge"]), allow_pickle=False) as f:
        fixed = dict(f)
    raw = judge.read_predictions(DEST / "signed.npz", TAPE)
    for name in ("prior", "off", "duel_off"):
        checked(root / f"{name}.npy", meta["files"][f"{name}.npy"])
    off = np.load(root / "off.npy")
    duel = np.load(root / "duel_off.npy")
    raw["local_query"] = np.load(root / "prior.npy")
    votes = {
        k: judge.aggregate(r, off, duel, fixed["sign"], global_scan=k in ("observed", "forward"))
        for k, r in raw.items()
    }
    result = {}
    for policy in ("cross", "within", "leaders"):
        for population, include in judge.eligibility(fixed, True).items():
            use = include & fixed[policy]
            pairs = fixed["pairs"][use]
            gain = value(fixed, pairs)
            _, x, y = pairs.T
            gap = fixed["score"][x] - fixed["score"][y]
            arms = {}
            for k, margin in votes.items():
                s = limits(
                    gap,
                    margin[use],
                    gain,
                    fixed["generated"][x],
                    stress=policy == "cross" and population == "strict" and k in ("full", "forward"),
                )
                ref = reference[population]["paired"]["contrasts"][f"{policy}_{k} - direct"]["exact"]["delta"]
                np.testing.assert_allclose(s["linear"]["unconditional"], ref, atol=1e-11)
                arms[k] = s
            result[f"{policy}/{population}"] = arms
    return result


if __name__ == "__main__":
    report = analyze()
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(
            dict(oracle_only=True, tape=TAPE, reference=READ, report=report, usage=process()),
            f,
            indent=2,
            allow_nan=False,
        )
    print(process())
    for label in report:
        s = report[label]["full"]
        print(
            label,
            s["challenges"],
            s["linear"]["max_gain"],
            s["monotone"],
            s["by_source"],
            s["signed_perfect"],
            s["all_perfect"],
        )
