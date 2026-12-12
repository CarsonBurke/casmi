"""Compare already-frozen single-scan predictions on the local component split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_judge as judge
from scripts.v33.response_tree import OUT, PAIR_PATH, digest, publish

DRAWS = 2048


def comparison(candidate, control, groups, draws=DRAWS):
    require(
        candidate.shape == control.shape == (len(groups), 2)
        and np.isfinite(candidate).all()
        and np.isfinite(control).all(),
        "invalid paired comparison",
    )
    trial = judge.measures(candidate)
    base = judge.measures(control)
    keys = tuple(trial)
    delta = np.column_stack([trial[k] - base[k] for k in keys])
    i, sample = judge.component_draws(groups, draws)
    totals = np.zeros((sample.shape[1], len(keys)))
    np.add.at(totals, i, delta)
    boot = (sample @ totals) / (sample @ np.bincount(i))[:, None]
    bounds = np.quantile(boot, [0.025, 0.975], axis=0).T
    single = trial["single"] - base["single"]
    return dict(
        pairs=len(groups),
        components=sample.shape[1],
        net_correct_directions=float(2 * single.sum()),
        pairs_better=int((single > 0).sum()),
        pairs_worse=int((single < 0).sum()),
        tree={k: float(v.mean()) for k, v in trial.items()},
        local_query={k: float(v.mean()) for k, v in base.items()},
        delta=dict(zip(keys, delta.mean(axis=0).tolist(), strict=True)),
        ci95=dict(zip(keys, bounds.tolist(), strict=True)),
    )


def frozen(path, sha, roster):
    receipt = json.loads(checked(path / "receipt.json", sha).read_bytes())
    require(receipt["roster"] == roster, "changed response axis")
    spec = json.loads(checked(path / "fit.json", receipt["fit"]).read_bytes())
    require(spec["projection"] == judge.PROJECTION and spec["pairs"] == judge.PAIRS, "wrong inputs")
    checked(path / "model.txt", spec["model"])
    result = np.load(checked(path / "margins.npy", receipt["margins"]), allow_pickle=False)
    require(result.dtype == np.float32 and np.isfinite(result).all(), "invalid predictions")
    return result


def run(sha):
    out = OUT / "report.json"
    require(not out.exists(), "already graded")
    trial = frozen(OUT, sha, judge.ROSTER)
    pairs = pl.read_parquet(
        checked(PAIR_PATH, judge.PAIRS), columns=[*judge.KEYS, "fold", "component", "similarity"]
    )
    held = pairs["fold"].to_numpy() == 0
    p = pairs.filter(held)
    require(judge.roster_sha256(p) == judge.ROSTER and trial.shape == (p.height, 2), "changed response order")
    table = json.loads(checked(judge.INPUT / "receipt.json", judge.PROJECTION).read_bytes())

    def read(key):
        return np.load(checked(judge.INPUT / key, table["files"][key]), mmap_mode="r", allow_pickle=False)

    control = judge.reference_means(read("off.npy"), read("prior.npy"), held)
    groups = p["component"].to_numpy()
    result = {}
    for name, mask in (("all", np.ones(len(groups), bool)), ("near", p["similarity"].to_numpy() >= 0.5)):
        rec = comparison(trial[mask], control[mask], groups[mask])
        for k, expected in table["baseline"][name].items():
            value = rec[k] if k == "pairs" else rec["local_query"][k]
            require(value == expected, f"wrong reference {name}/{k}")
        result[name] = rec

    report = dict(
        receipt=sha,
        grader=digest(Path(__file__)),
        judge=digest(Path(judge.__file__)),
        selection_eligible=False,
        draws=DRAWS,
        usage=process(),
        results=result,
    )
    print("report", publish(out, report), report["usage"])
    for name, rec in result.items():
        print(
            name,
            rec["pairs"],
            rec["components"],
            rec["net_correct_directions"],
            rec["pairs_better"],
            rec["pairs_worse"],
        )
        for k in ("single", "both", "exchange", "ties", "nll", "single_s", "single_t"):
            print(k, rec["tree"][k], rec["local_query"][k], rec["delta"][k], rec["ci95"][k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    run(parser.parse_args().receipt)
