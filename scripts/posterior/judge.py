"""Blind score-file readback. The official ranking labels are joined only here."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, paired, require, roster
from casmi.eval.transfer import CELLS, checked, history
from casmi.usage import process
from scripts.posterior.prepare import CANON, INPUTS, digest


def judge(data: Path, root: Path, run: Path):
    receipt = (root / "prepare.json").read_bytes()
    audit = json.loads(receipt)
    train = json.loads((run / "train.json").read_text())
    require(
        train["receipt"] == hashlib.sha256(receipt).hexdigest() and audit["inputs"] == INPUTS, "stale run"
    )
    require(train["epochs"] == 32 and train["n_train"] == audit["train"], "training protocol mismatch")
    panel, cells = roster(data)
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=["uid", "metric_key", "mk", "is_alt_precursor_hyp", "score"],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(checked(root / "rows.parquet", audit["outputs"]["rows.parquet"]))
    require(ledger.rename({"query_id": "uid"}).equals(judge.ids), "prediction slot identities changed")
    rr = {"archive": judge.rr(raw["score"].to_numpy())}
    with np.load(run / "scores.npz", allow_pickle=False) as z:
        for arm in ("local", "rivals", "open"):
            for suffix in ("", "_clear", "_evidence"):
                name = arm + suffix
                rr[name] = judge.rr(z[name])
        p = z["open_miss"]
    require(np.array_equal(rr["local_evidence"], rr["rivals_evidence"]), "context changed evidence gradients")
    miss = ~np.logical_or.reduceat(judge.truth, judge.starts)
    require(p.shape == miss.shape and np.all((p >= 0) & (p <= 1)), "invalid outside probabilities")
    base = 1 - audit["train_supported"] / audit["train"]
    report = paired(
        panel["family"].to_numpy(), cells, rr, [("rivals", "local"), ("open", "rivals"), ("open", "archive")]
    )
    report["miss"] = {
        "n": int(miss.sum()),
        "brier": float(((miss - p) ** 2).mean()),
        "prevalence_brier": float(((miss - base) ** 2).mean()),
        "mean_prediction": float(p.mean()),
    }
    h = history(data, CELLS)
    report["scope"] = (
        "Fixed reach, adaptive development, upstream models not nested. No leaderboard promotion."
    )
    report["scores_sha256"] = digest(run / "scores.npz")
    report["release_sha256"] = {name: digest(run / f"{name}.pt") for name in train["arms"]}
    report["uncalibrated_sensitivity"] = {}
    for name in rr:
        x = np.array([report["scores"][c][name] for c in CELLS])
        y = []
        for family in np.unique(h.family):
            beta = h.fit((family,))
            y.append(float(beta[0] + x @ beta[1:]))
        report["uncalibrated_sensitivity"][name] = {"min": min(y), "max": max(y)}
    report["usage"] = process()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    result = judge(Path("data"), args.root, args.run)
    (args.run / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for key in ("exact", "v13cond", "c3", "v13_C2"):
        print(key, {n: round(s, 5) for n, s in result["scores"][key].items()})
    print(result["miss"], result["usage"])
    for name, cs in result["contrasts"].items():
        print(name, cs["exact"])
