"""External score-file readback. Official ranking labels are joined only here."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, paired, require, roster
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior.prepare import CANON, INPUTS, digest
from scripts.posterior.protocol import ARMS, bind_slots, verify_inputs, verify_run

CONTRASTS = [
    ("rivals", "local"),
    ("rivals_clear", "local_clear"),
    ("open", "rivals"),
    ("source_open", "source"),
    ("reference_open", "reference"),
    ("both_open", "both"),
    ("source", "rivals"),
    ("both", "reference"),
    ("both", "source"),
    ("reference", "rivals"),
    ("source_open", "open"),
    ("both_open", "reference_open"),
    ("both_open", "source_open"),
    ("reference_open", "open"),
    ("both_open", "local"),
    ("both_open", "rivals"),
    ("both_open", "archive"),
]


def judge(data: Path, root: Path, run: Path):
    audit, receipt = verify_inputs(root)
    train = verify_run(run, receipt)
    panel, cells = roster(data)
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=["uid", "metric_key", "mk", "is_alt_precursor_hyp", "score", "is_truth", "is_true"],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(checked(root / "rows.parquet", audit["outputs"]["rows.parquet"])).rename(
        {"query_id": "uid"}
    )
    require(ledger.select("uid", "metric_key").equals(judge.ids), "prediction slot identities changed")
    require(ledger["mk"].equals(raw["mk"]), "candidate mapping mismatch")
    require(np.array_equal(ledger["slot"].to_numpy(), np.arange(len(judge.truth))), "raw slot order")
    require(np.array_equal(raw["is_truth"].to_numpy(), judge.truth), "canonical truth mismatch")
    miss = ~np.logical_or.reduceat(judge.truth, judge.starts)
    base = 1 - audit["train_supported"] / audit["train"]
    absence = {}
    rr = {"archive": judge.rr(raw["score"].to_numpy())}
    with np.load(run / "scores.npz", allow_pickle=False) as z:
        ix = bind_slots(z["slots"], z["questions"], ledger["representative"].to_numpy(), judge.starts)
        controls = {}
        for arm, (_, outside, kernel, _) in ARMS.items():
            for suffix in ("", "_clear", "_evidence"):
                name = arm + suffix
                values = z[name]
                require(values.shape == z["slots"].shape, "wrong compact score count")
                rr[name] = judge.rr(values[ix])
                if suffix == "_evidence":
                    prior = controls.setdefault(kernel, values)
                    require(np.array_equal(values, prior), f"context changed spectral gradients for {arm}")
            if outside:
                p = z[arm + "_miss"]
                require(
                    p.shape == miss.shape and np.all((p >= 0) & (p <= 1)), "invalid outside probabilities"
                )
                absence[arm] = {"brier": float(((miss - p) ** 2).mean()), "mean_prediction": float(p.mean())}

    report = paired(
        panel["family"].to_numpy(),
        cells,
        rr,
        CONTRASTS,
        draws=16384,
        interactions=(("rivals", "local", "rivals_clear", "local_clear"),),
    )
    report["miss"] = {
        "n": int(miss.sum()),
        "prevalence_brier": float(((miss - base) ** 2).mean()),
        "predictions": absence,
    }
    report["scope"] = (
        "Fixed reach, adaptive development, upstream models not nested. No leaderboard promotion."
    )
    report["allow_promotion"] = False
    report["keys"] = {
        "raw": len(ix),
        "canonical": len(controls[False]),
        "legacy_row_label_disagreement": int((raw["is_true"].to_numpy() != judge.truth).sum()),
        "canonical_row_label_disagreement": 0,
    }
    report["receipt"] = receipt
    report["fit_sha256"] = digest(run / "train.json")
    report["artifacts"] = train["artifacts"]
    report["usage"] = process()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    result = judge(Path("data"), args.root, args.run)
    (args.run / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for key in ("exact", "v13cond", "c3", "v13_C1", "v13_C2"):
        print(key, {n: round(s, 5) for n, s in result["scores"][key].items() if n in ARMS or n == "archive"})
    print(result["miss"], result["usage"])
    for name, cs in result["contrasts"].items():
        print(name, *(round(v, 5) for v in (cs["exact"]["delta"], *cs["exact"]["simultaneous95"])))
