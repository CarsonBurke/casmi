"""Replay a calibrated simulated source posterior under the exact mix24 witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.rerank.mix24 import witness_weights
from scripts.rerank.reader import MANIFEST
from scripts.rerank.source_bar import AUCS, simulate, within_origin


def panel_weights(frame):
    ids, names, weights, _, residual = witness_weights(frame["w1"].to_numpy())
    full = np.zeros((len(names), len(frame)))
    full[:, ids] = weights
    panels = {"uniform": np.full(len(frame), 1 / len(frame)),
              "judge": frame["judge_weight"].fill_null(0).to_numpy(),
              "public_central": frame["central"].fill_null(0).to_numpy()}
    return panels | dict(zip(names, full, strict=True)), residual


def run(out):
    queries = pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
    candidates, origins, within, frame = within_origin(out, queries)
    rr, top, roster = simulate(candidates, origins, within, len(queries), calibrated=True)
    panels, residual = panel_weights(frame)
    w1 = frame["w1"].to_numpy()
    rows = []
    for label, weight in panels.items():
        w = weight / weight.sum()
        multi = w * (roster > 1)
        for j, auc in enumerate(AUCS):
            rows.append((label, auc, w @ (rr[:, j, 0] - w1), w @ rr[:, j, 0],
                         w @ w1, multi @ top[:, j] / multi.sum(), w @ (roster > 0)))
    pl.DataFrame(rows, schema=["panel", "auc", "delta_w1", "mrr", "w1", "top_origin_multisource",
                               "truth_listed"], orient="row").write_csv(out / "calibrated_requirement.csv")
    return {"auc": AUCS, "qmc_draws": 512, "panels": len(panels), "max_moment_residual": float(residual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        receipt = run(args.out)
    receipt.update(scope=scope.report(), process=usage.process())
    (args.out / "calibrated_requirement_usage.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
