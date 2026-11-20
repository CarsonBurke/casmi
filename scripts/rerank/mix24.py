"""Replay frozen source heads on the published mix24 extremal witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.rerank.allocate import PUBLIC
from scripts.rerank.source_bar import public_moments

MIX = PUBLIC.parent.parent / "mix24"


def witness_weights(w1):
    ids, matrix, rhs = public_moments(w1)
    weights = pl.read_parquet(MIX / "witnesses.parquet").sort("qid")
    if not np.array_equal(weights["qid"].to_numpy(), ids):
        raise ValueError("Mix24 and reconstructed historical query identities differ")
    witness = [c for c in weights.columns if c.startswith("24_")]
    w = weights.select(witness).to_numpy().T
    residual = np.abs(w @ matrix.T - rhs).max()
    if residual >= 1e-8:
        raise ValueError(f"Historical score parity failed: {residual:g}")
    caps = np.asarray([int(name.split("_")[1]) for name in witness])
    if np.any(w < -1e-10) or np.any(w.max(axis=1) > caps / len(ids) + 1e-9):
        raise ValueError("Mix24 witness violates its query weight cap")
    return ids, witness, w, caps, residual


def run(out):
    probe = pl.read_parquet(out / "source_probe_queries.parquet")
    hierarchy = pl.read_parquet(out / "hierarchical_queries.parquet")
    cols = [x for x in probe.columns if x.startswith(("formula_", "source_formula_"))
            and not x.endswith(("_auc", "_top", "_nll"))]
    hcols = [x for x in hierarchy.columns if x.startswith(("formula_", "source_formula_"))]
    frame = (probe.select("qid", "w1", *cols).join(hierarchy.select("qid", *hcols), on="qid", validate="1:1")
             .sort("qid"))
    ids, witness, w, caps, residual = witness_weights(frame["w1"].to_numpy())
    archive = json.loads((MIX / "result.json").read_text())["rows"]
    endpoints = {(f"24_{int(row['max_ratio'])}_{row['estimand']}_{sign}"): row[end]
                 for row in archive if row["anchors"] == 24
                 for sign, end in [(1, "lower"), (-1, "upper")]}
    arms = [*cols, *hcols]
    mrr = w @ frame.select(arms).to_numpy()[ids]
    records = []
    for i, name in enumerate(witness):
        for j, arm in enumerate(arms):
            records.append((name, caps[i], endpoints[name], arm, mrr[i, j],
                            mrr[i, j] - .484, mrr[i, j] - .510))
    pl.DataFrame(records, schema=["witness", "max_ratio", "witness_absence", "arm", "mrr",
                                  "delta_w1", "delta_release"], orient="row").write_csv(out / "exact_mix24.csv")
    return {"witnesses": len(witness), "arms": len(arms), "max_moment_residual": float(residual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        r = run(args.out)
    r.update(scope=scope.report(), process=usage.process())
    (args.out / "exact_mix24_usage.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    main()
