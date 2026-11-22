"""Which channel interactions decide a readout arm's rankings: TreeSHAP interaction values on the decisions it makes.

For each dev query whose truth is on the shortlist, two rows are explained by the query's own out-of-fold booster:
the truth and the arm's highest-scored other metric key (the rival the truth must beat; when the truth leads, its
nearest follower). The truth-minus-rival margin of the arm's score is decomposed exactly into SHAP interaction
values phi_ij, which are summed into family blocks (`readout.families`): diagonal blocks are a family's main effect
(with its within-family interactions), off-diagonal blocks the interaction between two families (both halves). Per
pool x class: the mean margin share of each block, signed (positive: helps the truth) and absolute.

    python scripts/omni/interactions.py --omni omni-kin2 A1        # CPU, shap from data/tmp/omnifull_20261120/pylib

`shap` is not a project dependency: it is read from a scratch target directory appended to sys.path (so the venv's
numpy and lightgbm come first).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readout as ro  # noqa: E402

sys.path.append(str(ro.DATA / "tmp/omnifull_20261120/pylib"))


def decisions(omni: str, name: str) -> pl.DataFrame:
    """Per query with a truth on the shortlist: (row of the truth, row of its rival), shortlist positions."""
    arm = ro.ARMS[name]
    net = ro.network_of(arm, omni)
    oof = np.load(ro.OUT / (net or "base") / f"{name}.npy")
    c = pl.read_parquet(ro.assemble(net), columns=["qid", "ik14", "is_true"]).with_row_index("i")
    c = c.with_columns(s=oof)
    truth = c.filter("is_true").sort("s", descending=True).unique("qid", keep="first").select("qid", t="i", ts="s",
                                                                                              tk="ik14")
    rival = (c.join(truth, on="qid").filter(pl.col("ik14") != pl.col("tk"))
             .sort("s", descending=True).unique("qid", keep="first").select("qid", r="i"))
    return truth.join(rival, on="qid").sort("qid")


def main() -> None:
    import lightgbm as lgb
    import shap

    from casmi import rank

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm")
    ap.add_argument("--omni", required=True)
    args = ap.parse_args()
    arm = ro.ARMS[args.arm]
    net = ro.network_of(arm, args.omni)
    out = ro.OUT / (net or "base")
    d = decisions(args.omni, args.arm)
    cands = pl.read_parquet(ro.assemble(net))
    b = ro.bench()
    folds = ro.fold_map(b)
    meta = b.queries.select("qid", cell=pl.col("pool") + "/" + pl.col("cls"))
    boosters = [lgb.Booster(model_file=str(out / f"{args.arm}_fold{f}.txt")) for f in range(ro.FOLDS)]
    names = boosters[0].feature_name()
    fam = ro.families(names)
    order = [f for f in arm.keep if fam[f]]
    member = np.zeros((len(names), len(order)))
    for j, f in enumerate(order):
        member[[names.index(n) for n in fam[f]], j] = 1
    rows = np.concatenate([d["t"].to_numpy(), d["r"].to_numpy()])
    # Features are query-relative: compute them over each needed query's whole list, then take the two rows.
    need = np.isin(cands["qid"].to_numpy(), d["qid"].to_numpy())
    x = np.full((len(cands), len(names)), np.nan, np.float32)
    for r, _, m in rank.feature_blocks(cands, names, need):
        x[r] = m
    x = x[rows]
    fold = rank.folds_of(cands["qid"].to_numpy()[rows], folds, ro.FOLDS)
    blocks = np.zeros((len(rows), len(order), len(order)))
    for f in range(ro.FOLDS):
        sel = np.flatnonzero(fold == f)
        explainer = shap.TreeExplainer(boosters[f])
        for a in range(0, len(sel), 256):
            part = sel[a:a + 256]
            phi = explainer.shap_interaction_values(x[part])  # (n, M, M), sums to the raw score minus the bias
            blocks[part] = np.einsum("nij,ia,jb->nab", phi, member, member)
    n = len(d)
    margin = blocks[:n] - blocks[n:]  # truth minus rival, per family block
    total = margin.sum(axis=(1, 2))
    ids = d.join(meta, on="qid", how="left")["cell"].to_numpy()
    res = {"arm": args.arm, "families": order, "queries": n, "cells": {}}
    for cell in ["all", *sorted(set(ids))]:
        sel = np.ones(n, bool) if cell == "all" else ids == cell
        m = margin[sel]
        res["cells"][cell] = {
            "n": int(sel.sum()), "margin_mean": float(total[sel].mean()),
            "signed": (m.mean(0)).round(4).tolist(),
            "abs": (np.abs(m).mean(0)).round(4).tolist(),
        }
    (out / f"{args.arm}_interactions.json").write_text(json.dumps(res, indent=1) + "\n")
    for cell, r in res["cells"].items():
        print(f"\n{cell} n={r['n']} margin {r['margin_mean']:.3f}; mean |block| (upper: off-diagonal, both halves)")
        a = np.array(r["abs"])
        print(" " * 7 + "".join(f[:6].rjust(8) for f in order))
        for i, f in enumerate(order):
            print(f[:6].ljust(7) + "".join((f"{a[i, j] + (a[j, i] if i != j else 0):.3f}" if j >= i else "").rjust(8)
                                           for j in range(len(order))))


if __name__ == "__main__":
    main()
