"""Isolate cross-fold prevalence shifts in the sealed W1 absence results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.editsearch.c3_w1_writer_issue import read
from scripts.four_engine_regime.route import ARMS, BUDGETS, ROUTE_ROOT, fixed_replay, route_order
from scripts.four_engine_regime.route_inputs import parent_scope


def campaign(data: Path, root: Path) -> dict:
    main = root / "report.json"
    first = read(main)
    qfile = signed(root / "routes.parquet", first["outputs"]["routes.parquet"])
    q = pl.read_parquet(qfile).sort("qid")
    folds = q["fold_family"].to_numpy()
    priority = {c: q[c].to_numpy() for c in ARMS}
    for arm in ("physics_oof", "physics_core_oof"):
        audit = {a["fold"]: a for a in first["config"]["fold_models"][arm]}
        unshifted = logit(priority[arm])
        priority[f"{arm}_no_intercept"] = unshifted - np.array([audit[f]["weights"][0] for f in folds])
        priority[f"{arm}_no_train_prior"] = unshifted - np.array([
            logit(audit[f]["positives"] / audit[f]["train"]) for f in folds
        ])
    with usage.Scope() as scope:
        bags, shelf, paths = parent_scope(data)
        if not bags.select("qid", "family", "fold_family", "guarded", "has_parent").equals(
                q.select("qid", "family", "fold_family", "guarded", "has_parent")):
            raise ValueError("routing diagnostic no longer binds the original held identities")
        joined = bags.join(q.select("qid", "admit", "cohort", "issue_key"), on="qid", validate="1:1").sort("qid")
        replay, strict = fixed_replay(joined, shelf)
        selected = q["guarded"].to_numpy()
        masks = {(b, n): route_order(v, q["qid"].to_numpy(), b)[selected]
                 for n, v in priority.items() for b in BUDGETS}
        base = strict["legacy_2q"].to_numpy()
        absent = ~strict["has_parent"].to_numpy()
        reached = q["rank_cond"].is_not_null().to_numpy()[selected]
        admit = strict["admit"].to_numpy()
        result = {}
        for view, use in (("strict", np.ones(len(strict), bool)),
                          ("disjoint", ~strict["any_candidate_identity_donor"].to_numpy())):
            result[view] = {}
            for arm, v in priority.items():
                score = v[selected]
                row = {
                    "auc": roc_auc_score(absent[use], score[use]),
                    "ap": average_precision_score(absent[use], score[use]),
                    "folds": {},
                }
                for fold in np.unique(folds):
                    take = use & (folds[selected] == fold)
                    row["folds"][str(fold)] = {
                        "queries": int(take.sum()), "positives": int(absent[take].sum()),
                        "auc": roc_auc_score(absent[take], score[take]),
                    }
                for budget in BUDGETS:
                    route = masks[budget, arm]
                    current = np.where(route, replay["exact"], base)
                    old = masks[budget, "stage2_margin"]
                    model_only, comparison_only = route & ~old, old & ~route
                    low = np.where(model_only, replay["lower"] - base,
                                   np.where(comparison_only, base - replay["upper"], 0.))
                    high = np.where(model_only, replay["upper"] - base,
                                    np.where(comparison_only, base - replay["lower"], 0.))
                    row[str(budget)] = {
                        "parent_absent": int((absent & route & use).sum()),
                        "reached": int((absent & reached & route & use).sum()),
                        "guard_admitted_reached": int((absent & reached & route & use & admit).sum()),
                        "matched_fixed_mrr": float(current[use].mean()),
                        "paired_vs_stage2_bounds": [float(low[use].mean()), float(high[use].mean())],
                    }
                result[view][arm] = row
        proof = receipt.receipt({"route": [main, qfile], "parent": paths}, {"results": result})
    proof["usage"] = scope.report()
    receipt.write(root / "fold-offset.json", proof)
    return proof


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--root", type=Path, default=ROUTE_ROOT)
    args = ap.parse_args()
    result = campaign(args.data.resolve(), args.root)
    print(json.dumps({view: {arm: row["auc"] for arm, row in group.items()}
                      for view, group in result["config"]["results"].items()}))


if __name__ == "__main__":
    main()
