"""Reproduce the three archived round-300 scores on their signed W1 K128 rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from scripts.w1_autopsy.refit import ROUNDS, _ordered_selector, _references, _stored, _training


def run(plan: Path, out: Path) -> None:
    with usage.Scope() as scope:
        seal = read_json(plan)
        candidate_path = require_digest(plan.with_name("candidates.parquet"), seal["inputs"]["candidates"])
        slate = pl.read_parquet(candidate_path, columns=["qid", "full_row"])
        index = slate["full_row"].to_numpy()
        refs = _references()
        fit = _training(refs)
        if not np.array_equal(slate["qid"].to_numpy(), fit.rows_full["qid"].to_numpy()[index]):
            raise ValueError("candidate qids differ from the frozen ranker matrix ordinals")
        fold = fit.fold_q[slate["qid"].to_numpy()]
        table = fit.x_full()
        result = {}
        for model in refs:
            columns = _ordered_selector(fit.names, model.features)
            scores = np.empty(len(index), np.float32)
            for i, stamp in enumerate(seal["inputs"][f"{_alias(model.name)}_archive_boosters"]):
                path = require_digest(model.root / f"fold{i}.txt", stamp)
                rows = np.flatnonzero(fold == i)
                learner = lgb.Booster(model_file=str(path))
                scores[rows] = learner.predict(table[np.ix_(index[rows], columns)],
                                               raw_score=True, num_iteration=ROUNDS, num_threads=grant())
            expected = _stored(model, index, len(fit.rows_full))
            delta = np.abs(scores - expected)
            if delta.max() > 2e-6 or not np.isfinite(delta).all():
                raise ValueError(f"archived booster predictions differ from OOF for {model.name}")
            result[model.name] = {"rows": len(index), "exact_rows": int((delta == 0.).sum()),
                                  "max_abs": float(delta.max())}
        report = receipt.receipt({"plan": plan, "candidates": candidate_path}, result | {"usage": scope.report()})
        receipt.write(out, report)


def _alias(name: str) -> str:
    from scripts.w1_autopsy.arms import ARM_NAMES

    return next(alias for alias, released in ARM_NAMES.items() if released == name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.plan, args.out)


if __name__ == "__main__":
    main()
