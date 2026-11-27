"""Test the live writer's draw and feature adapter on the fixed W1 token tape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.denovo.tokens import Vocab
from kaggle.writer.c3_infer import candidates, inputs, spell_draws

KEY = ["qid", "key"]
DRAW = ["qid", "formula_order", "draw_idx"]


def check(data: Path, work: Path, workers: int) -> None:
    original = data / "tmp/c3_open_20261126"
    route = original / "issuance/blind/requests.parquet"
    ranked = work / "w1_input/ranked.parquet"
    menu = original / "w1/formula/ranks.parquet"
    historical = original / "w1/decode/blind_w0p00.npz"
    expected = original / "oof_features/candidates.parquet"
    v = Vocab(tuple(json.loads((work / "bank/vocab.json").read_text())["tokens"]))
    with usage.Scope() as scope:
        q, plan, parent = inputs(work / "w1_input/test", route, menu, ranked)
        got = spell_draws(plan, historical, v).sort(DRAW)
        archived = pl.read_parquet(original / "w1/proposals/blind.parquet").sort(DRAW)
        for col in archived.columns:
            if not got[col].cast(archived.schema[col]).equals(archived[col]):
                raise ValueError(f"runtime adapter alters archived draw {col}")
        made = candidates(got, plan, q, parent, workers).sort(KEY)
        old = pl.read_parquet(expected).sort(KEY)
        if len(made) != len(old) or set(made.columns) != set(old.columns):
            raise ValueError(f"candidate contract differs: {len(made)} vs {len(old)}")
        delta = {}
        for col in old.columns:
            if old.schema[col].is_float():
                dx = (made[col] - old[col]).abs().max()
                delta[col] = dx
                if dx > 1e-14:
                    raise ValueError(f"runtime adapter alters {col}: {dx}")
            elif not made[col].cast(old.schema[col]).equals(old[col]):
                raise ValueError(f"runtime adapter changes {col}")
    audit = receipt.receipt({"tokens": historical, "features": expected, "parent": ranked,
                             "formulas": menu, "route": route},
                            {"valid_draws": len(got), "exact_keys": len(made),
                             "max_feature_deltas": delta, "usage": scope.report()})
    receipt.write(work / "adapter-parity.json", audit)
    print(audit["config"], flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    check(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
