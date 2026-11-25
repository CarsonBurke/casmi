"""Read the effect of disrupting individual peak associations on fixed donor rosters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.analog_ctx.coverage import NP500, checked
from scripts.analog_ctx.eval_pack import KEY
from scripts.analog_ctx.report import S1P, normal, read_summary, rr_table


def run(data: Path, scores: Path) -> dict:
    scored = scores / "scores.json"
    manifest = json.loads(scored.read_text())
    rows = pl.read_parquet(checked(scores / "np500.parquet", manifest["panels"]["np500"]["scores"]))
    kin_path = data / NP500 / "table/scores/kin2_channels.parquet"
    xe_path = data / S1P
    near_path = data / NP500 / "nn.parquet"
    kin = pl.read_parquet(kin_path).select(*KEY, kin2="score")
    xe = pl.read_parquet(xe_path).select(*KEY, xe="xe_mean")
    rows = rows.join(kin, on=KEY, validate="1:1").join(xe, on=KEY, validate="1:1")
    rows = (rows.with_columns(base=normal("kin2") + .5 * normal("xe"), residual=pl.col("analog_ctx") - pl.col("local_shuffle"))
            .with_columns(fuse_residual=pl.col("base") + .5 * normal("residual")).sort(KEY))
    queries = pl.read_parquet(data / NP500 / "queries.parquet", columns=["qid"])
    nearest = pl.read_parquet(near_path).filter(pl.col("pool") == "db").select("qid", "nn_tanimoto")
    queries = queries.join(nearest, on="qid", how="left", validate="1:1")
    arms = ("analog_ctx", "local_shuffle", "residual", "base", "fuse_residual")
    rr = rr_table(queries, rows, arms)
    pairs = (("analog_ctx", "local_shuffle"), ("fuse_residual", "base"))
    masks = {"all": rr, "tan_ge_06": rr.filter(pl.col("nn_tanimoto") >= .6), "tan_ge_08": rr.filter(pl.col("nn_tanimoto") >= .8)}
    return {k: read_summary(v, arms, pairs) for k, v in masks.items()} | {
        "inputs": {str(f): receipt.file_digest(f) for f in (scored, kin_path, xe_path, near_path)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = run(a.data, a.scores)
    receipt.write(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
