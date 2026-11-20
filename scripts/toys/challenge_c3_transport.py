"""Separate C3 insertion outcomes by the fate of the truth before insertion."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import betaincinv

from casmi.usage import Scope, process


def rates(t):
    base = t["fused"].to_numpy()
    written = t["insert"].to_numpy()
    delta = written - base
    n, hits = len(t), int((written > 0).sum())
    return {
        "n": n,
        "hit": hits,
        "rescues_from_zero": int(((base == 0) & (written > 0)).sum()),
        "hit_ci": [
            float(betaincinv(hits, n - hits + 1, 0.025)) if hits else 0.0,
            float(betaincinv(hits + 1, n - hits, 0.975)) if hits < n else 1.0,
        ],
        "fused": base.mean(),
        "insert": written.mean(),
        "delta": delta.mean(),
        "gross_up_sum": np.maximum(delta, 0).sum(),
        "gross_down_sum": -np.minimum(delta, 0).sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tmp = args.data / "tmp"
    with Scope(whole=True) as scope:
        gate = pl.read_parquet(
            args.out / "gate_queries.parquet", columns=["qid", "pool", "cls", "fused", "insert"]
        )
        pool = pl.read_parquet(
            tmp / "toys_20261119/unlisted/study/truth.parquet", columns=["qid", "s1_above", "fin_above"]
        )
        short = pl.read_parquet(
            tmp / "aligned_20261116/agents/zero-stratum/tail_probe.parquet", columns=["qid", "w1_rank"]
        )
        t = (
            gate.join(pool, on="qid", how="left", validate="1:1")
            .join(short, on="qid", how="left", validate="1:1")
            .with_columns(
                stage=pl.when(pl.col("w1_rank").is_not_null())
                .then(pl.lit("shortlisted"))
                .when(pl.col("s1_above").is_not_null())
                .then(pl.lit("cut"))
                .otherwise(pl.lit("absent"))
            )
        )
        assert len(t) == 2750
        conflicting = (pl.col("stage") != "shortlisted") & (pl.col("fused") > 0)
        conflicts = t.filter(conflicting).join(
            pl.read_parquet(
                tmp / "c2rank_20261119/headroom/headroom.parquet", columns=["qid", "n_group", "rr_W1"]
            ),
            on="qid",
            validate="1:1",
            how="left",
        )
        by_stage = {s: rates(g) for (s,), g in t.partition_by("stage", as_dict=True).items()}
        c3 = t.filter(pl.col("cls") == "C3")
        cells = {"/".join(key): rates(g) for key, g in c3.partition_by("pool", "stage", as_dict=True).items()}
        source = {p: rates(g) for (p,), g in c3.partition_by("pool", as_dict=True).items()}
        consistent = {
            "/".join(key): rates(g)
            for key, g in c3.filter(~conflicting).partition_by("pool", "stage", as_dict=True).items()
        }
        mix = {}
        for p in ["e180", "pub"]:
            subset = c3.filter(pl.col("pool") == p)
            mix[p] = []
            for absent in [True, False]:
                g = subset.filter((pl.col("stage") == "absent") == absent)
                assert len(g)
                mix[p].append([len(g) / len(subset), rates(g)["delta"]])
        ea, pu = np.array(mix["e180"]), np.array(mix["pub"])
        freq = ((ea[:, 0] - pu[:, 0]) * (ea[:, 1] + pu[:, 1]) / 2).sum()
        rate = ((ea[:, 1] - pu[:, 1]) * (ea[:, 0] + pu[:, 0]) / 2).sum()
        np.testing.assert_allclose(freq + rate, source["e180"]["delta"] - source["pub"]["delta"])
        np.testing.assert_allclose(
            sum(s["gross_up_sum"] - s["gross_down_sum"] for s in by_stage.values()),
            t["insert"].sum() - t["fused"].sum(),
        )
        out = {
            "fate_disagreements": conflicts.to_dicts(),
            "c3_stage_without_disagreements": consistent,
            "all": by_stage,
            "c3_source": source,
            "c3_stage": cells,
            "c3_e180_minus_pub": {"frequency": freq, "response": rate, "inputs": mix},
        }
    out.update(scope=scope.report(), process=process())
    (args.out / "c3_transport.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
