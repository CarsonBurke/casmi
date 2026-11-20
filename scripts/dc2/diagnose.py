"""Diagnose dc2's bench losses from the archived per-row reads (CPU, no model).

    PYTHONPATH=src python scripts/dc2/diagnose.py READ_ROOT REPORT_DIR OUT.json

M1 drift by rival provenance: on truth-formula rows of the eval side, the truth's pairwise win rate against its
   same-formula rivals, per arm, split by what the rival was to the continuation: a trained member (a measured
   training structure the continuation fitted as a bag's own target), a catalogue row of a trained formula (a
   negative/candidate only), or neither. Bench truths are embargoed, so they are never members. Restricted to rivals
   that matter: the served q's top 25 of the truth formula.
M2 prior vs conditional: q = q_cond, q_prior = formula-only likelihood, pmi = q_cond - q_prior. mle -> listwise
   change of truth-minus-rival margins in each term, and pairwise win rates under pmi.
M3 fusion attenuation: per query, where the q gain of listwise over mle sits relative to stage 2's rank of the truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.aligned.pack import key_ids

ROOT = Path(__file__).resolve().parents[2]
SIDE = ROOT / "data/aligned/c2tables/v1/eval"
GROUPS = ROOT / "data/tmp/dc2_20261120/groups"
ARMS = ("served", "mle", "listwise")


def rows(read_root: Path) -> pl.DataFrame:
    pairs = (pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "metric_key", "is_true",
                                                              "truth_formula", "source"])
             .filter("truth_formula"))
    for arm in ARMS:
        t = pl.read_parquet(read_root / arm / "eval.parquet").rename(
            {"q_cond": f"{arm}:q", "q_prior": f"{arm}:prior"})
        pairs = pairs.join(t, on=["qid", "drawing_id"], how="left")
    groups = pl.read_parquet(GROUPS / "groups.parquet")
    trained = groups.filter(~pl.col("val"))["f"]
    members = pl.read_parquet(GROUPS / "members.parquet").filter(pl.col("f").is_in(trained.implode()))["key"]
    catalogue = pl.read_parquet(GROUPS / "catalogue.parquet").filter(pl.col("f").is_in(trained.implode()))["key"]
    key = pl.Series(key_ids(pairs["metric_key"]), dtype=pl.UInt64)
    role = np.where(key.is_in(members.implode()).to_numpy(), "member",
                    np.where(key.is_in(catalogue.implode()).to_numpy(), "catalogue", "other"))
    return pairs.with_columns(role=pl.Series(role))


def pairwise(t: pl.DataFrame) -> dict:
    """Truth vs each top-25 rival (served q order) within the truth formula."""
    truth = t.filter("is_true").group_by("qid").agg(
        *[pl.col(f"{a}:q").max().alias(f"t:{a}:q") for a in ARMS],
        *[pl.col(f"{a}:prior").max().alias(f"t:{a}:prior") for a in ARMS[1:]],
        truth_member=(pl.col("role") == "member").any())
    rivals = (t.filter(~pl.col("is_true") & pl.col("served:q").is_finite())
              .with_columns(rank=pl.col("served:q").rank("ordinal", descending=True).over("qid"))
              .filter(pl.col("rank") <= 25)
              .join(truth, on="qid"))
    out = {"truth_queries": truth.height, "truth_members": int(truth["truth_member"].sum())}
    for role, g in rivals.group_by("role"):
        cell = {"pairs": g.height, "queries": g["qid"].n_unique()}
        for a in ARMS:
            cell[f"win:{a}"] = float((g[f"t:{a}:q"] > g[f"{a}:q"]).mean())
        for a in ARMS[1:]:
            pmi_t = g[f"t:{a}:q"] - g[f"t:{a}:prior"]
            pmi_r = g[f"{a}:q"] - g[f"{a}:prior"]
            cell[f"win_pmi:{a}"] = float((pmi_t > pmi_r).mean())
            cell[f"margin_prior:{a}"] = float((g[f"t:{a}:prior"] - g[f"{a}:prior"]).median())
            cell[f"margin_pmi:{a}"] = float((pmi_t - pmi_r).median())
        # Rival's own score change from served: does the continuation lift rivals it trained on?
        for a in ARMS[1:]:
            cell[f"rival_dq:{a}"] = float((g[f"{a}:q"] - g["served:q"]).median())
            cell[f"truth_dq:{a}"] = float((g[f"t:{a}:q"] - g["t:served:q"]).median())
        out[role[0]] = cell
    return out


def attenuation(report: Path) -> dict:
    q = pl.read_parquet(report / "queries_predicted.parquet")
    d = q.with_columns(dq=pl.col("listwise:q") - pl.col("mle:q"),
                       ds=pl.col("listwise:stage2_q") - pl.col("mle:stage2_q"),
                       s2=pl.col("mle:stage2_q"))
    bands = {"stage2 truth at 1": pl.col("s2") == 1.0, "stage2 truth 2-5": (pl.col("s2") < 1) & (pl.col("s2") >= 0.2),
             "stage2 truth 6-25": (pl.col("s2") < 0.2) & (pl.col("s2") > 0), "stage2 truth absent": pl.col("s2") == 0}
    out = {}
    for name, cond in bands.items():
        g = d.filter(cond)
        out[name] = {"queries": g.height, "dq_sum": float(g["dq"].sum()), "ds_sum": float(g["ds"].sum()),
                     "q_up": int((g["dq"] > 0).sum()), "q_down": int((g["dq"] < 0).sum())}
    out["total"] = {"dq_sum": float(d["dq"].sum()), "ds_sum": float(d["ds"].sum()), "queries": d.height}
    return out


def main() -> None:
    read_root, report, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    t = rows(read_root)
    result = {"M1_M2": pairwise(t), "M3": attenuation(report)}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
