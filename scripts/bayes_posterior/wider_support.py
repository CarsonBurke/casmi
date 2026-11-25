"""Count attainable exact-key coverage on the archived, unscored W1 request extension."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.bayes_posterior.beam_inputs import LIVE, load
from scripts.editsearch.c3_w1_live_profile import FORMAT, requests


def run(data: Path, out: Path) -> None:
    live = data / LIVE
    profile_path, stage_path = live / "profile/profile.json", live / "score-stage/live.json"
    with usage.Scope() as scope:
        profile, stage = read_json(profile_path), read_json(stage_path)
        if (profile["config"]["format"] != FORMAT or 40 not in profile["config"]["budgets"]
                or stage["inputs"]["gate"] != profile["inputs"]["gate"]
                or stage["inputs"]["old_stage"] != profile["inputs"]["stage"]):
            raise ValueError("wider nominations lack the same signed original W1 decision authority")
        gate_input = require_digest(Path(stage["config"]["paths"]["gate_queries"]), stage["inputs"]["gate_queries"])
        notes = {
            p: require_digest(profile_path.parent / p, profile["outputs"][p])
            for p in ("raw.parquet", "novel.parquet", "cost.parquet")
        }
        cost = pl.read_parquet(notes["cost.parquet"]).cast({"qid": pl.UInt32}).sort("gate_rank")
        gate = requests(pl.read_parquet(gate_input), max_budget=40)
        if (len(cost) != 1100 or not cost.select("qid", "p_absent", "gate_rank").equals(
                gate.select("qid", "p_absent", "gate_rank"))):
            raise ValueError("wider request rows differ from the fixed raw-absence prefix")
        earlier = require_digest(stage_path.parent / "cost.parquet", stage["outputs"]["cost.parquet"])
        if not pl.read_parquet(earlier).sort("gate_rank").equals(cost.head(550)):
            raise ValueError("wider request profile changes the signed scored prefix")
        bags_path = Path(stage["config"]["paths"]["old_stage"]).with_name("bags.parquet")
        old_stage = read_json(Path(stage["config"]["paths"]["old_stage"]))
        query_bags = pl.read_parquet(require_digest(bags_path, old_stage["outputs"]["bags.parquet"]))
        bound = cost.select("qid").join(query_bags.select("qid", "spectra"), on="qid", how="left",
                                        validate="1:1", maintain_order="left")
        if not bound.equals(cost.select("qid", "spectra")):
            raise ValueError("wider calls used different query acquisitions")

        pack = load(data)
        raw = pl.read_parquet(notes["raw.parquet"]).cast({"qid": pl.UInt32}).sort("qid", "rank")
        novel = pl.read_parquet(notes["novel.parquet"]).cast({"qid": pl.UInt32}).sort("qid", "rank")
        stable = raw.join(pack.control.select("qid", mkey="key"), on=["qid", "mkey"], how="anti")
        if (raw.select("qid", "mkey").is_duplicated().any() or raw.select("qid", "rank").is_duplicated().any()
                or not raw["rank"].is_between(1, 25).all()
                or raw.join(cost.select("qid"), on="qid", how="anti").height
                or not stable.sort("qid", "rank").equals(novel)):
            raise ValueError("wider beam keys differ from the frozen label-free K25 issue policy")
        hit = (novel.join(pack.queries.select("qid", pl.col("truth_key").alias("mkey")), on=["qid", "mkey"], how="semi")
               .select("qid", new_truth=pl.lit(True)))
        old_hit = (pack.control.join(pack.queries.select("qid", pl.col("truth_key").alias("key")),
                                    on=["qid", "key"], how="semi").select("qid", old_truth=pl.lit(True)))
        audit = (cost.select("qid", "gate_rank", "new", "evicted").join(pack.queries.select("qid", "guarded"), on="qid",
                    validate="1:1").join(hit, on="qid", how="left", validate="1:1")
                 .join(old_hit, on="qid", how="left", validate="1:1")
                 .with_columns(pl.col("old_truth", "new_truth").fill_null(False)).sort("gate_rank"))
        if audit.filter(pl.col("old_truth") & pl.col("new_truth")).height:
            raise ValueError("a certified novel truth was already in the original roster")
        den = pack.queries["guarded"].sum()
        groups = {}
        for name, mask in (("scored_prefix", pl.col("gate_rank") <= 550),
                           ("unscored_extension", pl.col("gate_rank") > 550),
                           ("whole_profile", pl.lit(True))):
            result = audit.filter(mask & pl.col("guarded"))
            reached = result["new_truth"].sum()
            groups[name] = {"requests": len(result), "new_truths": reached, "prior_truths": result["old_truth"].sum(),
                            "issued": result["new"].sum(), "strict_w1_denominator": den, "rescue_ceiling": reached / den}
        if groups["scored_prefix"]["new_truths"] != 47:
            raise ValueError("wider census fails to reproduce the signed scored prefix truth support")
        out.mkdir(parents=True, exist_ok=True)
        target = out / "request-support.parquet"
        audit.write_parquet(target)
        report = receipt.receipt(pack.sources | notes | {"profile": profile_path, "gate_queries": gate_input}, {
            "groups": groups, "usage": scope.report(),
        })
        report["outputs"] = {target.name: receipt.file_digest(target)}
        receipt.write(out / "read.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
