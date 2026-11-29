"""Score the frozen z_np writer diagnostic with the selected spectral residual.

The five-formula writer's log-joint order is the control. Its top-formula
drawings keep their occupied positions, and all other draws stay fixed.
This diagnostic has no v7-fix issue tape and does not enter the ship gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.slotfill import Weights
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.c2_next.replay import WEIGHT_FILE, WEIGHTS_SHA, bound, panel_owners, summary

ARCHIVE = Path("tmp/c3_open_20261126/z_np/blind_v4")
PLAN = "18f79580eb38a801742710e719e0181479d2efbbdeddfeb8860f632cc197c9c5"
PROPOSALS = "80bced2bf6084330fbce7b8527bf59ced0e5c596dbdcf59b4f132260e6301788"
READ = "99d989cc42afe3d85250f17208e5561a5ea221decff0c14d979dc44c712683cd"
LABELS = Path("tmp/c3_search_20261124/inputs/truths.parquet")
LABELS_SHA = "17b5a4a70475a51c7630f07652df67268f7d11fb0610ec07a6d6c6694d6ea7a4"


def opens(data):
    source = data / ARCHIVE
    plan = json.loads(bound(source / "plan.json", PLAN).read_text())
    proposals = json.loads(bound(source / "proposals.json", PROPOSALS).read_text())
    roster = pl.read_parquet(bound(source / "roster.parquet", plan["outputs"]["roster.parquet"]))
    prompts = pl.read_parquet(bound(source / "plan.parquet", plan["outputs"]["plan.parquet"]))
    if len(roster) != 204 or prompts["qid"].n_unique() != 203:
        raise ValueError("z_np roster differs from the frozen writer diagnostic")
    queries = prompts.filter(formula_rank=1).select("qid", "spectra")
    draws = (pl.read_parquet(bound(source / "log_joint.parquet", proposals["outputs"]["log_joint.parquet"]))
             .sort("qid", "drawing_rank").with_columns(ik14=pl.col("drawing_rank").cast(pl.String)))
    if (draws.select("qid", "drawing_rank").is_duplicated().any()
            or draws.join(queries, on="qid", how="anti").height):
        raise ValueError("z_np archive has inconsistent prompt or drawing identities")
    target = draws.filter(formula_rank=1).select("qid", "ik14", "smiles", q="logp")
    return roster, queries, draws, target.with_columns(prior=pl.lit(None, pl.Float64))


def rerank(draws, score, q_coefficient):
    """Move the scored top-formula candidates among their original slots."""
    if score.select("qid", "ik14").is_duplicated().any():
        raise ValueError("z_np score tape has multiple reads of a drawing")
    joined = draws.join(score, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
    active = joined.filter((pl.col("formula_rank") == 1) & pl.col("q_delta").is_not_null())
    if active.height != score.height:
        raise ValueError("z_np score tape addresses rows outside the top formula")
    slots = active.select("qid", "drawing_rank").with_columns(slot=pl.int_range(pl.len()).over("qid"))
    order = (active.with_columns(evidence=pl.col("log_joint") + q_coefficient * pl.col("q_delta"))
             .sort("qid", "evidence", "drawing_rank", descending=[False, True, False])
             .select("qid", "ik14").with_columns(slot=pl.int_range(pl.len()).over("qid")))
    return (joined.join(order.join(slots, on=["qid", "slot"], validate="1:1")
                        .select("qid", "ik14", arm_rank="drawing_rank"), on=["qid", "ik14"], how="left",
                        validate="1:1", maintain_order="left")
            .with_columns(arm_rank=pl.coalesce("arm_rank", "drawing_rank")))


def diagnostic(data, roster, draws, score, q_coefficient, workers):
    registry = panel_owners(data).filter(panel="z_np").select("qid", "truth_key", "family")
    labels = (pl.read_parquet(bound(data / LABELS, LABELS_SHA), columns=["qid", "panel", "pool", "smiles", "mkey"])
              .filter(panel="clean_z", pool="z_np").select("qid", truth_key="mkey", truth_smiles="smiles"))
    owners = roster.join(registry, on="qid", how="left", validate="1:1").join(
        labels, on=["qid", "truth_key"], how="left", validate="1:1",
    )
    if owners["truth_smiles"].null_count():
        raise ValueError("z_np diagnostic lacks the complete signed truth join")
    rows = rerank(draws, score, q_coefficient)
    need = rows.filter((pl.col("drawing_rank") <= 25) | (pl.col("arm_rank") <= 25))
    keys = keys_sharing(need["smiles"], owners["truth_smiles"], workers,
                        groups=need["qid"], target_groups=owners["qid"])
    hits = (need.with_columns(metric_key=pl.Series(np.char.decode(keys, "ascii")))
            .join(owners.select("qid", "truth_key"), on="qid", validate="m:1")
            .filter(pl.col("metric_key") == pl.col("truth_key"))
            .group_by("qid").agg(base_rank=pl.col("drawing_rank").min(), arm_rank=pl.col("arm_rank").min()))
    result = owners.select("qid", "family").join(hits, on="qid", how="left", validate="1:1")
    for name in ("base", "arm"):
        rank = pl.col(f"{name}_rank")
        result = result.with_columns(pl.when(rank <= 25).then(rank).alias(f"{name}_rank"))
        result = result.with_columns((1 / pl.col(f"{name}_rank")).fill_null(0.).alias(f"{name}_rr"))
    result = result.with_columns(delta=pl.col("arm_rr") - pl.col("base_rr"))
    archived = json.loads(bound(data / ARCHIVE / "read.json", READ).read_text())["config"]["log_joint"]
    if (result["base_rank"].count() != archived["top25"] or not np.isclose(
            result["base_rr"].mean(), archived["mrr25"], rtol=0., atol=1e-12)):
        raise ValueError("z_np baseline differs from the frozen log-joint read")
    return result, {"scope": "five-formula log-joint diagnostic", "plan": PLAN, "proposals": PROPOSALS, "read": READ,
                    "labels": receipt.file_digest(check_unsealed(data / LABELS)), "scored": len(score),
                    **summary(result)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data, scores, out = map(check_unsealed, (args.data, args.scores, args.out))
    checkpoint = json.loads((scores / "manifest.json").read_text())
    if checkpoint.get("format") != "casmi-c2-next-held-q-v1" or "z_np" not in checkpoint["panels"]:
        raise ValueError("z_np diagnostic requires the sealed held score tape")
    q = pl.read_parquet(bound(scores / "z_np.parquet", checkpoint["panels"]["z_np"]["output"]))
    weights = Weights.load(bound(data / WEIGHT_FILE, WEIGHTS_SHA))
    with usage.Scope() as scope:
        roster, _, draws, _ = opens(data)
        q_coef = float(weights.coef[weights.names.index("q_gap")])
        rr, report = diagnostic(data, roster, draws, q, q_coef, workers=min(4, grant()))
        out.mkdir(parents=True, exist_ok=False)
        rr.write_parquet(out / "rr.parquet")
        receipt.write(out / "report.json", {**report, "usage": scope.report()})


if __name__ == "__main__":
    main()
