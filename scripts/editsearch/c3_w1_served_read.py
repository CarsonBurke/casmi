"""Measure the held W1 truth support of served-only founders on the frozen 5% gate."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json
from scripts.editsearch.c3_w1_gate_replay import _baseline
from scripts.editsearch.c3_w1_inject import labels, open_stage, summary, support
from scripts.editsearch.c3_w1_live_score import _load_profile

FORMAT = "c3-w1-served-founder-support-v1"
GATES = Path("tmp/c3_w1_absent_replay_20261125/gate")
STAGE = Path("tmp/c3_w1_inject_20261125/stage")
REFERENCE = Path("tmp/c3_w1_live_beam_20261125")


def read(data: Path, served: Path, out: Path) -> dict:
    gates, stage, ref = data / GATES, data / STAGE, data / REFERENCE
    archive = ref / "profile-batched-05"
    prior_stamp = ref / "kaggle-gate05-workers.json"
    prior = read_json(prior_stamp)
    left, right = (read_json(p / "profile.json") for p in (served, archive))
    if (left["config"].get("founders") != "served-only"
            or "spec2fp_receipt" in left["config"]["source"]["db"]
            or left["config"]["source"]["spectral"] != right["config"]["source"]["spectral"]
            or prior["inputs"]["w4"] != receipt.file_digest(archive / "profile.json")):
        raise ValueError("expected independent served founders and the exact held full-founder reference")
    with usage.Scope() as measured:
        bags, native, _, gate, _ = _baseline(data)
        meta, paths = open_stage(stage)
        control = pl.read_parquet(paths["control"])
        if not control.equals(native.select(control.columns)) or not bags.equals(pl.read_parquet(paths["bags"])):
            raise ValueError("control differs from the known Stage 3 W1 slate")
        a_cost, a_touch, a_new, _ = _load_profile(served, gates, stage, gate, bags, control, budget_pct=5)
        b_cost, b_touch, b_new, _ = _load_profile(archive, gates, stage, gate, bags, control, budget_pct=5)
        request_cols = ["qid", "gate_rank", "formula", "p_absent", "spectra"]
        if not a_cost.select(request_cols).equals(b_cost.select(request_cols)):
            raise ValueError("founder policies changed the exact signed gate, formula or acquisitions")
        keys = ["qid", "key"]
        common = a_new.join(b_new.select(keys), on=keys, how="semi").height
        exact_draws = a_new.join(b_new.select(*keys, "smiles"), on=[*keys, "smiles"], how="semi").height

        held = labels(data, meta, bags)
        outcomes = []
        for touched in (a_touch, b_touch):
            full = pl.concat([control.join(touched.select("bag_id").unique(), on="bag_id", how="anti"), touched])
            outcomes.append(support(held, control, full, touched))
        a, b = outcomes
        old_gains = prior["config"]["gained"]
        if int(b["gained"].sum()) != old_gains or int(b["dropped"].sum()) != prior["config"]["lost"]:
            raise ValueError("full founders changed held support from the exact archived reference")
        result = {
            "requests": len(a_cost), "served": summary(a), "full_founders": summary(b),
            "full_gains_retained": int((a["gained"] & b["gained"]).sum()), "full_gains": old_gains,
            "served_extra_gains": int((a["gained"] & ~b["gained"]).sum()),
            "served_proposals": a_new.height, "full_proposals": b_new.height,
            "common_proposal_keys": common, "common_proposal_drawings": exact_draws,
            "usage": measured.report(),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, receipt.receipt({"gate": gates / "gate.json", "stage": stage / "injection.json",
                                        "served": served / "profile.json", "full": archive / "profile.json",
                                        "full_held_support": prior_stamp},
                                       {"format": FORMAT, "score_read": False, **result}))
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--served", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(read(args.data.resolve(), args.served.resolve(), args.out.resolve()), flush=True)


if __name__ == "__main__":
    main()
