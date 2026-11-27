"""Compose frozen Omni placement with the full W1 OOF DB overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.metric import expected_rr as tie_rr
from scripts.c3_rerank import w1
from scripts.c3_rerank.widen_report import guard_h1
from scripts.editsearch.c3_w1_oof_placement import ACTIONS, SLOTS
from scripts.editsearch.c3_w1_writer_issue import signed
from scripts.iso_unified.evaluate import expected_rr, paired

ROOT = Path("data/tmp/codex_v7_c3_portfolio_20261127")
BUDGETS = (20, 30, 50)
ARMS = ("v2", "v7")
ROW = ("qid", "bag_id", "ik14", "key", "is_true")
QUERY = ("qid", "bag_id", "truth_key", "family", "cls", "guarded", "any_candidate_identity_donor")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def binding(directory: Path, names: tuple[str, ...]) -> tuple[dict, list[Path]]:
    proof_path = directory / "report.json"
    proof = read(proof_path)
    return proof, [proof_path, *(signed(directory / name, proof["outputs"][name]) for name in names)]


def literal_levels(rows: pl.DataFrame, score: str) -> pl.DataFrame:
    """Keep the best finite drawing before assigning each incumbent tie block its first rank."""
    return (
        rows.select(*ROW, score)
        .filter(pl.col(score).is_finite())
        .sort(score, descending=True)
        .with_columns(keyless=pl.when(pl.col("key").is_null()).then("ik14"))
        .unique(["qid", "key", "keyless"], keep="first")
        .with_columns(level=pl.col(score).rank("min", descending=True).over("qid").cast(pl.Int32))
        .select(*ROW, "level")
    )


def plan_arrays(plan: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    if (plan["qid"].is_duplicated().any() or len(plan) != len(bags)
            or not plan["qid"].sort().equals(bags["qid"].sort())
            or plan["keys"].null_count() or plan["slots"].null_count()
            or not (plan["keys"].list.len() == plan["slots"].list.len()).all()):
        raise ValueError("placement plan does not bind the full strict roster")
    if any(tuple(slots) not in ACTIONS or len(keys) != len(set(keys))
           or any(not isinstance(k, str) or len(k) != 14 or not (k.isascii() and k.isupper() and k.isalpha())
                  for k in keys)
           for keys, slots in plan.select("keys", "slots").iter_rows()):
        raise ValueError("invalid novel key or calibrated multi-slot action")
    return (plan.select("qid", "keys", "slots", within=pl.int_ranges(0, pl.col("keys").list.len()))
            .filter(pl.col("keys").list.len() > 0).explode("keys", "slots", "within", empty_as_null=False)
            .rename({"keys": "key", "slots": "slot"})
            .join(bags.select("qid", "bag_id", "truth_key"), on="qid", validate="m:1")
            .with_columns(is_true=pl.col("key") == pl.col("truth_key"), ik14=pl.col("key"),
                          slot=pl.col("slot").cast(pl.Int32)))


class PlacementShelf:
    """Cached exact canonical levels and parent RR for one full-shelf score view."""

    def __init__(self, rows: pl.DataFrame, bags: pl.DataFrame, score: str):
        self.bags = bags
        self.raw_rr = expected_rr(bags.select("bag_id"), rows, (score,))[score].to_numpy()
        self.levels = literal_levels(rows, score)
        self.parent_keys = rows.select("qid", "key").filter(pl.col("key").is_not_null()).unique()
        self.metric = "issued_score"
        self.boundaries = self.levels.group_by("qid").agg(
            n=pl.len().cast(pl.Int32), **{f"gap_{slot}": pl.col("level").filter(
                pl.col("level") >= slot).min() for slot in SLOTS},
        )
        # Insertion respects literal ordinal gap boundaries, exactly as in the archived placement compatibility read.
        self.literal_rr = expected_rr(
            bags.select("bag_id"), self.levels.with_columns((pl.col("level") * -4.).alias(self.metric)),
            (self.metric,),
        )[self.metric].to_numpy()
        self.id = bags["qid"].to_numpy()

    def replay(self, plan: pl.DataFrame) -> tuple[np.ndarray, dict]:
        insert = plan_arrays(plan, self.bags)
        if insert.is_empty():
            return self.raw_rr.copy(), {"acted": 0, "issued_keys": 0, "issued_truths": 0, "literal_tie_changes": 0}
        if len(insert.join(self.parent_keys, on=["qid", "key"], how="semi")):
            raise ValueError("C3 action tries to re-issue an existing parent metric key")
        ids = insert["qid"].unique().sort()
        active = self.levels.join(ids.to_frame(), on="qid", how="semi")
        touched = self.bags.join(ids.to_frame(), on="qid", how="semi").sort("qid")
        boundaries = (self.boundaries.join(ids.to_frame(), on="qid", how="semi")
                      .unpivot(index=["qid", "n"], on=[f"gap_{s}" for s in SLOTS],
                               variable_name="slot", value_name="gap")
                      .with_columns(slot=pl.col("slot").str.strip_prefix("gap_").cast(pl.Int32)))
        active = active.with_columns((pl.col("level") * -4.).alias(self.metric))
        added = insert.join(boundaries, on=["qid", "slot"], how="left", validate="m:1").with_columns(
            level=pl.coalesce("gap", pl.col("n").fill_null(0) + 1).cast(pl.Int32),
        ).with_columns((pl.col("level") * -4. + 2. - pl.col("within") * .25).alias(self.metric))
        cols = [*ROW, self.metric]
        materialized = pl.concat([active.select(cols), added.select(cols)])
        target = expected_rr(touched.select("bag_id"), materialized, (self.metric,))[self.metric].to_numpy()
        idx = np.searchsorted(self.id, ids.to_numpy())
        # This independent rank arithmetic checks tie-block widths and order across shared insertion gaps.
        base = self.literal_rr[idx]
        level = active.group_by("qid").agg(
            truth_level=pl.col("level").filter("is_true").min(),
        )
        rel = (added.join(level, on="qid", how="left", validate="m:1")
               .group_by("qid").agg(
                   wrong_ahead=(pl.col("level") <= pl.col("truth_level")).sum(),
                   fixed_truth=pl.col("is_true").any(),
               ))
        checks = (touched.select("qid").join(level, on="qid", how="left", validate="1:1", maintain_order="left")
                  .join(rel, on="qid", validate="1:1", maintain_order="left"))
        positive = checks["truth_level"].is_not_null().to_numpy()
        if positive.any():
            widths = (active.join(level, on="qid", validate="m:1")
                      .filter(pl.col("level") == pl.col("truth_level"))
                      .group_by("qid").len())
            tied = checks.join(widths, on="qid", how="left", validate="1:1", maintain_order="left")["len"].fill_null(1)
            shifts = checks["wrong_ahead"].to_numpy()
            ordinals = checks["truth_level"].fill_null(1).to_numpy()
            wanted = tie_rr(ordinals[positive] - 1 + shifts[positive], tied.to_numpy()[positive] - 1)
            np.testing.assert_allclose(wanted, target[positive], rtol=0., atol=1.e-14)
        out = self.raw_rr.copy()
        out[idx] = target
        return out, {
            "acted": len(ids), "issued_keys": len(insert), "issued_truths": int(insert["is_true"].sum()),
            "literal_tie_changes": int(np.count_nonzero(base != self.raw_rr[idx])),
        }


def scopes(bags: pl.DataFrame, values: dict[str, np.ndarray], base: np.ndarray) -> dict:
    all_rows = np.ones(len(bags), dtype=bool)
    class_ = bags["cls"].to_numpy()
    read = {"strict": all_rows, "disjoint": ~bags["any_candidate_identity_donor"].to_numpy(),
            "C1": class_ == "C1", "C2": class_ == "C2", "C3": class_ == "C3"}
    return {
        name: {
            "queries": int(keep.sum()),
            "arms": {
                key: {
                    "mrr": float(rr[keep].mean()),
                    "delta_vs_parent": paired((rr - base)[keep], bags["family"].to_numpy()[keep]),
                    "evictions_vs_parent": int((keep & (base > 0) & (rr == 0)).sum()),
                }
                for key, rr in values.items()
            },
        }
        for name, keep in read.items() if keep.any()
    }


def compare(rows: pl.DataFrame, bags: pl.DataFrame, actions: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    if len(rows) != 1_371_319 or len(bags) != 2736 or (~bags["any_candidate_identity_donor"]).sum() != 1713:
        raise ValueError("portfolio read changed exact W1 parent and strict/disjoint populations")
    if rows.select("qid", "ik14").is_duplicated().any():
        raise ValueError("duplicated physical parent drawing")
    bound = rows.join(bags.select("qid", "bag_id", "truth_key"), on=["qid", "bag_id"], how="inner", validate="m:1")
    if not (bound["is_true"] == (bound["key"] == bound["truth_key"]).fill_null(False)).all():
        raise ValueError("parent labels differ from metric-key truth")
    missing = bags.join(bound.select("qid").unique(), on="qid", how="anti")["qid"].to_list()
    if missing != [910]:
        raise ValueError(f"unexpected empty strict W1 slates: {missing}")
    parent = PlacementShelf(bound, bags, "parent_score")
    identical = bound["parent_score"].equals(bound["db_score"], check_names=False)
    overlay = parent if identical else PlacementShelf(bound, bags, "db_score")
    outputs = {"parent": parent.raw_rr, "db": overlay.raw_rr}
    policies, contrasts = {}, {}
    for budget in BUDGETS:
        for arm in ARMS:
            plan = actions.filter(router=arm, budget=budget).select("qid", "keys", "slots")
            stem = f"{arm}_{budget}"
            outputs[stem], orig = parent.replay(plan)
            outputs[f"{stem}_db"], changed = (outputs[stem], orig) if identical else overlay.replay(plan)
            policies[stem] = {"parent": orig, "db": changed}
        for panel, take in (("strict", np.ones(len(bags), dtype=bool)),
                            ("disjoint", ~bags["any_candidate_identity_donor"].to_numpy())):
            fam = bags["family"].to_numpy()[take]
            contrasts[f"{panel}_{budget}"] = {
                "v7_vs_v2": paired((outputs[f"v7_{budget}"] - outputs[f"v2_{budget}"])[take], fam),
                "v7_db_vs_v2": paired((outputs[f"v7_{budget}_db"] - outputs[f"v2_{budget}"])[take], fam),
                "v7_db_vs_v7": paired((outputs[f"v7_{budget}_db"] - outputs[f"v7_{budget}"])[take], fam),
                "v7_db_vs_v2_db": paired((outputs[f"v7_{budget}_db"] - outputs[f"v2_{budget}_db"])[take], fam),
            }
    c12 = bags["cls"].is_in(["C1", "C2"]).to_numpy()
    safety = {
        key: {
            "c1_c2_top25_evictions_vs_parent": int((c12 & (parent.raw_rr > 0) & (rr == 0)).sum()),
            **({"c1_c2_top25_evictions_vs_v2_same_budget": int(
                    (c12 & (outputs["v2_" + key.split("_")[1]] > 0) & (rr == 0)).sum())
               } if key.startswith("v7_") else {}),
        }
        for key, rr in outputs.items()
    }
    return {"scopes": scopes(bags, outputs, parent.raw_rr), "policy_counts": policies, "contrasts": contrasts,
            "identical_w1_db_parent_scores": identical,
            "safety": safety}, bags.select("qid", "family", "cls").with_columns(
        *(pl.Series(key, rr) for key, rr in outputs.items()),
    )


def run(data: Path, root: Path) -> None:
    with usage.Scope() as usage_scope:
        db, db_inputs = binding(root / "db", ("w1.parquet", "w1-queries.parquet"))
        route, route_inputs = binding(root / "route", ("actions.parquet", "scores.parquet"))
        rows = pl.read_parquet(db_inputs[1], columns=[*ROW, "parent_score", "db_score"])
        eval_path = data / "tmp/iso_unified_20261124/eval/w1/eval.json"
        bags_path = signed(eval_path.with_name("bags.parquet"), read(eval_path)["outputs"]["bags.parquet"])
        order = (pl.read_parquet(bags_path, columns=["qid", "bag_id", "variant"])
                 .filter(variant="primary").select("qid", "bag_id"))
        if (len(order) != 2750 or order["bag_id"].is_duplicated().any()
                or rows.select("qid", "bag_id").unique().join(order, on=["qid", "bag_id"], how="anti").height):
            raise ValueError("DB bag identities depart from the signed W1 roster")
        queries = (pl.read_parquet(db_inputs[2], columns=[c for c in QUERY if c != "bag_id"]).filter("guarded")
                   .join(order, on="qid", validate="1:1").sort("qid"))
        actions = pl.read_parquet(route_inputs[1])
        issuing = actions.filter(pl.col("keys").list.len() > 0)
        if issuing.filter(~pl.col("admit") | ~pl.col("available") | pl.col("selection_veto")
                          | ~pl.col("route_rank").is_between(1, pl.col("budget") * 2750 // 100)).height:
            raise ValueError("C3 plan issues outside its signed route, acquisition or exposure scope")
        results, per = compare(rows, queries, actions.cast({"qid": queries.schema["qid"]}))
        route_rr = pl.read_parquet(route_inputs[2])
        for router in ARMS:
            for budget in BUDGETS:
                archived = route_rr.filter(router=router, budget=budget).sort("qid")
                if not archived["qid"].cast(per.schema["qid"]).equals(per["qid"]):
                    raise ValueError("route-only reference changes the strict query denominator")
                np.testing.assert_allclose(archived["rr"].to_numpy(), per[f"{router}_{budget}"].to_numpy(),
                                           rtol=0., atol=1.e-14)
        archive_root, archive, feature, _ = w1._archives(data)
        h1, h1_paths = guard_h1(data, archive_root, archive)
        perm = db["config"]["panels"]["np500-table"]["swap"]
        safety = {"h1_c3_acquisition_guard": h1, "np500_swap_mrr": perm["mrr"],
                  "np500_median_spearman": perm["median_rho"], "np500_passed": perm["passed"]}
        summary = receipt.receipt({
            "db": db_inputs, "route": route_inputs, "w1_roster": [eval_path, bags_path],
            "h1_guard": [archive_root / "oof_final/report.json", feature, *h1_paths.values()],
        }, {
            "format": "v7-c3-db-portfolio-v1", "results": results,
            "bound_sources": {"database": db["config"].get("format"), "routing": route["config"]["p_absent"]},
            "replay_scope": "fixed held placement actions; recompute intact ordinal boundaries on each DB shelf",
            "held_safety": safety,
        })
        tape = root / "joint-query-rr.parquet"
        per.write_parquet(tape)
        summary["outputs"] = {tape.name: receipt.file_digest(tape)}
    summary["usage"] = usage_scope.report()
    receipt.write(root / "joint.json", summary)
    print(json.dumps({"strict": {k: v["mrr"] for k, v in results["scopes"]["strict"]["arms"].items()},
                      "disjoint": {k: v["mrr"] for k, v in results["scopes"]["disjoint"]["arms"].items()},
                      "safety": results["safety"], "usage": summary["usage"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.data.resolve(), args.root.resolve())


if __name__ == "__main__":
    main()
