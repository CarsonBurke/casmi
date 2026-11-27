"""Measure an optimistic rank-slot bound on the sealed synthetic family read."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from scripts.frontier_autopsy.ranking import Layout
from scripts.frontier_autopsy.sources import FORWARD, forward_fit
from scripts.lotus_eb.posterior import Catalogue, RANK_WEIGHTS, STRENGTH, _memberships, tie_positions
from scripts.lotus_eb.run import ID, ROOT, anchor_rows, prepare
from scripts.w1_autopsy.inputs import GUARD_ID, WIDE_GUARD

ARMS = ("native", "known-family", "exact-family", "any-rank")
DRAWINGS = ("bag_id", "qid", "row", "ik14")


def _annotation_bits(table: pl.DataFrame) -> dict[str, int]:
    mask_expr = pl.lit(0, pl.UInt8)
    for i, rank in enumerate(RANK_WEIGHTS):
        present = pl.col(rank).list.len() > 0
        if rank in {"species", "genus"}:
            present |= pl.col(f"pooled_{rank}").list.len() > 0
        mask_expr += present.cast(pl.UInt8) * (1 << i)
    bits = table.select("ik14", mask=mask_expr).filter(pl.col("mask") != 0)
    return dict(bits.iter_rows())


def _guarded_w1_census(data: Path, index: pl.DataFrame) -> tuple[dict, list[Path]]:
    seal, sources = forward_fit(data)
    root = data / FORWARD
    side = signed(root / "w1.json", seal["panels"]["w1"])
    binding = json.loads(side.read_text())
    tape = signed(root / "w1.parquet", binding["output"])
    stage_path = signed(data / "tmp/path_ion_fit_20261126/eval/w1/manifest.json", binding["binding"]["stage"])
    stage = json.loads(stage_path.read_text())
    rows = stage_path.with_name("rows.parquet")
    if sealed_stamp(rows) != stage["outputs"]["rows.parquet"]:
        raise ValueError("W1 native candidate ordinal tape changed")

    evaluation = data / "tmp/iso_unified_20261124/eval/w1/eval.json"
    bags = signed(evaluation.with_name("bags.parquet"), json.loads(evaluation.read_text())["outputs"]["bags.parquet"])
    guard = data / WIDE_GUARD / "manifest.json"
    guard_seal = json.loads(guard.read_text())
    flags_path = guard.with_name("w1-query-flags.parquet")
    signed(flags_path, guard_seal["outputs"][flags_path.name])
    flags = pl.read_parquet(flags_path, columns=[*GUARD_ID, "exclude_from_strict_w1"]).sort("qid")
    primary = pl.scan_parquet(bags).filter(variant="primary").select(GUARD_ID).collect().sort("qid")
    if (guard_seal["inputs"]["w1_bags"] != receipt.file_digest(bags)
            or not primary.equals(flags.select(GUARD_ID)) or flags["exclude_from_strict_w1"].null_count()):
        raise ValueError("strict W1 guard disagrees with the original query slate")
    included = flags.filter(~pl.col("exclude_from_strict_w1")).select("bag_id", "qid")
    if included.height != 2736:
        raise ValueError("unexpected strict W1 census population")
    identity = pl.read_parquet(rows, columns=[*DRAWINGS, "key"])
    raw = pl.read_parquet(tape, columns=[*DRAWINGS, "forward_v3_ll"])
    scored = identity.join(raw, on=DRAWINGS, validate="1:1")
    if len(scored) != len(identity) or len(scored) != len(raw) or not scored["forward_v3_ll"].is_finite().all():
        raise ValueError("W1 full native likelihood and candidate inputs disagree")
    candidates = (
        scored.join(included, on=["bag_id", "qid"], how="semi")
        .select("qid", "ik14", native="forward_v3_ll",
                key=pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")), panel=pl.lit("w1-strict"))
        .sort(*ID, "native", "ik14", descending=[False, False, True, False])
        .unique([*ID, "key"], keep="first", maintain_order=True)
    )
    anchors = anchor_rows(candidates)
    catalog = Catalogue(index, anchors["ik14"].unique())
    return ({"queries": len(included), **catalog.census(anchors, index)},
            [*sources, side, tape, stage_path, rows, evaluation, bags, guard, flags_path])


def bound(data: Path, root: Path) -> None:
    with usage.Scope() as scope:
        report_path = root / "read/report.json"
        report = json.loads(report_path.read_text())
        index_path = root / "index/taxonomy.parquet"
        index = pl.read_parquet(signed(index_path, report["inputs"]["index"][1]))
        primary_path = signed(root / "read/query-rr.parquet", report["outputs"]["query-rr.parquet"])
        primary = pl.read_parquet(primary_path).filter(view="single-family").select(*ID, "native", "batch").sort(ID)
        cohort = {
            str(b["batch"]): (b["single_family"], b["queries"] - 1)
            for b in report["config"]["cohorts"]["batches"]
        }
        queries, candidates, sources = prepare(data)
        bits = _annotation_bits(index)
        family_lists = dict(index.filter(pl.col("family").list.len() > 0).select("ik14", "family").iter_rows())
        counts = _memberships(index, "family").group_by("family").agg(pl.col("weight").sum())
        p0 = dict(counts.with_columns(pl.col("weight") / pl.col("weight").sum()).iter_rows())
        q = queries.join(primary, on=ID, how="inner", validate="1:1").sort(ID)
        if q.is_empty():
            raise ValueError("written primary read has no matched family challenge")
        prepared = candidates.join(q.select(ID), on=ID, how="semi")
        family_bit = 1 << tuple(RANK_WEIGHTS).index("family")
        reports = []
        for queries_part in q.partition_by("panel"):
            rows = prepared.filter(panel=queries_part["panel"][0]).sort(
                "qid", "native", "ik14", descending=[False, True, False],
            )
            layout = Layout.from_rows(rows, queries_part)
            scores = rows["native"].to_numpy()
            families = np.asarray([bits.get(key, 0) for key in rows["ik14"]], dtype=np.uint8)
            annotations = [family_lists.get(key, ()) for key in rows["ik14"]]
            batches = dict(queries_part.select("qid", "batch").iter_rows())
            formula, truth = rows["formula"].to_numpy(), rows["is_true"].to_numpy()
            qid = rows["qid"].to_numpy()
            edges = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(scores)]
            output = {arm: scores.copy() for arm in ARMS[1:]}
            for a, b in zip(edges[:-1], edges[1:], strict=True):
                eligible = a + tie_positions(scores[a:b], formula[a:b])
                family_slots = eligible[families[eligible] & family_bit != 0]
                name, peers = cohort[batches[qid[a]]]
                if len(family_slots) >= 2:
                    frequency = np.array([float(name in annotations[i]) / len(annotations[i]) for i in family_slots])
                    lr = np.log((STRENGTH + peers * frequency / p0[name]) / (STRENGTH + peers))
                    amended = scores[family_slots] + RANK_WEIGHTS["family"] * np.clip(lr, -2., 2.)
                    output["known-family"][family_slots[np.argsort(-amended, kind="stable")]] = scores[family_slots]
                true = np.flatnonzero(truth[a:b])
                if len(true) != 1:
                    continue
                t = a + true[0]
                if t not in eligible or not families[t]:
                    continue
                for arm, required in (("exact-family", family_bit), ("any-rank", 0xff)):
                    shared = eligible[(families[t] & families[eligible] & required) != 0]
                    if len(shared):
                        best = shared[0]  # already in descending native order
                        output[arm][[best, t]] = scores[[t, best]]
            reports.append(queries_part.select(ID).with_columns(
                pl.Series("native", layout.rr(scores)),
                *(pl.Series(arm, layout.rr(updated)) for arm, updated in output.items()),
            ))
        rr = pl.concat(reports).sort(ID)
        if not rr.select(*ID, "native").equals(primary.select(*ID, "native")):
            raise ValueError("slot opportunity diagnostic did not reproduce the signed baseline")
        stats = {arm: {
            "mrr": rr[arm].mean(), "delta": (rr[arm] - rr["native"]).mean(),
            "improved_queries": int((rr[arm] > rr["native"]).sum()),
        } for arm in ARMS}
        w1, census_sources = _guarded_w1_census(data, index)
        result = receipt.receipt(
            {"primary": [report_path, primary_path], "annotation": index_path,
             "frozen": list(dict.fromkeys([*sources, *census_sources]))},
            {"queries": len(rr), "scope": "label-informed optimistic slot bound; no scores enter primary",
             "results": stats, "strict_w1_census": w1},
        )
    result["usage"] = scope.report()
    receipt.write(root / "read/opportunity.json", result)
    print(json.dumps(result["config"] | {"usage": result["usage"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    bound(args.data, args.root)


if __name__ == "__main__":
    main()
