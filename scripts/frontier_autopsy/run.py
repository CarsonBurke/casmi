"""Replay the guarded four-engine frontier and characterize the shared ranking failures."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.frontier_autopsy.physics import physics
from scripts.frontier_autopsy.ranking import BASES, ENGINES, blockers, cross_fit
from scripts.frontier_autopsy.sources import panels
from scripts.frontier_autopsy.structure import metadata

CASE_KEYS = ["qid", "winner_ik14", "winner_key"]


def tally(frame: pl.DataFrame) -> dict:
    names = ("four_engine_oof", "oracle_rr", *ENGINES, "full", "noprov", "full_2q", "stage2_score",
             "full_plus_four", "noprov_plus_four", "full_2q_plus_four", "stage2_score_plus_four")
    return {
        "n": len(frame), "issued_truth": int(frame["issued_truth"].sum()),
        "all_four_scored_truth": int(frame["four_scored_truth"].sum()),
        "all_four_miss_1": int(frame["shared_miss_1"].sum()),
        "all_four_miss_5": int(frame["shared_miss_5"].sum()),
        "mrr": frame.select(c for c in names if c in frame.columns).mean().row(0, named=True),
    }


def query_strata(query: pl.DataFrame) -> dict:
    strata = {
        "all": pl.lit(True), "mass_ge_550": pl.col("heavy"), "mass_lt_550": ~pl.col("heavy"),
        "sodium": pl.col("has_na"), "chloride": pl.col("has_cl"), "negative": pl.col("has_negative"),
        "single_scan": pl.col("n_scans") == 1, "multi_scan": pl.col("n_scans") > 1,
        "at_least_five_scans": pl.col("n_scans") >= 5, "no_ce": pl.col("no_ce"),
        "some_ce": pl.col("n_ce_scans") > 0,
    }
    if "treecross_copy_clear" in query.columns:
        strata["treecross_copy_clear"] = pl.col("treecross_copy_clear")
        strata["treecross_copy_quarantined"] = ~pl.col("treecross_copy_clear")
    if "writer_guard_clear" in query.columns:
        strata["writer_guard_clear"] = pl.col("writer_guard_clear")
        strata["writer_guard_quarantined"] = ~pl.col("writer_guard_clear")
    for col in ("pool", "cell", "adduct_class"):
        if col in query.columns:
            strata.update({f"{col}/{v}": pl.col(col) == v for v in query[col].drop_nulls().unique().sort().to_list()})
    return {name: tally(take) for name, cond in strata.items() if len(take := query.filter(cond))}


def pair_summary(pairs: pl.DataFrame) -> dict:
    if not len(pairs):
        return {"pairs": 0}
    split = {
        "all": pl.lit(True), "shared_miss_1": pl.col("shared_miss_1"), "shared_miss_5": pl.col("shared_miss_5"),
        "not_shared_miss_5": ~pl.col("shared_miss_5"),
        "shared_miss_5_heavy": pl.col("shared_miss_5") & pl.col("heavy"),
        "shared_miss_5_non_e180": pl.col("shared_miss_5") & (pl.col("pool") != "e180"),
    }
    result = {}
    for tag, cond in split.items():
        take = pairs.filter(cond)
        exact = take.filter(pl.col("physics_status") == "ok")
        same = exact.filter("same_formula")
        tan = take.filter(pl.col("blocker_tanimoto").is_not_null())
        pc = take.filter(pl.col("pc_synonyms_gap").is_not_null())
        tables = {}
        groups = {"all_matched": exact, "same_formula": same}
        if len(same):
            groups |= {"same_formula_close": same.filter(pl.col("blocker_tanimoto") >= .7),
                       "same_formula_far": same.filter(pl.col("blocker_tanimoto") < .7)}
        for label, table in groups.items():
            if not len(table):
                continue
            columns = ("truth_only_tic", "rival_only_tic", "shared_tic", "unexplained_tic",
                       "tight_truth_only_tic", "tight_rival_only_tic", "retained_product_tic")
            tables[label] = {
                "n": len(table), "mean": table.select(pl.col(columns).mean()).row(0, named=True),
                "median": table.select(pl.col(columns).median()).row(0, named=True),
                "class": dict(table.group_by("peak_class").len().iter_rows()),
                "tight_class": dict(table.group_by("tight_peak_class").len().iter_rows()),
                "truth_only_bright": int(table["truth_only_bright"].sum()),
                "tight_truth_only_bright": int(table["tight_truth_only_bright"].sum()),
                "rival_only_bright": int(table["rival_only_bright"].sum()),
                "truth_exclusive_gt_rival_tight": table.filter(pl.col("tight_truth_only_tic") > pl.col("tight_rival_only_tic")).height,
                "truncated_truth_or_blocker": table.filter((pl.col("truth_frag_status") == 1) |
                                                            (pl.col("rival_frag_status") == 1)).height,
            }
        result[tag] = {
            "n": len(take), "engines_above": dict(take.group_by("engines_above").len().iter_rows()),
            "all_heads_same_top": int(take["same_top_blocker"].sum()),
            "tanimoto_known": len(tan), "median_tani": tan["blocker_tanimoto"].median(),
            "close_same_formula": int(tan["close_isomer"].sum()), "popularity_gap_known": len(pc),
            "truth_less_popular": pc.filter(pl.col("pc_synonyms_gap") < 0).height,
            "popularity_gap_median": pc["pc_synonyms_gap"].median(), "physics": tables,
        }
    for label, condition in (
        ("same_formula_close", pl.col("same_formula") & (pl.col("blocker_tanimoto") >= .7)),
        ("same_formula_far", pl.col("same_formula") & (pl.col("blocker_tanimoto") < .7)),
        ("different_formula", ~pl.col("same_formula")),
        ("truth_less_popular", pl.col("pc_synonyms_gap") < 0),
        ("truth_at_least_as_popular", pl.col("pc_synonyms_gap") >= 0),
    ):
        take = pairs.filter(condition)
        result[f"rates/{label}"] = {
            "n": len(take), "shared1": int(take["shared_miss_1"].sum()), "shared5": int(take["shared_miss_5"].sum())}
    return result


def copy_qids(audit: dict, name: str) -> set[int]:
    if name == "np500-table_perm":
        name = "np500-table"
    return set(audit["panels"][name]["registered_exposure_veto_qids"])


def swap_sources(original, swapped, known: set[int]) -> set[int]:
    if not known:
        return set()
    scans = {s for group in original.queries.filter(pl.col("qid").is_in(sorted(known)))["spectra"] for s in group}
    return {qid for qid, group in swapped.queries.select("qid", "spectra").iter_rows() if scans.intersection(group)}


def quarantine(panel, veto: Path, audit: dict, right=None):
    tc = copy_qids(audit, panel.name)
    writer_extra = set()
    if right is not None:
        tc |= swap_sources(right, panel, tc)
        affected = set(right.queries.filter(~pl.col("writer_guard_clear"))["qid"])
        writer_extra = swap_sources(right, panel, affected)
    if not tc <= set(panel.queries["qid"]) or not writer_extra <= set(panel.queries["qid"]):
        raise ValueError("copy veto addresses another panel")
    rows = panel.rows.with_columns(
        *(pl.when(~pl.col("qid").is_in(sorted(tc))).then(pl.col(c)).alias(c)
          for c in ("treecross", "treecross_bi")),
        *(pl.when(~pl.col("qid").is_in(sorted(writer_extra))).then(pl.col(c)).alias(c)
          for c in ("writer", "writer_pmi", "writer_analog", "writer_analog_pmi") if c in panel.rows.columns),
    )
    flags = panel.queries.with_columns(treecross_copy_clear=~pl.col("qid").is_in(sorted(tc)))
    info = panel.provenance | {"treecross_copy_quarantined_qids": sorted(tc),
                               "writer_swap_source_quarantined_qids": sorted(writer_extra)}
    return replace(panel, rows=rows, queries=flags, provenance=info, inputs=[*panel.inputs, veto])


def campaign(data: Path, out: Path, resume: bool = False, veto: Path | None = None) -> dict:
    work = iter(panels(data))
    right, swap = next(work), next(work)
    if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
        raise ValueError("load the matched NP500 right and historical swap lanes first")
    if veto is not None:
        eligibility = json.loads(veto.read_text())["config"]
        swap = quarantine(swap, veto, eligibility, right)
        right = quarantine(right, veto, eligibility)
        work = (quarantine(panel, veto, eligibility) for panel in work)
    results = {}
    for panel, joined in chain(((right, swap),), ((panel, None) for panel in work)):
        name = panel.name
        previous = out / f"{name}.json"
        if resume and previous.exists():
            finished = json.loads(previous.read_text())
            local = [out / f"{name}-queries.parquet", out / f"{name}-pairs.parquet"]
            if [receipt.file_digest(path) for path in local] != finished["inputs"]["outputs"]:
                raise ValueError(f"finished panel {name} no longer binds its outputs")
            results[name] = finished["config"]
            continue
        rank, per, native = cross_fit(panel, joined)
        cases = blockers(panel, native, per)
        q, pairs, struct, structure_inputs = metadata(panel, cases, data)
        physical, audit, physics_inputs = physics(panel, cases.filter(engine="consensus"), data)
        measure = [c for c in physical.columns if c not in cases.columns and c not in pairs.columns]
        pairs = pairs.join(physical.select(*CASE_KEYS, "engine", *measure), on=[*CASE_KEYS, "engine"],
                           how="left", validate="1:1", nulls_equal=True)
        keep = ["qid", "shared_miss_1", "shared_miss_5", "heavy", "pool"]
        q = per.join(q, on="qid", validate="1:1")
        labels = [c for c in ("pool", "cell", "cls", "writer_guard_clear", "treecross_copy_clear") if c in panel.queries.columns and c not in q.columns]
        if labels:
            q = q.join(panel.queries.select("qid", *labels), on="qid", validate="1:1")
        if "pool" not in q.columns:
            q = q.with_columns(pl.lit(name).alias("pool"))
        pairs = pairs.join(q.select(keep), on="qid", validate="m:1")
        q.write_parquet(out / f"{name}-queries.parquet")
        pairs.write_parquet(out / f"{name}-pairs.parquet")
        result = rank | {
            "strata": query_strata(q), "consensus": pair_summary(pairs.filter(engine="consensus")),
            "incumbent_native": pair_summary(pairs.filter(engine="incumbent_native")),
            "structural_audit": struct, "physics_audit": audit, "source_provenance": panel.provenance,
            "swap_provenance": joined.provenance if joined else None,
        }
        paths = [*panel.inputs, *structure_inputs, *physics_inputs, *(joined.inputs if joined else [])]
        member = receipt.receipt({"inputs": sorted(set(paths)),
                                  "outputs": [out / f"{name}-queries.parquet", out / f"{name}-pairs.parquet"],
                                  "scripts": sorted(Path(__file__).parent.glob("*.py"))}, result)
        receipt.write(out / f"{name}.json", member)
        print(json.dumps({"panel": name, "mrr": rank["mrr"], "shared": rank["shared"],
                          "swap": rank.get("swap_mrr")}), flush=True)
        results[name] = result
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--copy-veto", type=Path)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=opts.resume)
    with usage.Scope() as scope:
        results = campaign(opts.data.resolve(), opts.out, opts.resume, opts.copy_veto)
    receipt.write(opts.out / "report.json", {"panels": results, "usage": scope.report()})
    print(json.dumps({"report": str(opts.out / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
