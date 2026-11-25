"""Verify how many mechanically witnessed z_np routes are exact 2-switches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.compile_cache import grant
from casmi.generate.site_actions import positive_actions, switch_actions
from scripts.editproposer.features import Graphs
from scripts.editproposer.supply import ROW_ID, SEARCH, held_witnesses


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        p.error("set CASMI_CACHE_ROOT to the shared data/cache")
    report = {}
    with usage.Scope() as scope:
        witness, ceiling, inputs = held_witnesses(args.data / SEARCH)
        truths = pl.read_parquet(inputs["true_roster"], columns=["panel", "qid", "smiles", "mkey"])
        parents = pl.read_parquet(inputs["blind_seeds"], columns=[*ROW_ID, "smiles"])
        pairs = (parents.rename({"smiles": "parent"}).join(witness.select(ROW_ID), on=ROW_ID, validate="1:1")
                 .join(truths.rename({"smiles": "target"}), on=["panel", "qid"], validate="m:1")
                 .sort("qid", "source", "rank"))
        drawings = pl.concat([pairs["parent"], pairs["target"]]).unique().sort()
        graphs = Graphs(drawings, CACHE, grant())
        records = []
        for row in pairs.iter_rows(named=True):
            orig, target = graphs.open(row["parent"]), graphs.open(row["target"])
            legal, hits, supported = 0, 0, orig is not None and target is not None
            if supported:
                g = orig[0]
                menu = switch_actions(g)
                legal = len(menu)
                hits = int(positive_actions(g, target[0], row["mkey"], actions=menu).sum())
            records.append({k: row[k] for k in ROW_ID} | {"legal": legal, "hits": hits, "graph_supported": supported})
        rows = pl.DataFrame(records)
        result = rows.filter(pl.col("hits") > 0)
        report = {"all_witnesses": ceiling, "switch_queries": result["qid"].n_unique(),
                  "switch_pairs": len(result), "catalogue_analog_switch_queries": result.filter(
                      pl.col("source") != "writer",
                  )["qid"].n_unique(),
                  "lane_switch_hits": result.group_by("source").agg(
                      pairs=pl.len(), queries=pl.col("qid").n_unique(),
                  ).sort("source").to_dicts()}
        path = args.out / "witness-actions.parquet"
        rows.write_parquet(path)
        binding = receipt.receipt(inputs, {"grammar": "exact masked one-switch"})
        report.update(binding=binding, outputs={path.name: receipt.file_digest(path)})
    report["usage"] = scope.report()
    receipt.write(args.out / "witness-actions.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"binding", "outputs"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
