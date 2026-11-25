"""Locate the highest scoring exact switch within each independently witnessed menu."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.compile_cache import grant
from casmi.generate.site_actions import positive_actions
from casmi.metric import place
from scripts.editproposer.evaluate import ARMS
from scripts.editproposer.features import Graphs
from scripts.editproposer.supply import ROW_ID, SEARCH, signed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "held", "scores", "witness", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        ap.error("use the shared cache")
    held_manifest = args.held / "held.json"
    score_manifest = args.scores / "score.json"
    witness_manifest = args.witness.with_suffix(".json")
    held, score, witness = (json.loads(p.read_text()) for p in (held_manifest, score_manifest, witness_manifest))
    if score["binding"]["inputs"]["held"] != receipt.file_digest(held_manifest):
        raise ValueError("held score and action pack differ")
    directory = args.data / SEARCH / "inputs"
    blind = directory / "manifest.json"
    if receipt.file_digest(blind) != held["binding"]["inputs"]["blind_manifest"]:
        raise ValueError("held labels differ from the blind physical release")
    truth = signed(directory, "truths.parquet", json.loads(blind.read_text()))
    if witness["binding"]["inputs"]["true_roster"] != receipt.file_digest(truth):
        raise ValueError("the witness labels are from another roster")
    manifest_inputs = {"held": held_manifest, "score": score_manifest, "witness": witness_manifest, "truth": truth}
    with usage.Scope() as scope:
        g = signed(args.held, "held.npz", held)
        s = signed(args.scores, "logits.npz", score)
        with np.load(g, allow_pickle=False) as pack, np.load(s, allow_pickle=False) as logits:
            actions, offsets = pack["actions"], pack["action_off"]
            channels = {arm: logits[arm] for arm in ARMS}
        labelled = (pl.read_parquet(signed(args.held, "parents.parquet", held))
                    .join(pl.read_parquet(signed(args.witness.parent, args.witness.name, witness))
                          .filter(pl.col("hits") > 0).select(ROW_ID), on=ROW_ID, validate="1:1")
                    .join(pl.read_parquet(truth).select("panel", "qid", target="smiles", target_key="mkey"),
                          on=["panel", "qid"], validate="m:1"))
        graph = Graphs(pl.concat([labelled["smiles"], labelled["target"]]).unique().sort(), CACHE, grant())
        ranks = []
        for case in labelled.iter_rows(named=True):
            i = int(case["case"])
            lo, hi = offsets[i:i + 2]
            p, t = (graph.open(case[col]) for col in ("smiles", "target"))
            if p is None or t is None:
                raise ValueError("an exact witness has no fitted graph")
            positive = positive_actions(p[0], t[0], case["target_key"], actions=actions[lo:hi])
            if not positive.any():
                raise ValueError("the stored action menu lost its exact witness")
            for arm in ARMS:
                values = channels[arm][lo:hi]
                higher, tied = place(values, values[positive].max())
                ranks.append({"qid": case["qid"], "arm": arm, "best_action": int(higher.sum() + 1),
                              "tied_alias_rows": int(tied.sum())})
        ranks = pl.DataFrame(ranks)
        per_query = ranks.group_by("arm", "qid").agg(pl.col("best_action").min())
        data = per_query.group_by("arm").agg(pl.len().alias("witness_queries"), pl.col("best_action").median().alias("median"),
                                             *((pl.col("best_action") <= k).sum().alias(f"at{k}") for k in (1, 5, 16, 32, 64))
                                             ).sort("arm").to_dicts()
    result = {"binding": receipt.receipt(manifest_inputs | {"arrays": g, "logits": s}, {"ties": "optimistic action rank"}),
              "witness_parents": len(labelled), "results": data, "usage": scope.report()}
    receipt.write(args.out, result)
    print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    main()
