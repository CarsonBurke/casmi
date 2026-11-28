"""Cross independent reserve and W1 queries with two equal-width formula pools on CPU."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from numba import set_num_threads

from casmi import compile_cache, receipt, usage
from casmi.metric import grouped_rr
from casmi.specworld.analog_delta import AnalogDeltaReader
from casmi.specworld.analog_delta_training import AnalogBatch, CompactAnalogBatch, score_compact_slate
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs, read
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.profile_analog_delta import DATA, ROOT, geometry_context, pack_geometry, signed_slots
from scripts.specworld.read_analog_delta_quarter import held_tables
from scripts.specworld.union_native_stock import SELECTION_SHA
from scripts.specworld.union_selection_roles import SELECTION

QUOTA = ((1, "catalogue_rank", 6), (2, "writer_rank", 3), (4, "edit_moves", 3))
RIVALS = sum(count for _, _, count in QUOTA)
DRAWING = ["key", "smiles", "formula"]
ROSTER = ROOT / "specreader-hard-negatives/packed"
ROSTER_SHA = "5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63"


def queries(source, inputs, context):
    _, reserve, _ = signed_slots(source, inputs, 4)
    proof = read(inputs.bind(ROOT / "selection-roles/manifest.json", SELECTION_SHA))
    keys = pl.read_parquet(inputs.bind(ROOT / "selection-roles/keys.parquet", proof["outputs"]["keys.parquet"]))
    inventory = pl.read_parquet(inputs.bind(DATA / SELECTION / "roster.parquet", proof["inputs"]["selection_roster"]),
                                columns=["mol_id", "metric_key", "formula"])
    identities = keys.select("qid", key="metric_key").join(
        inventory.select(qid=pl.col("mol_id").cast(pl.Int64), key="metric_key", formula="formula"),
        on=["qid", "key"], validate="1:1",
    )
    corpus = pl.read_parquet(inputs.bind(DATA / "corpus/structures.parquet"), columns=["mol_id", "smiles", "formula"])
    val = (reserve.select("qid", scan=pl.col("spectra").list.first())
           .join(identities, on="qid", validate="1:1")
           .join(corpus.select(qid=pl.col("mol_id").cast(pl.Int64), smiles="smiles", formula="formula"),
                 on=["qid", "formula"], validate="1:1").with_columns(component=pl.lit(-1, dtype=pl.Int32)))
    drawn, bags, families = held_tables("w1", inputs)
    family_roles = (families.with_columns(family=pl.concat_str(pl.lit("murcko:"), "scaffold"))
                    .join(context[1].select("family", "component").unique(), on="family", how="left", validate="m:1"))
    w1 = (drawn.filter("is_true").sort("cell_index").unique("bag_id", maintain_order=True)
          .select("bag_id", *DRAWING).join(bags.select("bag_id", "qid", scan=pl.col("spectra").list.first()),
                                          on="bag_id", validate="1:1")
          .join(family_roles.select("qid", "component"), on="qid", validate="1:1")
          .drop("bag_id").with_columns(pl.col("component").fill_null(-1).cast(pl.Int32)))
    if (len(val), len(w1)) != (134, 1181):
        raise ValueError("the shift probe requires the signed reserve and W1 inventories")
    return {"reserve": val, "w1": w1}, drawn


def formula_pools(inputs, drawn, panels):
    common = set(panels["reserve"]["formula"]) & set(panels["w1"]["formula"])
    proof = read(inputs.bind(ROSTER / "manifest.json", ROSTER_SHA))
    part = proof["parts"][0]
    folder = ROSTER / part["path"]
    manifest = read(inputs.bind(folder / "manifest.json", part["manifest"]))
    tape = inputs.bind(folder / "negatives.parquet", manifest["outputs"]["negatives.parquet"])
    roster = (pl.scan_parquet(tape).filter(pl.col("formula").is_in(sorted(common)))
              .select("metric_key", "smiles", "formula", "source_flags", *(rank for _, rank, _ in QUOTA))
              .rename({"metric_key": "key"}).collect())
    release = (drawn.filter(~pl.col("is_true") & pl.col("formula").is_in(sorted(common)))
               .sort("cell_index").unique(["formula", "key"], maintain_order=True))
    training = {}
    for flag, rank, _ in QUOTA:
        candidates = (roster.filter((pl.col("source_flags") & flag) != 0).sort(rank, "key", "smiles", nulls_last=True)
                      .unique(["formula", "key"], maintain_order=True))
        training[flag] = by_formula(candidates)
    return training, by_formula(release)


def by_formula(candidates):
    return {formula: rows.select("key", "smiles").rows()
            for (formula,), rows in candidates.group_by("formula", maintain_order=True)}


def slates(panels, training, release):
    layouts = {}
    for panel, frame in panels.items():
        routes, rows = [], {"roster": [], "release": []}
        for query in frame.sort("qid").iter_rows(named=True):
            formula, truth = query["formula"], query["key"]
            archived = [row for row in release.get(formula, ()) if row[0] != truth][:RIVALS]
            if len(archived) < RIVALS:
                continue
            seen, selected = {truth}, []
            for flag, _, count in QUOTA:
                picked = []
                for key, smiles in training[flag].get(formula, ()):
                    if key not in seen:
                        picked.append((key, smiles, flag))
                        seen.add(key)
                    if len(picked) == count:
                        break
                selected.extend(picked)
            if len(selected) != RIVALS:
                continue
            qid = 5_000_000 + len(routes)
            routes.append({"qid": qid, "condition_scan": query["scan"], "component": query["component"],
                           "swap_qid": None, "peak_scan": None})
            for pool, candidates in (("roster", selected), ("release", [(key, smi, 0) for key, smi in archived])):
                truth_row = (qid, truth, query["smiles"], formula, True, 0)
                negative = [(qid, key, smiles, formula, False, flag) for key, smiles, flag in candidates]
                rows[pool].extend(sorted([truth_row, *negative], key=lambda item: item[1]))
        if not routes:
            raise ValueError(f"no {panel} queries have support in both equal-width pools")
        columns = ["qid", *DRAWING, "positive", "source_flags"]
        layouts[panel] = (pl.DataFrame(routes), {pool: pl.DataFrame(items, schema=columns, orient="row")
                                                for pool, items in rows.items()})
    # Compare only formulas represented by both query sources after complete pool matching.
    formulas = set(layouts["reserve"][1]["roster"]["formula"]) & set(layouts["w1"][1]["roster"]["formula"])
    for panel, (routes, rows) in layouts.items():
        rows = {pool: frame.filter(pl.col("formula").is_in(sorted(formulas))) for pool, frame in rows.items()}
        layouts[panel] = routes.join(rows["roster"].select("qid").unique(), on="qid", how="semi"), rows
    if not formulas:
        raise ValueError("no common formulas remain after requiring both pools on both query panels")
    return layouts, sorted(formulas)


@torch.inference_mode()
def score_union(model, stage, folder, rows):
    if stage["owners"] != rows.filter("positive")["qid"].to_list():
        raise ValueError("union tile owners differ from the diagnostic slate order")
    shape = AnalogBatch(**stage["shape"])
    compact = CompactAnalogBatch(shape, max(item["live_donors"] for item in stage["files"]))
    matrices, coverage = [], []
    for item in stage["files"]:
        dense = torch.from_numpy(np.load(folder / item["name"], allow_pickle=False))
        values = compact.views(compact.pack(dense, item["live_donors"]))
        matrix, _ = score_compact_slate(model, values, shape.owners)
        count = item["owners"]
        valid = values["eligible"][:count]
        matrices.append(matrix[:count][valid].numpy())
        coverage.append((values["lane"][:count] > 0).any(-1)[valid].numpy())
    scores = np.concatenate(matrices)
    supported = np.concatenate(coverage)
    if len(scores) != len(rows) or not np.isfinite(scores).all():
        raise ValueError("shift scoring requires every exact-key drawing")
    return rows.select("qid", "key", "smiles").with_columns(score=pl.Series(scores), supported=pl.Series(supported))


def score_cell(pool, union):
    rows = pool.join(union, on=["qid", "key", "smiles"], validate="1:1", maintain_order="left")
    if len(rows) != len(pool) or not (rows.group_by("qid").len()["len"] == RIVALS + 1).all():
        raise ValueError("diagnostic cell lost an exact-key tuple")
    truth = rows["positive"].to_numpy()
    scores = rows["score"].to_numpy()
    supported = rows["supported"].to_numpy()
    rr = grouped_rr(np.arange(0, len(rows), RIVALS + 1), truth, scores, rows["key"].to_numpy())
    query_rr = rows.filter("positive").select("formula").with_columns(rr=pl.Series(rr))
    per_formula = dict(query_rr.group_by("formula").agg(pl.col("rr").mean()).iter_rows())
    return {"bags": len(rr), "mrr_at_25": float(rr.mean()), "formula_balanced_mrr": float(np.mean(list(per_formula.values()))),
            "truth_donor_support": float(supported[truth].mean()), "rival_donor_support": float(supported[~truth].mean()),
            "formula_mrr": per_formula}


def diagnose(fit, out):
    began = time.perf_counter()
    workers = compile_cache.grant()
    set_num_threads(workers)
    torch.set_num_threads(workers)
    inputs = Inputs()
    gate = read(inputs.bind(fit / "epoch-one.json"))
    if gate["passed"] or gate["epoch"] != 1:
        raise ValueError("this diagnostic requires a stopped epoch-one distribution gate")
    state = torch.load(inputs.bind(fit / "epoch-one.pt", gate["checkpoint"]), weights_only=True, map_location="cpu")
    model = AnalogDeltaReader(state["edit_channels"], state["condition_channels"])
    model.load_state_dict(state["model"])
    model.eval()
    source = open_signed_fit(read_peak_features=False)
    context = geometry_context(source, inputs, fold=4)
    panels, drawn = queries(source, inputs, context)
    layouts, formulas = slates(panels, *formula_pools(inputs, drawn, panels))
    native = inputs.bind(source.packed.parent / "smiles.parquet")
    setup = time.perf_counter() - began
    print({"stage": "matching", "formulas": len(formulas), "wall_s": setup}, flush=True)
    data = {}
    for panel, (route, pools) in layouts.items():
        start = time.perf_counter()
        # Use identical independent null controls in both cells by vetoing the union's candidates and donors.
        union = pl.concat(tuple(pools.values())).unique(["qid", "key", "smiles"]).sort("qid", "key", "smiles")
        width = int(union.group_by("qid").len()["len"].max())
        with TemporaryDirectory(dir=out.parent) as scratch:
            folder = Path(scratch)
            stage = pack_geometry(folder, source, route, union, native, None, np.empty(0, np.int64), inputs,
                                  fold=4, owners_per_tile=16, candidate_width=width, context=context)
            packed = time.perf_counter()
            values = score_union(model, stage, folder, union)
        data[panel] = {"pack_wall_s": packed - start, "score_wall_s": time.perf_counter() - packed}
        print({"stage": "union", "panel": panel, **data[panel]}, flush=True)
        for pool, rows in pools.items():
            report = score_cell(rows, values)
            data[panel][pool] = report
            print({"panel": panel, "pool": pool, **{k: v for k, v in report.items() if k != "formula_mrr"}}, flush=True)
    def balanced(panel, pool):
        return data[panel][pool]["formula_balanced_mrr"]

    pools = {panel: balanced(panel, "roster") - balanced(panel, "release") for panel in data}
    sources = {pool: balanced("reserve", pool) - balanced("w1", pool) for pool in ("roster", "release")}
    return {"gate": receipt.file_digest(fit / "epoch-one.json"), "rivals": RIVALS, "formulas": formulas,
            "setup_wall_s": setup, "wall_s": time.perf_counter() - began, "cells": data,
            "formula_balanced_roster_minus_release": pools, "formula_balanced_reserve_minus_w1": sources,
            "inputs": inputs.digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope:
        result = diagnose(check_unsealed(args.fit), out)
        receipt.write(out, result | {"usage": scope.report()})


if __name__ == "__main__":
    main()
