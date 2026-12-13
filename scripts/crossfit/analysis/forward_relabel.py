from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.data.domains import DOMAIN_INDEX
from casmi.core.molstore import MolStore, mol_cache
from casmi.core.spectra import LIB_INDEX, SpectrumStore
from casmi.models.forward.score import load_model, score_items
from casmi.nn.cuda_graph import use_expandable_segments
from casmi.pipeline.crossfit import OUT, ROOT, component, forward, roster

RUN = ROOT / "runs/crossfit/heldout/forward_relabel"
LABELS = OUT / "panel_labels_20261212_s1.parquet"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212/staged_bags.parquet"
EXPOSURE = ROOT / "data/tmp/exposure_map_20261212/exposure_table.parquet"
CKPT = ROOT / "data/kaggle/assets/data/models/forward.pt"
SERVED = ("enveda-np-examples", "timstof")
CELLS = tuple((f"{lib}|{domain}", lib, domain, None) for lib in ("enveda-np-examples", "enveda-180", "unknown") for domain in ("timstof", "qtof")) + (
    ("drug_plus|timstof", "drug_plus", "timstof", None), ("redrawn 1|timstof", "enveda-np-examples", "timstof", 1), ("redrawn 2|timstof", "enveda-np-examples", "timstof", 2))
SEED = 20261212
FORMULA_CAP = 300
WINDOW_SAMPLE = 200
SCOPES = ("formula", "neighbours", "window")


def chosen(others: int) -> pl.DataFrame:
    labels = pl.read_parquet(LABELS).join(pl.read_parquet(STAGED, columns=["bag", "batch"]), on="bag")
    np_bags = labels.filter((pl.col("cell") == "present|np|timstof") & (pl.col("batch") == 0)).with_columns(
        group=pl.when(pl.col("class") == 1).then(pl.lit("np class 1")).otherwise(pl.lit("np class 2 unpaired")))
    rest = labels.filter((pl.col("cell") == "present|other|timstof") & (pl.col("batch") < 9)).sort("bag")
    rest = rest.sample(min(others, rest.height), seed=SEED).with_columns(group=pl.lit("other timstof"))
    return pl.concat([np_bags, rest]).select("bag", "class", "group")


def sublists(bags: pl.Series) -> pl.DataFrame:
    frame = pl.scan_parquet(forward.LISTS).filter(pl.col("bag").is_in(bags.implode())).collect()
    draw = np.random.default_rng(SEED).random(frame.height)
    frame = frame.with_columns(u=pl.Series(draw), v=pl.Series(np.random.default_rng(SEED + 1).random(frame.height)))
    in_formula = pl.col("same_formula") & (pl.col("is_truth") | (pl.when(pl.col("same_formula") & ~pl.col("is_truth")).then(pl.col("u")).rank("ordinal").over("bag") < FORMULA_CAP))
    in_window = pl.col("is_truth") | (pl.when(~pl.col("is_truth")).then(pl.col("v")).rank("ordinal").over("bag") <= WINDOW_SAMPLE)
    frame = frame.with_columns(formula_scope=in_formula.fill_null(False), window_scope=in_window.fill_null(False))
    return frame.filter(pl.col("formula_scope") | pl.col("window_scope") | pl.col("neighbour")).drop("u", "v")


def score(lists: pl.DataFrame, table: pl.DataFrame, workers: int, pair_budget: int, cache: Path) -> pl.DataFrame:
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    scans = dict(zip(table["bag"].to_list(), table["scans"].to_list(), strict=True))
    molecules = mol_cache(cache)
    rows = molecules.rows(lists["smiles"], workers=workers, chunk=256)
    store = MolStore(molecules)
    ok = store.status[rows] != 2
    items = [(int(m), list(scans[b])) for m, b, k in zip(rows, lists["bag"].to_list(), ok, strict=True) if k]
    judged = np.unique(np.concatenate([np.asarray(s, np.int64) for _, s in items]))
    model, cfg = load_model(CKPT, torch.device("cuda"))
    cfg.pair_budget = pair_budget
    lib_served, domain_served = spectra.lib_id.copy(), spectra.domain_id.copy()
    out = lists.select("bag", "row").with_columns(scored=pl.Series(ok))
    row = model.cond.lib.weight.data[LIB_INDEX["enveda-np-examples"]].clone()
    for name, lib, domain, redraw in CELLS:
        spectra.lib_id, spectra.domain_id = lib_served.copy(), domain_served.copy()
        spectra.lib_id[judged] = LIB_INDEX[lib]
        spectra.domain_id[judged] = DOMAIN_INDEX[domain]
        fresh = row if redraw is None else torch.randn(row.shape, generator=torch.Generator().manual_seed(SEED + redraw)).to(row)
        model.cond.lib.weight.data[LIB_INDEX["enveda-np-examples"]] = fresh
        ll, _ = score_items(model, store, spectra, items, cfg, workers=workers)
        full = np.full(lists.height, np.nan)
        full[ok] = ll
        out = out.with_columns(pl.Series(name, full, nan_to_null=True))
        print(name, "scored", int(ok.sum()), "of", lists.height, flush=True)
    model.cond.lib.weight.data[LIB_INDEX["enveda-np-examples"]] = row
    return out


def per_bag(lists: pl.DataFrame, scores: pl.DataFrame, cell: str) -> pl.DataFrame:
    frame = lists.join(scores.select("bag", "row", pl.col(cell).alias("score")), on=["bag", "row"]).filter(pl.col("score").is_not_null() | pl.col("is_truth"))
    scope = {"formula": pl.col("formula_scope"), "neighbours": pl.col("neighbour"), "window": pl.col("window_scope")}
    return pl.concat([forward._measures(forward._places(frame, "score", scope[s], s)) for s in SCOPES]).filter("covered").with_columns(cell=pl.lit(cell))


def summarise(per: pl.DataFrame, groups: pl.DataFrame, table: pl.DataFrame, exposed: pl.DataFrame, draws: int) -> list[dict]:
    served = "|".join(SERVED)
    info = groups.join(table.select("bag", "cluster", "mol_id"), on="bag").join(exposed, on="mol_id", how="left")
    base = per.filter(pl.col("cell") == served).select("bag", "scope", *(pl.col(m).alias(f"{m}_served") for m in ("rr", "top1", "percentile")))
    wide = per.join(base, on=["bag", "scope"]).join(info, on="bag")
    rng = np.random.default_rng(SEED)
    slices = {"all": pl.lit(True), "trained on its spectra": pl.col("trained"), "not trained on its spectra": ~pl.col("trained"),
              "nearest fit-fold molecule <= .55": pl.col("nearest_in_fit") <= 0.55, "nearest fit-fold molecule > .55": pl.col("nearest_in_fit") > 0.55}
    out = []
    for name, keep in slices.items():
        for key, g in wide.filter(keep).sort("group", "scope", "cell").group_by(["group", "scope", "cell"], maintain_order=True):
            if not g.height:
                continue
            row = dict(zip(("group", "scope", "cell"), key, strict=True)) | {"slice": name, "bags": g.height, "clusters": g["cluster"].n_unique()}
            cluster = g["cluster"].to_numpy()
            for m in ("rr", "top1", "percentile"):
                row[m] = forward._boot(g[m].to_numpy().astype(np.float64), cluster, draws, rng)
                delta = (g[m] - g[f"{m}_served"]).to_numpy().astype(np.float64)
                row[f"{m}_minus_served"] = forward._boot(delta, cluster, draws, rng)
            delta = (g["rr"] - g["rr_served"]).to_numpy()
            row["better_worse_same"] = [int((delta > 1e-12).sum()), int((delta < -1e-12).sum()), int((np.abs(delta) <= 1e-12).sum())]
            out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--others", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pair-budget", type=int, default=500_000)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--cache", type=Path, default=OUT / "forward_relabel_cache")
    args = parser.parse_args()
    use_expandable_segments()
    RUN.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    groups = chosen(args.others)
    if not (RUN / "lists.parquet").exists():
        sublists(groups["bag"]).write_parquet(RUN / "lists.parquet")
    lists = pl.read_parquet(RUN / "lists.parquet")
    if not (RUN / "scores.parquet").exists():
        score(lists, table, args.workers, args.pair_budget, args.cache).write_parquet(RUN / "scores.parquet")
    scores = pl.read_parquet(RUN / "scores.parquet")
    cells = [c[0] for c in CELLS]
    per = pl.concat([per_bag(lists, scores, c) for c in cells])
    per.write_parquet(RUN / "per_bag.parquet")
    arm = component.from_exposure_table(EXPOSURE, "forward_v2", "forward", exposed=True, bits=component.EXPOSURE_BITS["measured"])
    trained = pl.DataFrame({"mol_id": np.flatnonzero(arm.trained)}).with_columns(pl.col("mol_id").cast(table.schema["mol_id"]), trained=pl.lit(True))
    staged = pl.read_parquet(STAGED, columns=["bag", "nearest_in_fit"])
    exposed = table.select("mol_id").unique().join(trained, on="mol_id", how="left").with_columns(pl.col("trained").fill_null(False))
    rows = summarise(per, groups.join(staged, on="bag"), table, exposed, args.draws)
    judged = {}
    for scope, mark in (("formula", "formula_scope"), ("window", "window_scope")):
        path = RUN / f"lists_{scope}.parquet"
        usable = lists.join(scores.select("bag", "row", "scored"), on=["bag", "row"]).filter(pl.col("scored") | pl.col("is_truth")).drop("scored")
        usable.filter(pl.col(mark) | pl.col("neighbour") if scope == "formula" else pl.col(mark)).write_parquet(path)
        for c in cells:
            res = forward.judge_forward(arm, scores.filter(pl.col(c).is_not_null()).select("bag", "row", pl.col(c).alias("score")), lists_path=path, table=table, draws=args.draws)
            judged[f"{scope}|{c}"] = {k: res[k] for k in ("column", "bags", "coverage", "cells", "by_exposure", "by_nearest_training_molecule")}
    (RUN / "forward_relabel.json").write_text(json.dumps({"checkpoint": str(CKPT.relative_to(ROOT)), "formula_cap": FORMULA_CAP, "window_sample": WINDOW_SAMPLE,
                                                          "rows_scored": int(scores["scored"].sum()), "rows": scores.height, "paired": rows, "judge_forward": judged}, indent=1))
    for r in rows:
        if r["slice"] == "all":
            print(r["group"], r["scope"], r["cell"], r["bags"], "rr", [round(x, 3) for x in r["rr"]], "top1", round(r["top1"][0], 3), "pct", round(r["percentile"][0], 3),
                  "d_rr", [round(x, 3) for x in r["rr_minus_served"]], "d_pct", [round(x, 4) for x in r["percentile_minus_served"]], r["better_worse_same"])


if __name__ == "__main__":
    main()
