from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, judge, lists, roster

OUT = ROOT / "runs/crossfit/heldout/catalogue_kinds"
SAMPLE = 1500
SEED = 20261212
LOWLIT = 10


def static():
    spec = importlib.util.spec_from_file_location("static_probes", Path(__file__).resolve().parents[1] / "static_probes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kinds(table: pl.DataFrame, source: lists.Lists) -> pl.DataFrame:
    names = source.cat.manifest["prior"]
    have = np.flatnonzero((source.truth_row >= 0) & (source.truth_row < source.cat.n))
    order = np.argsort(source.truth_row[have])
    prior = np.zeros((table.height, len(names)), np.float32)
    prior[have[order]] = np.asarray(source.cat.prior[source.truth_row[have][order]])
    col = {n: prior[:, names.index(n)] for n in ("in_pubchem", "in_coconut", "in_lotus", "log1p_pc_literature")}
    member = (col["in_coconut"] > 0) | (col["in_lotus"] > 0)
    pubchem = col["in_pubchem"] > 0
    low = np.expm1(col["log1p_pc_literature"]) <= LOWLIT + 0.5
    kind = np.select([member & ~pubchem, member & low, member, pubchem], ["np not pubchem", "np low literature", "np high literature", "pubchem not np"], "other")
    stored = np.zeros(table.height, bool)
    stored[have] = True
    return table.select("bag", "mol_id", "cluster", "domain", "store_dropped").with_columns(kind=pl.Series(kind), stored=pl.Series(stored))


def main() -> None:
    table = roster.load()
    source = lists.Lists(lists.instrument_ppm(table, np.arange(table.height)), table)
    k = kinds(table, source).filter(pl.col("stored") & ~pl.col("store_dropped")).with_columns(group=pl.when(pl.col("domain") == "timstof").then(pl.lit("timstof")).otherwise(pl.lit("public")))
    rng = np.random.default_rng(SEED)
    picked = np.sort(np.concatenate([rng.permutation(g["bag"].to_numpy())[:SAMPLE] for _, g in k.group_by("kind", "group")]))
    rr = static().probes(source, picked)
    frame = k.filter(pl.col("bag").is_in(picked.tolist())).sort("bag").with_columns(**{name: pl.Series(v) for name, v in rr.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(OUT / "bags.parquet")
    sizes = {(a, b): n for a, b, n in k.group_by("kind", "group").len().iter_rows()}
    out = {}
    for (kind, group), g in frame.group_by("kind", "group", maintain_order=True):
        label = f"{kind}|{group}"
        report = judge.headline(g["cluster"].to_numpy(), np.full(g.height, label), {name: g[name].to_numpy() for name in rr}, {})["cells"][label]
        out[label] = {"roster_bags": sizes[(kind, group)], "scored": g.height, "clusters": g["cluster"].n_unique(), **{name: v for name, v in report["rr"].items()}}
    (OUT / "kinds.json").write_text(json.dumps(dict(sorted(out.items())), indent=1))
    for label, v in sorted(out.items()):
        print(label, v["roster_bags"], v["scored"], v["clusters"], *(f"{name} {v[name][0]:.3f} [{v[name][1]:.3f},{v[name][2]:.3f}]" for name in rr), flush=True)


if __name__ == "__main__":
    main()
