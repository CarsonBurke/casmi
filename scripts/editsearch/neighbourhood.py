"""Price one round of 2-switch expansion on real seeds: switches per seed, distinct products (WL), RDKit-valid share,
and the time of the compiled enumeration against the RDKit work on survivors. One thread, CPU.

    .venv/bin/python scripts/editsearch/neighbourhood.py --seeds data/tmp/editsearch_20261121/ceiling/seeds.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import RDLogger

from casmi.generate.switch import Graph, apply_switch, from_smiles, switches, to_smiles, units, wl_hash


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--valid-sample", type=int, default=200, help="products per seed sent through RDKit")
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")
    seeds = (pl.read_parquet(args.seeds).filter(pl.col("selector") == "oracle")["seed"].unique()
             .sample(args.n, seed=0).to_list())
    g0 = from_smiles("CCO")
    switches(g0.bonds, g0.hs, units(g0.bonds, g0.hs))  # compile
    rows, t_enum, t_hash, t_rd = [], 0.0, 0.0, 0.0
    rng = np.random.default_rng(0)
    for s in seeds:
        g = from_smiles(s)
        if g is None:
            continue
        t = time.perf_counter()
        sw = switches(g.bonds, g.hs, units(g.bonds, g.hs))
        t_enum += time.perf_counter() - t
        t = time.perf_counter()
        hashes = set()
        prods = []
        for r in sw:
            _, b, h = apply_switch(g.bonds, g.hs, *r[3:])
            x = wl_hash(g.element, h, b)
            if x not in hashes:
                hashes.add(x)
                prods.append((h, b))
        t_hash += time.perf_counter() - t
        pick = rng.choice(len(prods), min(args.valid_sample, len(prods)), replace=False) if prods else []
        t = time.perf_counter()
        valid = sum(to_smiles(Graph(g.element, prods[i][0], prods[i][1])) is not None for i in pick)
        t_rd += time.perf_counter() - t
        rows.append((len(g), len(sw), len(prods), valid / max(len(pick), 1)))
    d = pl.DataFrame(rows, schema=["atoms", "switches", "distinct", "valid_share"], orient="row")
    out = {"seeds": d.height, "atoms_median": d["atoms"].median(), "switches_median": d["switches"].median(),
           "switches_p90": d["switches"].quantile(.9), "distinct_median": d["distinct"].median(),
           "distinct_p90": d["distinct"].quantile(.9), "valid_share_mean": d["valid_share"].mean(),
           "enum_s_per_seed": t_enum / d.height, "apply_hash_us_per_switch": 1e6 * t_hash / d["switches"].sum(),
           "rdkit_ms_per_product": 1e3 * t_rd / max(1, sum(min(args.valid_sample, x) for x in d["distinct"]))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
