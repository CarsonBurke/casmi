"""Rival regions: for every corpus structure, the atoms where real same-formula rivals differ from it.

The rival-contrast masks of `casmi.e2s.flow` hide exactly what separates a structure from a rival a ranker has
to tell it from. A structure's rivals here are its mined decoys (`data/decoys/mined.parquet`, the inverse
model's own confusions, best rank first), then its hard decoys (`hard.parquet`, most similar first), of its
formula and another key. Each is coupled to the structure (`casmi.e2s.coupling.couple_tensors`: an atom
bijection with few differing bond types, hydrogen counts and charges) and the region is the structure's atoms
that touch a differing entry. The number of differing entries per pair is the edit size masks without a rival
are sized by (`FlowConfig.edit_sizes`; `stats.json` holds its deciles).

Two sets, by who owns the region (red-team change F):

  training    (the directory itself) owners no training role is denied (`casmi.e2s.data.held_out_keys`), with
              rivals that are neither a held-out structure nor a held-out structure's competitor
              (`forbidden_keys`: the retired forward v4 data's rule, extended to every query's key). A region
              would otherwise mark, on a training molecule, where a held-out structure differs from it.
  validation  (`val/`) the held-out structures that are no evaluation query's, with any rival that is no
              evaluation query's structure either: a validation molecule's own competitors are exactly what
              the training rule forbids. Training never opens this set. `val/candidates.parquet` lists those
              rivals (the ones the coupling tells from their owner): the validation ranking of
              `casmi.e2s.train`.

A rival's identity is its metric key recomputed from its SMILES, as the retired forward v4 data did, besides the
key the decoy table stores: `stats.json` has how often the two disagree and how many rivals only the recomputed
key refused.

Pairs and regions are of E2S's graphs as drawn (`casmi.e2s.graphs`): `pairs.json` records the reading of the
pairs' graph cache rows and each set's `graph.json` that of its regions (`casmi.e2s.flow.Regions`); a build
without the records was made on canonical tautomers and is refused.

    python -m casmi.e2s.regions --out data/tmp/e2s_20261109/regions    # resumable by part
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from casmi.e2s.coupling import BUDGET, couple_tensors, permuted
from casmi.e2s.data import ROOT, STRUCTURES, held_out_keys
from casmi.e2s.flow import Regions
from casmi.e2s.graphs import OK, READING, STATUS, Graphs
from casmi.eval.candidates import metric_keys

DECOYS = ROOT / "data/decoys"
SOURCES = ("mined", "hard")


def forbidden_keys(held: pl.DataFrame, workers: int) -> pl.Series:
    """Keys no training rival may have: those of the held-out structures `held` (mol_id, key, formula, smiles)
    and of their competitors (the decoys the tables own for them, and every general decoy of a held-out
    formula), as stored and as recomputed from the SMILES."""
    parts = [held.select("key", "smiles")]
    for name in ("hard", "foreign", "mined"):
        parts.append(pl.scan_parquet(DECOYS / f"{name}.parquet").filter(
            pl.col("mol_id").is_in(held["mol_id"].to_list())).select("key", "smiles").collect())
    parts.append(pl.scan_parquet(DECOYS / "decoys.parquet").filter(
        pl.col("formula").is_in(held["formula"].unique().to_list())).select("key", "smiles").collect())
    blocked = pl.concat(parts).unique("smiles")
    fresh = metric_keys(blocked["smiles"].to_list(), workers)
    return pl.concat([blocked["key"], fresh["key"]]).drop_nulls().unique()


def rival_pairs(splits: Path, rivals: int, val_rivals: int, max_atoms: int, workers: int) -> tuple[pl.DataFrame, dict]:
    """(mol_id, graph, source, rival_graph, smiles, val): each structure of 2..`max_atoms` heavy atoms with up to
    `rivals` of its rivals (`val_rivals` for a validation owner, `val`), mined first, both as graph cache rows;
    and what the identity rules did."""
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "formula", "smiles"])
    graphs = Graphs()
    rows = graphs.rows(corpus["smiles"], workers)
    atoms = np.where(graphs.status(rows) == STATUS.index(OK), graphs.atoms(rows), 0)
    held = corpus["key"].is_in(held_out_keys(splits).tolist())
    queried = pl.read_parquet(splits / "queries.parquet", columns=["key"])["key"].unique()
    forbidden = forbidden_keys(corpus.filter(held), workers)
    owners = corpus.select("mol_id", pl.col("key").alias("owner_key"), pl.col("formula").alias("owner_formula"),
                           pl.Series("graph", rows), pl.Series("atoms", atoms), held.alias("held")).filter(
        pl.col("atoms").is_between(2, max_atoms) & ~(pl.col("held") & pl.col("owner_key").is_in(queried.implode())))
    # By the stored key first, a few more than wanted: the metric key is recomputed for those alone.
    allowed = pl.when(pl.col("held")).then(~pl.col("key").is_in(queried.implode())).otherwise(~pl.col("key").is_in(forbidden.implode()))
    wanted = pl.when(pl.col("held")).then(val_rivals).otherwise(rivals)
    found = []
    for source, (name, by, descending) in enumerate((("mined", "rank", False), ("hard", "tanimoto", True))):
        t = pl.read_parquet(DECOYS / f"{name}.parquet", columns=["mol_id", "formula", "key", "smiles", by])
        t = t.join(owners, on="mol_id").filter(
            (pl.col("formula") == pl.col("owner_formula")) & (pl.col("key") != pl.col("owner_key"))
            & pl.col("key").is_not_null() & allowed)
        t = t.sort("mol_id", by, "key", descending=[False, descending, False]).filter(
            pl.int_range(pl.len()).over("mol_id") < 2 * wanted)
        found.append(t.select("mol_id", "graph", "atoms", "owner_key", "held", "key", "smiles", source=pl.lit(source, pl.UInt8)))
    pairs = pl.concat(found)
    fresh = metric_keys(pairs["smiles"].unique().to_list(), workers).rename({"key": "metric_key"})
    pairs = pairs.join(fresh, on="smiles", how="left", maintain_order="left")
    metric = pl.col("metric_key")
    passes = metric.is_not_null() & (metric != pl.col("owner_key")) & pl.when(pl.col("held")).then(
        ~metric.is_in(queried.implode())).otherwise(~metric.is_in(forbidden.implode()))
    stats = {"rivals_by_stored_key": pairs.height,
             "metric_key_differs": pairs.filter(metric.is_null() | (metric != pl.col("key"))).height,
             "refused_by_metric_key_only": pairs.filter(~passes).height,
             "refused_by_metric_key_only_training": pairs.filter(~passes & ~pl.col("held")).height}
    pairs = pairs.filter(passes).unique(["mol_id", "metric_key"], keep="first", maintain_order=True)
    pairs = pairs.sort("mol_id", "source", maintain_order=True).filter(pl.int_range(pl.len()).over("mol_id") < wanted)
    rival = graphs.rows(pairs["smiles"], workers)
    # A rival is usable with a graph of the owner's atoms (a rival of the formula has them unless it has none).
    usable = (graphs.status(rival) == STATUS.index(OK)) & (graphs.atoms(rival) == pairs["atoms"].to_numpy())
    pairs = pairs.select("mol_id", "graph", "source", pl.Series("rival_graph", rival), "smiles",
                         pl.col("held").alias("val")).filter(pl.Series(usable))
    return pairs, stats


_GRAPHS: Graphs | None = None


def _regions(task: tuple[np.ndarray, np.ndarray, float, int]) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Per pair (graph rows of the owner and the rival): the owner's atoms touching a differing entry, the number
    of differing entries (-1 for a pair the coupling refuses: not the same atoms, whatever the decoy table's
    formula says) and whether the coupling is proven minimal."""
    global _GRAPHS
    if _GRAPHS is None:
        _GRAPHS = Graphs()
    owner, rival, budget, seed = task
    rng = np.random.default_rng(seed)
    sets, n_diff, proven = [], np.zeros(len(owner), np.int32), np.zeros(len(owner), bool)
    for i, (a, b) in enumerate(zip(owner.tolist(), rival.tolist(), strict=True)):
        t, r = _GRAPHS.tensors(a), _GRAPHS.tensors(b)
        try:
            c = couple_tensors(t, r, budget, rng)
        except ValueError:
            sets.append(np.zeros(0, np.uint8))
            n_diff[i] = -1
            continue
        r = permuted(r, c.perm)
        pair, node = t.bonds != r.bonds, (t.hs != r.hs) | (t.charge != r.charge)
        sets.append(np.flatnonzero(pair.any(1) | node).astype(np.uint8))
        n_diff[i], proven[i] = c.n_diff, c.proven
    return sets, n_diff, proven


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--rivals", type=int, default=4)
    ap.add_argument("--val-rivals", type=int, default=7, help="rivals of a validation owner (its ranking's candidates)")
    ap.add_argument("--max-atoms", type=int, default=64)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--part", type=int, default=1 << 16, help="pairs per saved part")
    args = ap.parse_args()
    assert args.max_atoms <= 255, "a region's atom indices are stored as uint8"
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    table, rules = args.out / "pairs.parquet", args.out / "pairs.json"
    # What decides the pairs and how they are cut into parts and seeded: a resumed build must be the same one, and
    # its pairs' graph rows are rows of the reading's cache.
    build = {name: getattr(args, name) for name in ("rivals", "val_rivals", "max_atoms", "budget", "chunk", "part")}
    build["graph"] = READING
    if not table.exists():
        pairs, stats = rival_pairs(args.splits, args.rivals, args.val_rivals, args.max_atoms, args.workers)
        rules.write_text(json.dumps(stats | {"build": build}, indent=1) + "\n")
        pairs.write_parquet(table.with_suffix(".tmp"))
        table.with_suffix(".tmp").replace(table)
    if (built := json.loads(rules.read_text()).get("build")) != build:
        raise SystemExit(f"{args.out} was built with {built}, not {build}")
    pairs = pl.read_parquet(table)
    owner, rival = pairs["graph"].to_numpy(), pairs["rival_graph"].to_numpy()
    print(f"{pairs.height} pairs of {pairs['mol_id'].n_unique()} structures", flush=True)
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for p, lo in enumerate(range(0, pairs.height, args.part)):
            path = args.out / f"part{p:05d}.npz"
            if path.exists():
                continue
            hi = min(lo + args.part, pairs.height)
            tasks = [(owner[i : i + args.chunk], rival[i : i + args.chunk], args.budget, i) for i in range(lo, hi, args.chunk)]
            sets, n_diff, proven = [], [], []
            for s, d, ok in tqdm(pool.imap(_regions, tasks), total=len(tasks), desc=path.stem, mininterval=30):
                sets += s
                n_diff.append(d)
                proven.append(ok)
            tmp = args.out / f"tmp_{path.name}"  # outside the parts' glob
            np.savez(tmp, atom=np.concatenate(sets), size=np.array([len(s) for s in sets], np.int64),
                     n_diff=np.concatenate(n_diff), proven=np.concatenate(proven))
            tmp.replace(path)
    parts = [np.load(f) for f in sorted(args.out.glob("part*.npz"))]
    size, n_diff, proven = (np.concatenate([p[name] for p in parts]) for name in ("size", "n_diff", "proven"))
    atom = np.split(np.concatenate([p["atom"] for p in parts]), np.cumsum(size)[:-1])
    assert len(size) == pairs.height
    # A rival that does not differ under the coupling (another drawing of the structure) marks nothing.
    n_structures = pl.read_parquet(STRUCTURES, columns=["mol_id"]).height
    val = pairs["val"].to_numpy()
    sets: dict[bool, list[list[np.ndarray]]] = {v: [[] for _ in range(n_structures)] for v in (False, True)}
    for m, v, s in zip(pairs["mol_id"].to_list(), val.tolist(), atom, strict=True):
        if len(s):
            sets[v][m].append(s)
    Regions.write(args.out, sets[False])
    Regions.write(args.out / "val", sets[True])
    pairs.with_columns(pl.Series("n_diff", n_diff)).filter(pl.col("val") & (pl.col("n_diff") > 0)).select(
        "mol_id", "smiles", "source", "n_diff").write_parquet(args.out / "val/candidates.parquet")
    deciles = np.arange(0, 101, 10)
    source, train = pairs["source"].to_numpy(), ~val & (n_diff > 0)
    by_source = {name: n_diff[(source == i) & train] for i, name in enumerate(SOURCES)}
    stats = json.loads(rules.read_text()) | {
        "pairs": pairs.height, "validation_pairs": int(val.sum()),
        "structures_with_region": sum(bool(s) for s in sets[False]),
        "validation_structures_with_region": sum(bool(s) for s in sets[True]), "identical": int((n_diff == 0).sum()),
        "refused_by_coupling": int((n_diff < 0).sum()),
        "proven_minimal": float(proven.mean()), "region_atoms_deciles": np.percentile(size[train], deciles).tolist(),
        "edit_size_deciles": {name: np.percentile(d, deciles).tolist() for name, d in by_source.items() if len(d)},
        "edit_size_deciles_all": np.percentile(n_diff[train], deciles).tolist(), "seconds": time.monotonic() - start}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
