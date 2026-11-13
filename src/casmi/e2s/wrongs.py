"""Wrong structures of training molecules, coupled to them, and a pool of structure-only molecules.

A judge copy and an edit copy (`casmi.e2s.data`) are a real structure of a training molecule's formula that is
not the molecule: the judge is told, on the wrong structure's own atoms, which of them touch an entry that
differs from the truth, and an edit copy has those atoms re-decoded into the truth. Both need the wrong
structure's atoms coupled to the truth's (`casmi.e2s.coupling.couple_tensors`), which costs about 20 ms a pair:
several CPU-seconds a training step if the loader workers did it. So it is done here once, and a worker reads a
pair's coupling (a permutation, a byte an atom) and derives the targets from the two graphs.

Wrong structures of an owner, by `SOURCES`:
  mined, hard    its decoys of `casmi.e2s.regions` (the training set's pairs: the inverse model's confusions and
                 the most similar structures of its formula), under that module's identity rules;
  near, random   database isomers of its formula (`casmi.e2s.isomers.Anchors.draw`): `--near` of its `--pool`
                 nearest by Tanimoto and `--random` others. The store is opened with the split's masks, so no
                 draw is a held-out structure or one's competitor, and none is the owner's own identity.
An owner is a corpus structure no training role is denied (`casmi.e2s.data.held_out_keys`) that may anchor a
list (`Anchors.trainable`). A wrong structure that the coupling does not tell from its owner (another drawing:
no differing entry) is the truth and is dropped, as is one the coupling refuses (not the same heavy atoms).

Structure-only molecules (`structures.npy`, `structure_atoms.npy`): `--structures` draws of
`IsomerStore.random` (by source stratum and formula, with replacement: the pool is the draw, duplicates
included) with a graph of at most `--max-atoms` atoms, as graph cache rows.

Layout (`Wrongs`): `off` (structures + 1) into the pairs, by mol id; per pair `rival` (graph cache row),
`source`, `n_diff` (differing entries, by input class) and `perm_off` (pairs + 1) into `perm` (uint8): atom i of
the owner's graph is coupled to atom `perm[i]` of the rival's. Graph cache rows are rows of
`casmi.e2s.graphs.graph_cache`; `pairs.json` records the reading (`check_built`: a build without the record holds
rows of the canonical-tautomer cache and is refused).

`--uncoupled` stops before the couplings: `off`, `rival` and `source` of every pair (what a judge copy that is
only ranked needs: the wrong structure whole, on its own atoms). Such a build drops no pair for being another
drawing of its owner (none of 13,996 pairs of a coupled build of 1,500 owners was).

    python -m casmi.e2s.wrongs --out data/tmp/e2s_20261109/wrongs    # resumable by part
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

from casmi.e2s.coupling import couple_tensors, permuted
from casmi.e2s.data import ROOT, STRUCTURES, Molecules
from casmi.e2s.flow import contrast
from casmi.e2s.graphs import OK, READING, STATUS, Graphs, check_reading
from casmi.e2s.isomers import STORE, IsomerStore
from casmi.receipt import file_digest

SOURCES = ("mined", "hard", "near", "random")
MINED, HARD, NEAR, RANDOM = range(len(SOURCES))
PAIRS = {"mol_id": pl.Int64, "graph": pl.Int64, "rival_graph": pl.Int64, "source": pl.UInt8}


def check_built(path: Path, artefact: str) -> None:
    """Raise unless the build under `path` (this module's or `casmi.e2s.regions`', by its `pairs.json`) holds
    graph cache rows of E2S's reading (`casmi.e2s.graphs.check_reading`)."""
    check_reading(json.loads((path / "pairs.json").read_text())["build"].get("graph"), f"{artefact} under {path}")


class Wrongs:
    """A build's pairs by owner (module docstring). Structures without a pair have none."""

    def __init__(self, path: Path):
        check_built(path, "the wrong structures")
        self.off, self.rival, self.source = (np.load(path / f"{name}.npy") for name in ("off", "rival", "source"))
        self.coupled = (path / "perm.npy").exists()
        if self.coupled:
            self.perm_off, self.perm = np.load(path / "perm_off.npy"), np.load(path / "perm.npy")

    def count(self, mol: int) -> int:
        return int(self.off[mol + 1] - self.off[mol])

    def draw(self, mol: int, k: int, rng: np.random.Generator) -> list[tuple[int, np.ndarray | None]]:
        """At most `k` of structure `mol`'s wrong structures, no one twice: (graph cache row, the coupling; None
        in an uncoupled build)."""
        pairs = self.off[mol] + rng.permutation(self.count(mol))[:k]
        return [(int(self.rival[p]), self.perm[self.perm_off[p] : self.perm_off[p + 1]].astype(np.int64)
                 if self.coupled else None) for p in pairs]
class StructurePool:
    """The structure-only molecules, drawn by size."""

    def __init__(self, path: Path):
        check_built(path, "the structure-only pool")
        atoms = np.load(path / "structure_atoms.npy")
        order = np.argsort(atoms, kind="stable")
        self.rows, self.atoms = np.load(path / "structures.npy")[order], atoms[order]

    def draw(self, k: int, low: int, high: int, rng: np.random.Generator) -> np.ndarray:
        """`k` of the pool's molecules of more than `low` and at most `high` atoms (graph cache rows), each
        equally likely."""
        lo, hi = np.searchsorted(self.atoms, [low, high], side="right")
        assert hi > lo, f"no structure-only molecule of {low + 1} to {high} atoms"
        return self.rows[rng.integers(lo, hi, k)]


def isomer_pairs(owners: pl.DataFrame, store: IsomerStore, graphs: Graphs, near: int, pool: int, random: int,
                 seed: int, workers: int) -> pl.DataFrame:
    """`PAIRS` of `owners` (mol_id, graph, atoms) with their drawn isomers that have a graph of the owner's
    atoms."""
    rows = store.anchors.draw(owners["mol_id"].to_numpy(), near + random, near / max(near + random, 1),
                              np.random.default_rng(seed), pool=pool)  # the nearest first
    drawn = rows >= 0
    smiles = pl.Series("smiles", store.smiles(rows[drawn]))
    rival = graphs.rows(smiles, workers)
    k = np.broadcast_to(np.arange(rows.shape[1]), rows.shape)[drawn]
    pairs = owners[np.nonzero(drawn)[0]].with_columns(
        pl.Series("rival_graph", rival), pl.Series("source", np.where(k < near, NEAR, RANDOM), dtype=pl.UInt8))
    usable = (graphs.status(rival) == STATUS.index(OK)) & (graphs.atoms(rival) == pairs["atoms"].to_numpy())
    return pairs.filter(pl.Series(usable)).select(pl.col(c).cast(t) for c, t in PAIRS.items())


def structure_pool(store: IsomerStore, graphs: Graphs, n: int, max_atoms: int, seed: int, workers: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """(graph cache rows, heavy atoms) of `n` structure-only draws, those with a graph of 2..`max_atoms` atoms."""
    rows = store.random(n, np.random.default_rng(seed))
    rows = rows[store.atoms[rows] <= max_atoms]
    graph = graphs.rows(pl.Series("smiles", store.smiles(rows)), workers)
    atoms = np.where(graphs.status(graph) == STATUS.index(OK), graphs.atoms(graph), 0)
    keep = (atoms >= 2) & (atoms <= max_atoms)
    return graph[keep], atoms[keep].astype(np.uint8)


_GRAPHS: Graphs | None = None


def _couple(task: tuple[np.ndarray, np.ndarray, float, int]) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Per pair (graph rows of the owner and the rival): the coupling (empty for a pair the coupling refuses),
    the number of differing entries by input class (-1 for a refused pair) and whether the coupling is proven
    minimal."""
    global _GRAPHS
    if _GRAPHS is None:
        _GRAPHS = Graphs()
    owner, rival, rounds, seed = task
    rng = np.random.default_rng(seed)
    perms, n_diff, proven = [], np.zeros(len(owner), np.int32), np.zeros(len(owner), bool)
    for i, (a, b) in enumerate(zip(owner.tolist(), rival.tolist(), strict=True)):
        t, r = _GRAPHS.tensors(a), _GRAPHS.tensors(b)
        try:
            c = couple_tensors(t, r, rng=rng, rounds=rounds)
        except ValueError:
            perms.append(np.zeros(0, np.uint8))
            n_diff[i] = -1
            continue
        perms.append(c.perm.astype(np.uint8))
        n_diff[i], proven[i] = len(contrast(t, permuted(r, c.perm))[1]), c.proven
    return perms, n_diff, proven


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--regions", type=Path, default=ROOT / "data/tmp/e2s_20261109/regions")
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--near", type=int, default=3, help="isomers per owner among its nearest")
    ap.add_argument("--pool", type=int, default=8, help="the nearest isomers those are drawn from")
    ap.add_argument("--random", type=int, default=3, help="other isomers per owner")
    ap.add_argument("--structures", type=int, default=2_000_000, help="structure-only draws")
    ap.add_argument("--max-atoms", type=int, default=64)
    ap.add_argument("--owners", type=int, default=0, help="only the first N owners (smoke builds)")
    # Rounds, not seconds: the store is then a function of the seed. On 400 pairs two rounds leave 17.26
    # differing atoms a pair at 2.7 ms where the 20 ms budget leaves 17.20 and no round 19.53.
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--uncoupled", action="store_true", help="the pairs without couplings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--part", type=int, default=1 << 16, help="pairs per saved part")
    args = ap.parse_args()
    assert args.max_atoms <= 255, "a coupling's atom indices are stored as uint8"
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    table, rules = args.out / "pairs.parquet", args.out / "pairs.json"
    # What decides the pairs and how they are cut into parts and seeded: a resumed build must be the same one, and
    # its graph rows (and those of the regions' pairs it takes) are rows of the reading's cache.
    build = {name: getattr(args, name) for name in ("near", "pool", "random", "structures", "max_atoms", "owners",
                                                    "rounds", "seed", "chunk", "part", "uncoupled")}
    build["graph"] = READING
    if not table.exists():
        check_built(args.regions, "the rival regions")
        store = IsomerStore.open(args.store, args.splits)
        mols = Molecules(args.splits, workers=args.workers)
        graphs = mols.graphs
        allowed = ~mols.held_out & store.anchors.trainable
        decoys = pl.read_parquet(args.regions / "pairs.parquet").filter(~pl.col("val")).select(pl.col(c).cast(t) for c, t in PAIRS.items())
        assert allowed[decoys["mol_id"].to_numpy()].all(), f"{args.regions} has a training pair of a held-out owner"
        anchored = allowed & (store.anchors.group >= 0) & (mols.atoms >= 2) & (mols.atoms <= args.max_atoms)
        owners = pl.DataFrame({"mol_id": np.flatnonzero(anchored), "graph": mols.rows[anchored],
                               "atoms": mols.atoms[anchored]})
        if args.owners:
            owners = owners.head(args.owners)
            decoys = decoys.filter(pl.col("mol_id").is_in(owners["mol_id"].implode()))
        isomers = isomer_pairs(owners, store, graphs, args.near, args.pool, args.random, args.seed, args.workers)
        # One pair per (owner, wrong structure): its first source, an owner's pairs together.
        pairs = pl.concat([decoys, isomers]).unique(["mol_id", "rival_graph"], keep="first", maintain_order=True)
        pairs = pairs.sort("mol_id", maintain_order=True)
        # No held-out structure is anyone's wrong structure, as written: the rules above are by key, this by graph.
        assert not np.isin(pairs["rival_graph"].to_numpy(), mols.rows[mols.held_out]).any(), "a held-out structure as a rival"
        graph = np.zeros(0, np.int64)
        if args.structures:
            graph, atoms = structure_pool(store, graphs, args.structures, args.max_atoms, args.seed + 1, args.workers)
            np.save(args.out / "structures.npy", graph)
            np.save(args.out / "structure_atoms.npy", atoms)
        rules.write_text(json.dumps({
            "build": build, "owners": owners.height, "decoy_pairs": decoys.height, "isomer_pairs": isomers.height,
            "structures": len(graph), "store": store.meta["build"],
            "masks": file_digest(store.exclusions)["sha256"],
            "regions": file_digest(args.regions / "pairs.parquet")["sha256"]}, indent=1) + "\n")
        pairs.write_parquet(table.with_suffix(".tmp"))
        table.with_suffix(".tmp").replace(table)
    if (built := json.loads(rules.read_text())["build"]) != build:
        raise SystemExit(f"{args.out} was built with {built}, not {build}")
    pairs = pl.read_parquet(table)
    owner, rival = pairs["graph"].to_numpy(), pairs["rival_graph"].to_numpy()
    print(f"{pairs.height} pairs of {pairs['mol_id'].n_unique()} structures", flush=True)
    mol, source = pairs["mol_id"].to_numpy(), pairs["source"].to_numpy()
    assert (np.diff(mol) >= 0).all()
    n_structures = pl.read_parquet(STRUCTURES, columns=["mol_id"]).height
    deciles = np.arange(0, 101, 10)
    if args.uncoupled:
        np.save(args.out / "off.npy", np.searchsorted(mol, np.arange(n_structures + 1)).astype(np.int64))
        np.save(args.out / "rival.npy", rival)
        np.save(args.out / "source.npy", source)
        per_owner = np.bincount(mol, minlength=n_structures)
        stats = json.loads(rules.read_text()) | {
            "pairs": pairs.height, "structures_with_wrongs": int((per_owner > 0).sum()),
            "wrongs_per_owner_deciles": np.percentile(per_owner[per_owner > 0], deciles).tolist(),
            "by_source": {name: int((source == i).sum()) for i, name in enumerate(SOURCES)},
            "seconds": time.monotonic() - start}
        (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
        print(json.dumps(stats, indent=1), flush=True)
        return
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for p, lo in enumerate(range(0, pairs.height, args.part)):
            path = args.out / f"part{p:05d}.npz"
            if path.exists():
                continue
            hi = min(lo + args.part, pairs.height)
            tasks = [(owner[i : i + args.chunk], rival[i : i + args.chunk], args.rounds, args.seed + i)
                     for i in range(lo, hi, args.chunk)]
            perms, n_diff, proven = [], [], []
            for s, d, ok in tqdm(pool.imap(_couple, tasks), total=len(tasks), desc=path.stem, mininterval=30):
                perms += s
                n_diff.append(d)
                proven.append(ok)
            tmp = args.out / f"tmp_{path.name}"  # outside the parts' glob
            np.savez(tmp, perm=np.concatenate(perms), size=np.array([len(s) for s in perms], np.int64),
                     n_diff=np.concatenate(n_diff), proven=np.concatenate(proven))
            tmp.replace(path)
    parts = [np.load(f) for f in sorted(args.out.glob("part*.npz"))]
    size, n_diff, proven = (np.concatenate([p[name] for p in parts]) for name in ("size", "n_diff", "proven"))
    perm = np.concatenate([p["perm"] for p in parts])
    assert len(size) == pairs.height
    keep = n_diff > 0
    np.save(args.out / "off.npy", np.searchsorted(mol[keep], np.arange(n_structures + 1)).astype(np.int64))
    np.save(args.out / "rival.npy", rival[keep])
    np.save(args.out / "source.npy", source[keep])
    np.save(args.out / "n_diff.npy", n_diff[keep])
    np.save(args.out / "perm_off.npy", np.concatenate([[0], np.cumsum(size[keep])]).astype(np.int64))
    np.save(args.out / "perm.npy", perm[np.repeat(keep, size)])
    per_owner = np.bincount(mol[keep], minlength=n_structures)
    stats = json.loads(rules.read_text()) | {
        "pairs": pairs.height, "kept": int(keep.sum()), "identical": int((n_diff == 0).sum()),
        "refused_by_coupling": int((n_diff < 0).sum()), "proven_minimal": float(proven[keep].mean()),
        "structures_with_wrongs": int((per_owner > 0).sum()),
        "wrongs_per_owner_deciles": np.percentile(per_owner[per_owner > 0], deciles).tolist(),
        "by_source": {name: {"kept": int((keep & (source == i)).sum()), "identical": int(((n_diff == 0) & (source == i)).sum()),
                             "edit_size_deciles": np.percentile(n_diff[keep & (source == i)], deciles).tolist()}
                      for i, name in enumerate(SOURCES) if (keep & (source == i)).any()},
        "seconds": time.monotonic() - start}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
