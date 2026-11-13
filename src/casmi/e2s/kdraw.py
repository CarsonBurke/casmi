"""Per-structure RDKit work of `casmi.e2s.kgroups` (scaffolds, generated rows' drawings), in a
module that imports no torch: its worker processes import only this (torch is ~0.9 GB a process)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.e2s.isomers import _batches, _pool_map
from casmi.generate.cuts import couple
from casmi.generate.products import SeedGraphs, seed_of


def _scaffolds(smiles: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else ""
        out.append(scaf or s)  # an acyclic molecule is its own scaffold
    return out


def scaffold_split(smiles: list[str], r_share: float, workers: int) -> np.ndarray:
    """True where a molecule is in R: its scaffold's hash falls in the lowest `r_share` of the hash range."""
    scafs = [x for part in _pool_map(_scaffolds, _batches(smiles, 4096), workers) for x in part]
    u = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") >> 11 for s in scafs],
                 np.float64) / 2.0**53  # uniform on [0, 1), exact in float64
    return u < r_share


_GRAPHS: dict[str, SeedGraphs] = {}


def _draw(task: tuple[str, list[tuple[str, list[tuple[int, str]]]]]) -> list[str | None]:
    """Generated rows' SMILES as drawn (`products.Product.smiles`): per seed (its stored SMILES), each (site, sub)
    coupled on the core of the seed's cut `site`. A seed not in graphs/ is made from its SMILES, as reach makes it
    (`reach._seed`). None: the seed is rejected, has no such cut (graphs/ of other rows) or the coupling fails."""
    path, work = task
    graphs = _GRAPHS.get(path)
    if graphs is None:
        graphs = _GRAPHS[path] = SeedGraphs(Path(path))
    out: list[str | None] = []
    for smiles, products in work:
        at = graphs.find(smiles)
        seed = graphs.seed(at) if at >= 0 else seed_of(smiles)
        out += [couple(seed.cuts[site][0], (sub,)) if seed is not None and 0 <= site < len(seed.cuts) else None
                for site, sub in products]
    return out


def drawings(rows: pl.DataFrame, graphs: Path, workers: int, batch: int = 2048) -> list[str | None]:
    """`_draw` of `rows` (seed_smiles, site, sub; reach's graphs/ in `graphs`), in the rows' order, a seed's rows
    in one task."""
    o = rows.select("seed_smiles", "site", "sub").with_row_index("i").sort("seed_smiles", "i")
    seeds, sites, subs = o["seed_smiles"].to_list(), o["site"].to_list(), o["sub"].to_list()
    tasks: list[tuple[str, list]] = []
    work: list[tuple[str, list[tuple[int, str]]]] = []
    a, size = 0, 0
    for b in range(1, len(seeds) + 1):
        if b == len(seeds) or seeds[b] != seeds[a]:
            work.append((seeds[a], list(zip(sites[a:b], subs[a:b], strict=True))))
            size += b - a
            a = b
            if size >= batch or b == len(seeds):
                tasks.append((str(graphs), work))
                work, size = [], 0
    flat = [s for part in _pool_map(_draw, tasks, workers) for s in part]
    out: list[str | None] = [None] * len(flat)
    for i, s in zip(o["i"].to_list(), flat, strict=True):
        out[i] = s
    return out
