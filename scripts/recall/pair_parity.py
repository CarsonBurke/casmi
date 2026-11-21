"""Parity of the device-built graph pair codes (`casmi.molgraph.graph_pairs`) with the host build they replace.

The reference is the former host fill (`_reference_pairs`: a BFS per molecule, codes written into a rows x L x L
array, as `casmi.molgraph._fill` did up to commit aee7efb), applied to the same packing. Molecules: a random sample
of the inverse catalogue export (its records, as the A0 embedder reads them), the shared graph cache's records of
edge-case SMILES (empty graphs, salts and other disconnected graphs, chains longer than MAX_SPD, fused rings), all
collated into the scorer's tower shape. Every code of every chunk must be equal.

    pair_parity.py OUT.json [--molecules N] [--device cpu|cuda] [--compile] [--positions ROWS.npy RANGES.npy]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi.forward.data import (
    N_BOND_CODES,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_MASKED,
    SPD_SELF,
    shortest_paths,
)
from casmi.inverse.data import FingerprintStore, fp_cache
from casmi.inverse.embed import EXPORT, Dense, Export, dense_of
from casmi.inverse.score import TOWER_SHAPE, molecule_chunks
from casmi.molgraph import HEADER, MAX_ATOMS, GraphStore, graph_cache, graph_pairs
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.roster import Roster

EDGE_SMILES = [
    "", "not a molecule", "C", "[Na+].[Cl-]", "CC(=O)[O-].[Na+]", "C" * 40, "C" * 17, "CCCCCCCCCCCCCCCCCO",
    "c1ccc2cc3ccccc3cc2c1", "C1CC2CCC1CC2", "OC1C(O)C(O)C(CO)OC1OC1C(O)C(O)C(O)C(CO)O1", "C#CC#CC#CC#C",
    "O=C(O)CCCCCCC/C=C\\CCCCCCCC.O=C(O)CCCCCCCCCCCCCCCCC", "[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1",
    "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C",
]


@njit(cache=True)
def _reference_pairs(data, off, row, start, row_len, pair):
    """The former host build: pair codes of each gathered molecule i at token row row[i] from start[i]."""
    pair[:] = SPD_MASKED * N_BOND_CODES + NO_BOND
    for r in range(pair.shape[0]):
        for t in range(row_len):
            pair[r, t, t] = SPD_SELF * N_BOND_CODES + NO_BOND
    spd = np.empty((MAX_ATOMS, MAX_ATOMS), np.int64)
    for i in range(len(row)):
        r = row[i]
        if r < 0:
            continue
        o, rec = start[i], off[i]
        n = data[rec]
        m = data[rec + 1] + 256 * data[rec + 2]
        bd = rec + HEADER + n * N_ATOM_FEAT
        bf = bd + 2 * m
        bonds = np.empty((m, 2), np.int64)
        for b in range(m):
            bonds[b, 0] = data[bd + 2 * b]
            bonds[b, 1] = data[bd + 2 * b + 1]
        shortest_paths(n, bonds, spd)
        for u in range(n):
            for v in range(n):
                pair[r, o + 1 + u, o + 1 + v] = spd[u, v] * N_BOND_CODES
            pair[r, o, o + 1 + u] = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
            pair[r, o + 1 + u, o] = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
        for b in range(m):
            u, v = bonds[b, 0], bonds[b, 1]
            t = data[bf + b * N_BOND_FEAT]
            pair[r, o + 1 + u, o + 1 + v] += t
            pair[r, o + 1 + v, o + 1 + u] += t


def check(fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray,
          device: torch.device, build=graph_pairs) -> dict:
    """Collate these molecules into tower chunks and compare every pair code of every chunk."""
    chunks = molecule_chunks(TOWER_SHAPE, fps, graphs, fp_rows, graph_rows)
    L, R = TOWER_SHAPE.graph_row_len, TOWER_SHAPE.graph_rows
    ref = np.empty((R, L, L), np.int64)
    out = {"chunks": len(chunks), "molecules": 0, "codes": 0, "unequal": 0, "seconds_device": 0.0}
    a = 0
    for buf, c in chunks:
        v = TOWER_SHAPE.views(buf.numpy())
        data, off = graphs.gather(graph_rows[a : a + c])
        row, start = np.divmod(v["g_mol_tok"][:c].astype(np.int64), L)
        _reference_pairs(data, off, row, start, L, ref)
        t = time.perf_counter()
        got = build({k: torch.from_numpy(v[k]).to(device) for k in ("g_kind", "g_mol", "g_bond_pos", "g_bond")})
        got = got.cpu().numpy()
        out["seconds_device"] += time.perf_counter() - t
        out["unequal"] += int((got != ref).sum())
        out["codes"] += ref.size
        out["molecules"] += int(c)
        a += c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--molecules", type=int, default=100_000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile", action="store_true", help="build the codes with graph_pairs compiled, as the tower runs")
    ap.add_argument("--positions", nargs=2, type=Path, metavar=("ROWS_NPY", "RANGES_NPY"),
                    help="draw the sample from these catalogue.npy positions (an embed directory's ranges.npy maps "
                         "them to representatives) instead of the whole catalogue")
    args = ap.parse_args()
    device = torch.device(args.device)
    build = torch.compile(graph_pairs, dynamic=False) if args.compile else graph_pairs
    # Edge cases first: resolving them may append to the shared caches, which are opened afterwards.
    smiles = pl.Series("smiles", EDGE_SMILES, dtype=pl.String)
    fp_rows, graph_rows = fp_cache().rows(smiles, workers=1), graph_cache().rows(smiles, workers=1)
    res = {"edge_cases": check(FingerprintStore.cached(fp_cache()), GraphStore.cached(graph_cache()), fp_rows, graph_rows,
                               device, build)}
    print(res)
    roster = Roster.open("data/roster/v2")
    dense = Dense(roster.store)
    export = Export(EXPORT, roster.store.meta["database"]["sha256"])
    if args.positions:
        pos = np.load(args.positions[0])
        pos = np.sort(np.random.default_rng(0).choice(pos, min(args.molecules, len(pos)), replace=False))
        pick = dense_of(np.load(args.positions[1]), pos)
    else:
        pick = np.sort(np.random.default_rng(0).choice(len(dense), args.molecules, replace=False))
    fps, graphs = export.records(np.asarray(dense.db_row[dense.rows(pick)], np.int64))
    n = np.arange(len(pick))
    res["catalogue_sample"] = check(fps, graphs, n, n, device, build)
    res |= {"device": str(device), "compiled": args.compile,
            "positions": [str(p) for p in args.positions] if args.positions else None}
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    assert res["catalogue_sample"]["unequal"] == 0 and res["edge_cases"]["unequal"] == 0


if __name__ == "__main__":
    main()
