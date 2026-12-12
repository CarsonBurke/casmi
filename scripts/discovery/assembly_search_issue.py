"""One anonymous stream of projected dictionaries. No code path accepts truth or source labels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from casmi import usage
from scripts.discovery.assembly_search import COUNTS, DEPTH, TEXT, TRACES, Search, exit_atom
from scripts.discovery.cross_source_search import checked_tables
from scripts.discovery.far_proposer import decode, donor_cosines, owner_index, spelling
from scripts.discovery.far_proposer_grammar import require
from scripts.discovery.parent_rank import N_FEATURES
from scripts.discovery.ring_assembly import sites
from scripts.discovery.ring_assembly_search import _positions

FILES = {"test.arrow", "base.arrow", "mixed.arrow", "signal.npz", "distal.npz", "weights.npy", "actions.npy"}
FIELDS = ["drawing", "mass", "atom", "partners", "owners"]


def one(folder, tables, profiles):
    require(
        {p.name for p in folder.iterdir()} == FILES and all(not (folder / f).is_symlink() for f in FILES),
        "forbidden data",
    )
    raw = pl.read_ipc(folder / "test.arrow")
    names, _ = owner_index(raw)
    table, extra = (pl.read_ipc(folder / f) for f in ("base.arrow", "mixed.arrow"))
    require(table.columns == extra.columns == FIELDS, "unexpected dictionary fields")
    sim = donor_cosines(raw, folder / "signal.npz")
    weights = np.load(folder / "weights.npy", allow_pickle=False)
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    require(weights.shape == (N_FEATURES,) and np.isfinite(weights).all(), "model shape")
    require(actions.shape == (len(names), DEPTH), "action ledger")
    with np.load(folder / "distal.npz") as z:
        reverse = tuple(z[name] for name in ("grid", "off", "rows", "polar"))
    require(reverse[2].min() >= 0 and reverse[2].max() < len(extra), "bad distal axes")
    policy = Search(table, extra, tables, profiles, reverse, weights)
    for owners in (policy.bank.owner, policy.mix.owners):
        require(owners.min() >= 0 and owners.max() < sim.shape[1], "bad contributor axis")
    answers = [
        policy.run(scans, cosine, action)
        for scans, cosine, action in zip(
            raw.partition_by("molecule_id", maintain_order=True), sim, actions, strict=True
        )
    ]
    schema = {
        **{k: pl.List(pl.String) for k in TEXT},
        **{k: pl.List(pl.Int64) for k in TRACES},
        **{k: pl.Int64 for k in COUNTS},
    }
    frame = names.to_frame().hstack(pl.DataFrame(answers, schema=schema))
    frame.write_ipc(folder / "output.arrow")


if __name__ == "__main__":
    tables, profiles = checked_tables(Path("chemistry"))
    for line in sys.stdin:
        require(line.strip() == "issue", "unexpected operation")
        one(Path("batch"), tables, profiles)
        for f in (decode, spelling, sites, _positions, exit_atom):
            f.cache_clear()
        stats = usage.process()
        print("done", stats["cpu_s"], stats["peak_rss_gb"], flush=True)
