"""Generate only from physically projected measurements and eligible dictionary entries."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from casmi import usage
from scripts.discovery.assembly_search import beam, mixed_routes
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_search import FIELDS, Policy, checked_tables, ion_axis
from scripts.discovery.far_proposer import decode, donor_cosines, owner_index, spelling
from scripts.discovery.far_proposer_grammar import require
from scripts.discovery.parent_rank import Parts, joint
from scripts.discovery.ring_assembly import sites
from scripts.discovery.ring_assembly_search import _positions, ordered_rings

COLUMNS = ("parent", "mixed", "pure")
FILES = {"query.arrow", "base.arrow", "mixed.arrow", "signal.npz"}
PARTS = ("drawing", "mass", "atom", "partners", "owners")


def parent(bank, scans, sim):
    """Use only paid prefix widths. The legacy parent always takes 20 bridge and 5 ring."""
    evidence = bank.query(scans, sim)
    slots = bank.space(evidence, False)
    bridge = [v.smiles for v in beam(slots.base, slots.pairs, bank.drawings, bank.drawings, {}, depth=20)]
    rings = bank.space(evidence, True)
    cyclic, _ = ordered_rings(rings.base, rings.pairs, bank.drawings, limit=5)
    return joint(bridge, cyclic)


def write(scans, sim, spec, base, mix):
    parents = parent(base, scans, sim) if base is not None else []
    mixed = []
    if mix is not None:
        from scripts.discovery.far_proposer import centroids

        scores, routes = mixed_routes(mix, centroids(scans), *ion_axis(scans), sim)
        require(np.isfinite(scores).all(), "non-finite route")
        mixed = [v.smiles for v in beam(scores, routes, mix.drawing, mix.primitives, {}, depth=LIMIT)]
    codes = spec.propose(scans)[0][:LIMIT]
    pure = [spec.write(code) for code in codes]
    return tuple(pad(x) for x in (parents, mixed, pure))


def issue(folder, tables, chemical, spec):
    require(
        {p.name for p in folder.iterdir()} == FILES
        and all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
        "unauthorized files",
    )
    raw = pl.read_ipc(folder / "query.arrow")
    require(tuple(raw.columns) == FIELDS, "foreign input")
    names, _ = owner_index(raw)
    require(names.is_unique().all() and len(names) > 0, "empty queries")
    table, extra = (pl.read_ipc(folder / f) for f in ("base.arrow", "mixed.arrow"))
    require(tuple(table.columns) == tuple(extra.columns) == PARTS, "unapproved part metadata")
    base = Parts(table) if len(table) else None
    mix = Mixed(tables, chemical, extra) if len(extra) else None
    if base is None and mix is None:
        sim = np.empty((len(names), 0))
    else:
        sim = donor_cosines(raw, folder / "signal.npz")
        for bank in (base.owner if base else (), mix.owners if mix else ()):
            if len(bank):
                require(bank.min() >= 0 and bank.max() < sim.shape[1], "foreign owner")
    answers = [
        write(scans, row, spec, base, mix)
        for scans, row in zip(raw.partition_by("molecule_id", maintain_order=True), sim, strict=True)
    ]
    output = names.to_frame().hstack(
        pl.DataFrame(answers, schema={name: pl.List(pl.String) for name in COLUMNS}, orient="row")
    )
    output.write_ipc(folder / "answer.arrow")


if __name__ == "__main__":
    tables, chemical = checked_tables(Path("chemistry"))
    spec = Policy(tables, chemical)
    for line in sys.stdin:
        require(line.strip() == "issue", "unknown command")
        issue(Path("batch"), tables, chemical, spec)
        for f in (decode, spelling, sites, _positions):
            f.cache_clear()
        stats = usage.process()
        print("done", stats["cpu_s"], stats["peak_rss_gb"], flush=True)
