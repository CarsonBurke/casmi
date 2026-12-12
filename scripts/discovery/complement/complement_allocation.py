"""Allocate cleavage posterior across its isomer pairs. One projected fit role at a time."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.discovery.complement_learn import offsets, terms
from scripts.discovery.complement_learn_issue import corrected, ordered
from scripts.discovery.complement_search import (
    SLOTS,
    Ends,
    Groups,
    composed,
    connectors,
    ranges,
    upper_prefix,
)
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_search import checked_tables, internal_evidence, ion_axis
from scripts.discovery.far_proposer import centroids, decode, donor_cosines, owner_index, spelling
from scripts.discovery.far_proposer_grammar import require

POLICIES = ("fixed", "full")
METHODS = ("native", "normalized", "one")
OUTPUTS = tuple(p + "_" + m for p in POLICIES for m in METHODS)


def normalization(axis):
    group = axis.group
    sorted_values = axis.energy[group.order] - np.repeat(axis.best, np.diff(group.offset))
    return np.log(np.add.reduceat(np.exp(sorted_values), group.offset[:-1]))


def unique_classes(spec, ends, triples, scores, g, m, cache):
    selected = {}
    take = 128
    previous = 0
    while previous < len(triples):
        prefix = upper_prefix(scores, take)
        for i in prefix[previous:]:
            gi, k, mi = triples[i]
            a, b = int(g.at(gi)[0]), int(m.at(mi)[0])
            token = (a, int(k), b)
            if token not in cache:
                left, right = spec.primitives[a], spec.drawing[b]
                cache[token] = (
                    composed(left, ends.drawn[k], right),
                    spelling(left) + "-" + ends.text[k] + "-" + spelling(right),
                )
            identity, text = cache[token]
            selected.setdefault(identity, text)
            if len(selected) == SLOTS:
                return list(selected.values())
        previous = len(prefix)
        take = max(2 * take, previous * 2)
    return list(selected.values())


def proposals(spec, ends, t, mgroup, scans, sim, model):
    centres = centroids(scans)
    require(len(centres) > 0, "missing control precursor")
    x, y = ion_axis(scans)
    analog = np.maximum.reduceat(sim[spec.owners], spec.off)
    mg = mgroup.rank(spec.prior + 5 * np.sqrt(spec.mass / np.median(centres)) * analog)
    inner = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
    )
    g = ends.gen.rank(inner - spec.penalty)
    selected, n = ranges(ends.front, mgroup.mass, centres)
    triples, score = corrected(
        selected,
        n,
        centres,
        x,
        y,
        ends.front,
        ends.g,
        ends.k,
        t,
        mgroup.mass,
        mgroup.code,
        mg.best,
        g.best,
        model,
    )
    adjustment = normalization(g)[triples[:, 0]] + normalization(mg)[triples[:, 2]]
    require(np.isfinite(adjustment).all() and (adjustment >= 0).all(), "invalid normalizer")
    row = {"families": len(triples)}
    cache = {}
    for policy, energies in zip(POLICIES, (score[0], score[2]), strict=True):
        for name, values in (("native", energies), ("normalized", energies - adjustment)):
            offers = ordered(spec, ends, triples, values, g, mg, cache)
            row[policy + "_" + name] = [v[1] for v in offers.values()]
        row[policy + "_one"] = unique_classes(spec, ends, triples, energies, g, mg, cache)
    return row


def one(batch, tables, sites, ends, t):
    names = {"test.arrow", "parts.arrow", "measured.npz", "weights.npy"}
    require(
        {p.name for p in batch.iterdir()} == names and all(not (batch / f).is_symlink() for f in names),
        "unexpected input",
    )
    weights = offsets(t, np.load(batch / "weights.npy"))
    raw = pl.read_ipc(batch / "test.arrow")
    require(
        raw.columns == ["molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"],
        "foreign measurement fields",
    )
    queries, _ = owner_index(raw)
    table = pl.read_ipc(batch / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "invalid donor fields")
    scores = donor_cosines(raw, batch / "measured.npz")
    spec = Mixed(tables, sites, table)
    require(spec.owners.min() >= 0 and spec.owners.max() < scores.shape[1], "unrecognized donor")
    mgroup = Groups(spec.mass, spec.atom)
    rows = [
        proposals(spec, ends, t, mgroup, group, sim, weights)
        for group, sim in zip(raw.partition_by("molecule_id", maintain_order=True), scores, strict=True)
    ]
    schema = {"families": pl.Int64, **{k: pl.List(pl.String) for k in OUTPUTS}}
    pl.DataFrame(rows, schema=schema).with_columns(queries).write_ipc(batch / "offers.arrow")


if __name__ == "__main__":
    tables, sites = checked_tables(Path("chemistry"))
    ends = Ends(tables, connectors(Path("chemistry")))
    t = terms(ends, tables)
    for line in sys.stdin:
        require(line.strip() == "issue", "unexpected request")
        one(Path("batch"), tables, sites, ends, t)
        spelling.cache_clear()
        decode.cache_clear()
        print("done", flush=True)
