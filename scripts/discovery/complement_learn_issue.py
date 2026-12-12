"""Score all classes under one physical source projection, without any supervision files."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.discovery.complement_learn import CHEMISTRY, FEATURES, offsets, terms, vector
from scripts.discovery.complement_search import (
    SLOTS,
    Ends,
    Groups,
    composed,
    connectors,
    direct,
    merged,
    ordered_triples,
    ranges,
)
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_search import checked_tables, internal_evidence, ion_axis
from scripts.discovery.far_proposer import centroids, decode, donor_cosines, owner_index, spelling
from scripts.discovery.far_proposer_grammar import require


@njit(cache=True)
def corrected(selected, n, centres, x, y, front, gidx, kidx, t, mm, mcode, mb, gb, model):
    """One pass for the original replay and both separately fitted corrections."""
    bins = (
        np.searchsorted(x, np.arange(int(x[-1]) + 1, dtype=np.float64)) if len(x) else np.empty(0, np.int64)
    )
    weight, prior, link = model
    u = np.empty(FEATURES)
    triples = np.empty((n, 3), np.int32)
    energy = np.empty((3, n))
    i = 0
    for m, lo, hi in selected:
        if mcode[m] not in (0, 2, 3, 4, 5):
            continue
        for r in range(lo, hi):
            g, k = gidx[r], kidx[r]
            if t.last[k] != 0 and mcode[m] != 0:
                continue
            total = front[r] + mm[m]
            error = 1e20
            for centre in centres:
                error = min(error, abs(total - centre) / max(0.005, centre * 15e-6))
            vector(u, t, g, k, mm[m], mcode[m], total, x, y, bins)
            evidence = (4.0 * u[19] + 1.6 * u[21]) + (4.5 * u[20] + 1.85 * u[22])
            charge = 0.55 * u[6] + 2.2 + t.cost[k] + 3 * error**2
            distal = max(u[24], u[25], u[26], u[27])
            base = mb[m] + gb[g] + evidence + 0.8 * distal + 0.8 * u[30] - charge
            energy[0, i] = base
            for v in range(2):
                delta = prior[v, g] + link[v, k]
                for f in range(CHEMISTRY if v == 0 else FEATURES):
                    delta += u[f] * weight[v, f]
                energy[v + 1, i] = base + delta
            triples[i, 0], triples[i, 1], triples[i, 2] = g, k, m
            i += 1
    return triples[:i], energy[:, :i]


def ordered(spec, ends, triples, scores, g, m, cache):
    choices = {}
    for value, i, k, j in ordered_triples(triples, scores, g, m):
        token = (i, k, j)
        if token not in cache:
            a, b = spec.primitives[i], spec.drawing[j]
            identity = composed(a, ends.drawn[k], b)
            text = spelling(a) + "-" + ends.text[k] + "-" + spelling(b)
            cache[token] = (identity, text)
        key, text = cache[token]
        choices.setdefault(key, (value, text, True))
        if len(choices) == SLOTS:
            break
    return choices


def propose(spec, ends, t, mgroup, scans, sim, model):
    centres = centroids(scans)
    x, y = ion_axis(scans)
    donor = np.maximum.reduceat(sim[spec.owners], spec.off)
    support = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
    )
    fixed = direct(spec, centres, x, y, donor, support)
    measured = mgroup.rank(
        spec.prior + 5 * np.sqrt(spec.mass / np.median(centres)) * donor if len(centres) else spec.prior
    )
    gen = ends.gen.rank(support - spec.penalty)
    selected, n = ranges(ends.front, mgroup.mass, centres)
    triples, scores = corrected(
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
        measured.best,
        gen.best,
        model,
    )
    require(np.isfinite(scores).all(), "nonfinite proposal energy")
    row = {"direct": [v[1] for v in fixed.values()], "families": len(triples)}
    cache = {}
    for name, energy in zip(("fixed", "chemistry", "full"), scores, strict=True):
        chosen = ordered(spec, ends, triples, energy, gen, measured, cache)
        row[name] = [v[1] for v in chosen.values()]
        row[name + "_scores"] = [v[0] for v in chosen.values()]
        row[name + "_union"] = [v[1] for v in merged(fixed, chosen)]
    return row


def one(root, tables, sites, ends, t):
    files = {"test.arrow", "parts.arrow", "measured.npz", "weights.npy"}
    require(
        {p.name for p in root.iterdir()} == files and all(not (root / f).is_symlink() for f in files),
        "unexpected input",
    )
    weights = np.load(root / "weights.npy")
    require(
        np.isfinite(weights).all() and not weights[0, CHEMISTRY:FEATURES].any(), "invalid chemistry control"
    )
    model = offsets(t, weights)
    raw = pl.read_ipc(root / "test.arrow")
    names, _ = owner_index(raw)
    table = pl.read_ipc(root / "parts.arrow")
    require(
        table.columns == ["drawing", "mass", "atom", "partners", "owners"], "invalid projected dictionary"
    )
    bank = donor_cosines(raw, root / "measured.npz")
    spec = Mixed(tables, sites, table)
    require(spec.owners.min() >= 0 and spec.owners.max() < bank.shape[1], "invalid role axis")
    m = Groups(spec.mass, spec.atom)
    results = [
        propose(spec, ends, t, m, scans, cosine, model)
        for scans, cosine in zip(raw.partition_by("molecule_id", maintain_order=True), bank, strict=True)
    ]
    schema = {
        k: (pl.Int64 if k == "families" else pl.List(pl.Float64 if k.endswith("_scores") else pl.String))
        for k in results[0]
    }
    pl.DataFrame(results, schema=schema).with_columns(names).write_ipc(root / "offers.arrow")


if __name__ == "__main__":
    tables, sites = checked_tables(Path("chemistry"))
    ends = Ends(tables, connectors(Path("chemistry")))
    t = terms(ends, tables)
    for line in sys.stdin:
        require(line.strip() == "issue", "unknown request")
        one(Path("batch"), tables, sites, ends, t)
        spelling.cache_clear()
        decode.cache_clear()
        print("done", flush=True)
