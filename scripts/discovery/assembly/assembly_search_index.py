"""Projectable measured-side distal ions. A query visits only the occupied mass intervals."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_grammar import ROOT as PRIMITIVES
from scripts.discovery.cross_source_index import SITES, values, verify
from scripts.discovery.cross_source_mixed_run import SIDES, expanded
from scripts.discovery.cross_source_search import SITE_PROOF, internal_evidence, ion_axis
from scripts.discovery.far_proposer_grammar import FIT, SCAN_SHA, require, sha

ROOT = Path("data/tmp/discovery_assembly_search_20261211")
POSTINGS = ROOT / "distal.npz"


@njit(cache=True)
def sparse(grid, off, rows, polar, n, x, y):
    """Exact reversal of cross_source_search.lookup on sorted observed masses."""
    strongest = np.zeros((3, n))
    previous = 0
    for peak in x:
        # Outward rounding only enumerates possible matches. Always check exact forward boundaries below.
        lo = min(peak - 0.005, peak / (1 + 20e-6)) - 1e-9
        hi = max(peak + 0.005, peak / (1 - 20e-6)) + 1e-9
        i = max(previous, np.searchsorted(grid, lo))
        while i < len(grid) and grid[i] <= hi:
            mass = grid[i]
            if mass >= 15:
                tol = max(0.005, mass * 20e-6)
                k = np.searchsorted(x, mass - tol)
                best = 0.0
                while k < len(x) and x[k] <= mass + tol:
                    best = max(best, y[k])
                    k += 1
                if best > 0:
                    for t in range(off[i], off[i + 1]):
                        idx = rows[t]
                        energy = best if polar[t] else 0.4 * best
                        if energy > strongest[0, idx]:
                            strongest[2, idx] = strongest[1, idx]
                            strongest[1, idx] = strongest[0, idx]
                            strongest[0, idx] = energy
                        elif energy > strongest[1, idx]:
                            strongest[2, idx] = strongest[1, idx]
                            strongest[1, idx] = energy
                        elif energy > strongest[2, idx]:
                            strongest[2, idx] = energy
            i += 1
        previous = i
    return 1.35 * strongest[0] + 0.9 * strongest[1] + 0.55 * strongest[2]


def invert(offsets, masses, strength):
    require(np.all((strength == 1.0) | (strength == 0.4)), "unknown ion strengths")
    owner = np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets))
    order = np.argsort(masses, kind="stable")
    grid, sizes = np.unique(masses[order], return_counts=True)
    return grid, np.r_[0, np.cumsum(sizes)], owner[order], strength[order] == 1.0


def restrict(postings, selected):
    """Map row IDs to the local source-vetoed dictionary and delete every empty mass bin."""
    grid, off, rows, polar = postings
    relabel = np.cumsum(selected, dtype=np.int32) - 1
    active = selected[rows]
    new = np.r_[0, np.cumsum(active)][off]
    keep = np.diff(new) > 0
    return grid[keep], np.r_[new[:-1][keep], new[-1]], relabel[rows[active]], polar[active]


def profiles(drawings):
    """Reuse exact primitive drawings, including their original mass-rounding order."""
    verify(INDEX)
    proof = PRIMITIVES / "sites.json"
    require(sha(proof) == SITE_PROOF and json.loads(proof.read_bytes())["sites"] == sha(SITES), "site drift")
    found = {}
    with np.load(SITES) as signals:
        for name, prefix in zip(TABLES[:2], ("acid", "base"), strict=True):
            raw = pl.read_parquet(INDEX / name, columns=["drawing"])["drawing"]
            off, mass, w = (signals[prefix + suffix] for suffix in ("_offset", "_masses", "_weight"))
            for i, part in enumerate(raw):
                sl = slice(off[i], off[i + 1])
                found[part] = mass[sl], w[sl]
    missing = [raw for raw in drawings if raw not in found]
    off, mass, w = values(missing)
    if len(missing) == len(drawings):
        return (off, mass, w), 0
    for i, part in enumerate(missing):
        sl = slice(off[i], off[i + 1])
        found[part] = mass[sl], w[sl]
    groups = [found[raw] for raw in drawings]
    sizes = np.array([len(m) for m, _ in groups])
    result = (
        np.r_[0, np.cumsum(sizes)],
        np.concatenate([m for m, _ in groups]),
        np.concatenate([a for _, a in groups]),
    )
    return result, len(drawings) - len(missing)


def bench(positions, index):
    off, masses, w = positions
    grid, loc = np.unique(masses, return_inverse=True)
    n = len(off) - 1
    require(sha(FIT / "scans.parquet") == SCAN_SHA, "unknown training observations")
    scans = pl.read_parquet(FIT / "scans.parquet").partition_by("molecule_id", maintain_order=True)
    results = {"dense": 0.0, "sparse": 0.0}
    for i in [-1, *range(3, len(scans), 70)]:
        x, y = ion_axis(scans[i])
        reference = None
        for arm in ("dense", "sparse", "sparse", "dense"):
            t = time.process_time()
            scored = internal_evidence(grid, x, y, w, loc, off) if arm == "dense" else sparse(*index, n, x, y)
            elapsed = time.process_time() - t
            if i >= 0:
                results[arm] += elapsed
            if reference is None:
                reference = scored
            else:
                require(np.array_equal(reference, scored), "sparse evidence changed")
    results["queries"] = len(range(3, len(scans), 70))
    return results


def main():
    scope = usage.Scope()
    ROOT.mkdir(exist_ok=True)
    require(not POSTINGS.exists(), "unused output required")
    table, _ = expanded()
    raw, reused = profiles(table["drawing"].to_list())
    reverse = invert(*raw)
    timings = bench(raw, reverse)
    np.savez_compressed(POSTINGS, grid=reverse[0], off=reverse[1], rows=reverse[2], polar=reverse[3])
    stats = {
        "dictionary": SIDES,
        "grammar": SITE_PROOF,
        "builder": sha(Path(__file__)),
        "postings": sha(POSTINGS),
        "parts": len(table),
        "reused": reused,
        "masses": len(reverse[0]),
        "n": len(reverse[2]),
        "timing": timings,
        "process": usage.process(),
        "usage": scope.report(),
    }
    proof = POSTINGS.with_suffix(".json")
    receipt.write(proof, stats)
    print(sha(proof), stats)


if __name__ == "__main__":
    main()
