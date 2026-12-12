"""Lineage support and separation on a deterministic TRAIN FIT sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_routes_bridge_graph as graph
from scripts.discovery import fit_routes_two as release
from scripts.discovery import fragment_lineage as tree
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fragment_lineage_20261212")
FIELDS = (
    "offers",
    "primary",
    "chain",
    "ring",
    *tree.CLASSES,
    "tied",
    "different",
    *("different_" + k for k in tree.CLASSES),
    "any_support",
    "different_with_primary_parent",
    "different_with_chain_parent",
    "different_with_primary_daughter",
    "different_with_chain_daughter",
)


@njit(cache=True)
def _occupancy(primary, secondary, signature):
    # Exactly three 96-bit sets. Multiplicity is deliberately erased.
    for h in primary:
        p = np.int32(h[0])
        signature[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
    chain = 0
    for h in secondary:
        ring = (h[1] & 64) != 0
        chain += not ring
        p = np.int32(h[0]) + (2 if ring else 1) * tree.PEAKS
        signature[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
    return chain


@njit(cache=True, inline="always")
def _different(a, b):
    for k in range(len(a)):  # noqa: SIM110 - Numba cannot lower generators.
        if a[k] != b[k]:
            return True
    return False


@njit(cache=True, nogil=True)
def census(starts, owners, index, values, geom, first, second, maximum):
    whole, co, cuts, mask = geom
    off1, hits1, iso1 = first
    off2, hits2, iso2 = second
    width = index.shape[1]
    signatures = np.zeros((width, 5), np.uint64)
    draws = np.zeros(width, np.int32)
    lineage = np.zeros((width, 4, tree.WORDS), np.uint64)
    stats = np.zeros((len(owners), len(FIELDS)), np.int64)
    changes = np.empty(4, np.int32)
    memory = tree.workspace(maximum)
    out = np.empty((0, 2), np.int32)
    for i, owner in enumerate(owners):
        current = stats[i]
        at = 0
        for q in range(starts[owner], starts[owner + 1]):
            scans = tree.compact(values[q])
            for col, draw in enumerate(index[q]):
                if draw == 0:
                    continue
                current[0] += 1
                slot = q * width + col
                a, b = off1[slot], off1[slot + 1]
                c, d = off2[slot], off2[slot + 1]
                if a == b and c == d:
                    continue
                if at == width:
                    raise ValueError("physical width overflow")
                draws[at] = draw
                signature = signatures[at]
                signature.fill(0)
                measured = lineage[at]
                measured.fill(0)
                chain = _occupancy(hits1[a:b], hits2[c:d], signature)
                current[1] += b - a
                current[2] += chain
                current[3] += d - c - chain
                n = tree.edges(
                    values[q],
                    scans,
                    whole[draw],
                    co[draw],
                    cuts,
                    mask,
                    (hits1[a:b], iso1[a:b]),
                    (hits2[c:d], iso2[c:d]),
                    memory,
                    measured,
                    current[4:8],
                    out,
                    0,
                )
                current[14] += n > 0
                for j in range(at):
                    if _different(signature, signatures[j]) or _different(
                        whole[draw, 8:], whole[draws[j], 8:]
                    ):
                        continue
                    current[8] += 1
                    for m in range(4):
                        changes[m] = int(_different(measured[m], lineage[j, m]))
                        current[10 + m] += changes[m]
                    current[9] += changes.sum() > 0
                    current[15] += changes[0] + changes[1] > 0
                    current[16] += changes[2] + changes[3] > 0
                    current[17] += changes[0] + changes[2] > 0
                    current[18] += changes[1] + changes[3] > 0
                at += 1
    return stats


def reduce_stats(archive, block=64, stride=16):
    start = perf_counter()
    v, t = archive.bridge, archive.paths
    starts = np.flatnonzero(np.r_[True, v.owner[1:] != v.owner[:-1], True])
    require(np.array_equal(v.owner[starts[:-1]], np.arange(len(starts) - 1)), "wrong physical order")
    owners = np.arange(0, len(starts) - 1, stride)
    args = (
        v.index,
        v.values,
        (v.whole, v.cut_off, v.cuts, v.mask),
        (v.hit_off, v.hits, v.isotope),
        (t.off, t.hits, t.isotope),
    )

    def window(i):
        rows = owners[i : i + block]
        sel = slice(starts[rows[0]] * v.index.shape[1], starts[rows[-1] + 1] * v.index.shape[1] + 1)
        maximum = int((np.diff(v.hit_off[sel]) + np.diff(t.off[sel])).max())
        return census(starts, rows, *args, maximum)

    first = window(0)
    profile = dict(first_s=perf_counter() - start, first_events=int(first[:, 1:4].sum()))
    print("real first block", profile, flush=True)
    begin = perf_counter()
    totals = np.concatenate([first, *graph.parallel(window, range(block, len(owners), block))])
    profile.update(warm_s=perf_counter() - begin, warm_events=int(totals[len(first) :, 1:4].sum()))
    tied = totals[:, 8] > 0
    fractions = totals[tied, 9:14] / totals[tied, 8, None]
    return dict(
        stride=stride,
        owners=len(owners),
        tied_owners=int(tied.sum()),
        counts=dict(zip(FIELDS, totals.sum(0).tolist(), strict=True)),
        owner_means=dict(zip(FIELDS[9:14], fractions.mean(0).tolist(), strict=True)),
        owner_se=dict(zip(FIELDS[9:14], (fractions.std(0) / len(fractions) ** 0.5).tolist(), strict=True)),
        edge_quantiles=np.quantile(totals[:, 4:8].sum(1), [0, 0.5, 0.9, 0.99, 1]).tolist(),
        profile=profile,
    )


def main(pin, scope):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / (pin + ".json")
    require(ROOT.resolve() == ROOT.absolute() and len(pin) == 64 and not path.exists(), "bad output")
    stats = {}
    archive = release.archive(pin, stats=stats)
    require(archive.proof["role"] == "fit", "FIT only")
    print("verified", stats, flush=True)
    result = reduce_stats(archive)
    doc = dict(
        result=result,
        proof=archive.proof,
        authentication=stats,
        code={f.name: data.digest(f) for f in map(Path, (__file__, tree.__file__))},
        usage=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as handle:
        json.dump(doc, handle, sort_keys=True, allow_nan=False, indent=2)
    path.chmod(0o444)
    print(path, data.digest(path), json.dumps(result), doc["usage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    with usage.Scope() as scope:
        main(parser.parse_args().pin, scope)
    print(scope.report())
