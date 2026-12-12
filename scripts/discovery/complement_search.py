"""Exact top-k product search without enumerating equal-mass terminal isomer combinations."""

from __future__ import annotations

import heapq
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.structure.certify import certificate, csr_of

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.discovery.complement_grammar import END
from scripts.discovery.cross_source_mixed import Mixed, affinity
from scripts.discovery.cross_source_search import (
    AMMONIA,
    CO,
    CO2,
    WATER,
    H,
    checked_tables,
    endpoint,
    internal_evidence,
    ion_axis,
    mass_matches,
)
from scripts.discovery.far_proposer import (
    centroids,
    decode,
    donor_cosines,
    identity,
    owner_index,
    product,
    spelling,
)
from scripts.discovery.far_proposer_grammar import SITE, require, sha

LINKS = "0c25447f0236a89a8c486f7c51051b6c0270bb8dc5de982eb6ecb475b054b21c"
SLOTS = 25


def connectors(root):
    proof = root / "grammar.json"
    require(sha(proof) == LINKS, "unknown connector inventory")
    doc = json.loads(proof.read_bytes())
    require(
        doc["builder"] == sha(Path(__file__).with_name("complement_grammar.py"))
        and doc["grammar"] == sha(root / "links.parquet"),
        "connector drift",
    )
    return pl.read_parquet(root / "links.parquet")


@lru_cache(maxsize=512)
def ports(raw):
    x = np.frombuffer(raw, np.uint32).astype(np.int64)
    labels = x[1 : x[0] + 1]
    (left,) = np.flatnonzero(labels & SITE)
    (right,) = np.flatnonzero(labels & END)
    rows, kinds = np.divmod(x[x[0] + 1 :], 8)
    ends = np.column_stack(np.divmod(rows, x[0]))
    return left, right, labels & ~(SITE | END), ends, kinds


def composed(g, link, m):
    a, x, xe, xk = decode(g)
    left, right, y, ye, yk = ports(link)
    b, z, ze, zk = decode(m)
    u, v = len(x), len(x) + len(y)
    label = np.concatenate((x, y, z))
    edges = np.vstack((xe, ye + u, ze + v, [[a, left + u], [right + u, b + v]]))
    types = np.concatenate((xk, yk, zk, [1, 1]))
    canon = certificate(label, *csr_of(len(label), edges, types))
    require(len(canon), "uncertified completed product")
    return canon.tobytes()


class Groups:
    """Shared mass, valence role and first element imply identical joining and cleavage terms."""

    def __init__(self, mass, code):
        values, locations = np.unique(mass, return_inverse=True)
        packed, groups = np.unique(locations * 64 + code, return_inverse=True)
        self.order = np.argsort(groups, kind="stable")
        self.offset = np.r_[0, np.cumsum(np.bincount(groups))]
        self.rep = self.order[self.offset[:-1]]
        self.mass = values[packed // 64]
        self.code = packed % 64

    def rank(self, energy):
        return Ranked(self, energy)


class Ranked:
    def __init__(self, group, energy):
        self.group, self.energy = group, energy
        self.best = np.maximum.reduceat(energy[group.order], group.offset[:-1])
        self.sorted = {}

    def at(self, i):
        if i not in self.sorted:
            rows = self.group.order[self.group.offset[i] : self.group.offset[i + 1]]
            self.sorted[i] = rows[np.argsort(-self.energy[rows], kind="stable")]
        return self.sorted[i]


class Ends:
    def __init__(self, tables, links):
        a, b = tables[:2]
        self.gen = Groups(
            np.r_[a["mass"].to_numpy(), b["mass"].to_numpy()],
            np.r_[a["element"].to_numpy() + 16, b["element"].to_numpy()],
        )
        self.links = links
        self.drawn = links["drawing"].to_list()
        self.text = links["text"].to_list()
        self.g, self.k = np.nonzero((self.gen.code[:, None] >= 16) == links["acid"].to_numpy()[None, :])
        joined = self.gen.mass[self.g] + links["mass"].to_numpy()[self.k]
        self.order = np.argsort(joined, kind="stable")
        self.front = joined[self.order]
        self.g = self.g[self.order]
        self.k = self.k[self.order]
        size = links["prefix"].list.len().to_numpy()
        positions = np.r_[0, np.cumsum(size)].astype(np.int64)
        prefixes = links["prefix"].explode(empty_as_null=False).to_numpy()
        self.meta = (
            self.front,
            self.g,
            self.k,
            self.gen.mass,
            self.gen.code,
            links["cost"].to_numpy(),
            links["first"].to_numpy(),
            links["last"].to_numpy(),
            positions,
            prefixes,
        )


@njit(cache=True)
def ranges(front, right, centres):
    """Disjoint ranges by left composite mass. Each right is matched to all measured precursor windows."""
    out = np.empty((len(right) * len(centres), 3), np.int64)
    n, total = 0, 0
    for j, mass in enumerate(right):
        end = 0
        for centre in centres:
            t = max(0.005, centre * 15e-6)
            lo = max(end, np.searchsorted(front, centre - t - mass))
            hi = np.searchsorted(front, centre + t - mass, side="right")
            if hi > lo:
                out[n, 0], out[n, 1], out[n, 2] = j, lo, hi
                n += 1
                total += hi - lo
                end = hi
    return out[:n], total


@njit(cache=True, inline="always")
def signal(x, y, bins, m):
    """Exact sparse window maximum, accelerated by a per-query coarse index."""
    if m < 15:
        return 0.0
    tol = max(0.005, m * 20e-6)
    low, high = m - tol, m + tol
    cell = int(low)
    if cell >= len(bins):
        return 0.0
    j = bins[cell]
    result = 0.0
    while j < len(x) and x[j] <= high:
        if x[j] >= low:
            result = max(result, y[j])
        j += 1
    return result


@njit(cache=True)
def end_signal(x, y, bins, m, acid):
    observed = signal(x, y, bins, m)
    water = signal(x, y, bins, m - WATER)
    if acid:
        return 4.0 * observed + 1.6 * max(
            water,
            signal(x, y, bins, m + WATER),
            signal(x, y, bins, m - CO),
            signal(x, y, bins, m - 2 * WATER),
        )
    return 4.5 * observed + 1.85 * max(
        water,
        signal(x, y, bins, m - AMMONIA),
        signal(x, y, bins, m - CO2),
        signal(x, y, bins, m - CO - WATER),
    )


@njit(cache=True)
def bridge(
    scores,
    n,
    centres,
    x,
    y,
    front,
    gidx,
    kidx,
    gm,
    gcode,
    cost,
    first,
    last,
    offset,
    internal,
    mm,
    mcode,
    mg,
    gg,
):
    """All isomers in a class share this exact route contribution."""
    bins = (
        np.searchsorted(x, np.arange(int(x[-1]) + 1, dtype=np.float64)) if len(x) else np.empty(0, np.int64)
    )
    anchor = np.empty(len(gm))
    for g in range(len(gm)):
        acid = gcode[g] >= 16
        anchor[g] = endpoint(x, y, gm[g] + (-H if acid else H), acid)
    packed = np.empty((n, 3), np.int32)
    energy = np.empty(n)
    count = 0
    for m, lo, hi in scores:
        if mcode[m] not in (0, 2, 3, 4, 5):
            continue
        distal = 0.8 * max(signal(x, y, bins, mm[m] - H), signal(x, y, bins, mm[m] + H))
        for w in range(lo, hi):
            g, k = gidx[w], kidx[w]
            if last[k] != 0 and mcode[m] != 0:
                continue
            total = front[w] + mm[m]
            error = 1e20
            for centre in centres:
                error = min(error, abs(total - centre) / max(0.005, centre * 15e-6))
            acid = gcode[g] >= 16
            complement = total - (gm[g] + (-H if acid else H))
            evidence = anchor[g] + end_signal(x, y, bins, complement, not acid)
            exposed = 0.8 * max(signal(x, y, bins, front[w] - H), signal(x, y, bins, front[w] + H))
            mid = 0.0
            for j in range(offset[k], offset[k + 1]):
                prefix = gm[g] + internal[j]
                mid = max(mid, signal(x, y, bins, prefix - H), signal(x, y, bins, prefix + H))
            alcohol = (first[k] == 3) if acid else (gcode[g] == 3)
            charge = 0.55 * alcohol + 2.2 + cost[k] + 3 * error**2
            energy[count] = mg[m] + gg[g] + evidence + max(distal, exposed) + 0.8 * mid - charge
            packed[count, 0], packed[count, 1], packed[count, 2] = g, k, m
            count += 1
    return packed[:count], energy[:count]


def upper_prefix(values, size=128):
    if len(values) <= size:
        return np.argsort(-values, kind="stable")
    floor = np.partition(values, -size)[-size]
    candidates = np.flatnonzero(values >= floor)
    return candidates[np.argsort(-values[candidates], kind="stable")]


def ordered_triples(triples, energy, gen, measured):
    """Merge sorted outer sums. Each pair occurs once. Heap work scales with the output prefix."""
    order = upper_prefix(energy)
    heap = []
    next_group = 0
    while next_group < len(energy) or heap:
        if next_group == len(order) and next_group < len(energy):
            order = upper_prefix(energy, max(2 * len(order), 1024))
        if next_group < len(order) and (not heap or energy[order[next_group]] >= -heap[0][0]):
            idx = order[next_group]
            next_group += 1
            negative, gi, mi = -energy[idx], 0, 0
        else:
            negative, idx, gi, mi = heapq.heappop(heap)
        g, k, m = triples[idx]
        gl, ml = gen.at(g), measured.at(m)
        yield float(-negative), int(gl[gi]), int(k), int(ml[mi])
        if mi + 1 < len(ml):
            value = (
                energy[idx]
                + (gen.energy[gl[gi]] - gen.best[g])
                + (measured.energy[ml[mi + 1]] - measured.best[m])
            )
            heapq.heappush(heap, (-value, idx, gi, mi + 1))
        if mi == 0 and gi + 1 < len(gl):
            value = energy[idx] + (gen.energy[gl[gi + 1]] - gen.best[g])
            heapq.heappush(heap, (-value, idx, gi + 1, 0))


def direct(policy, centres, x, y, donor, internal):
    ids = mass_matches(policy.mass, policy.order, policy.primitive, centres)
    score, route = affinity(
        ids,
        centres,
        x,
        y,
        policy.primitive,
        policy.mass,
        policy.atom,
        policy.observed,
        policy.direct,
        len(policy.policy.acid),
        internal,
        policy.penalty,
        donor,
        policy.prior,
        policy.oxygen,
    )
    result = {}
    for i in np.lexsort((route, -score)):
        m, g = divmod(int(route[i]), len(policy.primitive))
        a, b = policy.drawing[m], policy.primitives[g]
        result.setdefault(identity(a, b), (float(score[i]), product(a, b), False))
        if len(result) == SLOTS:
            break
    return result


def merged(direct_rows, extended):
    chosen = {}
    for origin in (direct_rows, extended):
        for key, entry in origin.items():
            if key not in chosen or entry[0] > chosen[key][0]:
                chosen[key] = entry
    return sorted(chosen.values(), key=lambda v: -v[0])[:SLOTS]


def proposals(spec, ends, mgroup, scans, cosine):
    centres = centroids(scans)
    x, y = ion_axis(scans)
    donor = np.maximum.reduceat(cosine[spec.owners], spec.off)
    support = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
    )
    prior = direct(spec, centres, x, y, donor, support)
    measured = mgroup.rank(
        spec.prior + 5 * np.sqrt(spec.mass / np.median(centres)) * donor if len(centres) else spec.prior
    )
    gen = ends.gen.rank(support - spec.penalty)
    selected, n = ranges(ends.front, mgroup.mass, centres)
    groups, scores = bridge(
        selected, n, centres, x, y, *ends.meta, mgroup.mass, mgroup.code, measured.best, gen.best
    )
    require(np.isfinite(scores).all(), "bad chemistry score")
    pool = {}
    for energy, i, k, j in ordered_triples(groups, scores, gen, measured):
        a, b = spec.primitives[i], spec.drawing[j]
        key = composed(a, ends.drawn[k], b)
        if key not in pool:
            pool[key] = (energy, spelling(a) + "-" + ends.text[k] + "-" + spelling(b), True)
        if len(pool) == SLOTS:
            break
    total = int((np.diff(ends.gen.offset)[groups[:, 0]] * np.diff(mgroup.offset)[groups[:, 2]]).sum())
    joined = merged(prior, pool)
    return {
        "smiles": [v[1] for v in joined],
        "scores": [v[0] for v in joined],
        "use_link": [v[2] for v in joined],
        "extended": [v[1] for v in pool.values()],
        "extended_scores": [v[0] for v in pool.values()],
        "direct": [v[1] for v in prior.values()],
        "direct_scores": [v[0] for v in prior.values()],
        "families": len(groups),
        "routes": total,
    }


def one(root, tables, sites, ends):
    files = {"test.arrow", "parts.arrow", "measured.npz"}
    require(
        {p.name for p in root.iterdir()} == files and all(not (root / f).is_symlink() for f in files),
        "foreign data",
    )
    raw = pl.read_ipc(root / "test.arrow")
    names, _ = owner_index(raw)
    bank = donor_cosines(raw, root / "measured.npz")
    table = pl.read_ipc(root / "parts.arrow")
    require(table.columns == ["drawing", "mass", "atom", "partners", "owners"], "foreign features")
    spec = Mixed(tables, sites, table)
    mgroup = Groups(spec.mass, spec.atom)
    require(spec.owners.min() >= 0 and spec.owners.max() < bank.shape[1], "invalid fit")
    results = [
        proposals(spec, ends, mgroup, frame, sim)
        for frame, sim in zip(raw.partition_by("molecule_id", maintain_order=True), bank, strict=True)
    ]
    schema = {
        "smiles": pl.List(pl.String),
        "scores": pl.List(pl.Float64),
        "use_link": pl.List(pl.Boolean),
        "extended": pl.List(pl.String),
        "extended_scores": pl.List(pl.Float64),
        "direct": pl.List(pl.String),
        "direct_scores": pl.List(pl.Float64),
        "families": pl.Int64,
        "routes": pl.Int64,
    }
    pl.DataFrame(results, schema=schema).with_columns(names).write_ipc(root / "offers.arrow")


if __name__ == "__main__":
    tables, sites = checked_tables(Path("chemistry"))
    ends = Ends(tables, connectors(Path("chemistry")))
    for line in sys.stdin:
        require(line.strip() == "issue", "bad request")
        one(Path("batch"), tables, sites, ends)
        spelling.cache_clear()
        decode.cache_clear()
        print("done", flush=True)
