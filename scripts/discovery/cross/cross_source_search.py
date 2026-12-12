"""Source-free two- and three-part structural proposal for one physical acquisition arm."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import MONOISOTOPIC, PROTON

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.discovery.cross_source_grammar import TABLES
from scripts.discovery.cross_source_index import LOCK, verify
from scripts.discovery.far_proposer import centroids, observations, spelling
from scripts.discovery.far_proposer_grammar import require, sha

SITE_PROOF = "920e49676b461d258db14854c9732cee2c866e18899596d0c0b234ca3c5766f2"
H = MONOISOTOPIC["H"]
WATER = 2 * H + MONOISOTOPIC["O"]
AMMONIA = 3 * H + MONOISOTOPIC["N"]
CO2 = MONOISOTOPIC["C"] + 2 * MONOISOTOPIC["O"]
CO = MONOISOTOPIC["C"] + MONOISOTOPIC["O"]
DEPTH = 512
FIELDS = ("molecule_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities")


def checked_tables(folder):
    verify(folder)
    proof = folder / "sites.json"
    require(sha(proof) == SITE_PROOF, "unbound site transform")
    doc = json.loads(proof.read_bytes())
    require(doc["primitives"] == LOCK and doc["sites"] == sha(folder / "sites.npz"), "site input mismatch")
    require(doc["source"] == sha(Path(__file__).with_name("cross_source_index.py")), "changed site chemistry")
    with np.load(folder / "sites.npz") as archive:
        sites = {k: archive[k] for k in archive}
    return [pl.read_parquet(folder / name) for name in TABLES], sites


def ion_axis(scans):
    """Neutralized fragment ions and neutral losses share a lookup. Exclude the precursor."""
    masses, energy = [], []
    for precursor, sign, mz, y in observations(scans):
        if not len(y):
            continue
        y = y / y.max()
        masses.extend((mz - sign * PROTON, precursor - mz))
        energy.extend((y, 0.65 * y))
    if not masses:
        return np.empty(0), np.empty(0)
    x, z = np.concatenate(masses), np.concatenate(energy)
    order = np.argsort(x)
    return x[order], z[order]


@njit(cache=True)
def lookup(x, y, mass):
    if mass < 15:
        return 0.0
    tolerance = max(0.005, mass * 20e-6)
    k = np.searchsorted(x, mass - tolerance)
    best = 0.0
    while k < len(x) and x[k] <= mass + tolerance:
        best = max(best, y[k])
        k += 1
    return best


@njit(cache=True)
def internal_evidence(grid, x, y, weight, loc, offsets):
    """Three strongest independent distal fragment hypotheses, with diminishing weights."""
    match = np.zeros(len(grid))
    for i in range(len(grid)):
        match[i] = lookup(x, y, grid[i])
    score = np.empty(len(offsets) - 1)
    for i in range(len(score)):
        a, b, c = 0.0, 0.0, 0.0
        for j in range(offsets[i], offsets[i + 1]):
            e = weight[j] * match[loc[j]]
            if e > a:
                a, b, c = e, a, b
            elif e > b:
                b, c = e, b
            elif e > c:
                c = e
        score[i] = 1.35 * a + 0.9 * b + 0.55 * c
    return score


@njit(cache=True)
def mass_matches(front, order, right, centres):
    """A front is acid plus optional linker. Integer IDs fix ties independently of input scan order."""
    n = len(right)
    lohi = np.empty((len(centres), n, 2), np.int64)
    size = 0
    for i, centre in enumerate(centres):
        tol = max(0.005, centre * 15e-6)
        for j in range(n):
            lo = np.searchsorted(front, centre - tol - right[j])
            hi = np.searchsorted(front, centre + tol - right[j], side="right")
            lohi[i, j, 0], lohi[i, j, 1] = lo, hi
            size += hi - lo
    result = np.empty(size, np.int32)
    k = 0
    for i in range(len(centres)):
        for j in range(n):
            for p in range(lohi[i, j, 0], lohi[i, j, 1]):
                result[k] = order[p] * n + j
                k += 1
    return np.unique(result)


@njit(cache=True)
def endpoint(x, y, mass, is_acid):
    """Neutral forms on cleavage are an anhydrous acid and a free nucleophile."""
    observed = lookup(x, y, mass)
    water_loss = lookup(x, y, mass - WATER)
    if is_acid:
        secondary = max(
            water_loss, lookup(x, y, mass + WATER), lookup(x, y, mass - CO), lookup(x, y, mass - 2 * WATER)
        )
        return 4.0 * observed + 1.6 * secondary
    secondary = max(
        water_loss, lookup(x, y, mass - AMMONIA), lookup(x, y, mass - CO2), lookup(x, y, mass - CO - WATER)
    )
    return 4.5 * observed + 1.85 * secondary


@njit(cache=True)
def evaluate(ids, centres, x, y, acid, base, link, left_score, right_score, link_penalty):
    scores = np.empty(len(ids))
    has_evidence = len(x) > 0
    for i, code in enumerate(ids):
        pair, b = divmod(code, len(base))
        linker, a = divmod(pair, len(acid))
        ma, mb, ml = acid[a], base[b], link[linker]
        total = ma + ml + mb
        error = 1e10
        for centre in centres:
            error = min(error, abs(centre - total) / max(0.005, centre * 15e-6))
        score = left_score[a] + right_score[b] - link_penalty[linker] - 3.0 * error**2
        if has_evidence:
            u, v = ma - H, mb + H
            e = endpoint(x, y, u, True) + endpoint(x, y, v, False)
            if linker:
                other = endpoint(x, y, u + ml, True) + endpoint(x, y, v + ml, False)
                e = 0.72 * (e + other) + 0.6 * max(lookup(x, y, ml), lookup(x, y, ml - CO))
            score += e
        scores[i] = score
    return scores


def positions(sites, prefix):
    mass = sites[prefix + "_masses"]
    values, location = np.unique(mass, return_inverse=True)
    return values, sites[prefix + "_weight"], location, sites[prefix + "_offset"]


class Policy:
    """One fixed rule for every query and every intervention. Only physical spectra enter."""

    def __init__(self, tables, sites):
        a, b, linker = tables
        self.acid = a["mass"].to_numpy()
        self.base = b["mass"].to_numpy()
        self.link = np.r_[0.0, linker["mass"].to_numpy()]
        self.left = a["drawing"].to_list()
        self.right = b["drawing"].to_list()
        self.text = ["", *linker["text"]]
        self.left_penalty = a["cost"].to_numpy()
        self.right_penalty = b["cost"].to_numpy() + 0.55 * (b["element"].to_numpy() == 3)
        self.link_penalty = np.r_[0.0, 2.0 + linker["cost"].to_numpy()]
        self.sites = [positions(sites, k) for k in ("acid", "base")]
        combined = (self.link[:, None] + self.acid).ravel()
        self.order = np.argsort(combined)
        self.front = combined[self.order]
        self.capacity = len(self.front) * len(self.base)
        require(self.capacity < 2**31, "route overflow")

    def parts(self, code):
        pair, b = divmod(code, len(self.base))
        link, a = divmod(pair, len(self.acid))
        return a, b, link

    def write(self, code):
        require(0 <= code < self.capacity, "unknown route")
        a, b, linker = self.parts(int(code))
        middle = self.text[linker] + "-" if linker else ""
        return spelling(self.left[a]) + "-" + middle + spelling(self.right[b])

    def legal(self, centres):
        return mass_matches(self.front, self.order, self.base, centres)

    def propose(self, scans, *, direct=None):
        centres = centroids(scans)
        ids = self.legal(centres)
        x, y = ion_axis(scans)
        scores = []
        for (grid, w, loc, off), penalty in zip(
            self.sites, (self.left_penalty, self.right_penalty), strict=True
        ):
            scores.append(internal_evidence(grid, x, y, w, loc, off) - penalty)
        energy = evaluate(ids, centres, x, y, self.acid, self.base, self.link, *scores, self.link_penalty)
        require(np.isfinite(energy).all(), "invalid scores")
        order = np.lexsort((ids, -energy))
        if direct is not None:
            single = ids[order][ids[order] < len(self.acid) * len(self.base)][:25]
            direct[: len(single)] = single
        order = order[:DEPTH]
        return ids[order], energy[order], ids


def issue(root):
    files = {"test.parquet", "index.json", *TABLES, "sites.npz", "sites.json"}
    require(
        {p.name for p in root.iterdir()} == files
        and all((root / f).is_file() and not (root / f).is_symlink() for f in files),
        "foreign input",
    )
    policy = Policy(*checked_tables(root))
    raw = pl.read_parquet(root / "test.parquet")
    require(tuple(raw.columns) == FIELDS, "foreign field")
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(len(roster) == 739, "incomplete roster")
    actions = np.full((len(roster), DEPTH), -1, np.int32)
    scores = np.zeros_like(actions, dtype=np.float32)
    direct = np.full((len(roster), 25), -1, np.int32)
    lists = []
    counts = []
    h = hashlib.sha256()
    for q, scans in enumerate(raw.partition_by("molecule_id", maintain_order=True)):
        ids, energy, all_ids = policy.propose(scans, direct=direct[q])
        h.update(len(all_ids).to_bytes(8, "little"))
        h.update(all_ids.tobytes())
        actions[q, : len(ids)] = ids
        scores[q, : len(ids)] = energy
        counts.append(len(all_ids))
        lists.append([policy.write(code) for code in ids[:25]])
    response = pl.DataFrame(
        {"molecule_id": roster, "smiles": lists},
        schema={"molecule_id": pl.String, "smiles": pl.List(pl.String)},
    )
    output = {
        "policy": sha(Path(__file__)),
        "physical": sha(root / "test.parquet"),
        "primitives": LOCK,
        "sites": SITE_PROOF,
        "legal": h.hexdigest(),
    }
    response.write_parquet(root / "offers.parquet", metadata=output)
    np.savez_compressed(
        root / "actions.npz", ids=actions, score=scores, direct=direct, count=np.array(counts)
    )
    receipt.write(
        root / "summary.json",
        {
            **output,
            "process": usage.process(),
            "counts": sum(counts),
            "offers": sha(root / "offers.parquet"),
            "actions": sha(root / "actions.npz"),
        },
    )


if __name__ == "__main__":
    issue(Path.cwd())
