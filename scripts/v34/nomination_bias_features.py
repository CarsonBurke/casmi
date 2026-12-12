"""Independent candidate chemistry and scan summaries, plus numerical provenance controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import random_access, release_random
from casmi.chem import ELEMENT_INDEX, morgan_cache, pack_morgan
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from scripts.v33 import response_judge as judge
from scripts.v34 import nomination, nomination_grid

STRUCTURES = Path("data/library_open_v2/structures.parquet")
GRID_SHA = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"
PROBE_CHANNELS = (1, 2, 3, 4, 5, 8, 9, 13)


def _structures(p, rows):
    meta = json.loads(checked(nomination.PAIR_PATH.with_suffix(".json"), judge.MANIFEST).read_bytes())
    path = checked(STRUCTURES, meta["input_hashes"][str(STRUCTURES)])
    owners = p.select("owner_x", "owner_y").to_numpy().ravel()
    ref = pl.read_parquet(path, columns=["mol_id", "formula", "smiles", "key"])
    tab = pl.DataFrame({"mol_id": owners}).join(
        ref, on="mol_id", how="left", maintain_order="left", validate="1:1"
    )
    require(
        tab["smiles"].null_count() == tab["key"].null_count() == 0
        and np.array_equal(tab["formula"].to_numpy(), np.repeat(p["formula"].to_numpy(), 2)),
        "missing candidate or formula mismatch",
    )

    def lookup(cache):
        found = cache.found(tab["smiles"])
        bound = tab.join(found, on="smiles", how="left", validate="m:1", maintain_order="left")
        require(bound["row"].null_count() == 0, "uncached candidate")
        return bound["row"].to_numpy().astype(np.int64)

    require(np.array_equal(lookup(mol_cache()), rows), "candidate drawing mismatch")
    cache = morgan_cache()
    fp_rows = lookup(cache)
    idx, _, off = cache.arrays()
    random_access(idx)
    random_access(off)
    packed = pack_morgan(idx, off, fp_rows)
    release_random()
    return packed, tab["key"].rank("dense").to_numpy().astype(np.int64)


def _graph(rows):
    """Reduce mapped atom and bond counts once per drawing."""
    store = MolStore(mol_cache())
    col = store._mapped
    for name in ("frag_off", "formula_off", "atom_off", "bond_off", "atom_feat", "bond_feat"):
        random_access(col[name])

    def lengths(key):
        off = col[key + "_off"]
        return off[rows + 1] - off[rows]

    def graph_features(key):
        n = lengths(key)
        require((n > 0).all(), "empty graph axis")
        start = n.cumsum() - n
        slot = np.repeat(col[key + "_off"][rows] - start, n) + np.arange(n.sum())
        return col[key + "_feat"][slot].T, start

    frag, formulas = lengths("frag"), lengths("formula")
    (elem, degree, h, charge, aromatic, rings, size, hybrid, _), a = graph_features("atom")
    (kind, conj, cyclic), b = graph_features("bond")
    release_random()
    hetero = elem != ELEMENT_INDEX["C"]
    atoms = [
        degree == 1,
        degree >= 3,
        h == 0,
        charge != 2,
        aromatic,
        rings > 0,
        rings >= 2,
        (size > 0) & (size < 6),
        hybrid == 2,
        hetero & aromatic.astype(bool),
        hetero & (h > 0),
        hetero & (degree == 1),
    ]
    bonds = [kind == 1, kind == 2, conj, cyclic, (kind == 1) & (cyclic == 0)]
    values = np.column_stack(
        (
            frag,
            formulas,
            frag / np.maximum(formulas, 1),
            *(np.add.reduceat(v, a, dtype=np.int64) for v in atoms),
            *(np.add.reduceat(v, b, dtype=np.int64) for v in bonds),
        )
    )
    return values, frag


def chemistry(p, rows, grid):
    """This table has one record per structure, shared by every scan in its cell."""
    fp, lexical = _structures(p, rows)
    bits = np.bitwise_count(fp).sum(1)
    q, c = grid.query, grid.candidate
    sim = np.empty(len(q))
    for at in range(0, len(q), 8192):
        a, b = q[at : at + 8192], c[at : at + 8192]
        hit = np.bitwise_count(fp[a] & fp[b]).sum(1)
        sim[at : at + len(a)] = hit / (bits[a] + bits[b] - hit)
    require(
        np.array_equal(sim[(q ^ 1) == c], np.repeat(p["similarity"].to_numpy(), 2)), "fingerprint mismatch"
    )
    sim[q == c] = 0.0
    nearest = np.maximum.reduceat(sim, grid.start[:-1])
    avg = np.add.reduceat(sim, grid.start[:-1]) / (grid.width - 1)
    neighbors = np.add.reduceat((sim >= 0.5).astype(float), grid.start[:-1])
    structure, frag = _graph(rows)
    return np.column_stack((structure, bits, nearest, avg, neighbors)), lexical, frag, nearest


def acquisition(ids):
    """No masses or peaks matched to competing structures. Summary comes from the selected scan only."""

    def read(name):
        return np.load(nomination.SPECTRA / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    condition = np.column_stack([read(k)[ids] for k in ("charge", "domain_id", "adduct_id", "lib_id")])
    energy = read("ce")[ids]
    energy[~np.isfinite(energy) | (energy <= 0)] = 0
    off, w = read("off"), read("w")
    random_access(w)
    counts = off[ids + 1] - off[ids]
    require((counts > 0).all(), "empty source spectrum")
    start = counts.cumsum() - counts
    weight = w[np.repeat(off[ids] - start, counts) + np.arange(counts.sum())].astype(float)
    release_random()
    total = np.add.reduceat(weight, start)
    require((weight >= 0).all() and (total > 0).all(), "invalid source weights")
    normalized = weight / np.repeat(total, counts)
    entropy = -np.add.reduceat(normalized * np.log(normalized.clip(min=1e-30)), start)
    summary = np.column_stack(
        (
            counts,
            entropy,
            np.maximum.reduceat(normalized, start),
            np.add.reduceat(normalized**2, start),
            np.add.reduceat((normalized > 0.01).astype(float), start),
        )
    )
    return np.column_stack((condition, energy)), summary


def products(grid, chemistry, summary):
    """Cross candidate variation with measured summary without reading peers' scans."""
    # Stored paths, distinct formulas, branching, heteroatoms, unsaturated
    # bonds, fingerprint bits and nearest-neighbor similarity.
    z = chemistry[grid.candidate][:, [0, 1, 2, 4, 13, 16, 20, 21]]
    centered = z - np.repeat(
        np.add.reduceat(z, grid.start[:-1], axis=0) / grid.width[:, None], grid.width, axis=0
    )
    rms = np.sqrt(np.add.reduceat(centered**2, grid.start[:-1], axis=0) / grid.width[:, None] + 1e-8)
    normalized = centered / rms[grid.query]
    return (normalized[:, :, None] * np.log1p(summary[grid.query, None, :])).reshape(len(z), -1)


def numeric(obs, g, off):
    """Low bits of global floats and nonzero peak scores, excluding any identifiers."""
    require(
        off[0] == 0
        and off[-1] == len(obs)
        and (np.diff(off) >= 0).all()
        and len(off) == len(g) + 1
        and g.dtype == obs.dtype == np.float32
        and g.shape[1:] == (4,)
        and obs.shape[1:] == (16,),
        "bad float tape",
    )
    bins = np.repeat(np.arange(len(g)), np.diff(off))

    def total(z):
        return np.bincount(bins, weights=z, minlength=len(g))

    # Preserve only least-significant mantissa bits. Zero-fill on missing
    # predictions is itself revealing, so smooth toward a uniform null.
    columns = [(g.view(np.uint32) & mask).astype(float) / mask for mask in (7, 255)]
    for j in PROBE_CHANNELS:
        columns.append(mantissa(obs[:, j], bins, len(g)))
    return total(obs[:, 0]), np.column_stack(columns)


def controls(obs, g, off):
    """Measure physical strengths and incidence of exact constants in emitted scores."""
    bins = np.repeat(np.arange(len(g)), np.diff(off))

    def total(v):
        return np.bincount(bins, weights=v, minlength=len(g))

    clamp = np.column_stack(
        [
            total(obs[:, 1] == 1),
            total(obs[:, 2] == -15),
            total(obs[:, 2] == 25),
            total(abs(obs[:, 8]) == 20),
            total(obs[:, 9] == -10),
            total(obs[:, 9] == 10),
        ]
    )
    physical = np.column_stack(
        [
            g,
            clamp,
            total(obs[:, 0]),
            *(total(obs[:, j]) for j in PROBE_CHANNELS),
            total(abs(obs[:, 9])),
            total(obs[:, 7] * obs[:, 0]),
            total(obs[:, 7] * obs[:, 1]),
        ]
    )
    return clamp, physical


def _load(sha, full):
    if sha == GRID_SHA:
        data = nomination_grid.load(sha)
    else:
        from scripts.v35 import provenance

        require(sha and sha == provenance.FIT, "unregistered fit grid")
        data = provenance.load("fit", sha)
    require(
        np.array_equal(data["start"], full.start) and np.array_equal(data["candidate"], full.candidate),
        "different nomination roster",
    )
    return data


def physical(sha, full, keep):
    data = _load(sha, full)
    part = []
    for a in range(0, len(keep), 8192):
        b = min(len(keep), a + 8192)
        off = data["ion_off"][a : b + 1]
        args = data["obs"][off[0] : off[-1]], data["global"][a:b], off - off[0]
        part.append((*numeric(*args), *controls(*args)))
    count, bits, clamp, actual = [np.concatenate(v)[keep] for v in zip(*part, strict=True)]
    return count, data["global"][keep, 0], bits, clamp, actual


def shared_weights(start, off, weights):
    """One measured weight per peak ordinal, symmetrically shared across all columns."""
    counts = np.diff(off)
    k = np.diff(start)
    require(
        start[0] == off[0] == 0
        and start[-1] == len(counts)
        and off[-1] == len(weights)
        and (k > 0).all()
        and (counts >= 0).all()
        and np.array_equal(counts, np.repeat(counts[start[:-1]], k)),
        "different measured slots within one acquisition",
    )
    common = np.empty_like(weights)
    for width in np.unique(k):
        first = start[:-1][k == width]
        n = counts[first]
        slot = np.repeat(off[first] - (n.cumsum() - n), n) + np.arange(n.sum())
        ids = slot[:, None] + np.repeat(n, n)[:, None] * np.arange(width)
        common[ids] = weights[ids].mean(axis=1, dtype=np.float64)[:, None]
    return common


def residuals(w, p):
    """Same measured weights and predictions, changing only log arithmetic and clipping."""
    valid = p > 0

    def difference(dtype):
        weight = np.maximum(w.astype(dtype), dtype(1e-6))
        prediction = np.where(valid, p, 1).astype(dtype)
        return np.where(valid, np.log(weight) - np.log(prediction), 0).astype(np.float32)

    single, double = difference(np.float32), difference(np.float64)
    return single.clip(-10, 10), double.clip(-10, 10), double


def reconstruction(sha, full, keep):
    data = _load(sha, full)
    start, off, obs = data["start"], data["ion_off"], data["obs"]
    common = shared_weights(start, off, obs[:, 7])
    bands = np.array([0.5, 2.0, 5.0, 10.0])
    rates = np.zeros((4, len(bands), 2), np.int64)
    parts = []
    for a in range(0, len(keep), 8192):
        b = min(len(keep), a + 8192)
        slots = slice(off[a], off[b])
        group = np.repeat(np.arange(b - a), np.diff(off[a : b + 1]))
        active = keep[a:b][group]
        rows = []
        for j, res in enumerate((obs[slots, 9], *residuals(common[slots], obs[slots, 4]))):
            rows.append(mantissa(res, group, b - a))
            ok = active & (abs(res) < 10) & (res != 0)
            binning = np.searchsorted(bands, abs(res[ok]), side="right")
            rates[j, :, 0] += np.bincount(binning, minlength=len(bands))
            rates[j, :, 1] += np.bincount(
                binning, weights=(res[ok].view(np.uint32) & 7) == 0, minlength=len(bands)
            ).astype(np.int64)
        parts.append(np.stack(rows, axis=1))
    return np.concatenate(parts)[keep], rates


def mantissa(v, group, n):
    def total(z):
        return np.bincount(group, weights=z, minlength=n)

    low = v.view(np.uint32) & 255
    den = total(v != 0)
    return np.column_stack(
        ((total(low) + 127.5) / (den + 1), (total((v != 0) & ((low & 7) == 0)) + 0.125) / (den + 1))
    )
