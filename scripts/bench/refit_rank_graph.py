"""Necessary graph matches before exact W1 donor identity and scaffold lookups."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import get_num_threads, njit, prange, set_num_threads
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX
from casmi.molstore import N_ATOM_FEAT
from casmi.structure.certify import digest, skeleton_certificate
from casmi.structure.digests import ATOMIC_NUMBER, DigestStore, _code_digest
from casmi.structure.graph import HeapStrings, drawn_graph, graph_cache
from casmi.structure.skeleton import check_skeleton, skeleton_digest

HYDROGEN = ELEMENT_INDEX["H"]


@njit(cache=True, inline="always")
def _mix(value):
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@njit(cache=True)
def core_hash(atoms, bonds):
    """Order-invariant signature of the element-labelled heavy 2-core; collisions only retain extra rows."""
    n = len(atoms)
    if not n:
        return np.uint64(0)
    degree = np.zeros(n, dtype=np.int16)
    for left, right in bonds:
        if atoms[left, 0] != HYDROGEN and atoms[right, 0] != HYDROGEN:
            degree[left] += 1
            degree[right] += 1
    offsets = np.empty(n + 1, dtype=np.int16)
    offsets[0] = 0
    for atom in range(n):
        offsets[atom + 1] = offsets[atom] + degree[atom]
    neighbors = np.empty(offsets[-1], dtype=np.uint8)
    tail = offsets[:-1].copy()
    for left, right in bonds:
        if atoms[left, 0] != HYDROGEN and atoms[right, 0] != HYDROGEN:
            neighbors[tail[left]] = right
            neighbors[tail[right]] = left
            tail[left] += 1
            tail[right] += 1

    queue = np.empty(n, dtype=np.uint8)
    first = 0
    last = 0
    for atom in range(n):
        if degree[atom] <= 1:
            queue[last] = atom
            last += 1
    while first < last:
        atom = queue[first]
        first += 1
        degree[atom] = 0
        for edge in range(offsets[atom], offsets[atom + 1]):
            other = neighbors[edge]
            if degree[other] >= 2:
                degree[other] -= 1
                if degree[other] == 1:
                    queue[last] = other
                    last += 1

    # Repeated neighbour aggregation improves selectivity without assuming bonds keep their aromatic encoding.
    labels = np.zeros(n, dtype=np.uint64)
    updated = np.zeros(n, dtype=np.uint64)
    for atom in range(n):
        if degree[atom]:
            labels[atom] = _mix(np.uint64((int(atoms[atom, 0]) + 1) * 256 + degree[atom]))
    for _ in range(2):
        for atom in range(n):
            if degree[atom]:
                value = labels[atom]
                for edge in range(offsets[atom], offsets[atom + 1]):
                    other = neighbors[edge]
                    if degree[other]:
                        value += _mix(labels[other])
                updated[atom] = _mix(value)
        labels, updated = updated, labels
    total = np.uint64(0)
    for atom in range(n):
        if degree[atom]:
            total += _mix(labels[atom])
    return _mix(total) | np.uint64(1)


@njit(parallel=True, cache=True)
def core_hashes(rows, atom, bond, atom_off, bond_off):
    out = np.zeros(len(rows), np.uint64)
    for i in prange(len(rows)):
        row = rows[i]
        out[i] = core_hash(atom[atom_off[row]:atom_off[row + 1]], bond[bond_off[row]:bond_off[row + 1]])
    return out


@njit(cache=True)
def heavy_topology(atoms, bonds):
    """Hash element-labelled heavy connectivity, independently of bond order and atom order."""
    n = len(atoms)
    if not n:
        return np.uint64(0)
    degrees = np.zeros(n, np.uint16)
    for a, b in bonds:
        if atoms[a, 0] != HYDROGEN and atoms[b, 0] != HYDROGEN:
            degrees[a] += 1
            degrees[b] += 1
    labels = np.zeros(n, np.uint64)
    messages = np.empty(n, np.uint64)
    for a in range(n):
        if atoms[a, 0] != HYDROGEN:
            labels[a] = _mix(np.uint64((int(atoms[a, 0]) + 1) * 256 + degrees[a]))
    for _ in range(2):
        messages[:] = labels
        for a, b in bonds:
            if atoms[a, 0] != HYDROGEN and atoms[b, 0] != HYDROGEN:
                messages[a] += _mix(labels[b])
                messages[b] += _mix(labels[a])
        for a in range(n):
            if atoms[a, 0] != HYDROGEN:
                labels[a] = _mix(messages[a])
    total = np.uint64(0)
    for a in range(n):
        total += labels[a]
    return _mix(total) | np.uint64(1)


@njit(cache=True, parallel=True)
def packed_topologies(rows, atom, bond, atom_off, bond_off):
    out = np.empty(len(rows), np.uint64)
    for i in prange(len(rows)):
        row = rows[i]
        out[i] = heavy_topology(atom[atom_off[row]:atom_off[row + 1]], bond[bond_off[row]:bond_off[row + 1]])
    return out


def held_topologies(graphs, held: pl.DataFrame) -> tuple[np.ndarray, pl.Series]:
    found = graphs.found(held["smiles"]).sort("row")
    cols = graphs.columns()
    values = packed_topologies(found["row"].to_numpy(), cols["atom"], cols["bond"],
                               cols["atom_off"], cols["bond_off"])
    indexed = found.select("smiles", topology=pl.Series(values)).filter(pl.col("topology") != 0)
    missing = held.join(indexed.select("smiles"), on="smiles", how="anti")
    # A target missing both graph stores still has its signed drawing. Unsupported graphs stay unknown.
    fallback = []
    for s in missing["smiles"]:
        a, b, _ = drawn_graph(Chem.MolFromSmiles(s))
        fallback.append(heavy_topology(a, b))
    missing = missing.with_columns(topology=pl.Series(fallback, dtype=pl.UInt64))
    all_known = np.unique(np.r_[indexed["topology"].to_numpy(), missing["topology"].to_numpy()])
    return all_known[all_known != 0], missing.filter(pl.col("topology") == 0)["heavy"].unique()


def reference_cores(scaffolds: pl.Series) -> np.ndarray:
    targets = []
    for s in scaffolds:
        atoms, bonds, _ = drawn_graph(Chem.MolFromSmiles(s))
        targets.append(core_hash(atoms, bonds))
    return np.asarray(targets, np.uint64)


def core_candidates(graphs, found: pl.DataFrame, scaffolds: pl.Series, workers: int) -> pl.DataFrame:
    """Drawings whose packed 2-core rules out a specific Murcko scaffold match."""
    targets = reference_cores(scaffolds)
    if (targets == 0).any() or found.is_empty():
        return pl.DataFrame(schema={"smiles": pl.String, "different_core": pl.Boolean})
    found = found.sort("row")
    cols = graphs.columns()
    threads = get_num_threads()
    try:
        set_num_threads(min(threads, workers))
        signatures = core_hashes(found["row"].to_numpy(), cols["atom"], cols["bond"], cols["atom_off"], cols["bond_off"])
    finally:
        set_num_threads(threads)
    return found.select("smiles", different_core=pl.Series((signatures != 0) & ~np.isin(signatures, targets)))


def skeleton_lookup(graphs, found: pl.DataFrame) -> pl.DataFrame:
    """Measured heavy-skeleton digest by exact drawing, when the registered store has it."""
    digests = DigestStore(graphs.root / f"digests_{_code_digest()}")
    if not len(digests):
        return pl.DataFrame(schema={"smiles": pl.String, "skeleton": pl.UInt64})
    check_skeleton(digests.meta.get("skeleton"), digests.root)
    known = found.filter(pl.col("row") < len(digests)).sort("row")
    return known.select("smiles", skeleton=pl.Series(digests.skeleton[known["row"].to_numpy()]))


def held_skeletons(graphs, held: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    known = skeleton_lookup(graphs, found.join(held.select("smiles"), on="smiles", how="semi"))
    held = held.join(known, on="smiles", how="left", maintain_order="left")
    unknown = held.filter(pl.col("smiles").is_not_null() & (pl.col("skeleton").fill_null(0) == 0))["smiles"].unique()
    if len(unknown):
        calculated = pl.DataFrame({"smiles": unknown,
                                   "computed": pl.Series([skeleton_digest(s) for s in unknown], dtype=pl.UInt64)})
        held = held.join(calculated, on="smiles", how="left").with_columns(
            skeleton=pl.coalesce("computed", "skeleton")).drop("computed")
    return held


@njit(cache=True)
def packed_skeleton(atoms, bonds):
    """The certified heavy skeleton using the legacy inverse graph's lossless topology."""
    elements = np.empty(len(atoms), np.int64)
    at = np.full(len(atoms), -1, np.int64)
    n = 0
    for i in range(len(atoms)):
        label = atoms[i, 0]
        if label != HYDROGEN:
            elements[n] = ATOMIC_NUMBER[label]
            at[i] = n
            n += 1
    ends = np.empty((len(bonds), 2), np.int64)
    m = 0
    for left, right in bonds:
        if at[left] >= 0 and at[right] >= 0:
            ends[m, 0], ends[m, 1] = at[left], at[right]
            m += 1
    cert = skeleton_certificate(elements[:n], ends[:m])
    return digest(cert) if len(cert) else np.uint64(0)


@njit(cache=True, parallel=True)
def legacy_signatures(rows, core, key, idx, off):
    skeleton, cores = np.zeros(len(rows), np.uint64), np.zeros(len(rows), np.uint64)
    for i in prange(len(rows)):
        start = off[rows[i]]
        n, m = int(idx[start]), int(idx[start + 1]) + 256 * int(idx[start + 2])
        if n == 0:
            continue
        a, b = start + 3, start + 3 + n * N_ATOM_FEAT
        atoms = idx[a:b].reshape(n, N_ATOM_FEAT)
        bonds = idx[b:b + 2 * m].reshape(m, 2)
        if core[i]:
            cores[i] = core_hash(atoms, bonds)
        if key[i]:
            skeleton[i] = packed_skeleton(atoms, bonds)
    return cores, skeleton


@njit(cache=True, parallel=True)
def legacy_topology_mismatches(rows, enabled, idx, off, targets):
    excluded = np.zeros(len(rows), np.bool_)
    for i in prange(len(rows)):
        if not enabled[i]:
            continue
        start = off[rows[i]]
        n, m = int(idx[start]), int(idx[start + 1]) + 256 * int(idx[start + 2])
        if n:
            a, b = start + 3, start + 3 + n * N_ATOM_FEAT
            label = heavy_topology(idx[a:b].reshape(n, N_ATOM_FEAT), idx[b:b + 2 * m].reshape(m, 2))
            at = np.searchsorted(targets, label)
            excluded[i] = label != 0 and (at == len(targets) or targets[at] != label)
    return excluded


@njit(cache=True)
def merge_hashes(order, hashes, index_hash, index_check, index_rows):
    """Visit each complete index once and check both halves of every matched key."""
    rows = np.full(len(order), -1, np.int64)
    pos = 0
    for i in order:
        target = hashes[i, 0]
        while pos < len(index_hash) and index_hash[pos] < target:
            pos += 1
        j = pos
        while j < len(index_hash) and index_hash[j] == target:
            if index_check[j] == hashes[i, 1]:
                rows[i] = index_rows[j]
                break
            j += 1
    return rows


def find_drawings(graphs, names: pl.Series) -> pl.DataFrame:
    """Stream the sorted mapped index once for the full roster instead of rescanning it per request block."""
    from casmi.cache import KeyIndex, key_hashes

    if len(names) == 0:
        return pl.DataFrame(schema=graphs.INDEX_SCHEMA)
    covered, arrays = KeyIndex(graphs.root).open(graphs.generation())
    parts = graphs.index_parts()
    tables = []
    if arrays is not None:
        hashes = np.empty((len(names), 2), dtype=np.uint64)
        chunk = graphs.LOOKUP_CHUNK
        for first in range(0, len(names), chunk):
            block = names.slice(first, chunk)
            hashes[first:first + len(block)] = key_hashes(block.to_list())
        order = np.argsort(hashes[:, 0], kind="stable")
        rows = merge_hashes(order, hashes, arrays["hash"], arrays["check"], arrays["row"])
        keep = rows >= 0
        tables.append(pl.DataFrame({"smiles": names.filter(keep), "row": rows[keep]}, schema=graphs.INDEX_SCHEMA))
    tail = [p for p in parts if int(p.stem) >= covered]
    if tail:
        tables.append(pl.scan_parquet(tail).join(names.to_frame("smiles").lazy(), on="smiles", how="semi")
                      .collect(engine="streaming"))
    return pl.concat(tables) if tables else pl.DataFrame(schema=graphs.INDEX_SCHEMA)


def stored_keys(path: Path, graphs, found: pl.DataFrame) -> pl.DataFrame:
    """Read sparse exact metric keys for the graph prefix in IsomerStore row order."""
    meta = json.loads((path / "meta.json").read_text())
    database = json.loads((graphs.root / "database.json").read_text())
    if (database["store_build"], database["rows"]) != (meta["build"], meta["rows"]):
        raise ValueError("the graph cache prefixes a different isomer store")
    prefix = found.filter(pl.col("row") < meta["rows"])
    indexes = np.load(path / "key_rows.npy", mmap_mode="r")
    positions = np.searchsorted(indexes, prefix["row"].to_numpy()).clip(max=len(indexes) - 1)
    matches = indexes[positions] == prefix["row"].to_numpy()
    hit = prefix.filter(pl.Series(matches))
    names = HeapStrings(np.load(path / "smiles_heap.npy", mmap_mode="r"),
                        np.load(path / "smiles_off.npy", mmap_mode="r"))
    if any(names[i] != name for name, i in hit.iter_rows()):
        raise ValueError("an isomer-store key does not address the exact graph drawing")
    keys = np.load(path / "key.npy", mmap_mode="r")[positions[matches]]
    return hit.select("smiles").with_columns(pl.Series("key", keys.astype(str)).replace("", None))


def legacy_filters(cache: Path, missing: pl.DataFrame, targets: np.ndarray, workers: int,
                   key_topologies: np.ndarray | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    from casmi.molgraph import graph_cache as legacy_cache

    legacy = legacy_cache(cache)
    found = find_drawings(legacy, missing["smiles"]).join(missing, on="smiles", validate="1:1").sort("row")
    if found.is_empty():
        return (pl.DataFrame(schema={"smiles": pl.String, "different_core": pl.Boolean}),
                pl.DataFrame(schema={"smiles": pl.String, "skeleton": pl.UInt64, "topology_excluded": pl.Boolean}))
    idx, _, off = legacy.arrays()
    threads = get_num_threads()
    try:
        set_num_threads(min(threads, workers))
        rows = found["row"].to_numpy()
        excluded = (legacy_topology_mismatches(rows, found["screen_topology"].to_numpy(), idx, off, key_topologies)
                    if key_topologies is not None else np.zeros(len(found), bool))
        cores, skeleton = legacy_signatures(rows, found["core"].to_numpy(), found["key"].to_numpy() & ~excluded, idx, off)
    finally:
        set_num_threads(threads)
    core = found.select("smiles", different_core=pl.Series((cores != 0) & ~(targets == 0).any() & ~np.isin(cores, targets)))
    key = found.select("smiles", skeleton=pl.Series(skeleton), topology_excluded=pl.Series(excluded)).filter(
        (pl.col("skeleton") != 0) | pl.col("topology_excluded"))
    return core, key


def graph_filters(cache: Path, rows: pl.DataFrame, core: pl.Expr, key: pl.Expr,
                  scaffolds: pl.Series, held: pl.DataFrame, workers: int,
                  topology: tuple[np.ndarray, pl.Series] | None = None) -> pl.DataFrame:
    """Only omit expensive matches if the packed necessary conditions can rule them out."""
    graphs = graph_cache(cache)
    requests = rows.filter(core | key).select("smiles", "heavy", core=core, key=key)
    found = find_drawings(graphs, pl.concat([requests["smiles"], held["smiles"].drop_nulls()]).unique())
    core_rows = found.join(rows.filter(core).select("smiles"), on="smiles", how="semi")
    different_core = core_candidates(graphs, core_rows, scaffolds, workers)
    keys = rows.filter(key).select("smiles", "heavy")
    known = skeleton_lookup(graphs, found.join(keys.select("smiles"), on="smiles", how="semi")).with_columns(
        topology_excluded=pl.lit(False))
    missing = requests.join(found.select("smiles"), on="smiles", how="anti")
    if missing.height:
        topologies = None
        if topology is not None:
            topologies, uncertain = topology
            missing = missing.with_columns(screen_topology=pl.col("key") & pl.col("heavy").is_not_null() &
                                           ~pl.col("heavy").is_in(uncertain.implode()))
        legacy_core, legacy_key = legacy_filters(cache, missing, reference_cores(scaffolds), workers, topologies)
        different_core = pl.concat([different_core, legacy_core])
        known = pl.concat([known, legacy_key])
    selected = held_skeletons(graphs, held, found)
    unknown_heavy = selected.filter(pl.col("skeleton").fill_null(0) == 0)["heavy"].unique()
    known_heavy = selected["skeleton"].drop_nulls().unique()
    different_key = keys.join(known, on="smiles", how="inner").select(
        "smiles", different_key=pl.col("topology_excluded") | (
            pl.col("heavy").is_not_null() & ~pl.col("heavy").is_in(unknown_heavy.implode()) &
            (pl.col("skeleton") != 0) & ~pl.col("skeleton").is_in(known_heavy.implode())),
    )
    return rows.join(different_core, on="smiles", how="left", validate="1:1").join(
        different_key, on="smiles", how="left", validate="1:1").with_columns(
        pl.col("different_core", "different_key").fill_null(False))
