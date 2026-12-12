"""Post-issue join from released neutral identities to canonical physical rows."""

from __future__ import annotations

import json
from time import process_time

import numpy as np
import polars as pl

from casmi import chem
from casmi.compile_cache import grant
from casmi.inverse import observed_search
from casmi.structure.digests import DigestStore
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha
from scripts.v33.masked_policy import skeleton_candidates

KEYS = {
    "key_rows": "cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685",
    "key": "d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab",
    "smiles_heap": "ef5e11685fc7608713e14aa2cb0ecb16c713567b9ace48d7fbbfc386ebbb3c09",
    "smiles_off": "bad4f91c570defb34f7ad273506552e5fc42631497521f51c36d493035b72bd1",
}


def assignments(keys, skeleton, formula, ids, words, certs, composition):
    """Zero or one representative per supplied formula, retain all cross-composition aliases."""
    n = len(keys)
    require(
        len(skeleton) == len(formula) == n
        and len(np.unique(keys)) == n
        and (keys != b"").all()
        and len(ids) == len(words) == len(certs) == len(composition)
        and (words != b"").all()
        and (np.diff(ids) > 0).all()
        and (ids >= 0).all()
        and not np.isin(ids, observed_search.exclusions([])).any(),
        "ambiguous or missing identity",
    )
    order = np.argsort(keys)
    where = order[np.searchsorted(keys[order], words).clip(max=n - 1)]
    correct = keys[where] == words
    indices = np.flatnonzero(correct)
    found = where[indices]
    require(np.array_equal(skeleton[found], certs[indices]), "known key has a different skeleton")
    same = (formula[found] == composition[indices]).all(axis=1)
    owner = found[same]
    require(len(np.unique(owner)) == len(owner), "duplicate visible target within composition")
    matched = np.full(n, -1, np.int32)
    matched[owner] = ids[indices[same]]
    edges = np.r_[np.int64(0), np.bincount(found, minlength=n).cumsum(dtype=np.int64)]
    aliases = ids[indices[np.argsort(found, kind="stable")]].astype(np.int32)
    return matched, edges, aliases


def words(rows, permitted_cold):
    # Authenticate the native bytes even for sparse keys. No hidden role mask is opened.
    for name, pin in KEYS.items():
        path = catalogue.ISO / (name + ".npy")
        require(path.resolve() == path.absolute() and sha(path) == pin, "changed catalogue labels")
    source = catalogue._read
    address, key, off, heap = map(source, ("key_rows", "key", "smiles_off", "smiles_heap"))
    pos = np.minimum(np.searchsorted(address, rows), len(address) - 1)
    indexed = address[pos] == rows
    result = np.zeros(len(rows), "S14")
    result[indexed] = key[pos[indexed]]
    # Ask the common persistent cache once for every sparse match. Agreement
    # between its keys and the store is an independent witness of the axis.
    names = pl.Series("smiles", [heap[off[r] : off[r + 1]].tobytes().decode() for r in rows], pl.String)
    held = chem._held_keys(names)
    known = held != b""
    require(np.array_equal(result[known & indexed], held[known & indexed]), "canonical witness mismatch")
    result[~indexed] = held[~indexed]
    missing = np.flatnonzero(result == b"")
    print("Catalogue witnesses", len(rows), "sparse", int(indexed.sum()), "cold", len(missing), flush=True)
    require(len(missing) <= permitted_cold, "unpriced metric lookups")
    start = process_time()
    sample = missing[::32]
    if len(missing):
        result[sample] = chem.metric_keys(names.gather(sample))
        print("Cold profile", len(sample), process_time() - start, flush=True)
        pending = np.delete(missing, np.s_[::32])
        if len(pending):
            result[pending] = chem.metric_keys(names.gather(pending), workers=grant())
    require((result != b"").all(), "could not certify a catalogue absence")
    return result, dict(sparse=int(indexed.sum()), cold=len(missing), fills_parent_cpu=process_time() - start)


def resolve(keys, skeleton, formula, permitted_cold=0):
    meta = catalogue.ISO / "meta.json"
    require(sha(meta) == catalogue.META, "different physical inventory")
    check_skeleton(json.loads(meta.read_bytes())["skeleton"], "isomers")
    store = DigestStore()
    store.check()
    physical = catalogue._read("skel")
    rows = skeleton_candidates(physical, np.unique(skeleton))
    require(np.array_equal(physical[rows], store.skeleton[rows]), "mismatched skeleton definitions")
    off, rep, vectors = map(catalogue._read, ("group_off", "group_rep", "group_formula"))
    group = np.searchsorted(off, rows, side="right") - 1
    # Preserve possible aliases under every composition. The four equivalent
    # physical pairs follow the same canonical representative as live search.
    visible = (rows < off[group] + rep[group]) & ~np.isin(rows, observed_search.exclusions([]))
    ids = rows[visible]
    labels, stats = words(ids, permitted_cold)
    matched, edges, alternatives = assignments(
        keys, skeleton, formula, ids, labels, physical[ids], vectors[group[visible]]
    )
    return (
        matched,
        edges,
        alternatives,
        dict(
            compatible=len(rows),
            checked=len(ids),
            exact=int((matched >= 0).sum()),
            absent=int((np.diff(edges) == 0).sum()),
            other_formula=int(((matched < 0) & (np.diff(edges) > 0)).sum()),
            multiple_formula=int((np.diff(edges) > 1).sum()),
            **stats,
        ),
    )
