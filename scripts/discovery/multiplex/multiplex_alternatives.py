"""Construct adversarial chemistry controls independently of the acquired ions."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from casmi import cache
from casmi.e2s import isomers
from casmi.inverse import observed_search
from scripts.discovery import deployment_catalogue as code
from scripts.discovery import external_prior_skeleton as skeleton
from scripts.discovery import ion_bridge_graph as bridge
from scripts.discovery import multiplex_issue as issue
from scripts.discovery import multiplex_release as release
from scripts.discovery.prospective_frame import require, sha

catalogue = code.catalogue
FLAGS = "c73c5272175a52d0c54cd4ef1e6ff79a2b324b8e2c691e314b09fc081cebe495"


def source(x):
    # Recover acquisition and label permutation from the signed public role
    # with no second copy of the physical spectra.
    path = issue.view.ROOT / "receipt.json"
    proof = json.loads(issue.view.fit_projection._read(path, release.MEASURED))
    rows = issue.census()
    primary = rows.filter(pl.col("scan") == pl.col("event")).sort("mol_id", "scan")["scan"].to_numpy()
    owners, labels = np.unique(rows["mol_id"].to_numpy(), return_inverse=True)
    by_scan = pl.DataFrame({"event": primary}).with_row_index("local")
    attached = (
        rows.with_columns(label=pl.Series(labels))
        .join(by_scan, on="event", validate="m:1")
        .sort("local", "mol_id")
    )
    require(
        proof["ordered"] == issue.base.digest(primary)
        and proof["owner_axis"] == issue.base.digest(owners)
        and np.array_equal(attached["local"].to_numpy(), x.event)
        and np.array_equal(attached["label"].to_numpy(), x.labels),
        "unknown assignment order",
    )
    isobaric = np.maximum.reduceat(attached["isobaric"].fill_null(-1).to_numpy(), x.label_offsets[:-1])
    known = issue.base.owners()["smiles"]
    forbidden, missing = skeleton.certificates(known)
    require(not len(missing) and np.all(forbidden), "unknown public skeleton")
    names = known.gather(owners)
    sid = bridge.addresses(bridge.graph_cache(), names)
    return sid, names, isobaric, np.unique(forbidden)


def physical_groups(formula):
    fields = ("formula_key", "formula_group", "group_formula", "group_off", "group_rep")
    keys, ids, vectors, off, counts = map(catalogue._read, fields)
    codes = isomers.formula_keys(formula)
    at = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
    slot = ids[at]
    match = (keys[at] == codes) & (vectors[slot] == formula).all(1)
    return np.where(match, slot, -1), off, counts


def legal(sid, graph):
    known = (sid >= 0) & (sid < len(graph["status"]))
    index = sid[known]
    size = graph["atom_off"][index + 1] - graph["atom_off"][index]
    known[known] = (graph["status"][index] == 0) & (size > 0) & (size <= 128)
    return known


def match(targets, controls):
    """Maximum cardinality. Minimize total active-bit gap before maximizing Tanimoto."""
    if not len(targets) or not len(controls):
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0)
    a = np.bitwise_count(targets).sum(1, dtype=np.int32)
    b = np.bitwise_count(controls).sum(1, dtype=np.int32)
    shared = np.bitwise_count(targets[:, None, :] & controls[None, :, :]).sum(2, dtype=np.int32)
    similarity = shared / np.maximum(1, a[:, None] + b[None, :] - shared)
    distance = np.abs(a[:, None] - b[None, :])
    i, j = linear_sum_assignment(distance * (len(a) + 1.0) - similarity)
    return i, j, distance[i, j], similarity[i, j]


def candidates(formula, groups, counts, off):
    used = groups >= 0
    unique, count = np.unique(groups[used], return_counts=True)
    widths = np.minimum(counts[unique], np.maximum(32, 4 * count))
    start = np.r_[np.int64(0), np.cumsum(widths)]
    ids = np.arange(start[-1]) + np.repeat(off[unique] - start[:-1], widths)
    keys = np.repeat(unique, widths)
    require(np.all(np.diff(ids) > 0) and len(groups) == len(formula), "ambiguous inventory")
    return ids.astype(np.int32), keys


def alternatives(x, forbidden, graph):
    require(sha(catalogue.ISO / "meta.json") == catalogue.META, "changed catalogue")
    flag_file = catalogue.ISO / "flags.npy"
    require(sha(flag_file) == FLAGS, "changed radical tags")
    flags = np.load(flag_file, mmap_mode="r", allow_pickle=False)
    groups, off, counts = physical_groups(x.formula)
    pool, key = candidates(x.formula, groups, counts, off)
    skel = catalogue._read("skel")[pool]
    recognized = (skel > 0) & ~np.isin(skel, forbidden)
    allowed = recognized & legal(pool, graph) & ((flags[pool] & isomers.RADICAL) == 0)
    allowed &= ~np.isin(pool, observed_search.exclusions([]))
    ids, slots = pool[allowed], key[allowed]
    print("Pool", len(pool), len(ids), "starting single Morgan hash", flush=True)
    bits = catalogue._read("fp")
    cache.random_access(bits)
    fp = bits[ids]
    cache.release_random()
    del bits
    require(fp.shape == (len(ids), 32) and fp.any(1).all(), "unavailable candidate fingerprints")
    old = np.ascontiguousarray(x.bits[:, :256]).view(np.uint64)
    assignment = np.full(len(x.bits), -1, np.int32)
    delta = np.full(len(x.bits), np.nan)
    sim = np.full(len(x.bits), np.nan)
    for group in np.unique(slots):
        target = np.flatnonzero(groups == group)
        lo, hi = np.searchsorted(slots, [group, group + 1])
        i, j, d, t = match(old[target], fp[lo:hi])
        assignment[target[i]] = ids[lo + j]
        delta[target[i]] = d
        sim[target[i]] = t
    used = assignment >= 0
    require(used.any() and len(np.unique(assignment[used])) == used.sum(), "repeated public alternatives")
    summary = dict(
        prefixed=len(pool),
        after_all_library_skeleton=int(recognized.sum()),
        valid=len(ids),
        matched=int(used.sum()),
        exact_bit_count=int((delta == 0).sum()),
        mean_bit_gap=float(np.nanmean(delta)),
        mean_similarity=float(np.nanmean(sim)),
        p50_p95_gap=np.nanquantile(delta, [0.5, 0.95]).tolist(),
    )
    return assignment, summary


@dataclass(frozen=True, slots=True)
class Assay:
    inventory: bridge.Inventory
    choices: np.ndarray
    isobaric: np.ndarray
    stats: dict


def construct(x):
    sid, names, peaks, forbidden = source(x)
    graph = bridge.columns()
    valid = legal(sid, graph)
    print("Registered graphs", len(sid), int(valid.sum()), flush=True)
    require(valid.any(), "no observed structure graphs registered")
    alternatives_sid, stats = alternatives(x, forbidden, graph)
    stats["native_available"] = int(valid.sum())
    supplied = np.where(valid, sid, -1)
    external = alternatives_sid[alternatives_sid >= 0]
    for field in ("smiles_off", "smiles_heap"):
        require(sha(catalogue.ISO / (field + ".npy")) == code.KEYS[field], "changed representative name")
    all_names = pl.concat([names.filter(pl.Series(valid)), bridge.catalogue(external)])
    unique, first = np.unique(np.r_[supplied[valid], external], return_index=True)
    require(len(unique) < bridge.BLOCK, "increase bounded inventory streaming")
    diagnostic = {}
    (inventory,) = bridge.parts(unique, names=all_names.gather(first), graph=graph, stats=diagnostic)
    stats["graph"] = diagnostic
    addresses = np.stack((supplied, alternatives_sid), axis=1)
    choices = np.searchsorted(unique, addresses).astype(np.int32)
    ok = addresses >= 0
    require(np.array_equal(unique[choices[ok]], addresses[ok]), "unregistered candidate")
    physical = inventory.whole[choices]
    agrees = (physical[:, :, 8:] == x.formula[:, None, :]).all(2)
    usable = ok & (physical[:, :, 0] == 0) & agrees
    stats["disconnected"] = (ok & (physical[:, :, 0] != 0)).sum(0).tolist()
    stats["composition_mismatch"] = (ok & ~agrees).sum(0).tolist()
    choices[~usable] = -1
    return Assay(inventory, choices, peaks, stats)
