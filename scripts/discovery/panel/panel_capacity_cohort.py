"""Training-only projection of 36878 with copy, scaffold, skeleton and Morgan components."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from time import process_time

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.cache import CACHE, ValueStore
from casmi.chem import morgan_cache, pack_morgan
from casmi.data.mirrors import groups
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery.lineage_core import _popcount, check

DATA = Path("data")
ELIGIBLE = DATA / "tmp/discovery_natural_incidence_20261211"
CENSUS = "98fd7665609da958ffeb3cef4a8f88970fe8141fb13b5378ebf8265392c391e5"
ROUTE = DATA / "tmp/ranker_union_20261128/family-routes"
MANIFEST = "166df7f11aea7267e1d4d0eb927dbddfc3524ae36c2f94b8212c30a55d12828e"
ROOT = DATA / "tmp/panel_capacity_20261211"
ROLES = ROOT / "roles.npz"
FAMILY_SHA = "fdced99aef93348d5cabb2d54ff200a2f1618a9b13a5bbd589207cc2992499d7"
LABEL_SHA = "ab15ddb44767b4fc8b7d43ac42462e07c3d847be0b8669a80f4b397345d76167"


def _signed_tables():
    """Filter all metadata at projection by the authorized physical IDs and recording rows."""
    census = json.loads(checked(ELIGIBLE / "census.json", CENSUS).read_bytes())
    route = json.loads(checked(ROUTE / "manifest.json", MANIFEST).read_bytes())
    check(not any(route["overlap"].values()) and not any(route["inherited_v4_overlap"].values()), "routes")
    owners = pl.read_parquet(checked(ELIGIBLE / "eligible.parquet", census["eligibility"]["sha256"]))
    rows = owners.select("mol_id", scan="rows").explode("scan", empty_as_null=False)
    check(len(owners) == owners["mol_id"].n_unique() == 100211, "incomplete owner projection")
    check(len(rows) == rows["scan"].n_unique() == 621529, "incomplete acquisition projection")
    check(owners["ambiguous"].sum() == 263 and owners["missing"].sum() == 3565, "wrong absence labels")
    owners = owners.drop("rows").sort("mol_id")
    selected = owners["mol_id"].implode()
    scans = rows["scan"].implode()
    inventory = DATA / "library_open_v2/structures.parquet"
    structures = (
        pl.scan_parquet(checked(inventory, census["inputs"][str(inventory)]))
        .filter(pl.col("mol_id").is_in(selected))
        .select("mol_id", "smiles", "libs")
        .collect()
    )
    meta = (
        pl.scan_parquet(checked(DATA / "corpus/spectra_store/meta.parquet", census["meta"]))
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(scans))
        .select("mol_id", "scan", "domain", "lib")
        .collect()
    )

    def read(name):
        return pl.scan_parquet(checked(ROUTE / name, route["outputs"][name]["sha256"]))

    keys = (
        read("keys.parquet")
        .filter(pl.col("qid").is_in(selected.cast(pl.List(pl.Int64))))
        .select(pl.col("qid").cast(pl.UInt32).alias("mol_id"), "metric_key", "group", "component_key")
        .collect()
    )
    routed = (
        read("routes.parquet")
        .filter(pl.col("scan").is_in(scans.cast(pl.List(pl.Int64))))
        .select(pl.col("scan", "mol_id").cast(pl.UInt32), "metric_key", "copy_root")
        .collect()
    )
    owners = owners.join(structures, on="mol_id", validate="1:1").join(keys, on="mol_id", validate="1:1")
    observations = (
        rows.join(meta, on=["mol_id", "scan"], validate="1:1")
        .join(routed, on=["mol_id", "scan"], validate="1:1")
        .join(owners.select("mol_id", "metric_key"), on=["mol_id", "metric_key"], validate="m:1")
        .drop("metric_key")
    )
    check(len(owners) == owners["metric_key"].n_unique() == 100211, "owner/key mismatch")
    check(len(observations) == len(rows), "physical recording/owner mismatch")
    check(not any(observations.null_count().row(0) + owners.null_count().row(0)), "missing metadata")
    return owners.sort("mol_id"), observations.sort("scan"), census["projection"]


def _rows(cache, smiles):
    frame = smiles.to_frame().join(
        cache.found(smiles), on="smiles", how="left", validate="m:1", maintain_order="left"
    )
    check(not frame["row"].null_count(), "unknown structure in cache")
    return frame["row"].to_numpy()


def _bits(smiles):
    cache = morgan_cache()
    rows = _rows(cache, smiles)
    idx, _, off = cache.arrays()
    bits = np.empty((len(rows), 32), np.uint64)
    for start in range(0, len(rows), 4096):
        bits[start : start + 4096] = pack_morgan(idx, off, rows[start : start + 4096])
    return bits


@njit(cache=True)
def _root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _link(parent, bits, folded, count, stop, offset, step):
    """Stream the count band. Folding by parity gives a lower bound on Hamming distance."""
    candidates = full = links = 0
    for i in range(offset, len(bits), step):
        candidates += stop[i] - i - 1
        for j in range(i + 1, stop[i]):
            # T = (a+b-h)/(a+b+h) >= 13/20 iff 33*h <= 7*(a+b).
            limit = 7 * (count[i] + count[j])
            h = 0
            for k in range(4):
                h += int(_popcount(folded[i, k] ^ folded[j, k]))
            if 33 * h > limit:
                continue
            full += 1
            h = 0
            for k in range(32):
                h += int(_popcount(bits[i, k] ^ bits[j, k]))
            if 33 * h <= limit:
                left, right = _root(parent, i), _root(parent, j)
                if left != right:
                    parent[max(left, right)] = min(left, right)
                    links += 1
    return candidates, full, links


def connected(keys, skeleton, bits):
    """Close all family edges before any source, ambiguous-label or assay filtering."""
    n = len(keys)
    check(n > 0 and skeleton.shape == (n,) and skeleton.min() > 0, "unresolved skeleton")
    check(bits.shape == (n, 32) and bits.dtype == np.uint64, "invalid fingerprint layout")
    count = np.bitwise_count(bits).sum(axis=1, dtype=np.int64)
    check(count.min() > 0, "empty fingerprint")
    order = np.argsort(count, kind="stable")
    count, bits = count[order], bits[order]
    folded = np.bitwise_xor.reduce(bits.reshape(n, 8, 4), axis=1)
    stop = np.searchsorted(count, (20 * count) // 13, side="right")

    def first(labels):
        _, start, inverse = np.unique(labels[order], return_index=True, return_inverse=True)
        return start[inverse]

    parent = groups(n, np.tile(np.arange(n), 2), np.r_[first(keys), first(skeleton)])
    initial = np.unique(parent).size
    # Compile on zero iterations. Profile an interleaved 1/32 sample of the
    # actual work, then finish the other 31 slices without redoing a pair.
    _link(parent, bits, folded, count, stop, n, 1)
    t0 = process_time()
    prefix = _link(parent, bits, folded, count, stop, 0, 32)
    elapsed = process_time() - t0
    triples = [prefix, *(_link(parent, bits, folded, count, stop, i, 32) for i in range(1, 32))]
    candidates, full, links = map(int, np.sum(triples, axis=0))
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    families = np.empty_like(parent)
    families[order] = order[parent]
    check(np.unique(families).size == initial - links, "incomplete component closure")
    return families, dict(
        copy_scaffold_skeleton=initial,
        merged_by_morgan=links,
        final_components=initial - links,
        all_pairs=n * (n - 1) // 2,
        band_pairs=candidates,
        full_comparisons=full,
        profile_band_pairs=prefix[0],
        profile_cpu_s=elapsed,
        closure_cpu_s=process_time() - t0,
    )


def build():
    """Create a compact reusable projection of training role labels, without acquisitions."""
    check(not ROLES.exists(), "existing family projection")
    owners, scans, inherited = _signed_tables()
    names = owners["smiles"]
    store = DigestStore()
    store.check()
    ids = _rows(graph_cache(), names)
    check(ids.max() < len(store), "missing graph digest")
    skeleton = store.skeleton[ids]
    bits = _bits(names)
    labels = owners["component_key"].cast(pl.Categorical).to_physical().to_numpy()
    family, audit = connected(labels, skeleton, bits)
    scores = ValueStore(CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(names)
    owners = (
        owners.join(scores, on="smiles", how="left", validate="m:1", maintain_order="left")
        .with_columns(
            pl.Series("family", family),
            np_known=pl.col("np_score").is_finite().fill_null(False),
            np_like=(pl.col("np_score").is_finite() & (pl.col("np_score") > 0)).fill_null(False),
        )
        .drop("smiles", "metric_key", "np_score")
    )
    audit.update(
        eligibility=inherited,
        eligible=len(owners),
        ambiguity_veto=int(owners["ambiguous"].sum()),
        copy_components=owners["group"].n_unique(),
        copy_scaffold_components=owners["component_key"].n_unique(),
        fingerprints=hashlib.sha256(bits.tobytes()).hexdigest(),
        skeletons=hashlib.sha256(skeleton.tobytes()).hexdigest(),
        family_digest=receipt.frame_digest(owners.select("mol_id", "family")),
    )
    check(audit["family_digest"] == FAMILY_SHA, "different component closure")
    payload = BytesIO()
    np.savez_compressed(
        payload,
        audit=json.dumps(audit),
        mol_id=owners["mol_id"].to_numpy(),
        family=family.astype(np.uint32),
        np_known=owners["np_known"].to_numpy(),
        np_like=owners["np_like"].to_numpy(),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with ROLES.open("xb") as out:
        out.write(payload.getbuffer())
    return audit


def cohort():
    owners, scans, _ = _signed_tables()
    with np.load(ROLES, allow_pickle=False) as values:
        audit = json.loads(str(values["audit"]))
        columns = {key: values[key] for key in ("mol_id", "family", "np_known", "np_like")}
        digest = hashlib.sha256(b"".join(x.tobytes() for x in columns.values())).hexdigest()
        check(digest == LABEL_SHA, "changed cohort labels")
        labels = pl.DataFrame(columns)
    check(labels["mol_id"].equals(owners["mol_id"]), "different eligible owners")
    columns = labels.select("mol_id", pl.col("family").cast(pl.Int64))
    check(receipt.frame_digest(columns) == audit["family_digest"] == FAMILY_SHA, "changed family mapping")
    owners = owners.drop("smiles", "metric_key").hstack(labels.drop("mol_id"))
    accepted = owners.filter(~pl.col("ambiguous")).drop("ambiguous")
    return accepted, scans.join(accepted.select("mol_id"), on="mol_id", how="semi"), audit


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        print(build())
    print(receipt.file_digest(ROLES), usage.process(), scope.report())
