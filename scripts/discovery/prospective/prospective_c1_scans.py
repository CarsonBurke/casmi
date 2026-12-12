"""Veto the four acquisition sources globally and close transitive same-identity copies."""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.data.mirrors import PREC
from casmi.isoformer.library_copy import _root
from scripts.discovery import panel_spectra
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_contacts as contacts
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery.prospective_frame import require, sha

BASE = "2e484b9a972cab4c1a6080dd8deb151d53347c0f9220fe4773c9e246c9e00fac"
UNION = cover.OUT.with_name("discovery_prospective_c1_scans_20261212.npy")
EXTERNAL = cover.OUT.with_name("discovery_prospective_external_scans_20261212.npy")


@njit(cache=True)
def components(rows, label, pmz, mode, off, mz, it, bits):
    """All rows of an identity together, sorted by precursor. One physical graph for both vetoes."""
    parent = np.arange(len(rows), dtype=np.int64)
    checked = 0
    for i, r in enumerate(rows):
        for j in range(i - 1, -1, -1):
            s = rows[j]
            delta = pmz[r] - pmz[s]
            if label[r] != label[s] or delta > PREC:
                break
            a, b = off[r], off[r + 1]
            c, d = off[s], off[s + 1]
            checked += 1
            if contacts.linked(delta, mode[r] * mode[s], mz[a:b], it[a:b], mz[c:d], it[c:d]):
                p, q = _root(parent, i), _root(parent, j)
                parent[max(p, q)] = min(p, q)
    for i, r in enumerate(rows):
        bits[rows[_root(parent, i)]] |= bits[r]
    for i, r in enumerate(rows):
        bits[r] = bits[rows[_root(parent, i)]]
    return checked


@njit(cache=True)
def quarantine_missing(q_label, q_pmz, q_mode, q_off, q_mz, q_it, rows, label, pmz, mode, off, mz, it, bits):
    """Missing physical scans count too. Every one belongs to both vetoes."""
    ordered = label[rows]
    checked = 0
    for i, owner in enumerate(q_label):
        lo = np.searchsorted(ordered, owner)
        hi = np.searchsorted(ordered, owner, side="right")
        a, b = q_off[i], q_off[i + 1]
        for j in range(lo, hi):
            r = rows[j]
            if bits[r] == 3:
                continue
            c, d = off[r], off[r + 1]
            checked += 1
            if contacts.linked(
                abs(q_pmz[i] - pmz[r]), q_mode[i] * mode[r], q_mz[a:b], q_it[a:b], mz[c:d], it[c:d]
            ):
                bits[r] = 3
    return checked


def slim():
    require(sha(cover.META) == panel_spectra.LIBRARY_META, "wrong library")
    require(sha(custody.MIRRORS) == custody.PINS[custody.MIRRORS], "wrong mirror index")
    require(sha(cover.OUT) == BASE, "wrong owner veto")
    veto = np.load(cover.OUT, allow_pickle=False)
    aliases = cover.aliases(*cover.identities())
    root = np.load(custody.MIRRORS, mmap_mode="r")[: cover.PREFIX]
    require(len(root) == cover.PREFIX, "incomplete mirror index")
    meta = (
        pl.scan_parquet(cover.META)
        .select(
            "spec_id",
            "mol_id",
            "precursor_mz",
            mode=pl.col("mode").replace_strict({"positive": 1, "negative": -1}, default=0).cast(pl.Int8),
            deny=pl.col("lib").is_in(custody.NAMES),
        )
        .collect()
    )
    physical = meta["mol_id"].to_numpy()
    blocked = veto[physical]
    label = aliases[physical]
    pmz = meta["precursor_mz"].to_numpy().astype(np.float64)
    mode = meta["mode"].to_numpy()
    require(len(mode) == 2_579_713 and np.isfinite(pmz).all(), "changed spectrum axes")
    bits = meta["deny"].to_numpy().astype(np.uint8)
    bits[: cover.PREFIX] |= 2
    bits[blocked] = 3
    bits[: cover.PREFIX] |= np.isin(root, root[bits[: cover.PREFIX] == 3]).astype(np.uint8)
    source = issuer.roles()
    raw, _ = custody.frame(rehash=False)
    active = ~veto[source["owner"]]
    accepted = source["owner"][active]
    ids = raw[source["acquisition_index"][active]]
    absent = ~np.isin(ids, meta["spec_id"].to_numpy()[: cover.PREFIX])
    missing = ids[absent]
    owners = aliases[accepted[absent]]
    need_union = np.isin(label, np.union1d(label[~blocked & ((bits & 1) != 0)], owners))
    outside = np.bincount(label[(bits & 1) == 0], minlength=len(aliases)) > 0
    need_union &= outside[label]
    need_external = np.bincount(label[(bits & 2) == 0], minlength=len(aliases)) > 0
    need_external &= np.bincount(label[~blocked & ((bits & 2) != 0)], minlength=len(aliases)) > 0
    both = np.flatnonzero(~blocked & (need_union | need_external[label]))
    rows = both[np.lexsort((pmz[both], label[both]))]
    keep = np.isin(owners, label[rows])
    return veto, label, rows, bits, pmz, mode, missing[keep], owners[keep]


def process():
    require(not EXTERNAL.exists() and not UNION.exists(), "scan covers already published")
    veto, label, rows, bits, pmz, mode, missing, owners = slim()
    print("Profile", len(rows), len(missing), np.bincount(bits), usage.process(), flush=True)
    root = panel_spectra.LIBRARY
    arrays = (
        panel_spectra._array(root, "peak_off", "<i8"),
        panel_spectra._array(root, "mz", "<f8"),
        panel_spectra._array(root, "intensity", "<f4"),
    )
    if len(missing):
        raw = pl.from_arrow(issuer.acquire(missing))
        meta = pl.DataFrame(
            {
                "group": owners,
                "scan": pl.Series([None] * len(missing), dtype=pl.UInt32),
                "n_peaks": pl.Series([None] * len(missing), dtype=pl.UInt32),
            }
        )
        q = audit.query_peaks(meta, raw)
        checks = quarantine_missing(
            q.group, q.pmz, q.mode, q.off, q.mz, q.intensity, rows, label, pmz, mode, *arrays, bits
        )
        print("Missing", checks, np.bincount(bits), usage.process(), flush=True)
    checks = components(rows, label, pmz, mode, *arrays, bits)
    print("Closure", checks, np.bincount(bits), usage.process(), flush=True)
    del arrays
    require((bits[: cover.PREFIX] & 2).all() and not (bits == 1).any(), "mixed source veto")
    for path, flag in [(UNION, 1), (EXTERNAL, 2)]:
        mask = (bits & flag) != 0
        with path.open("xb") as stream:
            np.save(stream, mask, allow_pickle=False)
        print(path, sha(path), int(mask.sum()), len(mask), path.stat().st_size)
        cover.provenance(veto, mask)


if __name__ == "__main__":
    with usage.Scope() as scope:
        process()
    print(usage.process(), scope.report())
