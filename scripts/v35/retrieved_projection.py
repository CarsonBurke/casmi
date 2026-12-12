"""Exact, sparse lookup on the uniform FoldA training grid.

The caller authenticates the retrieved training subset and its original
drawing strings. This join never replaces a missing drawing with a graph
having an equivalent metric key. No candidate identities enter a predictor.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts.v34.slate_physics import require
from scripts.v35 import provenance

FIELDS = ("ce", "adduct_id", "lib_id", "domain_id", "charge", "precursor_mz", "carrier_mass", "carrier_h")
STRUCTURES = Path("data/library_open_v2/structures.parquet")


def _immutable(x):
    a = np.ascontiguousarray(x)
    a.setflags(write=False)
    return a


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def _csr(off, n, length):
    return (
        isinstance(off, np.ndarray)
        and off.dtype == np.int64
        and off.shape == (n + 1,)
        and off[0] == 0
        and off[-1] == length
        and (off[1:] >= off[:-1]).all()
    )


def _packed(columns, n):
    """Compact packed inputs in scan order. Preserve signed zeros and CE NaN payloads."""
    require(
        columns is not None
        and set(columns) == {*FIELDS, "off", "mz", "w"}
        and all(isinstance(a, np.ndarray) and a.dtype.kind in "if" for a in columns.values())
        and columns["mz"].shape == columns["w"].shape == (len(columns["mz"]),)
        and all(columns[k].shape == (n,) for k in FIELDS[1:])
        and columns["ce"].ndim == 2
        and len(columns["ce"]) == n
        and _csr(columns["off"], n, len(columns["mz"])),
        "full acquisition bytes required",
    )


def _take(columns, idx):
    off = columns["off"]
    lengths = off[idx + 1] - off[idx]
    compact = np.r_[0, lengths.cumsum()]
    pos = np.arange(compact[-1]) + np.repeat(off[idx] - compact[:-1], lengths)
    return {k: columns[k][idx] for k in FIELDS} | dict(
        off=compact, mz=columns["mz"][pos], w=columns["w"][pos]
    )


def _require_same(a, b):
    for name, left in a.items():
        right = b[name]
        require(
            left.dtype == right.dtype and left.shape == right.shape and _sha(left) == _sha(right),
            f"acquisition mismatch in {name}",
        )


@dataclass(frozen=True)
class _Grid:
    epoch: str
    scans: np.ndarray
    packed: MappingProxyType
    drawing: MappingProxyType
    keys: np.ndarray
    raw: np.ndarray


def _index(epoch, scans, packed, drawings, start, candidate, raw):
    """Flatten (scan index, drawing index) on a bounded local integer axis."""
    n = len(scans)
    require(
        0 < n <= 27292
        and scans.dtype == np.int64
        and scans.shape == (n,)
        and (scans >= 0).all()
        and len(np.unique(scans)) == n
        and len(drawings) == n
        and len(set(drawings)) == n
        and all(isinstance(s, str) and s for s in drawings)
        and _csr(start, n, len(candidate))
        and (np.diff(start) >= 2).all()
        and raw.dtype == np.float32
        and raw.shape == candidate.shape == (len(candidate),)
        and candidate.dtype == np.int64
        and ((candidate >= 0) & (candidate < n)).all()
        and np.isfinite(raw).all(),
        "invalid fit grid",
    )
    order = np.argsort(scans)
    by_scan = np.argsort(order)
    key = np.repeat(by_scan, np.diff(start)) * n + candidate
    sort = np.argsort(key)
    key = key[sort]
    require((np.diff(key) > 0).all(), "duplicate fit key")
    _packed(packed, n)
    packed = _take(packed, order)
    return _Grid(
        epoch,
        _immutable(scans[order]),
        MappingProxyType({k: _immutable(a) for k, a in packed.items()}),
        MappingProxyType({s: i for i, s in enumerate(drawings)}),
        _immutable(key),
        _immutable(raw[sort]),
    )


def load_fit():
    """Read only the signed fit role. No held tensor or selected ion matrix is needed."""
    import polars as pl

    from casmi.eval.transfer import checked
    from scripts.v34 import nomination
    from scripts.v34 import slate_physics as tape
    from scripts.v35 import choices

    hist, parent, owners = choices._contract()
    d = choices._axes(hist, parent, owners)
    root = provenance.ROOT / "fit"
    meta = tape.receipt(root, provenance.FIT)
    require(
        meta["role"] == "fit"
        and meta["schema"] == provenance.SCHEMA
        and meta["parent"] == choices.FIT
        and meta["training"] == tape.TRAINING
        and meta["forward"] == tape.FORWARD
        and meta["graph_first"]
        and meta["allow_promotion"] is False
        and meta["axes"] == hist["arrays"]
        and meta["spectra"] == hist["spectra"]
        and tuple(meta["global_channels"]) == tape.GLOBAL
        and tape.GLOBAL[0] == "ll_fwd"
        and tuple(meta["obs_channels"]) == tape.OBS,
        "incorrect uniform fit source",
    )
    global_scores = tape._arrays(root, meta, ("global",))["global"]
    require(global_scores.shape == (139808, 4) and global_scores.dtype == np.float32, "bad global axis")
    # Original strings are pinned by the input manifest from ion_pairs.py.
    # Owner and graph rows occur in that file in the very same X, Y order.
    manifest = json.loads(
        checked(nomination.PAIR_PATH.with_suffix(".json"), nomination.judge.MANIFEST).read_bytes()
    )
    require(manifest["sha256"] == hist["pairs"], "wrong drawing manifest")
    source = manifest["input_hashes"]
    pairs = (
        pl.scan_parquet(checked(nomination.PAIR_PATH, hist["pairs"]))
        .filter(pl.col("fold").is_between(1, 4))
        .select("owner_x", "owner_y")
        .collect()
    )
    ids = np.ascontiguousarray(pairs.to_numpy()).ravel()
    require(_sha(ids) == owners, "changed drawing order")
    source_rows = pl.scan_parquet(checked(STRUCTURES, source[str(STRUCTURES)])).select("mol_id", "smiles")
    names = (
        pl.DataFrame({"mol_id": ids})
        .lazy()
        .join(source_rows, on="mol_id", how="left", maintain_order="left", validate="1:1")
        .select("smiles")
        .collect()["smiles"]
        .to_list()
    )
    scans = d["scans"]
    fields = {
        k: np.load(nomination.SPECTRA / f"{k}.npy", mmap_mode="r", allow_pickle=False)
        for k in (*FIELDS, "off", "mz", "w")
    }
    epoch = source[str(nomination.SPECTRA.parent / "epoch/manifest.json")]
    grid = _index(epoch, scans, _take(fields, scans), names, d["start"], d["candidate"], global_scores[:, 0])
    ordered = grid.packed
    actual = {k: _sha(ordered[k]) for k in FIELDS}
    actual.update(counts=_sha(np.diff(ordered["off"])), mz=_sha(ordered["mz"]), intensity=_sha(ordered["w"]))
    require(actual == meta["spectra"], "fit acquisitions changed")
    return grid


@dataclass(frozen=True)
class Projection:
    start: np.ndarray
    raw: np.ndarray
    supported: np.ndarray
    complete: np.ndarray
    counts: MappingProxyType

    def complete_raw(self):
        """Allow a whole-roster score comparison only with exhaustive support."""
        require(self.complete.all() and self.supported.all(), "incomplete FoldA projection")
        return self.raw


def _ties(start, raw, complete):
    # Measure only complete, competitive rows. Partial rows have no observed leader.
    width = np.diff(start)
    use = np.flatnonzero(complete & (width >= 2))
    offsets = np.r_[0, width[use].cumsum()]
    pos = np.arange(offsets[-1]) + np.repeat(start[use] - offsets[:-1], width[use])
    x = raw[pos]

    def count(score):
        if not len(score):
            return 0
        best = np.maximum.reduceat(score, offsets[:-1])
        ties = np.add.reduceat(score == np.repeat(best, width[use]), offsets[:-1])
        return int((ties > 1).sum())

    return dict(
        competitive=len(use),
        exact_top_ties=count(x),
        millinat_top_ties=count(np.rint(x.astype(np.float64) * 1000)),
    )


def project(grid, start, scan_ids, drawing, *, fold, epoch_sha, acquisitions, certified):
    """One acquisition per CSR row, each retrieved drawing in original order.

    The parent caller is responsible for certifying retrieval permission,
    unmodified drawing strings and their order on the original source shards.
    Supply compact acquisition arrays aligned to scan_ids using PackedSpectra
    field names. Unknown scans, drawings, and absent pairs remain distinct.
    """
    n = len(scan_ids)
    require(
        certified is True
        and type(fold) is int
        and fold == 1
        and isinstance(epoch_sha, str)
        and epoch_sha
        and epoch_sha == grid.epoch,
        "certified original epoch and source fold 1 required",
    )
    require(
        n > 0
        and scan_ids.shape == (n,)
        and scan_ids.dtype == np.int64
        and (scan_ids >= 0).all()
        and len(np.unique(scan_ids)) == n
        and _csr(start, n, len(drawing))
        and not isinstance(drawing, (str, bytes)),
        "invalid retrieved scan axis",
    )
    index = np.searchsorted(grid.scans, scan_ids)
    present = grid.scans[index.clip(max=len(grid.scans) - 1)] == scan_ids
    _packed(acquisitions, n)
    _require_same(_take(grid.packed, index[present]), _take(acquisitions, np.flatnonzero(present)))
    width = np.diff(start)
    known_scan = np.repeat(present, width)
    # One integer search per proposal, without expanding a scan × database product.
    code = np.fromiter((grid.drawing.get(s, -1) for s in drawing), dtype=np.int64, count=len(drawing))
    known = known_scan & (code >= 0)
    proposal = np.flatnonzero(known)
    key = np.repeat(index, width)[proposal] * len(grid.scans) + code[proposal]
    require(len(np.unique(key)) == len(key), "duplicate retrieved drawing on one scan")
    pos = np.searchsorted(grid.keys, key)
    match = grid.keys[pos.clip(max=len(grid.keys) - 1)] == key
    raw = np.full(len(code), np.nan, np.float32)
    raw[proposal[match]] = grid.raw[pos[match]]
    hit = np.isfinite(raw)
    filled = np.diff(np.r_[0, np.cumsum(hit, dtype=np.int64)][start])
    complete = (filled == width) & present
    counts = dict(
        scans=n,
        slots=len(code),
        empty=int((width == 0).sum()),
        missing_scans=int((~present).sum()),
        missing_scan_slots=int((~known_scan).sum()),
        missing_drawing_slots=int((known_scan & ~known).sum()),
        missing_pair_slots=int((~match).sum()),
        recovered=int(hit.sum()),
        complete=int(complete.sum()),
        partial=int(((filled > 0) & ~complete).sum()),
        **_ties(start, raw, complete),
    )
    return Projection(
        _immutable(start.copy()),
        _immutable(raw),
        _immutable(hit),
        _immutable(complete),
        MappingProxyType(counts),
    )
