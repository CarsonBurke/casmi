"""Reuse physical ring coordinates across K1 menus without reading any peaks or answers.

This is a local build optimization. Deployment starts from the compressed
catalogue alone through ion_two_cut_raw.inventory(..., cached=False). The
same physical id gets identical coordinates on both paths. Never export
training menu membership to the model or candidate policy.
"""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np

from scripts.discovery import (
    ion_bridge,
    ion_two_cut_build,
    ion_two_cut_issue,
    ion_two_cut_raw,
    ion_two_cut_release,
    rel_issue,
    rel_issue_release,
)
from scripts.discovery import (
    ion_two_cut as k2,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PROJECTIONS = ("fit", "receiver")


def _axis(role):
    require(role in PROJECTIONS, "noncatalogue geometry cannot be reused")
    root = k2.ROOT / role
    menu = rel_issue.ROOT / role
    require(root.resolve() == root.absolute() and menu.resolve() == menu.absolute(), "aliased source path")
    manifest = getattr(ion_two_cut_release, role.upper())
    layout = getattr(rel_issue_release, role.upper())
    doc = json.loads(rel_issue._read(root / "receipt.json", manifest, 16384))
    require(
        doc["binding"] == ion_two_cut_issue.binding(role) and doc["menu"] == layout, "wrong geometry release"
    )
    markers = json.loads(rel_issue._read(menu / "menu.json", layout, 16384))
    require(markers["binding"]["role"] == role, "different menu source")
    raw = rel_issue._read(menu / "sid", markers["files"]["sid"], 64 << 20)
    sid = np.unique(np.frombuffer(raw, "<i4"))
    require(sid[0] == -1 and data.sha(sid) == doc["sid"], "wrong geometry addressing")
    return sid, doc


def _column(path, pin, dtype, shape):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and not path.stat().st_mode & 0o222,
        "unsafe graph coordinate",
    )
    with path.open("rb") as f:
        require(
            os.fstat(f.fileno()).st_size == np.prod(shape) * np.dtype(dtype).itemsize
            and hashlib.file_digest(f, "sha256").hexdigest() == pin,
            "changed graph coordinate",
        )
        return np.memmap(f, dtype, "r", shape=shape)


def _k1(role, doc, n):
    root = ion_bridge.ROOT / role
    require(root.resolve() == root.absolute(), "aliased bridge path")
    first = json.loads(rel_issue._read(root / "receipt.json", doc["binding"]["bridge"], 16384))
    require(first["sid"] == doc["sid"] and first["binding"]["role"] == role, "wrong bridge source")
    whole = _column(root / "whole", first["files"]["whole"], "u1", (n, 24))
    off = _column(root / "cut_off", first["files"]["cut_off"], "<i4", (n + 1,))
    return whole, off


def _coordinates(role, doc, n):
    root = k2.ROOT / role
    spec = ion_two_cut_issue.layout(n, 0, doc["stats"]["rows"], 0)
    return k2.Inventory(
        *(
            _column(root / name, doc["files"][name], *spec[name])
            for name in ("ring_off", "ring", "group", "exposure")
        )
    )


def _take(inv, index):
    first = inv.ring_off[index]
    length = inv.ring_off[index + 1] - first
    off = np.r_[np.int32(0), np.cumsum(length, dtype=np.int32)]
    sel = np.repeat(first - off[:-1], length) + np.arange(off[-1], dtype=np.int32)
    return off, inv.ring[sel], inv.group[sel], inv.exposure[index]


def _novel(single, slots, stats):
    keys = np.r_[np.int32(0), slots]
    lengths = np.diff(single.cut_off)[keys]
    subset = SimpleNamespace(
        sid=single.sid[keys],
        whole=single.whole[keys],
        cut_off=np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)],
        role="observed",
    )
    inv = ion_two_cut_raw.inventory(subset, cached=True, stats=stats)
    return inv.ring_off[1:], inv.ring, inv.group, inv.exposure[1:]


def inventory(single, *, stats=None):
    """Project all sites on the requested physical order, reusing overlapping coordinates."""
    sid = single.sid
    require(
        getattr(single, "role", "") != "historical"
        and sid.ndim == 1
        and len(sid) > 0
        and sid.dtype.kind == "i"
        and sid[0] == -1
        and sid[-1] < ion_two_cut_build.observed_sites.PHYSICAL
        and (sid[1:] > sid[:-1]).all()
        and single.whole.shape == (len(sid), 24)
        and single.whole.dtype == np.uint8
        and not single.whole[0].any()
        and np.all(single.whole[1:, 5] > 0)
        and single.cut_off.dtype == np.int32
        and single.cut_off.shape == (len(sid) + 1,)
        and single.cut_off[0] == single.cut_off[1] == 0
        and np.all(np.diff(single.cut_off) >= 0),
        "expected sorted physical K1 menu",
    )
    if stats is None:
        stats = {}
    blocks = []
    k = np.diff(single.cut_off)
    remain = np.arange(1, len(sid), dtype=np.int32)
    for role in PROJECTIONS:
        stats[role] = 0
        if not len(remain):
            break
        source, doc = _axis(role)
        row = np.searchsorted(source, sid[remain]).clip(max=len(source) - 1)
        shared = source[row] == sid[remain]
        if not shared.any():
            continue
        slots = remain[shared]
        selected = row[shared]
        whole, off = _k1(role, doc, len(source))
        require(
            np.array_equal(single.whole[slots], whole[selected])
            and np.array_equal(k[slots], off[selected + 1] - off[selected]),
            "different bridge coordinates",
        )
        del whole, off
        coordinates = _coordinates(role, doc, len(source))
        blocks.append((slots, _take(coordinates, selected)))
        del coordinates
        stats[role] = len(slots)
        remain = remain[~shared]
    stats["additional"] = len(remain)
    if len(remain):
        stats["source"] = {}
        blocks.append((remain, _novel(single, remain, stats["source"])))
    inv = ion_two_cut_build.assemble(len(sid), blocks)
    require(np.array_equal(inv.exposure[:, 0], k * (k - 1) // 2), "changed single-bridge geometry")
    stats["merged_ring_rows"] = len(inv.ring)
    return inv
