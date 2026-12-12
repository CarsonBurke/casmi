"""Authenticated count projections for both raw support policies per role.

Only inventory coordinates enter this calculation. A prior count column is
reused on a catalogue SID only after comparing every input row of the
retained-composition algorithm at that SID. The result contains no marker
of whether the physical drawing occurred on any earlier menu.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import path_counts
from scripts.discovery import (
    ion_two_cut,
    ion_two_cut_reuse,
    observed_physical_resolve,
    observed_two_channel_issue,
    observed_two_channel_release,
    path_counts_issue,
    path_counts_release,
)
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_observed_counts_20261212")
ROLES = observed_two_channel_issue.ROLES


def binding(role):
    require(role in ROLES, "unknown raw count role")
    return dict(
        schema="casmi.discovery.observed-path-counts.v1",
        role=role,
        bridge=observed_physical_resolve.PIN,
        two=observed_two_channel_release.PIN,
        fit=path_counts_release.FIT,
        receiver=path_counts_release.RECEIVER,
        publisher=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (ion_two_cut_reuse, observed_two_channel_issue, path_counts_issue, path_counts)
        },
        allow_promotion=False,
    )


def _physical(role):
    raw = observed_two_channel_issue
    pin = observed_two_channel_release.PIN
    doc = path_counts_issue._receipt(raw.ROOT, pin)
    require(doc["binding"] == raw.binding(), "changed raw inventory")
    record = doc["reports"][role]
    spec = raw._layout(**record["size"])
    pair = observed_physical_resolve.load(role)
    # The K1 virtual placements and channels can differ between policies,
    # but physical dictionary rows must be identical to both signed sources.
    names = ("sid", "whole", "cut_off", "cuts", "mask")
    for name in names:
        full = getattr(pair["full"], name)
        require(
            sha(full)
            == record["axes"]["full"]["physical"][name]
            == record["axes"]["products"]["physical"][name]
            and np.array_equal(full, getattr(pair["products"], name)),
            "different physical raw dictionaries",
        )
    one = SimpleNamespace(**{n: getattr(pair["full"], n) for n in names})
    two = ion_two_cut.Inventory(
        *(raw._open(raw.ROOT / role / name, *spec[name], record["files"][name]) for name in raw.GEOMETRY)
    )
    require(np.all(one.sid[1:] > one.sid[:-1]) and one.sid[0] == -1, "wrong catalogue order")
    return one, two


def _arrays(one, two):
    return (
        one.whole.view(np.uint64),
        one.cut_off,
        one.cuts.view(np.uint64),
        one.mask,
        two.ring_off,
        two.ring.view(np.uint64),
        two.group,
    )


@njit(cache=True)
def _take_match(slots, rows, src, target, counts, out, offset):
    a, b, c, mask, r, rings, group = src
    x, y, z, atom_sets, t, arcs, series = target
    limits, codes, integers = counts
    for index in range(len(slots)):
        slot, row = slots[index], rows[index]
        if a[row, 1] != x[slot, 1] or a[row, 2] != x[slot, 2]:
            raise ValueError("retained parent mismatch")
        if b[row + 1] - b[row] != y[slot + 1] - y[slot] or r[row + 1] - r[row] != t[slot + 1] - t[slot]:
            raise ValueError("retained span mismatch")
        for j in range(b[row + 1] - b[row]):
            i, k = b[row] + j, y[slot] + j
            if (
                c[i, 1] != z[k, 1]
                or c[i, 2] != z[k, 2]
                or mask[i, 0] != atom_sets[k, 0]
                or mask[i, 1] != atom_sets[k, 1]
            ):
                raise ValueError("changed oriented bridge")
        for j in range(r[row + 1] - r[row]):
            i, k = r[row] + j, t[slot] + j
            if rings[i, 1] != arcs[k, 1] or rings[i, 2] != arcs[k, 2] or group[i] != series[k]:
                raise ValueError("changed series prefix")
        first = limits[row]
        n = limits[row + 1] - first
        if n != offset[slot + 1] - offset[slot]:
            raise ValueError("wrong shared span")
        for i in range(n):
            out[offset[slot] + i] = integers[codes[first + i]]


class Projection:
    def __init__(self, role, one, two):
        self.role, self.one, self.two = role, one, two
        self.offsets, _ = path_counts._layout(one, two)
        self.values = np.empty(self.offsets[-1], np.uint16)
        self.unfilled = np.arange(1, len(one.sid), dtype=np.int32)
        self.reused = {}

    def reuse(self, label, sid, one, two, counts):
        rows = np.minimum(np.searchsorted(sid, self.one.sid[self.unfilled]), len(sid) - 1)
        keep = sid[rows] == self.one.sid[self.unfilled]
        slots = self.unfilled[keep]
        _take_match(
            slots,
            rows[keep],
            _arrays(one, two),
            _arrays(self.one, self.two),
            counts,
            self.values,
            self.offsets,
        )
        self.reused[label] = len(slots)
        self.unfilled = self.unfilled[~keep]

    def finish(self):
        u = self.unfilled
        self.reused["new"] = len(u)
        if len(u):
            ids = np.r_[np.int32(0), u]
            starts = self.one.cut_off[ids]
            lengths = self.one.cut_off[ids + 1] - starts
            off = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
            pos = np.repeat(starts - off[:-1], lengths) + np.arange(off[-1], dtype=np.int32)
            one = SimpleNamespace(
                whole=self.one.whole[ids], cut_off=off, cuts=self.one.cuts[pos], mask=self.one.mask[pos]
            )
            two = ion_two_cut.Inventory(*ion_two_cut_reuse._take(self.two, ids))
            counts = path_counts.build(one, two, workers=min(4, grant()))
            _take_match(
                u,
                np.arange(1, len(ids)),
                _arrays(one, two),
                _arrays(self.one, self.two),
                counts,
                self.values,
                self.offsets,
            )
        lookup = np.full(65536, -1, np.int16)
        values = np.ones(256, np.uint16)
        lookup[1] = 0
        codes = np.empty(len(self.values), np.uint8)
        n = path_counts._encode(self.values, lookup, values, 1, codes)
        self.values = None
        return path_counts.Counts(self.offsets, codes, values[:n])

    def write(self, stage, counts):
        checks = path_counts_issue.verify(self.one, self.two, counts)
        repeated, hist = path_counts_issue._summary(self.one.cut_off, *counts)
        freq = {str(k): int(v) for k, v in zip(counts.values, hist, strict=False)}
        require(all(v % int(k) == 0 for k, v in freq.items()), "nonintegral observed formula count")
        child = stage / self.role
        child.mkdir()
        columns = counts._asdict()
        for name, a in columns.items():
            a.tofile(child / name)
        doc = dict(
            binding=binding(self.role),
            physical=len(self.one.sid),
            products=len(counts.codes),
            primary=2 * len(self.one.cuts),
            repeated=repeated.tolist(),
            histogram=freq,
            verification=checks,
            reuse=self.reused,
            sid=sha(self.one.sid),
            files={k: sha(v) for k, v in columns.items()},
        )
        receipt = child / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2))
        for file in child.iterdir():
            file.chmod(0o444)
        print(
            self.role,
            digest(receipt),
            self.reused,
            "products",
            len(counts.codes),
            "levels",
            len(freq),
            checks,
            flush=True,
        )


def publish():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    start = perf_counter()
    projections = [Projection(role, *_physical(role)) for role in ROLES]
    print("raw", perf_counter() - start, usage.process(), flush=True)
    for role in ion_two_cut_reuse.PROJECTIONS:
        ids, doc = ion_two_cut_reuse._axis(role)
        one, two = path_counts_issue.physical(role)
        require(
            two.sha256 == getattr(ion_two_cut_reuse.ion_two_cut_release, role.upper())
            and doc["binding"]["bridge"] == one.sha256
            and len(ids) == len(one.whole),
            "crossed count axis",
        )
        counts = path_counts_issue.load(one, two)
        for p in projections:
            p.reuse(role, ids, one, two, counts)
        del one, two, counts
        print("reused", role, perf_counter() - start, usage.process(), flush=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        while projections:
            p = projections.pop(0)
            counts = p.finish()
            p.write(stage, counts)
            for other in projections:
                other.reuse(p.role, p.one.sid, p.one, p.two, counts)
        stage.rename(ROOT)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
