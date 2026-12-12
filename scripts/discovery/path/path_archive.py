"""One authenticated read of each physical K1/K2 input, with parallel SHA.

No decisions or training labels. Only the signed fit or receiver role may be
requested. Large columns may additionally be staged as *opaque bytes* while
hashing. The staged storage stays private until all column hashes, bindings,
read-only file identities, positional checks and incidence checks succeed.
No digest cache. This is a local training loader, not a serving dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    cleavage_base,
    ion_bridge,
    ion_bridge_issue,
    ion_two_cut,
    ion_two_cut_issue,
    path_reader_fit,
    rel_ions,
    rel_issue,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROLES = ("fit", "receiver")
CHUNK = 16 << 20


def _identity(s):
    require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and not s.st_mode & 0o222, "unsafe physical input")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class Column:
    section: str
    path: Path
    pin: str
    dtype: str
    shape: tuple[int, ...]

    @property
    def key(self):
        return self.section, self.path.name

    @property
    def size(self):
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize

    def read(self, stage=None):
        with self.path.open("rb", buffering=0) as f:
            original = _identity(os.fstat(f.fileno()))
            require(
                not self.path.is_symlink()
                and _identity(self.path.lstat()) == original
                and original[2] == self.size,
                "wrong file or physical extent",
            )
            scratch = stage(self) if stage is not None else None
            if scratch is None:
                sha = hashlib.file_digest(f, "sha256")
            else:
                sha = hashlib.sha256()
                buf = np.empty(min(CHUNK, self.size), np.uint8)
                for start in range(0, self.size, CHUNK):
                    block = buf[: self.size - start]
                    require(f.readinto(block) == block.size, "short physical column")
                    sha.update(block)
                    scratch.write(start, block)
            require(
                sha.hexdigest() == self.pin
                and _identity(os.fstat(f.fileno())) == _identity(self.path.lstat()) == original,
                "changed physical payload",
            )
            return np.memmap(f, self.dtype, "r", shape=self.shape), scratch, original


def _receipt(root, pin, expected):
    require(root.resolve() == root.absolute() and len(pin) == 64, "aliased or unsigned role")
    path = root / "receipt.json"
    _identity(path.lstat())
    doc = json.loads(rel_issue._read(path, pin, 16384))
    require(doc["binding"] == expected, "different physical recipe")
    return doc


def _columns(section, root, spec, digests):
    require(
        set(digests) == set(spec) and {p.name for p in root.iterdir()} == set(spec) | {"receipt.json"},
        "unexpected physical column set",
    )
    return [Column(section, root / name, digests[name], *desc) for name, desc in spec.items()]


def manifest(role):
    require(role in ROLES, "only TRAIN physical menus")
    proof = path_reader_fit.binding(role)
    s = rel_site_inputs.ROOT / role
    a = ion_bridge.ROOT / role
    b = ion_two_cut.ROOT / role
    sites = _receipt(s, proof["sites"], rel_site_inputs._header(role))
    one = _receipt(a, proof["bridges"], ion_bridge_issue._header(role))
    two = _receipt(b, proof["paths"], ion_two_cut_issue.binding(role))
    header = sites["binding"]
    n = sites["count"]
    shape = (header["owners"], header["depth"])
    slots = int(np.prod(shape))
    require(
        0 < n <= header["positions"] + 1
        and sites["distinct_ids"] == one["sid"] == two["sid"]
        and sites["index"] == two["index"]
        and header["menu"] == proof["menu"] == one["binding"]["menu"] == two["menu"]
        and two["binding"]["bridge"] == proof["bridges"]
        and one["binding"]["sites"] == proof["sites"]
        and one["binding"]["ions"] == proof["ions"],
        "crossed physical releases",
    )
    site_spec = {"index": ("<i4", shape), "unique": ("u1", (n, *rel_site_inputs.SHAPE))}
    first = ion_bridge_issue._layout(n, slots, one["stats"]["cuts"], one["stats"]["hits"])
    second = ion_two_cut_issue.layout(n, slots, two["stats"]["rows"], two["stats"]["hits"])
    cols = [
        *_columns("sites", s, site_spec, {k: sites[k] for k in site_spec}),
        *_columns("bridge", a, first, one["files"]),
        *_columns("paths", b, second, two["files"]),
    ]
    return proof, cols, sites, two


def _menu(role):
    if role == "fit":
        menu = rel_issue.load_fit()
        energies = cleavage_base._open(cleavage_base.ROOT, cleavage_base.pin(role), menu)
    else:
        menu = rel_issue.load_receiver()
        energies = cleavage_base.load(role)
    # Most FIT ids occur once. The generic high-cardinality hash table is
    # slower and larger than a single ordered int32 vector on this axis.
    ordered = np.sort(menu.sid, axis=None)
    sid = ordered[np.r_[True, ordered[1:] != ordered[:-1]]]
    sid.setflags(write=False)
    return menu, energies, sid


def _observations(role):
    return rel_ions.load_fit() if role == "fit" else rel_ions.load_receiver()


@dataclass(frozen=True, eq=False)
class Archive:
    bridge: ion_bridge.Inputs
    paths: ion_two_cut.Inputs
    sites: rel_site_inputs.Inputs
    offsets: cleavage_base.Energies
    proof: dict
    staged: dict


def _verify_axes(proof, site_doc, two_doc, sites, menu, energies, sid, ions):
    role = proof["role"]
    rel_reader_data.check(role, menu, ions, sites)
    require(
        site_doc["ordered_ids"] == data.sha(menu.sid)
        and len(sid) == len(sites.unique)
        and sid[0] == -1
        and not sites.unique[0].any()
        and np.count_nonzero(sites.index) == site_doc["binding"]["positions"]
        and data.sha(sid) == two_doc["sid"]
        and data.sha(ions.values) == two_doc["values"]
        and np.array_equal(sid[sites.index], menu.sid)
        and (ions.values[:, 0, 9] >= 1).all()
        and menu.sha256 == energies.menu == proof["menu"]
        and energies.sha256 == proof["offsets"]
        and np.array_equal(np.isfinite(energies.transfer), sites.index != 0),
        "wrong menu, energy, spectrum or atom order",
    )


def _verify_csr(one, two):
    require(
        one.cut_off[0] == one.cut_off[1] == one.hit_off[0] == 0
        and one.cut_off[-1] == len(one.cuts)
        and one.hit_off[-1] == len(one.hits)
        and not one.whole[0].any()
        and two.ring_off[0] == two.ring_off[1] == two.off[0] == 0
        and two.ring_off[-1] == len(two.ring)
        and two.off[-1] == len(two.hits)
        and not two.exposure[0].any(),
        "invalid K1 or K2 CSR extent",
    )


def load(role, *, stage=None, stats=None):
    """Return validated read-only arrays. No column or staging handle escapes on failure."""
    start = perf_counter()
    proof, columns, site_doc, two_doc = manifest(role)
    jobs = [(c.size, c.key, partial(c.read, stage)) for c in columns]
    slots = site_doc["binding"]["owners"]
    jobs += [
        (slots * 16_384, "menu", partial(_menu, role)),
        (slots * 96 * 16 * 4, "ions", partial(_observations, role)),
    ]
    timings = {}

    def work(item):
        _, key, fn = item
        t0 = perf_counter()
        result = fn()
        return key, result, (t0 - start, perf_counter() - t0)

    results = {}
    workers = min(grant(), 6)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, result, times in pool.map(work, sorted(jobs, key=lambda j: -j[0])):
            results[key] = result
            timings[key if isinstance(key, str) else ".".join(key)] = times
    fetched = perf_counter()
    arrays = {"bridge": {}, "paths": {}, "sites": {}}
    staged = {}
    for c in columns:
        array, pending, identity = results[c.key]
        require(
            c.path.resolve() == c.path.absolute() and _identity(c.path.lstat()) == identity,
            "replaced physical column",
        )
        arrays[c.section][c.path.name] = array
        if pending is not None:
            staged[c.key] = pending

    menu, energies, sid = results["menu"]
    ions = results["ions"]
    sites = rel_site_inputs.Inputs(**arrays["sites"], menu=proof["menu"], sha256=proof["sites"])
    _verify_axes(proof, site_doc, two_doc, sites, menu, energies, sid, ions)
    common = dict(role=role, menu=proof["menu"])
    first = ion_bridge.Inputs(
        index=sites.index, values=ions.values, sid=sid, sha256=proof["bridges"], **common, **arrays["bridge"]
    )
    second = ion_two_cut.Inputs(bridge=first.sha256, sha256=proof["paths"], **common, **arrays["paths"])
    _verify_csr(first, second)
    if stats is not None:
        stats.update(
            workers=workers,
            column_bytes=sum(c.size for c in columns),
            durations=timings,
            parallel_s=fetched - start,
            verified_s=perf_counter() - start,
        )
    return Archive(first, second, sites, energies, proof, staged)
