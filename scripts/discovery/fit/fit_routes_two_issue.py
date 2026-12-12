"""Stream TRAIN-only K2 incidence. Use the same sparse virtual rows as K1."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes_bridge as first
from scripts.discovery import fit_routes_bridge_graph as geometry
from scripts.discovery import fit_routes_two as release
from scripts.discovery import fit_routes_two_match as engine
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import observed_two_channel_issue as events
from scripts.discovery import path_archive, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

DRAWINGS = 32768
STEP = 128


def prior_inputs(virtual):
    """Read physical K2 and its signed K1 coordinates only.

    The old model, its energies, the atom site table and old K1 events
    play no role in this assignment. Both menus share the immutable FIT
    owner and peak axes, which we verify before reusing any events.
    """
    proof, columns, _, doc = path_archive.manifest("fit")
    menu_root = rel_issue.ROOT / "fit"
    require(menu_root.resolve() == menu_root.absolute(), "aliased FIT support")
    menu = json.loads(rel_issue._read(menu_root / "menu.json", proof["menu"], 16384))
    owners = np.frombuffer(rel_issue._read(menu_root / "owners", menu["files"]["owners"], 1 << 20), "<u4")
    ids = np.frombuffer(rel_issue._read(menu_root / "sid", menu["files"]["sid"], 64 << 20), "<i4")
    sid = np.unique(ids)
    require(
        sid[0] == -1
        and np.array_equal(virtual.source.owners, owners)
        and data.sha(sid) == doc["sid"]
        and data.sha(virtual.source.values) == doc["values"],
        "prior FIT axes changed",
    )
    selected = [
        col
        for col in columns
        if col.section == "paths" or col.path.name in ("index", "whole", "cuts", "cut_off", "mask")
    ]
    arrays, _ = release._read(sorted(selected, key=lambda col: -col.size), None, min(4, grant()))
    require(
        data.sha(arrays["index"]) == doc["index"] and np.array_equal(sid[arrays["index"].ravel()], ids),
        "different prior membership",
    )
    paths = k2.Inputs(*(arrays.pop(k) for k in (*events.GEOMETRY, "off", "hits")))
    old = SimpleNamespace(sid=sid, values=virtual.source.values, **arrays)
    return SimpleNamespace(bridge=old, paths=paths, proof=proof)


class Stream:
    """Hash the exact contiguous payload as it is written, without a second disk pass."""

    def __init__(self, root, stack, names):
        self.files = {k: stack.enter_context((root / k).open("xb")) for k in names}
        self.digest = {k: hashlib.sha256() for k in names}
        self.last = {}
        for name in names:
            if name in ("off", "ring_off"):
                self.append(name, np.zeros(1, np.int32))
                self.last[name] = 0

    def append(self, name, value):
        require(value.flags.c_contiguous, "strided signed column")
        self.digest[name].update(value)
        value.tofile(self.files[name])

    def offsets(self, name, local):
        start = self.last[name]
        require(
            local.dtype == np.int32
            and local[0] == 0
            and int(local[-1]) + start < 2**31
            and np.all(local[1:] >= local[:-1]),
            "bad K2 CSR extent",
        )
        self.append(name, local[1:] + np.int32(start))
        self.last[name] += int(local[-1])

    def hashes(self):
        return {key: value.hexdigest() for key, value in self.digest.items()}


def draw(stage, v, prior, novel, stats):
    """Interleave compatible signed drawings and newly projected K2 coordinates."""
    begin = perf_counter()
    rows = engine.coordinates(v, prior, novel)
    k = np.diff(v.cut_off)

    def block(i):
        sel = slice(i, i + DRAWINGS)
        return engine.merge(rows[sel], k[sel], prior.paths, novel)

    with ExitStack() as stack:
        out = Stream(stage, stack, events.GEOMETRY)
        for inv in geometry.parallel(block, range(0, len(rows), DRAWINGS)):
            out.offsets("ring_off", inv.ring_off)
            for key in ("ring", "group", "exposure"):
                out.append(key, getattr(inv, key))
    count = out.last["ring_off"]
    stats.update(
        graph_s=perf_counter() - begin,
        novel_drawings=len(novel.sid),
        reused_drawings=len(rows) - len(novel.sid) - 1,
        ring_rows=count,
    )
    spec = release.ion_two_cut_issue.layout(len(rows), 0, count, 0)

    def read(key):
        dtype, shape = spec[key]
        return np.memmap(stage / key, dtype, "r", shape=shape)

    inv = k2.Inventory(*(read(k) for k in events.GEOMETRY))
    return inv, out.hashes()


def project(stage, v, inv, prior, reused, stats):
    """Hash and write by ascending virtual row, regardless of worker completion order."""
    begin = perf_counter()
    require(
        reused.shape == v.index.shape
        and reused.dtype == np.int32
        and np.array_equal(prior.bridge.values, v.source.values),
        "different primary measurement",
    )
    width = v.index.shape[1]
    n = len(v.index)

    def block(i):
        stop = min(i + STEP, n)
        result = engine.project(v, inv, reused, prior, i, stop)
        report = events._audit(
            v.index[i:stop],
            v.heavy[i:stop],
            *result,
            v.hit_off[i * width : stop * width + 1],
            v.hits,
        )
        return result, report

    modes = np.zeros(4, np.int64)
    labels = np.zeros(3, np.int64)
    support = np.zeros(4, np.int64)
    rails = live = largest = 0
    with ExitStack() as stack:
        out = Stream(stage, stack, ("off", "hits", "isotope"))
        for (off, hits, isotope), info in geometry.parallel(block, range(0, n, STEP)):
            modes += info[0]
            labels += info[1]
            support += info[2]
            rails += int(info[3])
            lengths = np.diff(off)
            live += int(np.count_nonzero(lengths))
            largest = max(largest, int(lengths.max()))
            out.offsets("off", off)
            out.append("hits", hits)
            out.append("isotope", isotope)
    total = out.last["off"]
    occupied = int(np.count_nonzero(v.index))
    require(total == modes.sum() == labels.sum() and support.sum() == occupied * 96, "K2 audit failed")
    stats.update(
        virtual=n,
        assignments=total,
        offers=occupied,
        supported=live,
        largest=largest,
        reused_offers=int(np.count_nonzero(reused >= 0)),
        rails=rails,
        modes=modes.tolist(),
        labels=labels.tolist(),
        k1_only=int(support[1]),
        k2_only=int(support[2]),
        shared_peaks=int(support[3]),
        incidence_s=perf_counter() - begin,
    )
    return out.hashes()


def finalize(stage, size, stats):
    spec = release.layout(**size)
    require({x.name for x in stage.iterdir()} == set(spec), "unexpected FIT K2 file")
    total = 0
    for k, (dt, shape) in spec.items():
        path = stage / k
        size = int(np.prod(shape)) * np.dtype(dt).itemsize
        require(path.stat().st_size == size, "invalid K2 column extent " + k)
        path.chmod(0o444)
        total += size
    stats.update(bytes=total)


def publish(pin, scope):
    root = release.ROOT
    require(
        not root.exists() and not root.is_symlink() and root.resolve() == root.absolute(),
        "FIT K2 projection already exists or aliased",
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    begin = perf_counter()
    v = first.load(pin)
    binding = release.binding(pin, v.menu)
    prior = prior_inputs(v)
    require(prior.proof == binding["prior"], "different signed source")
    novel = first.novel(pin, v)
    reused = first.reused(pin, v)
    stats = dict(load_s=perf_counter() - begin)
    print("verified", stats, len(v.sid), len(novel.sid), v.index.shape, flush=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        inv, hashes = draw(stage, v, prior, novel, stats)
        del novel
        print("coordinates", stats, flush=True)
        hashes.update(project(stage, v, inv, prior, reused, stats))
        size = dict(n=len(v.sid), positions=v.index.size, rows=len(inv.ring), marks=stats["assignments"])
        finalize(stage, size, stats)
        require(release.binding(pin, v.menu) == binding, "changed FIT K2 source")
        doc = dict(
            binding=binding,
            size=size,
            files=hashes,
            sid=data.sha(v.sid),
            index=data.sha(v.index),
            stats=stats,
            scope=scope.report(),
            usage=usage.process(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, sort_keys=True, allow_nan=False, indent=2))
        receipt.chmod(0o444)
        stage.rename(root)
    print("issued", data.digest(root / "receipt.json"), stats, usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", required=True)
    with usage.Scope() as scope:
        publish(parser.parse_args().bridge, scope)
    print(scope.report())
