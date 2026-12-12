"""Signed integration geometry on the original public physical address spaces.

The FIT population uses virtual routes. Only the ordered drawing axis and
directional adjacency enter the traversal. No measurement, answer, training
split or selection result can become a field in this extension.
"""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import charge_tree
from scripts.discovery import (
    fit_routes_bridge,
    fit_routes_two,
    observed_physical_products,
    path_archive,
    rel_issue,
    rel_issue_release,
    trajectory_site_fit,
    trajectory_site_transfer,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_archive as archive
from scripts.discovery import trajectory_site_transfer_build as build
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_charge_localization_20261212")
TARGET = ROOT / "tree"
PINS = {"fit": trajectory_site_transfer.PIN}
PINS.update({k: trajectory_site_fit.PINS[k] for k in ("receiver", "history", "prospective")})
BLOCK = 32768


def binding():
    return dict(
        schema="casmi.integration-tree.v1",
        drawings=PINS,
        producer=data.digest(__file__),
        inputs={m.__name__: data.digest(m.__file__) for m in (charge_tree, archive, build, path_archive)},
        allow_promotion=False,
        allow_evaluation=False,
    )


def release(pin, role):
    """Geometry only, with the same immutable chemistry order as each parent."""
    require(role in PINS, "unsupported integration role")
    proof = path_archive._receipt(TARGET, pin, binding())
    item = proof["files"][role]
    return path_archive.Column("tree", TARGET / role, item["sha"], "<u4", (item["bonds"],))


def native(role):
    doc = archive.inspect(role, trajectory_site_fit.PINS[role])
    index, words, _ = archive._columns(archive.ROOT / role, doc)
    return doc, index, words


def assignments():
    """Bind reuse to public drawing identity. Never return prices or owner data."""
    routes = path_archive._receipt(build.ROOT, PINS["fit"], build.binding())
    info, _ = fit_routes_two.manifest(routes["binding"]["paths"])
    first, spec = fit_routes_bridge._manifest(info["binding"]["bridge"])
    section, dtype, shape = spec["sid"]
    ids = path_archive.Column(section, fit_routes_bridge.ISSUE / "sid", first["files"]["sid"], dtype, shape)
    yield "fit", routes, ids.read()[0], build.columns(build.ROOT, routes)["index"]
    root = rel_issue.ROOT / "receiver"
    menu = json.loads(rel_issue._read(root / "menu.json", rel_issue_release.RECEIVER, 16384))
    raw = rel_issue._read(root / "sid", menu["files"]["sid"], 16 << 20)
    doc, index, _ = native("receiver")
    yield "receiver", doc, np.unique(np.frombuffer(raw, "<i4")), index
    del raw, menu
    offers, _ = observed_physical_products.menus()
    for role in archive.RAW:
        m = offers[role]
        sid = np.unique(np.r_[-1, m["full"].sid.ravel(), m["products"].sid.ravel()]).astype(np.int32)
        doc, index, _ = native(role)
        yield role, doc, sid, index


def intervals(role, doc, ordered):
    """Yield ordered source starts, counts and destinations, all in undirected bonds."""
    if role != "fit":
        native_words = native(role)[2].read()[0]
        yield native_words, ordered[:, 0], ordered[:, 1], ordered[:, 0]
        return
    cols = build.columns(build.ROOT, doc)
    base = 0
    for old, (n, size, _) in doc["reuse"].items():
        if not n:
            continue
        spans = cols["reuse_" + old].read()[0]
        require(len(spans) == n and int(spans[:, 1].sum()) == size, "invalid previous chemistry spans")
        counts = spans[:, 1]
        dest = base + np.cumsum(counts, dtype=np.int32) - counts
        live = counts > 0
        yield native(old)[2].read()[0], spans[live, 0], counts[live], dest[live]
        base += size
    rest = ordered[ordered[:, 0] >= base]
    require(base + int(rest[:, 1].sum()) == doc["bonds"], "missing FIT interval")
    yield cols["words"].read()[0], rest[:, 0] - base, rest[:, 1], rest[:, 0]


@njit(cache=True, nogil=True)
def _reuse(old, parent, source, order, rows, result):
    for i, new in enumerate(rows):
        a, n = parent[source[i], :2]
        b = order[new, 0]
        if n != order[new, 1] or n < 0 or not (0 <= a <= len(old) - n and 0 <= b <= len(result) - n):
            raise ValueError("wrong native chemical reuse span")
        for j in range(n):
            result[b + j] = old[a + j]


def _novel(prior, sid, index, result):
    new = np.ones(len(sid), bool)
    new[0] = False
    for lookup, rows, tree in prior:
        pending = np.flatnonzero(new)
        x = np.searchsorted(lookup, sid[pending])
        live = np.flatnonzero(x < len(lookup))
        kept = live[sid[pending[live]] == lookup[x[live]]]
        dest = pending[kept]
        new[dest] = False
        _reuse(tree, rows, x[kept], index, dest, result)
    return new


def project(role, doc, sid, index, prior, target):
    require(
        data.sha(sid) == doc["sid"]
        and len(sid) == doc["n"] == len(index)
        and sid[0] == -1
        and (np.diff(sid) > 0).all()
        and not index[0].any()
        and (index[:, 1] >= 0).all(),
        "wrong integration axis",
    )
    start = perf_counter()
    result = np.memmap(target, "<u4", "w+", shape=(doc["bonds"],))
    new = _novel(prior, sid, index, result)
    key = np.flatnonzero(index[:, 1] > 0)
    key = key[np.argsort(index[key, 0], kind="stable")]
    ordered = index[key, :2]
    require(
        ordered[0, 0] == 0
        and np.array_equal(ordered[1:, 0], ordered[:-1, 0] + ordered[:-1, 1])
        and int(ordered[-1].sum()) == len(result),
        "missing or overlapping targets",
    )
    jobs = deque()
    counts = np.zeros(3, np.int64)

    def reap():
        n, bad, high = jobs.popleft().result()
        counts[:2] += n, bad
        counts[2] = max(counts[2], high)

    limit = grant()
    pos = 0
    with ThreadPoolExecutor(max_workers=limit) as pool:
        for words, starts, sizes, dest in intervals(role, doc, ordered):
            stop = pos + len(dest)
            require(
                np.array_equal(dest, ordered[pos:stop, 0]) and np.array_equal(sizes, ordered[pos:stop, 1]),
                "wrong local intervals",
            )
            keep = np.flatnonzero(new[key[pos:stop]])
            for first in range(0, len(keep), BLOCK):
                take = keep[first : first + BLOCK]
                jobs.append(
                    pool.submit(charge_tree.project, words, starts[take], sizes[take], dest[take], result)
                )
                if len(jobs) >= limit + 1:
                    reap()
            pos = stop
            while jobs:
                reap()
    require(pos == len(key), "short integration input")
    result.flush()
    target.chmod(0o444)
    item = dict(
        sha=data.sha(result),
        bonds=len(result),
        novel=int(new.sum()),
        shared=int(doc["n"] - 1 - new.sum()),
        atoms=int(counts[0]),
        disconnected=int(counts[1]),
        longest=int(counts[2]),
        seconds=perf_counter() - start,
    )
    print(role, item, flush=True)
    return item, np.memmap(target, "<u4", "r", shape=(len(result),))


def publish(scope):
    require(not TARGET.exists() and not TARGET.is_symlink(), "existing integration geometry")
    proof = binding()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "tree"
        stage.mkdir()
        prior, items = [], {}
        for role, doc, sid, column in assignments():
            index = column.read()[0]
            items[role], tree = project(role, doc, sid, index, prior, stage / role)
            prior.append((sid, index, tree))
        require(tuple(items) == tuple(PINS) and binding() == proof, "changed integration release")
        doc = dict(binding=proof, files=items, process=usage.process(), scope=scope.report())
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        path.chmod(0o444)
        stage.rename(TARGET)
    print(data.digest(TARGET / "receipt.json"), doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
