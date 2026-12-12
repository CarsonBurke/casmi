"""Pack authenticated graph columns by unique drawing, never by measurement or label."""

import argparse
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import observed_sites as native
from scripts.discovery import observed_writer_control as graph
from scripts.discovery.refit_model_data import require

SIZES = (16, 7, 16, 32, 2, 4, 10, 5, 7)
SHIFT = (0, 4, 7, 11, 16, 17, 19, 23, 26)


@njit(cache=True, nogil=True)
def encode(ao, a, bo, b, f):
    out = np.empty(len(a), np.int32)
    edges = np.empty(len(b), np.int32)
    degree = np.zeros(128, np.int32)
    roots = np.empty(128, np.int32)
    isolated = split = 0
    for i in range(len(ao) - 1):
        n = ao[i + 1] - ao[i]
        if n < 1 or n > 128 or bo[i + 1] - bo[i] > 2 * n:
            raise ValueError("unsupported graph size")
        components = n
        for j in range(n):
            roots[j] = j
            degree[j] = 0
        for j in range(bo[i], bo[i + 1]):
            u, v = np.int64(b[j, 0]), np.int64(b[j, 1])
            if (
                u >= n
                or v >= n
                or u == v
                or not 1 <= f[j, 0] <= 4
                or not 0 <= f[j, 1] <= 1
                or not 0 <= f[j, 2] <= 1
            ):
                raise ValueError("invalid edge")
            edges[j] = u + (v << 8) + ((f[j, 0] + 4 * f[j, 1] + 8 * f[j, 2]) << 16)
            degree[u] += 1
            degree[v] += 1
            while roots[u] != u:
                u = roots[u]
            while roots[v] != v:
                v = roots[v]
            if u != v:
                roots[u] = v
                components -= 1
        split += components > 1
        for j in range(n):
            p = ao[i] + j
            if min(6, degree[j]) != a[p, 1]:
                raise ValueError("degree mismatch")
            isolated += degree[j] == 0
            word = 0
            for k in range(9):
                x = np.int32(a[p, k]) + (16 if k == 3 else 0)
                if x < 0 or x >= SIZES[k]:
                    raise ValueError("atom code overflow")
                word += x << SHIFT[k]
            out[p] = word
    return out, edges, isolated, split


def w1_rows():
    from casmi.structure.featurise import _rows
    from casmi.structure.graph import graph_cache
    from scripts.discovery import retrieval_v13

    names = retrieval_v13.axes()[2]
    cache = graph_cache()
    rows = _rows(names, cache.found(names))
    print("W1", len(rows), "absent", np.count_nonzero(rows < 0), flush=True)
    return cache, rows


def profile():
    start = perf_counter()
    cache, rows = w1_rows()
    print(
        "W1 missing graphs",
        np.count_nonzero(cache.columns()["status"][rows[rows >= 0]]),
        "time",
        perf_counter() - start,
        flush=True,
    )
    from scripts.discovery import route_training

    sid = route_training.extras(menus.MENU, ("sid",))["sid"]
    request = np.unique(sid[sid >= 0])[:131072]
    t = perf_counter()
    for _, block in native.ordered(graph.mount.CATALOGUE / "graph", request, graph.GRAPH):
        encode(*(block[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat")))
    print("stage", t - start, "encode", perf_counter() - t, flush=True)


import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.discovery import observed_writer_drawings as drawings
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_atom_context_20261212")


class Output:
    def __init__(self, pool, menu, pin):
        self.menu = menu
        self.pin = pin
        self.root = Path(pool.enter_context(TemporaryDirectory(dir=ROOT)))
        self.payload = {}
        self.counts = {}
        for key in ("atom", "bond", "atom_off", "bond_off", "index"):
            self.payload[key] = (pool.enter_context((self.root / key).open("wb")), hashlib.sha256())
            self.counts[key] = 0
        for key in ("atom_off", "bond_off"):
            self.write(key, np.zeros(2, np.int32))
        self.isolated = self.split = 0
        self.sid = np.unique(menu.sid[menu.valid])
        self.cursor = 0
        self.sizes = np.zeros(len(self.sid) + 1, np.uint8)
        self.index = np.where(menu.valid, np.searchsorted(self.sid, menu.sid) + 1, 0).astype(np.int32)
        require(np.array_equal(np.r_[-1, self.sid][self.index], menu.sid), "missing drawing")
        self.write("index", self.index.ravel())

    def write(self, key, value):
        f, h = self.payload[key]
        block = np.asarray(value, np.int32)
        f.write(block)
        h.update(block)
        self.counts[key] += len(block)

    def append(self, cols):
        if not len(cols["status"]):
            return
        require(not cols["status"].any(), "invalid drawing")
        a, b, isolated, split = encode(
            *(cols[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
        )
        self.isolated += isolated
        self.split += split
        for key, words in (("atom", a), ("bond", b)):
            self.write(key + "_off", cols[key + "_off"][1:] + self.counts[key])
            self.write(key, words)
        lo = self.cursor + 1
        self.cursor += len(cols["status"])
        self.sizes[lo : self.cursor + 1] = np.diff(cols["atom_off"])

    def close(self):
        require(self.cursor == len(self.sid), "incomplete graphs")
        for k, (f, h) in self.payload.items():
            f.close()
            (self.root / k).chmod(0o400)
        doc = dict(
            schema=1,
            source=self.pin,
            menu=self.menu.identity(),
            shape=self.menu.sid.shape,
            builder=digest(__file__),
            widths=SIZES,
            shifts=SHIFT,
            counts=self.counts,
            isolated=self.isolated,
            disconnected=self.split,
            slots=np.bincount(self.sizes[self.index].ravel()).tolist(),
            unique=sha(self.sid),
            files={k: h.hexdigest() for k, (_, h) in self.payload.items()},
        )
        path = self.root / "receipt.json"
        path.write_text(json.dumps(doc, indent=2))
        path.chmod(0o400)
        pin = digest(path)
        dest = ROOT / self.menu.role
        require(not dest.exists(), "archive exists")
        self.root.rename(dest)
        print(self.menu.role, pin, self.counts, self.isolated, self.split, flush=True)


def catalogue():
    from scripts.discovery import fit_routes_menu

    # Only the raw released menu, never the answer tape.
    fit = fit_routes_menu.load(menus.MENU)
    fit = menus.Menu(
        "fit", fit.owners, fit.sid, fit.groups, fit.valid, fit.scores.astype(np.float32), fit.native
    )
    start = perf_counter()
    with ExitStack() as stack:
        outputs = [Output(stack, m, graph.GRAPH) for m in (fit, *menus.products().values())]
        request = np.unique(np.concatenate([o.sid for o in outputs]))
        print("axis", len(request), perf_counter() - start, flush=True)
        for s, cols in native.ordered(graph.mount.CATALOGUE / "graph", request, graph.GRAPH):
            ids = request[s]
            for o in outputs:
                end = np.searchsorted(o.sid, ids[-1], side="right")
                if end > o.cursor:
                    rows = np.searchsorted(ids, o.sid[o.cursor : end])
                    require(np.array_equal(ids[rows], o.sid[o.cursor : end]), "bad merge")
                    o.append(cols if len(rows) == len(ids) else drawings.gather(cols, rows))
        for o in outputs:
            o.close()
    print("staged", perf_counter() - start)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("profile", "catalogue"))
    with usage.Scope() as scope:
        globals()[parser.parse_args().stage]()
    print(usage.process(), scope.report())
