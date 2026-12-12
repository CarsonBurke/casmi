"""Recover all four source columns from staged GPU memory and authenticate every blind view."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch
from numba import njit

from casmi import usage
from scripts.discovery import atom_sibling_verify as initial
from scripts.discovery import rival_three as store
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require


@njit(cache=True, nogil=True)
def split(ix, off, is_extra, words):
    x, y = np.empty_like(words), np.empty_like(words)
    p = q = 0
    for k in range(len(off) - 1):
        a = off[k] - off[0]
        b = off[k + 1] - off[0]
        if a == b:
            continue
        if is_extra[k + ix]:
            x[p : p + b - a] = words[a:b]
            p += b - a
        else:
            y[q : q + b - a] = words[a:b]
            q += b - a
    return x[:p], y[:q]


def check(scope):
    start = perf_counter()
    merged = store.bank.append(initial.base(), store.BANK)
    torch.cuda.empty_cache()
    ready = perf_counter()
    table = store.attach(merged, store.PIN)
    staged = perf_counter()
    (one, _, _), (k3, graph, total) = table.physical
    require(one.total is total and graph is table.table, "different native graph")
    print("staged", ready - start, staged - ready, usage.process(), flush=True)
    ext = store.read_receipt(store.ROOT / "receipt.json", store.PIN)
    orig = store.base._proof("fit", ext["base"])
    a = k3.active.cpu().numpy()
    extra = io.load(store.ROOT / "index.npz", ext["files"]["index"])
    is_extra = np.zeros_like(a)
    is_extra[extra.ids] = True
    n = orig["stats"]["drawings"]
    off = k3.offsets.cpu().numpy()
    old = store._base("offsets", orig, "<i4", n + 1).read()[0]
    active = store._base("active", orig, "?", n).read()[0]
    require(
        np.array_equal(np.diff(off)[extra.ids], np.diff(extra.offsets))
        and np.array_equal(np.diff(off)[:n][active], np.diff(old)[active])
        and not np.diff(off)[~a].any()
        and np.array_equal(a[:n] & ~is_extra[:n], active)
        and np.array_equal(a[n:], is_extra[n:])
        and a[extra.ids].all(),
        "bad lengths or activation",
    )

    def recover(k):
        words = getattr(k3, k).view(torch.int32)
        new, prior = hashlib.sha256(), hashlib.sha256()
        starts = np.searchsorted(off, np.arange(0, len(words), 4000000))
        starts = np.r_[starts, len(off) - 1]
        for i, j in zip(starts[:-1], starts[1:], strict=True):
            raw = words[off[i] : off[j]].cpu().numpy()
            x, y = split(i, off[i : j + 1], is_extra, raw)
            new.update(x)
            prior.update(y)
        require(
            new.hexdigest() == ext["files"][k] and prior.hexdigest() == orig["files"][k],
            "changed payload " + k,
        )
        return k

    with ThreadPoolExecutor(max_workers=2) as pool:
        print("recovered", list(pool.map(recover, ("mass", "path"))), flush=True)
    menus = store.bank.load(store.BANK)
    index = graph.index.cpu().numpy()
    count = 0
    for j in range(16):
        view = menus.view(j)
        ids = index[view.position[view.valid]]
        require((ids > 0).all() and a[ids].all(), "unsupported active slot")
        count += len(ids)
    require(count == 25342995, "different support")
    io.publish(
        store.ROOT / "verified.json",
        scope,
        pin=store.PIN,
        adapter=digest(store.__file__),
        code=digest(__file__),
        active=count,
        initial=ready - start,
        attach=staged - ready,
        check=perf_counter() - staged,
        peak=torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        check(scope)
