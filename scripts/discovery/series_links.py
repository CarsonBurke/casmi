"""Compress observed co-substitution paths to a sparse transition lexicon."""

import json

import numpy as np
from numba import njit

from casmi.eval.transfer import checked
from scripts.discovery import series_corpus as corpus

io = corpus.io
ROOT = corpus.ROOT
PIN = "8f792a26c38580665b61e79ff84e338767c7689f193adb3e2abe0fa6dac18b58"


def read():
    doc = json.loads(checked(ROOT / "edges.json", PIN).read_bytes())
    io.require(
        doc["program"] == io.digest(corpus.__file__) and doc["roster"] == io.sha(corpus.roster()),
        "foreign corpus",
    )
    e = np.memmap(checked(ROOT / "edges.bin", doc["payload"]), dtype=corpus.DTYPE, mode="r")
    io.require(len(e) == doc["edges"], "truncated roster")
    return e


@njit(cache=True)
def jump(e, index, start, end, key):
    while start < end:
        k = (start + end) // 2
        if e[index[k]]["f0"] < key:
            start = k + 1
        else:
            end = k
    return start


@njit(cache=True)
def witness(e, index, axis, i, hb):
    hc = e[i]["f1"]
    u = np.searchsorted(axis, hc)
    v = np.searchsorted(axis, hb)
    end = np.searchsorted(axis, hc, "right")
    stop = np.searchsorted(axis, hb, "right")
    while u < end and v < stop:
        j, k = index[u], index[v]
        x, y = e[j]["f0"], e[k]["f0"]
        if (
            x == y
            and x != e[i]["f0"]
            and e[i]["f4"] != e[j]["f4"]
            and e[i]["f4"] != e[k]["f4"]
            and e[j]["f4"] != e[k]["f4"]
        ):
            return [(j, k)]
        if x < y:
            u = jump(e, index, u + 1, end, y)
        elif y < x:
            v = jump(e, index, v + 1, stop, x)
        else:
            u += 1
            v += 1
    return [(np.int32(-1), np.int32(-1))]


def links(e):
    order = np.argsort(e["f0"], kind="stable").astype(np.int32)
    index = order[np.argsort(e["f1"][order], kind="stable")]
    return order, index, e["f1"][index]
