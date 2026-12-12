"""Assemble only nominated pairs and merge independent cuts by exact product certificate."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion
from scripts.discovery import series_issue as issue

links = issue.links
io, corpus, ROOT = links.io, links.corpus, links.ROOT
PIN = "94c2931f853c3f0b5953a7ebfcb34fadcd3a954030f9bdcf14b3b1aa7afc59d1"
ARMS = ("global", "exchange")


def offers():
    doc = json.loads(checked(ROOT / "offers.json", PIN).read_bytes())
    io.require(
        doc["corpus"] == links.PIN
        and doc["program"] == io.digest(issue.__file__)
        and doc["links"] == io.digest(links.__file__),
        "foreign issue",
    )
    return io.load(ROOT / "offers.npz", doc["payload"]), doc


@njit(cache=True)
def extract(labels, ends, bonds, cut, side):
    n = len(labels)
    nodes = np.arange(n)
    if cut < 0:
        if side == 1:
            return np.array([0], np.int64)
        r = -1 - cut
        labels[r] -= corpus.H
        word, _ = corpus.piece(labels, ends, bonds, nodes, r)
        labels[r] += corpus.H
        return word
    off, nbr, idx = corpus.csr_of(n, ends, np.arange(len(ends)))
    j = cut // 2
    r = ends[j, (cut & 1) ^ side]
    k = corpus._component(r, off, nbr, idx, j, j, np.zeros(n, np.bool_), nodes)
    return corpus.piece(labels, ends, bonds, nodes[:k], r)[0]


@njit(cache=True, nogil=True)
def retrieve(keys, e, offset, graph):
    words = []
    ptr = np.zeros(len(keys) + 1, np.int64)
    for i in range(len(offset) - 1):
        z, a, b = corpus.graphs._native(i, *graph)
        if np.any((z & 255) == 1):
            raise ValueError("explicit hydrogen")
        for k in range(offset[i], offset[i + 1]):
            j = keys[k] // 2
            side = keys[k] & 1
            word = extract(z, a, b, e[j]["f5"], side)
            if not len(word) or corpus.digest(word) != (e[j]["f1"] if side else e[j]["f0"]):
                raise ValueError("different half")
            words.append(word)
            ptr[k + 1] = ptr[k] + len(word)
    raw = np.empty(ptr[-1], np.int32)
    for k in range(len(words)):
        raw[ptr[k] : ptr[k + 1]] = words[k]
    return np.diff(ptr), raw


def pieces(keys, e, pool):
    sid, start = np.unique(e["f4"][keys // 2], return_index=True)
    start = np.r_[start, len(keys)]
    io.require(np.all(np.diff(start) > 0), "nonmonotone source")
    queue = deque()
    parts = []
    at = 0
    for ids, graph in corpus.chunks(sid):
        end = at + len(ids)
        part = keys[start[at] : start[end]]
        queue.append(pool.submit(retrieve, part, e, start[at : end + 1] - start[at], graph))
        at = end
        if len(queue) >= 2 * grant():
            parts.append(queue.popleft().result())
    parts.extend(f.result() for f in queue)
    return np.r_[0, np.concatenate([p[0] for p in parts]).cumsum()], np.concatenate([p[1] for p in parts])


@njit(cache=True)
def combine(a, b):
    z, e, o, root = completion.graph(a)
    if b[0] == 0:
        z[root] += corpus.H
        return corpus.law.code(z, e, o)
    y, h, t, r = completion.graph(b)
    bond = np.array([[root, r + len(z)]], np.int64)
    return corpus.law.code(
        np.concatenate((z, y)),
        np.concatenate((e, h + len(z), bond)),
        np.concatenate((o, t, np.ones(1, np.int64))),
    )


@njit(cache=True, nogil=True)
def materialize(keys, ptr, raw):
    digest = np.empty(len(keys), np.uint64)
    offset = np.zeros(len(keys) + 1, np.int32)
    words = []
    for i in range(len(keys)):
        a, b = keys[i, 0], keys[i, 1]
        word = combine(raw[ptr[a] : ptr[a + 1]], raw[ptr[b] : ptr[b + 1]])
        if not len(word):
            raise ValueError("refused product")
        digest[i] = corpus.digest(word)
        offset[i + 1] = offset[i] + len(word)
        words.append(word)
    codes = np.empty(offset[-1], np.int32)
    for i in range(len(words)):
        codes[offset[i] : offset[i + 1]] = words[i]
    return digest, np.diff(offset), codes


@njit(cache=True)
def collapse(off, raw, order, rep):
    p = np.zeros(len(order) + 1, np.int64)
    for k, i in enumerate(order):
        p[k + 1] = p[k] + off[i + 1] - off[i]
    result = np.empty(p[-1], np.int32)
    for k, i in enumerate(order):
        result[p[k] : p[k + 1]] = raw[off[i] : off[i + 1]]
    for i, k in enumerate(rep):
        if order[k] != i and not np.array_equal(raw[off[i] : off[i + 1]], result[p[k] : p[k + 1]]):
            raise ValueError("collision")
    return p, result


def run(scope):
    offers_bank, doc = offers()
    e = links.read()
    pair = np.stack([getattr(offers_bank, k) for k in ARMS])
    live = pair[..., 0] >= 0
    x = pair[live]
    code = x[:, 0].astype(np.int64) * len(e) + x[:, 1]
    uniq, bk = np.unique(code, return_inverse=True)
    keys, index = np.unique(
        np.column_stack((2 * (uniq // len(e)), 2 * (uniq % len(e)) + 1)), return_inverse=True
    )
    print("pairs, pieces", len(uniq), len(keys), flush=True)
    with ThreadPoolExecutor(grant()) as pool:
        halves = pieces(keys, e, pool)
        print("retained bytes", halves[1].nbytes, flush=True)
        outcomes = list(
            pool.map(
                lambda q: materialize(q, *halves),
                np.array_split(index.reshape(-1, 2), max(1, len(uniq) // 1024)),
            )
        )
    h, lens, words = (np.concatenate(z) for z in zip(*outcomes, strict=True))
    del outcomes, halves
    ids, first, back = np.unique(h, return_index=True, return_inverse=True)
    off, raw = collapse(np.r_[0, lens.cumsum()], words, first, back.ravel())
    idx = np.full(live.shape, -1, np.int32)
    idx[live] = back.ravel()[bk.ravel()]
    print("distinct", len(ids), flush=True)
    payload = io.save(ROOT / "products.npz", off=off, raw=raw, idx=idx, digest=ids)
    io.publish(
        ROOT / "products.json",
        scope,
        arms=list(ARMS),
        offers=PIN,
        axes=doc["axes"],
        program=io.digest(__file__),
        payload=payload,
        distinct=len(ids),
        handles=len(uniq),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
