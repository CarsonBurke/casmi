"""Build mass-sorted missing-edge proposals independent of all recipient panels."""

import hashlib
import json

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import series_mobile_runtime as mobile
from scripts.discovery import series_site_index as prior

io, links = prior.io, prior.links
corpus = links.corpus
ROOT = links.ROOT


def inventory(production):
    e = links.read()
    previous = corpus.roster()
    if not production:
        return e, previous
    with np.load(checked(corpus.SOURCE, corpus.ADMITTED)) as f:
        sid = np.cumsum(f["gaps"], dtype=np.int64) - 1
        full = sid[np.unpackbits(f["natural"], count=len(sid)).astype(bool)].astype(np.int32)
    more = np.setdiff1d(full, previous, assume_unique=True)
    io.require(
        len(previous) + len(more) == len(full)
        and not np.any(np.isin(full, corpus.observed_search.exclusions("prospective"))),
        "public source discrepancy",
    )
    # Restore ordinary public data without encoding any panel in the emitted row set.
    add = np.concatenate([corpus.edges(ids, g) for ids, g in corpus.chunks(more)])
    pos = np.searchsorted(e["f4"], add["f4"]) + np.arange(len(add))
    data = np.empty(len(e) + len(add), e.dtype)
    keep = np.ones(len(data), bool)
    keep[pos] = False
    data[keep] = e
    data[pos] = add
    io.require(np.all(np.diff(data["f4"]) >= 0), "reordered physical inventory")
    return data, full


def graphs(sid):
    parts = [g for _, g in corpus.chunks(sid)]
    result = {}
    for i, k in enumerate(("ao", "atom", "bo", "bond", "kind")):
        if i in (0, 2):
            result[k] = np.r_[0, np.concatenate([np.diff(p[i]) for p in parts]).cumsum()].astype(np.int32)
        else:
            result[k] = np.concatenate([p[i] for p in parts])
    result["atom"] &= corpus.law.RING - 1
    return result


@njit(cache=True)
def masks(e, order, begin, common):
    used = np.zeros(len(begin) - 1, np.uint32)
    rep = np.full(len(common), -1, np.int32)
    for j in range(len(used)):
        for i in range(begin[j], begin[j + 1]):
            k = order[i]
            b = np.searchsorted(common, e[k]["f1"])
            if b < len(common) and common[b] == e[k]["f1"]:
                used[j] |= 1 << b
                if rep[b] < 0:
                    rep[b] = k
    return used, rep


def compile_index(e, sid):
    order = np.argsort(e["f0"], kind="stable").astype(np.int32)
    same = e["f0"][order]
    start = np.r_[0, np.flatnonzero(same[1:] != same[:-1]) + 1, len(e)].astype(np.int32)
    del same
    heads = order[start[:-1]]
    sub, freq = np.unique(e["f1"], return_counts=True)
    selected = np.sort(np.argsort(-freq, kind="stable")[:24])
    used, rep = masks(e, order, start, sub[selected])
    io.require(rep.min() >= 0, "missing transfer")
    del order
    mass = e["f2"][heads]
    rank = np.argsort(mass, kind="stable").astype(np.int32)
    data = dict(
        mass=mass[rank],
        rank=rank,
        degree=np.diff(start),
        heavy=e["f6"][heads],
        used=used,
        side_mass=e["f3"][rep],
        size=e["f7"][rep],
        prior=freq[selected].astype(float) ** 0.25,
        cut=e["f5"][heads],
        origin=np.searchsorted(sid, e["f4"][heads]).astype(np.int32),
    )
    print("heads", len(heads), "mass bins", int(np.count_nonzero(np.diff(data["mass"]))) + 1, flush=True)
    data.update(graphs(sid))
    graph = tuple(data[k] for k in ("ao", "atom", "bo", "bond", "kind"))
    parts = []
    for k in rep:
        i = np.searchsorted(sid, e["f4"][k])
        a = mobile.extract(*corpus.graphs._native(i, *graph), e["f5"][k], 1)
        io.require(corpus.digest(a) == int(e["f1"][k]), "wrong side")
        parts.append(a)
    data["ptr"] = np.r_[0, np.cumsum([len(a) for a in parts])]
    data["word"] = np.concatenate(parts).astype(np.int32)
    return data, heads, rep


def write(folder, items):
    folder.mkdir()
    columns = {}
    with (folder / "index.bin").open("xb") as f:
        for mode, x in items:
            for k, arr in x.items():
                io.require(k not in columns, "column collision")
                raw = np.ascontiguousarray(arr)
                block = pa.compress(raw, codec="zstd")
                columns[k] = dict(
                    mode=mode,
                    at=f.tell(),
                    bytes=len(block),
                    dtype=raw.dtype.str,
                    shape=list(raw.shape),
                    length=raw.nbytes,
                    sha=hashlib.sha256(block).hexdigest(),
                )
                f.write(block)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(dict(columns=columns), sort_keys=True))
    return io.digest(manifest)


def run(scope):
    e, sid = inventory(True)
    search, _, _ = compile_index(e, sid)
    index, checks = prior.build(e, sid)
    io.require(
        not checks["missing"] and checks["gap"] > checks["upper"], "recipient-dependent group selection"
    )
    folder = ROOT / "mobile"
    pin = write(folder, (("search", search), ("prior", index)))
    del e
    for mode, src in (("search", search), ("prior", index)):
        decoded = mobile.restore(folder, pin, mode)
        io.require(
            set(decoded) == set(src) and all(np.array_equal(src[k], decoded[k]) for k in src),
            "failed compression",
        )
    io.publish(
        ROOT / "mobile.json",
        scope,
        manifest=pin,
        bytes=(folder / "index.bin").stat().st_size,
        parents=len(sid),
        roster=io.sha(sid),
        source=corpus.ADMITTED,
        checks=checks,
        program=io.digest(__file__),
        runtime=io.digest(mobile.__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
