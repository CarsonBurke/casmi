"""Materialise only K4 winners with the shared spelling cache and drawing overlay."""

import argparse
import json
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_context_build as pack
from scripts.discovery import observed_writer_records as records
from scripts.discovery import rival_mask_draw as draw
from scripts.discovery.refit_model_data import digest, require

ROOT = draw.ROOT
blind = draw.blind
PIN = "70030c0b4cc1fba8423b2548f43db39a7974b4b752400f3679ea0bffbfb3270e"
PROFILE = 16384
CHUNK = 98304


@njit(cache=True)
def check(graph, kept, off, raw):
    for i, j in enumerate(kept):
        a, b, c = draw.p.geometry.unpack(i, graph)
        if not np.array_equal(draw.p.law.local.code(a, b, c), raw[off[j] : off[j + 1]]):
            raise ValueError("spelling changed drawing")


def read(pin, tag="profile"):
    doc = json.loads(checked(ROOT / f"{tag}.json", pin).read_bytes())
    require(
        doc["draw"] == PIN
        and doc["program"] == digest(__file__)
        and doc["tag"] == tag
        and not doc["promotion"],
        "bad drawing pass",
    )
    return blind.io.load(ROOT / f"{tag}.npz", doc["payload"])


def encode(d, start, stop):
    t = perf_counter()
    texts, cols = records.read(d.raw, d.off, np.arange(start, stop), grant())
    materialized = perf_counter() - t
    valid = np.fromiter(map(bool, texts), bool, len(texts))
    a, b, isolated, split = pack.encode(
        *(cols[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
    )
    require(
        not split and not isolated and not cols["status"].any() and valid.sum() == len(cols["status"]),
        "unsupported graph",
    )
    graph = dict(
        atom_off=cols["atom_off"].astype(np.int32), bond_off=cols["bond_off"].astype(np.int32), atom=a, bond=b
    )
    check(tuple(graph.values()), np.flatnonzero(valid) + start, d.off, d.raw)
    heap = np.frombuffer("".join(texts).encode("ascii"), np.uint8)
    offsets = np.r_[0, np.fromiter(map(len, texts), np.int32, len(texts)).cumsum()]
    print(start, stop, valid.sum(), materialized, perf_counter() - t, usage.process(), flush=True)
    return dict(**graph, heap=heap, off=offsets)


def concatenate(chunks):
    def combine(k):
        xs = [x[k] for x in chunks]
        if k in ("atom", "bond", "heap"):
            return np.concatenate(xs)
        lengths = np.concatenate([np.diff(y) for y in xs])
        return np.r_[0, lengths.cumsum()].astype(xs[0].dtype)

    return {k: combine(k) for k in chunks[0]}


def run(scope, previous):
    d = draw.load(PIN)
    if previous:
        chunks = [vars(read(previous))]
        for i in range(PROFILE, len(d.keys), CHUNK):
            chunks.append(encode(d, i, min(i + CHUNK, len(d.keys))))
        result = concatenate(chunks)
        tag = "render"
    else:
        result = encode(d, 0, PROFILE)
        tag = "profile"
    payload = blind.io.save(ROOT / f"{tag}.npz", **result)
    blind.io.publish(
        ROOT / f"{tag}.json",
        scope,
        payload=payload,
        draw=PIN,
        previous=previous,
        tag=tag,
        program=digest(__file__),
        producer=digest(records.__file__),
        packing=digest(pack.__file__),
        n=len(result["off"]) - 1,
        drawings=len(result["atom_off"]) - 1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().profile)
