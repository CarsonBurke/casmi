"""Confirm portable graph-to-event fidelity and coverage without reading answers."""

from __future__ import annotations

import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import ion_bridge
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_profile as profile
from scripts.discovery import ion_two_cut_raw as raw
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def sample(single, released):
    wide_ids = single.whole[:, 5] > 64
    wide = np.flatnonzero(wide_ids[single.index].any(1))
    extreme = np.argmax(np.diff(released.off)) // single.index.shape[1]
    uniform = np.linspace(0, len(single.index) - 1, 384, dtype=np.int32)
    owners = np.unique(np.r_[uniform, wide, extreme])
    selected = single.index[owners]
    ids = np.unique(np.r_[np.int32(0), selected.ravel()])
    index = np.searchsorted(ids, selected).astype(np.int32)
    cut_off, cuts = profile._gather(single.cut_off, ids)
    width = single.index.shape[1]
    slots = (owners[:, None] * width + np.arange(width)).ravel()
    hit_off, hits = profile._gather(single.hit_off, slots)
    subset = SimpleNamespace(
        sid=single.sid[ids],
        whole=single.whole[ids],
        index=index,
        values=single.values[owners],
        cut_off=cut_off,
        cuts=single.cuts[cuts],
        mask=single.mask[cuts],
        hit_off=hit_off,
        hits=single.hits[hits],
        role="receiver",
        menu=single.menu,
        sha256=single.sha256,
    )
    return subset, ids, slots, int(len(wide))


def collision_count(signature, live):
    """Count exact collisions per owner. Pair support is unordered and distinct."""
    pairs = repeated = 0
    cells = np.ascontiguousarray(signature).view(f"V{signature.shape[1]}").reshape(live.shape)
    for values, valid in zip(cells, live, strict=True):
        _, counts = np.unique(values[valid], return_counts=True)
        pairs += int((counts * (counts - 1) // 2).sum())
        repeated += int(counts[counts > 1].sum())
    return dict(pairs=pairs, repeated=repeated)


def summary(single, two):
    a = profile.signatures(single.hit_off, single.hits)
    b = profile.signatures(two.off, two.hits)
    live = single.index > 0
    q = np.diff(two.off)
    p = np.repeat(np.arange(len(q), dtype=np.int32), q)
    x = np.zeros((len(q), 2, 12), np.uint8)
    h = two.hits
    np.bitwise_or.at(x, (p, h[:, 1] >> 6, h[:, 0] // 8), np.uint8(1) << (h[:, 0] % 8))
    require(np.array_equal(x[:, 0] | x[:, 1], b), "bad bridge/ring partition")
    by_type = np.concatenate((a, x[:, 0], x[:, 1]), axis=1)
    return dict(
        k1=collision_count(a, live),
        k2=collision_count(b, live),
        union=collision_count(a | b, live),
        bridge_only_append=collision_count(np.c_[a, x[:, 0]], live),
        ring_only_append=collision_count(np.c_[a, x[:, 1]], live),
        both=collision_count(np.c_[a, b], live),
        each=collision_count(by_type, live),
    )


def run(scope):
    start = perf_counter()
    single = ion_bridge.load("receiver")
    release = k2.load("receiver", single)
    subset, ids, slots, wide = sample(single, release)
    opened = perf_counter()
    port = raw.build(subset, cached=False)
    measured = perf_counter()
    ring_off, rings = profile._gather(release.ring_off, ids)
    off, hits = profile._gather(release.off, slots)
    require(
        np.array_equal(port.ring_off, ring_off)
        and np.array_equal(port.ring, release.ring[rings])
        and np.array_equal(port.group, release.group[rings])
        and np.array_equal(port.exposure, release.exposure[ids])
        and np.array_equal(port.off, off)
        and np.array_equal(port.hits, release.hits[hits]),
        "portable K2 mismatch",
    )
    counts = summary(subset, port)
    print(
        json.dumps(
            dict(
                release=release.sha256,
                n=len(subset.index),
                wide=wide,
                drawings=len(ids) - 1,
                positions=int(np.sum(subset.index > 0)),
                owned=data.sha(slots),
                events=len(hits),
                rows=len(rings),
                hits=data.sha(port.hits),
                coverage=counts,
                open_s=opened - start,
                compute_s=measured - opened,
                verify_s=perf_counter() - measured,
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
