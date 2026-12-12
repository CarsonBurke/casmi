"""Measure signed K2 coverage, resource use and compactness without answers."""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import ion_bridge, ion_bridge_issue
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_build as build
from scripts.discovery import ion_two_cut_cache as cache
from scripts.discovery import ion_two_cut_match as match


def _gather(off, ids):
    start = off[ids].astype(np.int32)
    lengths = off[ids + 1] - start
    dest = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    indices = np.repeat(start - dest[:-1], lengths) + np.arange(dest[-1])
    return dest, indices


def sample(data, n):
    owners = np.linspace(0, len(data.index) - 1, n, dtype=np.int32)
    source = data.index[owners]
    ids = np.unique(np.r_[np.int32(0), source.ravel()])
    index = np.searchsorted(ids, source).astype(np.int32)
    cut_off, cuts = _gather(data.cut_off, ids)
    width = data.index.shape[1]
    pos = (owners[:, None] * width + np.arange(width)).ravel()
    hit_off, hits = _gather(data.hit_off, pos)
    return SimpleNamespace(
        sid=data.sid[ids],
        whole=data.whole[ids],
        index=index,
        values=data.values[owners],
        cut_off=cut_off,
        cuts=data.cuts[cuts],
        mask=data.mask[cuts],
        hit_off=hit_off,
        hits=data.hits[hits],
    )


def signatures(off, hits):
    size = len(off) - 1
    out = np.zeros((size, 12), np.uint8)
    idx = np.repeat(np.arange(size, dtype=np.int32), np.diff(off))
    p = hits[:, 0]
    np.bitwise_or.at(out, (idx, p // 8), np.uint8(1) << (p % 8))
    return out


def summarize(data, inv, off, hits):
    slots = data.index.ravel()
    live = slots > 0
    count = int(live.sum())
    modes = hits[:, 1] >> 5
    old = signatures(data.hit_off, data.hits)
    new = signatures(off, hits)
    signatures_gained = int((new & ~old).any(1).sum())
    change = np.empty(len(hits), bool)
    change[0] = True
    change[1:] = (hits[1:, 2:4] != hits[:-1, 2:4]).any(1) | (modes[1:] != modes[:-1])
    change[off[:-1][np.diff(off) > 0]] = True
    per_slot = np.diff(off)
    return dict(
        drawings=len(data.sid) - 1,
        live=count,
        ring_rows=len(inv.ring),
        ring_mean=len(inv.ring) / (len(data.sid) - 1),
        ring_max=int(np.diff(inv.ring_off).max()),
        by_type=inv.exposure[slots].sum(0).tolist(),
        fragments=float(inv.exposure[slots].sum() / count),
        max_fragment=int(inv.exposure.sum(1).max()),
        n_hits=len(hits),
        hits_per_offer=len(hits) / count,
        max_hits=int(per_slot.max()),
        affected=int((per_slot > 0).sum()),
        extra_peak=signatures_gained / count,
        modes=np.bincount(modes).tolist(),
        candidates_with_new_peak=signatures_gained,
        nonempty_directed_pairs=int(change.sum()),
        clipped=int((np.abs(hits[:, 4:].copy().view("<i2").astype(np.int32)) >= 32767).sum()),
        hit_bytes_estimate=int(len(hits) / count * 8 * 8848807),
        ring_bytes_estimate=int((len(inv.ring) / (len(data.sid) - 1) * 25 + 12) * 6079775),
    )


def main(scope):
    start = perf_counter()
    single = sample(ion_bridge.load("fit"), 384)
    stats = dict(load_s=perf_counter() - start)
    k2.ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=k2.ROOT) as tmp:
        from pathlib import Path

        prefix = cache.stage(Path(tmp), single, stats)
        print("gather", stats, flush=True)
        a = perf_counter()
        ring = build.assemble(len(single.sid), list(build.parts(single, prefix)))
        b = perf_counter()
    table = ion_bridge_issue.match.carriers()
    off, hits = match.block(single.index, single.values, single, ring, table)
    c = perf_counter()
    print("graph", b - a, "match", c - b, len(hits), flush=True)
    stats.update(
        summarize(single, ring, off, hits),
        graph_s=b - a,
        match_s=c - b,
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
