"""TRAIN-only signed sample validating exact sparse reuse and isotope handling."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes_two_match as engine
from scripts.discovery import ion_two_cut_reuse as reuse
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import require, sha


def recipes(archive, n):
    # Uniform sample on the unlabelled FIT axis. Carrier grouping and both
    # assignments use observed tuples unchanged. Omit half the exact shared
    # placements deliberately to exercise the cache-miss path.
    old = archive.bridge
    take = np.linspace(0, len(old.index) - 1, n, dtype=np.int32)
    raw = replace(old, index=old.index[take], values=old.values[take])
    owner, position, index, values, profile, heavy, _, _ = channel._profile(raw)
    owner = take[owner]
    v = channel.Conditional(
        old,
        owner,
        position,
        index,
        values,
        profile,
        heavy,
        np.empty(0, np.uint8),
        np.empty(0, np.int32),
        np.empty((0, 8), np.uint8),
    )
    known = position >= 0
    known &= (position & 1) == 0
    known &= (~heavy.any(1) & np.all(values == old.values[owner], (1, 2)))[:, None]
    prior = np.where(known, owner[:, None] * old.index.shape[1] + position % old.index.shape[1], -1)
    return v, prior


def geometry(archive, index):
    old = archive.bridge
    slots = np.unique(index)
    if slots[0] == 0:
        slots = slots[1:]
    cols = engine._gather(slots, old.cut_off, old.cuts, old.mask)
    idx = np.r_[np.int32(0), slots]
    one = SimpleNamespace(sid=old.sid[idx], whole=old.whole[idx], cut_off=cols[0], cuts=cols[1], mask=cols[2])
    fresh = SimpleNamespace(
        sid=old.sid[:0],
        ring_off=np.zeros(1, np.int32),
        ring=archive.paths.ring[:0],
        group=archive.paths.group[:0],
        exposure=archive.paths.exposure[:0],
    )
    rows = engine.coordinates(one, archive, fresh)
    combined = engine.merge(rows, np.diff(one.cut_off), archive.paths, fresh)
    require(np.array_equal(idx, rows), "geometry address disagreement")
    check = reuse._take(archive.paths, idx)
    for field, expected in zip(("ring_off", "ring", "group", "exposure"), check, strict=True):
        require(np.array_equal(getattr(combined, field), expected), "geometry coordinates changed")
    return len(slots), len(combined.ring)


def run(n=640, step=80):
    stats = {}
    archive = path_archive.load("fit", stats=stats)
    print("load", stats, flush=True)
    before = perf_counter()
    v, reused = recipes(archive, n)
    prepared = perf_counter()
    unique, rings = geometry(archive, v.index)
    checked = perf_counter()
    full = engine.second._events(v, archive.paths, v.index)
    verified = perf_counter()
    live = int(np.count_nonzero(v.index))
    print("profiles", len(v.owner), "live", live, "direct_s", verified - checked, flush=True)

    def block(start):
        stop = min(start + step, len(v.owner))
        off, hits, labels = engine.project(v, archive.paths, reused, archive, start, stop)
        width = v.index.shape[1]
        span = full[0][start * width : stop * width + 1]
        q = slice(span[0], span[-1])
        require(
            np.array_equal(span - span[0], off)
            and np.array_equal(full[1][q], hits)
            and np.array_equal(full[2][q], labels),
            "distinct sparse K2 projection",
        )
        return len(hits)

    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        total = sum(pool.map(block, range(0, len(v.owner), step)))
        cold = perf_counter()
        repeated = sum(pool.map(block, range(0, len(v.owner), step)))
    end = perf_counter()
    require(total == repeated == len(full[1]), "incomplete sample coverage")
    print(
        json.dumps(
            dict(
                prep_s=prepared - before,
                geometry_s=checked - prepared,
                oracle_s=verified - checked,
                cold_s=cold - verified,
                warm_s=end - cold,
                owners=n,
                virtual=len(v.index),
                unique=unique,
                rings=rings,
                live=live,
                known=int((reused >= 0).sum()),
                heavy=int(v.heavy.any(1).sum()),
                events=total,
                supported=int(np.count_nonzero(np.diff(full[0]))),
                labels=int(np.count_nonzero(full[2])),
                hashes=[sha(x) for x in full],
                process=usage.process(),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(scope.report())
