"""Stream K2 cache entries in source order without staging any mask table.

The compact native graph projection (six atom bytes and five bond bytes)
stays resident for the sparse gather. Only the O(bonds) ring coordinates
survive it. Their concatenation restores the K1 drawing order.
"""

from __future__ import annotations

import argparse
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import (
    ion_bridge,
    ion_bridge_source,
    observed_sites,
    rel_sites,
)
from scripts.discovery import ion_two_cut_build as build
from scripts.discovery import ion_two_cut_cache as source
from scripts.discovery import ion_two_cut_graph as graph
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

WINDOW = 4096


def binding():
    return dict(
        producer=data.digest(__file__),
        tile=build.PIN,
        reader=data.digest(observed_sites.__file__),
        store=mol_cache().root.name,
    )


def native(single):
    """Read each selected graph once, retaining only fields used for K2."""
    sid = single.sid[1:]
    ao = np.zeros(len(single.sid), np.int64)
    ao[1:] = single.whole[1:, 5].cumsum(dtype=np.int64)
    atom = np.empty((ao[-1], 6), np.int8)
    bo = np.zeros(len(single.sid), np.int64)
    bonds, features = [], []
    position = 0
    for span, cols in observed_sites.ordered(build.ROOT, sid, build.PIN):
        a, b = span.start, span.stop
        require(
            a == position and np.array_equal(np.diff(cols["atom_off"]), single.whole[1 + a : 1 + b, 5]),
            "changed native atom geometry",
        )
        atom[ao[a] : ao[b]] = cols["atom"][:, :6]
        bo[a + 1 : b + 1] = bo[a] + cols["bond_off"][1:]
        bonds.append(cols["bond"])
        features.append(cols["bond_feat"])
        position = b
    require(position == len(sid), "incomplete native projection")
    bond = np.concatenate(bonds)
    bonds.clear()
    feat = np.concatenate(features)
    result = ao, atom, bo, bond, feat
    for x in result:
        x.setflags(write=False)
    return result


def addresses(single, stats):
    store = mol_cache()
    frag = store.columns()
    rows = ion_bridge_source._locations(single.sid[1:], store, frag)
    local, first, off, wide = source.layout(single, rows, frag)
    ids = np.flatnonzero(local >= 0).astype(np.int32)
    sorted_ids = np.empty(len(first), np.int32)
    sorted_ids[local[ids]] = ids
    # Two entries rather than one per source record. The upper bound
    # never runs into the next graph, including across skipped rows.
    bounds = np.empty(len(first) * 2, np.int64)
    bounds[0::2] = first
    bounds[1::2] = first + np.diff(off)
    local *= 2
    require(
        np.all(bounds[1::2] <= frag["frag_off"][rows[sorted_ids - 1] + 1])
        and np.array_equal(local[sorted_ids], 2 * np.arange(len(first))),
        "invalid source routing",
    )
    other = np.flatnonzero(local < 0)[1:].astype(np.int32)
    stats.update(
        cached=int(np.count_nonzero(rows >= 0)), rings=len(first), wide=int(wide.sum()), words=int(off[-1])
    )
    low, high = frag["frag_lo"], frag["frag_hi"]
    cache.random_access(low)
    cache.random_access(high)
    return source.Prefix(local, bounds, low, high), sorted_ids, other, wide


def _advise(array, bounds, gap):
    if len(bounds) == 0:
        return 0
    page = mmap.PAGESIZE
    begin, end = cache.page_spans(bounds[::2] * 8 // page * page, bounds[1::2] * 8, gap=gap)
    total = 0
    for a, b in zip(begin, end, strict=True):
        array._mmap.madvise(mmap.MADV_WILLNEED, a, b - a)
        total += b - a
    return total


def gather(single, stats):
    before = perf_counter()
    workers = min(6, grant())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = pool.submit(native, single)
        prefix, ordered, remaining, wide = addresses(single, stats)
        stats["lookup_s"] = perf_counter() - before
        cols = work.result()
        del work
        stats["address_and_graph_s"] = perf_counter() - before
        stats["graph_bytes"] = sum(c.nbytes for c in cols)
        print("addressed", stats, flush=True)

        def run(position):
            source = position < len(ordered)
            if source:
                end = min(position + WINDOW, len(ordered))
                slots = ordered[position:end]
                bounds = prefix.prefix[2 * position : 2 * end]
                large = bounds.reshape(-1, 2)[wide[position:end]].ravel()
                read = _advise(prefix.low, bounds, 8192) + _advise(prefix.high, large, 0)
            else:
                first = position - len(ordered)
                slots = remaining[first : first + WINDOW]
                read = 0
            offsets, ring, group, exposure = graph.block(
                *cols,
                slots - 1,
                slots,
                single.whole,
                single.cut_off,
                prefix.row,
                prefix.prefix,
                prefix.low,
                prefix.high,
            )
            if source:
                rel_sites._release(prefix.low, bounds[0], bounds[-1])
                if len(large):
                    rel_sites._release(prefix.high, large[0], large[-1])
            # The native bound is one row per bond. Only the realized
            # coordinates are retained across the scatter.
            return slots, (offsets, ring.copy(), group.copy(), exposure), read

        starts = [
            *range(0, len(ordered), WINDOW),
            *range(len(ordered), len(ordered) + len(remaining), WINDOW),
        ]
        blocks = []
        stats["issued"] = 0
        for j, (slots, block, n) in enumerate(pool.map(run, starts)):
            stats["issued"] += n
            blocks.append((slots, block))
            if j % 200 == 0:
                print(
                    "sparse", j, len(starts), stats["issued"], round(perf_counter() - before, 2), flush=True
                )
    stats["gather_s"] = perf_counter() - before - stats["address_and_graph_s"]
    return blocks


def project(single, stage, stats, prefix=None):
    require(prefix is None, "catalogue K2 masks are streamed directly from the source")
    blocks = gather(single, stats)
    inv = build.assemble(len(single.sid), blocks)
    blocks.clear()
    for key in ("ring_off", "ring", "group", "exposure"):
        getattr(inv, key).tofile(stage / key)
    return inv


def check(role, n):
    """Real projection profile with a cached-path fingerprint."""
    from scripts.discovery import ion_two_cut_match as match
    from scripts.discovery import ion_two_cut_profile as initial

    start = perf_counter()
    single = initial.sample(ion_bridge.load(role), n)
    stats = dict(load_s=perf_counter() - start)
    blocks = gather(single, stats)
    inv = build.assemble(len(single.sid), blocks)
    blocks.clear()
    table = match.single.carriers()
    t0 = perf_counter()
    off, hits = match.block(single.index, single.values, single, inv, table)
    t1 = perf_counter()
    counts = initial.summarize(single, inv, off, hits)
    stats.update(counts, match_s=t1 - t0)
    # Contrast shape-stable warm execution with the real admission batch.
    times = []
    first = 0
    for begin in range(0, len(single.index), match.BLOCK):
        chunk = slice(begin, begin + match.BLOCK)
        t = perf_counter()
        x, y = match.block(single.index[chunk], single.values[chunk], single, inv, table)
        times.append(perf_counter() - t)
        q = begin * single.index.shape[1]
        require(
            np.array_equal(x + first, off[q : q + len(x)])
            and np.array_equal(y, hits[first : first + len(y)]),
            "shape-dependent K2 output",
        )
        first += len(y)
    stats.update(warm_match_s=sum(times), digest=data.sha(hits), process=usage.process())
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["fit", "receiver"])
    p.add_argument("--sample", type=int, default=384)
    args = p.parse_args()
    with usage.Scope() as scope:
        check(args.role, args.sample)
    print(scope.report())
