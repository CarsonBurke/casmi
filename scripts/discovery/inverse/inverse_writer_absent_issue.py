"""Bounded, cross-witness, per-owner proposal menus and shared exact certificate cache."""

import heapq
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery.frontier_real import require

ROOT = wide.ROOT
PROXY = "7abf0478cb402aa1a08c1031d79e290cfb0fffe5c0f3aca3b992b72f23cf8a10"
K = 1024
BASE = 1 << 24


def verified(owners, count):
    raw = (ROOT / "proxy.json").read_bytes()
    require(grammar.sha(raw) == PROXY, "untrusted proxy")
    doc = json.loads(raw)
    path = ROOT / "proxy.f32"
    require(
        doc["shape"] == [len(owners) + 1, count]
        and doc["role"] == wide.ROLE
        and doc["proxy"] == grammar.digest(path)
        and doc["allow_promotion"] is False,
        "changed prices",
    )
    return np.memmap(path, mode="r", dtype=np.float32, shape=tuple(doc["shape"]))


@njit(cache=True, nogil=True)
def best(pairs, off, order, source, freq, scores, prior, limit):
    """Stream a half-triangle for equal inventories. Keep a bounded exact min-heap."""
    heap = [(0.0, np.int64(0))]
    heap.pop()
    threshold = -np.inf
    for x, y in pairs:
        for i in range(off[x], off[x + 1]):
            a = order[i]
            price = np.float64(freq[a] if prior else scores[a])
            for j in range(i if x == y else off[y], off[y + 1]):
                b = order[j]
                value = price * np.float64(freq[b]) if prior else price + np.float64(scores[b])
                if value < threshold:
                    continue
                if source[a] == source[b] and freq[a] == 1 and freq[b] == 1:
                    continue
                item = (value, np.int64(-(min(a, b) * BASE + max(a, b))))
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                    if len(heap) == limit:
                        threshold = heap[0][0]
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
                    threshold = heap[0][0]
    result = np.empty(len(heap), np.int64)
    for i in range(len(result) - 1, -1, -1):
        result[i] = -heapq.heappop(heap)[1]
    return result


@njit(cache=True, nogil=True)
def certify(keys, length, first, last):
    # Adding one edge cancels one of the two atom-count headers.
    out = np.zeros((len(first), 2 * keys.shape[1] + 1), np.int32)
    for i in range(len(first)):
        a, b = first[i], last[i]
        labels, edges, order = bits.stitch(keys[a, : length[a]], keys[b, : length[b]])
        labels &= grammar.RING - 1
        code = bits.certificate(labels, *bits.csr_of(len(labels), edges, order))
        if not len(code) or len(code) >= out.shape[1]:
            raise ValueError("bad product certificate")
        out[i, : len(code)] = code
        out[i, -1] = len(code)
    return out


def address(menus, pool, rev, weights):
    """Restrict this owner before collapsing decompositions to graph addresses."""
    ids = np.searchsorted(pool, np.concatenate(menus))
    chosen, local = np.unique(ids, return_inverse=True)
    slots, undo = np.unique(rev[chosen], return_inverse=True)
    origins = np.zeros(len(slots), np.uint8)
    flags = np.repeat(np.array([1, 2, 4], np.uint8), list(map(len, menus)))
    np.bitwise_or.at(origins, undo[local], flags)
    popularity = np.bincount(undo, weights=weights[chosen], minlength=len(slots))
    return slots, origins, popularity


def group(lex, proxy, idx, options, k):
    _, off, order = idx
    targets = np.flatnonzero(lex["group"] == k)
    freq = lex["freq"]
    args = (np.array(options, np.int64).reshape(-1, 2), off, order, lex["source"], freq)
    mean = best(*args, proxy[-1], False, K)
    prior = best(*args, proxy[-1], True, K)
    panels = {i: (best(*args, proxy[i], False, K), mean, prior) for i in targets}
    pool = np.unique(np.concatenate([mean, prior, *(m[0] for m in panels.values())]))
    first, last = (pool // BASE).astype(np.int32), (pool % BASE).astype(np.int32)
    weights = freq[first].astype(np.float64) * freq[last]
    exact = certify(lex["key"], lex["length"], first, last)
    take, rev = bits.unique(exact)
    rows = {i: address(m, pool, rev, weights) for i, m in panels.items()}
    return exact[take], first[take], last[take], rows, len(pool)


def prepare(lex, proxy, owners):
    index = wide.shape_index(lex["inventory"])
    options = list(wide.pairs(index, lex["formula"]))
    require(len(lex["key"]) < BASE, "piece ID overflow")
    ownerslots = [None] * len(owners)
    exact, first, last, offsets = [], [], [], [0]
    n = 0

    def tile(k):
        return group(lex, proxy, index, options[k], k)

    with ThreadPoolExecutor(max_workers=grant()) as workers:
        for keys, a, b, rows, count in workers.map(tile, range(len(options))):
            n += count
            for i, (slot, origins, prices) in rows.items():
                ownerslots[i] = (slot + offsets[-1], origins, prices)
            exact.append(keys)
            first.append(a)
            last.append(b)
            offsets.append(offsets[-1] + len(keys))
    slots, origins, prices = zip(*ownerslots, strict=True)
    path = ROOT / "exact.i32"
    with path.open("xb") as f:
        for keys in exact:
            f.write(keys)
    data = dict(
        owners=owners,
        group=lex["group"],
        off=np.array(offsets, np.int64),
        ptr=np.r_[0, np.cumsum(list(map(len, slots)))],
        slots=np.concatenate(slots),
        sources=np.concatenate(origins),
        popularity=np.concatenate(prices),
        first=np.concatenate(first),
        last=np.concatenate(last),
    )
    with (ROOT / "menus.npz").open("xb") as f:
        np.savez(f, **data)
    return data, n, exact[0].shape[1]


def run():
    before = perf_counter()
    role, lex = wide.load(), pack.load()
    require(np.array_equal(role["formula"], lex["formula"][lex["group"]]), "formula address mismatch")
    proxy = verified(role["owners"], len(lex["key"]))
    start = perf_counter()
    data, selected, width = prepare(lex, proxy, role["owners"])
    del proxy
    prepared = perf_counter()
    print("selected", selected, "exact", len(data["first"]), "prepare_s", prepared - start, flush=True)
    projection = pack.parallel(ROOT / "bits.u8", lex["key"], lex["length"], data["first"], data["last"])
    return dict(
        role=wide.ROLE,
        proxy=PROXY,
        vocab=pack.LEX,
        code=grammar.digest(__file__),
        menu=grammar.digest(ROOT / "menus.npz"),
        exact=grammar.digest(ROOT / "exact.i32"),
        width=int(width),
        projection=projection,
        count=selected,
        k=K,
        slots=int(data["ptr"][-1]),
        comparisons=int(np.diff(data["off"])[data["group"]].sum()),
        sizes=np.quantile(np.diff(data["ptr"]), [0, 0.1, 0.5, 0.9, 1]).tolist(),
        source=[int(((data["sources"] & m) > 0).sum()) for m in (1, 2, 4)],
        auth_s=start - before,
        prepare_s=prepared - start,
        oracle_inventory=True,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "release.json", doc)
    print(doc)
