"""Blind precursor search for missing edges. No catalogue formula or target dependence."""

import heapq
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import usage
from casmi.chem import parse_adduct
from casmi.compile_cache import grant
from casmi.inverse.observed_search import measurements
from scripts.discovery import rel_completion_raw_lex as inputs
from scripts.discovery import series_links as links

io = links.io
W = 24
KEEP = 256


@njit(cache=True)
def groups(core):
    left = np.empty(len(core), np.int32)
    right = np.empty_like(left)
    a = 0
    while a < len(core):
        b = a + 1
        while b < len(core) and core[b] == core[a]:
            b += 1
        left[a:b] = a
        right[a:b] = b
        a = b
    return left, right


@njit(cache=True)
def learn(sub, sid, left, right, by, off):
    n = len(off) - 1
    cand = np.full((n, W), -1, np.int32)
    weight = np.zeros((n, W), np.float32)
    witness = np.zeros((n, W), np.int32)
    score = np.zeros(n)
    first = np.empty(n, np.int32)
    touched = np.empty(n, np.int32)
    freq = np.diff(off)
    discount = freq.astype(np.float64) ** -0.25
    for c in range(n):
        count = 0
        for k in range(off[c], off[c + 1]):
            i = by[k]
            if right[i] - left[i] < 2:
                continue
            v = 1.0 / (right[i] - left[i] - 1)
            for j in range(left[i], right[i]):
                b = sub[j]
                if b == c or sid[i] == sid[j]:
                    continue
                if score[b] == 0.0:
                    touched[count] = b
                    count += 1
                    first[b] = j
                score[b] += v * discount[b]
        if not count:
            continue
        live = touched[:count]
        rank = np.argsort(-score[live])
        for t in range(min(W, count)):
            b = live[rank[t]]
            cand[c, t] = b
            witness[c, t] = first[b]
            weight[c, t] = score[b] / np.sqrt(freq[c])
        score[live] = 0.0
    return cand, weight, witness


def precursors():
    owners = []
    centers = []
    axes = {}
    base = 0
    for role in io.ROLES:
        raw = inputs.raw(role)
        batch = raw.batch
        q, ad, mz = measurements(batch)
        c = np.zeros(len(mz))
        for code in np.unique(ad):
            c[ad == code] = parse_adduct(batch._vocab[code]).neutral_mass(mz[ad == code])
        owners.extend(base + np.flatnonzero(raw.observed)[q])
        centers.extend(c)
        base += len(raw.ids)
        axes[role] = raw.sha256
    # Index each interval by every overlapped 10 mDa bucket.
    centers = np.asarray(centers)
    width = np.maximum(0.004, centers * 2e-5)
    start = np.floor(100 * (centers - width)).astype(int)
    stop = np.floor(100 * (centers + width)).astype(int) + 1
    io.require(start.min() >= 0 and stop.max() <= 1000000, "implausible precursor")
    lengths = stop - start
    j = np.repeat(np.arange(len(start)), lengths)
    bins = np.arange(len(j)) + (stop - lengths.cumsum())[j]
    order = np.argsort(bins, kind="stable")
    return axes, (
        base,
        np.r_[0, np.bincount(bins).cumsum()],
        np.asarray(owners)[j[order]],
        centers[j[order]],
        width[j[order]],
    )


@njit(cache=True, nogil=True)
def search(low, high, core, prec, trans, law):
    sub, sid, left, right, amass, na = core
    cand, weight, witness, common, mass, nb, pop = trans
    n, ptr, owners, centers, width = prec
    # Typed min heaps with deterministic ties. Duplicate precursor votes collapse before emission.
    heaps = [[(0.0, 0, 0)] for _ in range(n)]
    for h in heaps:
        h.clear()
    accum = np.zeros(len(mass))
    best = np.zeros(len(mass))
    give = np.empty(len(mass), np.int32)
    present = np.zeros(len(mass), np.bool_)
    touched = np.empty(len(mass), np.int32)
    lo = low
    attempts = matches = 0
    while lo < high:
        hi = right[lo]
        present[sub[lo:hi]] = True
        k = 0
        for i in range(lo, hi if law else lo + 1):
            c = sub[i]
            for t in range(W):
                b = cand[c, t] if law else common[t]
                if b < 0:
                    break
                if present[b] or nb[b] > na[lo]:
                    continue
                val = pop[b]
                if law:
                    j = witness[c, t]
                    if sid[j] == sid[i]:
                        continue
                    # C and B are known on the same D. Check its C donor differs from i.
                    valid = False
                    for x in range(left[j], right[j]):
                        if sub[x] == c and sid[x] != sid[i] and sid[x] != sid[j]:
                            valid = True
                            break
                    if not valid:
                        continue
                    val = weight[c, t]
                if accum[b] == 0:
                    touched[k] = b
                    k += 1
                accum[b] += val
                if val > best[b]:
                    best[b] = val
                    give[b] = i
        attempts += k
        for t in range(k):
            b = touched[t]
            m = amass[lo] + mass[b]
            bucket = int(100 * m)
            if bucket + 1 < len(ptr) and ptr[bucket] < ptr[bucket + 1]:
                # Reinforce recurring sites. Shrink extra evidence on high-degree cores.
                prior = accum[b] / np.sqrt(hi - lo) if law else accum[b] * np.sqrt(hi - lo)
                for j in range(ptr[bucket], ptr[bucket + 1]):
                    err = abs(m - centers[j])
                    if err > width[j]:
                        continue
                    matches += 1
                    score = prior / (1.0 + (err / max(0.00065, centers[j] * 2.0e-6)) ** 2)
                    repeated = False
                    for j2 in range(ptr[bucket], ptr[bucket + 1]):
                        if j2 != j and owners[j2] == owners[j] and abs(m - centers[j2]) <= width[j2]:
                            other = prior / (
                                1.0 + (abs(m - centers[j2]) / max(0.00065, centers[j2] * 2.0e-6)) ** 2
                            )
                            if other > score or (other == score and j2 < j):
                                repeated = True
                                break
                    if repeated:
                        continue
                    h = heaps[owners[j]]
                    obj = (score, np.int64(give[b]), np.int64(b))
                    if len(h) < KEEP:
                        heapq.heappush(h, obj)
                    elif obj > h[0]:
                        heapq.heapreplace(h, obj)
            accum[b] = best[b] = 0.0
        present[sub[lo:hi]] = False
        lo = hi
    scores = np.zeros((n, KEEP))
    offer = np.full((n, KEEP, 2), -1, np.int32)
    for i in range(n):
        for t, (s, a, b) in enumerate(heaps[i]):
            scores[i, t] = s
            offer[i, t, 0] = a
            offer[i, t, 1] = b
    return scores, offer, attempts, matches


def choose(parts, order, representative):
    score = np.concatenate([x[0] for x in parts], axis=1)
    offer = np.concatenate([x[1] for x in parts], axis=1)
    n = len(score)
    selected = np.full((n, KEEP, 2), -1, np.int32)
    ranks = np.zeros((n, KEEP))
    for i in range(n):
        ind = np.flatnonzero(score[i] > 0)
        if not len(ind):
            continue
        a, b = offer[i, ind].T
        ind = ind[np.lexsort((-b, -a, -score[i, ind]))]
        _, first = np.unique(offer[i, ind], axis=0, return_index=True)
        ind = ind[np.sort(first)[:KEEP]]
        selected[i, : len(ind), 0] = order[offer[i, ind, 0]]
        selected[i, : len(ind), 1] = order[representative[offer[i, ind, 1]]]
        ranks[i, : len(ind)] = score[i, ind]
    return (
        selected,
        ranks,
        dict(
            attempts=sum(x[2] for x in parts),
            matches=sum(x[3] for x in parts),
            selected=int((ranks > 0).sum()),
        ),
    )


def run(scope):
    axes, prec = precursors()
    e = links.read()
    order = np.argsort(e["f0"], kind="stable").astype(np.int32)
    left, right = groups(e["f0"][order])
    _, sub, freq = np.unique(e["f1"][order], return_counts=True, return_inverse=True)
    sub = sub.ravel().astype(np.int32)
    by = np.argsort(sub, kind="stable").astype(np.int32)
    off = np.r_[0, freq.cumsum()]
    rep = by[off[:-1]]
    sid = e["f4"][order]
    print("core and group vocab", int(np.count_nonzero(left == np.arange(len(e)))), len(freq), flush=True)
    cand, weight, witness = learn(sub, sid, left, right, by, off)
    common = np.argsort(-freq, kind="stable")[:W]
    trans = (
        cand,
        weight,
        witness,
        common,
        e["f3"][order[rep]],
        e["f7"][order[rep]],
        freq.astype(float) ** 0.25,
    )
    core = (sub, sid, left, right, e["f2"][order], e["f6"][order])
    print("retained", int((cand >= 0).sum()), flush=True)
    stats = {}
    result = {}
    bounds = np.r_[left[np.arange(grant()) * len(e) // grant()], len(e)]
    with ThreadPoolExecutor(grant()) as pool:
        for law, name in enumerate(("global", "exchange")):
            tasks = [
                pool.submit(search, lo, hi, core, prec, trans, law)
                for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
            ]
            result[name], result[name + "_score"], stats[name] = choose(
                [t.result() for t in tasks], order, rep
            )
            print(name, stats[name], flush=True)
    payload = io.save(links.ROOT / "offers.npz", **result)
    io.publish(
        links.ROOT / "offers.json",
        scope,
        axes=axes,
        corpus=links.PIN,
        program=io.digest(__file__),
        links=io.digest(links.__file__),
        payload=payload,
        stats=stats,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
