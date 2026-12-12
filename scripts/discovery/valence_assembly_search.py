"""Blind multiport assembly by inventory complement lookup. Never opens a target graph."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from heapq import heappush, heapreplace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import valence_assembly_caps as caps
from scripts.discovery import valence_assembly_price as price
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PRICES = "f76837fe39c502cbd7ffa6eaa6ba9d65f14d07074bab8e2eb88069d382a41c89"
ROOT = caps.va.ROOT / "search"
QUOTAS = (512, 384, 192)
LIMITS = (512, 160, 32, 128)


def binding():
    return dict(
        issuer=io.digest(__file__),
        prices=PRICES,
        source=price.binding(),
        quotas=list(QUOTAS),
        limits=list(LIMITS),
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


def load(pin, tag="all"):
    root = ROOT / tag
    doc = read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == binding() and doc["stage"] == tag, "foreign offer plan")
    with np.load(checked(root / "offers.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


@njit(cache=True, inline="always")
def locate(mass, slots):
    # The exact integer, never its hash, determines a hit.
    mask = len(slots) - 1
    x = (mass ^ (mass >> 23)) * 6364136223846793005
    s = (x ^ (x >> 32)) & mask
    while slots[s] != 0 and slots[s] != mass:
        s = (s + 1) & mask
    return s


@njit(cache=True)
def index(choices):
    slots = np.zeros(1 << 17, np.int64)
    count = 0
    for m in choices:
        if m <= 0:
            raise ValueError("nonpositive fragment mass")
        s = locate(m, slots)
        if slots[s] == 0:
            count += 1
            if 2 * count > len(slots):
                raise ValueError("excess inventories")
            slots[s] = m
    return slots


@njit(cache=True, inline="always")
def keep(heap, item, n):
    if len(heap) < n:
        heappush(heap, item)
    elif item > heap[0]:
        heapreplace(heap, item)


@njit(cache=True)
def unpack(heap, terminal, hub, n):
    heap.sort()
    result = np.full((n, 4), -1, np.int32)
    for i in range(len(heap)):
        _, a, b, c, g = heap[len(heap) - 1 - i]
        result[i, 1] = terminal[-a]
        result[i, 2] = terminal[-b]
        if c != 1:
            result[i, 3] = terminal[-c]
        if g != 1:
            result[i, 0] = hub[-g]
    return result


@njit(cache=True, nogil=True)
def scan(target, slots, ids, arity, mass, size, score, quotas, limits):
    """Prices are in descending order. Complement linked lists are already ordered."""
    top2, top3, second, cores = limits
    q1, q2, q3 = quotas
    t = np.flatnonzero(arity == 1)
    h2 = np.flatnonzero(arity == 2)
    h3 = np.flatnonzero(arity == 3)[:cores]
    m = mass[t]
    n = size[t]
    z = score[t].astype(np.float64)
    table = np.full(len(slots), -1, np.int32)
    after = np.empty(len(t), np.int32)
    for a in range(len(t) - 1, -1, -1):
        p = locate(m[a], slots)
        after[a] = table[p]
        table[p] = a
    h = [(0.0, 0, 0, 0, 0) for _ in range(0)]
    for a in range(len(t)):
        if n[a] < 3:
            continue
        if len(h) == q1 and 2 * z[a] < h[0][0]:
            break
        b = np.int64(table[locate(target - m[a], slots)])
        while b >= 0:
            if n[b] < 3:
                break
            s = z[a] + z[b]
            if len(h) == q1 and s < h[0][0]:
                break
            if b >= a:
                keep(h, (s, -a, -b, 1, 1), q1)
            b = np.int64(after[b])
    direct = unpack(h, ids[t], ids[h2], q1)
    h.clear()
    for a in range(min(top2, len(t))):
        residual = target - m[a]
        for g, j in enumerate(h2):
            if len(h) == q2 and 2 * z[a] + score[j] < h[0][0]:
                break
            if ((residual | caps.MASK) - mass[j]) & caps.MASK != caps.MASK:
                continue
            b = np.int64(table[locate(residual - mass[j], slots)])
            while b >= 0:
                s = z[a] + z[b] + score[j]
                if len(h) == q2 and s < h[0][0]:
                    break
                if b >= a:
                    keep(h, (s, -a, -b, 1, -g), q2)
                b = np.int64(after[b])
    paired = unpack(h, ids[t], ids[h2], q2)
    h.clear()
    branch = np.flatnonzero((np.arange(len(t)) < second) | (n <= 2))
    for a in range(min(top3, len(t))):
        left = target - m[a]
        for b in branch:
            if b < a or ((left | caps.MASK) - m[b]) & caps.MASK != caps.MASK:
                continue
            residual = left - m[b]
            for g, j in enumerate(h3):
                if len(h) == q3 and 2 * z[a] + z[b] + score[j] < h[0][0]:
                    break
                if ((residual | caps.MASK) - mass[j]) & caps.MASK != caps.MASK:
                    continue
                c = np.int64(table[locate(residual - mass[j], slots)])
                while c >= 0:
                    s = z[a] + z[b] + z[c] + score[j]
                    if len(h) == q3 and s < h[0][0]:
                        break
                    if c >= a and (c >= b or (c >= second and n[c] > 2)):
                        keep(h, (s, -a, -b, -c, -g), q3)
                    c = np.int64(after[c])
    triple = unpack(h, ids[t], ids[h3], q3)
    return direct, paired, triple


def sample(x):
    # Keep each supplied composition indivisible, across both producer routes.
    _, groups = np.unique(x["target"], return_inverse=True)
    return np.flatnonzero(groups.ravel() % 64 == 0)


def run(root, profile):
    begin = perf_counter()
    x, _ = caps.load(price.PLAN)
    raw, start, stop = price.load(PRICES)
    archive = index(x["mass"])
    pilot = sample(x)
    who = x["who"]
    if profile:
        saved = load(profile, "sample")
        require(np.array_equal(saved["rows"], pilot), "invalid replay")
        rows = np.arange(len(who))
        active = np.setdiff1d(rows, pilot)
    else:
        rows = active = pilot
    names = ("direct", "paired", "triple")
    result = {k: np.empty((len(rows), n, 4), np.int32) for k, n in zip(names, QUOTAS, strict=True)}
    if profile:
        for k in names:
            result[k][pilot] = saved[k]
    axes = [np.flatnonzero(live) for live in x["eligible"]]
    masses = [x["mass"][a] for a in axes]

    def solve(i):
        r = x["role"][i]
        target = x["target"][i]
        ok = caps.subset(target, masses[r]) & (masses[r] < target)
        local = axes[r][ok]
        z = raw[start[i] : stop[i]]
        require(len(z) == len(local), "energy alignment")
        rank = np.argsort(-z, kind="stable")
        used = local[rank]
        return scan(
            target,
            archive,
            x["keys"][used],
            x["arity"][used],
            x["mass"][used],
            x["atom_count"][used],
            z[rank],
            QUOTAS,
            LIMITS,
        )

    ready = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for j, tuples in enumerate(pool.map(solve, active)):
            for name, arr in zip(names, tuples, strict=True):
                result[name][active[j] if profile else j] = arr
    selected = perf_counter()
    counts = {k: (x_[:, :, 1] >= 0).sum(1) for k, x_ in result.items()}
    np.savez(root / "offers.npz", rows=rows, **result)
    return dict(
        binding=binding(),
        sha=io.digest(root / "offers.npz"),
        stage="all" if profile else "sample",
        previous=profile,
        n=len(rows),
        sizes={k: [int(n.sum()), int(n.min()), int(np.median(n))] for k, n in counts.items()},
        score_reads=int((stop[active] - start[active]).sum()),
        setup_s=ready - begin,
        select_s=selected - ready,
        write_s=perf_counter() - selected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile")
    pin = p.parse_args().profile
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            doc = run(root, pin)
        doc.update(scope=scope.report(), usage=usage.process())
        print({k: v for k, v in doc.items() if k != "binding"})
        io.stamp(root / "receipt.json", doc)
        root.rename(ROOT / doc["stage"])
