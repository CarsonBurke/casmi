"""Exchange structurally compatible pieces. Keep the two errors of each exchange together."""

import json

import numpy as np
from numba import njit

from casmi.structure.certify import BOND_LABELS
from scripts.discovery import counterjoin_vocab as vocab
from scripts.discovery import inverse_writer as grammar
from scripts.discovery.frontier_real import require

PIN = "c46809aee5d6e9cb147bb8de460b9980809d2bc1541f0779c2ba2a8e1cd553e2"
CAP = 4
WIDTH = 6
BASE = 1 << 24


def load():
    raw = (vocab.ROOT / "vocab.json").read_bytes()
    require(grammar.sha(raw) == PIN, "unexpected vocabulary")
    doc = json.loads(raw)
    path = vocab.ROOT / "vocab.npz"
    require(
        doc["fit"] == vocab.fit.RECEIPT_SHA
        and doc["stamp"] == grammar.digest(path)
        and doc["source"] == grammar.digest(vocab.__file__)
        and doc["allow_evaluation"] is False
        and doc["allow_promotion"] is False,
        "unauthenticated fit inventory",
    )
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@njit(cache=True)
def features(key, length):
    """Formal charge, atom signature, first shell and a folded bond-environment sketch."""
    groups = np.empty((len(key), 3), np.int32)
    root = np.empty(len(key), np.int32)
    shell = np.empty(len(key), np.int64)
    sketch = np.zeros(len(key), np.uint64)
    for i in range(len(key)):
        n = key[i, 0]
        z = key[i, 1 : n + 1].astype(np.int64)
        points = np.flatnonzero(z & grammar.PORT)
        if len(points) != 1:
            raise ValueError("invalid bridge port")
        p = points[0]
        z &= grammar.PORT - 1
        root[i] = z[p]
        groups[i, 0] = np.sum(((z >> 8) & 31) - 16)
        groups[i, 1] = z[p] & 8191
        groups[i, 2] = int(bool(z[p] & grammar.AROMATIC))
        env = np.zeros(n, np.int64)
        for j in range(n + 1, length[i]):
            raw = key[i, j]
            edge = raw // BOND_LABELS
            a, b = edge // n, edge % n
            order = raw % BOND_LABELS
            env[a] += (z[b] + 7 * order) * (z[b] + 19 * order)
            env[b] += (z[a] + 7 * order) * (z[a] + 19 * order)
        shell[i] = env[p]
        for j in range(n):
            h = env[j] * 1000003 + z[j] * 1000033
            bit = (h ^ (h >> 7) ^ (h >> 17) ^ (h >> 27)) & 63
            sketch[i] |= np.uint64(1) << np.uint64(bit)
    return groups, root, shell, sketch


@njit(inline="always")
def encode(a, b):
    return min(a, b) * BASE + max(a, b)


@njit(inline="always")
def known(existing, key):
    k = np.searchsorted(existing, key)
    return k < len(existing) and existing[k] == key


@njit(inline="always")
def distance(value):
    n = 0
    while value:
        value &= value - np.uint64(1)
        n += 1
    return n


@njit(cache=True, nogil=True)
def offers(sides, order, ptr, members, start, positions, root, shell, sketch, observed):
    """Consider a few sources per distinct alternative piece, never all parent products."""
    n = len(sides)
    proposal = np.full((n, WIDTH), -1, np.int32)
    score = np.full((n, WIDTH), -1, np.int32)
    for i in range(n):
        u, a, x = sides[i]
        k = positions[x]
        for slot in range(start[k], start[k + 1]):
            y = members[slot]
            if y == x:
                continue
            base = (
                int(root[x] == root[y]) * 256
                + int(shell[x] == shell[y]) * 512
                + 4 * (64 - distance(sketch[x] ^ sketch[y]))
            )
            if base + 112 < score[i, -1] or known(observed, encode(a, y)):
                continue
            count = ptr[y + 1] - ptr[y]
            offset = ((i + 1) * 115249 + (y + 1) * 38287) % count
            chosen = -1
            grade = -1
            for r in range(min(count, 3)):
                j = order[ptr[y] + (offset + r * max(1, count // 3)) % count]
                v, b, _ = sides[j]
                if u == v or a == b or encode(a, y) == encode(b, x):
                    continue
                value = (
                    base
                    + 64 * int((root[a] & 8191) == (root[b] & 8191))
                    + 32 * int(root[a] == root[b])
                    + 16 * int(shell[a] == shell[b])
                )
                if value <= grade or value < score[i, -1] or known(observed, encode(b, x)):
                    continue
                chosen = j
                grade = value
            if chosen < 0 or grade <= score[i, -1]:
                continue
            dest = WIDTH - 1
            while dest > 0 and score[i, dest - 1] < grade:
                proposal[i, dest] = proposal[i, dest - 1]
                score[i, dest] = score[i, dest - 1]
                dest -= 1
            proposal[i, dest] = chosen
            score[i, dest] = grade
    return proposal, score


@njit(cache=True)
def select(sides, ids, alt, n):
    """Progressive matching keeps scarce owners and opposite exchange orientations in play."""
    partners = np.full((n, CAP), -1, np.int32)
    used = np.full((n, CAP), -1, np.int64)
    count = np.zeros(n, np.int32)
    orientation = np.zeros(n, np.int32)
    picked = np.empty(n * CAP // 2, np.int64)
    size = 0
    for cap in range(1, CAP + 1):
        for loose in range(2):
            for k in range(len(ids)):
                i, j = ids[k], alt[k]
                u, a, x = sides[i]
                v, b, y = sides[j]
                if count[u] >= cap or count[v] >= cap:
                    continue
                if loose == 0 and ((orientation[u] & (1 << (i % 2))) or (orientation[v] & (1 << (j % 2)))):
                    continue
                z, w = encode(a, y), encode(b, x)
                duplicate = False
                for position in range(CAP):
                    if v == partners[u, position] or used[u, position] == z or used[v, position] == w:
                        duplicate = True
                        break
                if duplicate:
                    continue
                partners[u, count[u]] = v
                partners[v, count[v]] = u
                used[u, count[u]] = z
                used[v, count[v]] = w
                count[u] += 1
                count[v] += 1
                orientation[u] |= 1 << (i % 2)
                orientation[v] |= 1 << (j % 2)
                picked[size] = k
                size += 1
    return picked[:size]


def choose(v):
    cuts = v["cuts"]
    require(len(v["key"]) < BASE, "piece overflow")
    groups, root, shell, sketch = features(v["key"], v["length"])
    groups = np.concatenate((v["inventory"], groups), axis=1)
    _, positions, n = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
    positions = positions.ravel()
    members = np.argsort(positions, kind="stable").astype(np.int32)
    start = np.r_[0, n.cumsum()]
    sides = np.repeat(cuts, 2, axis=0)
    sides[1::2] = cuts[:, [0, 2, 1]]
    order = np.argsort(sides[:, 2], kind="stable").astype(np.int32)
    ptr = np.r_[0, np.bincount(sides[:, 2], minlength=len(root)).cumsum()]
    observed = np.sort(cuts[:, 1].astype(np.int64) * BASE + cuts[:, 2])
    other, score = offers(sides, order, ptr, members, start, positions, root, shell, sketch, observed)
    i, slot = np.nonzero(other >= 0)
    j = other[i, slot]
    grades = score[i, slot]
    # Ties are independent of source ordering and monotone physical graph addresses.
    tie = (i * 214013 + j * 2531011) & 0xFFFF
    order = np.argsort(grades.astype(np.int64) * 65536 + tie)[::-1]
    first, last = i[order], j[order]
    picked = select(sides, first, last, len(v["owners"]))
    a, b = first[picked], last[picked]
    pairs = np.column_stack((sides[a, 0], sides[b, 0]))
    witness = np.column_stack((sides[a, 1:], sides[b, 1:]))
    orientation = np.column_stack((a % 2, b % 2)).astype(np.int8)
    stats = dict(
        offered=len(i),
        opportunities=len(np.unique(sides[i, 0])),
        proposed=len(picked),
        offered_participants=len(np.unique(sides[np.r_[i, j], 0])),
        exchange_shell=int(np.sum(shell[witness[:, 1]] == shell[witness[:, 3]])),
        exchange_root=int(np.sum(root[witness[:, 1]] == root[witness[:, 3]])),
    )
    return pairs, witness, orientation, stats
