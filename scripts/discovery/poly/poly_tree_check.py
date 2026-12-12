"""Replay every public gather against original drawing rows independently of the builder."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit

from casmi import usage
from scripts.discovery import poly_tree as table
from scripts.discovery import poly_tree_build as build
from scripts.discovery.refit_model_data import digest, require


@njit(cache=True)
def check(ids, ao, bo, bonds, atom, parent, bond, children):
    seen = np.zeros(128, np.bool_)
    counts = np.zeros(128, np.int32)
    begin = np.empty(128, np.int32)
    max_stack = max_children = 0
    for row, g in enumerate(ids):
        n = ao[g + 1] - ao[g]
        seen[:n] = False
        counts[:n] = 0
        stack = 0
        for i in range(atom.shape[1]):
            u, j, c, k = atom[row, i], parent[row, i], bond[row, i], children[row, i]
            if i >= n:
                if u != 0 or j != -1 or c != 0 or k != 0:
                    raise ValueError("invalid padding")
                continue
            if not 0 <= u < n or seen[u] or k != counts[i]:
                raise ValueError("invalid atom or child count")
            seen[u] = True
            left = i
            # Recover every subtree's start from previously finished child
            # intervals. No register recurrence or construction order reused.
            for _ in range(k):
                if left <= 0 or parent[row, left - 1] != i:
                    raise ValueError("broken child interval")
                left = begin[left - 1]
            begin[i] = left
            if i == n - 1:
                if left != 0 or j != -1 or c != 0:
                    raise ValueError("incomplete root")
            else:
                if not i < j < n:
                    raise ValueError("bad parent")
                counts[j] += 1
                v = atom[row, j]
                direct = u + (v << 8) + (c << 16)
                reverse = v + (u << 8) + (c << 16)
                found = False
                for w in bonds[bo[g] : bo[g + 1]]:
                    if w in (direct, reverse):
                        found = True
                        break
                if not found:
                    raise ValueError("original raw edge mismatch")
            stack += 1 - k
            max_stack = max(max_stack, stack)
            max_children = max(max_children, k)
        if stack != 1:
            raise ValueError("open subtree")
    return max_stack, max_children


@njit(cache=True)
def diversity(starts, sizes, words, rows, bo, bonds):
    histogram = np.zeros(5, np.int64)
    triangles = 0
    degree = np.empty(128, np.int32)
    for i, g in enumerate(rows):
        n = sizes[i]
        if n < 0:
            histogram[1] += 1
            continue
        a = starts[i]
        unique = 0
        for k in range(4):
            repeat = False
            for h in range(k):
                if np.array_equal(words[a + h * n : a + (h + 1) * n], words[a + k * n : a + (k + 1) * n]):
                    repeat = True
            unique += int(not repeat)
        histogram[unique] += 1
        if unique != 3 or bo[g + 1] - bo[g] != n:
            continue
        # A connected graph with n edges and n vertices has one cycle.
        # Delete pendant edges until only the edges of that cycle remain.
        degree[:n] = 0
        edges = bonds[bo[g] : bo[g + 1]]
        for w in edges:
            degree[w & 255] += 1
            degree[(w >> 8) & 255] += 1
        changed = True
        while changed:
            changed = False
            for w in edges:
                u, v = w & 255, (w >> 8) & 255
                if (degree[u] == 1 and degree[v] > 0) or (degree[v] == 1 and degree[u] > 0):
                    degree[u] -= 1
                    degree[v] -= 1
                    changed = True
        if np.count_nonzero(degree[:n]) == 3:
            triangles += 1
    return histogram, triangles


def replay(role, inputs, receipt):
    positions, source, graph, spec = inputs
    meta = receipt["roles"][role]
    require(all(meta[k] == v for k, v in spec.items()), "role drift")
    t = table.load(role, "cpu")
    require(np.array_equal(t.position.numpy()[1:], np.sort(positions)), "lost physical slot")
    pos = torch.tensor(positions, dtype=torch.long)
    ao, bo, bonds = (np.asarray(x, dtype=np.int32) for x in graph)
    for x in (ao, bo, bonds):
        x.setflags(write=False)
    n = ao[source + 1] - ao[source]
    require(np.array_equal(t.lengths(pos).numpy(), n), "wrong length")
    rows, first = np.unique(source, return_index=True)
    slot = np.searchsorted(t.position.numpy(), positions[first])
    hist, triangles = diversity(t.start.numpy()[slot], t.size.numpy()[slot], t.words.numpy(), rows, bo, bonds)
    require(hist.tolist() == meta["distinct"], "packed schedule mismatch")
    maximum = np.zeros((4, 2), np.int32)
    for left in range(0, len(pos), 1024):
        take = slice(left, left + 1024)
        width = int(n[take].max())
        rows = pos[take]
        variant = torch.arange(len(rows)) % 4
        variable = t.gather(rows, width, variant)
        for k in range(4):
            fixed = t.gather(rows, width, k)
            keep = variant == k
            for v, f in zip(variable, fixed, strict=True):
                require(
                    f.is_contiguous()
                    and v.is_contiguous()
                    and f.dtype == v.dtype == torch.int32
                    and torch.equal(v[keep], f[keep]),
                    "variant mismatch",
                )
            stats = check(source[take], ao, bo, bonds, *(a.numpy() for a in fixed))
            maximum[k] = np.maximum(maximum[k], stats)
    require(maximum[:, 0].tolist() == meta["stack"], "stack drift")
    return dict(
        positions=len(pos),
        triangles=triangles,
        stack=maximum[:, 0].tolist(),
        max_children=maximum[:, 1].tolist(),
    )


def run(scope):
    doc = build.read_receipt(table.ROOT / "receipt.json", table.PIN)
    require(doc["binding"] == build.binding(), "input drift")
    panels = build.read_receipt(build.RELEASE, build.ISSUE)["panels"]
    with ThreadPoolExecutor(1) as pool:
        result = {"fit": replay("fit", build.fit(pool), doc)}
        print("fit", result["fit"], flush=True)
        for source in (build.products(pool, panels), build.alternatives(panels)):
            for role, inputs in source:
                result[role] = replay(role, inputs, doc)
                print(role, result[role], flush=True)
                del inputs
    require(set(result) == set(table.ROLES), "role mismatch")
    build.archive.publish(
        table.ROOT / "verification.json",
        scope,
        receipt=table.PIN,
        loader=digest(table.__file__),
        operator=digest(__file__),
        roles=result,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
