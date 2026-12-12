"""Choose non-ring attachments to hide, with equal central atom fields for matched switches."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_context_store as source
from scripts.discovery import path_archive
from scripts.discovery.refit_model_data import digest
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_masked_partners_20261212")
GRAPH = source.PINS["fit"]
COLS = ("atom_off", "bond_off", "atom", "bond")


def columns():
    root = source.ROOT / "fit"
    doc = read_receipt(root / "receipt.json", GRAPH)
    return {
        k: path_archive.Column("fit", root / k, doc["files"][k], "<i4", (doc["counts"][k],)) for k in COLS
    }


@njit(cache=True, inline="always")
def _mix(x):
    u = np.uint64(x)
    u = (u ^ (u >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    u = (u ^ (u >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return u ^ (u >> np.uint64(31))


@njit(cache=True)
def _shells(atoms, edges, i, j, a, b, d, c, code, buf):
    """First visible hop separating the two roots on either side. Seven means unresolved."""
    anchors = 7
    tips = 0 if atoms[a] != atoms[d] else 7
    n = len(atoms)
    for v in range(n):
        code[v] = _mix(atoms[v] + 1)
    for depth in range(1, 7):
        for v in range(n):
            buf[v] = code[v] * np.uint64(0x9E3779B97F4A7C15)
        for e, w in enumerate(edges):
            if e != i and e != j:
                u = w & 255
                v = (w >> 8) & 255
                t = np.uint64(w >> 16)
                buf[u] += _mix(code[v] + t)
                buf[v] += _mix(code[u] + t)
        for v in range(n):
            code[v] = _mix(buf[v])
        if anchors == 7 and code[b] != code[c]:
            anchors = depth
        if tips == 7 and code[a] != code[d]:
            tips = depth
        if anchors < 7 and tips < 7:
            break
    return anchors, tips


@njit(cache=True, nogil=True)
def project(lo, hi, ao, bo, atom, bond, rows):
    adj = np.empty((128, 8), np.int32)
    degree = np.empty(128, np.int32)
    entry = np.empty_like(degree)
    end = np.empty_like(degree)
    stack = np.empty_like(degree)
    available = np.empty(256, np.int32)
    code = np.empty(128, np.uint64)
    buf = np.empty_like(code)
    choices = np.empty((256 * 128, 6), np.uint8)
    for r in range(lo, hi):
        atoms = atom[ao[r] : ao[r + 1]]
        edges = bond[bo[r] : bo[r + 1]]
        n = len(atoms)
        out = rows[r]
        if not 0 < n <= 128 or len(edges) >= 255:
            raise ValueError("shape outside physical contract")
        formula = np.uint64(0)
        for k, w in enumerate(atoms):
            formula += _mix((w & 15) + 1)
            formula += np.uint64((w >> 7) & 15) * _mix(2)
            formula += np.uint64(((w >> 11) & 31) - 16) * _mix(17)
            entry[k] = -1
            degree[k] = 0
        out[7] = _mix(formula) & np.uint64(127)
        out[0] = out[1] = 255
        m = 0
        for i, w in enumerate(edges):
            u, v = w & 255, (w >> 8) & 255
            if degree[u] >= 8 or degree[v] >= 8:
                raise ValueError("invalid FIT degree")
            adj[u, degree[u]] = v
            adj[v, degree[v]] = u
            degree[u] += 1
            degree[v] += 1
            if w >> 16 <= 8:
                available[m] = i
                m += 1
        if not m:
            continue
        rnd = _mix(r + 1)
        e = available[np.int64(rnd % np.uint64(m))]
        w = edges[e]
        out[0] = e
        out[2] = out[4] = (w >> 8) & 255 if rnd >> np.uint64(63) else w & 255
        out[3] = out[5] = (w & 255) ^ ((w >> 8) & 255) ^ out[2]
        if m == 1:
            continue
        # A non-ring bond is always a DFS tree edge. Entry/exit intervals identify
        # which endpoint faces the other bridge, independent of native orientation.
        top = 0
        stack[0] = 0
        entry[0] = 0
        timer = 1
        while top >= 0:
            u = stack[top]
            if degree[u] == 0:
                end[u] = timer
                top -= 1
            else:
                degree[u] -= 1
                v = adj[u, degree[u]]
                if entry[v] < 0:
                    entry[v] = timer
                    timer += 1
                    top += 1
                    stack[top] = v
        if timer != n:
            raise ValueError("disconnected FIT drawing")
        count = 0
        for ii in range(m):
            i = available[ii]
            x = edges[i]
            u, v = x & 255, (x >> 8) & 255
            if entry[u] < entry[v]:
                u, v = v, u
            for jj in range(ii):
                j = available[jj]
                y = edges[j]
                if x >> 16 != y >> 16:
                    continue
                s, t = y & 255, (y >> 8) & 255
                if s in (u, v) or t in (u, v):
                    continue
                if entry[s] < entry[t]:
                    s, t = t, s
                a, b = (v, u) if entry[u] <= entry[s] < end[u] else (u, v)
                d, c = (t, s) if entry[s] <= entry[u] < end[s] else (s, t)
                if atoms[b] == atoms[c]:
                    choices[count, 0] = i
                    choices[count, 1] = j
                    choices[count, 2] = a
                    choices[count, 3] = b
                    choices[count, 4] = d
                    choices[count, 5] = c
                    count += 1
        while count:
            rnd = _mix(rnd + np.uint64(1))
            k = np.int64(rnd % np.uint64(count))
            i, j, a, b, d, c = choices[k]
            anchor, tip = _shells(atoms, edges, i, j, a, b, d, c, code, buf)
            if max(anchor, tip) < 7:
                for z in range(6):
                    out[z] = choices[k, z]
                out[6] = anchor * 8 + tip
                break
            count -= 1
            for z in range(6):
                choices[k, z] = choices[count, z]


def run(profile):
    t = perf_counter()
    cols = columns()
    with ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        raw = list(pool.map(lambda c: c.read()[0], cols.values()))
        n = 131073 if profile else len(raw[0]) - 1
        output = np.zeros((n, 8), np.uint8)
        output[0, :2] = 255
        loaded = perf_counter()
        project(1, 2, *raw, output)
        warm = perf_counter()

        def batch(start):
            project(start, min(n, start + 16384), *raw, output)

        list(pool.map(batch, range(2, n, 16384)))
    report = dict(
        load=loaded - t,
        jit=warm - loaded,
        project=perf_counter() - warm,
        source=GRAPH,
        program=digest(__file__),
        rows=n,
        active=int((output[:, 0] < 255).sum()),
        pairs=int((output[:, 1] < 255).sum()),
        shells=np.bincount(output[:, 6] // 8).tolist(),
        held=np.bincount(output[output[:, 7] == 0, 6] // 8).tolist(),
    )
    print(report, flush=True)
    if not profile:
        path = ROOT / "pairs.u8"
        with path.open("xb") as f:
            output.tofile(f)
        path.chmod(0o400)
        report["payload"] = digest(path)
        receipt = ROOT / "receipt.json"
        with receipt.open("x") as f:
            json.dump(report, f, indent=2)
        receipt.chmod(0o400)
        print("pin", digest(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("profile", "build"))
    with usage.Scope() as scope:
        run(p.parse_args().action == "profile")
    print(usage.process(), scope.report())
