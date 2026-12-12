"""One count per bridge, using only primary internal-transition hypotheses.

For a given drawing the parent is fixed. A directed explanation is exactly
(order, retained 16-count inventory). Complementation bijects its occurrences
with the opposite direction's occurrences. Thus a single count per undirected
bridge suffices, including twice per bond for exactly balanced halves.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    ion_bridge,
    ion_bridge_live,
    ion_two_cut_reuse,
    observed_counts_issue,
    path_archive,
    path_counts_issue,
)
from scripts.discovery import (
    path_ladder_virtual_issue as ladder,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = ladder.ROOT / "primary"
CATALOGUE = ("cross", "fit", "receiver", "history", "prospective")
ROLES = (*CATALOGUE, "historical")


def binding():
    return dict(
        schema="casmi.discovery.primary-order.v1",
        source={
            role: path_counts_issue._binding(role)["bridge"] for role in ("fit", "receiver", "historical")
        }
        | {"cross": ladder.binding()["bridge"]}
        | {role: observed_counts_issue.binding(role)["bridge"] for role in observed_counts_issue.ROLES},
        issuer=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (ladder, observed_counts_issue, path_archive, path_counts_issue, ion_two_cut_reuse)
        },
        allow_promotion=False,
    )


class Geometry(NamedTuple):
    sid: np.ndarray
    whole: np.ndarray
    off: np.ndarray
    cut: np.ndarray


def _geometry(role):
    fields = ("sid", "whole", "cut_off", "cuts")
    if role == "cross":
        doc, spec = ladder.bridge._manifest(ladder.binding()["bridge"])
        positions = ladder._columns(doc, spec, fields)
        with ThreadPoolExecutor(grant()) as pool:
            raw = [f.result()[0] for f in [pool.submit(c.read) for c in positions]]
        sid, whole, off, cut = raw
    elif role in observed_counts_issue.ROLES:
        v, _ = observed_counts_issue._physical(role)
        sid, whole, off, cut = (getattr(v, key) for key in fields)
    else:
        path = ion_bridge_live.ROOT / "projection" if role == "historical" else ion_bridge.ROOT / role
        doc = path_counts_issue._receipt(path, path_counts_issue._binding(role)["bridge"])
        require(doc["binding"]["role"] == role, "crossed supplied role")

        def read(k, kind, shape):
            return path_counts_issue._array(path, doc, k, kind, shape)

        off = read("cut_off", "<i4", (-1,))
        whole = read("whole", "u1", (len(off) - 1, 24))
        cut = read("cuts", "u1", (off[-1], 24))
        if role == "historical":
            sid = np.arange(-1, len(whole) - 1, dtype="<i4")
        else:
            sid, _ = ion_two_cut_reuse._axis(role)
        require(data.sha(sid) == doc["sid"], "different drawing coordinates")
    require(
        sid[0] == -1
        and np.all(sid[1:] > sid[:-1])
        and len(sid) == len(whole) == len(off) - 1
        and off[0] == off[1] == 0
        and off[-1] == len(cut)
        and np.all(np.diff(off).astype(np.uint32) <= 127),
        "invalid K1 geometry",
    )
    return Geometry(sid, whole.view(np.uint64), off, cut.view(np.uint64))


@njit(cache=True, nogil=True)
def _reuse(a, b, original, codes, known):
    i = j = 1
    n = 0
    while i < len(a.sid) and j < len(b.sid):
        if a.sid[i] < b.sid[j]:
            i += 1
        elif a.sid[i] > b.sid[j]:
            j += 1
        else:
            if not known[j]:
                m = a.off[i + 1] - a.off[i]
                if (
                    m != b.off[j + 1] - b.off[j]
                    or a.whole[i, 1] != b.whole[j, 1]
                    or a.whole[i, 2] != b.whole[j, 2]
                ):
                    raise ValueError("different bond extent or parent")
                for t in range(m):
                    k, s = a.off[i] + t, b.off[j] + t
                    if (
                        a.cut[k, 1] != b.cut[s, 1]
                        or a.cut[k, 2] != b.cut[s, 2]
                        or ((a.cut[k, 0] ^ b.cut[s, 0]) & np.uint64(255 << 32))
                    ):
                        raise ValueError("different bond order or oriented inventory")
                    codes[s] = original[k]
                known[j] = True
                n += 1
            i += 1
            j += 1
    return n


@njit(cache=True, nogil=True)
def _counts(a, known, first, last, out):
    key = np.empty((512, 3), np.uint64)
    level = np.zeros(512, np.int32)
    stamp = np.full(512, -1, np.int32)
    address = np.empty(128, np.int32)
    for row in range(first, last):
        if known[row]:
            continue
        p, q = a.whole[row, 1], a.whole[row, 2]
        lo, hi = a.off[row], a.off[row + 1]
        if hi - lo > 127:
            raise ValueError("too many directed cuts")
        for t in range(lo, hi):
            order = (a.cut[t, 0] >> np.uint64(32)) & np.uint64(255)
            x, y = a.cut[t, 1], a.cut[t, 2]
            u, v = p - x, q - y
            if x > u or (x == u and y > v):
                x, y = u, v
            h = (x ^ (y * np.uint64(0x517CC1B727220A95)) ^ order) * np.uint64(0x9E3779B97F4A7C15)
            j = np.int64(h >> np.uint64(55))
            while stamp[j] == row:
                if key[j, 0] == x and key[j, 1] == y and key[j, 2] == order:
                    break
                j = (j + 1) & 511
            if stamp[j] != row:
                key[j, 0], key[j, 1], key[j, 2] = x, y, order
                stamp[j] = row
                level[j] = 0
            level[j] += 2 if p - x == x and q - y == y else 1
            address[t - lo] = j
        for t in range(lo, hi):
            out[t] = level[address[t - lo]]


def verify(a, counts, idx):
    """Independent two-direction enumeration using unpacked element counts."""
    whole = a.whole.view(np.uint8)[:, 8:24]
    cuts = a.cut.view(np.uint8)
    seen = 0
    for i in idx:
        values = []
        for atom in cuts[a.off[i] : a.off[i + 1]]:
            side = atom[8:24]
            require((whole[i] >= side).all(), "inventory not a subset")
            values.extend(((int(atom[4]), side.tobytes()), (int(atom[4]), (whole[i] - side).tobytes())))
        freq = Counter(values)
        expect = np.array([freq[v] for v in values], np.int32)
        require(
            np.array_equal(counts[a.off[i] : a.off[i + 1]].repeat(2), expect), "wrong primary order count"
        )
        seen += len(expect)
    return seen


def run(profile, stage):
    prior = {}
    info = {}
    for role in ("cross",) if profile else ROLES:
        start = perf_counter()
        a = _geometry(role)
        loaded = perf_counter()
        n = min(len(a.sid), 262144) if profile else len(a.sid)
        out = np.zeros(a.off[n], np.uint8)
        known = np.zeros(n, bool)
        reused = {}
        if role in CATALOGUE:
            for name, (old, codes) in prior.items():
                reused[name] = _reuse(old, a, codes, out, known)
        span = 65536
        _counts(a, known, 0, min(n, span), out)
        with ThreadPoolExecutor(grant()) as pool:
            tasks = [pool.submit(_counts, a, known, t, min(t + span, n), out) for t in range(span, n, span)]
            for f in tasks:
                f.result()
        checked = verify(
            a, out, np.unique(np.r_[np.linspace(0, n - 1, 150, dtype=int), np.diff(a.off[: n + 1]).argmax()])
        )
        require(out.min() >= 1, "missing primary record")
        stats = dict(
            drawings=n,
            cuts=len(out),
            max=int(out.max()),
            multiple=int((out > 1).sum()),
            verified=checked,
            reused=reused,
        )
        print(
            role,
            stats,
            "load",
            loaded - start,
            "compute",
            perf_counter() - loaded,
            usage.process(),
            flush=True,
        )
        if not profile:
            prior[role] = a, out
            out.tofile(stage / role)
            info[role] = stats
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("profile", "issue"))
    profile = p.parse_args().mode == "profile"
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "primary"
        stage.mkdir()
        proof = binding()
        if not profile:
            require(not ROOT.exists() and not ROOT.is_symlink(), "existing primary observations")
        info = run(profile, stage)
        if not profile:
            require(binding() == proof, "changed producer")
            files = {k: data.digest(stage / k) for k in info}
            doc = dict(binding=proof, roles=info, files=files, process=usage.process(), scope=scope.report())
            receipt = stage / "receipt.json"
            receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            pin = data.digest(receipt)
            for p in stage.iterdir():
                p.chmod(0o444)
            stage.rename(ROOT)
            print("signed", pin, flush=True)
    print(scope.report())


if __name__ == "__main__":
    main()
