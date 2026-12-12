"""Join exact neutral-transition signatures across native and raw TRAIN FIT.

Calculations are scoped to one physical owner. All its carrier profiles use
the same measured same-scan differences. Only unseen directed mass groups
are evaluated, once. Addresses below base refer to the original FIT archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    fit_routes_bridge as bridge,
)
from scripts.discovery import (
    fit_routes_two,
    path_archive,
    path_ladder_table,
    rel_ions,
    trajectory_ladder_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_ladder as operator,
)
from scripts.discovery import (
    trajectory_ladder_marks as marks,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_ladder_virtual_20261212")
PATHS = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"


def binding():
    two = fit_routes_two.manifest(PATHS)[0]["binding"]
    return dict(
        schema="casmi.discovery.ladder.raw-fit.v1",
        role="fit",
        policy="products",
        menu=two["menu"],
        bridge=two["bridge"],
        paths=PATHS,
        ions=rel_ions.FIT,
        prior=trajectory_ladder_fit.PIN,
        issuer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (fit_routes_two, bridge, marks, operator, path_ladder_table, path_archive)
        },
        allow_promotion=False,
        allow_evaluation=False,
    )


@njit(cache=True, nogil=True)
def _check_carrier(values, owner, code):
    maximum = np.int64(1)
    for group in values:
        maximum = max(maximum, np.int64(group[0, 9]))
    active = np.full(maximum, -1, np.int32)
    assigned = np.zeros(maximum, np.int32)
    original = np.zeros(maximum, np.int32)
    for i in range(len(owner)):
        x = values[owner[i]]
        for p in range(len(x)):
            if x[p, 0] <= 0:
                continue
            s = np.int64(x[p, 5])
            if s < 0 or s >= maximum or s != x[p, 5]:
                raise ValueError("changed ion scan")
            if active[s] != i:
                assigned[s] = code[i, p]
                original[s] = np.int32(x[p, 6])
                active[s] = i
            if code[i, p] != assigned[s] or x[p, 6] != original[s]:
                raise ValueError("inconsistent within-scan carrier")


@njit(cache=True, nogil=True)
def _join(old, fresh, start):
    """Map each requested signature to original level or negative new level."""
    cap = 8
    while cap < len(old) * 2:
        cap *= 2
    slots = np.full(cap, -1, np.int32)
    for j in range(len(old)):
        h = operator._address(old[j], cap - 1)
        while slots[h] >= 0:
            h = (h + 1) & (cap - 1)
        slots[h] = j
    out = np.empty(len(fresh), np.int32)
    n = 0
    for k in range(len(fresh)):
        key = fresh[k]
        h = operator._address(key, cap - 1)
        while True:
            j = slots[h]
            if j < 0:
                n += 1
                out[k] = -n
                break
            same = True
            for r in range(7):
                if old[j, r] != key[r]:
                    same = False
                    break
            if same:
                out[k] = start + j
                break
            h = (h + 1) & (cap - 1)
    return out


def _columns(doc, spec, names):
    return [
        path_archive.Column(spec[name][0], bridge.ISSUE / name, doc["files"][name], *spec[name][1:])
        for name in names
    ]


def _open(pool):
    proof = binding()
    previous, cols, *_ = path_archive.manifest("fit")
    alias, base = path_ladder_table._fit(previous)
    cols = {x.key: x for x in cols}
    old = [cols["sites", "index"], *(cols["bridge", k] for k in ("whole", "cut_off", "cuts"))]
    doc, spec = bridge._manifest(proof["bridge"])
    require(
        doc["binding"]["ions"] == previous["ions"] == proof["ions"]
        and doc["binding"]["menu"] == proof["menu"]
        and doc["binding"]["old"] == previous["bridges"],
        "crossed FIT sources",
    )
    current = _columns(doc, spec, ("index", "whole", "cut_off", "cuts", "owner", "code"))
    ions = pool.submit(rel_ions.load_fit)
    columns = sorted([*current, *old, alias], key=lambda x: -x.size)
    futures = {x: pool.submit(x.read) for x in columns}

    def collect(fields):
        return SimpleNamespace(**{x.path.name: futures[x].result()[0] for x in fields})

    a, b = collect(old), collect(current)
    n = len(a.index)
    require(
        n == bridge.N
        and b.owner[0] == 0
        and b.owner[-1] == n - 1
        and np.all(np.diff(b.owner).astype(np.uint32) <= 1)
        and b.index.shape == (len(b.owner), bridge.K),
        "changed virtual owner axis",
    )
    b.start = np.r_[np.flatnonzero(np.r_[True, b.owner[1:] != b.owner[:-1]]), len(b.owner)]
    a.alias = futures[alias].result()[0]
    a.levels = base.shape[0]
    a.start = np.r_[np.int64(0), np.diff(a.cut_off)[a.index].sum(1).cumsum()]
    require(a.start[-1] == len(a.alias), "wrong supplied cut coordinates")
    assigned = hashlib.sha256()
    b.values = ions.result().values
    for first in range(0, len(b.owner), 1024):
        s = slice(first, first + 1024)
        v = b.values[b.owner[s]]
        v[:, :, 6] = b.code[s]
        assigned.update(v)
    require(assigned.hexdigest() == doc["values"], "changed virtual measurements")
    _check_carrier(b.values, b.owner, b.code)
    return a, b


def _owner(a, b, q):
    code, previous = marks.fit_groups(a, q)
    raw = a.alias[a.start[q] : a.start[q + 1]]
    first = int(raw[0]) if len(raw) else 0
    require(
        0 <= first <= a.levels - len(previous) and np.array_equal(raw, code + first),
        "wrong source alias order",
    )
    slots = b.index[b.start[q] : b.start[q + 1]].reshape(-1)
    idx, signature = marks._group(b.cut_off, b.cuts, b.whole, slots, False)
    signed = _join(previous.view(np.uint64), signature.view(np.uint64), first)
    return signed[idx], signature[signed < 0], len(signature)


def _part(old, b, owners, profile):
    count = np.zeros(6, np.int64)
    aliases, moments = [], []
    for q in owners:
        row, unseen, groups = _owner(old, b, q)
        novel = row < 0
        pairs = 0
        if not profile:
            row[novel] -= np.int32(count[2])
            aliases.append(row)
            if len(unseen):
                v, pairs = marks.moments(unseen, b.values[q])
                moments.append(v)
        count += (
            len(row),
            groups,
            len(unseen),
            np.count_nonzero(novel),
            pairs,
            len(b.index[b.start[q] : b.start[q + 1]]),
        )
    return (
        count,
        (np.concatenate(aliases) if aliases else None),
        (np.concatenate(moments) if moments else None),
    )


def _profile(a, b, pool):
    # Include every tail carrier group plus a systematic ordinary sample.
    lengths = np.diff(b.start)
    ordinary = np.arange(0, len(lengths), 48)
    tail = np.flatnonzero(lengths >= 6)[:512]
    for label, ids in (("sample", ordinary), ("multi", tail)):
        if not len(ids):
            continue
        started = perf_counter()
        blocks = [ids[i : i + 48] for i in range(0, len(ids), 48)]

        def work(block):
            return _part(a, b, block, True)[0]

        totals = np.sum(list(pool.map(work, blocks)), axis=0)
        print(label, len(ids), totals.tolist(), perf_counter() - started, usage.process(), flush=True)


def _issue(a, b, pool, scope):
    proof = binding()
    root = ROOT / "issue"
    require(not root.exists() and not root.is_symlink(), "existing virtual ladder")
    totals = np.zeros(6, np.int64)
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        with (stage / "alias").open("xb") as fa, (stage / "moments").open("xb") as fm:
            # Preserve owner order at the writer. Bound outstanding tasks.
            ids = np.arange(len(a.index))
            block = 64
            window = 4 * grant() * block
            for i in range(0, len(ids), window):
                jobs = [
                    pool.submit(_part, a, b, ids[j : j + block], False)
                    for j in range(i, min(len(ids), i + window), block)
                ]
                for f in jobs:
                    stats, row, novel = f.result()
                    delta = int(a.levels + totals[2])
                    require(delta + stats[2] < 2**28, "too many neutral levels")
                    missing = row < 0
                    row[missing] = np.int32(delta - 1) - row[missing]
                    row.tofile(fa)
                    if novel is not None:
                        novel.tofile(fm)
                    totals += stats
                if i == 0 or (i // window + 1) % 16 == 0:
                    print("progress", i, totals.tolist(), perf_counter() - start, usage.process(), flush=True)
        n, groups, new, additional, pairs, rows = map(int, totals)
        require(
            rows == len(b.index)
            and n == np.diff(b.cut_off)[b.index].sum()
            and (stage / "moments").stat().st_size == new * 64
            and (stage / "alias").stat().st_size == n * 4
            and n < 2**31
            and proof == binding(),
            "incomplete ladder projection",
        )
        files = {p.name: data.digest(p) for p in stage.iterdir()}
        doc = dict(
            binding=proof,
            levels=a.levels,
            new=new,
            occurrences=n,
            groups=groups,
            additional=additional,
            pairs=pairs,
            virtual=rows,
            files=files,
            process=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = data.digest(receipt)
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.rename(root)
    print("signed", pin, totals.tolist(), perf_counter() - start, usage.process(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("profile", "issue"))
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, ThreadPoolExecutor(grant()) as pool:
        t = perf_counter()
        a, b = _open(pool)
        print("opened", perf_counter() - t, usage.process(), flush=True)
        if args.mode == "profile":
            _profile(a, b, pool)
        else:
            _issue(a, b, pool, scope)
    print(scope.report())


if __name__ == "__main__":
    main()
