"""Index owner-specific neutral transition measurements jointly across C, H and W."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_geometry as layout
from scripts.discovery import inverse_writer as io
from scripts.discovery import path_ladder_census as census
from scripts.discovery import path_ladder_issue as lookup
from scripts.discovery import path_scan_table as scans
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = layout.ROOT
PIN = "24816d823220b4940c72fab1de26de782ab325d3ee5801ce1501d66ceba06125"
neutral = layout.observed_geometry.neutral
carriers = layout.observed_geometry.carriers


def binding():
    return dict(
        layout=PIN,
        source=layout.binding(),
        raw=census.SOURCE,
        scans={role: getattr(scans.release, role.upper()) for role in layout.ROLES},
        operator=io.digest(__file__),
        dependencies={
            m.__name__: io.digest(m.__file__)
            for m in (neutral, neutral.operator, lookup, carriers, census, census.raw, scans)
        },
        promotion=False,
    )


def views():
    measured = []
    fields = {}
    report = {}
    authority = read_receipt(ROOT / "geometry.json", PIN)
    require(authority["binding"] == layout.binding(), "different generated geometry")
    for role in layout.ROLES:
        doc, _ = scans.columns(role)
        prior = None
        for tag in layout.SOURCES:
            name = role + "_" + tag
            v = layout.partial(
                role,
                tag,
                ("owners", "sid", "v_index", "v_values", "v_owner", "values", "cuts", "cut_off", "whole"),
            )
            x = authority["reports"][name]
            require(
                io.sha(v.sid) == x["sid"]
                and io.sha(v.cuts) == x["cuts"]
                and doc["roster"] == io.sha(v.owners)
                and doc["values"] == io.sha(v.values)
                and len(v.values) == len(v.owners)
                and np.array_equal(v.v_values[:, :, :6], v.values[v.v_owner, :, :6])
                and np.array_equal(v.v_values[:, :, 7:], v.values[v.v_owner, :, 7:])
                and (np.diff(v.v_owner) >= 0).all(),
                "different physical signals",
            )
            carriers._check_carrier(v.values, v.v_owner, v.v_values[:, :, 6])
            if prior is None:
                prior = v.values
                measured.extend(v.values)
            require(np.array_equal(prior, v.values), "altered inter-route observation")
            v.partition = np.searchsorted(v.v_owner, np.arange(len(v.values) + 1))
            v.exposed = layout.op.prefix(np.diff(v.cut_off)[v.v_index].sum(1))
            v.alias = np.full(v.exposed[-1], -1, np.int32)
            report[name] = dict(
                occurrences=len(v.alias),
                index=io.sha(v.v_index),
                values=io.sha(v.v_values),
                owners=doc["roster"],
            )
            del v.v_values, v.values
            fields[name] = v
    return fields, measured, report


def owners_by_view(fields, measured):
    batches = {}
    owner = 0
    for role in layout.ROLES:
        panels = [fields[role + "_" + k] for k in layout.SOURCES]
        for row in range(len(panels[0].owners)):
            for view in panels:
                a, b = view.partition[row : row + 2]
                lo, hi = view.exposed[a], view.exposed[b]
                if hi > lo:
                    batches.setdefault(owner, []).append((view, a, b, lo, hi))
            owner += 1
    require(owner == len(measured), "incomplete owner projections")
    return batches


def registrations(fields, measured):
    jobs = owners_by_view(fields, measured)

    def one(pair):
        owner, views = pair
        entries = []
        sig = []
        for v, a, b, lo, hi in views:
            code, local = neutral._group(v.cut_off, v.cuts, v.whole, v.v_index[a:b].ravel(), False)
            require(len(code) == hi - lo, "bad transition offsets")
            entries.append((v, lo, hi, code, len(local)))
            sig.append(local)
        alias, keys = neutral.mass_groups(np.concatenate(sig))
        return owner, keys, entries, alias

    parts = []
    length = np.zeros(len(measured), np.int32)
    total = 0
    with ThreadPoolExecutor(grant()) as pool:
        for owner, row, entries, inverse in pool.map(one, jobs.items()):
            cursor = 0
            for v, lo, hi, code, size in entries:
                v.alias[lo:hi] = inverse[code + cursor] + total
                cursor += size
            require(cursor == len(inverse), "missing transition signatures")
            parts.append(row)
            length[owner] = len(row)
            total += len(row)
    require(total < 2**30 and all((v.alias >= 0).all() for v in fields.values()), "invalid local aliases")
    return layout.op.prefix(length), np.concatenate(parts)


@njit(cache=True, nogil=True)
def recover(entry, starts, code, signature, mass, profile, owners, key, by_parent, by_key, found, n):
    """Read each original cut signature at most once per inspected formula entry."""
    mask = len(by_key) - 1
    seen = np.full(len(signature), -1, np.int32)
    visits = checked_rows = 0
    for i, row in enumerate(entry):
        owner = profile[row[0]]
        a, b = starts[row[1]], starts[row[1] + row[2]]
        if owner < 0 or a == b:
            continue
        first = code[a]
        p, q = signature[first, 4], signature[first, 5]
        pos = lookup._hash(owner, 0, p, q, np.uint64(0), np.uint64(0), mask)
        while by_parent[pos] >= 0:
            j = by_parent[pos]
            if owners[j] == owner and key[j, 4] == p and key[j, 5] == q:
                break
            pos = (pos + 1) & mask
        if by_parent[pos] < 0:
            continue
        visits += b - a
        for t in range(a, b):
            k = code[t]
            if seen[k] == i:
                continue
            seen[k] = i
            s = signature[k]
            order = (s[0] >> np.uint64(32)) & np.uint64(255)
            x, y = s[1], s[2]
            at = lookup._hash(owner, order, p, q, x, y, mask)
            checked_rows += 1
            while by_key[at] >= 0:
                j = by_key[at]
                if (
                    owners[j] == owner
                    and p == key[j, 4]
                    and q == key[j, 5]
                    and s[4] == p
                    and s[5] == q
                    and order == (key[j, 0] >> np.uint64(32))
                    and x == key[j, 1]
                    and y == key[j, 2]
                ):
                    address = row[4] + mass[k]
                    if address < 0 or address >= n:
                        raise ValueError("crossed original moment axis")
                    found[j] = address
                    break
                at = (at + 1) & mask
    return visits, checked_rows


def profiles(ions, measured):
    """Nearest-carrier grouping never mixes acquisitions. Exclude only carrier byte."""
    names = census.owners(measured)
    groups = {}
    for i, k in enumerate(names):
        groups.setdefault(k, []).append(i)
    # Duplicate acquisition identities share only neutral transition descriptors.
    active = np.full(len(ions), -1, np.int32)
    fields = np.r_[0:6, 7:16]
    for j, k in enumerate(census.owners(ions)):
        rows = groups.get(k)
        if rows:
            i = rows[0]
            require(np.array_equal(ions[j, :, fields], measured[i][:, fields].T), "owner hash collision")
            active[j] = i
    return active, np.array([groups[k][0] for k in names], np.int32)


def from_store(bounds, keys, measured):
    doc, ions = census.raw.load(census.SOURCE)
    profile, roots = profiles(ions, measured)
    lookup_rows = np.repeat(roots, np.diff(bounds))
    # Identical acquisitions, if any, must be explicitly remapped before a
    # common-key index can be queried. Reuse the first exact key location.
    rows = keys.view(np.uint64)
    shared = np.flatnonzero(roots != np.arange(len(roots)))
    alias = np.arange(len(keys), dtype=np.int32)
    compact = np.ones(len(keys), bool)
    for first in np.unique(roots[shared]):
        ids = np.concatenate([np.arange(bounds[j], bounds[j + 1]) for j in np.flatnonzero(roots == first)])
        block = np.ascontiguousarray(keys[ids]).view("V56").ravel()
        _, take, back = np.unique(block, return_index=True, return_inverse=True)
        alias[ids] = ids[take[back.ravel()]]
        compact[ids] = False
        compact[ids[take]] = True
    unique = np.flatnonzero(compact)
    owner, words = lookup_rows[unique], np.ascontiguousarray(rows[unique])
    table = lookup._book(owner, words, 1 << (2 * len(unique) - 1).bit_length())
    output = np.empty((len(keys), 2, 32), np.uint8)
    present = np.zeros(len(keys), bool)
    info = []
    for i in range(len(doc["shards"])):
        start = perf_counter()
        r, *_ = census.raw.shard(doc, i)
        args = (r["entry"], r["cut_off"], r["code"], r["signature"].view(np.uint64), r["mass"])
        found = np.full(len(unique), -1, np.int32)
        visits, checked_n = recover(*args, profile, owner, words, *table, found, len(r["moments"]))
        # Literal reference on a systematic slice of the very same shard.
        sample = slice(i % 5, None, 293)
        reference = np.full(len(unique), -1, np.int32)
        test = np.full(len(unique), -1, np.int32)
        lookup._recover(
            args[0][sample], *args[1:], len(r["moments"]), 0, profile, owner, words, *table, reference
        )
        recover(args[0][sample], *args[1:], profile, owner, words, *table, test, len(r["moments"]))
        require(np.array_equal(reference, test), "nonidentical original lookup")
        at = np.flatnonzero(found >= 0)
        order = at[np.argsort(found[at])]
        targets = unique[order]
        repeated = present[targets]
        values = r["moments"][found[order]]
        require(np.array_equal(output[targets[repeated]], values[repeated]), "inconsistent matching carriers")
        output[targets] = values
        present[targets] = True
        data = dict(
            rows=len(order),
            reused=int(repeated.sum()),
            cuts=visits,
            checked=checked_n,
            seconds=perf_counter() - start,
        )
        info.append(data)
        print(i, data, flush=True)
        del r, args
    return output, present, alias, info


def project(bounds, keys, measured, output, present, alias):
    missing = np.flatnonzero((~present) & (alias == np.arange(len(keys))))
    ix = np.searchsorted(missing, bounds)

    def calculate(i):
        selected = missing[ix[i] : ix[i + 1]]
        return selected, neutral.moments(keys[selected], measured[i])[0]

    with ThreadPoolExecutor(grant()) as pool:
        for indexes, rows in pool.map(calculate, np.flatnonzero(np.diff(ix))):
            output[indexes] = rows
    duplicate = np.flatnonzero(alias != np.arange(len(keys)))
    output[duplicate] = output[alias[duplicate]]
    return len(missing), len(duplicate)


def issue():
    start = perf_counter()
    fields, measured, report = views()
    bounds, keys = registrations(fields, measured)
    payload = {k: v.alias for k, v in fields.items()}
    del fields
    ready = perf_counter()
    print("indexed", len(keys), sum(map(len, payload.values())), usage.process(), flush=True)
    out, present, alias, shards = from_store(bounds, keys, measured)
    joined = perf_counter()
    new, shared = project(bounds, keys, measured, out, present, alias)
    require(new + shared + present.sum() == len(out), "missed raw transitions")
    path = ROOT / "marks.npz"
    with path.open("xb") as f:
        np.savez(f, moments=out, **payload)
    return dict(
        binding=binding(),
        reports=report,
        sha=io.digest(path),
        fresh=new,
        duplicate=shared,
        reused=int(present.sum()),
        levels=len(out),
        shards=shards,
        index_s=ready - start,
        prior_s=joined - ready,
        new_s=perf_counter() - joined,
    )


def load(pin):
    doc = read_receipt(ROOT / "marks.json", pin)
    require(doc["binding"] == binding(), "changed internal chemistry")
    with np.load(checked(ROOT / "marks.npz", doc["sha"]), allow_pickle=False) as f:
        rows = SimpleNamespace(**dict(f))
    require(len(rows.moments) == doc["levels"], "missing moment data")
    return doc, rows


def attachment(staged, role, tag, v, counts):
    doc, rows = staged
    key = role + "_" + tag
    report = doc["reports"][key]
    require(
        report["index"] == io.sha(v.index)
        and report["values"] == io.sha(v.values)
        and report["owners"] == io.sha(v.source.owners),
        "untrusted carrier projection",
    )
    aliases = getattr(rows, key)
    require(len(aliases) == report["occurrences"] == np.diff(v.cut_off)[v.index].sum(), "wrong incidence")
    first, ix = np.unique(aliases, return_inverse=True)
    return layout.observed_geometry.Transitions(counts, ix.ravel().astype(np.int32), rows.moments[first])


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("reports", "binding", "shards")})
    io.stamp(ROOT / "marks.json", doc)
