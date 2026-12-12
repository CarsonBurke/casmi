"""Select measured transition moments without opening a ranking tape or target.

The receiver and raw tables select exact cut addresses from the original
released projections. The separate historical supplied order may include a
literal outside the search. A neutral operator uses only the owner scan,
bond order, oriented side inventory and whole inventory. Look up even a
missing drawing's signature before measuring any unseen pair.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    catalogue_replay,
    ion_bridge,
    ion_bridge_live,
    observed_physical_products,
    observed_physical_resolve,
    observed_two_channel_issue,
    observed_two_channel_release,
    path_archive,
    path_ladder_census,
    path_multiplicity_table,
    rel_site_inputs,
    trajectory_ladder_inputs,
    trajectory_ladder_marks,
    trajectory_ladder_plan,
    trajectory_ladder_raw_archive,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_ladder_20261212")
RAW = tuple(trajectory_ladder_raw_archive.source.ROLES)
SUPPLIED = ("receiver", "historical")
POLICIES = ("full", "products")


def binding(role):
    require(role in RAW + SUPPLIED, "non-development ladder role")
    parent = (
        path_multiplicity_table.binding(role)
        if role in SUPPLIED
        else dict(bridge=observed_physical_resolve.PIN, two=observed_two_channel_release.PIN)
    )
    return dict(
        schema="casmi.discovery.path-ladder.v1",
        role=role,
        parent=parent,
        projection=trajectory_ladder_plan.PIN if role == "receiver" else path_ladder_census.SOURCE,
        issuer=data.digest(__file__),
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                trajectory_ladder_inputs,
                trajectory_ladder_marks,
                trajectory_ladder_raw_archive,
                path_ladder_census,
                observed_physical_resolve,
                observed_physical_products,
            )
        },
        allow_promotion=False,
    )


def _axes(b):
    return {key: data.sha(getattr(b, key)) for key in ("index", "sid", "cut_off", "values")}


def columns(role, policy, pin, upstream):
    root = ROOT / role
    proof = binding(role)
    doc = path_archive._receipt(root, pin, proof)
    shared = role in SUPPLIED
    if shared:
        require(
            policy is None and all(upstream[k] == v for k, v in proof["parent"].items()),
            "different supplied observation axis",
        )
    else:
        require(
            policy in POLICIES
            and upstream.role == role
            and upstream.policy == policy
            and upstream.sha256 == proof["parent"]["bridge"]
            and _axes(upstream) == doc["views"][policy]["axes"],
            "different raw ladder projection",
        )
    spec = {"moments": ("u1", (doc["levels"], 2, 32))}
    for key, item in doc["views"].items():
        spec[key] = ("<i4", (item["occurrences"],))
    files = path_archive._columns("ladder", root, spec, doc["files"])
    by_name = {x.path.name: x for x in files}
    return by_name[policy or "supplied"], by_name["moments"]


class View:
    def __init__(self, b, name, positions=None, sites=None):
        self.b, self.name, self.sites = b, name, sites
        self.live = np.flatnonzero(b.index)
        self.offsets = np.r_[np.int32(0), np.diff(b.cut_off)[b.index.ravel()].cumsum(dtype=np.int32)]
        self.alias = np.full(int(self.offsets[-1]), -1, np.int32)
        self.done = np.zeros(len(self.live), bool)
        if positions is not None:
            self.address = positions.ravel()[self.live]
            require(
                (self.address >= 0).all() and len(np.unique(self.address)) == len(self.live),
                "misaligned visible positions",
            )

    def read(self, fields, shift, profiles=None):
        # Each entry covers an exact consecutive interval in physical output
        # order. Negative shifts into the raw moment stream are intentional.
        entries = fields["entry"]
        order = np.argsort(entries[:, 3], kind="stable")
        sorted_off = entries[order, 3]
        pos = np.searchsorted(sorted_off, self.address, side="right") - 1
        row = order[pos]
        inside = (pos >= 0) & (self.address < entries[row, 3] + entries[row, 2])
        loc = np.flatnonzero(inside)
        require(not self.done[loc].any(), "duplicate projection interval")
        self.done[loc] = True
        slots = self.live[loc]
        take = row[loc]
        owners = slots // self.b.index.shape[1]
        original = entries[take, 0]
        if profiles is not None:
            # Carriers, all polarities, parent and original observations must
            # agree byte-for-byte for unmodified raw offers.
            key = np.unique(owners * len(profiles) + original)
            for begin in range(0, len(key), 1024):
                ii, jj = np.divmod(key[begin : begin + 1024], len(profiles))
                require(np.array_equal(self.b.values[ii], profiles[jj]), "changed raw profile")
        else:
            require(np.array_equal(owners, original), "different receiver owner")
        scan = np.argsort(self.address[loc], kind="stable")
        _take(
            slots[scan],
            take[scan],
            self.address[loc][scan],
            entries,
            self.b.index.ravel(),
            self.b.cut_off,
            self.b.cuts,
            self.b.whole,
            self.sites,
            fields["cut_off"],
            fields["code"],
            fields["signature"],
            fields["mass"],
            len(fields["moments"]),
            shift,
            self.offsets,
            self.alias,
        )


@njit(cache=True)
def _take(
    slots,
    rows,
    positions,
    entries,
    index,
    co,
    cuts,
    whole,
    sites,
    starts,
    code,
    signature,
    mass,
    n,
    shift,
    offsets,
    alias,
):
    for z in range(len(slots)):
        s = slots[z]
        src = entries[rows[z]]
        d = src[1] + positions[z] - src[3]
        draw = index[s]
        start = starts[d]
        if d < src[1] or d >= src[1] + src[2] or starts[d + 1] - start != co[draw + 1] - co[draw]:
            raise ValueError("different bridge count")
        for j in range(starts[d + 1] - start):
            key = code[start + j]
            a = signature[key]
            cut = cuts[co[draw] + j]
            for k in range(4, 24):
                if a[k] != cut[k] or (k >= 5 and a[k + 24] != whole[draw, k]):
                    raise ValueError("different ordered cut or parent")
            for k in range(8):
                if a[48 + k] != sites[draw, cut[k // 4], k % 4]:
                    raise ValueError("different physical roots")
            target = src[4] + mass[key]
            if target < 0 or target >= n:
                raise ValueError("moment outside projection")
            alias[offsets[s] + j] = shift + target


def _write(stage, role, views, parts, extra):
    require(all(v.done.all() and v.alias.min() >= 0 for v in views), "uncovered physical row")
    root = stage / role
    root.mkdir()
    source = np.unique(np.concatenate([v.alias for v in views]))
    moments = np.empty((len(source), 2, 32), np.uint8)
    ptr = 0
    for part in parts:
        lo, hi = np.searchsorted(source, [ptr, ptr + len(part)])
        for start in range(lo, hi, 65536):
            sl = slice(start, min(hi, start + 65536))
            moments[sl] = part[source[sl] - ptr]
        ptr += len(part)
    require(source[-1] < ptr, "missing signed moment source")
    files, supports = {}, {}

    def write(name, x):
        x.tofile(root / name)
        files[name] = data.sha(x)
        (root / name).chmod(0o444)

    write("moments", moments)
    for v in views:
        supports[v.name] = dict(
            axes=_axes(v.b), occurrences=len(v.alias), live=len(v.live), shape=list(v.b.index.shape)
        )
        for start in range(0, len(v.alias), 1 << 18):
            block = v.alias[start : start + (1 << 18)]
            loc = np.searchsorted(source, block)
            require(np.array_equal(source[loc], block), "lost moment address")
            block[:] = loc
        write(v.name, v.alias)
    doc = dict(
        binding=binding(role),
        views=supports,
        files=files,
        levels=len(moments),
        diagnostics=extra,
        process=usage.process(),
    )
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps(doc, indent=2))
    receipt.chmod(0o444)
    print(
        role,
        data.digest(receipt),
        len(moments),
        [len(v.alias) for v in views],
        extra,
        usage.process(),
        flush=True,
    )


def receiver(stage):
    b = ion_bridge.load("receiver")
    sites = rel_site_inputs.load("receiver")
    require(np.array_equal(sites.index, b.index) and sites.menu == b.menu, "different site order")
    fields, doc = trajectory_ladder_inputs.load("receiver", trajectory_ladder_plan.PIN)
    require(
        b.sha256 == doc["binding"]["bridge"] and b.menu == doc["binding"]["menu"],
        "different receiver projection",
    )
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    trajectory_ladder_plan.validate(
        fields["entry"], len(fields["hit_count"]), layout.scores, bank.off[bank.group]
    )
    positions = layout.scores[:-1, None] + b.sid[b.index] - bank.rep_start[bank.group, None]
    live = b.index > 0
    require(
        np.all(~live | ((positions >= layout.scores[:-1, None]) & (positions < layout.scores[1:, None]))),
        "different receiver placements",
    )
    out = View(b, "supplied", positions, sites.unique)
    out.read(fields, 0)
    _write(stage, "receiver", [out], [fields["moments"]], dict(checked=int(live.sum())))


def _raw(role, offset, menus):
    result = []
    views = observed_physical_resolve.load(role)
    doc = path_archive._receipt(
        observed_two_channel_issue.ROOT,
        observed_two_channel_release.PIN,
        observed_two_channel_issue.binding(),
    )
    for policy in POLICIES:
        v = views[policy]
        signed = doc["reports"][role]["axes"][policy]
        require(signed == observed_two_channel_issue._axes(v, role, policy), "changed virtual placements")
        menu = menus[role][policy]
        require(np.array_equal(v.sid[v.source.index], menu.sid), "wrong raw literal order")
        positions = menu.positions.ravel()[v.position] + offset
        result.append(View(v, policy, positions, v.sites))
    return result


@njit(cache=True, inline="always")
def _hash(owner, order, p, q, x, y, mask):
    h = np.uint64(owner + 1)
    for v in (np.uint64(order), p, q, x, y):
        h = (h ^ v) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(28)
    return np.int64(h) & mask


@njit(cache=True)
def _book(owners, key, capacity):
    # A secondary index of desired parent formulas avoids visiting large
    # irrelevant inventories. The full key includes both oriented words.
    by_parent = np.full(capacity, -1, np.int32)
    by_key = np.full(capacity, -1, np.int32)
    mask = capacity - 1
    for i in range(len(owners)):
        p, q = key[i, 4], key[i, 5]
        at = _hash(owners[i], 0, p, q, np.uint64(0), np.uint64(0), mask)
        while by_parent[at] >= 0:
            j = by_parent[at]
            if owners[i] == owners[j] and p == key[j, 4] and q == key[j, 5]:
                break
            at = (at + 1) & mask
        by_parent[at] = i
        at = _hash(owners[i], key[i, 0] >> np.uint64(32), p, q, key[i, 1], key[i, 2], mask)
        while by_key[at] >= 0:
            at = (at + 1) & mask
        by_key[at] = i
    return by_parent, by_key


@njit(cache=True)
def _recover(
    entries, starts, code, signature, mass, n, shift, profile, owners, key, by_parent, by_key, found
):
    mask = len(by_parent) - 1
    for row in entries:
        owner = profile[row[0]]
        first, end = starts[row[1]], starts[row[1] + row[2]]
        if owner < 0 or end <= first:
            continue
        sig = code[first]
        p, q = signature[sig, 4], signature[sig, 5]
        at = _hash(owner, 0, p, q, np.uint64(0), np.uint64(0), mask)
        while by_parent[at] >= 0:
            j = by_parent[at]
            if owner == owners[j] and p == key[j, 4] and q == key[j, 5]:
                break
            at = (at + 1) & mask
        if by_parent[at] < 0:
            continue
        for t in range(first, end):
            sig = code[t]
            s = signature[sig]
            x, y = s[1], s[2]
            order = (s[0] >> np.uint64(32)) & np.uint64(255)
            at = _hash(owner, order, p, q, x, y, mask)
            while by_key[at] >= 0:
                j = by_key[at]
                if (
                    owners[j] == owner
                    and p == key[j, 4]
                    and q == key[j, 5]
                    and s[4] == p
                    and s[5] == q
                    and key[j, 0] >> np.uint64(32) == order
                    and x == key[j, 1]
                    and y == key[j, 2]
                ):
                    address = row[4] + mass[sig]
                    if address < 0 or address >= n:
                        raise ValueError("raw moment interval overflow")
                    found[j] = address + shift
                    break
                at = (at + 1) & mask


class Historical:
    def __init__(self, ions):
        b = ion_bridge_live.load()
        self.view = View(b, "supplied")
        names = {k: q for q, k in enumerate(path_ladder_census.owners(b.values))}
        require(len(names) == len(b.values), "ambiguous historical ownership")
        self.profile = np.array([names.get(k, -1) for k in path_ladder_census.owners(ions)], np.int32)
        require(np.all(np.isin(np.arange(len(names)), self.profile)), "missing historical spectrum")
        # Same-scan subtraction preserves every field used by _pairs and
        # _moments. Carrier itself cancels, but must be constant per scan.
        for peaks in b.values:
            for scan in np.unique(peaks[peaks[:, 0] > 0, 5]):
                require(
                    len(np.unique(peaks[(peaks[:, 0] > 0) & (peaks[:, 5] == scan), 6])) == 1,
                    "incoherent historical adduct",
                )
        seq, owners = [], []
        total = 0
        for q in range(len(b.index)):
            alias, signatures = trajectory_ladder_marks.fit_groups(b, q)
            first = self.view.offsets[q * b.index.shape[1]]
            self.view.alias[first : first + len(alias)] = alias + total
            seq.append(signatures)
            owners.append(np.full(len(signatures), q, np.int32))
            total += len(signatures)
        self.view.done[:] = True
        self.keys = np.concatenate(seq)
        self.owners = np.concatenate(owners)
        self.found = np.full(total, -1, np.int32)
        self.book = _book(self.owners, self.keys.view(np.uint64), 1 << (2 * total - 1).bit_length())

    def read(self, fields, shift):
        _recover(
            fields["entry"],
            fields["cut_off"],
            fields["code"],
            fields["signature"].view(np.uint64),
            fields["mass"],
            len(fields["moments"]),
            shift,
            self.profile,
            self.owners,
            self.keys.view(np.uint64),
            *self.book,
            self.found,
        )

    def finish(self, stage, parts, total):
        novel = np.flatnonzero(self.found < 0)
        self.found[novel] = total + np.arange(len(novel), dtype=np.int32)
        additions = np.empty((len(novel), 2, 32), np.uint8)
        start = np.searchsorted(self.owners[novel], np.arange(len(self.view.b.index) + 1))
        for q in np.flatnonzero(np.diff(start)):
            take = slice(start[q], start[q + 1])
            additions[take], _ = trajectory_ladder_marks.moments(
                self.keys[novel[take]], self.view.b.values[q]
            )
        alias = self.view.alias
        require(np.all(alias >= 0) and np.all(self.found >= 0), "unfilled historical cuts")
        count = int((self.found[alias] >= total).sum())
        alias[:] = self.found[alias]
        _write(
            stage, "historical", [self.view], [*parts, additions], dict(missing=len(novel), new_cuts=count)
        )


def observed(stage):
    source = trajectory_ladder_raw_archive
    doc, ions = source.load(path_ladder_census.SOURCE)
    history = Historical(ions)
    menus, _ = observed_physical_products.menus()
    plans = {}
    offset = 0
    for role in RAW:
        plans[role] = _raw(role, offset, menus)
        offset += source.source.ROLES[role]
    parts = []
    total = 0
    for i in range(len(doc["shards"])):
        fields, *_ = source.shard(doc, i)
        for views in plans.values():
            for v in views:
                v.read(fields, total, profiles=ions)
        history.read(fields, total)
        print(
            "shard",
            i,
            "historical groups",
            int((history.found >= 0).sum()),
            len(history.found),
            usage.process(),
            flush=True,
        )
        parts.append(fields["moments"])
        total += len(parts[-1])
        del fields
    for role in RAW:
        _write(stage, role, plans[role], parts, {})
    history.finish(stage, parts, total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("receiver", "observed"))
    mode = p.parse_args().mode
    run, roles = (receiver, ("receiver",)) if mode == "receiver" else (observed, (*RAW, "historical"))
    started = perf_counter()
    ROOT.mkdir(exist_ok=True, parents=True)
    require(all(not (ROOT / r).exists() for r in roles), "existing moment release")
    proof = [binding(role) for role in roles]
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        run(stage)
        require(proof == [binding(role) for role in roles], "changed issuer")
        for role in roles:
            (stage / role).rename(ROOT / role)
    print("elapsed", perf_counter() - started, scope.report())


if __name__ == "__main__":
    main()
