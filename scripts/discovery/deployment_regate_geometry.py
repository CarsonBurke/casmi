"""Shared, label-free production diagnostic on previously exposed raw orders only.

The consumer restores virtual responses to `slot` order. Nonnegative menu
addresses index the dense ordered request array. Negative codes -2 through
-257 reference prior product and full corrections. -1 is padding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import deployment_regate_graph as graphs
from scripts.discovery import deployment_regate_support as support
from scripts.discovery import selection_depth_inputs as depth
from scripts.discovery import trajectory_ladder_raw_path as ladder
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = support.issuer.ROOT.parent / "geometry"
LADDER = "26799dc69a81653cdb02b5e3d17e0bf4e3d3ea70ce09a815e1b57a55658e562b"
ORDER = support.ORDER
ROLES = support.ROLES
ARMS = support.ARMS
POLICIES = support.POLICIES
WIDTH = support.WIDTH
portable = depth.portable
modal = portable.modal
secondary = portable.secondary
archive = depth.archive


def binding():
    require(
        depth.ROLES == ROLES == depth.old.ROLES == tuple(ladder.rank.ROLES) and support.issuer.MODELS == ARMS,
        "different roles or models",
    )
    return dict(
        schema="casmi.deployment.regate.geometry.v1",
        release=support.ORDER,
        roles=list(ROLES),
        arms=list(ARMS),
        policies=list(POLICIES),
        width=WIDTH,
        depth=support.DEPTH,
        projection=depth.binding(),
        roster=depth.old.existing.PIN,
        topology=graphs.PINS,
        ladder=LADDER,
        unused=depth.MOLECULES,
        sparse=depth.sparse.PIN,
        issuer=digest(__file__),
        deployment_only=True,
        allow_promotion=False,
        allow_evaluation=False,
        code={
            m.__name__: digest(m.__file__)
            for m in (
                support,
                support.issuer,
                graphs,
                graphs.archive,
                graphs.topology,
                graphs.observed_geometry,
                depth,
                depth.parity,
                depth.scan,
                depth.witness,
                depth.resolve,
                archive,
                ladder,
                portable,
                portable.native,
                portable.codec,
                modal,
                secondary,
            )
        },
    )


def selected(off, hits, isotope, rows):
    width, take = depth.parity.gather(off, rows)
    return width, hits[take], isotope[take]


def combine(parts):
    widths, hits, isotope = map(np.concatenate, zip(*parts, strict=True))
    require(widths.sum() == len(hits) == len(isotope) < 2**31, "invalid cached spans")
    return np.r_[np.int32(0), widths.cumsum(dtype=np.int32)], hits, isotope


class Reuse:
    """Remember compressed records only at requested positions. Every reuse carries a full input checksum."""

    def __init__(self, p):
        self.plan = p
        self.sites = graphs.Physical(np.unique(np.r_[np.int32(-1), p.sid]))
        self.values = np.empty((sum(support.SIZES.values()), 96, 16), np.float32)
        self.assignments = np.full(len(p.sid), -1, np.int32)
        self.k1 = []
        self.k2 = []
        self.parts = {}
        self.offset = 0
        self.scans = {}

    def add(self, name, v, k, ix, dest):
        require(
            len(ix) == len(dest)
            and len(np.unique(dest)) == len(dest)
            and np.array_equal(v.sid[v.index.ravel()[ix]], self.plan.sid[dest]),
            "crossed assignment",
        )
        if not len(dest):
            return
        take = self.assignments[dest] < 0
        dest, ix = dest[take], ix[take]
        if not len(dest):
            return
        require(name not in self.parts, "repeated assignment source")
        rows, cols = divmod(v.position.ravel()[ix], v.source.index.shape[1])
        signature = depth.signature(v, k, rows, cols)
        self.parts[name] = (dest, signature)
        self.assignments[dest] = self.offset + np.arange(len(dest), dtype=np.int32)
        self.offset += len(dest)
        self.k1.append(selected(v.hit_off, v.hits, v.isotope, ix))
        self.k2.append(selected(k.off, k.hits, k.isotope, ix))

    def original(self):
        early = depth.resolve.ext.load(depth.resolve.products.EXTENDED)[0]
        extra = depth.resolve.products.load(depth.resolve.PIN)[0]
        start = 0
        for role in ROLES:
            order = self.plan.original[role]
            generator = depth.archived(role, order, self.plan.roster[role], early.pop(role), extra.pop(role))
            policy, v, k = next(generator)
            generator.close()
            source = v.source
            doc, _ = depth.scan.columns(role)
            require(
                policy == "products"
                and doc["roster"] == self.plan.roster[role] == sha(source.owners)
                and sha(source.values) == doc["values"]
                and np.array_equal(source.sid[source.index], order[policy][0].sid),
                "unverified acquisition",
            )
            depth.scan._virtual(doc, v, role, policy)
            self.scans[role] = dict(roster=doc["roster"], values=doc["values"])
            end = start + len(source.values)
            self.values[start:end] = source.values
            controls = self.plan.sentinel[start:end]
            rows = np.flatnonzero(controls >= 0)
            self.add(role, v, k, depth.parity.flat(v, rows, np.zeros_like(rows)), controls[rows])
            self.sites.reuse(role, v, k, role=role)
            del v, k, source
            start = end
        require(
            start == len(self.values) and self.offset == int((self.plan.sentinel >= 0).sum()),
            "missing controls",
        )

    def measured(self, name, v, k, owner):
        require(
            len(owner) == len(v.source.index) and (owner >= 0).all() and (owner < len(self.values)).all(),
            "wrong reuse roster",
        )
        ix, dest = support.match(self.plan, v, owner)
        take = ix // v.index.shape[1]
        require(np.array_equal(owner[v.owner[take]], self.plan.owner[dest]), "crossed acquisition")
        self.add(name, v, k, ix, dest)
        self.sites.reuse(name, v, k)

    def extensions(self):
        v, k, owner, _, _ = depth.load(support.DEPTH)
        self.measured("adaptive", v, k, owner)
        del v, k
        v, k, owner, _ = depth.old.load(depth.sparse.PIN)
        self.measured("sparse", v, k, owner)
        del v, k
        v, k, _ = ladder.inputs(LADDER)
        self.measured("ladder", v, k, np.arange(len(self.values), dtype=np.int32))
        del v, k
        prior, doc = archive.sample.load(archive.PLAN)
        require(
            tuple(prior) == ROLES and all(doc["roles"][r]["owners"] == self.plan.roster[r] for r in ROLES),
            "changed unused roster",
        )
        v, k = archive.measured(depth.MOLECULES, prior)
        owner = np.concatenate([prior["history"]["q"], prior["prospective"]["q"] + support.SIZES["history"]])
        self.measured("unused", v, k, owner)

    def assign(self, owner, slot, one, two):
        needed = np.where(slot >= 0, self.plan.sid[slot], -1)
        index = np.searchsorted(one.sid, needed).astype(np.int32)
        require(np.array_equal(one.sid[index], needed), "missing requested molecule")
        source = portable.bridge.Inputs(
            **vars(one), index=index, values=self.values[owner], hit_off=None, hits=None
        )
        virtual, pos, ids, values, channel, heavy, shift, element = modal._profile(source)
        live = pos >= 0
        alias = np.full(ids.shape, -1, np.int32)
        alias[live] = self.assignments[slot.ravel()[pos[live]]]
        fresh = np.where(alias < 0, ids, 0)
        require(
            int((alias >= 0).sum()) == self.offset
            and np.count_nonzero(fresh) + self.offset == len(self.plan.sid),
            "incomplete assignment coverage",
        )
        off, hits, iso = depth.witness._stitch(
            alias.ravel(), combine(self.k1), modal._events(fresh, values, source, heavy, shift, element)
        )
        self.k1.clear()
        v = modal.Conditional(source, virtual, pos, ids, values, channel, heavy, iso, off, hits)
        require(np.array_equal(v.restore(v.index), index), "changed carrier order")
        extra = secondary._events(v, two, fresh)
        merged = depth.witness._stitch(alias.ravel(), combine(self.k2), extra)
        self.k2.clear()
        k = secondary._wrap(v, two, *merged)
        return v, k

    def verify(self, v, k, slot):
        rows, columns = np.nonzero(slot >= 0)
        result = {}
        for name, (dest, pin) in self.parts.items():
            require(
                depth.signature(v, k, rows[dest], columns[dest]) == pin, "mismatched cached evidence " + name
            )
            result[name] = dict(count=len(dest), witness=pin)
        return result


def projection(p):
    stamp = perf_counter()
    owner, slot = support.pack(p.owner)
    reuse = Reuse(p)
    reuse.original()
    reuse.extensions()
    source = perf_counter()
    print("Reused", {k: len(x[0]) for k, x in reuse.parts.items()}, source - stamp, flush=True)
    one, two, top = reuse.sites.assemble()
    geometry = perf_counter()
    print("Graph", reuse.sites.known, geometry - source, flush=True)
    v, k = reuse.assign(owner, slot, one, two)
    measured = perf_counter()
    witnesses = reuse.verify(v, k, slot)
    print("Assignments", len(v.index), len(v.hits), len(k.hits), measured - geometry, flush=True)
    metadata = dict(
        controls=witnesses,
        plan=p.report,
        scan=reuse.scans,
        rows=len(owner),
        requests=len(p.sid),
        sites=reuse.sites.known,
        ordered=sha(p.sid),
        degree=int(top.degree),
        words=len(top.words),
        spans=len(top.span),
        k1=len(v.hits),
        k2=len(k.hits),
        virtual=len(v.owner),
        recomputed=len(p.sid) - reuse.offset,
        seconds=dict(
            reuse=source - stamp,
            geometry=geometry - source,
            assignments=measured - geometry,
            verify=perf_counter() - measured,
        ),
    )
    arrays = dict(
        owner=owner, slot=slot, sentinel=p.sentinel, index=v.source.index, values=v.source.values, **vars(one)
    )
    arrays.update({"v_" + name: getattr(v, name) for name in depth.old.CHANNEL})
    arrays.update(
        {"k_" + name: getattr(k, name) for name in (*depth.witness.GEOMETRY, "off", "hits", "isotope")}
    )
    arrays.update({"graph_" + name: getattr(top, name) for name in ("index", "words", "span")})
    for role, arms in p.address.items():
        for arm, policies in arms.items():
            for policy, address in policies.items():
                arrays[f"{role}_{arm}_{policy}"] = address
    return arrays, metadata


def restore(arrays, report):
    """Recover shared orders with no need to load the two full catalogue tapes."""

    def columns(prefix, names):
        return {name: arrays[prefix + name] for name in names}

    base = portable.bridge.Inputs(
        **columns("", (*depth.old.DRAWING, "index", "values")), hit_off=None, hits=None
    )
    v = modal.Conditional(base, **columns("v_", depth.old.CHANNEL))
    two = depth.witness.k2.Inventory(**columns("k_", depth.witness.GEOMETRY))
    k = secondary._wrap(v, two, arrays["k_off"], arrays["k_hits"], arrays["k_isotope"])
    top = graphs.observed_geometry.Graph(
        **columns("graph_", ("index", "words", "span")), degree=report["degree"]
    )
    owner, slot, sentinel = arrays["owner"], arrays["slot"], arrays["sentinel"]
    n, count = sum(support.SIZES.values()), report["requests"]
    require(
        slot.shape == (len(owner), WIDTH) == base.index.shape
        and len(owner) == report["rows"]
        and len(sentinel) == n
        and np.all((owner >= 0) & (owner < n))
        and np.all(np.diff(owner) >= 0)
        and np.array_equal(v.restore(v.index), base.index)
        and np.array_equal(base.index > 0, slot >= 0)
        and (slot >= -1).all()
        and len(v.index) == report["virtual"]
        and len(v.hits) == report["k1"]
        and len(k.hits) == report["k2"]
        and len(top.index) == len(v.sid)
        and len(top.words) == report["words"]
        and len(top.span) == report["spans"]
        and np.array_equal(v.sid[:1], [-1])
        and np.all(np.diff(v.sid) > 0),
        "mismatched diagnostic axes",
    )
    rows, cols = np.nonzero(slot >= 0)
    issued = owner[rows]
    require(
        np.array_equal(slot[rows, cols], np.arange(count))
        and np.array_equal(np.flatnonzero(sentinel >= 0), np.unique(owner))
        and (sentinel >= -1).all()
        and (sentinel < count).all()
        and np.array_equal(issued[sentinel[sentinel >= 0]], np.flatnonzero(sentinel >= 0))
        and sha(v.sid[base.index[rows, cols]]) == report["ordered"],
        "crossed owner or assignment",
    )
    address = {}
    covered = np.zeros(count, bool)
    covered[sentinel[sentinel >= 0]] = True
    start = 0
    for role in ROLES:
        size = support.SIZES[role]
        address[role] = {}
        for arm in ARMS:
            address[role][arm] = {}
            for policy in POLICIES:
                addr = arrays[f"{role}_{arm}_{policy}"]
                take = addr >= 0
                require(
                    addr.shape == (size, WIDTH)
                    and addr.dtype == np.int32
                    and np.all((addr >= -1 - 2 * WIDTH) & (addr < count))
                    and np.array_equal(issued[addr[take]], start + np.nonzero(take)[0]),
                    "wrong original or new address",
                )
                covered[addr[take]] = True
                address[role][arm][policy] = addr
        start += size
    require(covered.all(), "orphaned request")
    return v, k, owner, slot, address, dict(report, topology=top, sentinel=sentinel)


def publish(arrays, report, proof):
    restore(arrays, report)
    require(binding() == proof, "changed code before publication")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "geometry"
        stage.mkdir()
        path = stage / "inputs.npz"
        np.savez(path, **arrays)
        path.chmod(0o400)
        doc = dict(binding=proof, audit=report, sha=digest(path), size=path.stat().st_size)
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        require(json.loads(receipt.read_bytes())["binding"] == proof, "unreadable contract")
        stage.rename(ROOT)
    print("Geometry", digest(ROOT / "receipt.json"), doc["size"], flush=True)


def load(pin):
    receipt = ROOT / "receipt.json"
    doc = json.loads(support.issuer.rel_issue._read(receipt, pin, 1 << 20))
    path = ROOT / "inputs.npz"
    stat = path.stat()
    require(
        ROOT.absolute() == ROOT.resolve()
        and not path.is_symlink()
        and stat.st_nlink == 1
        and not stat.st_mode & 0o222
        and doc["binding"] == binding()
        and stat.st_size == doc["size"]
        and digest(path) == doc["sha"],
        "changed diagnostic geometry",
    )
    with np.load(path, allow_pickle=False) as f:
        result = restore(f, doc["audit"])
    require(
        stat.st_ino == path.stat().st_ino and stat.st_ctime_ns == path.stat().st_ctime_ns,
        "changed geometry during load",
    )
    return result


def run(profile):
    stamp = perf_counter()
    with usage.Scope() as scope:
        proof = binding()
        require(not ROOT.exists() and ROOT.absolute() == ROOT.resolve(), "existing or indirect projection")
        p = support.plan().subset(13 if profile else 1)
        arrays, audit = projection(p)
        print(
            "Elements", sum(a.nbytes for a in arrays.values()), "seconds", perf_counter() - stamp, flush=True
        )
        if not profile:
            publish(arrays, audit, proof)
    print(usage.process(), scope.report(), perf_counter() - stamp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "build"))
    run(parser.parse_args().stage == "profile")
