"""Build fresh 40125 proposal layouts on the two signed, exposed roles without answers."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import observed_geometry_novel as novel
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_writer_joint as joint
from scripts.discovery import observed_writer_release as release
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

CATALOGUE = "2a656a7a19485fbac23e72c71177e235badf04a8ae493cd78f0b5e525a380a9f"
STAGES = ("c", "w")


def catalogue(role):
    require(role in io.ROLES, "exposed acquisition roles only")
    record = json.loads(checked(io.ROOT / "catalogue.json", CATALOGUE).read_bytes())
    require(record["control"] == io.CONTROL and not record["promotion"], "wrong control")
    ref = record["reports"][role]
    x = io.load(io.ROOT / role / "catalogue.npz", ref["payload"])
    require(sha(x.owners) == ref["owners"] and sha(x.values) == ref["values"], "wrong raw order")
    return x, record["settings"]


def proposals(role, owners, c_pin, w_pin):
    from scripts.discovery import observed_writer_c_issue as completion
    from scripts.discovery import observed_writer_w_issue as parent

    root = completion.ROOT / role
    doc = completion.read(root, "rank", role, c_pin)
    require(doc["query"] == release.PINS[io.ROLES] and doc["owners"] == owners, "changed C authority")
    c = completion.load(root / "proposals.npz", doc["proposals"])
    root = parent.ROOT / "diagnostic"
    doc = parent.prior(root / "acquire.json", w_pin)
    require(
        tuple(doc["roles"]) == io.ROLES
        and doc["binding"] == release.PINS[io.ROLES]
        and doc["owners"][io.ROLES.index(role)] == owners,
        "changed W authority",
    )
    w = io.load(root / (role + ".npz"), doc["reports"][role]["sha256"])
    return c, w


def words(drawn):
    """Compact dictionary. Entry 0 is empty and the rest preserve exact renderer spelling."""
    labels = np.empty(len(drawn.selected) + 1, object)
    labels[0] = ""
    labels[drawn.index] = drawn.names
    require(np.array_equal(labels[drawn.index], drawn.names), "one drawing has multiple names")
    offsets = np.zeros(len(labels) + 1, np.int64)
    np.cumsum(np.fromiter(map(len, labels), np.int64, count=len(labels)), out=offsets[1:])
    return offsets, np.frombuffer("".join(labels).encode("ascii"), np.uint8)


def render(role, c_pin, w_pin):
    root = io.ROOT / role
    db, _ = catalogue(role)
    c, w = proposals(role, sha(db.owners), c_pin, w_pin)
    require(c.index.shape == w.index.shape == db.sid.shape == (len(db.owners), 128), "wrong slate")
    t = perf_counter()
    drawn = joint.drawings.render(*joint.merge(c, w), workers=grant())
    made = perf_counter()
    print(role, "rendered", len(drawn.selected), made - t, flush=True)
    sk = np.r_[np.uint64(0), joint.skeleton(drawn.columns)]
    alias, checks = joint.aliases(db.sid, db.shared, drawn, rank.witnesses, grant(), novel=sk)
    chosen = perf_counter()
    off, raw = words(drawn)
    payload = io.save(
        root / "support.npz",
        index=drawn.index,
        alias=alias,
        sk=sk,
        off=off,
        raw=raw,
        **{
            k + "_" + name: getattr(source, name)
            for k, source in zip(STAGES, (c, w), strict=True)
            for name in ("formula", "before", "native", "gain")
        },
    )
    graph = io.save(root / "columns.npz", **drawn.columns)
    return dict(
        c=c_pin,
        w=w_pin,
        support=payload,
        graph=graph,
        aliases=checks,
        drawings=len(drawn.selected),
        render_s=made - t,
        resolve_s=chosen - made,
        write_s=perf_counter() - chosen,
        offered=[int((x.index > 0).sum()) for x in (c, w)],
        valid=[int((x > 0).sum()) for x in np.split(drawn.index, 2, axis=1)],
    )


def read(role, stage, pin):
    require(role in io.ROLES, "unsupported data source")
    doc = json.loads(checked(io.ROOT / role / (stage + ".json"), pin).read_bytes())
    require(
        doc["role"] == role
        and doc["catalogue"] == CATALOGUE
        and not doc["promotion"]
        and doc["joint"] == digest(joint.__file__),
        "different proposal protocol",
    )
    return doc


def pack(root, key, inputs, pool):
    v, second, graph = inputs
    directed = novel.geometry.transitions(v, pool=pool)
    arrays = {}
    for name, obj in (("v", v), ("src", v.source), ("pair", second), ("graph", graph), ("marks", directed)):
        for field in fields(obj):
            value = getattr(obj, field.name)
            if isinstance(value, np.ndarray):
                arrays[name + "_" + field.name] = value
    path = root / (key + ".npz")
    return dict(
        payload=io.save(path, **arrays),
        size=path.stat().st_size,
        degree=int(graph.degree),
        active=int((v.source.index > 0).sum()),
        profiles=len(v.owner),
        positions=sha(v.position),
        primary=len(v.hits),
        secondary=len(second.hits),
    )


def unpack(root, key, ref):
    f = io.load(root / (key + ".npz"), ref["payload"])

    def parts(name):
        return {k.removeprefix(name + "_"): v for k, v in vars(f).items() if k.startswith(name + "_")}

    source = novel.physical.bridge.Inputs(**parts("src"), hit_off=None, hits=None, policy="generated")
    v = novel.physical.modal.Conditional(source, **parts("v"))
    require(
        sha(v.position) == ref["positions"]
        and len(v.owner) == ref["profiles"]
        and np.count_nonzero(source.index) == ref["active"],
        "changed physical positions",
    )
    return (
        v,
        novel.physical.secondary.Inputs(**parts("pair")),
        novel.geometry.Transitions(**parts("marks")),
        novel.geometry.Graph(**parts("graph"), degree=ref["degree"]),
    )


def geometry(role, pin):
    root = io.ROOT / role
    db, _ = catalogue(role)
    report = read(role, "render", pin)
    cols = io.load(root / "columns.npz", report["graph"])
    with np.load(checked(root / "support.npz", report["support"]), allow_pickle=False) as f:
        index = f["index"]
    drawings = joint.drawings.Result(vars(cols), index, index, np.arange(report["drawings"]))
    result = {}
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for i, name in enumerate(STAGES):
            t = perf_counter()
            block = joint.drawings.subset(drawings, slice(i * 128, (i + 1) * 128))
            inputs = novel.prepare(block.columns, block.index, db.values)
            mid = perf_counter()
            result[name] = pack(root, name, inputs, pool)
            result[name].update(prepare_s=mid - t, project_s=perf_counter() - mid)
            require(result[name]["active"] == report["valid"][i], "lost active positions")
            print(role, name, result[name], flush=True)
            del inputs, block
    return dict(render=pin, tiles=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("stage", choices=("render", "geometry"))
    parser.add_argument("pin")
    parser.add_argument("w", nargs="?")
    args = parser.parse_args()
    with usage.Scope() as scope:
        doc = render(args.role, args.pin, args.w) if args.stage == "render" else geometry(args.role, args.pin)
        io.publish(
            io.ROOT / args.role / (args.stage + ".json"),
            scope,
            role=args.role,
            catalogue=CATALOGUE,
            program=digest(__file__),
            joint=digest(joint.__file__),
            physical=digest(novel.__file__),
            **doc,
        )
