"""Produce signed, ungraded contextual 40469 scalar prices in the caller's original slots."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import cross_scalar as prior
from scripts.discovery import observed_geometry_device as device
from scripts.discovery import observed_scalar_reference as reader
from scripts.discovery import observed_writer_control as graph
from scripts.discovery import path_scan_table as scans
from scripts.discovery.cross_scalar import ROLES, ROOT, inputs, io
from scripts.discovery.refit_model_data import digest, require, sha

WIDTH = 128


def addresses(x):
    """One measured witness per intersecting owner. All other shared prices are reused directly."""
    request = x.eligible & ~x.shared
    owners = np.flatnonzero(x.shared.any(1))
    request[owners, x.shared[owners].argmax(1)] = True
    owner, col = np.nonzero(request)
    count = request.sum(1)
    where = np.arange(len(owner)) - np.repeat(count.cumsum() - count, count)
    # Full 128-slot virtual tiles. Last tiles only pay for owners with an actual request.
    for i in range(0, int(count.max()), WIDTH):
        keep = (where >= i) & (where < i + WIDTH)
        dest = np.flatnonzero(count > i)
        local = np.full((len(dest), WIDTH), -1, np.int32)
        local[np.searchsorted(dest, owner[keep]), where[keep] - i] = col[keep]
        yield str(i // WIDTH), dest, local


def prepare(role, pin):
    root = ROOT / role
    d, x = prior.read(role, "prior", pin)
    db, settings = inputs.catalogue(ROLES[role])
    require(settings == d["settings"] and np.array_equal(x.owners, db.owners), "wrong query source")
    start = perf_counter()
    blocks = list(addresses(x))
    required = []
    for _, owner, col in blocks:
        i, j = np.nonzero(col >= 0)
        required.append(x.sid[owner[i], col[i, j]])
    union = np.unique(np.concatenate(required))
    require(union.min() >= 0, "invalid request")
    native = inputs.novel.physical.native
    columns = graph.reader.join(native.ordered(graph.mount.CATALOGUE / "graph", union, graph.GRAPH))
    require(len(columns["status"]) == len(union), "incomplete native graph release")
    print("graph", len(union), perf_counter() - start, flush=True)
    tiles = {}
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for (key, owner, slot), sid in zip(blocks, required, strict=True):
            t = perf_counter()
            unique, back = np.unique(sid, return_inverse=True)
            index = np.zeros_like(slot)
            index[slot >= 0] = back.ravel() + 1
            cols = inputs.joint.drawings.gather(columns, np.searchsorted(union, unique))
            v = inputs.novel.prepare(cols, index, db.values[owner])
            ref = inputs.pack(root, "g" + key, v, pool)
            require(ref["active"] == len(sid), "incomplete geometry")
            ref.update(slot=sha(slot), owner=sha(owner), sid=sha(sid), elapsed=perf_counter() - t)
            tiles[key] = ref
            print(key, ref, flush=True)
            del v, cols
    return dict(
        role=role,
        prior=pin,
        catalogue=inputs.CATALOGUE,
        tiles=tiles,
        program=digest(__file__),
        graph=graph.GRAPH,
        graph_count=len(union),
        graph_sid=sha(union),
        novel=digest(inputs.novel.__file__),
    )


def contextual(x, absolute, settings, mask):
    return prior.price(np.where(mask, x.groups, -1), x.native, x.base, absolute, settings)


def infer(role, pin):
    import torch

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "nonstandard GEMM")
    root = ROOT / role
    result = json.loads(checked(root / "geometry.json", pin).read_bytes())
    require(
        result["role"] == role
        and result["graph"] == graph.GRAPH
        and result["program"] == digest(__file__)
        and result["novel"] == digest(inputs.novel.__file__),
        "incorrect physical basis",
    )
    d, x = prior.read(role, "prior", result["prior"])
    db, settings = inputs.catalogue(ROLES[role])
    record, fields = scans.columns(ROLES[role])
    require(
        d["settings"] == settings
        and sha(db.owners) == record["roster"] == sha(x.owners)
        and sha(db.values) == record["values"],
        "different inputs",
    )
    scan = fields["features"].read()[0]
    reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    reports = {}
    absolute = x.absolute.copy()
    seen = np.zeros_like(x.eligible)
    deltas = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        todo = iter(addresses(x))

        def prefetch():
            task = next(todo, None)
            if task:
                key, owner, slot = task
                ref = result["tiles"][key]
                require(ref["slot"] == sha(slot) and ref["owner"] == sha(owner), "crossed request")
                return key, owner, slot, pool.submit(inputs.unpack, root, "g" + key, ref)

        current = prefetch()
        net, params = reader.state()
        net.cuda()
        require(net.calibration() == params == settings, "wrong network")
        while current:
            key, owner, slot, future = current
            t = perf_counter()
            v, pair, marks, g = future.result()
            del current, future
            current = prefetch()
            require(
                np.array_equal(v.source.values, db.values[owner])
                and np.array_equal(v.source.index > 0, slot >= 0),
                "crossed physical positions",
            )
            loaded = perf_counter()
            packed = device.Pack(v, pair, scan[owner], marks, g)
            staged = perf_counter()
            scores = packed.read(net, "combined", native_bf16=True)
            i, j = np.nonzero(slot >= 0)
            loc = (owner[i], slot[i, j])
            require(
                not seen[loc].any()
                and x.eligible[loc].all()
                and sha(x.sid[loc]) == result["tiles"][key]["sid"],
                "invalid delivery",
            )
            seen[loc] = True
            shared = x.shared[loc]
            new = scores[i, j]
            deltas.append((new - x.absolute[loc])[shared])
            absolute[loc] = np.where(shared, x.absolute[loc], new)
            reports[key] = dict(
                wait=loaded - t,
                pack=staged - loaded,
                infer=perf_counter() - staged,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
            print(key, reports[key], flush=True)
            del packed, v, pair, marks, g
    require(np.array_equal(seen | x.shared, x.eligible) and not absolute[~x.eligible].any(), "lost position")
    delta = np.abs(np.concatenate(deltas).astype(float))
    parity = dict(
        n=len(delta),
        maximum=float(delta.max(initial=0)),
        rms=np.sqrt(np.mean(delta**2)) if len(delta) else 0,
        over_1e4=int((delta > 0.0001).sum()),
    )
    print("control", parity, flush=True)
    require(len(delta) == x.shared.any(1).sum() and len(delta) > 0 and parity["rms"] < 0.02, "physical drift")
    exact = x.eligible & x.literal
    scalar = contextual(x, absolute, settings, exact)
    expanded = contextual(x, absolute, settings, x.eligible)
    payload = io.save(root / "scalar.npz", absolute=absolute, scalar=scalar, expanded_scalar=expanded)
    return dict(
        role=role,
        prior=result["prior"],
        geometry=pin,
        catalogue=inputs.CATALOGUE,
        program=digest(__file__),
        prior_module=digest(prior.__file__),
        fit=reader.FIT,
        model=digest(reader.__file__),
        device=digest(device.__file__),
        settings=settings,
        tiles=reports,
        sentinel=parity,
        counts=d["counts"],
        payload=payload,
        control=d["control"],
        scalar=sha(scalar),
        expanded=sha(expanded),
    )


def load(role, pin):
    seal, y = prior.read(role, "scalar", pin)
    d, x = prior.read(role, "prior", seal["prior"])
    require(
        seal["program"] == digest(__file__)
        and seal["prior_module"] == digest(prior.__file__) == d["producer"]
        and seal["fit"] == reader.FIT
        and d["correction"] == digest(prior.correction.__file__)
        and seal["settings"] == d["settings"] == reader.PARAMETERS,
        "changed reader",
    )
    exact = x.eligible & x.literal
    for mask, scores in ((exact, y.scalar), (x.eligible, y.expanded_scalar)):
        require(np.array_equal(contextual(x, y.absolute, seal["settings"], mask), scores), "altered score")
    return SimpleNamespace(
        owners=x.owners,
        member=x.member,
        eligible=exact,
        scalar=y.scalar,
        expanded=x.eligible,
        expanded_scalar=y.expanded_scalar,
        alias=x.alias,
        shared=x.shared,
        sid=x.sid,
        groups=x.groups,
        native=x.native,
        base=x.base,
        absolute=y.absolute,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("stage", choices=("geometry", "scalar"))
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run = prepare if args.stage == "geometry" else infer
        io.publish(ROOT / args.role / (args.stage + ".json"), scope, **run(args.role, args.pin))
