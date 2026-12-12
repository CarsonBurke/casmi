"""Attach sealed neutral transitions and multiplicities to new exposed offers only.

The physical archive is indexed by raw position, not by post-admission rank.
Match positions to the exact pre-existing scan carrier and ordered fragments.
No spectra are inferred from the answer or repeated from another owner.
"""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import deployment_regate_geometry as geometry
from scripts.discovery import deployment_regate_support as support
from scripts.discovery import (
    path_archive,
    path_context_deploy,
    path_ladder_census,
    path_ladder_virtual,
    rel_issue,
)
from scripts.discovery import path_context_deploy_issue as deployed
from scripts.discovery import path_ladder_issue as ladder
from scripts.discovery import path_primary_issue as primary
from scripts.discovery import trajectory_ladder_raw_archive as raw
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_deployment_regate_reader_20261212")
CONTEXT = ROOT / "context"
ROLES = support.ROLES
ARMS = support.ARMS
POLICIES = support.POLICIES
ALL = (support.issuer.ORIGINAL, *ARMS)


def binding(pin):
    require(
        tuple(raw.source.ROLES) == ROLES == tuple(support.SIZES)
        and geometry.ROOT.resolve() == geometry.ROOT.absolute()
        and digest(geometry.ROOT / "receipt.json") == pin,
        "unrecognized projected support",
    )
    modules = (
        support,
        support.issuer,
        geometry,
        path_archive,
        path_context_deploy,
        deployed,
        ladder,
        primary,
        raw,
        path_ladder_virtual,
        deployed.trajectory_site_deploy_inputs,
    )
    return dict(
        schema="casmi.deployment.regate.context.v1",
        deployment_only=True,
        allow_promotion=False,
        allow_evaluation=False,
        roles=list(ROLES),
        policy=list(POLICIES),
        order=support.ORDER,
        geometry=pin,
        geometry_binding=geometry.binding(),
        primary=path_ladder_virtual.PRIMARY,
        supplement=path_context_deploy.PIN,
        raw=path_ladder_census.SOURCE,
        issuer=digest(__file__),
        sources={m.__name__: digest(m.__file__) for m in modules},
    )


def positions(orders, owner, slot, addresses, sentinel, sid):
    """Join addresses from the original menu and mark duplicates only after exact agreement."""
    rows, cols = np.nonzero(slot >= 0)
    n = len(rows)
    require(
        np.array_equal(slot[rows, cols], np.arange(n))
        and sid.shape == slot.shape
        and np.array_equal(sid >= 0, slot >= 0)
        and len(sentinel) == sum(support.SIZES.values()),
        "wrong coverage of requested pairs",
    )
    raw_pos = np.full(n, -1, np.int32)
    entered = owner[rows]
    words = sid[rows, cols]
    offset = start = 0
    for role in ROLES:
        end = start + support.SIZES[role]
        origin = orders[role][ALL[0]][0]["products"]
        control = sentinel[start:end, None]
        require(np.array_equal(control >= 0, origin.valid[:, :1]), "different control coverage")
        pairs = [(origin, control)]
        pairs.extend(
            (orders[role][model][0][policy], addresses[role][model][policy])
            for model in ARMS
            for policy in POLICIES
        )
        for m, a in pairs:
            i, j = np.nonzero(a >= 0)
            request = a[i, j]
            p = m.positions[i, j].astype(np.int64)
            require(
                (p >= 0).all()
                and (p < raw.source.ROLES[role]).all()
                and len(np.unique(request)) == len(request)
                and np.array_equal(entered[request], i + start)
                and np.array_equal(words[request], m.sid[i, j])
                and ((raw_pos[request] == -1) | (raw_pos[request] == p + offset)).all(),
                "crossed molecule, measurement or untruncated rank",
            )
            raw_pos[request] = p + offset
        start = end
        offset += raw.source.ROLES[role]
    require((raw_pos >= 0).all() and len(np.unique(raw_pos)) == n, "unassigned or duplicate offer")
    return np.where(slot >= 0, raw_pos[slot], -1)


def compact(aliases, parts):
    """Keep one 64-byte measurement per referenced archive address."""
    keys, index = np.unique(aliases, return_inverse=True)
    require(keys[0] >= 0 and keys[-1] < sum(map(len, parts)), "missing transition signature")
    moments = np.empty((len(keys), 2, 32), np.uint8)
    ptr = 0
    for part in parts:
        lo, hi = np.searchsorted(keys, [ptr, ptr + len(part)])
        for start in range(lo, hi, 65536):
            sub = slice(start, min(hi, start + 65536))
            moments[sub] = part[keys[sub] - ptr]
        ptr += len(part)
    return index.astype(np.int32), moments


def transitions(v, pos):
    doc, profiles = raw.load(path_ladder_census.SOURCE)
    view = ladder.View(v, "union", pos.ravel()[v.position], v.sites)
    parts = []
    offset = 0
    for i in range(len(doc["shards"])):
        fields = raw.shard(doc, i)[0]
        view.read(fields, offset, profiles=profiles)
        parts.append(fields["moments"])
        offset += len(parts[-1])
    require(view.done.all() and len(view.alias) > 0, "incomplete measured archive")
    return compact(view.alias, parts)


def supplement():
    """Restore just K1 drawing order. No deployments, labels or training masks."""
    coords = deployed.trajectory_site_deploy_inputs
    pin = deployed.deployment_offsets.receipt(deployed.deployment_repeat.PATH)["binding"]["coordinates"]
    doc = coords._doc(deployed.deployment_coordinates.ROOT, pin)
    menu = doc["binding"]["menu"]
    require(doc["binding"] == deployed.deployment_coordinates.binding(menu), "changed B4 geometry")
    order = coords._doc(deployed.deployment_menu.ROOT, menu)
    packet = rel_issue._read(deployed.deployment_menu.ROOT / "menu.npz", order["sha256"], 90 << 20)
    with np.load(io.BytesIO(packet), allow_pickle=False) as f:
        sid, index = deployed.rel_site_inputs._partition(f["sid"])
    require(sha(sid) == doc["sid"] and sha(index) == doc["index"], "wrong B4 physical order")
    spec = deployed.deployment_coordinates.layout(len(sid), index.size, doc["stats"])
    fields = coords._columns(
        deployed.deployment_coordinates.ROOT, doc["files"], spec, ("whole", "cut_off", "cuts")
    )
    original = deployed._geometry(SimpleNamespace(sid=sid, **fields))
    directory = deployed.ROOT / "issue"
    record = path_archive._receipt(directory, path_context_deploy.PIN, deployed.binding())
    files = path_archive._columns("deploy", directory, deployed.layout(record), record["files"])
    return original, next(c for c in files if c.path.name == "count").read()[0]


def counts(v):
    """Consume only molecular counts from older drawing dictionaries, including the B4 issue."""
    current = deployed._geometry(v)
    record = path_archive._receipt(primary.ROOT, path_ladder_virtual.PRIMARY, primary.binding())
    spec = {k: ("u1", (w["cuts"],)) for k, w in record["roles"].items()}
    columns = path_archive._columns("count", primary.ROOT, spec, record["files"])
    out = np.zeros(len(current.cut), np.uint8)
    known = np.zeros(len(current.sid), bool)
    reused = {}
    for name in (*primary.CATALOGUE, "supplement"):
        if name == "supplement":
            old, codes = supplement()
        else:
            if name in ROLES:
                old = deployed._geometry(deployed.trajectory_site_deploy_inputs.prior_raw(name))
            else:
                old = primary._geometry(name)
            codes = next(c for c in columns if c.path.name == name).read()[0]
        require(len(codes) == len(old.cut), "changed source count geometry")
        reused[name] = primary._reuse(old, current, codes, out, known)
        del old, codes
    n = len(current.sid)
    with ThreadPoolExecutor(grant()) as pool:
        jobs = [
            pool.submit(primary._counts, current, known, j, min(n, j + 32768), out)
            for j in range(1, n, 32768)
        ]
        for job in jobs:
            job.result()
    require((out > 0).all() and known.sum() == sum(reused.values()), "incomplete primary coverage")
    verified = primary.verify(
        current, out, np.unique(np.r_[np.linspace(1, n - 1, 256, dtype=int), np.diff(current.off).argmax()])
    )
    return out, dict(reused=reused, measured=n - 1 - int(known.sum()), verified=verified)


def publish(path, proof, arrays, **metadata):
    require(not path.exists() and path.absolute() == path.resolve(), "occupied or aliased release")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        stage.mkdir()
        f = stage / "payload.npz"
        np.savez(f, **arrays)
        f.chmod(0o444)
        record = dict(binding=proof, sha=digest(f), size=f.stat().st_size, **metadata)
        p = stage / "receipt.json"
        p.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
        p.chmod(0o444)
        pin = digest(p)
        stage.rename(path)
    print(path, pin, record["size"], usage.process(), flush=True)


def receipt(path, pin, *, limit=2 << 20):
    require(path.resolve() == path.absolute(), "aliased release")
    return json.loads(rel_issue._read(path / "receipt.json", pin, limit))


def packet(path, doc):
    p = path / "payload.npz"
    require(
        p.is_file() and not p.is_symlink() and p.stat().st_size == doc["size"] and digest(p) == doc["sha"],
        "changed projected release",
    )
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def axes(v, owner, slot, sentinel):
    return dict(
        ions=sha(v.values),
        sid=sha(v.sid),
        index=sha(v.index),
        owner=sha(owner),
        slot=sha(slot),
        controls=sha(sentinel),
    )


def run(pin, scope):
    start = perf_counter()
    proof = binding(pin)
    require(not CONTEXT.exists(), "already published")
    v, k, owner, slot, address, audit = geometry.load(pin)
    del k, audit["topology"]
    orders, _ = support.issuer.load(support.ORDER)
    pos = positions(orders, owner, slot, address, audit["sentinel"], v.sid[v.source.index])
    del orders
    staged = perf_counter()
    print("read", staged - start, usage.process(), flush=True)
    alias, moments = transitions(v, pos)
    selected = perf_counter()
    print("selected", len(alias), len(moments), selected - staged, usage.process(), flush=True)
    count, result = counts(v)
    end = perf_counter()
    elapsed = dict(load=staged - start, select=selected - staged, primary=end - selected)
    print("primary", result, elapsed, usage.process(), flush=True)
    require(proof == binding(pin), "changed physical sources")
    publish(
        CONTEXT,
        proof,
        dict(alias=alias, moments=moments, count=count),
        axes=axes(v, owner, slot, audit["sentinel"]),
        transitions=[len(alias), len(moments)],
        primary=result,
        seconds=elapsed,
        costs=scope.report(),
    )


def load(pin):
    doc = receipt(CONTEXT, pin)
    upstream = doc["binding"]["geometry"]
    require(binding(upstream) == doc["binding"], "changed observation lineage")
    v, k, owner, slot, address, audit = geometry.load(upstream)
    require(axes(v, owner, slot, audit["sentinel"]) == doc["axes"], "changed physical axis")
    fields = packet(CONTEXT, doc)
    a, m, c = fields["alias"], fields["moments"], fields["count"]
    require(
        a.shape == (int(np.diff(v.cut_off)[v.index].sum()),)
        and a.dtype == np.int32
        and a.min() == 0
        and a.max() == len(m) - 1
        and m.dtype == np.uint8
        and m.shape == (len(m), 2, 32)
        and c.shape == (len(v.cuts),)
        and c.dtype == np.uint8
        and c.min() >= 1,
        "invalid measured observations",
    )
    return v, k, owner, slot, address, audit, fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry")
    with usage.Scope() as scope:
        run(parser.parse_args().geometry, scope)
    print(scope.report(), flush=True)
