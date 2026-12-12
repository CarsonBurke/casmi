"""Issue calibrated scores on the frozen 41019 Duplex orders, before grade."""

from __future__ import annotations

import argparse
import json
import os
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import peak_reprice
from scripts.discovery import list_calibration_fit as fit
from scripts.discovery import observed_early_table
from scripts.discovery import peak_duplex_inputs as layout
from scripts.discovery import writer_balanced_inputs as packs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = fit.ROOT
inputs = fit.inputs
io = inputs.io
writer = layout.writer
physics = writer.physics
GEOMETRY = "b2e5b3e57a08621386796d3d132efcaf20aa28cb1366b8f5f79444b1af224361"
ARMS = (*fit.ARMS, "disabled")
PAIRS = tuple(
    (arm + "_" + scope, "external" if scope == "external" else "db")
    for arm in ARMS
    for scope in ("db", "conditional", "external")
) + (
    ("full_external", "restricted_external"),
    ("full_external", "disabled_external"),
    ("enriched_external", "full_external"),
)


def submit(p, z, arm):
    """A full database competition and a conditional replacement inside the database channel."""
    old = p.db[:, :128]
    good = np.isfinite(old)
    require(
        np.array_equal(good, np.isfinite(z)) and not np.isnan(z).any() and not np.isposinf(z).any(),
        "different membership",
    )
    change = np.zeros_like(old, dtype=np.float64)
    change[good] = z[good] - old[good]
    direct = p.db.copy()
    direct[:, :128] = z
    out = {arm + "_db": direct}
    for key, name in (("db", "conditional"), ("external", "external")):
        current = getattr(p, key)
        result = current.copy()
        require(np.array_equal(np.isfinite(current[:, :128]), good), "different database positions")
        result[:, :128] = peak_reprice.reprice(current[:, :128], p.group[:, :128], change)
        out[arm + "_" + name] = result
    return out


def release():
    path = checked(layout.ROOT / "geometry.json", GEOMETRY)
    tasks, joint, effects = layout.upstream()
    require(json.loads(path.read_bytes())["tiles"] == tasks and layout.PIN == inputs.ISSUE, "wrong geometry")
    return tasks, joint, effects


def pricing(net, m, parts, ctx, weighted):
    upload = fit.base.path_device._upload
    u = upload(weighted)
    p = upload(m.products.astype(np.float32))
    groups = upload(m.groups)
    axes = upload(parts)
    z = net.rank(p, u, axes, groups, *(upload(ctx[k]) for k in ("packed", "environment", "public")))
    base = net.price(p, u, axes[0] + axes[1], groups)
    density = m.base - m.products
    return z.cpu().numpy().astype(float) + density, base.cpu().numpy().astype(float) + density


@torch.no_grad()
def run(pin):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong workspace")
    fit.base.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    trained = fit.base.event_fit.models(fit, pin)
    witness, settings = physics.reader.state()
    witness = witness.eval().cuda()
    tasks, joint, effects = release()
    require(settings == effects["settings"], "wrong released scalar")
    public = observed_early_table.load_weights()
    require(public[0] == writer.catalogue.BETA, "wrong native slope")
    bundle, _ = inputs.environmental.load()
    projection = {}
    for role in io.ROLES:
        db, _ = writer.catalogue.catalogue(role, joint["reports"][role]["catalogue"])
        address = getattr(bundle, "duplex_" + role)
        projection[role] = inputs.project(
            bundle,
            db.sid,
            address,
            np.full(len(db.sid), 2, np.int32),
            np.broadcast_to(public[-12:], (len(db.sid), 12)),
        )
    del bundle
    reports = {}
    for role in io.ROLES:
        t = perf_counter()
        db, _, p = writer.sealed(role, inputs.ISSUE)
        record, fields = physics.scans.columns(role)
        scan = fields["features"].read()[0]
        require(
            sha(db.owners) == record["roster"]
            and sha(db.values) == record["values"]
            and sha(db.sid) == tasks[role]["db"]["sid"],
            "crossed measurements",
        )
        v, pair, marks, g = packs.unpack(layout.ROOT / role, "db", tasks[role]["db"])
        require(np.array_equal(v.source.values, db.values), "different scan")
        pack = physics.device.Pack(v, pair, scan, marks, g)
        staged = perf_counter()
        absolute = pack.read(witness, "combined", native_bf16=True)
        require(np.array_equal(absolute, db.absolute), "failed physical parity")
        require(np.array_equal(p.db[:, :128], np.where(db.sid >= 0, db.prices, -np.inf)), "changed baseline")
        slope = (db.native.astype(float) * writer.catalogue.BETA).astype(np.float32)
        result = {}
        for k, net in trained.items():
            parts = pack.read(net, "combined", native_bf16=True)
            z, base = pricing(net, db, parts, projection[role], slope)
            result[k] = z
            if k == "full":
                result["disabled"] = base
        require(set(result) == set(ARMS), "incomplete exposure")
        elapsed = perf_counter() - t
        for key, z in result.items():
            submit(p, z, key)
        reports[role] = dict(
            owners=sha(db.owners),
            sid=sha(db.sid),
            groups=sha(p.group),
            support=joint["reports"][role]["payload"],
            stage=staged - t,
            elapsed=elapsed,
            payload=io.save(ROOT / (role + ".npz"), **result),
        )
        print(role, reports[role], flush=True)
        del pack, v, pair, g, marks, db, p
    return dict(
        reports=reports,
        pairs=PAIRS,
        arms=ARMS,
        fit=pin,
        control=inputs.ISSUE,
        geometry=GEOMETRY,
        inputs=inputs.binding(),
        program=digest(__file__),
        reference=digest(physics.reader.__file__),
        device=digest(physics.device.__file__),
        pricing=digest(peak_reprice.__file__),
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def restore(role, doc):
    report = doc["reports"][role]
    require(
        doc["pairs"] == [list(x) for x in PAIRS]
        and tuple(doc["arms"]) == ARMS
        and doc["program"] == digest(__file__)
        and doc["pricing"] == digest(peak_reprice.__file__)
        and doc["control"] == inputs.ISSUE
        and doc["inputs"] == inputs.binding()
        and not doc["promotion"],
        "unbound prediction",
    )
    db, x, p = writer.sealed(role, inputs.ISSUE)
    require(
        sha(db.owners) == report["owners"]
        and sha(db.sid) == report["sid"]
        and sha(p.group) == report["groups"],
        "crossed support",
    )
    prices = io.load(ROOT / (role + ".npz"), report["payload"])
    out = dict(db=p.db, external=p.external)
    for name in ARMS:
        out.update(submit(p, getattr(prices, name), name))
    return db, x, p, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        io.publish(ROOT / "issue.json", scope, **run(args.pin))
