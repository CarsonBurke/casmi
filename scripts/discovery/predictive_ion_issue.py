"""Reinstall the released physical anchor, bind peak effects and seal held scores."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from casmi import usage
from scripts.discovery import list_calibration_issue as archive
from scripts.discovery import predictive_ion_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = fit.ROOT
io, inputs, physics = archive.io, archive.inputs, archive.physics
ARMS = fit.model.POLICIES
PAIRS = tuple(
    (k + "_" + mode, "external" if mode == "external" else "db")
    for k in ARMS
    for mode in ("db", "conditional", "external")
) + tuple(("predictive_external", k + "_external") for k in ("inclusive", "list", "solo"))


def anchor(net):
    witness, settings = physics.reader.state()
    state = net.state_dict()
    original = witness.state_dict()
    mismatch = {
        k: float((state[k].cpu().float() - v.float()).abs().max())
        for k, v in original.items()
        if not torch.equal(state[k].cpu(), v)
    }
    result = net.load_state_dict(original, strict=False)
    require(
        not result.unexpected_keys
        and all(
            k.startswith(("head.", "sensors.")) or k in ("evidence_scale", "count_scale")
            for k in result.missing_keys
        )
        and net.calibration() == settings,
        "incomplete scalar",
    )
    return settings, mismatch


def price(net, pack, db, scan, projection):
    parts = pack.read(net, "combined", native_bf16=True)
    require(np.array_equal(parts[0] + parts[1], db.absolute), "wrong anchor")
    error = float(np.max(np.abs(parts[3:].sum(0, dtype=np.float64) - parts[0])))
    require(error < 1e-3, "wrong direct likelihood")
    upload = fit.base.path_device._upload
    slope = (db.native.astype(float) * archive.writer.catalogue.BETA).astype(np.float32)
    # Chunk the ion comparisons to the 128 physical owners used during learning.
    outputs = {k: np.full(db.sid.shape, -np.inf, dtype=np.float64) for k in ARMS}
    for i in range(0, len(db.sid), fit.BATCH):
        rows = slice(i, i + fit.BATCH)
        prices = net.rank_all(
            upload(db.products[rows].astype(np.float32)),
            upload(slope[rows]),
            upload(parts[:, rows]),
            upload(db.groups[rows]),
            *(upload(projection[k][rows]) for k in ("packed", "environment", "public")),
            upload(db.values[rows]),
            upload(scan[rows].view(np.int16)).view(torch.bfloat16),
        )
        live = db.sid[rows] >= 0
        before = prices["scalar"].cpu().numpy().astype(float)
        require(np.array_equal(np.isfinite(before), live), "anchor membership")
        for k, z in outputs.items():
            after = prices[k].cpu().numpy().astype(float)
            z[rows][live] = db.prices[rows][live] + (after[live] - before[live])
    return outputs, error


@torch.no_grad()
def issue(pin):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong workspace")
    fit.base.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net = fit.base.event_fit.models(fit, pin)["shared"]
    settings, mismatch = anchor(net)
    tasks, joint, effects = archive.release()
    weights = archive.observed_early_table.load_weights()
    require(
        settings == effects["settings"] and weights[0] == archive.writer.catalogue.BETA,
        "different deployment",
    )
    bundle, _ = inputs.environmental.load()
    projected = {}
    for role in io.ROLES:
        db, _ = archive.writer.catalogue.catalogue(role, joint["reports"][role]["catalogue"])
        projected[role] = inputs.project(
            bundle,
            db.sid,
            getattr(bundle, "duplex_" + role),
            np.full(len(db.sid), 2, np.int32),
            np.broadcast_to(weights[-12:], (len(db.sid), 12)),
        )
    del bundle
    reports = {}
    for role in io.ROLES:
        db, _, p = archive.writer.sealed(role, inputs.ISSUE)
        record, fields = physics.scans.columns(role)
        scan = fields["features"].read()[0]
        require(
            sha(db.owners) == record["roster"]
            and sha(db.values) == record["values"]
            and sha(db.sid) == tasks[role]["db"]["sid"],
            "crossed acquisition",
        )
        v, pair, marks, g = archive.packs.unpack(archive.layout.ROOT / role, "db", tasks[role]["db"])
        require(
            np.array_equal(v.source.values, db.values)
            and np.array_equal(p.db[:, :128], np.where(db.sid >= 0, db.prices, -np.inf)),
            "wrong anchor geometry",
        )
        pack = physics.device.Pack(v, pair, scan, marks, g)
        result, error = price(net, pack, db, scan, projected[role])
        for k, z in result.items():
            archive.submit(p, z, k)
        reports[role] = dict(
            owners=sha(db.owners),
            sid=sha(db.sid),
            groups=sha(p.group),
            error=error,
            payload=io.save(ROOT / (role + ".npz"), **result),
        )
        print(role, reports[role], flush=True)
        del pack, v, pair, g, marks, db, p
    return dict(
        reports=reports,
        fit=pin,
        control=inputs.ISSUE,
        mismatch=mismatch,
        program=digest(__file__),
        archive=digest(archive.__file__),
        pairs=PAIRS,
        inputs=inputs.binding(),
        pricing=digest(archive.peak_reprice.__file__),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )


def restore(role, doc):
    require(
        doc["pairs"] == [list(x) for x in PAIRS]
        and doc["program"] == digest(__file__)
        and doc["archive"] == digest(archive.__file__)
        and doc["control"] == inputs.ISSUE
        and doc["pricing"] == digest(archive.peak_reprice.__file__)
        and doc["inputs"] == inputs.binding()
        and not doc["promotion"],
        "unbound predictions",
    )
    db, x, p = archive.writer.sealed(role, inputs.ISSUE)
    r = doc["reports"][role]
    require(
        sha(db.owners) == r["owners"] and sha(db.sid) == r["sid"] and sha(p.group) == r["groups"],
        "changed order",
    )
    result = io.load(ROOT / (role + ".npz"), r["payload"])
    prices = dict(db=p.db, external=p.external)
    for k in ARMS:
        prices.update(archive.submit(p, getattr(result, k), k))
    return db, x, p, prices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        io.publish(ROOT / "issue.json", scope, **issue(args.pin))
