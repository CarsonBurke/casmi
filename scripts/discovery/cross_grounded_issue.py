"""Exact prospective crossed 41400 replay with signed control address checks."""

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_local_issue as local
from scripts.discovery import cross_grounded as io
from scripts.discovery import cross_grounded_build as build
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

endpoint = local.emitter
ROLE = io.ROLE


def reference(menu):
    arms = []
    for run, pin in io.REFERENCE.items():
        root = endpoint.issue.directory(run)
        doc = read_receipt(root / "receipt.json", pin)
        report = doc["reports"][ROLE]
        require(
            doc["run"] == run
            and doc["binding"] == endpoint.issue.binding()
            and doc["proof"]["fit"] == io.FIT
            and doc["proof"]["issuer"] == digest(endpoint.__file__)
            and report["identity"] == menu.identity(),
            "wrong reference",
        )
        raw = io.writer_balanced.load(root / (ROLE + ".npz"), report["payload"])
        require(np.array_equal(raw.eligible, menu.valid), "incomplete reference")
        arms.extend(getattr(raw, name).ravel() for name in endpoint.issue.ARMS)
    return np.stack(arms)


def table_for(geometry, p, n):
    data = vars(geometry).copy()
    names = data.pop("names")
    order = names.argsort()
    index = order[np.searchsorted(names[order], p.sid)]
    require(np.array_equal(names[index], p.sid) and len(names) == len(np.unique(index)), "wrong geometry")
    col, shape = build.menus.addresses(p.owner, n)
    loc = p.owner, col
    ids = np.zeros(shape, np.int32)
    ids[loc] = index + 1
    require(np.count_nonzero(ids) == len(p.owner), "lost score address")
    parts = {k: torch.tensor(a, device="cuda") for k, a in data.items()}
    bridge = build.bridges.BridgeTable(**{k: parts.pop(k) for k in build.bridges.BridgeTable._fields})
    g = build.graphs.GraphTable(index=torch.tensor(ids.ravel(), device="cuda"), **parts)
    return endpoint.reader.Inputs(g, bridge), SimpleNamespace(valid=ids != 0), loc


def restore(x, p, frozen, predicted):
    shared = p.original >= 0
    replay = p.run & shared
    require(replay.any() and np.isfinite(predicted).all(), "empty or invalid replay")
    scores = np.empty((len(io.ARMS), len(shared)), np.float32)
    scores[:, p.run] = predicted
    delta = abs(scores[:, replay] - frozen[:, p.original[replay]])
    err = dict(n=int(replay.sum()), max=delta.max(1).tolist(), mean=delta.mean(1).tolist())
    print("sentinels", err, flush=True)
    require(delta.max() < 0.1 and delta.mean(1).max() < 0.005, "sentinel drift")
    scores[:, shared] = frozen[:, p.original[shared]]
    out = SimpleNamespace(**io.axis(x))
    for name, arr in zip(io.ARMS, scores, strict=True):
        z = np.zeros(len(x.sid), np.float32)
        z[out.valid] = arr[p.restore]
        setattr(out, name, z)
    io.verify(x, out)
    return out, err


def binding(pin, literal):
    role = "exclusion" if literal is not None else ROLE
    return dict(
        role=role,
        literal=literal,
        adapter=digest(io.__file__),
        sid=io.cross_sid.PINS[role],
        geometry=pin,
        fit=io.FIT,
        reference=io.REFERENCE,
        scans=endpoint.base.scans.PINS[ROLE],
        code=[digest(m.__file__) for m in (build, local, endpoint, endpoint.emit, io.cross_sid)],
        program=digest(__file__),
    )


@torch.inference_mode()
def issue(pin, scope, literal=None):
    proof = binding(pin, literal)
    root = io.directory(proof["role"])
    doc = read_receipt(root / "geometry.json", pin)
    require(
        doc["binding"] == build.binding(literal)
        and not doc["allow_promotion"]
        and not doc["allow_evaluation"],
        "wrong graph release",
    )
    original = build.menus.products()[ROLE]
    x = io.cross_sid.load(proof["role"])
    prior = io.load(literal) if literal is not None else None
    p = build.plan(x, original, prior)
    frozen = reference(original)
    if prior is not None:
        frozen = np.concatenate([frozen, np.stack([getattr(prior, k) for k in io.ARMS])], axis=1)
    raw = endpoint.base.scans.load(ROLE)
    valid = x.member & x.allowed
    require(
        np.array_equal(raw.owners, x.owners) and (np.diff(raw.owner_offsets)[x.owner[valid]] > 0).all(),
        "wrong scan addresses",
    )
    endpoint.base.refit_model.configure()
    net = local.model(local.atom_grounded, io.FIT)
    geometry = io.writer_balanced.load(root / "geometry.npz", doc["payload"])
    table, menu, loc = table_for(geometry, p, len(raw))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        views = endpoint.emit.encode(net, raw)
        z = endpoint.predict(net, menu, views, table)
    require(np.isfinite(z).all() and not z[:, ~menu.valid].any(), "invalid padding")
    out, error = restore(x, p, frozen, z[:, loc[0], loc[1]])
    require(proof == binding(pin, literal) and doc["binding"] == build.binding(literal), "source drift")
    result = io.writer_balanced.save(root / "scores.npz", **vars(out))
    io.writer_balanced.publish(
        root / "issue.json",
        scope,
        **proof,
        payload=result,
        arms=list(io.ARMS),
        sentinels=error,
        owners=len(np.unique(x.owner[valid])),
        rows=len(valid),
        eligible=int(valid.sum()),
        shared=int((p.original >= 0).sum()),
        from_literal=int((p.original >= original.sid.size).sum()),
        run=len(p.sid),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    parser.add_argument("--literal")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.pin, scope, args.literal)
