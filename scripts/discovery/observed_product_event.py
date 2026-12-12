"""Issue a single raw products policy on both exposed acquisitions before grading."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_two_channel_issue, observed_two_channel_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

POLICY = "products"
PARENTS = (
    (
        "scan_marks_issue",
        "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882",
        "f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9",
        ("quality", "cross"),
    ),
    (
        "cross_formula_issue",
        "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25",
        "74bbc4e5e32483a196d05f5e141e7ceb2807decf4398b4da8446b1c396ed87cd",
        ("cross",),
    ),
)


def trial(name):
    run = event.trial(name)
    module = importlib.import_module("scripts.discovery." + name)
    run.COMPARISONS = module.COMPARISONS
    return run


def validate(run):
    arms, pairs = run.ARMS, run.COMPARISONS
    require(
        isinstance(arms, tuple)
        and all(isinstance(k, str) and k.isidentifier() for k in arms)
        and event.arms(run) == arms
        and {"quality", "cross"} <= set(arms)
        and isinstance(pairs, tuple)
        and all(isinstance(p, tuple) and len(p) == 2 and p[0] != p[1] and set(p) <= set(arms) for p in pairs)
        and len(set(map(frozenset, pairs))) == len(pairs)
        and run.PRIMARY in pairs
        and run.event_axes,
        "unregistered raw products comparison",
    )


def proof(run, fit):
    validate(run)
    require(len(fit) == 64, "missing products checkpoint")
    return dict(
        schema="observed.event.products.v1",
        publisher=data.digest(__file__),
        source=event.proof(run, fit),
        policy=POLICY,
        roles=list(event.ROLES),
        comparisons=list(map(list, run.COMPARISONS)),
        geometry=observed_two_channel_release.PIN,
        projection=observed_two_channel_issue.binding(),
        controls={k: [f, pin, list(arms)] for k, f, pin, arms in PARENTS},
        allow_promotion=False,
    )


def axes(menu):
    return {k: data.sha(getattr(menu, k)) for k in ("sid", "positions", "groups", "native", "scores")}


def project(role, order, owner, early, novel):
    """Keep the signed K2 dictionary axis while resolving only the products incidences."""
    require(role in event.ROLES, "unsupported raw product role")
    previous = resolve.initial.load(role)
    original = previous.source
    require(
        data.sha(original.owners) == owner
        and np.array_equal(original.sid[original.index], order["late"].sid),
        "changed owner or reference order",
    )
    layers = (previous, early[1], novel[1])
    mapping = resolve.addresses(layers, (early[0], novel[0]))[POLICY]
    m = order[POLICY]
    sid = np.unique(np.r_[-1, order["full"].sid.ravel(), m.sid.ravel()]).astype(np.int32)
    inventory = resolve.ext.inventory(sid, [v.source for v in layers])
    index = np.searchsorted(sid, m.sid).astype(np.int32)
    raw = resolve.bridge.Inputs(
        **vars(inventory),
        index=index,
        values=original.values,
        hit_off=None,
        hits=None,
        role=role,
        owners=original.owners,
        policy=POLICY,
        sha256=resolve.PIN,
        menu=resolve.products.PRODUCTS,
        scores=m.scores,
        native=m.native,
        groups=m.groups,
    )
    require(np.array_equal(raw.sid[index], m.sid), "different raw candidates")
    return resolve.resolve(m, raw, mapping, layers)


def inputs(order, source):
    """Read each shared drawing overlay once and release each shard as consumed."""
    early = resolve.ext.load(resolve.products.EXTENDED)[0]
    novel = resolve.products.load(resolve.PIN)[0]
    for role in event.ROLES:
        owner = source["reports"][role]["owners"]
        yield role, project(role, order[role], owner, early.pop(role), novel.pop(role))


def publish(run, fit, scope):
    root = run.root / "issue"
    require(not root.exists() and not root.is_symlink(), "existing raw products trial")
    binding = proof(run, fit)
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == binding["source"]["physical"]["workspace"],
        "wrong CUDA workspace",
    )
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event.event_fit.models(run.TRAIN, fit)
    order, source = event.products.menus()
    reports = {}
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        start = perf_counter()
        for role, v in inputs(order, source):
            prep = perf_counter() - start
            m = order[role][POLICY]
            z, stats = event.apply(run, nets, v, role, POLICY)
            event.physical.validate(z, m.sid >= 0)
            require(z.shape[0] == len(run.ARMS), "changed physical arm count")
            path = stage / f"{role}.npy"
            np.save(path, z, allow_pickle=False)
            reports[role] = dict(
                owners=data.sha(v.source.owners),
                rows={POLICY: data.sha(m.sid)},
                axes=axes(m),
                sha256=data.digest(path),
                bytes=path.stat().st_size,
                shape=list(z.shape),
                steps=dict(prep=prep, **stats),
            )
            print(role, reports[role]["steps"], flush=True)
            del v, z
            start = perf_counter()
        require(
            tuple(reports) == event.ROLES
            and binding == proof(run, fit)
            and torch.are_deterministic_algorithms_enabled(),
            "changed membership or producer",
        )
        doc = dict(
            binding=binding,
            reports=reports,
            scope=scope.report(),
            usage=usage.process(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2))
        stage.rename(root)
    print("issued", data.digest(root / "receipt.json"), doc["usage"], doc["scope"], doc["reserved_gib"])


def checked(path, digest):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
        "aliased product input",
    )
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == digest, "changed product input")
    return payload


def load(run, fit, pin):
    root = run.root / "issue"
    require(
        root.resolve() == root.absolute()
        and {p.name for p in root.iterdir()} == {"receipt.json", *(r + ".npy" for r in event.ROLES)},
        "incomplete product publication",
    )
    doc = json.loads(checked(root / "receipt.json", pin))
    require(
        doc["binding"] == proof(run, fit) and tuple(doc["reports"]) == event.ROLES,
        "wrong products lineage",
    )
    out = {}
    for role, r in doc["reports"].items():
        payload = checked(root / f"{role}.npy", r["sha256"])
        x = np.load(io.BytesIO(payload), allow_pickle=False)
        require(
            len(payload) == r["bytes"]
            and list(x.shape) == r["shape"]
            and x.ndim == 3
            and x.shape[0] == len(run.ARMS)
            and x.shape[2] == 128
            and x.dtype == np.float32
            and np.isfinite(x).all(),
            "wrong product scores",
        )
        x.flags.writeable = False
        out[role] = {POLICY: x}
    return out, doc


def prices(run, fit, pin, *, verify=None):
    effects, doc = load(run, fit, pin)
    if verify is not None:
        verify(run, effects, doc)
    order, source = event.products.menus()
    anchors, control = event.observed_physical_products_issue.load(event.PAIRED)
    out = {}
    for role, r in doc["reports"].items():
        m = order[role][POLICY]
        require(
            r["owners"] == source["reports"][role]["owners"] == control["reports"][role]["owners"]
            and r["axes"] == axes(m)
            and r["rows"][POLICY] == control["reports"][role]["support"] == r["axes"]["sid"]
            and np.array_equal(m.scores, anchors[role]["base"]),
            "wrong products addresses or base prices",
        )
        delta = effects[role][POLICY]
        event.physical.validate(delta, m.sid >= 0)
        values = dict(zip(run.ARMS, m.scores[None] + delta, strict=True))
        out[role] = {POLICY: dict(paired=anchors[role]["paired"], **values)}
    return out, {r: {POLICY: order[r][POLICY]} for r in event.ROLES}, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("fit")
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(trial(args.module), args.fit, scope)
