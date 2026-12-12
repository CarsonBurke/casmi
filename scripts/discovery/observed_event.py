"""Candidate-local scoring on the signed raw, early and product-reweighted menus."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    cleavage_fit,
    event_fit,
    observed_cleavage,
    observed_cleavage_issue,
    observed_physical_early,
    observed_physical_products_issue,
    refit_model,
    rel_reader_data,
)
from scripts.discovery import observed_context_physical as physical
from scripts.discovery import observed_physical_extend as extension
from scripts.discovery import observed_physical_products as products
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_event_20261212")
PAIRED = "9a80cf5f7dc930277907e374c32c2fa1b59dbe2ec20e087360acac8a494ecbac"
BASES = ("transfer", "joint", "full", "products")
POLICIES = ("late", "full", "products")
ROLES = physical.ROLES


class EventTable:
    """One immutable packed site axis for the same oriented physical cuts."""

    def __init__(self, virtual):
        base = observed_cleavage.adapter(virtual)
        self.store = base.store
        self.peaks = base.peaks
        self.cost = self.store.cost
        self.sites = rel_reader_data.upload(virtual.sites)

    batch = cleavage_fit.Table.batch


def trial(name):
    require(name.isidentifier() and not name.startswith("_"), "unknown event trial")
    mod = importlib.import_module("scripts.discovery." + name)
    return SimpleNamespace(
        TRAIN=mod.TRAIN,
        ARMS=mod.ARMS,
        PRIMARY=mod.PRIMARY,
        Table=getattr(mod, "EventTable", EventTable),
        corrections=mod.corrections,
        __file__=mod.__file__,
        DEPENDENCIES=getattr(mod, "DEPENDENCIES", ()),
        name=name,
        event_axes=getattr(mod, "EVENT_AXES", False),
        root=ROOT / name,
    )


def arms(run):
    names = tuple(k for k in run.ARMS if not k.endswith("_joint"))
    require(
        len(set(names)) == len(names) > 0 and run.PRIMARY[0] in names and "paired" not in names,
        "invalid physical alternatives",
    )
    return names


def unique(run, x):
    """A joint offset changes only the fixed price. Never silently mix different learned paths."""
    require(len(x) == len(run.ARMS), "missing event responses")
    values = dict(zip(run.ARMS, x, strict=True))
    for k, v in values.items():
        if k.endswith("_joint"):
            require(
                k[:-6] in values and np.array_equal(v, values[k[:-6]]), "offset-dependent physical increment"
            )
    return np.stack([values[k] for k in arms(run)])


def proof(run, fit):
    return dict(
        schema="observed.event.v1",
        publisher=data.digest(__file__),
        trial=run.name,
        physical=physical.binding(run, fit),
        arms=list(arms(run)),
        primary=list(run.PRIMARY),
        policies=list(POLICIES),
        bases=list(BASES),
        products=products.proof(),
        inputs=observed_physical_products_issue.INPUTS,
        control=PAIRED,
        controls={
            m.__name__: data.digest(m.__file__)
            for m in (observed_cleavage_issue, observed_physical_early, observed_physical_products_issue)
        },
        allow_promotion=False,
    )


def splice(computed, delta, prior, new, virtual):
    """The second overlay stores addresses into [full,late] for every owner."""
    require(
        prior.shape == new.sid.shape
        and prior.dtype.kind == "i"
        and np.all((prior >= -1) & (prior < computed.shape[2]))
        and np.array_equal(virtual.sid[virtual.source.index], extension.requested(new, prior)),
        "wrong addition or old address",
    )
    matched = np.take_along_axis(computed, np.maximum(prior, 0)[None], axis=2)
    shared = np.where(prior >= 0, np.arange(prior.shape[1]), -1)
    return physical.merge(matched, delta, shared, new.sid >= 0, virtual.source.index)


def apply(run, nets, virtual, role, policy):
    if run.event_axes:
        run = SimpleNamespace(**dict(vars(run), Table=partial(run.Table, role=role, policy=policy)))
    return physical.apply(run, nets, virtual)


def project(run, nets, role, menus, owner, first, second):
    virtual = physical.observed_bridge_channel_issue.load(role)
    source = virtual.source
    late, full, adjusted = (menus[k] for k in POLICIES)
    require(
        source.role == role
        and source.policy == "evidence"
        and data.sha(source.owners) == owner
        and np.array_equal(late.sid, source.sid[source.index])
        and np.array_equal(first[0], extension.alignment(late, full))
        and np.array_equal(second[0], products.recover(menus, adjusted)),
        "misaligned physical axes",
    )
    report = {}
    values, report["late"] = apply(run, nets, virtual, role, "late")
    old = unique(run, values)
    print(role, "profile", report["late"], flush=True)
    del values, source, virtual

    def additional(name, pair, previous):
        prior, v = pair
        delta, timing = apply(run, nets, v, role, name)
        result, audit = splice(previous, unique(run, delta), prior, menus[name], v)
        report[name] = dict(timing, audit=audit)
        return result

    early = additional("full", first, old)
    product = additional("products", second, np.concatenate((early, old), axis=2))
    return dict(late=old, full=early, products=product), report


def publish(run, fit, scope):
    root = run.root / "issue"
    require(not root.exists() and not root.is_symlink(), "existing physical release")
    binding = proof(run, fit)
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == binding["physical"]["workspace"], "wrong CUDA workspace"
    )
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event_fit.models(run.TRAIN, fit)
    first, old = extension.load(products.EXTENDED)
    second, new = products.load(observed_physical_products_issue.INPUTS)
    menus, source = products.menus()
    reports = {}
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        for role in ROLES:
            owner = source["reports"][role]["owners"]
            require(
                owner == old["reports"][role]["owners"] == new["reports"][role]["owners"],
                "different projection owners",
            )
            values, report = project(run, nets, role, menus[role], owner, first[role], second[role])
            path = stage / f"{role}.npz"
            np.savez(path, **values)
            reports[role] = dict(
                owners=owner,
                rows={k: data.sha(menus[role][k].sid) for k in POLICIES},
                sha256=data.digest(path),
                bytes=path.stat().st_size,
                shape=list(values["late"].shape),
                steps=report,
            )
            print(role, report, flush=True)
        require(
            binding == proof(run, fit) and torch.are_deterministic_algorithms_enabled(), "producer changed"
        )
        doc = dict(
            binding=binding,
            reports=reports,
            scope=scope.report(),
            usage=usage.process(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(root)
    print("issued", data.digest(root / "receipt.json"), doc["usage"], doc["scope"], doc["reserved_gib"])


def load(run, fit, pin):
    root = run.root / "issue"
    require(
        root.resolve() == root.absolute()
        and not root.is_symlink()
        and data.digest(root / "receipt.json") == pin,
        "wrong physical tape",
    )
    doc = json.loads((root / "receipt.json").read_bytes())
    require(doc["binding"] == proof(run, fit) and tuple(doc["reports"]) == ROLES, "changed event release")
    result = {}
    for role, r in doc["reports"].items():
        path = root / f"{role}.npz"
        require(
            not path.is_symlink() and path.stat().st_size == r["bytes"] and data.digest(path) == r["sha256"],
            "changed corrections",
        )
        with np.load(path, allow_pickle=False) as f:
            require(tuple(f.files) == POLICIES, "missing physical policy")
            result[role] = {k: f[k] for k in POLICIES}
        for x in result[role].values():
            require(
                list(x.shape) == r["shape"]
                and x.shape[0] == len(arms(run))
                and x.dtype == np.float32
                and np.isfinite(x).all(),
                "wrong correction shape",
            )
            x.flags.writeable = False
    return result, doc


def prices(run, fit, pin):
    """Replay every original baseline and physical control on identical positions."""
    effects, doc = load(run, fit, pin)
    late, _ = observed_cleavage_issue.load(extension.LATE)
    full, _ = observed_physical_early.load(products.SCORES)
    adjusted, _ = observed_physical_products_issue.load(PAIRED)
    menus, source = products.menus()
    out = {}
    for role, rep in doc["reports"].items():
        current = menus[role]
        old = late[role]
        require(
            rep["owners"] == source["reports"][role]["owners"]
            and all(data.sha(current[k].sid) == rep["rows"][k] for k in POLICIES)
            and np.array_equal(old.groups, current["late"].groups)
            and np.array_equal(full[role]["base"], current["full"].scores)
            and np.array_equal(adjusted[role]["base"], current["products"].scores)
            and np.array_equal(old.base[1] + old.effects[2, 1], full[role]["old"])
            and np.array_equal(full[role]["paired"], adjusted[role]["old"]),
            "broken raw score lineage",
        )
        baseline = dict(
            transfer=old.base[0],
            joint=old.base[1],
            full=current["full"].scores,
            products=current["products"].scores,
        )
        paired = dict(
            transfer=old.base[0] + old.effects[2, 1],
            joint=full[role]["old"],
            full=full[role]["paired"],
            products=adjusted[role]["paired"],
        )
        out[role] = {}
        for key in BASES:
            policy = key if key in POLICIES else "late"
            delta = effects[role][policy]
            physical.validate(delta, current[policy].sid >= 0)
            out[role][key] = dict(
                paired=paired[key], **dict(zip(arms(run), baseline[key][None] + delta, strict=True))
            )
    return out, menus, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module")
    p.add_argument("fit")
    args = p.parse_args()
    with usage.Scope() as scope:
        publish(trial(args.module), args.fit, scope)
