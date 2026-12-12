"""Score complete, jointly authenticated first- and second-boundary assignments."""

from __future__ import annotations

import argparse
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

HAZARD_FIT = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
HAZARD = "a10406d09a42577b323925895104ae74c3cbbdad60973e2d9747ff18b9750c6e"
POLICIES = ("full", "products")


def proof(run, fit):
    return dict(
        schema="observed.physical.direct.v1",
        publisher=data.digest(__file__),
        source=event.proof(run, fit),
        policies=list(POLICIES),
        geometry=observed_two_channel_release.PIN,
        projection=observed_two_channel_issue.binding(),
        controls=dict(hazard=HAZARD, fit=HAZARD_FIT, paired=event.PAIRED),
        allow_promotion=False,
    )


def compare(a, b, common):
    """Measure differences among all identical owner–structure pairs under independent batching."""
    require(
        a.shape == b.shape
        and a.shape[1:] == common.shape
        and common.dtype.kind == "i"
        and np.all((common >= -1) & (common < a.shape[-1])),
        "invalid shared addresses",
    )
    i, j = np.nonzero(common >= 0)
    diff = (b[:, i, j] - a[:, i, common[i, j]]).astype(float)
    return dict(
        shared=len(i),
        different=np.count_nonzero(diff, axis=1).tolist(),
        maximum=np.max(np.abs(diff), axis=1, initial=0.0).tolist(),
        rms=np.sqrt((diff**2).sum(1) / max(1, len(i))).tolist(),
    )


def project(run, nets, role, order, owner):
    t = perf_counter()
    both = resolve.load(role)
    require(tuple(both) == POLICIES, "missing complete virtual population")
    info = dict(load=perf_counter() - t)
    values = {}
    for policy in POLICIES:
        v = both.pop(policy)
        raw = v.source
        menu = order[policy]
        require(
            raw.role == role
            and raw.policy == policy
            and data.sha(raw.owners) == owner
            and np.array_equal(raw.sid[raw.index], menu.sid)
            and np.array_equal(raw.native, menu.native)
            and np.array_equal(raw.groups, menu.groups)
            and np.array_equal(raw.scores, menu.scores),
            "different complete path support",
        )
        z, stats = event.apply(run, nets, v, role, policy)
        values[policy] = event.unique(run, z)
        stats["reserved"] = torch.cuda.max_memory_reserved() / 2**30
        stats["allocated"] = torch.cuda.max_memory_allocated() / 2**30
        info[policy] = stats
        print(role, policy, stats, flush=True)
        del raw, v, z
    mapping = event.extension.alignment(order["full"], order["products"])
    info["shared"] = compare(values["full"], values["products"], mapping)
    return values, info


def publish(run, fit, scope):
    root = run.root / "issue"
    require(not root.exists() and not root.is_symlink(), "published physical paths")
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
        for role in event.ROLES:
            owner = source["reports"][role]["owners"]
            values, stats = project(run, nets, role, order[role], owner)
            path = stage / f"{role}.npz"
            np.savez(path, **values)
            reports[role] = dict(
                owners=owner,
                rows={k: data.sha(order[role][k].sid) for k in POLICIES},
                sha256=data.digest(path),
                bytes=path.stat().st_size,
                shape=list(values["full"].shape),
                steps=stats,
            )
            print(role, stats["shared"], flush=True)
            del values
        require(
            binding == proof(run, fit) and torch.are_deterministic_algorithms_enabled(),
            "path inputs or producer changed",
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
        "wrong complete physical issue",
    )
    doc = json.loads((root / "receipt.json").read_bytes())
    require(
        doc["binding"] == proof(run, fit) and tuple(doc["reports"]) == event.ROLES, "different path issue"
    )
    out = {}
    for role, r in doc["reports"].items():
        path = root / f"{role}.npz"
        require(
            not path.is_symlink() and path.stat().st_size == r["bytes"] and data.digest(path) == r["sha256"],
            "path response file mismatch",
        )
        with np.load(path, allow_pickle=False) as f:
            require(tuple(f.files) == POLICIES, "missing complete policy")
            out[role] = {k: f[k] for k in POLICIES}
        for x in out[role].values():
            require(
                list(x.shape) == r["shape"]
                and x.shape[0] == len(event.arms(run))
                and np.isfinite(x).all()
                and x.dtype == np.float32,
                "invalid complete correction",
            )
            x.flags.writeable = False
    return out, doc


def prices(run, fit, pin):
    effects, doc = load(run, fit, pin)
    previous, orders, proof = event.prices(event.trial("ion_hazard_issue"), HAZARD_FIT, HAZARD)
    out = {}
    for role, r in doc["reports"].items():
        require(r["owners"] == proof["reports"][role]["owners"], "wrong raw owners")
        out[role] = {}
        for name in POLICIES:
            x = orders[role][name]
            require(data.sha(x.sid) == r["rows"][name], "changed raw menu")
            delta = effects[role][name]
            event.physical.validate(delta, x.sid >= 0)
            old = previous[role][name]
            out[role][name] = dict(
                paired=old["paired"],
                hazard=old["environment"],
                **dict(zip(event.arms(run), x.scores[None] + delta, strict=True)),
            )
    return out, orders, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("fit")
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(event.trial(args.module), args.fit, scope)
