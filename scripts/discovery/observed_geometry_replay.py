"""Use isolated release modules and signed physical columns to check three independent responses."""

from __future__ import annotations

import io
import json
import os
import re
import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import (
    observed_geometry,
    observed_geometry_probe,
    observed_two_channel,
    path_ladder_issue,
    path_ladder_release,
    path_scan_table,
    trajectory_site_archive,
    trajectory_site_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_bundle import verified
from scripts.discovery.observed_geometry_isolated import ARCHIVE, ROOT
from scripts.discovery.refit_model_data import require

CONTROLS = {
    "factor": (
        "conditional_cleavage",
        "factor",
        "e26ff494cc581d145b9c49cca6fcf9d608655fc7a374b18f9646a71efad4495d",
        "629e99e3fe8573e783f63f12716e9f9b6c68d0ae4c7685030ff0ea1c3f7d1ef8",
    ),
    "geodesic": (
        "trajectory_site",
        "geodesic",
        "2e6af9ede669b2a94ffc6892d96e2a1525c1256a37de34c1784bd66a4b7b1b50",
        "0d3c923a707328bd192a6cb9627705f79ad49b1deb07a9b169fae284bc048a8c",
    ),
    "scan": (
        "scan_marks",
        "complete",
        "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882",
        "f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9",
    ),
}
ROLES = ("history", "prospective")


@contextmanager
def isolated(archive=ARCHIVE, filename="geometry.zip"):
    """Permit versioned and reference modules in one process. Only relocate import roots."""
    namespace = "_casmi_release"
    require(namespace not in sys.modules, "archive namespace already loaded")
    with TemporaryDirectory(dir=ROOT) as tmp:
        package = Path(tmp) / namespace
        package.mkdir()
        (package / "__init__.py").touch()
        with ZipFile(io.BytesIO(verified(ROOT / filename, archive))) as z:
            for name in z.namelist():
                path = package / name
                require(path.suffix == ".py" and path.resolve().is_relative_to(package), "foreign source")
                path.parent.mkdir(exist_ok=True, parents=True)
                src = z.read(name)
                require(not re.search(rb"(?m)^\s*import (casmi|scripts)\b", src), "unqualified import")
                path.write_bytes(re.sub(rb"(?m)^(\s*from )(casmi|scripts)\b", rb"\1_casmi_release.\2", src))

        def local(name):
            module = import_module(namespace + "." + name)
            require(Path(module.__file__).is_relative_to(package), "escaped package")
            return module

        sys.path.insert(0, tmp)
        try:
            yield local
        finally:
            sys.path.remove(tmp)
            for key in tuple(sys.modules):
                if key == namespace or key.startswith(namespace + "."):
                    del sys.modules[key]


def controls(local, plan):
    checks, networks = {}, {}
    for mode, (source, arm, fit, lock) in plan.items():
        trial = direct.event.trial(source + "_issue")
        position = direct.event.arms(trial).index(arm)
        outputs, meta = direct.load(trial, fit, lock)
        doc = direct.event.event_fit.verify(trial.TRAIN, fit)
        raw = verified(Path(doc["parent"]["artifact"]), doc["weights"])
        state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        require(tuple(state) == trial.TRAIN.ARMS, "different checkpoint layout")
        net = local("casmi.inverse." + source).Reader(arm)
        net.load_state_dict(state[arm], strict=True)
        networks[mode] = net.eval().cuda()
        checks[mode] = {
            role: (outputs[role]["products"][position].copy(), meta["reports"][role]) for role in ROLES
        }
        del outputs
    return networks, checks


def inputs(role):
    require(role in ROLES, "only exposed panels")
    v = direct.resolve.load(role)["products"]
    two = observed_two_channel.load(role, "products", bridge=v)
    scan = path_scan_table.columns(role)[1]["features"].read()[0]
    columns = path_ladder_issue.columns(role, "products", getattr(path_ladder_release, role.upper()), v)
    alias, moments = (x.read()[0] for x in columns)
    directed = observed_geometry.Transitions(observed_geometry_probe.primary(role), alias, moments)
    graph = trajectory_site_archive.opened(role, trajectory_site_fit.PINS[role])
    require(graph.sid == data.sha(v.sid), "changed physical axis")
    return v, two, scan, directed, graph


def discrepancy(master, actual, source):
    valid = source.index > 0

    def order(x):
        return np.argsort(-np.where(valid, source.scores + x, -np.inf), axis=1, kind="stable")[:, :25]

    moved = order(actual) != order(master)
    return dict(
        changed=int(np.count_nonzero(master != actual)),
        maximum=float(np.max(np.abs(master - actual))),
        firsts=int(np.count_nonzero(moved[:, 0])),
        positions=int(moved.sum()),
        sha=data.sha(actual),
    )


def replay(role, device, networks, checks):
    start = perf_counter()
    v, *fields = inputs(role)
    owners = data.sha(v.source.owners)
    sid = data.sha(v.sid[v.source.index])
    for check in checks.values():
        proof = check[role][1]
        require(proof["owners"] == owners and proof["rows"]["products"] == sid, "different menu")
    loaded = perf_counter()
    pack = device.Pack(v, *fields)
    torch.cuda.synchronize()
    del fields
    ready = perf_counter()
    report = dict(
        owners=owners,
        sid=sid,
        slots=int(np.count_nonzero(v.source.index)),
        profiles=len(v.index),
        read=loaded - start,
        pack=ready - loaded,
    )
    print(role, "packed", report, flush=True)
    for native in (True, False):
        t = perf_counter()
        models = networks if native else {k: device.portable(m) for k, m in networks.items()}

        def inference(batch, models=models):
            return torch.stack([net(*batch.arguments(mode)) for mode, net in models.items()])

        out = pack.evaluate(inference, native_bf16=native)
        name = "native" if native else "emulated"
        section = report[name] = dict(seconds=perf_counter() - t)
        for i, key in enumerate(networks):
            section[key] = discrepancy(checks[key][role][0], out[i], v.source)
        print(role, name, section, flush=True)
        if native:
            require(all(not section[k]["changed"] for k in models), "different native prices")
    return report


def run(scope, archive=ARCHIVE, filename="geometry.zip", plan=CONTROLS, out="replay.json"):
    authority = ROOT / out
    require(not authority.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "replay")
    direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    with isolated(archive, filename) as local:
        device = local("scripts.discovery.observed_geometry_device")
        require(device.trajectory_site_pack is local("casmi.inverse.trajectory_site_pack"), "foreign pack")
        networks, checks = controls(local, plan)
        ready = perf_counter()
        print("networks", tuple(networks), ready - start, flush=True)
        panels = {role: replay(role, device, networks, checks) for role in ROLES}
    report = dict(
        producer=data.digest(__file__),
        archive=archive,
        controls=plan,
        panels=panels,
        loaded=ready - start,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )
    with authority.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(data.digest(authority), report["reserved"], usage.process(), scope.report())


if __name__ == "__main__":
    with usage.Scope() as resources:
        run(resources)
