"""Verify a single exported reader against the fixed, measured 39862 supports."""

from __future__ import annotations

import json
import os
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_cross, observed_two_channel
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_upgrade_reader as service
from scripts.discovery import observed_upgrade_weights as exported
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

STATE = "c5f797e07022446eb37fd640ae958b20adf8a19bb0e73e9c5e155ad0ff49b2e9"
LOCK = "74bbc4e5e32483a196d05f5e141e7ceb2807decf4398b4da8446b1c396ed87cd"
AUTHORITY = exported.ROOT / "replay.json"


def compare(role, net, menu, headers, expected):
    start = perf_counter()
    virtual = direct.resolve.load(role)["products"]
    require(
        np.array_equal(virtual.source.sid[virtual.source.index], menu.sid)
        and np.array_equal(virtual.source.groups, menu.groups)
        and np.array_equal(virtual.source.scores, menu.scores)
        and data.sha(virtual.source.owners) == headers["owners"]
        and data.sha(menu.sid) == headers["rows"]["products"],
        "changed measured support",
    )
    two = observed_two_channel.load(role, "products", bridge=virtual)
    ready = perf_counter()
    received = service.read((virtual, two), net)
    end = perf_counter()
    value = {}
    for i, key in enumerate(("separated", "integrated")):
        diff = np.abs(received[i] - expected[i])
        value[key] = dict(changed=int(np.count_nonzero(diff)), maximum=float(diff.max()))
    print(role, "responses", value, flush=True)
    require(np.array_equal(expected, received), "changed absolute channel")
    base = menu.scores
    target = (base + expected[0], base + expected[1], observed_cross.hierarchy(menu.groups, base, *expected))
    hashes = {}
    for mode, frozen in zip(service.MODES, target, strict=True):
        result = service.prices(menu.groups, base, received, mode)
        require(data.sha(result) == data.sha(frozen), "wrong restored " + mode)
        hashes[mode] = data.sha(result)
    return dict(
        measurements=len(menu.sid),
        events=len(virtual.hits),
        secondary=len(two.hits),
        positions=int(np.count_nonzero(menu.sid >= 0)),
        owners=headers["owners"],
        support=data.sha(menu.sid),
        prepared=ready - start,
        scored=end - ready,
        hashed=perf_counter() - end,
        absolute=data.sha(received),
        energies=hashes,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def run(scope):
    require(not AUTHORITY.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong replay")
    direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    trial = direct.event.trial("cross_formula_issue")
    names = direct.event.arms(trial)
    index = [names.index(k) for k in ("separated", "integrated")]
    outputs, doc = direct.load(trial, exported.CROSS, LOCK)
    tables, axes = direct.event.products.menus()
    net = exported.network("separated", STATE).cuda()
    result = {}
    for role in ("history", "prospective"):
        headers = doc["reports"][role]
        require(headers["owners"] == axes["reports"][role]["owners"], "wrong roster")
        result[role] = compare(role, net, tables[role]["products"], headers, outputs[role]["products"][index])
        print(role, result[role], flush=True)
    report = dict(
        model=STATE,
        source=LOCK,
        code=data.digest(service.__file__),
        producer=data.digest(__file__),
        fit=exported.CROSS,
        roles=result,
        usage=usage.process(),
        scope=scope.report(),
    )
    with AUTHORITY.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(data.digest(AUTHORITY), usage.process(), scope.report())


if __name__ == "__main__":
    with usage.Scope() as resources:
        run(resources)
