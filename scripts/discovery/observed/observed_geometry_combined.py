"""Replay independent cooperative-cleavage controls on shared physical inputs, with no labels."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_geometry_replay as replay
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_bundle import require, verified

FIT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
LOCK = "062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913"
ARMS = ("geometry", "affinity")
ROOT = replay.ROOT


def state():
    trial = replay.direct.event.trial("cooperative_cleavage_issue")
    doc = replay.direct.event.event_fit.verify(trial.TRAIN, FIT)
    raw = verified(Path(doc["parent"]["artifact"]), doc["weights"])
    payload = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    require(tuple(payload) == trial.TRAIN.ARMS, "changed checkpoint registry")
    return trial, payload


def compare(role, device, networks, expected, header):
    t = perf_counter()
    v, *fields = replay.inputs(role)
    sid = data.sha(v.sid[v.source.index])
    require(
        data.sha(v.source.owners) == header["owners"] and sid == header["rows"]["products"],
        "changed exposure axis",
    )
    loaded = perf_counter()
    pack = device.Pack(v, *fields)
    torch.cuda.synchronize()
    ready = perf_counter()
    del fields
    results = dict(
        sid=sid,
        owners=header["owners"],
        slots=int(np.count_nonzero(v.source.index)),
        read=loaded - t,
        pack=ready - loaded,
    )
    for native in (True, False):
        models = networks if native else tuple(device.portable(net) for net in networks)

        def score(batch, models=models):
            args = batch.arguments("combined")
            return torch.stack([net(*args) for net in models])

        start = perf_counter()
        received = pack.evaluate(score, native_bf16=native)
        tag = "native" if native else "emulated"
        result = results[tag] = dict(seconds=perf_counter() - start)
        for arm, raw, ref in zip(ARMS, received, expected, strict=True):
            result[arm] = replay.discrepancy(ref, raw, v.source)
        print(role, tag, result, flush=True)
        if native:
            require(np.array_equal(received, expected), "different cooperative response")
    return results


def run(scope):
    path = ROOT / "combined.json"
    require(not path.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "replay")
    replay.direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    t = perf_counter()
    trial, payload = state()
    names = replay.direct.event.arms(trial)
    columns = [names.index(k) for k in ARMS]
    outputs, doc = replay.direct.load(trial, FIT, LOCK)
    with replay.isolated() as local:
        device = local("scripts.discovery.observed_geometry_device")
        make = local("casmi.inverse.cooperative_cleavage").Reader
        nets = tuple(make(k) for k in ARMS)
        for name, net in zip(ARMS, nets, strict=True):
            net.load_state_dict(payload[name], strict=True)
            net.eval().cuda()
        roles = {}
        for role in replay.ROLES:
            ref = outputs[role]["products"][columns]
            roles[role] = compare(role, device, nets, ref, doc["reports"][role])
    summary = dict(
        source=data.digest(__file__),
        shared=data.digest(replay.__file__),
        archive=replay.ARCHIVE,
        fit=FIT,
        policy=LOCK,
        roles=roles,
        elapsed=perf_counter() - t,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(data.digest(path), summary["reserved"], usage.process(), scope.report())


if __name__ == "__main__":
    with usage.Scope() as resources:
        run(resources)
