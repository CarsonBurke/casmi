"""Price the newly admitted structures without rescoring either complete roster."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import path_marginal_replay as replay
from scripts.discovery import selection_physical_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "7cf0207c4997903708f0ff9a923e568408c4e2acc5c0e35aa7d6bad219d6f1f2"
ROOT = inputs.ROOT / "effects"


def binding():
    return dict(
        schema="casmi.public.k2_extension_prices.v1",
        inputs=PIN,
        source=digest(__file__),
        model=replay.source.FIT,
        mode="independent",
        order=inputs.ISSUE,
        drivers={
            m.__name__: digest(m.__file__)
            for m in (
                inputs,
                replay,
                replay.event_issue,
                replay.source,
                replay.portable,
            )
        },
        allow_promotion=False,
    )


@torch.no_grad()
def issue(scope):
    start = perf_counter()
    proof = binding()
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and not ROOT.exists(), "invalid CUDA context"
    )
    event = replay.source.direct.event
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    run = event.trial(replay.source.MODEL)
    net = event.event_fit.models(run.TRAIN, replay.source.FIT)["independent"]
    v, paired, owner, position = inputs.load(PIN)
    table = run.TRAIN.Physical(v, paired, v.sites)
    driver = SimpleNamespace(TRAIN=run.TRAIN, ARMS=("native", "mixed_delta"), corrections=replay.corrections)
    torch.cuda.synchronize()
    opened = perf_counter()
    out = v.restore(replay.event_issue.increments(driver, net, table)).cpu().numpy()
    scored = perf_counter()
    require(
        out.shape == (2, *position.shape)
        and out.dtype == np.float32
        and np.isfinite(out).all()
        and not out[:, position < 0].any(),
        "incorrect effects",
    )
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "effects"
        stage.mkdir()
        path = stage / "channels.npz"
        np.savez(path, owner=owner, position=position, sid=v.sid[v.source.index], effects=out)
        doc = dict(
            binding=proof,
            sha=digest(path),
            positions=sha(position),
            owner=sha(owner),
            exposure=sha(v.sid[v.source.index]),
            live=int((position >= 0).sum()),
            setup=opened - start,
            inference=scored - opened,
            reserved=torch.cuda.max_memory_reserved(),
            allocated=torch.cuda.max_memory_allocated(),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), {k: v for k, v in doc.items() if k != "binding"})


def load(pin):
    path = ROOT / "receipt.json"
    require(path.resolve() == path.absolute() and digest(path) == pin, "wrong K2 effects")
    doc = json.loads(path.read_bytes())
    blob = ROOT / "channels.npz"
    require(
        doc["binding"] == binding() and not blob.is_symlink() and digest(blob) == doc["sha"],
        "K2 prices changed",
    )
    with np.load(blob, allow_pickle=False) as f:
        return f["owner"], f["position"], f["sid"], f["effects"]


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
