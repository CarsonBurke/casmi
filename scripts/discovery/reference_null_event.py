"""Evaluate only the production environmental event law on novel physical exposures."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import reference_null_expand as geometry
from scripts.discovery.refit_model_data import digest, require

PIN = "adb525d850161e43fc2b16308eccff84920e6eae6d20938ac091a9107078ca94"
ROOT = geometry.fit.ROOT / "events"
BRANCH = "environment"


def binding():
    return dict(
        schema="reference.environment.1",
        driver=digest(__file__),
        geometry=geometry.binding(),
        pin=PIN,
        branch=BRANCH,
    )


def singleton(run):
    def corrections(nets, table, ids, cap):
        args = run.TRAIN.context(table, ids, cap)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            effect = nets[BRANCH](*args)
        return effect[None], args[0][0].overflow

    return SimpleNamespace(ARMS=(BRANCH,), TRAIN=run.TRAIN, Table=run.Table, corrections=corrections)


def splice(spans, virtual, old, effect):
    require(effect.shape == virtual.source.index.shape, "changed correction tiles")
    fresh = spans.prior < 0
    live = virtual.source.index[:, 1:] > 0
    require(
        np.array_equal(virtual.sid[virtual.source.index[:, 1:][live]], spans.sid[fresh])
        and np.array_equal(np.broadcast_to(spans.tile[:, None], live.shape)[live], spans.query[fresh]),
        "new reference slots crossed owners",
    )
    check = np.abs(old["products"][spans.tile, 0].astype(np.float64) - effect[:, 0])
    require(np.isfinite(check).all() and check.max() < 1.0e-3, "shared physical anchor disagreement")
    prior = np.concatenate([old[k].ravel() for k in geometry.POLICIES])
    result = np.empty(len(spans.sid), np.float32)
    result[~fresh] = prior[spans.prior[~fresh]]
    result[fresh] = effect[:, 1:][live]
    return result, dict(
        reused=int((~fresh).sum()),
        projected=int(fresh.sum()),
        control=len(check),
        maximum=float(check.max()),
        different=int((check > 0).sum()),
    )


def publish():
    proof = binding()
    require(not ROOT.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "issue policy")
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    run = geometry.trial()
    nets = event.event_fit.models(run.TRAIN, geometry.MODEL)
    model = singleton(run)
    old, doc = event.load(run, geometry.MODEL, geometry.TAPE)
    index = event.arms(run).index(BRANCH)
    release, source = geometry.load(PIN, events=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        reports = {}
        for role in geometry.ROLES:
            s, v = release[role]
            previous = {k: x[index] for k, x in old[role].items()}
            require(
                doc["reports"][role]["owners"] == source["reports"][role]["owners"], "different user axes"
            )
            effect, timing = event.physical.apply(model, nets, v)
            corrected, stats = splice(s, v, previous, effect[0])
            require(np.isfinite(corrected).all(), "invalid physical effect")
            path = stage / f"{role}.npy"
            np.save(path, corrected)
            reports[role] = dict(sha256=digest(path), timing=timing, audit=stats)
            print(role, reports[role], usage.process(), torch.cuda.max_memory_reserved() / 2**30, flush=True)
        require(binding() == proof and torch.are_deterministic_algorithms_enabled(), "changed issue code")
        (stage / "receipt.json").write_text(
            json.dumps(dict(binding=proof, reports=reports), indent=2, sort_keys=True)
        )
        stage.rename(ROOT)
    print("signed", digest(ROOT / "receipt.json"))


def load(pin):
    doc = json.loads(geometry.first.library._bound(ROOT / "receipt.json", pin).read_bytes())
    require(
        doc["binding"] == binding() and set(doc["reports"]) == set(geometry.ROLES), "bad environmental scores"
    )
    inputs, source = geometry.load(PIN)
    result = {}
    for role, info in doc["reports"].items():
        s, _ = inputs[role]
        path = geometry.first.library._bound(ROOT / f"{role}.npy", info["sha256"])
        effect = np.load(path, allow_pickle=False)
        require(
            effect.dtype == np.float32 and effect.shape == s.score.shape and np.isfinite(effect).all(),
            "bad hazard score",
        )
        result[role] = SimpleNamespace(**vars(s), effect=effect)
    return result, source


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(scope.report())
