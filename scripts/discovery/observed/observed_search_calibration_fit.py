"""Fit conditional calibration once, then price only the unlabeled response arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_calibration_head as head
from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search_calibration_complete as response
from scripts.discovery import observed_search_crossfit as cf
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_data as issued
from scripts.discovery import observed_search_fit as fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = response.pilot.index.profile.ROOT / "likelihood"


def proof():
    return dict(
        schema="casmi.discovery.calibrated.prices.v1",
        response=response.proof(),
        control=control.binding(),
        head=data.digest(head.__file__),
        solver=data.digest(model.__file__),
        fit=data.digest(__file__),
        arms=list(head.ARMS),
        columns={a: [head.CHANNELS[k] for k in head.columns(a)] for a in head.ARMS},
        allow_promotion=False,
    )


def train(pin):
    rows, _, metadata = response.load(pin, "fit")
    original = issued.fit()
    require(
        metadata["axes"]["counts"] == data.sha(original.counts)
        and metadata["axes"]["groups"] == data.sha(original.group)
        and metadata["axes"]["folds"] == data.sha(cf.assignments()),
        "different FIT exposures",
    )
    base = cf.declared(control.FIT, original)
    t = fit.timing()
    counts = fit.upload(original.counts, torch.int64)
    offset = (
        fit.upload(original.visible, torch.float32).log()
        + fit.upload(original.evidence, torch.float32)
        + fit.upload(np.array(base), torch.float32)
    )
    problem = cf.likelihood(offset, counts, fit.upload(original.target, torch.int64))
    design = head.matrix(fit.upload(rows[:, 0].copy(), torch.float32))
    reference = model.moments(offset, problem)[0].item() / int(problem.active.sum().item())
    begin = fit.timing()
    models = {}
    results = {}
    for arm in head.HEADS:
        start = fit.timing()
        x = head.select(design, arm)
        w, trace = model.solve(x, problem)
        models[arm] = w
        results[arm] = dict(coefficient=w.tolist(), trace=trace, elapsed=fit.timing() - start)
        del x
        print(arm, trace[-1], results[arm]["elapsed"], flush=True)
    return models, dict(
        reference=reference, n=int(problem.active.sum().item()), build=begin - t, models=results
    )


def score(pin, role, weights, stage):
    rows, _, metadata = response.load(pin, role)
    t = fit.timing()
    path = stage / (role + ".npy")
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(rows), len(head.ARMS)))
    for a in range(0, len(rows), 262144):
        sl = slice(a, a + 262144)
        out[sl] = head.prices(fit.upload(rows[sl], torch.float32), weights).cpu().numpy()
    elapsed = fit.timing() - t
    require(np.isfinite(out).all(), "nonfinite evidence")
    scales = np.max(np.abs(out), axis=0)
    out.flush()
    del out
    return dict(
        axes=metadata["axes"], n=len(rows), sha256=data.digest(path), peak=scales.tolist(), elapsed=elapsed
    )


@torch.inference_mode()
def issue(scope, pin):
    binding = proof()
    weights, training = train(pin)
    print(training["n"], training["reference"], training["build"], flush=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "likelihood"
        stage.mkdir()
        roles = {role: score(pin, role, weights, stage) for role in response.pilot.chemistry.PINS}
        require(binding == proof(), "changed model code")
        doc = dict(
            proof=binding,
            projection=pin,
            training=training,
            roles=roles,
            gpu=fit.gpu(),
            usage=usage.process(),
            scope=scope.report(),
        )
        header = stage / "receipt.json"
        header.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        digest = data.digest(header)
        stage.rename(ROOT)
    print(digest, doc["gpu"], doc["usage"], doc["scope"], flush=True)


def load(pin):
    p = ROOT / "receipt.json"
    require(p.resolve() == p.absolute() and data.digest(p) == pin, "wrong calibration prices")
    doc = json.loads(p.read_bytes())
    require(
        doc["proof"] == proof() and tuple(doc["roles"]) == tuple(response.pilot.chemistry.PINS),
        "wrong calibration design",
    )
    return doc


def increments(pin, role, routes):
    info = load(pin)["roles"][role]
    counts = np.bincount(routes.owner, minlength=len(routes.unknown)).astype(np.int32)
    path = ROOT / (role + ".npy")
    require(
        info["axes"]["counts"] == data.sha(counts)
        and info["axes"]["groups"] == data.sha(routes.group)
        and len(routes.group) == info["n"]
        and not path.is_symlink()
        and data.digest(path) == info["sha256"],
        "wrong raw opportunity",
    )
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    require(values.dtype == np.float32 and values.shape == (info["n"], len(head.ARMS)), "wrong price axes")
    return {a: values[:, i] for i, a in enumerate(head.ARMS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("projection")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.projection)
