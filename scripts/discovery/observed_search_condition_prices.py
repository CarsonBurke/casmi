"""Evaluate the held product head once on newly measured FIT offers."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_search_condition_targets as inputs
from scripts.discovery.refit_model_data import digest, require

PIN = "1ed25a6ef796fc74c29c3866364e05cfc1d304bf32e6234cd5f7fec3de97ab0b"
ROOT = inputs.law.ROOT / "prices"
stream = inputs.stream


def binding():
    return dict(
        schema="casmi.discovery.condition.products.v1",
        source=PIN,
        inputs=inputs.binding(),
        readout=digest(__file__),
        model=digest(stream.model.__file__),
        allow_promotion=False,
    )


def evaluate(x, weights, folds):
    def upload(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    at = x["active"]
    indices = np.searchsorted(x["rows"], x["owner"][at])
    held = folds[x["owner"][at]]
    out = x["cost"].copy()
    require(
        np.array_equal(folds[x["who"]], x["fold"])
        and np.array_equal(np.sort(at), np.flatnonzero(np.isnan(out)))
        and np.array_equal(x["rows"][indices], x["owner"][at]),
        "unverified fold or context",
    )
    # The products-only head has no inventory size or evidence input.
    formula = upload(x["formula"][at])
    context = upload(x["context"][indices])
    evidence = upload(x["response"])
    visible = torch.ones(len(formula), device="cuda")
    design = stream.model.build(formula, visible, context, evidence)
    physical = stream.model.arm_view(design, "products").contiguous()
    probe = stream.model.build(formula[:4096], visible[:4096] * 4096, context[:4096], evidence[:4096])
    require(
        torch.equal(physical[:4096], stream.model.arm_view(probe, "products")),
        "inventory-dependent product response",
    )
    issued = {}
    result = torch.empty(len(physical), device="cuda")
    for k, coef in weights.items():
        local = np.flatnonzero(held == k)
        rows = torch.as_tensor(local, device="cuda", dtype=torch.int64)
        prices = physical.index_select(0, rows).mv(upload(coef.copy()))
        result.index_copy_(0, rows, prices)
        issued[int(k)] = len(local)
    out[at] = result.cpu().numpy()
    require(sum(issued.values()) == len(at) and np.isfinite(out).all(), "incomplete pricing")
    return out, issued


def issue(scope):
    start = perf_counter()
    proof = binding()
    require(not ROOT.exists(), "existing release")
    x = inputs.load(PIN)
    weights = stream.cf.load(stream.compact.COEFFICIENTS)
    folds = stream.cf.assignments()
    t = perf_counter()
    values, counts = evaluate(x, weights, folds)
    end = perf_counter()
    require(binding() == proof, "source modified")
    with TemporaryDirectory(dir=inputs.law.ROOT) as tmp:
        stage = Path(tmp)
        path = stage / "increments.npy"
        np.save(path, values)
        doc = dict(
            binding=proof,
            sha=digest(path),
            n=len(values),
            issued=counts,
            setup_s=t - start,
            eval_s=end - t,
            gpu=stream.cf.fit.gpu(),
            scope=scope.report(),
            usage=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(ROOT)
    print(
        digest(ROOT / "receipt.json"),
        counts,
        doc["setup_s"],
        doc["eval_s"],
        doc["gpu"],
        doc["usage"],
        doc["scope"],
    )


def load(pin):
    path = ROOT / "receipt.json"
    require(digest(path) == pin, "changed release")
    doc = json.loads(path.read_bytes())
    data = ROOT / "increments.npy"
    require(doc["binding"] == binding() and digest(data) == doc["sha"], "wrong product model")
    x = inputs.load(PIN)
    values = np.load(data, allow_pickle=False)
    cached = np.isfinite(x["cost"])
    require(
        np.array_equal(x["cost"][cached], values[cached]) and np.isfinite(values).all(),
        "changed original responses",
    )
    x["cost"] = values
    return x


if __name__ == "__main__":
    with usage.Scope() as scope, torch.inference_mode():
        issue(scope)
