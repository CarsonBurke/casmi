"""Fit and issue separately audited likelihood increments from measured spectra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_search_model as model
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_data as issued
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = arms.ROOT / "likelihood"


def source():
    return dict(
        schema="casmi.discovery.composition.likelihood.v1",
        fit=issued.PINS["fit"],
        solver=data.digest(model.__file__),
        reader=data.digest(issued.__file__),
        code=data.digest(__file__),
        channels={arm: list(model.columns(arm)) for arm in model.ARMS},
        allow_promotion=False,
    )


def upload(x, dtype):
    return torch.as_tensor(np.asarray(x), device="cuda", dtype=dtype)


def matrix(x, grid):
    counts = upload(x.counts, torch.int64)
    owner = torch.repeat_interleave(
        torch.arange(len(counts), device="cuda"), counts, output_size=len(x.visible)
    )
    context = upload(x.features.context, torch.float32)
    visible = upload(x.visible, torch.float32)
    design = torch.empty((len(x.visible), len(model.COLUMNS)), device="cuda")
    # Stream once. Chunking keeps transient descriptor expansions small.
    for start in range(0, len(x.visible), 262144):
        s = slice(start, start + 262144)
        design[s] = model.build(
            upload(grid.formula[x.group[s]], torch.float32),
            visible[s],
            context[owner[s]],
            upload(x.features.values[s], torch.float32),
        )
    offset = visible.clamp_min(1).log() + upload(x.evidence, torch.float32)
    return design, offset, owner, counts


def timing():
    torch.cuda.synchronize()
    return perf_counter()


def gpu():
    return dict(
        card=torch.cuda.get_device_name(),
        allocated_gb=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
    )


def train(grid):
    x = issued.fit()
    start = timing()
    design, offset, owner, counts = matrix(x, grid)
    fit = model.Fit.from_arrays(offset, owner, counts, upload(x.target, torch.int64))
    stop = timing()
    trained = {}
    for arm in model.ARMS:
        t = timing()
        coef, trace = model.solve(model.arm_view(design, arm), fit)
        now = timing()
        trained[arm] = dict(coefficients=coef.tolist(), trace=trace, seconds=now - t)
        print(arm, len(trace), trace[0], trace[-1], now - t, gpu(), flush=True)
    return dict(design_s=stop - start, fits=trained, targets=int(fit.active.sum()))


def read(report: Path, pin):
    require(
        report.is_file() and not report.is_symlink() and data.digest(report) == pin, "wrong sealed likelihood"
    )
    result = json.loads(report.read_bytes())
    require(result["binding"] == source(), "different evidence or model version")
    return result


def coefficients(pin):
    rows = read(ROOT / "fit" / "receipt.json", pin)["model"]
    require(rows["targets"] == 70901 and tuple(rows["fits"]) == model.ARMS, "other likelihood")
    return {name: torch.tensor(z["coefficients"], dtype=torch.float64) for name, z in rows["fits"].items()}


def prices(x, grid, weights):
    design = matrix(x, grid)[0]
    values = model.apply(design, weights).cpu().numpy()
    require(np.isfinite(values).all(), "invalid physical evidence increments")
    return values


def price(grid, stage, fit):
    weights = coefficients(fit)
    receipts = {}
    for role in arms.PINS:
        for scope, x in issued.raw(role):
            start = timing()
            values = prices(x, grid, weights)
            stop = timing()
            name = f"{role}-{scope}"
            path = stage / (name + ".npy")
            np.save(path, values, allow_pickle=False)
            receipts[name] = dict(
                input=issued.PINS[role],
                sha256=data.digest(path),
                groups=data.sha(x.group),
                n=len(x.counts),
                rows=len(values),
                seconds=stop - start,
            )
            print(name, len(values), stop - start, gpu(), flush=True)
    return dict(fit=fit, scores=receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "issue"))
    parser.add_argument("--fit")
    args = parser.parse_args()
    require((args.action == "issue") == bool(args.fit), "issue requires signed fit")
    ROOT.mkdir(parents=True, exist_ok=True)
    root = ROOT / args.action
    require(not root.exists(), "already issued")
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp, torch.inference_mode():
        stage = Path(tmp) / args.action
        stage.mkdir()
        binding = source()
        grid = obs.catalogue()
        start = perf_counter()
        result = train(grid) if args.action == "fit" else price(grid, stage, args.fit)
        require(binding == source(), "issuer changed")
        doc = dict(
            binding=binding,
            model=result,
            elapsed_s=perf_counter() - start,
            gpu=gpu(),
            usage=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
        print(data.digest(root / receipt.name), doc["elapsed_s"], gpu(), doc["usage"], doc["scope"])


if __name__ == "__main__":
    main()
