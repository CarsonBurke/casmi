"""Family-excluded mass likelihood with a nuisance fit on exactly the same families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import observed_acquisition as field
from scripts.discovery import observed_search_regime_fit as source
from scripts.discovery import observed_search_release as product
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

cf = source.cf
ROOT = Path("data/tmp/discovery_acquisition_cross_20261212")
FIT = source.measured.control.FIT


def proof():
    return dict(
        schema="casmi.discovery.compact.precursor.v1",
        control=source.binding(),
        folds=cf.FOLD_PIN,
        nuisance=FIT,
        serving=product.HEAD,
        code=data.digest(__file__),
        module=data.digest(field.__file__),
        columns=list(field.CARRIER),
        allow_promotion=False,
    )


def partition(target, folds, exclude):
    """An excluded family cannot contribute a target or a derivative."""
    require(
        target.shape == folds.shape
        and target.ndim == 1
        and exclude in (0, *cf.FOLDS)
        and np.isin(folds, cf.FOLDS).all(),
        "wrong FIT assignments",
    )
    train = folds != exclude
    # The product receipt signs train owners in stable family-fold order.
    # Keep loss rows on their own original interleaved FIT axis.
    order = np.argsort(folds, kind="stable")
    return np.where(train, target, -1), order[train[order]], np.flatnonzero(~train)


def verify(target, folds, reference):
    for key in cf.FOLDS:
        expected = reference["folds"][str(key)]
        masked, train, held = partition(target, folds, key)
        require(
            data.sha(train) == expected["train_owner_hash"]
            and data.sha(held) == expected["held_owner_hash"]
            and np.array_equal(np.sort(train), np.flatnonzero(folds != key))
            and np.array_equal(np.flatnonzero(masked >= 0), np.flatnonzero((folds != key) & (target >= 0)))
            and np.count_nonzero(masked >= 0) == expected["trained"],
            f"changed owner set or order in fold {key}",
        )


def compact(x):
    raw, _, meta = source.measured.load(source.FULL, "fit")
    counts, groups, channels = source.measured.fit_axis()
    require(
        data.sha(groups) == meta["groups"]
        and data.sha(counts) == meta["counts"]
        and len(channels) == len(raw) == len(groups)
        and len(counts) == len(x.counts),
        "mismatched precursor release",
    )
    addresses = np.flatnonzero(channels & 1)
    require(
        len(addresses) == len(x.group)
        and np.array_equal(groups[addresses], x.group)
        and np.array_equal(np.searchsorted(addresses, counts.cumsum()), x.counts.cumsum()),
        "changed declared risk",
    )
    width = torch.as_tensor(field.COLUMNS, device="cuda")
    v = torch.empty((len(addresses), field.WIDTH), device="cuda", dtype=torch.float32)
    for i in range(0, len(addresses), 262144):
        sl = slice(i, i + 262144)
        v[sl] = source.upload(raw[addresses[sl]]).index_select(1, width)
    return v


def regress(matrix, physical, base, counts, target, folds, nuisance, exclude):
    y, train, held = partition(target, folds, exclude)
    prior = base + physical.mv(nuisance.to(device=base.device, dtype=base.dtype))
    terms = cf.likelihood(prior, counts, torch.as_tensor(y, dtype=torch.long, device=base.device))
    active = int(np.count_nonzero(y >= 0))
    weights, trace = source.solve([(matrix, terms)], None, active)
    report = dict(
        train=len(train),
        held=len(held),
        active=active,
        train_hash=data.sha(train),
        held_hash=data.sha(held),
        coefficients=weights.tolist(),
        trace=trace,
    )
    return weights, report


def grade(prior, correction, counts, target):
    fit = cf.likelihood(prior, counts, target)
    n = int(fit.active.sum())
    require(n == 70901 and torch.isfinite(correction).all().item(), "incomplete crossfit")

    def score(z):
        cost, p = source.model.moments(z, fit)
        high = torch.segment_reduce(p, "max", offsets=fit.starts, unsafe=True)
        first = (p[fit.target] == high) & fit.active
        return dict(nll=float(cost) / n, first_or_tied=int(first.sum()))

    return dict(control=score(prior), compact=score(prior + correction), represented=n)


@torch.inference_mode()
def estimate():
    start = perf_counter()
    folds = cf.assignments()
    x = cf.issued.fit()
    grid = cf.obs.catalogue()
    coefficients = cf.load(FIT)
    coefficients[0] = product.fit.coefficients(product.HEAD)["products"].numpy()
    reference = cf.receipt(FIT)
    verify(x.target, folds, reference)
    setup = perf_counter()
    counts = source.upload(x.counts.astype(np.int64))
    v = compact(x)
    physical, raw = cf.design(x, grid)
    design = cf.fit.timing()
    assignment = torch.repeat_interleave(source.upload(folds.copy()), counts, output_size=len(raw))
    offsets = torch.full_like(raw, torch.nan)
    delta = torch.full_like(raw, torch.nan)
    models = {}
    print("Ready", setup - start, design - setup, cf.fit.gpu(), flush=True)
    for key in (*cf.FOLDS, 0):
        t = cf.fit.timing()
        nuisance = source.upload(np.array(coefficients[key]))
        w, info = regress(v, physical, raw, counts, x.target, folds, nuisance, key)
        if key:
            expected = reference["folds"][str(key)]
            require(
                info["train_hash"] == expected["train_owner_hash"]
                and info["held_hash"] == expected["held_owner_hash"]
                and info["active"] == expected["trained"],
                "different nuisance exposure",
            )
            index = assignment == key
            torch.where(index, raw + physical.mv(nuisance.float()), offsets, out=offsets)
            torch.where(index, v.mv(w.float()), delta, out=delta)
        info["seconds"] = cf.fit.timing() - t
        models[str(key)] = info
        print(key, info["train"], info["seconds"], info["trace"][-1], flush=True)
    metrics = grade(offsets, delta, counts, source.upload(x.target.astype(np.int64)))
    require(abs(metrics["control"]["nll"] - reference["report"]["held"]) < 2e-6, "changed product projection")
    return dict(metrics=metrics, setup=setup - start, design=design - setup, models=models, gpu=cf.fit.gpu())


def issue(job):
    root = ROOT / "fit"
    require(not root.exists(), "already issued")
    binding = proof()
    models = estimate()
    require(proof() == binding, "changed issuer")
    doc = dict(proof=binding, **models, usage=usage.process(), scope=job.report())
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        p = stage / "receipt.json"
        p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = data.digest(p)
        stage.rename(root)
    print(pin, doc["metrics"], doc["gpu"], doc["usage"], doc["scope"], flush=True)


def load(pin):
    p = ROOT / "fit" / "receipt.json"
    require(p.absolute() == p.resolve() and data.digest(p) == pin, "other mass fit")
    doc = json.loads(p.read_bytes())
    require(doc["proof"] == proof() and set(map(int, doc["models"])) == {0, *cf.FOLDS}, "changed mass model")
    return {int(k): field.coefficients(v["coefficients"]) for k, v in doc["models"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as job:
        if args.verify:
            verify(source.training_targets(), cf.assignments(), cf.receipt(FIT))
            print("Verified all folds", usage.process(), job.report())
        else:
            issue(job)
