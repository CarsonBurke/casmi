"""Blind composition menus before any source omission or evaluation identity is disclosed."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import absent_composition as model
from scripts.discovery import novel_full_route as archive
from scripts.discovery import observed_search_acquisition_fit as fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_absent_composition_20261212")
HEAD = "bb582afbbaab956d71ced1a97b9e7cf6ea4a246ddc7b393d961a6c09c0e65cac"
PLANS = {
    "fit": "58b772137c2278941b32a9a4ce79727745f6b99c5b992b8c4e37514f0defaebc",
    "history": "5dd04781e8be8900dd3cb736ce7ea5cf7c24e21330810c2473dda56f69bae1a5",
    "prospective": "d65b8cf027621d4f18472a15c10d405d0efc28fda728481bab5b3c89052edf2b",
}
ROLES = ("profile", *PLANS)
prior = fit.source.measured


def proof():
    return dict(
        schema="casmi.discovery.absent.composition.v1",
        model=HEAD,
        calibration=fit.proof(),
        observations=prior.CONTEXT,
        plans=PLANS,
        operators={k.__name__: data.digest(k.__file__) for k in (archive, model, model.isomers)},
        depth=model.DEPTH,
        partitions=model.PARTITIONS,
        arms=list(model.ARMS),
        code=data.digest(__file__),
        allow_promotion=False,
    )


def role(stage):
    require(stage in ROLES, "unsupported inventory")
    return "fit" if stage == "profile" else stage


def part(stage):
    kind = role(stage)
    iterator = archive.archives(PLANS[kind], kind)
    if stage == "fit":
        next(iterator)
    return next(iterator)


def windows(off, width=98304):
    start = 0
    while start + 1 < len(off):
        stop = max(start + 1, int(np.searchsorted(off, off[start] + width, side="right") - 1))
        yield slice(start, stop)
        start = stop


def apply(stage):
    start = perf_counter()
    kind = role(stage)
    w = fit.load(HEAD)
    recorded = prior.observation.load(prior.CONTEXT, kind)
    names = prior.observation.inverse_live.adducts()
    grid = prior.observation.obs.catalogue()
    source, width, off, raw = part(stage)
    n = len(source)
    folds = fit.cf.assignments()[source] if kind == "fit" else np.zeros(n, np.uint8)
    require(
        n == len(np.unique(source))
        and (source >= 0).all()
        and (source < len(recorded.counts)).all()
        and off[0] == 0
        and (np.diff(off) >= 0).all()
        and off[-1] == len(raw)
        and len(width) == len(grid.mass)
        and raw.dtype == archive.ARCHIVE,
        "different equation archive",
    )
    shape = (n, model.SCOPES, len(model.ARMS))
    selected = np.full((*shape, model.DEPTH), -1, np.int32)
    correction = np.empty(len(raw), np.float64)
    available = np.empty((len(raw), model.SCOPES), np.uint8)
    norm = np.full(shape, -np.inf)
    confidence = np.zeros(shape)
    live = np.zeros((n, model.SCOPES), np.int32)
    ready = perf_counter()

    def calculate(region):
        owner = source[region]
        bounds = off[region.start : region.stop + 1]
        ix = slice(bounds[0], bounds[-1])
        block = raw[ix]
        x = model.select(recorded, owner)
        vectors = model.decode(block, grid.formula)
        keys, number = model.support(vectors, block["masks"])
        delta = model.project(x, names, vectors, np.diff(bounds), folds[region], w)
        correction[ix] = delta
        available[ix] = number
        for i in range(region.start, region.stop):
            sub = slice(off[i] - ix.start, off[i + 1] - ix.start)
            live[i], selected[i], norm[i], confidence[i] = model.rank(
                keys[sub],
                block["score"][sub],
                delta[sub],
                number[sub],
            )
        return len(block)

    chunks = list(windows(off))
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        total = sum(pool.map(calculate, chunks))
    require(total == len(raw) and np.array_equal(live[:, 0], np.diff(off)), "incomplete opportunities")
    require(
        (available[:, 1:].sum(1) == (model.PARTITIONS - 1) * available[:, 0]).all()
        and np.array_equal(
            (selected >= 0).sum(3),
            np.repeat(np.minimum(model.DEPTH, live)[:, :, None], len(model.ARMS), axis=2),
        )
        and np.all(selected < np.diff(off)[:, None, None, None])
        and np.isfinite(correction).all()
        and (confidence >= 0).all()
        and (confidence <= 1).all(),
        "invalid response",
    )
    return dict(
        source=source,
        folds=folds,
        off=off,
        positions=selected,
        counts=available,
        delta=correction,
        normalizer=norm,
        confidence=confidence,
        live=live,
    ), dict(
        n=n,
        rows=total,
        active=(live > 0).sum(0).tolist(),
        support=live.sum(0).tolist(),
        setup=ready - start,
        elapsed=perf_counter() - ready,
        chunks=len(chunks),
    )


def issue(stage, scope):
    binding = proof()
    target = ROOT / stage
    require(not target.exists(), "existing role")
    rows, report = apply(stage)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / stage
        out.mkdir()
        file = out / "decisions.npz"
        np.savez(file, **rows)
        require(binding == proof(), "changed generator")
        doc = dict(
            proof=binding,
            stage=stage,
            sha256=data.digest(file),
            source=data.sha(rows["source"]),
            report=report,
            usage=usage.process(),
            scope=scope.report(),
        )
        p = out / "receipt.json"
        p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        pin = data.digest(p)
        out.rename(target)
    print(stage, pin, report, doc["usage"], doc["scope"], flush=True)


def load(pin, stage):
    role(stage)
    folder = ROOT / stage
    p = folder / "receipt.json"
    require(p.absolute() == p.resolve() and data.digest(p) == pin, "changed response")
    doc = json.loads(p.read_bytes())
    file = folder / "decisions.npz"
    require(
        doc["proof"] == proof()
        and doc["stage"] == stage
        and not file.is_symlink()
        and data.digest(file) == doc["sha256"],
        "other chemical plan",
    )
    with np.load(file, allow_pickle=False) as f:
        arrays = dict(f)
    source, width, off, raw = part(stage)
    require(
        np.array_equal(arrays["source"], source)
        and np.array_equal(arrays["off"], off)
        and data.sha(source) == doc["source"],
        "changed proposal axes",
    )
    return arrays, raw, width


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=ROLES)
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(args.stage, job)
