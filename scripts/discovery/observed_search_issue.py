"""Issue separate authenticated FIT and raw projected chemistry responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import observed_search_lattice as lattice
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_features as features
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_training as training
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = arms.ROOT / "features"
ROLES = ("fit", *arms.PINS)
FIT_COLUMNS = ("context", "values", "owners", "target", "counts", "group", "visible", "evidence")


def binding(role):
    require(role in ROLES, "unsupported exposure")
    return dict(
        schema="casmi.discovery.composition.v1",
        role=role,
        input=training.fit_projection.RECEIPT_SHA if role == "fit" else arms.PINS[role],
        acquisitions=inventory.PIN if role != "fit" else training.panel_spectra.RECEIPT_SHA,
        observations=obs.PINS,
        context=list(features.CONTEXT),
        columns=list(features.CHANNELS),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (lattice, lattice.search, obs, features, arms, training)
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def _fit(block, grid):
    batch, truth = block
    owner, group = training.declared(batch, grid)
    scores, counters = features.project(batch, grid, owner, group)
    # The primary likelihood is conditional on this same declared candidate set.
    evidence, _, _ = lattice.search.evidence(
        grid, owner, group, *lattice.search.measurements(batch), batch._vocab
    )
    counts = np.bincount(owner, minlength=len(batch.owners))
    exact = np.all(grid.formula[group] == truth[owner], axis=1)
    valid = np.bincount(owner[exact], minlength=len(batch.owners))
    require((valid <= 1).all(), "duplicate formula in index")
    target = np.full(len(batch.owners), -1, np.int32)
    target[owner[exact]] = np.flatnonzero(exact) - (counts.cumsum() - counts)[owner[exact]]
    banned = lattice.search.exclusions([])
    start = grid.off[group].astype(np.int64)
    size = grid.reps[group].astype(np.int64)
    visible = size - (np.searchsorted(banned, start + size) - np.searchsorted(banned, start))
    require((visible > 0).all(), "unrepresented FIT group")
    return dict(
        owners=np.asarray(batch.owners, "<u4"),
        target=target,
        counts=np.asarray(counts, "<i4"),
        group=np.asarray(group, "<i4"),
        visible=np.asarray(visible, "<i4"),
        evidence=np.asarray(evidence, "<f4"),
        context=scores.context,
        values=scores.values,
    ), counters


def iter_fit(grid):
    """Bound concurrent products and drain in authenticated physical order."""
    width = features.workers()
    with ThreadPoolExecutor(max_workers=width) as pool:
        pending = deque()
        for block in training.blocks():
            pending.append(pool.submit(_fit, block, grid))
            if len(pending) >= 3 * width:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def fit(stage, grid):
    counts = np.zeros(3, np.int64)
    n = rows = scans = targets = 0
    writers = {name: (stage / name).open("xb") for name in FIT_COLUMNS}
    hashes = {name: hashlib.sha256() for name in writers}
    t = perf_counter()
    try:
        for i, (columns, stats) in enumerate(iter_fit(grid)):
            for k, array in columns.items():
                writers[k].write(array)
                hashes[k].update(array)
            counts += stats
            n += len(columns["owners"])
            rows += len(columns["group"])
            scans += int(columns["context"][:, 0].sum())
            targets += int((columns["target"] >= 0).sum())
            if i % 40 == 0:
                print(n, rows, round(perf_counter() - t, 2), flush=True)
    finally:
        for stream in writers.values():
            stream.close()
    require(
        n == 70_902
        and scans == 424_020
        and rows == 5_481_391
        and hashes["owners"].hexdigest() == training.fit_projection.OWNERS_SHA,
        "wrong FIT exposure",
    )
    return dict(
        n=n,
        scans=scans,
        rows=rows,
        targets=targets,
        stats=counts.tolist(),
        files={k: h.hexdigest() for k, h in hashes.items()},
    )


def raw(stage, grid, role):
    result = {}
    previous = values = None
    for arm in arms.ARMS:
        panel, batch = arms.load(role, arm, inventory.PIN, batch=True)
        counts = np.zeros_like(panel.counts) if previous is None else previous.counts
        change, work = features.incremental(panel, batch, grid, counts)
        values = features.merge(values, panel, change, previous)
        require(
            np.array_equal(values.context[:, 0], panel.counts)
            and np.array_equal(values.context[:, 1], panel.precursors),
            "inconsistent observations",
        )
        previous = panel
        file = stage / (arm + ".npz")
        np.savez(file, values=change.values, context=change.context)
        result[arm] = dict(
            n=len(panel.ids),
            rows=len(values.values),
            stats=work.tolist(),
            issued=len(change.context),
            sha256=data.digest(file),
            values=data.sha(values.values),
            context=data.sha(values.context),
            owner=data.sha(panel.ids),
        )
        print(role, arm, result[arm], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "raw"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        grid = obs.catalogue()
        for role in arms.PINS if args.role == "raw" else [args.role]:
            require(not (ROOT / role).exists(), "already issued")
            proof = binding(role)
            time = perf_counter()
            with TemporaryDirectory(dir=ROOT) as tmp:
                stage = Path(tmp) / role
                stage.mkdir()
                rows = fit(stage, grid) if role == "fit" else raw(stage, grid, role)
                require(proof == binding(role), "producer changed during issue")
                doc = dict(
                    binding=proof,
                    rows=rows,
                    seconds=perf_counter() - time,
                    usage=usage.process(),
                    scope=scope.report(),
                )
                receipt = stage / "receipt.json"
                receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
                pin = data.digest(receipt)
                stage.rename(ROOT / role)
            print(role, pin, doc["seconds"], doc["usage"], doc["scope"], flush=True)
            if role == "fit":
                print(rows, flush=True)


if __name__ == "__main__":
    main()
