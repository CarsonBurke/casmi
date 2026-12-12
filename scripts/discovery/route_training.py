"""Signed FIT training with arbitrary precursor groups and full physical targets.

Keep the established worker separation, graph replay loop, holdout ancestry
and model reader. A conventional same-inventory target is not a valid index
after restoring raw carrier guesses, even for the same training owner.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    catalogue_fit,
    cleavage_fit,
    event_fit,
    fit_projection,
    fit_routes_menu,
    fit_routes_target,
    fit_worker,
    isomer_fit,
    panel_nested,
    path_device,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def extras(menu, names=("groups", "mass")):
    """Verify only columns needed beyond the table's signed physical data."""
    root = fit_routes_menu.ROOT
    raw = (root / "receipt.json").read_bytes()
    require(data.sha(np.frombuffer(raw, np.uint8)) == menu, "changed ancillary menu")
    receipt = json.loads(raw)
    out = {}
    for key in names:
        path = root / key
        n = fit_routes_menu.N
        k = 7 if key == "mass" else fit_routes_menu.K
        dtype = np.dtype(fit_routes_menu.FIELDS[key])
        require(
            not path.is_symlink() and path.is_file() and path.stat().st_size == n * k * dtype.itemsize,
            "bad ancillary shape",
        )
        a = np.fromfile(path, dtype=dtype).reshape(n, k)
        require(data.sha(a) == receipt["files"][key], "wrong auxiliary FIT column")
        out[key] = a
    return out


def linked_targets(table, labels, pin):
    """No inference-time role may supply labels to the cross-formula optimizer."""
    n, k = fit_routes_menu.N, fit_routes_menu.K
    y = labels.target
    valid = np.isfinite(table.offsets.joint)
    require(
        table.proof["role"] == "fit"
        and table.proof["n"] == len(table) == n
        and labels.sha256 == pin
        and labels.menu == table.proof["menu"] == table.offsets.menu
        and valid.shape == (n, k)
        and valid.any(1).all()
        and np.array_equal(valid, np.isfinite(table.offsets.transfer))
        and y.shape == (n,)
        and y.dtype == np.uint8
        and (y <= k).all(),
        "invalid raw training ancestry",
    )
    reached = y < k
    require(valid[np.flatnonzero(reached), y[reached]].all(), "resolved answer points to padding")
    return y.astype(np.int64)


def run(trial, sources, *, profile):
    cfg = trial.contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed training policy")
    base.configure()
    start = perf_counter()
    timings = {}
    table = trial.training_table(timings)
    upstream = cfg["upstream"]
    require(all(table.proof[k] == v for k, v in upstream.items()), "unbound FIT projection")
    labels = fit_routes_target.load(upstream["target"])
    y = linked_targets(table, labels, upstream["target"])
    targets = path_device._upload(y)
    torch.cuda.synchronize()
    upload = perf_counter() - start
    ids, valid, cap = cleavage_fit.schedule(table.cost, trial.EPOCHS, trial.BATCH)
    require(cap == table.sentinel, "replay differs from capacity proof")
    rates = base.learning_rates(np.prod(ids.shape[:2])).reshape(ids.shape[:2])
    keep = (slice(0, 2), slice(0, 48)) if profile else slice(None)
    dev = tuple(path_device._upload(np.ascontiguousarray(x[keep])) for x in (ids, valid, rates))
    fill = (table.cost.sum(0) / np.array(cap) / ids.shape[1]).tolist()
    print("Loaded", upload, cap, fill, int((y < fit_routes_menu.K).sum()), flush=True)
    states, reports = {}, {}
    for arm in trial.ARMS:
        states[arm], reports[arm] = event_fit.train(trial, table, targets, dev, cap, arm, profile)
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite state")
    report = dict(
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        capacity=cap,
        useful=fill,
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        staging=timings,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(trial.contract() == cfg, "changed during cross-formula fit")
    return states, report


def main(trial):
    parser = argparse.ArgumentParser(description=trial.__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "worker"])
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        fit_worker.publish(args.out_fd, *run(trial, args.sources, profile=False))
        return
    root = trial.ROOT / "fit"
    with usage.Scope() as scope:
        if args.mode == "plan":
            print("Pins", *catalogue_fit.prepare(trial, panel_nested.Plan(), root))
            return
        if args.mode == "profile":
            _, report = run(trial, args.sources, profile=True)
        else:
            report = catalogue_fit.fit(trial, panel_nested.Plan(), root, args.pin, args.sources)
    report.update(allow_promotion=False, scope=scope.report(), process=usage.process())
    if args.mode == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as output:
            json.dump(report, output, allow_nan=False, indent=2)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])
