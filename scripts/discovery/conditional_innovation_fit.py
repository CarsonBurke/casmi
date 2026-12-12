"""Learn joint physical scores and the conditional contribution of the retrieval energy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import angular_adam as angular
from casmi.inverse import conditional_innovation as model
from scripts.discovery import (
    angular_training,
    catalogue_fit,
    cleavage_fit,
    event_fit,
    fit_prior_honest_fit,
    fit_projection,
    fit_routes_menu,
    fit_routes_target,
    fit_worker,
    isomer_fit,
    panel_nested,
    path_device,
    refit_model,
    route_training,
)
from scripts.discovery import cooperative_cleavage_fit as parent
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_conditional_innovation_20261212")
MODULE = "scripts.discovery.conditional_innovation_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
ARMS = model.ARMS
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
METRICS = parent.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = parent.contract()
    cfg = event_fit.contract(
        TRIAL,
        ancestor["upstream"],
        model,
        parent,
        route_training,
        fit_prior_honest_fit,
        refit_model,
        angular_training,
        angular,
        *angular.DEPENDENCIES,
    )
    return dict(cfg, physical=ancestor, prior=PRIOR, chemistry="like")


def slopes():
    doc, folds, _ = fit_prior_honest_fit.verify(PRIOR)
    require(
        tuple(fit_prior_honest_fit.FOLDS) == (1, 2, 3, 4)
        and folds.shape == (fit_routes_menu.N,)
        and folds.min() == 1
        and folds.max() == 4,
        "changed prior routing",
    )
    coeff = np.asarray([r["models"]["joint"]["coeff"][0] for r in doc["fits"]], dtype=np.float32)
    require(np.isfinite(coeff).all(), "nonfinite prior slope")
    return coeff[folds - 1, None]


def training_table(stats):
    start = perf_counter()
    coefficient = slopes()
    stats["coefficient_s"] = perf_counter() - start
    table = parent.training_table(stats)
    extra = route_training.extras(table.proof["menu"], ("groups", "native"))
    live = extra["groups"] >= 0
    require(
        np.array_equal(live, np.isfinite(table.offsets.joint))
        and np.isfinite(extra["native"]).all()
        and not extra["native"][~live].any(),
        "unverified physical axis",
    )
    extra["native"] *= coefficient
    table.groups = path_device._upload(extra["groups"])
    table.native = path_device._upload(extra["native"])
    return table


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    score = net.price(table.prior[ids], table.native[ids], rows.restore(delta), table.groups[ids])
    return cleavage_fit.objective(score, target, active), parent.invalid(args)


def run(trial, sources, *, profile):
    cfg = trial.contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed training policy")
    refit_model.configure()
    start = perf_counter()
    timings = {}
    table = trial.training_table(timings)
    upstream = cfg["upstream"]
    require(all(table.proof[k] == v for k, v in upstream.items()), "unbound FIT projection")
    labels = fit_routes_target.load(upstream["target"])
    y = route_training.linked_targets(table, labels, upstream["target"])
    targets = path_device._upload(y)
    torch.cuda.synchronize()
    upload = perf_counter() - start
    ids, valid, cap = cleavage_fit.schedule(table.cost, trial.EPOCHS, trial.BATCH)
    require(cap == table.sentinel, "replay differs from capacity proof")
    dev = angular_training.schedule(ids, valid, profile=profile)
    fill = (table.cost.sum(0) / np.array(cap) / ids.shape[1]).tolist()
    print("Loaded", upload, cap, fill, int((y < fit_routes_menu.K).sum()), flush=True)
    states, reports = {}, {}
    for arm in trial.ARMS:
        states[arm], reports[arm] = angular_training.train(trial, table, targets, dev, cap, arm, profile)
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


if __name__ == "__main__":
    main(TRIAL)
