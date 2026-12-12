"""Produce two Structure checkpoints and route each FIT owner to its family complement."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.reduction import DupFd
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    adaptive_fit,
    fit_projection,
    isomer_fit,
    panel_ancestry,
    panel_inner,
    panel_nested,
    panel_spectra,
    rel_oof_train,
    round_grade_issue,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_rel_oof_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
TEACHERS = ((0, 1, 2), (0, 3, 4))


def _plan():
    # Nested Plan supports three-way exclusions when two folds accompany
    # outer fold zero. No excluded fold is used for model selection.
    paired = {1: 2, 3: 4}
    plan = panel_nested.Plan(tuple(panel_inner.Split(i, paired.get(i)) for i in panel_nested.FOLDS))
    require(all(k in plan.teachers for k in TEACHERS), "undeclared complementary teacher")
    return plan


def _routes(owners, family, fold):
    require(
        owners.shape == family.shape == fold.shape
        and owners.ndim == 1
        and np.all(owners[1:] > owners[:-1])
        and np.array_equal(np.unique(fold), np.arange(1, 5)),
        "invalid FIT assignment",
    )
    routes = np.isin(fold, TEACHERS[1][1:]).astype(np.uint8)
    require(not np.intersect1d(family[routes == 0], family[routes == 1]).size, "crossing family")
    return routes


def _axes(plan):
    axis = plan._a
    fold = axis.assignment[axis.family]
    keep = fold != 0
    owners = axis.owners[keep]
    routes = _routes(owners, axis.family[keep], fold[keep])
    require(
        data.sha(owners) == fit_projection.OWNERS_SHA
        and np.array_equal(plan.fit_rows((0,)), fit_projection.fit_rows()),
        "wrong outer FIT role",
    )
    for i, teacher in enumerate(TEACHERS):
        require(
            np.array_equal(np.unique(plan.fit_rows(teacher)[:, 1]), owners[routes != i]),
            "fit role must be the exact opposite route",
        )
    return owners, routes


def _declaration(i):
    return {**base.declaration(ROOT / f"route{i}"), "producer": DRIVER}


def _contract(plan):
    owners, routes = _axes(plan)
    recipe = adaptive_fit.contract()
    return dict(
        schema="casmi.discovery.rel-oof.v1",
        plan=plan.sha256,
        assignment=panel_inner.ASSIGNMENT_SHA,
        owners=data.sha(owners),
        routes=data.sha(routes),
        population=len(owners),
        teachers=[list(t) for t in TEACHERS],
        arm="structure",
        recipe=recipe,
        producer=data.digest(DRIVER),
        worker=data.digest(rel_oof_train.__file__),
        epochs=base.EPOCHS,
        batch=data.BATCH,
        allow_promotion=False,
        pins=[plan.plan_sha256(t, **_declaration(i)) for i, t in enumerate(TEACHERS)],
    )


def prepare(plan):
    for i, t in enumerate(TEACHERS):
        path = _declaration(i)["roles"]["fit"]
        rows = plan.fit_rows(t)
        if not path.exists():
            path.parent.mkdir(parents=True)
            with path.open("xb") as f:
                f.write(rows)
        require(not path.is_symlink() and data.digest(path) == data.sha(rows), "wrong role")
    return isomer_fit.contract_digest(_contract(plan))


def _check(report, role):
    b = report["binding"]
    unique = np.unique(role[:, 1])
    steps = base.EPOCHS * ((len(unique) + data.BATCH - 1) // data.BATCH)
    require(
        b["pairs"] == data.sha(role)
        and b["owners"] == data.sha(unique)
        and b["n"] == len(unique)
        and b["scans"] == len(role)
        and report["steps"] == steps
        and len(report["loss"]) == base.EPOCHS
        and report["parameters"] == 99640320
        and report["schedule"]["real_owners"] == len(unique) * base.EPOCHS,
        "invalid trained complement",
    )


def _one(plan, i, pin, worker, profile):
    teacher = TEACHERS[i]
    decl = _declaration(i)
    role = plan.fit_rows(teacher)
    source = decl["roles"]["fit"]
    pairs = data.sha(role)
    require(pairs == data.digest(source), "wrong physical projection")
    if profile:
        return worker.submit(rel_oof_train.run, source, pairs, None).result()
    report = {}

    def train(steps):
        data.check_stream(steps, role)

        def write(stream):
            stats = worker.submit(rel_oof_train.run, source, pairs, DupFd(stream.fileno())).result()
            _check(stats, role)
            require(stats["weight_bytes"] == os.fstat(stream.fileno()).st_size > 0, "incomplete weights")
            report.update(stats)

        return write

    parent = plan.fit(teacher, expected_plan_sha256=pin, train=train, **decl)
    return dict(report, parent=parent.reference(), weights=data.digest(parent.artifact))


def run(plan, pin, *, profile):
    started = perf_counter()
    contract = _contract(plan)
    require(pin == isomer_fit.contract_digest(contract), "changed source or route")
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as worker:
        results = [_one(plan, i, p, worker, profile) for i, p in enumerate(contract["pins"])]
    require(contract == _contract(plan), "changed source during training")
    return dict(contract=contract, fits=results, elapsed_s=perf_counter() - started, profile=profile)


def load(pin):
    """Return FIT owners, model index per owner and the two authenticated CUDA models."""
    doc = read_receipt(ROOT / "fit.json", pin)
    plan = _plan()
    require(
        doc["profile"] is False and doc["contract"] == _contract(plan) and len(doc["fits"]) == 2,
        "untrusted OOF recipe",
    )
    parents, identity = {}, {}
    audit = panel_inner._Audit(plan._a)
    for i, (t, fit) in enumerate(zip(TEACHERS, doc["fits"], strict=True)):
        _check(fit, plan.fit_rows(t))
        parent = panel_ancestry.Parent(**fit["parent"])
        decl = _declaration(i)
        require(
            Path(parent.artifact) == decl["output"] and Path(parent.receipt) == decl["receipt"],
            "substituted route",
        )
        meta = audit.document(parent)
        require(
            meta["producer"]["file"] == str(parent.receipt) + ".training.json"
            and plan._pin(t, meta["producer"]["sha256"]) == doc["contract"]["pins"][i],
            "wrong nested recipe",
        )
        plan._check(t, meta, audit)
        parents[f"route{i}"] = parent
        identity[i] = panel_ancestry._identity(Path(parent.artifact))
    digests = panel_ancestry.verify(parents, **panel_spectra.observed_sources())
    models = []
    for i, fit in enumerate(doc["fits"]):
        path = Path(parents[f"route{i}"].artifact)
        require(
            digests[f"route{i}"] == fit["weights"] and identity[i][2] == fit["weight_bytes"],
            "unverified checkpoint",
        )
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model = round_grade_issue.restore(state, ("structure",), adaptive_fit.make, "cuda")["structure"]
        require(
            panel_ancestry._identity(path) == identity[i]
            and data.sha(model.prior.cpu().numpy()) == fit["schedule"]["prior"],
            "changed role prior",
        )
        models.append(model)
    return *_axes(plan), tuple(models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "verify"])
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.mode == "verify":
            owners, routes, _ = load(args.pin)
            print("Verified", data.sha(owners), np.bincount(routes), usage.process(), scope.report())
            return
        plan = _plan()
        if args.mode == "plan":
            print("Pin", prepare(plan), usage.process(), scope.report())
            return
        report = run(plan, args.pin, profile=args.mode == "profile")
    report.update(process=usage.process(), scope=scope.report())
    if args.mode == "fit":
        path = ROOT / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print("Frozen", data.digest(path), report["scope"], report["process"])
    else:
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
