"""Issue two family-complement Structure producers with donor-only catalogue sampling."""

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
    fit_structure_bank,
    fit_structure_train,
    isomer_fit,
    panel_ancestry,
    panel_inner,
    panel_spectra,
    rel_bank_io,
    rel_oof,
    rel_oof_train,
    round_grade_issue,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = fit_structure_bank.ROOT.parent
BANK = fit_structure_train.BANK
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
TEACHERS = rel_oof.TEACHERS
_plan = rel_oof._plan
_routes = rel_oof._routes
_axes = rel_oof._axes

# Exact positive-only prior and minibatch bindings verified on 38515 and 38524.
# No original model weights, negative draws or scores are opened.
PRIOR = (
    "fc553004fbfbe5ea67fca54ebf0da8cf3fc5dc0ab76ecad168c07aff3e2e8d65",
    "52d7af9913f57c1a4b4fadafa7cbf58fe1265c3c0c33fcf2f034c46980a13f8c",
)
BATCHES = (
    "6e3d420977ab4af353bcd0a90c7af4b9319b310eeefa2620940332add3f6e421",
    "4bff81ca972631cf6efd8fdc0ce1186d6b043b5f054f08925aadbeff43b8c8c6",
)


def _declaration(i):
    return {**base.declaration(ROOT / f"route{i}"), "producer": DRIVER}


def _contract(plan):
    owners, routes = _axes(plan)
    release = fit_structure_bank.receipt(BANK)
    require(release["plan"] == plan.sha256, "changed proposal plan")
    for teacher, proof in zip(TEACHERS, release["draws"], strict=True):
        role = plan.fit_rows(teacher)
        require(
            proof["pairs"] == data.sha(role) and proof["files"]["owners"] == data.sha(np.unique(role[:, 1])),
            "wrong donor support",
        )
    # Bind the actual Structure paths. Remove unrelated input declarations
    # from the general five-arm recipe, including the old shared exclusions.
    old = adaptive_fit.contract()
    recipe = dict(
        projection=old["base"]["projection"],
        fit=old["fit"],
        refit=old["base"]["refit"],
        model=old["base"]["model"],
        training=old["base"]["recipe"],
        optimizer=old["trainer"],
        projection_mode=old["projections"]["structure"],
        code={
            **old["code"],
            **{
                m.__name__: data.digest(m.__file__)
                for m in (
                    rel_bank_io,
                    rel_oof_train,
                    fit_structure_bank,
                    panel_ancestry,
                    panel_inner,
                    panel_spectra,
                    round_grade_issue,
                )
            },
        },
    )
    return dict(
        schema="casmi.discovery.donor-structure.v1",
        bank=BANK,
        allow_evaluation=False,
        plan=plan.sha256,
        assignment=panel_inner.ASSIGNMENT_SHA,
        owners=data.sha(owners),
        routes=data.sha(routes),
        population=len(owners),
        teachers=[list(t) for t in TEACHERS],
        arm="structure",
        recipe=recipe,
        producer=data.digest(DRIVER),
        worker=data.digest(fit_structure_train.__file__),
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


def _scope(report, role):
    schedule = report["schedule"]
    i = schedule["route"]
    require(i in (0, 1), "unknown proposal route")
    proof = fit_structure_bank.receipt(BANK)["draws"][i]
    require(
        proof == schedule["support"]
        and proof["pairs"] == data.sha(role) == report["binding"]["pairs"]
        and proof["files"]["owners"] == report["binding"]["owners"]
        and proof["files"]["groups"] == report["binding"]["groups"]
        and proof["drawn"] == schedule["without_sharing"]
        and schedule["rotation"] == BANK
        and schedule["rotation_schedule"] == proof["files"]["maps"]
        and schedule["prior"] == PRIOR[i]
        and schedule["rows"] == BATCHES[i],
        "invalid donor training schedule",
    )


def _check(report, role):
    rel_oof._check(report, role)
    _scope(report, role)


def _one(plan, i, pin, worker, profile):
    teacher = TEACHERS[i]
    decl = _declaration(i)
    role = plan.fit_rows(teacher)
    source = decl["roles"]["fit"]
    pairs = data.sha(role)
    require(pairs == data.digest(source), "wrong physical projection")
    if profile:
        stats = worker.submit(fit_structure_train.run, i, source, pairs, None).result()
        _scope(stats, role)
        return stats
    report = {}

    def train(steps):
        data.check_stream(steps, role)

        def write(stream):
            stats = worker.submit(fit_structure_train.run, i, source, pairs, DupFd(stream.fileno())).result()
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
    path = panel_ancestry._path(ROOT / "fit.json")
    panel_ancestry._identity(path)
    doc = read_receipt(path, pin)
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
