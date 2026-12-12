"""Fit matched single Structure networks on the same physical roles and independent uniform draws."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import crossfit_mass
from scripts.discovery import (
    adaptive_fit,
    crossfit_mass_bank,
    crossfit_mass_train,
    fit_projection,
    fit_structure_train,
    fit_worker,
    isomer_fit,
    panel_nested,
    rel_bank_io,
    rel_oof_train,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = crossfit_mass.ARMS
ROOT = crossfit_mass_bank.ROOT.parent
BANK = crossfit_mass_train.BANK
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.crossfit_mass_fit"


def contract():
    source = adaptive_fit.contract()
    release = crossfit_mass_bank.receipt(BANK)
    require(
        ARMS == ("uniform", "leaders", "uncertainty", "stratified")
        and source["projections"]["structure"] == "original"
        and base.EPOCHS == crossfit_mass_bank.EPOCHS == 24
        and isomer_fit.CHUNK == crossfit_mass_bank.K == 32
        and crossfit_mass_bank.DEPTH < isomer_fit.CHUNK
        and crossfit_mass_bank.HEAD <= isomer_fit.CHUNK - 2,
        "changed objective or unsupported residual",
    )
    return dict(
        schema="casmi.crossfit-mass.training.v1",
        bank=BANK,
        search=release["contract"]["search"],
        parents=release["contract"]["parents"],
        arms=list(ARMS),
        base={k: source["base"][k] for k in ("projection", "refit", "model", "recipe")},
        fit=source["fit"],
        trainer=data.digest(DRIVER),
        control=source["trainer"],
        code={
            **source["code"],
            **{
                m.__name__: data.digest(m.__file__)
                for m in (
                    crossfit_mass,
                    crossfit_mass_bank,
                    crossfit_mass_train,
                    fit_structure_train,
                    rel_bank_io,
                    rel_oof_train,
                )
            },
        },
        allow_promotion=False,
        allow_evaluation=False,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER, "parents": crossfit_mass_bank.parents()}


def make(arm):
    require(arm in ARMS, "unknown model")
    return adaptive_fit.make("structure")


def prepare(plan, root):
    rows = plan.fit_rows(data.TEACHER)
    require(plan.sha256 == data.PLAN and np.array_equal(rows, fit_projection.fit_rows()), "different role")
    role = root / "fit.u32"
    if not role.exists():
        root.mkdir(parents=True)
        with role.open("xb") as f:
            f.write(rows)
    require(
        not role.is_symlink() and data.digest(role) == data.sha(rows) and list(root.iterdir()) == [role],
        "existing fit or wrong role",
    )
    return plan.plan_sha256(data.TEACHER, **declaration(root)), isomer_fit.contract_digest(contract())


def validate_fit(doc):
    policy = contract()
    support = crossfit_mass_bank.receipt(BANK)
    schedule = doc["schedule"]
    require(
        doc["contract"] == policy
        and doc["trainer"] == policy["trainer"]
        and doc["binding"] == fit_projection._binding()
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["allow_promotion"] is False
        and schedule["bank"] == BANK
        and schedule["slots"] == support["stats"]["union"]
        and schedule["rows"] == crossfit_mass_train.ROWS
        and schedule["live"] == crossfit_mass_train.LIVE
        and schedule["negatives"] == crossfit_mass_train.SAMPLED
        and schedule["bucket_sha"] == crossfit_mass_train.BUCKET
        and schedule["real_owners"] == 70_902 * base.EPOCHS
        and schedule["without_sharing"] == support["stats"]["comparisons"] == 54_002_784
        and all(schedule[k] == support["files"][k] for k in ("maps", "prefix", "turn"))
        and all(
            doc[k]["parameters"] == 99_640_320
            and doc[k]["steps"] == 1680
            and np.shape(doc[k]["loss"]) == (24, 5)
            and np.isfinite(doc[k]["loss"]).all()
            and doc[k]["widths"] == schedule["bucket_sizes"]
            for k in ARMS
        ),
        "invalid catalogue-mass fit",
    )


def run(sources, *, profile):
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "changed job source")
    started = perf_counter()
    base.configure()
    inputs = fit_projection.load()
    table = crossfit_mass_train.Training(inputs, crossfit_mass_bank.read(BANK))
    report = dict(
        contract=spec,
        trainer=spec["trainer"],
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - started,
    )
    del inputs
    weights = {}
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        model, stats = crossfit_mass_train.optimize(
            arm, table, 2 if profile else base.EPOCHS, profile=profile
        )
        require(data.sha(model.prior.cpu().numpy()) == table.stats["prior"], "changed bit prior")
        if not profile:
            weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        report[arm] = dict(
            stats,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        del model
    report["elapsed_s"] = perf_counter() - started
    require(contract() == spec, "changed source while fitting")
    return weights, report


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def produce(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer(MODULE, sources, stats)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=produce, **declaration(root))
    report = dict(
        teacher=data.TEACHER,
        pin=pin,
        parent=model.reference(),
        weights=data.digest(model.artifact),
        allow_promotion=False,
        **stats,
    )
    validate_fit(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "profile", "fit", "worker"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    root = ROOT / "fit"
    if args.command == "worker":
        require(args.out_fd is not None, "missing controller")
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    with usage.Scope() as scope:
        if args.command == "plan":
            print("Pins", *prepare(panel_nested.Plan(), root), usage.process(), scope.report())
            return
        if args.command == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = fit(panel_nested.Plan(), root, args.pin, args.sources)
    report.update(process=usage.process(), scope=scope.report())
    if args.command == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print("Mass fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
