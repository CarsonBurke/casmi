"""Rotation of the same population-weighted catalogue objective."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    rotation_inputs,
    rotation_plan,
    rotation_support,
    round_fit,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("catalogue", "pair")
ROOT = Path("data/tmp/discovery_rotation_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())


def contract():
    require(len(rotation_support.RECEIPT_SHA) == 64, "unpublished rotations")
    require(
        ARMS[0] == "catalogue" and len(set(ARMS)) == len(ARMS) and ARMS[1:] == ("pair",),
        "wrong comparisons",
    )
    source = round_fit.contract()
    return dict(
        **{k: v for k, v in source.items() if k not in ("trainer", "code", "arms")},
        code={
            **source["code"],
            **{
                m.__name__: data.digest(m.__file__)
                for m in (
                    round_fit,
                    rotation_plan,
                    rotation_inputs,
                    rotation_support,
                    rotation_inputs.refit_model_catalogue,
                )
            },
        },
        rotation=rotation_support.RECEIPT_SHA,
        trainer=data.digest(DRIVER),
        arms=list(ARMS),
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def prepare(plan, root):
    sources = isomer_fit.contract_digest(contract())
    rows = fit_projection.fit_rows()
    require(plan.sha256 == data.PLAN and np.array_equal(rows, plan.fit_rows(data.TEACHER)), "role mismatch")
    role = root / "fit.u32"
    if root.exists():
        require(
            list(root.iterdir()) == [role] and not role.is_symlink() and data.digest(role) == data.sha(rows),
            "existing fit or differing role",
        )
    else:
        root.mkdir(parents=True)
        with role.open("xb") as out:
            out.write(rows)
    return plan.plan_sha256(data.TEACHER, **declaration(root)), sources


class OriginalObservations:
    """Pass through original all-acquisition evidence without loading alternatives."""

    def __init__(self, table):
        self.owners = table.owners

    def get(self, arm, ids):
        require(arm == "pair", "unsupported observation policy")
        return self.owners.observations(ids)


def check_addresses(table):
    """Check a representative of every epoch, including offsets beyond 32 bits."""
    low = (2**31 - 1) // table.bits.shape[1]
    high = (2**32 - 1) // table.bits.shape[1]
    n = len(table.bits) - 1
    addresses = torch.cat(
        (
            table.neg[:, :, 0].reshape(-1),
            table.neg[:, :, -1].reshape(-1),
            table.neg.new_tensor([i for i in (0, low, low + 1, high, high + 1, n - 1, n) if 0 <= i <= n]),
        )
    )
    long = addresses.long()
    expanded, groups, weights = table.gather(addresses)
    raw = table.bits[long]
    require(
        torch.equal(expanded, refit.unpack(raw, table.owners.shifts).to(expanded.dtype))
        and torch.equal(groups, table.family[long])
        and torch.equal(weights, table.importance[long]),
        "invalid expanded candidate address",
    )


def run(sources, *, profile):
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "source mismatch")
    base.configure()
    start = perf_counter()
    inputs = fit_projection.load()
    table = rotation_inputs.Training(inputs, isomer_support.load())
    observations = OriginalObservations(table)
    stats = dict(
        contract=spec,
        trainer=spec["trainer"],
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - start,
    )
    del inputs
    if profile:
        check_addresses(table)
    weights = {}
    for arm in ARMS:
        if arm == "catalogue":
            model, stats[arm] = isomer_fit.optimize(arm, table, profile=profile)
        else:
            model, stats[arm] = round_fit.train_arm(arm, table, observations, 2 if profile else base.EPOCHS)
        if not profile:
            weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        del model
    stats.update(
        elapsed_s=perf_counter() - start,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    require(spec == contract(), "changed sources while fitting")
    return weights, stats


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer("scripts.discovery.rotation_fit", sources, stats)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=train, **declaration(root))
    require(
        stats["contract"] == contract()
        and stats["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER)),
        "fit provenance mismatch",
    )
    return dict(
        teacher=data.TEACHER, pin=pin, parent=model.reference(), weights=data.digest(model.artifact), **stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "profile", "fit", "worker"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    root = ROOT / "fit"
    if args.command == "worker":
        require(args.out_fd is not None, "use the training controller")
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    if args.command == "plan":
        print("Pins", *prepare(panel_nested.Plan(), root))
        return
    with usage.Scope() as scope:
        if args.command == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = fit(panel_nested.Plan(), root, args.pin, args.sources)
    report.update(allow_promotion=False, process=usage.process(), scope=scope.report())
    if args.command == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print("Rotation fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
