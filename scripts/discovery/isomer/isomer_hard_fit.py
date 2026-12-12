"""Repeat 38057's catalogue training with two weightings of the same mined rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import isomer_fit as previous
from scripts.discovery import panel_nested
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data

ROOT = Path("data/tmp/discovery_isomer_hard_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
FIT = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
ARMS = ("stratified", "hard")
contract_digest = previous.contract_digest


def original():
    file = previous.ROOT / "fit" / "fit.json"
    data.require(data.digest(file) == FIT, "changed baseline receipt")
    record = json.loads(file.read_bytes())
    data.require(
        record["trainer"] == data.digest(previous.__file__) and record["contract"] == previous.contract(),
        "changed base training or model",
    )
    return record


def contract():
    from scripts.discovery import fit_projection, fit_worker, isomer_hard_support

    data.require(len(fit_projection.RECEIPT_SHA) == 64, "unpublished fit projection")

    data.require(len(isomer_hard_support.RECEIPT_SHA) == 64, "unpublished hard support")
    return dict(
        **original()["contract"],
        fit_projection=fit_projection.RECEIPT_SHA,
        projection_loader=data.digest(fit_projection.__file__),
        serialization=data.digest(fit_worker.__file__),
        baseline_fit=FIT,
        baseline_trainer=data.digest(previous.__file__),
        hard_support=isomer_hard_support.RECEIPT_SHA,
        hard_loader=data.digest(isomer_hard_support.__file__),
        encoder="catalogue",
        arms=list(ARMS),
    )


def declaration(root):
    return {**previous.declaration(root), "producer": DRIVER}


def proposal(bank):
    """Verify inverse inclusion factors and build the equal-weight view for 38057."""
    draw = np.diff(bank.off)
    eligible = bank.population
    hard = bank.hard_count
    data.require(
        np.array_equal(hard, np.minimum(16, eligible))
        and np.array_equal(draw, np.minimum(32, eligible))
        and bank.log_weight.dtype == np.float32
        and bank.log_weight.shape == (len(bank.bits),),
        "unexpected hard support sizes",
    )
    tail = eligible - hard
    sampled = draw - hard
    log_tail = np.log(np.maximum(tail, 1) / np.maximum(sampled, 1)).astype(np.float32)
    group = np.repeat(np.arange(len(draw)), draw)
    mined = np.arange(len(group)) < bank.off[group] + hard[group]
    expected = np.where(mined, np.float32(0), log_tail[group])
    data.require(np.array_equal(bank.log_weight, expected), "wrong stratified weights")
    flat = np.log(np.maximum(eligible, 1) / np.maximum(draw, 1)).astype(np.float32)
    for weights in (expected, flat[group]):
        mass = np.bincount(group, weights=np.exp(weights.astype(np.float64)), minlength=len(draw))
        data.require(np.allclose(mass, eligible, rtol=1.0e-6, atol=0), "changed population mass")
    view = SimpleNamespace(
        owners=bank.owners,
        group=bank.group,
        binding=bank.binding,
        bits=bank.bits,
        off=bank.off,
        population=eligible,
        log_weight=flat,
    )
    return view, dict(
        stratified=data.sha(expected),
        hard=data.sha(flat[group]),
        targeted=int(mined.sum()),
        tail=int((~mined).sum()),
        different=int((expected != flat[group]).sum()),
    )


def prepare(plan, root):
    data.require(plan.sha256 == data.PLAN, "unexpected teacher")
    pin = contract_digest(contract())
    root.mkdir(parents=True, exist_ok=False)
    with (root / "fit.u32").open("xb") as stream:
        stream.write(plan.fit_rows(data.TEACHER))
    return plan.plan_sha256(data.TEACHER, **declaration(root)), pin


def run(inputs):
    from scripts.discovery import isomer_hard_support

    base.configure()
    started = perf_counter()
    source = contract()
    baseline = original()
    data.require(inputs.binding == baseline["binding"], "changed training examples")
    bank = isomer_hard_support.load()
    view, corrections = proposal(bank)
    table = previous.Training(inputs, view)
    data.require(table.stats == baseline["schedule"], "changed schedule or layout")
    importance = {
        "hard": table.importance,
        "stratified": torch.as_tensor(np.append(bank.log_weight, np.float32(0)), device="cuda"),
    }
    del view, bank
    stats = dict(
        contract=source,
        binding=inputs.binding,
        trainer=data.digest(DRIVER),
        schedule=table.stats,
        corrections=corrections,
        upload_s=perf_counter() - started,
        kernel=base.KERNEL,
        batch=data.BATCH,
    )
    print("Corrections", corrections, flush=True)
    weights = {}
    for arm in ARMS:
        table.importance = importance[arm]
        data.require(
            data.sha(table.importance[:-1].cpu().numpy()) == corrections[arm], "altered sample correction"
        )
        model, detail = previous.optimize("catalogue", table, profile=False)
        data.require(
            detail["steps"] == baseline["catalogue"]["steps"]
            and detail["parameters"] == baseline["catalogue"]["parameters"],
            "changed optimization or architecture",
        )
        stats[arm] = dict(**detail, weighting=arm)
        weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        del model
        print(arm, detail["replay_ms"], "ms per batch", flush=True)
    stats.update(
        elapsed_s=perf_counter() - started,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    data.require(contract() == source, "changed source after fit")
    return weights, stats


def worker(sources, out_fd):
    """The process with model access only consumes explicitly scoped assets."""
    from scripts.discovery import fit_projection, fit_worker

    data.require(sources == contract_digest(contract()), "changed worker inputs")
    data.require(type(out_fd) is int and out_fd >= 3, "missing model output stream")
    weights, report = run(fit_projection.load())
    data.require(contract_digest(report["contract"]) == sources, "changed worker pin")
    fit_worker.publish(out_fd, weights, report)


def fit(plan, root, pin, sources):
    from scripts.discovery import fit_worker

    data.require(sources == contract_digest(contract()), "changed source before fit")
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer("scripts.discovery.isomer_hard_fit", sources, stats)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=train, **declaration(root))
    data.require(
        contract_digest(stats["contract"]) == sources and data.digest(DRIVER) == stats["trainer"],
        "unmatched worker output",
    )
    return dict(
        teacher=data.TEACHER, pin=pin, parent=model.reference(), weights=data.digest(model.artifact), **stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "fit", "worker"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.sources, args.out_fd)
        return
    root = ROOT / "fit"
    plan = panel_nested.Plan()
    if args.command == "plan":
        print("Pins", *prepare(plan, root))
        return
    with usage.Scope() as scope:
        result = fit(plan, root, args.pin, args.sources)
    result.update(scope=scope.report(), process=usage.process(), allow_promotion=False)
    path = root / "fit.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Frozen", data.digest(path), result["scope"], result["process"], flush=True)


if __name__ == "__main__":
    main()
