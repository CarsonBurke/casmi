"""Train three missing clean comparison cells on precisely the 37936 fit role."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from casmi.retrieval import spec2fp_window
from scripts.discovery import panel_nested, panel_targets, refit_spectra, refit_structure
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_history as history

ROOT = Path("data/tmp/discovery_refit_model_history_20261211")
FIT = ROOT / "fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
BASE_ROLE = "43de0e6ea3591f1f3e0a2b566b5d473b5f028adb7fa8b7f6ced0e2df760faf47"


def declaration():
    return dict(base.declaration(FIT), producer=DRIVER)


def sources():
    return dict(
        adapter=data.contract(),
        retriever=data.digest(spec2fp_window.__file__),
        trainer=data.digest(__file__),
        schedule=data.digest(base.__file__),
        model=data.digest(history.__file__),
    )


def checked_role(binding):
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    data.require(digest == BASE_ROLE, "mismatched 37936 role")


def inputs(plan):
    data.require(plan.sha256 == data.PLAN, "wrong training plan")
    source = plan.fit_rows(data.TEACHER)
    labels = panel_targets.load()
    ix = labels.teacher(plan, data.TEACHER)
    structure = refit_structure.load().for_fit(source, teacher=data.TEACHER)
    batch = data._join(source, labels, ix, structure, refit_spectra.load())
    checked_role(batch.binding)
    return batch, structure.mass


def batches(batch, mass, profile):
    rows, mask = data.grouped_batches(batch.groups, 1 if profile else base.EPOCHS)
    if profile:
        rows, mask = rows[:, :24], mask[:24]
    lr = base.learning_rates(base.EPOCHS * len(mask))[: np.prod(rows.shape[:2])].reshape(rows.shape[:2])
    plan = history.schedule(batch.groups, mass, rows, mask)
    arrays = tuple(
        torch.as_tensor(x, device="cuda") for x in (rows, mask, lr, plan.pool, plan.columns, plan.swap)
    )
    return arrays, plan.stats


def train_arm(arm, table, prior, schedule, profile):
    order, masks, rates, pools, slates, swaps = schedule
    torch.manual_seed(37883)
    model = history.build(arm).cuda()
    legacy = isinstance(model, history.StageA)
    if not legacy:
        model.prior.copy_(prior[: history.M2])
    lr = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, fused=True, capturable=True)
    totals = torch.zeros(4, device="cuda")
    normalizer = data.BATCH if profile else len(table.packed) / len(masks)
    rows, valid = torch.empty_like(order[0, 0]), torch.empty_like(masks[0])
    if legacy:
        packed = table.packed[:, : model.fp_bits // 8]
        pool, columns, swap = (torch.empty_like(x[0, 0]) for x in (pools, slates, swaps))

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if legacy:
                losses = history.losses(
                    model, *table.observations(rows), packed[pool], table.shifts, valid, columns, swap
                )
            else:
                bits = refit.unpack(table.packed[rows, : history.M2 // 8], table.shifts).float()
                losses = (
                    refit.objective(
                        model, *table.observations(rows), bits, table.groups[rows], valid, kernel=base.KERNEL
                    )
                    / normalizer
                )
        losses[0].backward()
        opt.step()
        totals.add_(losses.detach())

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    steps, trace, times = 0, [], []
    with torch.cuda.stream(stream):
        for epoch, ids in enumerate(order):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            totals.zero_()
            for j, ix in enumerate(ids):
                rows.copy_(ix)
                valid.copy_(masks[j])
                lr.copy_(rates[epoch, j])
                if legacy:
                    pool.copy_(pools[epoch, j])
                    columns.copy_(slates[epoch, j])
                    swap.copy_(swaps[epoch, j])
                if steps < 4:
                    step()
                else:
                    if steps == 4:
                        with torch.cuda.graph(graph, stream=stream):
                            step()
                        if profile:
                            start.record()
                    graph.replay()
                steps += 1
            stop.record()
            trace.append(totals.clone())
            times.append((start, stop))
    torch.cuda.current_stream().wait_stream(stream)
    loss = (torch.stack(trace) / len(masks)).cpu().numpy()
    data.require(np.isfinite(loss).all(), "nonfinite training loss")
    data.require(int(opt.state[model.mass]["step"].item()) == steps, "missing update")
    seconds = [a.elapsed_time(b) / 1000 for a, b in times]
    stats = dict(
        arm=arm,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=seconds,
        replay_ms=1000 * sum(seconds) / (steps - 4 if profile else steps),
    )
    if not profile:
        stats["loss"] = loss.tolist()
        if legacy:
            stats["calibration"] = [
                float(x.detach().item()) for x in (model.tau_joint(), model.alpha_nb(), model.nb_scale())
            ]
    print(arm, stats["replay_ms"], "ms per batch", flush=True)
    return model, stats


def run(plan, *, profile):
    started = perf_counter()
    batch, mass = inputs(plan)
    arrays, slate_stats = batches(batch, mass, profile)
    table = data.Device(batch)
    prior = table.prior()
    torch.cuda.synchronize()
    setup = perf_counter() - started
    print("Slates", slate_stats, "including setup", setup, flush=True)
    weights, stats = {}, {}
    for arm in history.ARMS:
        model, stats[arm] = train_arm(arm, table, prior, arrays, profile)
        if not profile:
            weights[arm] = {k: value.cpu() for k, value in model.state_dict().items()}
        del model
    return weights, dict(
        arms=stats,
        slates=slate_stats,
        binding=batch.binding,
        setup=setup,
        elapsed=perf_counter() - started,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("command", choices=("plan", "profile", "fit"))
    args.add_argument("--pin")
    option = args.parse_args()
    plan = panel_nested.Plan()
    data.require(plan.sha256 == data.PLAN, "wrong plan")
    if option.command == "plan":
        FIT.mkdir(parents=True, exist_ok=False)
        plan.fit_rows(data.TEACHER).tofile(FIT / "fit.u32")
        print("Teacher", plan.plan_sha256(data.TEACHER, **declaration()))
        return
    base.configure()
    report = dict(sources=sources(), teacher=data.TEACHER, pin=option.pin, allow_promotion=False)

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        weights, stats = run(plan, profile=False)
        data.require(sources() == report["sources"], "changed source")
        report.update(stats)
        return lambda stream: torch.save(weights, stream)

    with usage.Scope() as scope:
        if option.command == "fit":
            parent = plan.fit(data.TEACHER, expected_plan_sha256=option.pin, train=train, **declaration())
            report.update(parent=parent.reference(), weights=data.digest(parent.artifact))
        else:
            _, stats = run(plan, profile=True)
            report.update(stats)
    report.update(scope=scope.report(), process=usage.process())
    if option.command == "fit":
        path = FIT / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Frozen", data.digest(path), report["elapsed"], report["process"])
    else:
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
