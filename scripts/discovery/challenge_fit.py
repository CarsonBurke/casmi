"""Controlled single-model fits on a shared rotating training stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import acquisition, exchange, isomer, pair_objective, risk, tower
from scripts.discovery import (
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    rotation_fit,
    rotation_inputs,
    round_fit,
    view_spectra,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("risk", "exchange", "acquisition", "tower", "joint")
ROOT = Path("data/tmp/discovery_challenge_fit_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.challenge_fit"


def contract():
    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (rotation_fit, acquisition, exchange, risk, tower):
        code[module.__name__] = data.digest(module.__file__)
    return {**parent, "code": code, "arms": list(ARMS), "trainer": data.digest(DRIVER)}


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def prepare(plan, root):
    rows = fit_projection.fit_rows()
    require(plan.sha256 == data.PLAN and np.array_equal(rows, plan.fit_rows(data.TEACHER)), "role mismatch")
    role = root / "fit.u32"
    if root.exists():
        require(
            list(root.iterdir()) == [role] and not role.is_symlink() and data.digest(role) == data.sha(rows),
            "occupied output or changed role",
        )
    else:
        root.mkdir(parents=True)
        with role.open("xb") as out:
            out.write(rows)
    return plan.plan_sha256(data.TEACHER, **declaration(root)), isomer_fit.contract_digest(contract())


def make(arm):
    require(arm in ARMS, "unknown treatment")
    if arm in ("tower", "joint"):
        return tower.make()
    return isomer.Isomer("catalogue")


class Complement:
    """Look up both measured halves by owner, leaving originals untouched."""

    def __init__(self, owners, table):
        self.n = len(owners)
        views = view_spectra.load_fit()
        require(len(views) == 2, "missing complementary measurements")
        self.data = round_fit.upload(views, owners, table.indices.shape[1], table.indices.device)

    def __call__(self, ids):
        index, values = self.data
        return (index[ids].long(), values[ids]), (index[ids + self.n].long(), values[ids + self.n])


def loss(arm, model, args, views=None):
    if arm in ("acquisition", "joint"):
        require(views is not None, "missing physical views")
        if arm == "joint":
            return acquisition.objective(
                model, *args, views=views, kernel=base.KERNEL, expanded=risk.expanded, extra=exchange.penalty
            )
        return acquisition.objective(model, *args, views=views, kernel=base.KERNEL)
    require(views is None, "unexpected training views")
    objective = {"risk": risk.objective, "exchange": exchange.objective, "tower": pair_objective.objective}[
        arm
    ]
    return objective(model, *args, kernel=base.KERNEL)


def train(arm, table, views, epochs):
    """One optimizer and trajectory. Each graph contains the complete update."""
    torch.manual_seed(37883)
    model = make(arm).cuda()
    model.prior.copy_(table.prior)
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, weight_decay=0.025, fused=True, capturable=True
    )
    ids, live, addr = (torch.empty_like(a) for a in (table.rows[0, 0], table.live[0], table.neg[0, 0]))
    owners = table.owners
    totals = torch.zeros(5, device="cuda")
    denom = len(owners.packed) / len(table.live)
    needs_views = arm in ("acquisition", "joint")

    def step(width):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            args = (
                *owners.observations(ids),
                owners.fingerprints(ids),
                owners.groups[ids],
                live,
                *table.gather(addr[:width]),
            )
            losses = loss(arm, model, args, views(ids) if needs_views else None)
        (losses[0] / denom).backward()
        optimizer.step()
        totals.add_(losses.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, history, timers = {}, [], []
    steps = 0
    # Each graph is a full step, not a forward whose saved tensors would be
    # consumed by another capture. All persistent state lives outside the pool.
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.stream(stream):
        for epoch in range(epochs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            totals.zero_()
            for b in range(len(table.live)):
                ids.copy_(table.rows[epoch, b])
                live.copy_(table.live[b])
                addr.copy_(table.neg[epoch, b])
                rate.copy_(table.lr[epoch, b])
                width = int(table.widths[epoch, b])
                if steps < 4:
                    step(width)
                else:
                    if width not in graphs:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool, stream=stream):
                            step(width)
                        graphs[width] = graph
                    graphs[width].replay()
                steps += 1
            history.append(totals.clone())
            end.record()
            timers.append((start, end))
    torch.cuda.current_stream().wait_stream(stream)
    losses = (torch.stack(history) / len(owners.packed)).cpu().numpy()
    require(
        np.isfinite(losses).all()
        and int(optimizer.state[model.mass]["step"]) == steps == epochs * len(table.live),
        "invalid loss or missing updates",
    )
    times = [a.elapsed_time(b) * 1e-3 for a, b in timers]
    print(arm, steps, "steps", sum(times), "s", losses[-1].tolist(), flush=True)
    return model, dict(
        steps=steps,
        seconds=times,
        loss=losses.tolist(),
        widths=sorted(graphs),
        parameters=sum(p.numel() for p in model.parameters()),
    )


def run(sources, *, profile):
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "invalid source identity")
    base.configure()
    start = perf_counter()
    inputs = fit_projection.load()
    table = rotation_inputs.Training(inputs, isomer_support.load())
    views = Complement(inputs.spectra.owners, table.owners)
    stats = dict(
        contract=spec,
        trainer=spec["trainer"],
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - start,
    )
    del inputs
    if profile:
        rotation_fit.check_addresses(table)
    weights = {}
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        model, result = train(arm, table, views, 2 if profile else base.EPOCHS)
        if not profile:
            weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        stats[arm] = dict(
            result,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        del model
    stats.update(
        elapsed_s=perf_counter() - start,
        allocated_gib=max(stats[a]["allocated_gib"] for a in ARMS),
        reserved_gib=max(stats[a]["reserved_gib"] for a in ARMS),
    )
    require(spec == contract(), "changed source while training")
    return weights, stats


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def produce(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer(MODULE, sources, stats)

    model = plan.fit(data.TEACHER, expected_plan_sha256=pin, train=produce, **declaration(root))
    require(
        stats["contract"] == contract()
        and stats["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER)),
        "training role mismatch",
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
        require(args.out_fd is not None, "missing controller")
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
        print("Challenge fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
