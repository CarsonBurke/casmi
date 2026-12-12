"""Match the Structure fit while learning reciprocal assignments of measured fragments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import capacity, join_objective
from scripts.discovery import (
    adaptive_fit,
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    rotation_fit,
    rotation_inputs,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = join_objective.ARMS
ROOT = Path("data/tmp/discovery_join_fit_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.join_fit"


def contract():
    from scripts.discovery import counterjoin

    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (rotation_fit, capacity, capacity.tower, join_objective, adaptive_fit, counterjoin):
        code[module.__name__] = data.digest(module.__file__)
    require(len(counterjoin.RECEIPT_SHA) == 64, "unreleased exchanges")
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        counterjoin=counterjoin.RECEIPT_SHA,
        architecture="structure",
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


def make(arm):
    require(arm in ARMS, "unknown objective")
    return adaptive_fit.make("structure")


def schedule(rows, live, exchanges):
    """One exchange per eligible visit, exhaust each owner's links before repeating."""
    index = exchanges.index
    degree = np.sum(index >= 0, axis=1)
    require(
        rows.shape[1:] == live.shape
        and np.array_equal(index >= 0, np.arange(index.shape[1]) < degree[:, None])
        and np.array_equal(index >= 0, exchanges.partner >= 0)
        and np.array_equal(index >= 0, exchanges.counter >= 0)
        and 0 < degree.max() <= len(rows),
        "noncompact or unscheduled fragment substitutions",
    )
    active = live & (degree[rows] > 0)
    count = active.sum(axis=2)
    require((count.sum(axis=1) == np.count_nonzero(degree)).all(), "incomplete visits")
    packed = np.zeros((*count.shape, 5, count.max()), dtype=np.int64)
    # Work one epoch at a time. No per-update compaction or host synchronization.
    for epoch, mask in enumerate(active):
        batch, pos = np.nonzero(mask)
        owner = rows[epoch, batch, pos]
        k = epoch % degree[owner]
        slot = np.cumsum(mask, axis=1)[batch, pos] - 1
        packed[epoch, batch, :, slot] = np.stack(
            (
                pos,
                exchanges.partner[owner, k],
                index[owner, k],
                exchanges.counter[owner, k],
                np.ones_like(pos),
            ),
            axis=1,
        )
    return packed


def upload(owners, table):
    from scripts.discovery import counterjoin

    source = counterjoin.load()
    require(np.array_equal(owners, source.owners), "changed exchange owner axis")
    plan = schedule(table.rows.cpu().numpy(), table.live.cpu().numpy(), source)
    table.stats.update(
        exchanges=len(source.bits),
        exchange_visits=int(plan[:, :, 4].sum()),
        exchange_width=plan.shape[-1],
        exchange_schedule=data.sha(plan),
    )
    device = table.bits.device
    return torch.from_numpy(plan).to(device), torch.tensor(source.bits, device=device)


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        super().__init__("structure", table, None)
        self.arm = arm
        self.schedule, self.products = extra
        self.edges = torch.empty_like(self.schedule[0, 0])
        self.totals = torch.zeros(7, device="cuda")

    def select(self, epoch, batch):
        self.edges.copy_(self.schedule[epoch, batch])
        return super().select(epoch, batch)

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        owners = self.table.owners
        partner = self.edges[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = join_objective.objective(
                self.net,
                *owners.observations(self.ids),
                owners.fingerprints(self.ids),
                owners.groups[self.ids],
                self.live,
                *self.table.gather(self.addr[:width]),
                anchor=self.edges[0],
                partner=owners.observations(partner),
                partner_bits=owners.fingerprints(partner),
                swapped=isomer_fit.project(self.products, self.edges[2:4].flatten()),
                active=self.edges[4].bool(),
                arm=self.arm,
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


def optimize(arm, table, extra, epochs):
    train = Update(arm, table, extra)
    graphs, timers, history = {}, [], []
    steps = 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Graphs keep no outputs between invocations. Model, optimizer and per-owner
    # history were allocated before capture and all bucket replays are serial.
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.stream(stream):
        for epoch in range(epochs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            train.totals.zero_()
            for b in range(len(table.live)):
                width = train.select(epoch, b)
                if steps < 4:
                    train(width)
                else:
                    if width not in graphs:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool, stream=stream):
                            train(width)
                        graphs[width] = graph
                    graphs[width].replay()
                steps += 1
            history.append(train.totals.clone())
            end.record()
            timers.append((start, end))
    torch.cuda.current_stream().wait_stream(stream)
    losses = (torch.stack(history) / len(table.owners.packed)).cpu().numpy()
    require(
        np.isfinite(losses).all()
        and int(train.optimizer.state[train.net.mass]["step"]) == steps == epochs * len(table.live),
        "invalid training trajectory",
    )
    times = [a.elapsed_time(b) * 1e-3 for a, b in timers]
    print(arm, steps, sum(times), losses[-1].tolist(), flush=True)
    return train.net, dict(
        steps=steps,
        seconds=times,
        loss=losses.tolist(),
        widths=sorted(graphs),
        parameters=sum(p.numel() for p in train.net.parameters()),
    )


def run(sources, *, profile):
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "invalid source identity")
    base.configure()
    start = perf_counter()
    inputs = fit_projection.load()
    table = rotation_inputs.Training(inputs, isomer_support.load())
    extra = upload(inputs.spectra.owners, table)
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
        model, result = optimize(arm, table, extra, 2 if profile else base.EPOCHS)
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
        print("Join fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
