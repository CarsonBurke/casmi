"""Isolate evidence preservation, online competitor replay and model capacity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import capacity, pair_objective, replay_rivals
from scripts.discovery import (
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    recurrence_spectra,
    rotation_fit,
    rotation_inputs,
    round_fit,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("recurrence", "replay", "wide", "structure", "adaptive")
PROJECTIONS = {arm: "recurrence" if arm in ("recurrence", "adaptive") else "original" for arm in ARMS}
REPLAY = ("replay", "adaptive")
ROOT = Path("data/tmp/discovery_adaptive_fit_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.adaptive_fit"


def contract():
    parent = rotation_fit.contract()
    code = dict(parent["code"])
    for module in (rotation_fit, capacity, capacity.tower, replay_rivals, recurrence_spectra):
        code[module.__name__] = data.digest(module.__file__)
    require(len(recurrence_spectra.FIT) == len(recurrence_spectra.RECEIVER) == 64, "unsigned inputs")
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        replay=list(REPLAY),
        projections=PROJECTIONS,
        recurrence_fit=recurrence_spectra.FIT,
        recurrence_receiver=recurrence_spectra.RECEIVER,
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
    require(arm in ARMS, "unknown model")
    width = recurrence_spectra.WIDTH if PROJECTIONS[arm] == "recurrence" else base.refit.WIDTH
    return capacity.make(arm, width)


def upload(original, new, device):
    """The ablation changes evidence while holding all physical exposures fixed."""
    require(
        new.sha256 == recurrence_spectra.FIT
        and new.width == recurrence_spectra.WIDTH
        and all(
            np.array_equal(getattr(original, k), getattr(new, k)) for k in ("owners", "owner_offsets", "scan")
        ),
        "different measured role",
    )
    return round_fit.upload([new], original.owners, int(np.diff(new.indptr).max()), device)


class Update:
    """One training graph with mutable inputs and all cross-step state held externally."""

    def __init__(self, arm, table, alternate):
        torch.manual_seed(37883)
        self.net = make(arm).cuda()
        self.net.prior.copy_(table.prior)
        self.replay = replay_rivals.Replay(table) if arm in REPLAY else None
        self.obs = alternate if PROJECTIONS[arm] == "recurrence" else None
        self.table = table
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
        )
        self.ids = torch.empty_like(table.rows[0, 0])
        self.live = torch.empty_like(table.live[0])
        self.addr = torch.empty_like(table.neg[0, 0])
        self.denom = len(table.owners.packed) / len(table.live)
        self.totals = torch.zeros(5, device="cuda")

    def select(self, epoch, batch):
        self.ids.copy_(self.table.rows[epoch, batch])
        self.live.copy_(self.table.live[batch])
        self.addr.copy_(self.table.neg[epoch, batch])
        self.rate.copy_(self.table.lr[epoch, batch])
        return int(self.table.widths[epoch, batch])

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        ids = self.ids
        owners = self.table.owners
        addresses = self.addr[:width]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            measurement = (
                owners.observations(ids) if self.obs is None else (self.obs[0][ids].long(), self.obs[1][ids])
            )
            args = (
                self.net,
                *measurement,
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                *self.table.gather(addresses),
            )
            if self.replay is None:
                losses = pair_objective.objective(*args, kernel=base.KERNEL)
            else:
                losses = replay_rivals.objective(
                    *args, replay=self.replay, ids=ids, addresses=addresses, kernel=base.KERNEL
                )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


def optimize(arm, table, alternate, epochs):
    train = Update(arm, table, alternate)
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
    if train.replay is not None:
        replay = train.replay
        require(
            (replay.steps[: replay.count] == epochs).all().item()
            and (replay.steps[replay.count :] == 0).all().item(),
            "incomplete replay visits",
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
    alternate = upload(inputs.spectra, recurrence_spectra.load_fit(), table.bits.device)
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
        model, result = optimize(arm, table, alternate, 2 if profile else base.EPOCHS)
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
        print("Adaptive fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
