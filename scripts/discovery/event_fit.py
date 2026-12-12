"""Common signed trainer for directed physical likelihood experiments.

Trials define a table, network, learning objective and a fixed source contract.
The controller keeps outcome-free inference separate from the sole authorized
training stream. CUDA graphs are captured after four real updates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    catalogue_fit,
    cleavage_fit,
    fit_projection,
    fit_worker,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    rel_reader_data,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def declaration(trial, root):
    return {**base.declaration(root), "producer": trial.DRIVER}


def contract(trial, inputs, *modules):
    return dict(
        schema=f"casmi.discovery.{trial.MODULE}.v1",
        trainer=data.digest(trial.DRIVER),
        plan=data.PLAN,
        teacher=[0],
        upstream=inputs,
        base=cleavage_fit.contract(),
        common=data.digest(__file__),
        code={m.__name__: data.digest(m.__file__) for m in modules},
        epochs=trial.EPOCHS,
        batch=trial.BATCH,
        models=list(trial.ARMS),
        allow_promotion=False,
    )


def train(trial, table, targets, device, cap, arm, profile):
    order, live, rates = device
    torch.manual_seed(37883)
    net = trial.make(arm).cuda()
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.025, fused=True, capturable=True)
    ids, active = torch.empty_like(order[0, 0]), torch.empty_like(live[0, 0])
    totals = torch.zeros(len(trial.METRICS), device="cuda")
    bad = torch.zeros((), dtype=torch.bool, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=True)
        sums, overflow = trial.measure(net, arm, table, ids, cap, targets[ids], active)
        bad.logical_or_(overflow)
        (sums[0] / trial.BATCH).backward()
        optimizer.step()
        totals.add_(sums.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    times, history = [], []
    start = perf_counter()
    with torch.cuda.stream(stream):
        for epoch in range(len(order)):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            totals.zero_()
            for b in range(order.size(1)):
                ids.copy_(order[epoch, b])
                active.copy_(live[epoch, b])
                rate.copy_(rates[epoch, b])
                if epoch == 0 and b < 4:
                    update()
                    continue
                if epoch == 0 and b == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        update()
                graph.replay()
            history.append(totals.clone())
            right.record()
            times.append((left, right))
    torch.cuda.current_stream().wait_stream(stream)
    summary = torch.stack(history).cpu().numpy()
    steps = order.shape[0] * order.shape[1]
    require(
        not bad.item()
        and np.isfinite(summary).all()
        and {int(s["step"]) for s in optimizer.state.values()} == {steps}
        and len(optimizer.state) == sum(p.requires_grad for p in net.parameters())
        and (profile or (summary[:, -1] == (targets < table.store.width).sum().item()).all()),
        "invalid steps, gradients or packed input",
    )
    report = dict(
        steps=steps,
        seconds=[a.elapsed_time(b) / 1e3 for a, b in times],
        elapsed_s=perf_counter() - start,
        columns=trial.METRICS[:-1],
        history=(summary[:, :-1] / summary[:, -1:]).tolist(),
        reached=summary[:, -1].tolist(),
        parameters=sum(p.numel() for p in net.parameters()),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(arm, steps, report["seconds"], report["history"][-1], flush=True)
    return {k: t.cpu() for k, t in net.state_dict().items()} if not profile else {}, report


def run(trial, sources, *, profile):
    cfg = trial.contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed fitting policy")
    base.configure()
    start = perf_counter()
    table = trial.Table("fit")
    targets = rel_reader_data.upload(
        np.frombuffer(cleavage_fit.TARGET.read_bytes(), np.uint8).astype(np.int64)
    )
    require(
        len(table) == len(targets) == 70902
        and targets.max().item() <= table.store.width
        and all(table.proof[k] == v for k, v in cfg["upstream"].items()),
        "wrong training inputs",
    )
    torch.cuda.synchronize()
    upload = perf_counter() - start
    cost = table.cost
    ids, valid, cap = cleavage_fit.schedule(cost, trial.EPOCHS, trial.BATCH)
    rates = base.learning_rates(np.prod(ids.shape[:2])).reshape(ids.shape[:2])
    keep = (slice(0, 2), slice(0, 48)) if profile else slice(None)
    dev = tuple(rel_reader_data.upload(np.ascontiguousarray(x[keep])) for x in (ids, valid, rates))
    fill = (cost.sum(0) / np.array(cap) / ids.shape[1]).tolist()
    print("Loaded", upload, cap, fill, flush=True)
    states, reports = {}, {}
    for arm in trial.ARMS:
        states[arm], reports[arm] = train(trial, table, targets, dev, cap, arm, profile)
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite state")
    stats = dict(
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        capacity=cap,
        useful=fill,
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(trial.contract() == cfg, "changed during fitting")
    return states, stats


def verify(trial, pin):
    root = trial.ROOT / "fit"
    header = root / "fit.json"
    raw = header.read_bytes()
    require(len(pin) == 64 and data.sha(np.frombuffer(raw, np.uint8)) == pin, "changed fit")
    doc = json.loads(raw)
    plan = panel_nested.Plan()
    parent = panel_ancestry.Parent(**doc["parent"])
    decl = trial.declaration(root)
    steps = (70902 + trial.BATCH - 1) // trial.BATCH * trial.EPOCHS
    require(
        doc["contract"] == trial.contract()
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and Path(parent.artifact) == decl["output"]
        and Path(parent.receipt) == decl["receipt"]
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["inputs"]["n"] == 70902
        and all(doc["inputs"][k] == v for k, v in doc["contract"]["upstream"].items())
        and doc["allow_promotion"] is False
        and tuple(doc["reports"]) == trial.ARMS
        and all(r["steps"] == steps for r in doc["reports"].values()),
        "invalid family lineage",
    )
    verified = panel_ancestry.verify({"physical": parent}, **panel_spectra.observed_sources())
    require(verified["physical"] == doc["weights"], "wrong learned evidence")
    return doc


def models(trial, pin):
    doc = verify(trial, pin)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == trial.ARMS, "invalid checkpoint arms")
    nets = {}
    for name, state in states.items():
        net = trial.make(name)
        net.load_state_dict(state)
        nets[name] = net.eval().cuda()
    require(identity == panel_ancestry._identity(path), "modified during load")
    return nets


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
            print(scope.report())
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
        with path.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])
