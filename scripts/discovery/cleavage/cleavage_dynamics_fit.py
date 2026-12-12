"""Matched optimizer trials on the 40077 factor reader and physical 39845 menus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import optim, usage
from casmi.inverse import cleavage_dynamics as dynamics
from scripts.discovery import (
    catalogue_fit,
    cleavage_fit,
    event_fit,
    fit_projection,
    fit_routes_target,
    fit_worker,
    isomer_fit,
    panel_nested,
    path_device,
    refit_model,
    route_training,
)
from scripts.discovery import conditional_cleavage_fit as parent
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_dynamics_20261212")
MODULE = "scripts.discovery.cleavage_dynamics_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = ("recent", "sustain", "angular")
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
TRIAL = sys.modules[__name__]


def make(arm):
    require(arm in (*ARMS, "factor"), "unknown dynamics arm")
    return parent.make("factor")


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    base = parent.contract()
    cfg = event_fit.contract(TRIAL, base["upstream"], parent, refit_model, dynamics, optim, route_training)
    return dict(cfg, factor=base, optimizer="AdamW .9/.98, norm-preserving angular on chemical maps")


def rates(arm, shape):
    """Keep the exact warmup and peak. Shift the start of cooldown to the final pass."""
    require(arm in (*ARMS, "factor") and shape[0] == EPOCHS, "wrong optimizer or schedule")
    n = int(np.prod(shape))
    original = refit_model.learning_rates(n)
    if arm in ("factor", "recent"):
        return original.reshape(shape)
    step = np.arange(1, n + 1) / n
    phase = np.maximum(1 - EPOCHS * (1 - step), 0.0)
    sustain = 0.0025 * (0.55 + 0.45 * np.cos(np.pi * phase))
    return np.where(step < 0.04, original, sustain).astype(np.float32).reshape(shape)


def diagnostics(records, initial, rate):
    """Unpack a few on-trajectory snapshots after all timed steps have finished."""
    retention = np.cumprod(1.0 - dynamics.DECAY * rate.ravel().astype(float))
    rows = {}
    names = ["+".join(group) for group in dynamics.GROUPS]
    for step, (before, after, gradients, raw) in records.items():
        previous = before * (1 - dynamics.DECAY * rate.ravel()[step - 1])
        update = after - previous
        displacement = after - initial * retention[step - 1]
        batch = torch.stack((gradients, update, displacement)).cpu().double()
        masses = torch.linalg.svdvals(batch).square()
        shares = masses[..., 0] / masses.sum(-1).clamp_min(1e-30)
        norms = masses.sum(-1).sqrt()
        descent = -(batch[0] * batch[1]).sum((-2, -1)) / (norms[0] * norms[1]).clamp_min(1e-30)
        raw_length = torch.linalg.vector_norm(raw - previous, dim=(-2, -1)).cpu()
        values = torch.cat((shares, norms, descent[None], raw_length[None]))
        rows[str(step)] = dict(zip(names, values.T.tolist(), strict=True))
    return dict(
        fields=["top_g", "top_step", "top_total", "g", "step", "total", "descent_cos", "original_step"],
        rows=rows,
    )


def train(table, targets, dev, cap, arm, profile, host_rates):
    order, live = dev
    policy = path_device._upload(host_rates)
    torch.manual_seed(37883)
    net = make(arm).cuda()
    maps = dynamics.ChemicalMaps(net)
    initial = maps.snapshot()
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=rate,
        betas=(0.9, 0.999 if arm == "factor" else 0.98),
        weight_decay=dynamics.DECAY,
        fused=True,
        capturable=True,
    )
    ids, active = torch.empty_like(order[0, 0]), torch.empty_like(live[0, 0])
    totals = torch.zeros(len(parent.METRICS), device="cuda")
    bad = torch.zeros((), dtype=torch.bool, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=True)
        sums, overflow = parent.measure(net, "factor", table, ids, cap, targets[ids], active)
        bad.logical_or_(overflow)
        (sums[0] / BATCH).backward()
        if arm == "angular":
            maps.step(optimizer, rate)
        else:
            optimizer.step()
        totals.add_(sums.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    times, history, records = [], [], {}
    step = 0
    probes = {1, 88, *(i * order.size(1) for i in range(1, len(order) + 1))}
    start = perf_counter()
    with torch.cuda.stream(stream):
        for epoch in range(len(order)):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            totals.zero_()
            for b in range(order.size(1)):
                ids.copy_(order[epoch, b])
                active.copy_(live[epoch, b])
                rate.copy_(policy[epoch, b])
                step += 1
                if step in probes:
                    before = maps.snapshot()
                if step <= 4:
                    update()
                else:
                    if step == 5:
                        with torch.cuda.graph(graph, stream=stream):
                            update()
                    graph.replay()
                if step in probes:
                    after = maps.snapshot()
                    raw = maps.after.clone() if arm == "angular" else after
                    records[step] = before, after, maps.snapshot(gradients=True), raw
            history.append(totals.clone())
            right.record()
            times.append((left, right))
    torch.cuda.current_stream().wait_stream(stream)
    summary = torch.stack(history).cpu().numpy()
    require(
        not bad.item()
        and np.isfinite(summary).all()
        and {int(s["step"]) for s in optimizer.state.values()} == {step}
        and len(optimizer.state) == sum(p.requires_grad for p in net.parameters())
        and (profile or (summary[:, -1] == (targets < table.store.width).sum().item()).all()),
        "wrong optimizer steps, losses, or exposure",
    )
    result = dict(
        steps=step,
        seconds=[a.elapsed_time(b) / 1e3 for a, b in times],
        elapsed_s=perf_counter() - start,
        columns=parent.METRICS[:-1],
        history=(summary[:, :-1] / summary[:, -1:]).tolist(),
        reached=summary[:, -1].tolist(),
        parameters=sum(p.numel() for p in net.parameters()),
        integral=host_rates.sum(dtype=float),
        geometry=diagnostics(records, initial, host_rates),
    )
    print(arm, step, result["seconds"], result["history"][-1], flush=True)
    return {k: t.cpu() for k, t in net.state_dict().items()} if not profile else {}, result


def selection(array, *, profile):
    """Contiguous warmup, including the original step-to-batch assignment."""
    if not profile:
        return array
    tail = array.shape[2:]
    return array.reshape(-1, *tail)[:96].reshape(2, 48, *tail)


def run(sources, *, profile):
    cfg = contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed optimizer contract")
    refit_model.configure()
    start = perf_counter()
    timings = {}
    table = parent.training_table(timings)
    upstream = cfg["upstream"]
    require(all(table.proof[k] == v for k, v in upstream.items()), "unbound FIT projection")
    labels = fit_routes_target.load(upstream["target"])
    y = route_training.linked_targets(table, labels, upstream["target"])
    targets = path_device._upload(y)
    ids, valid, cap = cleavage_fit.schedule(table.cost, EPOCHS, BATCH)
    require(cap == table.sentinel, "capacity drift")
    dev = tuple(
        path_device._upload(np.ascontiguousarray(selection(x, profile=profile))) for x in (ids, valid)
    )
    torch.cuda.synchronize()
    upload = perf_counter() - start
    states, reports = {}, {}
    for arm in ("factor", *ARMS) if profile else ARMS:
        lr = np.ascontiguousarray(selection(rates(arm, ids.shape[:2]), profile=profile))
        states[arm], reports[arm] = train(table, targets, dev, cap, arm, profile, lr)
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite state")
    report = dict(
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        capacity=cap,
        order=data.sha(ids),
        mask=data.sha(valid),
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        staging=timings,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(contract() == cfg, "changed during run")
    return states, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "profile", "fit", "worker"))
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    root = ROOT / "fit"
    with usage.Scope() as scope:
        if args.mode == "plan":
            print("Pins", *catalogue_fit.prepare(TRIAL, panel_nested.Plan(), root))
            return
        if args.mode == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = catalogue_fit.fit(TRIAL, panel_nested.Plan(), root, args.pin, args.sources)
    report.update(allow_promotion=False, scope=scope.report(), process=usage.process())
    if args.mode == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])


if __name__ == "__main__":
    main()
