"""Catalogue-trained isomer ranker with learned co-occurrence over complete acquisitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import isomer, scan_pair
from scripts.discovery import (
    energy_fit,
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    scan_inputs,
    scan_rows,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = scan_pair.ARMS
ROOT = Path("data/tmp/discovery_scan_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())


def contract():
    require(len(fit_projection.RECEIPT_SHA) == len(scan_rows.FIT) == 64, "unpublished fitting inputs")
    return dict(
        base=isomer_fit.contract(),
        code={
            mod.__name__: data.digest(mod.__file__)
            for mod in (isomer_fit, scan_inputs, scan_rows, fit_projection, fit_worker, scan_pair, energy_fit)
        },
        trainer=data.digest(DRIVER),
        fit=fit_projection.RECEIPT_SHA,
        scans=scan_rows.FIT,
        arms=list(ARMS),
        width=scan_pair.WIDTH,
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
            list(root.iterdir()) == [role] and data.digest(role) == data.sha(rows),
            "refusing to replace a different role or an existing fit",
        )
    else:
        root.mkdir(parents=True)
        with role.open("xb") as out:
            out.write(rows)
    return plan.plan_sha256(data.TEACHER, **declaration(root)), sources


def train_arm(arm, table, observations, epochs):
    """Keep every actual step on the frozen schedule, including the four warm steps."""
    torch.manual_seed(37883)
    model = scan_pair.ScanPair(arm).cuda()
    model.prior.copy_(table.prior)
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, weight_decay=0.025, fused=True, capturable=True
    )
    ids, live, addr = (torch.empty_like(a) for a in (table.rows[0, 0], table.live[0], table.neg[0, 0]))
    totals = torch.zeros(5, device="cuda")
    owners = table.owners
    denom = len(owners.packed) / len(table.live)

    def step(width):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            index, weight = owners.observations(ids)
            scan_ids = ids.masked_fill(~live, table.pad_owner)
            rows, control = observations.batch(scan_ids, table.scan_capacity[width], arm=arm)
            losses = isomer.objective(
                model,
                (index, rows, control),
                weight,
                owners.fingerprints(ids),
                owners.groups[ids],
                live,
                *table.gather(addr[:width]),
                kernel=base.KERNEL,
            )
        (losses[0] / denom).backward()
        optimizer.step()
        totals.add_(losses.detach())

    work = torch.cuda.Stream()
    work.wait_stream(torch.cuda.current_stream())
    graphs = {}
    history = []
    timings = []
    steps = 0
    with torch.cuda.stream(work):
        for epoch in range(epochs):
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            totals.zero_()
            t0.record()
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
                        with torch.cuda.graph(graph, stream=work):
                            step(width)
                        graphs[width] = graph
                    graphs[width].replay()
                steps += 1
            t1.record()
            history.append(totals.clone())
            timings.append((t0, t1))
    torch.cuda.current_stream().wait_stream(work)
    losses = (torch.stack(history) / len(owners.packed)).cpu().numpy()
    require(
        np.isfinite(losses).all()
        and int(optimizer.state[model.mass]["step"]) == steps == epochs * len(table.live),
        "invalid training updates",
    )
    times = [a.elapsed_time(b) * 1.0e-3 for a, b in timings]
    print(
        "Completed",
        arm,
        "step ms",
        round(1.0e3 * sum(times) / steps, 3),
        "last",
        losses[-1].tolist(),
        flush=True,
    )
    return model, dict(steps=steps, seconds=times, loss=losses.tolist(), widths=sorted(graphs))


def run(sources, *, profile):
    """Load only FIT tensors. The validating controller is a different process."""
    binding = contract()
    require(isomer_fit.contract_digest(binding) == sources, "source mismatch")
    base.configure()
    started = perf_counter()
    inputs = fit_projection.load()
    scans = scan_rows.load().for_fit(fit_projection.fit_rows())
    require(
        scans.sha256 == binding["scans"] and scan_rows.WIDTH == scan_pair.WIDTH, "unbound scan projection"
    )
    table = isomer_fit.Training(inputs, isomer_support.load())
    observations = scan_inputs.Rows(scans, inputs.spectra.owners, "cuda")
    # Pair each existing catalogue graph shape with the exact maximum
    # physical scan count of its steps. A single padded owner may have
    # hundreds of scans. Only on this auxiliary branch, use one scan for
    # every loss-masked slot. Keep all real owner rows and RNG calls intact.
    table.pad_owner = int(np.argmin(np.diff(scans.owner_offsets)))
    scan_ids = table.rows.masked_fill(~table.live, table.pad_owner)
    counts = observations.count[scan_ids].sum(dim=2).cpu().numpy()
    capacities = np.zeros_like(counts)
    table.scan_capacity = {}
    for width in np.unique(table.widths):
        mask = table.widths == width
        size = int(counts[mask].max())
        capacities[mask] = size
        table.scan_capacity[int(width)] = size
    require((counts <= capacities).all(), "truncated acquisitions")
    stats = dict(
        contract=binding,
        trainer=data.digest(DRIVER),
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - started,
        eligible=int(np.count_nonzero(np.diff(scans.owner_offsets) > 1)),
        tokens=len(scans.indices),
        scan_capacity=table.scan_capacity,
        scan_padding=float(1 - counts.sum() / capacities.sum()),
    )
    weights = {}
    for arm in ARMS:
        model, stats[arm] = train_arm(arm, table, observations, 2 if profile else base.EPOCHS)
        if not profile:
            weights[arm] = {k: v.cpu() for k, v in model.state_dict().items()}
        del model
    stats.update(
        elapsed_s=perf_counter() - started,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    require(binding == contract(), "source changed during fit")
    return weights, stats


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer("scripts.discovery.scan_fit", sources, stats)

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
        print("Scan fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
