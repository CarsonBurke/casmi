"""Catalogue-trained isomer ranker with within-adduct peak-energy moments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import isomer
from scripts.discovery import (
    energy_inputs,
    energy_moments,
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("aligned", "flipped")
ROOT = Path("data/tmp/discovery_energy_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())


def contract():
    require(len(fit_projection.RECEIPT_SHA) == len(energy_moments.FIT) == 64, "unpublished fitting inputs")
    return dict(
        base=isomer_fit.contract(),
        code={
            mod.__name__: data.digest(mod.__file__)
            for mod in (isomer_fit, energy_inputs, energy_moments, fit_projection, fit_worker)
        },
        trainer=data.digest(DRIVER),
        fit=fit_projection.RECEIPT_SHA,
        energy=energy_moments.FIT,
        arms=list(ARMS),
        width=energy_inputs.WIDTH,
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def prepare(plan, root):
    sources = isomer_fit.contract_digest(contract())
    rows = fit_projection.fit_rows()
    require(plan.sha256 == data.PLAN and np.array_equal(rows, plan.fit_rows(data.TEACHER)), "role mismatch")
    root.mkdir(parents=True, exist_ok=False)
    with (root / "fit.u32").open("xb") as out:
        out.write(rows)
    return plan.plan_sha256(data.TEACHER, **declaration(root)), sources


def train_arm(arm, table, observations, epochs):
    """Keep every actual step on the frozen schedule, including the four warm steps."""
    torch.manual_seed(37883)
    model = isomer.Isomer("catalogue", width=energy_inputs.WIDTH).cuda()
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
            losses = isomer.objective(
                model,
                *observations.observations(ids),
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
    moments = energy_moments.load().for_fit(fit_projection.fit_rows())
    require(
        moments.sha256 == binding["energy"] and moments.width == energy_inputs.EXTRA,
        "unbound energy observations",
    )
    table = isomer_fit.Training(inputs, isomer_support.load())
    stats = dict(
        contract=binding,
        trainer=data.digest(DRIVER),
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - started,
        eligible=int(np.count_nonzero(np.diff(moments.indptr))),
        tokens=len(moments.indices),
    )
    weights = {}
    for arm in ARMS[:1] if profile else ARMS:
        projected = energy_inputs.observations(
            table.owners, moments, inputs.spectra.owners, flipped=arm == "flipped"
        )
        model, stats[arm] = train_arm(arm, table, projected, 2 if profile else base.EPOCHS)
        if not profile:
            weights[arm] = {k: v.cpu() for k, v in model.state_dict().items()}
        del model, projected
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
        return fit_worker.serializer("scripts.discovery.energy_fit", sources, stats)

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
        print("Energy fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
