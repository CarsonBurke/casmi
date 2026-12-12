"""One predeclared family complement. Use profile, plan, fit, then refit_model_grade."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import panel_nested
from scripts.discovery import refit_model_data as data

EPOCHS = 24
KERNEL = "dense"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())


def configure():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected an admitted BF16 GPU")
    torch.set_float32_matmul_precision("highest")


def learning_rates(n):
    step = np.arange(1, n + 1) / n
    ramp = 0.04
    factor = np.where(step < ramp, step / ramp, 0.55 + 0.45 * np.cos(np.pi * (step - ramp) / (1 - ramp)))
    return (0.0025 * factor).astype(np.float32)


def schedule(groups, *, profile=False):
    ids, live = data.grouped_batches(groups, 1 if profile else EPOCHS)
    if profile:
        ids, live = ids[:, :24], live[:24]
    shape = ids.shape[:2]
    lr = learning_rates(EPOCHS * len(live))[: np.prod(shape)].reshape(shape)
    return tuple(torch.as_tensor(x, device="cuda") for x in (ids, live, lr))


def _start(arm, prior):
    # Same starting spectral and bit parameters in both arms.
    torch.manual_seed(37883)
    model = refit.Inverse(arm).cuda()
    model.prior.copy_(prior)
    return model


def compare_projection(table, prior, ids):
    """Interleave real forward and gradient projections. No checkpoint or grade."""
    model = _start("joint", prior)
    directions = torch.randn(data.BATCH, refit.HIDDEN, device="cuda", dtype=torch.bfloat16)

    def run(kernel, indices, weights):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.project(indices, weights, kernel=kernel)
        out.backward(directions)
        return out.detach(), model.mass.grad

    dense, bag = [run(k, *table.observations(ids[0])) for k in ("dense", "bag")]
    errors = {
        name: float(((a.float() - b.float()).norm() / a.float().norm()).item())
        for name, a, b in zip(("project", "gradient"), dense, bag, strict=True)
    }
    data.require(max(errors.values()) < 0.02, "projection mismatch")
    del dense, bag
    events = {"dense": [], "bag": []}
    for j, batch in enumerate(ids):
        x = table.observations(batch)
        for k in ("bag", "dense") if j % 2 else ("dense", "bag"):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run(k, *x)
            b.record()
            events[k].append((a, b))
    torch.cuda.synchronize()
    return dict(
        relative_errors=errors,
        median_ms={k: float(np.median([a.elapsed_time(b) for a, b in v])) for k, v in events.items()},
    )


def optimize(arm, table, prior, batches, *, profile=False):
    ids, live, rates = batches
    model = _start(arm, prior)
    lr = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, fused=True, capturable=True)
    rows = torch.empty_like(ids[0, 0])
    valid = torch.empty_like(live[0])
    totals = torch.zeros(2 if arm == "bits" else 4, device="cuda")
    mean_size = data.BATCH if profile else len(table.packed) / len(live)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = refit.objective(
                model,
                *table.observations(rows),
                table.fingerprints(rows),
                table.groups[rows],
                valid,
                kernel=KERNEL,
            )
        (losses[0] / mean_size).backward()
        optimizer.step()
        totals.add_(losses.detach())

    # Warm and capture on a side stream. Warmup consumes real scheduled
    # batches exactly once. The captured step is executed by replay().
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    history = []
    times = []
    with torch.cuda.stream(stream):
        steps = 0
        for epoch, orders in enumerate(ids):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            totals.zero_()
            for order, mask, rate in zip(orders, live, rates[epoch], strict=True):
                rows.copy_(order)
                valid.copy_(mask)
                lr.copy_(rate)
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
            end.record()
            times.append((start, end))
            history.append(totals.clone())
    torch.cuda.current_stream().wait_stream(stream)
    hist = (torch.stack(history) / (mean_size * len(live))).cpu().numpy()
    data.require(np.isfinite(hist).all(), "nonfinite training loss")
    data.require(int(optimizer.state[model.mass]["step"].item()) == steps, "missing optimizer update")
    seconds = [a.elapsed_time(b) / 1000 for a, b in times]
    detail = dict(
        arm=arm,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=seconds,
        replay_ms=1000 * sum(seconds) / (steps - 4 if profile else steps),
    )
    if not profile:
        detail["loss"] = hist.tolist()
    return model, detail


def run(inputs, *, profile=False):
    configure()
    started = perf_counter()
    table = data.Device(inputs)
    prior = table.prior()
    batches = schedule(inputs.groups, profile=profile)
    weights, stats = {}, {}
    if profile:
        stats["projection"] = compare_projection(table, prior, batches[0][0])
    for arm in refit.ARMS:
        model, stats[arm] = optimize(arm, table, prior, batches, profile=profile)
        if not profile:
            weights[arm] = {name: t.cpu() for name, t in model.state_dict().items()}
        del model
        print(arm, stats[arm]["replay_ms"], "ms per batch", flush=True)
    stats.update(
        elapsed_s=perf_counter() - started,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        binding=inputs.binding,
        kernel=KERNEL,
        batch=data.BATCH,
        trainer=data.digest(DRIVER),
    )
    return weights, stats


def declaration(root):
    return dict(
        producer=DRIVER,
        output=root / "weights.pt",
        receipt=root / "producer.json",
        roles=dict(fit=root / "fit.u32"),
        parents={},
        # One materialization from the physical role. The GPU then revisits
        # only these rows for EPOCHS optimization passes.
        schedule=("fit",),
    )


def prepare(plan, teacher, root):
    data.require(plan.sha256 == data.PLAN, "unexpected fixed plan")
    root.mkdir(parents=True, exist_ok=False)
    rows = plan.fit_rows(teacher)
    with (root / "fit.u32").open("xb") as f:
        f.write(rows)
    return plan.plan_sha256(teacher, **declaration(root))


def fit(plan, teacher, root, pin):
    """A reusable nested producer. Never consume a receiver or selector stream."""
    contract = data.contract()
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(teacher))
        weights, report = run(data.fitting(plan, teacher))
        data.require(contract == data.contract(), "changed upstream code or data")
        stats.update(report)
        return lambda stream: torch.save(weights, stream)

    model = plan.fit(teacher, expected_plan_sha256=pin, train=train, **declaration(root))
    return dict(
        teacher=teacher, pin=pin, parent=model.reference(), weights=data.digest(model.artifact), **stats
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "plan", "fit"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    plan = panel_nested.Plan()
    key, root = data.TEACHER, data.ROOT / "fit"
    if args.command == "plan":
        print("Training pin", prepare(plan, key, root))
        return
    with usage.Scope() as scope:
        if args.command == "profile":
            _, report = run(data.fitting(plan, key), profile=True)
        else:
            report = fit(plan, key, root, args.pin)
    report.update(scope=scope.report(), process=usage.process(), allow_promotion=False)
    if args.command == "profile":
        print(json.dumps(report, allow_nan=False), flush=True)
    else:
        path = root / "fit.json"
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Frozen", data.digest(path), report["scope"], report["process"])


if __name__ == "__main__":
    main()
