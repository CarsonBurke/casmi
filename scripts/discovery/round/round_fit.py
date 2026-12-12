"""Run the complete catalogue inverse comparisons with a fit-only device worker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import local_model, pair_objective
from scripts.discovery import (
    continuous_spectra,
    fit_projection,
    fit_worker,
    isomer_fit,
    isomer_support,
    panel_nested,
    round_models,
    view_spectra,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = round_models.ARMS
ROOT = Path("data/tmp/discovery_round_fit_20261211")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())


def contract():
    pins = {
        "fit": fit_projection.RECEIPT_SHA,
        "continuous_fit": continuous_spectra.FIT,
        "continuous_receiver": continuous_spectra.RECEIVER,
        "views": view_spectra.FIT,
    }
    require(all(len(pin) == 64 for pin in pins.values()), "unpublished inputs")
    return dict(
        base=isomer_fit.contract(),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                fit_projection,
                fit_worker,
                isomer_fit,
                continuous_spectra,
                view_spectra,
                round_models,
                local_model,
                pair_objective,
                round_models.refit_spectra_features,
            )
        },
        trainer=data.digest(DRIVER),
        arms=list(ARMS),
        **pins,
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


def upload(sources, owners, width, device, original=None):
    """Fill a fixed CSR-to-dense gather without uploading duplicate structures."""
    n = len(owners)
    offset = int(original is not None)
    index = torch.empty(((len(sources) + offset) * n, width), device=device, dtype=torch.int32)
    weight = torch.empty_like(index, dtype=torch.bfloat16 if index.is_cuda else torch.float32)
    if original is not None:
        require(original.indices.shape == (n, width), "base projection width")
        index[:n].copy_(original.indices)
        weight[:n].copy_(original.weights)
    cols = torch.arange(width, device=device)
    for j, x in enumerate(sources, start=offset):
        sizes = np.diff(x.indptr)
        require(
            np.array_equal(x.owners, owners)
            and sizes.shape == (n,)
            and sizes.min() > 0
            and sizes.max() <= width,
            "ragged projection bounds",
        )
        ptr = torch.tensor(x.indptr, device=device)
        ids = torch.tensor(x.indices, device=device)
        values = torch.tensor(x.values, device=device)
        for lo in range(0, n, 4096):
            hi = min(n, lo + 4096)
            pos = ptr[lo:hi, None] + cols
            pad = pos >= ptr[lo + 1 : hi + 1, None]
            pos.masked_fill_(pad, 0)
            take = slice(n * j + lo, n * j + hi)
            index[take].copy_(ids[pos].masked_fill_(pad, x.width))
            weight[take].copy_(values[pos].masked_fill_(pad, 0))
    return index, weight


class Observations:
    def __init__(self, inputs, original):
        spectra = inputs.spectra
        owners = spectra.owners
        self.count = len(owners)
        self.mask = round_models.channel_masks(original.indices.device)
        self.raw = (original.indices, original.weights)
        width = original.indices.shape[1]
        smooth = round_models.same_scans(continuous_spectra.load_fit(), spectra, continuous_spectra.FIT)
        self.smooth = upload([smooth], owners, width, original.indices.device)
        del smooth
        views = view_spectra.load_fit()
        require(len(views) == 2, "two complementary views required")
        self.views = upload(views, owners, width, original.indices.device, original)

    def get(self, arm, ids):
        if arm == "views":
            ids = round_models.view_index(ids, torch.rand(ids.shape, device=ids.device), self.count)
            x = self.views
        else:
            x = self.smooth if arm in round_models.SMOOTH else self.raw
        index, weight = x[0][ids].long(), x[1][ids]
        if arm in round_models.REGULAR:
            weight = round_models.augment(index, weight, self.mask)
        return index, weight


def train_arm(arm, table, observations, epochs):
    """Keep every actual step on the frozen schedule, including the four warm steps."""
    torch.manual_seed(37883)
    model = round_models.make(arm).cuda()
    objective = round_models.objective(arm)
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
            losses = objective(
                model,
                *observations.get(arm, ids),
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
    spec = contract()
    require(isomer_fit.contract_digest(spec) == sources, "source mismatch")
    base.configure()
    start = perf_counter()
    inputs = fit_projection.load()
    table = isomer_fit.Training(inputs, isomer_support.load())
    obs = Observations(inputs, table.owners)
    stats = dict(
        contract=spec,
        trainer=spec["trainer"],
        binding=inputs.binding,
        schedule=table.stats,
        upload_s=perf_counter() - start,
    )
    del inputs
    weights = {}
    for arm in ARMS:
        model, stats[arm] = train_arm(arm, table, obs, 2 if profile else base.EPOCHS)
        if not profile:
            weights[arm] = {k: t.cpu() for k, t in model.state_dict().items()}
        del model
    stats.update(
        elapsed_s=perf_counter() - start,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    require(spec == contract(), "changed sources while fitting")
    return weights, stats


def fit(plan, root, pin, sources):
    require(sources == isomer_fit.contract_digest(contract()), "source mismatch")
    stats = {}

    def train(steps):
        data.check_stream(steps, plan.fit_rows(data.TEACHER))
        return fit_worker.serializer("scripts.discovery.round_fit", sources, stats)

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
        print("Inverse round fit", data.digest(path), report["elapsed_s"], report["scope"])


if __name__ == "__main__":
    main()
