"""Restore conditional site likelihoods on the raw 39845 physical candidate support."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi.inverse import trajectory_contrast as model
from casmi.inverse import trajectory_contrast_classes as classes
from scripts.discovery import cleavage_fit, event_fit
from scripts.discovery import trajectory_shift_fit as previous
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_contrast_20261212")
MODULE = "scripts.discovery.trajectory_contrast_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
BATCH, EPOCHS = previous.BATCH, previous.EPOCHS
ARMS = classes.ARMS
METRICS = previous.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
parent = previous.parent


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    base = previous.contract()
    cfg = event_fit.contract(TRIAL, base["upstream"], model, classes, previous, previous.model)
    return dict(cfg, calibration="scalar", directions=6, contrast="within_support", physical=base)


def verify_classes(table, labels):
    device = labels.device
    owners = torch.linspace(0, len(table.groups) - 1, 64, device=device).round().long()
    real = table.router.back[owners]
    index = (table.router.start[owners, None] * 128 + real).clamp_min(0).flatten()
    valid = real.flatten() >= 0
    grid = table.groups[owners].cpu().numpy()
    words = []
    for src in (table.store, table.extra):
        start = src.h_off[index]
        size = torch.where(valid, src.h_off[index + 1] - start, 0)
        start, size = start.cpu().numpy(), size.cpu().numpy()
        col = np.repeat(np.arange(len(index)), size)
        begin = np.cumsum(size) - size
        origin = np.arange(len(col)) + (start - begin)[col]
        raw = src.hits.view(torch.uint8).view(-1, 8)
        hits = raw[torch.from_numpy(origin).to(device), 0].cpu().numpy()
        out = np.zeros((3, len(start)), np.uint32)
        np.bitwise_or.at(out, (hits // 32, col), np.uint32(1) << (hits.astype(np.uint32) % 32))
        words.append(out.reshape(3, *grid.shape))
    expected = classes.classify(grid, *words)
    require(
        np.array_equal(labels[:, owners].cpu().numpy(), np.stack(list(expected.values()))),
        "wrong CUDA classes",
    )
    return int(len(index))


def census(groups, prior):
    active = groups >= 0
    representative = groups == groups[:, 0:1]
    require(
        active[:, 0].all().item()
        and torch.isfinite(prior[:, 0]).all().item()
        and (prior[:, 0] == prior.max(1).values).all().item(),
        "changed leader order",
    )
    width = groups.size(1)
    count = representative.sum(1)
    peak = prior[:, 0, None]
    support = (prior - peak).exp()
    class_mass = (support * representative).sum(1)
    same = representative.clone()
    same[:, 0] = False
    return dict(
        size=len(count),
        shared=int((count > 1).sum().item()),
        alone_or_smallest=int((count <= 2).sum().item()),
        median_size=int(count.median().item()),
        mean_size=float(count.float().mean().item()),
        probability=float((class_mass / support.sum(1)).mean().item()),
        affected={str(t): int(same[:, t:].any(1).sum().item()) for t in (64, 96, 120, width - 1)},
    )


@torch.no_grad()
def training_table(stats):
    table = parent.training_table(stats)
    torch.cuda.synchronize()
    started = perf_counter()
    table.classes = classes.label(table)
    measured = perf_counter()
    n = verify_classes(table, table.classes)
    labs = table.classes
    require(
        torch.equal(labs[0] >= 0, labs[1] >= 0) and torch.equal(labs[0] >= 0, table.groups >= 0),
        "changed active composition",
    )
    report = {arm: census(labs[i], table.prior) for i, arm in enumerate(ARMS)}
    order, _, cap = cleavage_fit.schedule(table.cost, EPOCHS, BATCH)
    ids = torch.as_tensor(order[0, 0], device=table.peaks.device)
    physical, rows = table.batch(ids, cap)
    args = parent.parent.features(table, rows, physical)
    net = make("direct").cuda()
    control = previous.make("six").cuda()
    # Compare with learned-scale, nonzero site and shift projections.
    for layer in (net.directed, net.arc, net.segment, net.delay):
        torch.nn.init.normal_(layer.weight, std=0.03)
    state = net.state_dict()
    control.load_state_dict({k: state[k] for k in control.state_dict()}, strict=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        base = control(*args)
        candidate = net(*args)
    p, d = rows.restore(candidate)
    b = net.price(table.prior[ids], table.native[ids], p, table.groups[ids])
    # The training accumulation uses concurrent FP32 additions. The signed
    # matched scalar and six comparisons use deterministic issue kernels.
    error = float((base - candidate[0]).abs().max())
    require(
        error < 1.0e-4
        and not d.any().item()
        and cap == table.sentinel
        and not parent.parent.invalid(args).item()
        and all(torch.equal(b, classes.adjust(b, d, x[ids])) for x in labs),
        "invalid zero contrast parity",
    )
    stats["classes"] = dict(
        seconds=measured - started,
        check_s=perf_counter() - measured,
        oracle=n,
        delta=error,
        bytes=labs.numel(),
        leading=report,
    )
    print("classes", stats["classes"], flush=True)
    return table


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = parent.parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = net(*args)
    raw, delta = rows.restore(values)
    base = net.price(table.prior[ids], table.native[ids], raw, table.groups[ids])
    score = classes.adjust(base, delta, table.classes[ARMS.index(arm), ids])
    return cleavage_fit.objective(score, target, active), parent.parent.invalid(args)


if __name__ == "__main__":
    parent.main(TRIAL)
