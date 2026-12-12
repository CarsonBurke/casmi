"""Produce frozen likelihoods on family-separated calibration and verification cells.

Both fits use one signed table and the original like objective. Only training
ids enter update graphs. The held pass has no labels and restores the original
ordered owner slots, including padding, before publishing the FIT-only tape.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    catalogue_fit,
    cleavage_fit,
    event_fit,
    fit_projection,
    fit_routes_menu,
    fit_worker,
    isomer_fit,
    panel_nested,
    path_device,
    route_training,
)
from scripts.discovery import cooperative_cleavage_fit as like
from scripts.discovery import prospective_calibrated_split as split
from scripts.discovery import refit_model_data as data
from scripts.discovery.prospective_frame import require, sha

ROOT = split.ROOT
SPLIT = "f80796b7aebc2f5763ab61e2516e7744a359e2b5779ef66cb76badf418df6bf8"
MODULE = "scripts.discovery.prospective_calibrated_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
TRIAL = sys.modules[__name__]
BATCH, EPOCHS = like.BATCH, like.EPOCHS
ARMS = ("broad", "nested")


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    cfg = like.contract()
    return dict(
        schema=MODULE + ".v2",
        workspace=":4096:8",
        inference="deterministic_eager",
        trainer=sha(DRIVER),
        like=cfg,
        split=SPLIT,
        assignments=sha(split.__file__),
        staging=sha(route_training.__file__),
        models=list(ARMS),
        **split.GRANTS,
    )


def schedule(cost, mask, epochs, batch):
    owners = np.flatnonzero(mask).astype(np.int32)
    require(len(owners) and mask.shape == (len(cost),) and mask.dtype == bool, "invalid training partition")
    local, active, _ = cleavage_fit.schedule(cost[owners], epochs, batch)
    ids = owners[local]
    require(
        mask[ids].all()
        and all(
            np.array_equal(np.sort(epoch[live]), owners) for epoch, live in zip(ids, active, strict=True)
        ),
        "cross-family schedule",
    )
    return ids, active


def capacities(one, two, starts, lengths, cost, extra, batches):
    """Exact componentwise worst case, including repeated cheap padding owners."""
    a, b = (np.add.reduceat(x, starts, axis=0, dtype=np.int64) for x in (one, two))
    require(np.array_equal(a + b, cost) and lengths.sum() == len(one) == len(two), "changed virtual costs")
    flat = np.concatenate([ids.reshape(-1, ids.shape[-1]) for ids, _ in batches])
    sizes = np.concatenate((a, b), axis=1)[flat].sum(1)
    cap = tuple(max(256, (int(c) + 255) // 256 * 256) for c in sizes.max(0))
    useful = (sizes.mean(0) / np.asarray(cap)).tolist()
    hidden = ((int(extra[flat].sum(1).max()) + 127) // 128) * 128
    maximum = int(lengths[flat].sum(1).max())
    return cap, maximum, hidden, useful


def specialize(table, batches):
    draws = like.geometry.store.virtual_draws(table.router, table.store.index)
    extra = table.context.metadata[:, 5][draws].sum(1, dtype=torch.int32).cpu().numpy()
    cap, maximum, hidden, useful = capacities(
        table.store.cost[:-1],
        table.extra.cost[:-1],
        table.router.start.cpu().numpy(),
        table.router.length.cpu().numpy(),
        table.cost,
        extra,
        batches,
    )
    table.max_virtual = maximum
    table.router.order = torch.arange(maximum, dtype=torch.int32, device="cuda")
    table.context.extra = hidden
    table.cap = cap
    # The caller passes the same capacity proof on every update and held replay.
    table.sentinel = cap
    return dict(cap=list(cap), virtual=maximum, hidden=hidden, useful=useful)


def dev(schedule, profile):
    ids, active = schedule
    rates = route_training.base.learning_rates(np.prod(ids.shape[:2])).reshape(ids.shape[:2])
    keep = (slice(0, 2), slice(0, 48)) if profile else slice(None)
    return tuple(path_device._upload(np.ascontiguousarray(x[keep])) for x in (ids, active, rates))


@torch.no_grad()
def held(net, table, schedule, part):
    ids, active = schedule
    net.eval()
    device = path_device._upload(ids[0])
    x = torch.empty_like(device[0])
    out = torch.empty((*device.shape, fit_routes_menu.K), device="cuda")
    error = torch.zeros((), dtype=torch.bool, device="cuda")

    def read():
        physical, rows = table.batch(x, table.sentinel)
        inputs = like.features(table, rows, physical)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = rows.restore(net(*inputs))
        error.logical_or_(like.invalid(inputs))
        return z

    require(torch.are_deterministic_algorithms_enabled(), "non-deterministic likelihood")
    start = perf_counter()
    x.copy_(device[0])
    control = read().clone()
    for j in range(len(device)):
        x.copy_(device[j])
        out[j].copy_(read())
    diff = float((control - out[0]).abs().max())
    require(not error.item(), "overflow in held likelihood")
    require(diff <= 0.0002, f"held replay mismatch {diff}")
    restore = np.argsort(ids[active])
    owners = np.flatnonzero(part >= split.LEARN)
    result = out.cpu().numpy()[active[0]][restore]
    require(
        np.array_equal(ids[active][restore], owners)
        and np.isfinite(result).all()
        and not result[~np.isfinite(table.offsets.joint[owners])].any(),
        "incomplete held likelihood",
    )
    return torch.from_numpy(result), dict(
        seconds=perf_counter() - start, max_abs=diff, owners=len(owners), scores=data.sha(result)
    )


def train(table, batch, part, target, name, profile):
    # Keep the actual model trained in the profile for the subsequent forward check.
    networks = []

    def make(arm):
        net = like.make(arm)
        networks.append(net)
        return net

    trial = SimpleNamespace(make=make, METRICS=like.METRICS, BATCH=BATCH, measure=like.measure)
    branch = ARMS.index(name)
    y = np.where(part == branch, target, fit_routes_menu.K).astype(np.int64)
    targets = path_device._upload(y)
    state, report = event_fit.train(
        trial, table, targets, dev(batch[branch], profile), table.sentinel, "like", profile
    )
    require(
        len(networks) == 1 and all(torch.isfinite(v).all().item() for v in state.values()), "invalid reader"
    )
    # Match the deterministic reductions of the deployment reader on every held batch.
    torch.use_deterministic_algorithms(True)
    try:
        values, quality = held(networks.pop(), table, batch[-1], part)
    finally:
        torch.use_deterministic_algorithms(False)
    print(name, quality, flush=True)
    return dict(weights=state, held=values), dict(**report, held=quality)


def run(sources, *, profile):
    cfg = contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed FIT protocol")
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == cfg["workspace"]
        and not torch.are_deterministic_algorithms_enabled(),
        "wrong reduction policy",
    )
    part, target, _, _ = split.load(SPLIT)
    route_training.base.configure()
    start = perf_counter()
    stats = {}
    table = like.training_table(stats)
    upstream = cfg["like"]["upstream"]
    reached = np.flatnonzero(target < fit_routes_menu.K)
    require(
        all(table.proof[k] == v for k, v in upstream.items())
        and table.proof["role"] == "fit"
        and upstream["menu"] == split.original.MENU
        and upstream["target"] == split.original.TARGET
        and np.isfinite(table.offsets.joint[reached, target[reached]]).all(),
        "unbound projected answers",
    )
    batches = [schedule(table.cost, part == j, EPOCHS, BATCH) for j in range(len(ARMS))]
    batches.append(schedule(table.cost, part >= split.LEARN, 1, BATCH))
    capacity = specialize(table, batches)
    torch.cuda.synchronize()
    upload = perf_counter() - start
    print("Staged", upload, capacity, flush=True)
    states, reports = {}, {}
    for name in ARMS:
        states[name], reports[name] = train(table, batches, part, target, name, profile)
    require(contract() == cfg, "changed FIT computation")
    return states, dict(
        contract=cfg,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        capacity=capacity,
        staging=stats,
        upload_s=upload,
        elapsed_s=perf_counter() - start,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        **split.GRANTS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "worker"])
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
            print(usage.process())
            return
        if args.mode == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = catalogue_fit.fit(TRIAL, panel_nested.Plan(), root, args.pin, args.sources)
    report.update(scope=scope.report(), process=usage.process())
    path = ROOT / "deterministic_profile.json" if args.mode == "profile" else root / "fit.json"
    with path.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(sha(path), report["scope"], report["elapsed_s"], report["reserved_gib"])


if __name__ == "__main__":
    main()
