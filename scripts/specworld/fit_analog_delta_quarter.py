"""Fit the analog reader on the complete sealed fold-0 roster to reserve plateau."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.cuda_graph import StaticBatch, compiled, prewarm
from casmi.specworld.analog_delta import AnalogDeltaReader, exact_key_loss
from casmi.specworld.analog_delta_training import (
    AnalogBatch,
    CompactAnalogBatch,
    analog_objective,
    score_slate,
)
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.frag_physics.roster import Inputs, read
from scripts.specworld.profile_analog_delta import QUARTER_FORMAT, RESERVE_FORMAT

QUOTAS = (6, 3, 3)
OWNERS = 60_941
MIN_DELTA = .003
STALE = 2
RESIDENT_LIMIT = 3 * 2**30


def open_tiles(root, device, role, owners):
    inputs = Inputs()
    path = inputs.bind(root / "manifest.json")
    spec = read(path)
    if spec["format"] != role or len(spec["owners"]) != owners or len(set(spec["owners"])) != owners:
        raise ValueError("the requested tiles do not cover the expected signed owner role")
    if role == QUARTER_FORMAT and (
        (spec["fold"], spec["first"], spec["stop"]) != (0, 0, OWNERS)
        or sorted(spec["pools"]) != ["catalogue", "edits", "writer"]
    ):
        raise ValueError("quarter fitting must consume all three pools and every fold-0 owner")
    shape = AnalogBatch(**spec["shape"])
    _, capacity = shape.layout()
    compact = None
    if role == QUARTER_FORMAT:
        compact = CompactAnalogBatch(shape, max(item["live_donors"] for item in spec["files"]))
    tiles, visited, resident_bytes = [], 0, 0
    for index, ref in enumerate(spec["files"]):
        take = ref["owners"]
        if ref["name"] != f"tile-{index}.npy" or not 0 < take <= shape.owners:
            raise ValueError("invalid signed tile address")
        array = np.load(inputs.bind(root / ref["name"], {k: ref[k] for k in ("bytes", "sha256")}),
                        allow_pickle=False)
        if array.shape != (capacity,) or array.dtype != np.uint8:
            raise ValueError("tile does not match its geometry ABI")
        buffer = torch.from_numpy(array)
        values = shape.views(buffer)
        real = values["eligible"].any(-1)
        if int(real.sum()) != take or not torch.equal(values["positive"].sum(-1), real.long()):
            raise ValueError("tile lost an owner or has ambiguous exact-key supervision")
        resident = buffer if compact is None else compact.pack(buffer, ref["live_donors"])
        if compact is None or resident_bytes + resident.numel() <= RESIDENT_LIMIT:
            tiles.append(resident.to(device))
            resident_bytes += resident.numel()
        else:
            tiles.append(resident.pin_memory())
        visited += take
    if visited != owners:
        raise ValueError("signed tile counts do not sum to the role inventory")
    return compact or shape, tiles, spec, receipt.file_digest(path)


@torch.no_grad()
def reserve_nll(model, scorer, tiles, shape):
    numerator = torch.zeros((), device=tiles[0].device)
    denominator = torch.zeros_like(numerator)
    for tile in tiles:
        values = shape.views(tile)
        score = scorer(model, values, shape.owners)
        valid = values["eligible"]
        competitive = valid.sum(-1) > 1
        count = competitive.sum()
        loss = exact_key_loss(score, values["positive"], valid & competitive.unsqueeze(-1))
        numerator.add_(loss * count)
        denominator.add_(count)
    count = int(denominator.item())
    if count == 0:
        raise ValueError("selection requires competitive independent reserve bags")
    result = float(numerator.item() / count)
    if not np.isfinite(result):
        raise ValueError("independent reserve NLL is nonfinite")
    return result, count


def evaluation(model, values, owners):
    return score_slate(model, values, owners)[0]


def fit(geometry, reserve, out, max_epochs):
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("quarter fit must run under mlq and gpuscope")
    device = training_device()
    torch.manual_seed(20261128)
    began = time.perf_counter()
    with usage.Scope() as usage_scope:
        compact, tiles, spec, fit_seal = open_tiles(geometry, device, QUARTER_FORMAT, OWNERS)
        shape = compact.dense
        selected, validation, held, reserve_seal = open_tiles(reserve, device, RESERVE_FORMAT, 134)
        load_seconds = time.perf_counter() - began
        device_bytes = sum(tile.numel() for tile in tiles if tile.is_cuda)
        host_bytes = sum(tile.numel() for tile in tiles if not tile.is_cuda)
        print({"stage": "compact_tiles", "wall_s": load_seconds,
               "device_bytes": device_bytes, "pinned_host_bytes": host_bytes}, flush=True)
        if set(spec["owners"]) & set(held["owners"]):
            raise ValueError("fit and selection owners overlap")
        if (shape.edit_channels, shape.condition_channels) != (selected.edit_channels, selected.condition_channels):
            raise ValueError("fit and reserve edit encodings differ")
        model = AnalogDeltaReader(shape.edit_channels, shape.condition_channels).to(device)
        params = list(model.parameters())
        optimizer = torch.optim.AdamW(params, lr=0., fused=True, capturable=True, weight_decay=.02)
        ema = EMA(params, .99)
        metrics = torch.zeros(6, device=device)
        objective = compiled(lambda values: analog_objective(model, values, shape.owners, QUOTAS),
                             variants=1, fullgraph=True, dynamic=False)
        opt = BucketStep(StaticBatch(compact, device), objective, optimizer, metrics, clip=1., ema=ema)
        scorer = compiled(evaluation, variants=1, fullgraph=True, dynamic=False)
        model.train()
        prewarm(((opt, tiles[0]),))
        opt(tiles[0])
        if opt.graph is None:
            raise RuntimeError("fit update did not capture a CUDA graph")
        # Erase the zero-LR capture's optimizer statistics before any fit update.
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()
        ema.n.zero_()
        optimizer.param_groups[0]["lr"].fill_(.0003)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            reserve_nll(model, scorer, validation, selected)
        torch.cuda.synchronize()
        capture_seconds = time.perf_counter() - began - load_seconds
        print({"stage": "compiled_capture", "wall_s": capture_seconds,
               "torch_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}, flush=True)

        rng = np.random.default_rng(20261128)
        best, best_epoch, stale = np.inf, None, 0
        checkpoints, windows, reports = {}, [], []
        with FitThroughput() as timing:
            for epoch in range(1, max_epochs + 1):
                order = rng.permutation(len(tiles))
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                window_start = time.monotonic()
                wall = time.perf_counter()
                start.record()
                for i in order:
                    opt(tiles[i])
                end.record()
                end.synchronize()
                warm_wall = time.perf_counter() - wall
                windows.append((window_start, warm_wall, len(order), start.elapsed_time(end)))
                mining = metrics[3:].to(torch.int64).tolist()
                with ema.applied(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    nll, bags = reserve_nll(model, scorer, validation, selected)
                    if nll < best - MIN_DELTA:
                        stale, best, best_epoch = 0, nll, epoch
                        checkpoints = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    else:
                        stale += 1
                row = {"epoch": epoch, "owners": OWNERS, "steps": len(tiles), "wall_s": warm_wall,
                       "ms_per_step": 1000. * warm_wall / len(tiles), "reserve_nll": nll,
                       "competitive_reserve_bags": bags, "stale": stale, "last_tile_mined": mining}
                reports.append(row)
                print(row, flush=True)
                if epoch >= 3 and stale >= STALE:
                    break
            telemetry = timing.packed_report(windows)
        reached_plateau = stale >= STALE
        warm_busy = telemetry["warm_gpu_busy_pct"]
        out.mkdir(parents=True, exist_ok=False)
        endpoint = None
        if reached_plateau:
            endpoint = out / "best.pt"
            torch.save({"model": checkpoints, "edit_channels": shape.edit_channels,
                        "condition_channels": shape.condition_channels, "fit": fit_seal,
                        "reserve": reserve_seal, "epoch": best_epoch, "scope": "quarter-data"}, endpoint)
        report = {"format": "casmi-specreader-analog-quarter-fit-v1", "fit": fit_seal, "reserve": reserve_seal,
                  "scope": "quarter-data", "fit_owners": OWNERS, "epochs": epoch, "v4_epoch_equivalents": 0.,
                  "plateau": reached_plateau, "selected_epoch": best_epoch, "selected_nll": best,
                  "gpu_busy_gate": warm_busy is not None and warm_busy >= 70.,
                  "load_wall_s": load_seconds, "capture_wall_s": capture_seconds,
                  "run_wall_s": time.perf_counter() - began, "resident_fit_bytes": device_bytes,
                  "pinned_fit_bytes": host_bytes,
                  "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                  "epochs_log": reports, "telemetry": telemetry, "usage": usage_scope.report(),
                  "checkpoint": receipt.file_digest(endpoint) if endpoint else None,
                  "source": receipt.source_digests()}
        receipt.write(out / "fit.json", report)
        if not reached_plateau:
            raise RuntimeError("quarter fit stopped before the independent reserve plateau")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("reserve", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists() or args.max_epochs < 3:
        parser.error("need a new output and at least three possible epochs")
    fit(check_unsealed(args.geometry), check_unsealed(args.reserve), out, args.max_epochs)


if __name__ == "__main__":
    main()
