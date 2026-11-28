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
from casmi.metric import MAX_RANK, TIE_RTOL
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
from scripts.specworld.read_analog_delta_quarter import score_panel
from scripts.specworld.read_fragment_reader import _ranks

QUOTAS = (6, 3, 3)
OWNERS = 60_941
MIN_DELTA = .003
STALE = 2
MAX_RESERVE_W1_GAP = .10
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
    numerator = torch.zeros(2, device=tiles[0].device)
    denominator = torch.zeros((), device=tiles[0].device)
    steps = torch.arange(shape.candidates, device=tiles[0].device)
    for tile in tiles:
        values = shape.views(tile)
        score = scorer(model, values, shape.owners)
        valid = values["eligible"]
        competitive = valid.sum(-1) > 1
        count = competitive.sum()
        positive = values["positive"]
        loss = exact_key_loss(score, positive, valid & competitive.unsqueeze(-1))
        exact_scores = score.double()
        truth = exact_scores.masked_fill(~positive, 0.).sum(-1, keepdim=True)
        delta = exact_scores - truth
        tolerance = TIE_RTOL * truth.abs().clamp_min(1.)
        greater = ((delta > tolerance) & valid).sum(-1, keepdim=True)
        ties = ((delta.abs() <= tolerance) & valid).sum(-1, keepdim=True)
        rank = greater + steps + 1
        rr = ((steps < ties) & (rank <= MAX_RANK)) / rank
        rr = (rr.sum(-1) / ties.squeeze(-1).clamp_min(1)).masked_fill(~competitive, 0.)
        numerator.add_(torch.stack((loss * count, rr.sum())))
        denominator.add_(count)
    count = int(denominator.item())
    if count == 0:
        raise ValueError("selection requires competitive independent reserve bags")
    nll, mrr = (numerator / count).tolist()
    if not np.isfinite([nll, mrr]).all():
        raise ValueError("independent reserve scores are nonfinite")
    return nll, mrr, count


def evaluation(model, values, owners):
    return score_slate(model, values, owners)[0]


def epoch_one_gate(model, scorer, shape, w1, device, out, checkpoint, reserve_mrr, bags, row):
    started = time.perf_counter()
    inputs = Inputs()
    w1_scorer = compiled(lambda values, owners: scorer(model, values, owners),
                         variants=1, fullgraph=True, dynamic=False)
    drawn, queries = score_panel(w1, "w1", w1_scorer, device, inputs)
    ranks, _ = _ranks(drawn, ("forward_v4", "reader"))
    if len(ranks["reader"]) != len(queries) or len(queries) != 1181:
        raise ValueError("epoch-one gate lost the registered W1 bags")
    w1_mrr = float(ranks["reader"].mean())
    gap = reserve_mrr - w1_mrr
    out.mkdir(parents=True, exist_ok=False)
    endpoint = out / "epoch-one.pt"
    torch.save(checkpoint | {"model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                             "edit_channels": shape.edit_channels, "condition_channels": shape.condition_channels,
                             "epoch": 1, "scope": "quarter-data"}, endpoint)
    report = {"epoch": 1, "reserve_mrr_at_25": reserve_mrr, "reserve_bags": bags,
              "w1_mrr_at_25": w1_mrr, "w1_bags": len(queries), "w1_forward_v4": float(ranks["forward_v4"].mean()),
              "gap": gap, "threshold": MAX_RESERVE_W1_GAP, "passed": gap <= MAX_RESERVE_W1_GAP,
              "wall_s": time.perf_counter() - started, "fit_epoch": row,
              "checkpoint": receipt.file_digest(endpoint), "inputs": inputs.digests}
    receipt.write(out / "epoch-one.json", report)
    print({"stage": "epoch_one_gate", **{k: v for k, v in report.items() if k != "inputs"}}, flush=True)
    return report


def fit(geometry, reserve, w1, out, max_epochs):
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
                    nll, mrr, bags = reserve_nll(model, scorer, validation, selected)
                    if nll < best - MIN_DELTA:
                        stale, best, best_epoch = 0, nll, epoch
                        checkpoints = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    else:
                        stale += 1
                row = {"epoch": epoch, "owners": OWNERS, "steps": len(tiles), "wall_s": warm_wall,
                       "ms_per_step": 1000. * warm_wall / len(tiles), "reserve_nll": nll, "reserve_mrr_at_25": mrr,
                       "competitive_reserve_bags": bags, "stale": stale, "last_tile_mined": mining}
                reports.append(row)
                print(row, flush=True)
                if epoch == 1:
                    with ema.applied():
                        gate = epoch_one_gate(model, evaluation, shape, w1, device, out,
                                              {"fit": fit_seal, "reserve": reserve_seal}, mrr, bags, row)
                    if not gate["passed"]:
                        telemetry = timing.packed_report(windows)
                        receipt.write(out / "stopped.json", {"reason": "epoch-one reserve/W1 shift", "epochs": 1,
                                      "gate": receipt.file_digest(out / "epoch-one.json"), "telemetry": telemetry,
                                      "usage": usage_scope.report(), "run_wall_s": time.perf_counter() - began})
                        raise RuntimeError("epoch-one reserve/W1 gap exceeds 0.10; diagnose the candidate pools")
                if epoch >= 3 and stale >= STALE:
                    break
            telemetry = timing.packed_report(windows)
        reached_plateau = stale >= STALE
        warm_busy = telemetry["warm_gpu_busy_pct"]
        endpoint = None
        if reached_plateau:
            endpoint = out / "best.pt"
            torch.save({"model": checkpoints, "edit_channels": shape.edit_channels,
                        "condition_channels": shape.condition_channels, "fit": fit_seal,
                        "reserve": reserve_seal, "epoch": best_epoch, "scope": "quarter-data"}, endpoint)
        report = {"format": "casmi-specreader-analog-quarter-fit-v1", "fit": fit_seal, "reserve": reserve_seal,
                  "scope": "quarter-data", "fit_owners": OWNERS, "epochs": epoch, "v4_epoch_equivalents": 0.,
                  "plateau": reached_plateau, "selected_epoch": best_epoch, "selected_nll": best,
                  "epoch_one_gate": receipt.file_digest(out / "epoch-one.json"),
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
    parser.add_argument("--w1", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists() or args.max_epochs < 3:
        parser.error("need a new output and at least three possible epochs")
    fit(check_unsealed(args.geometry), check_unsealed(args.reserve), check_unsealed(args.w1), out, args.max_epochs)


if __name__ == "__main__":
    main()
