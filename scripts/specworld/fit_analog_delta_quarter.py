"""Fit the analog reader on signed candidate geometry to reserve plateau."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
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
from casmi.specworld.training import (
    V4_EPOCH_OWNERS,
    V4_FIT_LIMIT_S,
    BucketStep,
    FitThroughput,
    training_device,
)
from casmi.training import EMA
from scripts.frag_physics.roster import Inputs, read
from scripts.specworld.pack_analog_delta_full import FORMAT as FULL_TAPE_FORMAT
from scripts.specworld.profile_analog_delta import NEAR63_FORMAT, QUARTER_FORMAT, RESERVE_FORMAT
from scripts.specworld.read_analog_delta_quarter import paired_w1_gate, score_panel

QUOTAS = (6, 3, 3)
OWNERS = 60_941
MIN_DELTA = .003
STALE = 2
FULL_STALE = 4
MAX_RESERVE_W1_GAP = .10
RESIDENT_LIMIT = 3 * 2**30


class FullTape:
    """Map prepacked bytes and copy them through two event-fenced pinned slots."""

    def __init__(self, root):
        inputs = Inputs()
        proof = inputs.bind(root / "manifest.json")
        self.spec = read(proof)
        spec = self.spec
        valid = set(spec["owners"])
        held = set(spec["withheld"])
        if (spec["format"] != FULL_TAPE_FORMAT or spec["folds"] != [0, 1, 2, 3]
                or spec["routed_owners"] != V4_EPOCH_OWNERS or len(valid | held) != V4_EPOCH_OWNERS
                or valid & held or len(valid) != len(spec["owners"]) or len(held) != len(spec["withheld"])
                or spec["counts"]["owners"] != len(valid)):
            raise ValueError("full fitting needs a complete signed V4 inventory and explicit validation veto")
        self.compact = CompactAnalogBatch(AnalogBatch(**spec["shape"]), spec["lane_capacity"])
        width = self.compact.layout()[1]
        path = inputs.bind(root / "tiles.npy", spec["tiles"])
        self.raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.raw.dtype != np.uint8 or self.raw.shape != (spec["steps"], width) or not len(self.raw):
            raise ValueError("the compact training tape has the wrong tensor layout")
        self.seal = receipt.file_digest(proof)
        self.pinned = [torch.empty(width, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.maps = [tile.numpy() for tile in self.pinned]
        self.free = [torch.cuda.Event() for _ in self.pinned]

    def __len__(self):
        return len(self.raw)

    def first(self, device):
        np.copyto(self.maps[0], self.raw[0])
        return self.pinned[0].to(device)

    def replay(self, order, step):
        for index, tile in enumerate(order):
            slot = index % len(self.pinned)
            self.free[slot].synchronize()
            np.copyto(self.maps[slot], self.raw[tile])
            step(self.pinned[slot])
            self.free[slot].record(step.batch.copy_stream)


def dose_report(spec, epochs, steps, nlls):
    counts = spec.get("counts")
    if counts is None:
        counts = {key: sum(item[key] for item in spec["files"]) for key in ("live_peaks", "live_births", "live_candidates")}
    peaks, births = counts["live_peaks"], counts["live_births"]
    recent = np.asarray(nlls[-(FULL_STALE + 1):], np.float64)
    return {"optimizer_steps": steps * epochs, "owner_visits": len(spec["owners"]) * epochs,
            "candidate_acquisitions": counts["live_candidates"] * epochs, "donor_peak_tokens": peaks * epochs,
            "birth_hypothesis_tokens": births * epochs, "tokens_seen": (peaks + births) * epochs,
            "held_loss_slope_per_epoch": float(np.polyfit(np.arange(len(recent)), recent, 1)[0])
            if len(recent) > 1 else None, "held_loss_slope_window_epochs": len(recent)}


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


def epoch_one_gate(model, scorer, shape, w1, device, out, checkpoint, reserve_mrr, bags, row, nearest, sample, scope):
    started = time.perf_counter()
    inputs = Inputs()
    w1_scorer = compiled(lambda values, owners: scorer(model, values, owners),
                         variants=1, fullgraph=True, dynamic=False)
    drawn, queries = score_panel(w1, "w1", w1_scorer, device, inputs)
    if len(queries) != 1181:
        raise ValueError("epoch-one gate lost the registered W1 bags")
    full = paired_w1_gate(drawn, queries)
    w1_mrr = full["mrr_at_25"]["reader"]
    gap = reserve_mrr - w1_mrr
    report = {"epoch": 1, "reserve_mrr_at_25": reserve_mrr, "reserve_bags": bags, "w1_full": full,
              "gap": gap, "fit_epoch": row}
    if nearest is None:
        report.update(rule="reserve_gap", threshold=MAX_RESERVE_W1_GAP, passed=gap <= MAX_RESERVE_W1_GAP)
    else:
        nearest_shape, nearest_tiles, nearest_digest = nearest
        near_scorer = compiled(evaluation, variants=1, fullgraph=True, dynamic=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            near_nll, near_mrr, near_bags = reserve_nll(model, near_scorer, nearest_tiles, nearest_shape)
        tape, tape_sha = sample
        same_slates = paired_w1_gate(drawn, queries, pl.read_parquet(inputs.bind(tape, tape_sha)))
        if same_slates["bags"] != 200:
            raise ValueError("paired Forward gate requires Arm B's frozen 200-bag W1 sample")
        delta = same_slates["mrr_at_25"]["reader"] - same_slates["mrr_at_25"]["forward_v4"]
        report.update(rule="paired_forward", threshold=0., passed=delta >= 0., w1_paired=same_slates,
                      w1_sample={"path": str(tape.resolve()), "sha256": tape_sha},
                      w1_minus_forward=delta, val_nearest63={"mrr_at_25": near_mrr, "bags": near_bags,
                                                             "nll": near_nll, "geometry": nearest_digest})
    out.mkdir(parents=True, exist_ok=False)
    endpoint = out / "epoch-one.pt"
    torch.save(checkpoint | {"model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                             "edit_channels": shape.edit_channels, "condition_channels": shape.condition_channels,
                             "epoch": 1, "scope": scope}, endpoint)
    report.update(wall_s=time.perf_counter() - started, inputs=inputs.digests, checkpoint=receipt.file_digest(endpoint))
    receipt.write(out / "epoch-one.json", report)
    print({"stage": "epoch_one_gate", **{k: v for k, v in report.items() if k != "inputs"}}, flush=True)
    return report


def fit(geometry, reserve, w1, out, max_epochs, nearest63=None, w1_sample=None, full_v4=False):
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("quarter fit must run under mlq and gpuscope")
    device = training_device()
    torch.manual_seed(20261128)
    began = time.perf_counter()
    scope = "all-folds-v4" if full_v4 else "quarter-data"
    patience = FULL_STALE if full_v4 else STALE
    with usage.Scope() as usage_scope:
        if full_v4:
            tiles = FullTape(geometry)
            compact, spec, fit_seal = tiles.compact, tiles.spec, tiles.seal
            first = tiles.first(device)
            device_bytes = first.numel()
            host_bytes = sum(tile.numel() for tile in tiles.pinned)
        else:
            compact, tiles, spec, fit_seal = open_tiles(geometry, device, QUARTER_FORMAT, OWNERS)
            first = tiles[0]
            device_bytes = sum(tile.numel() for tile in tiles if tile.is_cuda)
            host_bytes = sum(tile.numel() for tile in tiles if not tile.is_cuda)
        shape = compact.dense
        selected, validation, held, reserve_seal = open_tiles(reserve, device, RESERVE_FORMAT, 134)
        nearest = None
        if bool(spec.get("near_roster")) != (nearest63 is not None):
            raise ValueError("near-first geometry and the nearest-63 evaluation must be supplied together")
        if nearest63 is not None:
            requested = read(nearest63 / "manifest.json")
            near_shape, near_tiles, near_spec, near_digest = open_tiles(
                nearest63, device, NEAR63_FORMAT, len(requested["owners"]),
            )
            if set(spec["owners"]) & set(near_spec["owners"]) or near_shape.candidates != 64:
                raise ValueError("nearest-63 must use validation owners outside this fit and width 64")
            veto = set(near_spec["forbidden_components"])
            if not veto or not veto <= set(spec.get("forbidden_components", [])):
                raise ValueError("fit geometry must exclude nearest-63 family/copy components from donors and controls")
            if spec["near_validation"] != near_spec.get("validation_owner_tape"):
                raise ValueError("fit and nearest-63 geometry use different full validation-owner tapes")
            nearest = near_shape, near_tiles, near_digest
        load_seconds = time.perf_counter() - began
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
        prewarm(((opt, first),))
        opt(first)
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
                if full_v4:
                    tiles.replay(order, opt)
                else:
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
                dose = dose_report(spec, epoch, len(tiles), [item["reserve_nll"] for item in reports] + [nll])
                row = {"epoch": epoch, "owners": len(spec["owners"]), "steps": len(tiles), "wall_s": warm_wall,
                       "epoch_including_reserve_s": time.perf_counter() - wall,
                       "ms_per_step": 1000. * warm_wall / len(tiles), "reserve_nll": nll, "reserve_mrr_at_25": mrr,
                       "competitive_reserve_bags": bags, "stale": stale, "last_tile_mined": mining, "dose": dose}
                reports.append(row)
                print(row, flush=True)
                if epoch == 1:
                    with ema.applied():
                        gate = epoch_one_gate(model, evaluation, shape, w1, device, out,
                                              {"fit": fit_seal, "reserve": reserve_seal}, mrr, bags, row,
                                              nearest, w1_sample, scope)
                    if not full_v4 and not gate["passed"]:
                        telemetry = timing.packed_report(windows)
                        receipt.write(out / "stopped.json", {"reason": gate["rule"], "epochs": 1,
                                      "gate": receipt.file_digest(out / "epoch-one.json"), "telemetry": telemetry,
                                      "usage": usage_scope.report(), "run_wall_s": time.perf_counter() - began})
                        raise RuntimeError(f"epoch-one {gate['rule']} gate failed")
                if (epoch >= patience + 1 and stale >= patience
                        and (not full_v4 or dose["held_loss_slope_per_epoch"] >= -MIN_DELTA)):
                    break
            telemetry = timing.packed_report(windows)
        reached_plateau = (epoch >= patience + 1 and stale >= patience
                           and (not full_v4 or dose["held_loss_slope_per_epoch"] >= -MIN_DELTA))
        warm_busy = telemetry["warm_gpu_busy_pct"]
        endpoint = None
        if reached_plateau:
            endpoint = out / "best.pt"
            torch.save({"model": checkpoints, "edit_channels": shape.edit_channels,
                        "condition_channels": shape.condition_channels, "fit": fit_seal,
                        "reserve": reserve_seal, "epoch": best_epoch, "scope": scope}, endpoint)
        report = {"format": "casmi-specreader-analog-fit-v2", "fit": fit_seal, "reserve": reserve_seal,
                  "scope": scope, "fit_owners": len(spec["owners"]), "epochs": epoch, "dose": dose,
                  "routed_owners": spec.get("routed_owners", OWNERS), "withheld_owners": len(spec.get("withheld", [])),
                  "withheld_swap_recipients": spec.get("withheld_swap_recipients", 0),
                  "near_source_owners": spec.get("near_source_owners", {}),
                  "selected_dose": reports[best_epoch - 1]["dose"],
                  "v4_epoch_equivalents": dose["owner_visits"] / V4_EPOCH_OWNERS,
                  "plateau": reached_plateau, "selected_epoch": best_epoch, "selected_nll": best,
                  "epoch_one_gate": receipt.file_digest(out / "epoch-one.json"),
                  "gpu_busy_gate": warm_busy is not None and warm_busy >= 70.,
                  "epoch_budget_gate": max(row["epoch_including_reserve_s"] for row in reports) <= V4_FIT_LIMIT_S,
                  "load_wall_s": load_seconds, "capture_wall_s": capture_seconds,
                  "run_wall_s": time.perf_counter() - began, "resident_fit_bytes": device_bytes,
                  "pinned_fit_bytes": host_bytes,
                  "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                  "epochs_log": reports, "telemetry": telemetry, "usage": usage_scope.report(),
                  "checkpoint": receipt.file_digest(endpoint) if endpoint else None,
                  "source": receipt.source_digests()}
        receipt.write(out / "fit.json", report)
        if not reached_plateau:
            raise RuntimeError("fit stopped before the independent reserve plateau")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("reserve", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--w1", type=Path, required=True)
    parser.add_argument("--nearest63", type=Path)
    parser.add_argument("--w1-sample", type=Path)
    parser.add_argument("--w1-sample-sha256")
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--full-v4", action="store_true")
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists() or args.max_epochs < (FULL_STALE + 1 if args.full_v4 else 3):
        parser.error("need a new output and at least three possible epochs")
    if len({item is None for item in (args.w1_sample, args.w1_sample_sha256, args.nearest63)}) != 1:
        parser.error("supply the independent nearest-63 cell and the frozen W1 sample with its digest together")
    if args.full_v4 and args.nearest63 is None:
        parser.error("full V4 fitting uses the shared near-first tape and both transfer cells")
    nearest = check_unsealed(args.nearest63) if args.nearest63 else None
    sample = (check_unsealed(args.w1_sample), args.w1_sample_sha256) if args.w1_sample else None
    fit(check_unsealed(args.geometry), check_unsealed(args.reserve), check_unsealed(args.w1), out, args.max_epochs,
        nearest, sample, args.full_v4)


if __name__ == "__main__":
    main()
