"""Fit the PathIon physical law by NLL on five complete guarded corpus passes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import StaticBatch, use_expandable_segments
from casmi.training import EMA
from scripts.path_ion_fit.network import PathIonScorer
from scripts.path_ion_fit.replay import replay_buffers
from scripts.path_ion_fit.train import FORMAT, SEED, WINDOW

EPOCHS = 5


class PositiveStep(nn.Module):
    """Observation likelihood over all retained peaks of each positive scan."""

    def __init__(self, net, shape, hits, average_batch_scans):
        super().__init__()
        if net.readout is not None:
            raise ValueError("generative fit requires a readout-free physical law")
        self.net, self.shape, self.hits = net, shape, hits
        self.average_batch_scans = average_batch_scans

    def forward(self, v, ce_missing):
        out, batch, _ = self.net.emit(v, self.shape, self.hits, ce_missing)
        valid = batch["spec_valid"]
        nll = -torch.where(valid, out["spec_ll"], 0.).sum()
        signal = torch.where(valid, out["explained"], 0.).sum()
        metrics = torch.stack((nll.detach(), valid.sum(), signal.detach(),
                               out["edge_overflow"], out["hit_overflow"]))
        return nll / self.average_batch_scans, metrics


def qualify_checkpoint(config, finish):
    """The v3 scorer requires a completed exact-coverage pure-NLL checkpoint."""
    scans, moves = int(config["fit_scans"]), int(config["steps_per_epoch"])
    if (config["objective"] != "generative-nll" or config["epochs"] != EPOCHS
            or config["fixed_steps"] != EPOCHS * moves or finish["step"] != EPOCHS * moves
            or scans < 1 or moves < 1
            or finish["epoch_draws"] != [scans] * EPOCHS or finish["distinct_scans"] != scans
            or finish["epoch_tape"] != config["epoch_tape"] or finish["guard"] != config["guard"]):
        raise ValueError("v3 checkpoint lacks exact completed corpus coverage")
    return EPOCHS * moves


def open_fit(audit_path: Path, epoch_dir: Path):
    from scripts.path_ion_full.audit import open_audit
    from scripts.path_ion_full.pack import open_epoch

    audited = open_audit(audit_path)
    epoch = open_epoch(epoch_dir, expected_corpus=audited["fit_binding"])
    count = len(epoch.step_scan_count)
    scans = int(epoch.step_scan_count.sum())
    if (epoch.receipt != audited["epoch"]["manifest"] or count != audited["epoch"]["steps"]
            or scans != int(audited["fit_binding"]["inventory_scans"]) or not count or epoch.steps.stop != count):
        raise ValueError("exact epoch does not cover the audited positive corpus")
    return epoch, count, scans


def train(audit_path: Path, epoch_dir: Path, out: Path, workers: int):
    epoch, count, scans = open_fit(audit_path, epoch_dir)
    total = EPOCHS * count
    config = {
        "format": FORMAT, "guard": receipt.file_digest(audit_path), "epoch_tape": epoch.receipt,
        "objective": "generative-nll", "initializer": None, "recipe": "v3", "fixed_steps": total,
        "epochs": EPOCHS, "steps_per_epoch": count, "fit_scans": scans, "adducts": epoch.adducts,
        "hits": epoch.hits, "seed": SEED, "lr": 6e-4, "ce_missing": .35,
    }
    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    schedule = np.stack([np.random.default_rng(SEED + e).permutation(count) for e in range(EPOCHS)])
    np.save(out / "schedule.npy", schedule, allow_pickle=False)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    use_expandable_segments()
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")
    net = PathIonScorer(len(epoch.adducts), "v3").to(device).train()
    params = list(net.parameters())
    lr = torch.tensor(config["lr"], device=device)
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.01)
    ema = EMA(params, decay=.994, fused=True)
    batches = [StaticBatch(shape, device) for shape in epoch.shapes]
    calls = [torch.compile(PositiveStep(net, sh, epoch.hits, scans / count), dynamic=False, fullgraph=True)
             for sh in epoch.shapes]
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    step, slot = 0, 0
    seen, cold, warm, draws = set(), [], [], []
    totals = torch.zeros(7, device=device, dtype=torch.float64)
    t0 = window_start = time.monotonic()
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for e, order in enumerate(schedule):
            actual = 0
            for within, (idx, bucket, buffer) in enumerate(replay_buffers(epoch.steps, count, workers, order=order)):
                if idx != int(order[within]):
                    raise ValueError("physical positive steps differ from the fixed schedule")
                first = bucket not in seen
                if first:
                    print(f"first shape {bucket} at update {step}", flush=True)
                    seen.add(bucket)
                cold.append(first)
                batch = batches[bucket]
                batch.load(buffer)
                decay = .1 + .9 * (1 + math.cos(math.pi * step / total)) / 2
                lr.fill_(config["lr"] * min(1., (step + 1) / 120) * decay)
                ce_missing = torch.rand(epoch.shapes[bucket].uspectra, device=device) < config["ce_missing"]
                optimizer.zero_grad(set_to_none=True)
                begin, end = events[slot]
                begin.record()
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss, m = calls[bucket](batch.views, ce_missing)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(params, max_norm=3., foreach=True)
                optimizer.step()
                ema.update()
                end.record()
                n_expected = int(epoch.step_scan_count[idx])
                totals.add_(torch.cat((
                    m, torch.stack((~torch.isfinite(grad), m[1] != n_expected)),
                )).double())
                step += 1
                slot += 1
                if slot < WINDOW and within + 1 < count:
                    continue
                nll, n, exp, *errors = totals.tolist()
                if not math.isfinite(nll) or not math.isfinite(exp) or any(errors):
                    raise RuntimeError(f"nonfinite training, overflow or scan count mismatch at step {step}: {errors}")
                actual += int(n)
                times = [a.elapsed_time(b) for (a, b), c in zip(events[:slot], cold, strict=True) if not c]
                warm.extend(times)
                msg = {
                    "step": step, "epoch": e + 1, "epoch_draws": actual, "nll": nll / n,
                    "observed_signal_responsibility": exp / n, "seconds": time.monotonic() - window_start,
                    "cuda_p50_ms": float(np.median(times)) if times else None,
                    "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
                totals.zero_()
                slot, cold, window_start = 0, [], time.monotonic()
            if actual != scans:
                raise ValueError(f"epoch {e + 1} produced {actual} draws where {scans} were sealed")
            draws.append(actual)
        if step != total or len(warm) == 0:
            raise RuntimeError("full-corpus positive fit did not complete")
        with ema.applied():
            save_atomic({"config": config, "step": step, "weights": to_cpu(net.state_dict())}, out / "ema_fixed.pt")
        final = {
            "step": step, "recipe": "v3", "initializer": None, "guard": config["guard"],
            "epoch_tape": epoch.receipt, "epoch_draws": draws, "distinct_scans": scans,
            "schedule": receipt.file_digest(out / "schedule.npy"),
            "checkpoint": receipt.file_digest(out / "ema_fixed.pt"),
            "wall_s": time.monotonic() - t0, "cuda_p50_ms": float(np.median(warm)),
            "cuda_p90_ms": float(np.quantile(warm, .9)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "usage": scope.report(),
        }
        qualify_checkpoint(config, final)
        receipt.write(out / "result.json", final)
        print(json.dumps(final), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--epoch", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.check:
        epoch, count, scans = open_fit(args.audit, args.epoch)
        print(json.dumps({"epoch": epoch.receipt, "batches": count, "scans": scans}))
    elif args.out is None:
        p.error("--out is required for training")
    else:
        train(args.audit, args.epoch, args.out, args.workers)


if __name__ == "__main__":
    main()
