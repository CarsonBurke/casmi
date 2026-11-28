"""Fit normalized lattice physics on every signed V4 physical positive."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled, use_blocking_sync, use_expandable_segments
from casmi.forward.model import ForwardConfig
from casmi.specworld.physics_lattice import LatticePhysics
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.forward_v3.train import CE_MISSING, SEED, WINDOW, verify_update_counts
from scripts.path_ion_full.audit import open_audit
from scripts.specworld.lattice_batches import LatticeTape, expand_graph, ordered_map
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_probe import guarded_probe
from scripts.specworld.physics_data import REBIND
from scripts.specworld.prepare_physics_v6 import add_fit_paths, projected_fit_sources

FORMAT = "casmi-specworld-physics-v6-lattice"
LR = 4e-4
CE_WEIGHT = .05
INFORMATIVE_WEIGHT = .25
PLATEAU_DELTA = .003
PLATEAU_PATIENCE = 2
EARLIEST_PLATEAU = 3
CONTINUATION_WARMUP = 64


def model_for(config):
    return LatticePhysics(ForwardConfig(**config["model"]), n_carriers=int(config["carriers"]))


def verify_fit_tiles(tape, epoch, *, profile):
    """Verify both one-draw coverage and each stage's acquisition order."""
    steps = len(epoch.step_scan_count)
    if not profile:
        tape.full_order(steps)
    elif len(tape) != 4:
        raise ValueError("profiling uses the four physical fit tiles in the registered assay")
    offsets = np.r_[0, np.cumsum(epoch.step_scan_count)]
    for i, src in enumerate(tape.source_steps):
        a, b = offsets[src:src + 2]
        lo, hi = tape.scan_off[i:i + 2]
        if (tape.actual[i].instances != b - a
                or not np.array_equal(tape.scan_ids[lo:hi], np.sort(epoch.roster[a:b, 1]))):
            raise ValueError("staged positive tile changed the admitted scan ordinals")



def load_continuation(parent, parent_sha, ema_sha, config):
    """Bind the selected EMA from a capped fit to the identical signed inputs."""
    result_path = parent / "result.json"
    ema_path = parent / "best_probe_ema.pt"
    result_digest = receipt.file_digest(result_path)
    ema_digest = receipt.file_digest(ema_path)
    if (result_digest["sha256"], ema_digest["sha256"]) != (parent_sha, ema_sha):
        raise ValueError("lattice continuation parent digests differ from the registered inputs")
    result = json.loads(result_path.read_text())
    saved = torch.load(ema_path, map_location="cpu", weights_only=True)
    epochs = len(result["epoch_draws"])
    best = result["selected_epoch"]
    steps = config["steps_per_epoch"]
    fields = ("format", "model", "carriers", "adducts", "fit_scans", "steps_per_epoch", "epoch_tape",
              "guard", "projection", "probe_binding", "probe_projection", "ce_missing", "lr",
              "ce_weight", "informative_weight", "probe_patience", "probe_min_delta")
    schedule_path = parent / "schedule.npy"
    if receipt.file_digest(schedule_path) != result["schedule"]:
        raise ValueError("lattice continuation parent schedule changed")
    schedule = np.load(schedule_path, allow_pickle=False)
    if (result["stop_reason"] != "budget_before_plateau"
            or saved["config"].get("continuation") is not None
            or any(saved["config"][field] != config[field] for field in fields)
            or result["guard"] != config["guard"] or result["epoch_tape"] != config["epoch_tape"]
            or result["projection"] != config["projection"]
            or result["epoch_draws"] != [config["fit_scans"]] * epochs
            or result["step"] != epochs * steps
            or any(result["updates"][key] != result["step"] for key in ("adamw", "ema"))
            or schedule.shape != (epochs, steps)
            or not np.equal(np.sort(schedule, axis=1), np.arange(steps)).all()
            or len(result["probe_history"]) != epochs
            or not 1 <= best <= epochs or saved["step"] != best * steps):
        raise ValueError("lattice continuation requires a complete capped parent with the same signed tapes")
    baseline = result["probe_history"][best - 1]["nll"]
    if not math.isfinite(baseline) or result["probe_history"][-1]["best_epoch"] != best:
        raise ValueError("lattice continuation parent probe selection is invalid")
    return saved["weights"], {
        "parent_result": result_digest, "parent_ema": ema_digest, "parent_best_epoch": best,
        "parent_passes": epochs, "baseline_nll": baseline, "warmup_steps": CONTINUATION_WARMUP,
        "optimizer": "fresh_adamw",
    }

def checked_endpoint(run, audit_path):
    """Only a complete, finite, probe-selected endpoint can score sealed lanes."""
    audit = open_audit(audit_path)
    result = json.loads((run / "result.json").read_text())
    endpoint = run / "ema_fixed.pt"
    if (result["format"] != FORMAT or result["stop_reason"] != "probe_plateau"
            or result["guard"] != receipt.file_digest(audit_path)
            or result["epoch_tape"] != audit["epoch"]["manifest"]
            or receipt.file_digest(endpoint) != result["checkpoint"]
            or receipt.file_digest(run / "schedule.npy") != result["schedule"]):
        raise ValueError("v6 endpoint lacks the registered plateau or its artifact seals")
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    draws = result["epoch_draws"]
    steps = int(audit["epoch"]["steps"])
    fit_scans = int(audit["fit_binding"]["inventory_scans"])
    history = result["probe_history"]
    best = int(result["selected_epoch"])
    schedule = np.load(run / "schedule.npy", mmap_mode="r", allow_pickle=False)
    if schedule.shape != (len(draws), steps) or not np.equal(np.sort(schedule, axis=1), np.arange(steps)).all():
        raise ValueError("v6 endpoint schedule does not cover whole admitted passes")
    continuation = config.get("continuation")
    incumbent = math.inf if continuation is None else continuation["baseline_nll"]
    if continuation is not None and not math.isfinite(incumbent):
        raise ValueError("lattice endpoint continuation baseline is invalid")
    selected, stale = 0, 0
    for i, row in enumerate(history, 1):
        if row["nll"] < incumbent - PLATEAU_DELTA:
            incumbent, selected, stale = row["nll"], i, 0
        else:
            stale += 1
        if row["epoch"] != i or row["best_epoch"] != selected or row["stale"] != stale:
            raise ValueError("lattice endpoint probe history violates its selection rule")
    if (config.get("continuation") != result.get("continuation")
            or selected != best or stale < PLATEAU_PATIENCE
            or config["guard"] != result["guard"] or config["epoch_tape"] != result["epoch_tape"]
            or not config["fit_scans"] == fit_scans == result["distinct_scans"]
            or config["steps_per_epoch"] != steps or any(n != fit_scans for n in draws)
            or not len(draws) == len(history) == result["step"] // steps
            or result["updates"]["adamw"] != result["step"] or result["updates"]["ema"] != result["step"]
            or not ((1 if continuation is None else 0) <= best <= len(draws) - PLATEAU_PATIENCE)
            or len(draws) < EARLIEST_PLATEAU or saved["step"] != best * steps
            or any(not math.isfinite(row["nll"]) for row in history)
            or config["probe_binding"]["fit_overlap"] != {"owners": 0, "keys": 0, "formulas": 0, "scan_copies": 0}):
        raise ValueError("v6 checkpoint failed audited positive coverage or independent probe checks")
    return saved, result


def schedule_for(tape, e, *, epoch_offset=0):
    order = np.random.default_rng(SEED + e + epoch_offset).permutation(len(tape))
    if e == 0:
        buckets = tape.steps.bucket[order]
        warmup = np.concatenate([order[buckets == b][:2] for b in range(len(tape.shapes))])
        order = np.r_[warmup, order[~np.isin(order, warmup)]]
    return order


def profile_fit_schedule(tape, cycles):
    """Capture every full-fit bucket at a representative real tile."""
    work = np.asarray([8 * s.prefixes + 2 * s.nodes + s.edges for s in tape.actual])
    sample = []
    for i in range(len(tape.shapes)):
        ids = np.flatnonzero(tape.steps.bucket == i)
        sorted_ids = ids[np.argsort(work[ids], kind="stable")]
        sample.append(sorted_ids[len(ids) // 2])
    return np.r_[np.repeat(sample, 2), np.repeat(sample, cycles - 2)]


class PinnedIngress:
    """Reuse two pinned host buffers, with acquisition copies fenced by CUDA events."""

    def __init__(self, tape):
        capacity = max(shape.layout()[1] for shape in tape.shapes)
        self.slots = [torch.empty(capacity, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.finished = [torch.cuda.Event() for _ in self.slots]
        self.cursor = 0
        self.used = [False] * len(self.slots)

    def transfer(self, page, batch):
        slot = self.cursor
        self.cursor = (slot + 1) % len(self.slots)
        event = self.finished[slot]
        if self.used[slot]:
            event.synchronize()
        host = self.slots[slot][:page.numel()]
        host.copy_(page)
        batch.load(host)
        event.record()
        self.used[slot] = True


def page_batches(tape, order, workers, *, epoch=None):
    """Workers decompress pageable buffers and never enter the CUDA runtime."""
    return ordered_map(lambda i: tape.load(i, epoch=epoch, pin=False), order, workers)


class Objective(torch.nn.Module):
    def __init__(self, model, shape, average):
        super().__init__()
        self.model, self.shape, self.average = model, shape, average

    def forward(self, v):
        out = self.model(v | expand_graph(v, self.shape))
        valid = v["inst_valid"]
        n = valid.sum()
        score = out["spec_ll"].sum()
        informative = out["informative_ll"].sum()
        ce = out["ce_loss"]
        loss = -(score + INFORMATIVE_WEIGHT * informative) / self.average + CE_WEIGHT * ce
        real = v["s_peaks"] > 0
        gate = out["scan_gate"].masked_fill(~real, 0.).sum()
        metrics = torch.stack((
            -score.detach(), n, -informative.detach(), out["signal_tic"].sum().detach(),
            ce.detach(), gate.detach(), real.sum(), v["edge_valid"].sum(),
        )).double()
        return loss, metrics


class ReadTile(torch.nn.Module):
    def __init__(self, model, shape):
        super().__init__()
        self.model, self.shape = model, shape

    def forward(self, v):
        out = self.model(v | expand_graph(v, self.shape))
        return out["spec_ll"], out["signal_tic"]


def reader_for(net, tape, device):
    readings = []
    for cap in tape.shapes:
        tile = ReadTile(net, cap)
        call = compiled(tile, variants=2, fullgraph=True)
        readings.append(GraphedForward(tile, call, StaticBatch(cap, device), torch.bfloat16, warmup=2))
    return readings


@torch.no_grad()
def read_tape(tape, readers, workers, *, device, ingress=None):
    """Retain signed physical instance order; aggregate no candidate scores here."""
    order = np.arange(len(tape))
    offset = np.r_[0, np.cumsum([sh.instances for sh in tape.actual])]
    like = torch.empty((2, int(offset[-1])), dtype=torch.float32, device=device)
    ingress = PinnedIngress(tape) if ingress is None else ingress
    for idx, bucket, buf in page_batches(tape, order, workers):
        n = tape.actual[idx].instances
        indices = slice(offset[idx], offset[idx + 1])
        reader = readers[bucket]
        ingress.transfer(buf, reader.batch)
        score, signal = reader(None)
        like[0, indices].copy_(score[:n])
        like[1, indices].copy_(signal[:n])
    read = like.cpu().numpy()
    if not np.isfinite(read).all():
        raise ValueError("lattice replay produced nonfinite scores")
    return read


def fit(args, throughput):
    epoch, steps, scans, binding = projected_fit_sources(args.audit, args.epoch, args.features, args.admission)
    sampled_tape = args.profile and not args.full_geometry
    tape = LatticeTape(args.tape, binding | {"role": "profile" if sampled_tape else "fit"})
    verify_fit_tiles(tape, epoch, profile=sampled_tape)
    capacity = {} if sampled_tape else rebucket_replay({"fit": tape})["fit"]
    if tape.adducts != epoch.adducts:
        raise ValueError("lattice tape changed the admitted adduct vocabulary")
    carriers = tape.shapes[0].carriers
    probe = probe_binding = None
    if not args.profile:
        if args.probe is None:
            raise ValueError("full v6 fit requires the independent plateau probe tape")
        _, guard = guarded_probe(args.data, args.audit, epoch)
        probe_binding = binding | guard | {"role": "probe"}
        probe = LatticeTape(args.probe, probe_binding)
        if probe.adducts != tape.adducts or not all(sh.carriers == carriers for sh in probe.shapes):
            raise ValueError("independent probe changed the fixed acquisition vocabulary")
    if not all(sh.carriers == carriers for sh in tape.shapes):
        raise ValueError("lattice training shapes lack a common carrier vocabulary")
    config = {
        "format": FORMAT, "model": asdict(ForwardConfig(n_adducts=len(epoch.adducts), library=False, noise_gate="peak")),
        "carriers": carriers, "adducts": list(epoch.adducts), "fit_scans": scans, "steps_per_epoch": steps,
        "epoch_tape": epoch.receipt, "guard": binding["guard"], "projection": tape.digest,
        "probe_binding": probe_binding, "probe_projection": probe.digest if probe is not None else None,
        "read_capacity": capacity, "read_shapes": [asdict(sh) for sh in tape.shapes],
        "compile_mode": "default",
        "lr": LR, "ce_weight": CE_WEIGHT, "ce_missing": CE_MISSING, "informative_weight": INFORMATIVE_WEIGHT,
        "probe_patience": PLATEAU_PATIENCE, "probe_min_delta": PLATEAU_DELTA,
        "seed": SEED, "sources": receipt.source_digests(),
    }
    weights, continuation = None, None
    if args.continue_from is not None:
        weights, continuation = load_continuation(args.continue_from, args.parent_sha, args.ema_sha, config)
        config["continuation"] = continuation
    epoch_offset = 0 if continuation is None else continuation["parent_passes"]
    warmup = max(1, steps // 4) if continuation is None else CONTINUATION_WARMUP
    args.out.mkdir(exist_ok=False, parents=True)
    receipt.write(args.out / "config.json", config)
    use_expandable_segments()
    use_blocking_sync()
    device = training_device()
    torch.manual_seed(SEED)
    random.seed(SEED)
    net = model_for(config).to(device).train()
    if weights is not None:
        net.load_state_dict(weights, strict=True)
        save_atomic({"config": config, "step": 0, "weights": weights}, args.out / "best_probe_ema.pt")
        del weights
    params = list(net.parameters())
    lr = torch.tensor(LR, device=device)
    opt = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.02)
    ema = EMA(params, decay=.5 ** (1. / (.5 * steps)), fused=True)
    pool = torch.cuda.graph_pool_handle()
    last = torch.empty(8, dtype=torch.float64, device=device)
    totals = torch.zeros_like(last)
    avg = scans / steps
    train_calls = []
    for shape in tape.shapes:
        fn = compiled(Objective(net, shape, avg), variants=2, fullgraph=True)
        train_calls.append(BucketStep(StaticBatch(shape, device), fn, opt, last, clip=1., ema=ema, pool=lambda: pool))
    ingress = PinnedIngress(tape)
    probe_calls = None if probe is None else reader_for(net, probe, device)
    probe_ingress = None if probe is None else PinnedIngress(probe)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    window = 8 if args.profile else WINDOW
    schedule, epoch_draws, warm_windows, history = [], [], [], []
    warm_buckets = [[] for _ in tape.shapes]
    stale, step, best, best_epoch = 0, 0, math.inf, 0
    if continuation is not None:
        best = continuation["baseline_nll"]
    started = time.monotonic()
    updates, end_reason = {}, "profile" if args.profile else "budget_before_plateau"
    with usage.Scope() as scope, (args.out / "steps.jsonl").open("w") as log:
        for e in range(1 if args.profile else args.max_epochs):
            epoch_start = time.monotonic()
            order = schedule_for(tape, e, epoch_offset=epoch_offset)
            if args.profile:
                order = (profile_fit_schedule(tape, args.profile_cycles) if args.full_geometry
                         else np.tile(order, args.profile_cycles))
            schedule.append(order)
            left, draws, ready, count_edges = 0, 0, [], 0
            window_start = loader_start = time.monotonic()
            loader = 0.
            for k, (idx, bucket, buf) in enumerate(page_batches(tape, order, args.workers, epoch=e + epoch_offset)):
                loader += time.monotonic() - loader_start
                if order[k] != idx:
                    raise ValueError("lattice replay moved a sealed physical tile")
                call = train_calls[bucket]
                if call.calls == 0:
                    print(f"compile lattice bucket {bucket} at step {step}", flush=True)
                ready.append((call.graph is not None, bucket))
                lr.fill_(LR * min(1., (step + 1) / warmup))
                begin, end = events[len(ready) - 1]
                begin.record()
                ingress.transfer(buf, call.batch)
                call(None)
                totals.add_(last)
                end.record()
                if call.calls == call.warmup and all(c.graph is None for c in train_calls):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                left += tape.actual[idx].instances
                count_edges += tape.actual[idx].edges
                step += 1
                if len(ready) < window and k + 1 < len(order):
                    loader_start = time.monotonic()
                    continue
                nll, count, nll_informative, signal, ce, gate, ns, edge = totals.tolist()
                if (count != left or edge != count_edges or any(not math.isfinite(x) for x in (nll, signal, ce, gate))):
                    raise RuntimeError(f"lattice fit lost physical instances or edges: {step}, {count}/{left}, {edge}")
                wall = time.monotonic() - window_start
                elapsed = [a.elapsed_time(b) for a, b in events[:len(ready)]]
                for (captured, b), duration in zip(ready, elapsed, strict=True):
                    if captured:
                        warm_buckets[b].append(duration)
                cuda_ms = sum(elapsed)
                reused = sum(captured for captured, _ in ready)
                if reused == len(ready):
                    warm_windows.append((window_start, wall, len(ready), cuda_ms))
                row = {"epoch": e + 1, "step": step, "visits": int(count), "loss": nll / count,
                       "informative_nll": nll_informative / count, "ce_loss": ce / len(ready),
                       "signal_tic": signal / count, "mean_gate": gate / ns,
                       "match_edges": int(edge), "wall_ms": 1000 * wall / len(ready),
                       "cuda_ms": cuda_ms / len(ready), "loader_ms": 1000 * loader / len(ready),
                       "captured": reused,
                       "warm_bucket_ms": {str(b): float(np.mean(sample[-32:]))
                                          for b, sample in enumerate(warm_buckets) if sample}}
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                draws += int(count)
                left, ready, loader, count_edges = 0, [], 0., 0
                totals.zero_()
                window_start = loader_start = time.monotonic()
            expected = sum(tape.actual[i].instances for i in order) if args.profile else scans
            if draws != expected or (not args.profile and step != (e + 1) * steps):
                raise ValueError("lattice epoch did not visit each signed acquisition exactly once")
            epoch_draws.append(draws)
            updates = verify_update_counts(opt, ema, params, step)
            if probe is None:
                continue
            with ema.applied():
                ll = read_tape(probe, probe_calls, args.workers, device=device, ingress=probe_ingress)[0]
                score = -float(ll.mean(dtype=np.float64))
                improved = score < best - PLATEAU_DELTA
                if improved:
                    best, best_epoch = score, e + 1
                    with torch.no_grad():
                        save_atomic({"config": config, "step": step, "weights": to_cpu(net.state_dict())},
                                    args.out / "best_probe_ema.pt")
            stale = 0 if improved else stale + 1
            row = {"epoch": e + 1, "nll": score, "visits": len(ll), "best_epoch": best_epoch,
                   "stale": stale, "wall_s": time.monotonic() - epoch_start}
            history.append(row)
            log.write(json.dumps({"probe": row}) + "\n")
            log.flush()
            print(json.dumps({"probe": row}), flush=True)
            if e + 1 >= EARLIEST_PLATEAU and stale >= PLATEAU_PATIENCE:
                end_reason = "probe_plateau"
                break

    np.save(args.out / "schedule.npy", np.stack(schedule), allow_pickle=False)
    result = {"format": FORMAT, "guard": binding["guard"], "epoch_tape": epoch.receipt,
              "projection": tape.digest,
              "schedule": receipt.file_digest(args.out / "schedule.npy"), "step": step,
              "epoch_draws": epoch_draws,
              "distinct_scans": scans if not args.profile else sum(tape.actual[i].scans for i in np.unique(schedule[0])),
              "full_fit_bucket_tiles": np.bincount(tape.steps.bucket, minlength=len(tape.shapes)).tolist(),
              "warm_buckets": [
                  {"steps": len(b), "mean_cuda_ms": float(np.mean(b)), "p90_cuda_ms": float(np.quantile(b, .9))}
                  if b else {"steps": 0} for b in warm_buckets
              ],
              "selected_epoch": best_epoch, "probe_history": history, "stop_reason": end_reason,
              "updates": updates, "wall_s": time.monotonic() - started, "usage": scope.report(),
              "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
              "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30}
    if continuation is not None:
        result["continuation"] = continuation
    result.update(throughput.packed_report(warm_windows))
    if end_reason == "probe_plateau":
        terminal = args.out / "ema_fixed.pt"
        os.replace(args.out / "best_probe_ema.pt", terminal)
        result["checkpoint"] = receipt.file_digest(terminal)
    receipt.write(args.out / "result.json", result)
    print(json.dumps(result), flush=True)
    if end_reason == "budget_before_plateau":
        raise RuntimeError("lattice fit exhausted its attempt budget before probe-NLL plateau")


def main():
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("lattice training requires mlq and gpuscope")
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    p = argparse.ArgumentParser(description=__doc__)
    add_fit_paths(p)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--tape", type=Path, required=True)
    p.add_argument("--probe", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--continue-from", type=Path)
    p.add_argument("--parent-sha")
    p.add_argument("--ema-sha")
    p.add_argument("--max-epochs", type=int, default=12)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--full-geometry", action="store_true", help="Profile shapes from the complete fit tape.")
    p.add_argument("--profile-cycles", type=int, default=24)
    a = p.parse_args()
    if ((a.continue_from is not None and (a.profile or not a.parent_sha or not a.ema_sha))
            or (a.continue_from is None and (a.parent_sha or a.ema_sha))):
        p.error("continuation requires a full fit and both registered parent hashes")
    if a.full_geometry and not a.profile:
        p.error("--full-geometry is a profiling mode")
    if a.max_epochs < EARLIEST_PLATEAU or a.profile_cycles < 12:
        p.error("must allow for the fixed probe patience and at least one warm profile window")
    with FitThroughput() as timing:
        fit(a, timing)


if __name__ == "__main__":
    main()
