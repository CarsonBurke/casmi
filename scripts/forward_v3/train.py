"""Train a fresh full ForwardModel on the audited positive PathIon epoch."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.gpumatch import RaggedModel, expand
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, NOISE_GATE_BOUND, ForwardConfig, ForwardModel
from casmi.kernels.match_lik import match_likelihood
from casmi.training import EMA
from scripts.path_ion_full.train import open_fit

EPOCHS, SEED, WINDOW = 3, 2603, 32
CONTINUATION_EPOCHS = 9
LR, CE_MISSING = .0004, .35
FORMAT = "casmi-forward-v3-guarded-positive-v1"
PACKED_SPECTRA = Path("data/e2s/kgroups/spectra")


class AugmentedForward(RaggedModel):
    """Full graph and ion head with sparse matching and optional isotope support."""

    def __init__(self, model, shape, hits=4, *, isotope=None):
        super().__init__(model, shape, hits)
        self.matcher = isotope if isotope is not None else match_likelihood

    def _forward_tensor(self, v):
        if self.training:
            mask = torch.rand((self.shape.uspectra, 1), device=v["s_ce"].device) < CE_MISSING
            v = v | {"s_ce": v["s_ce"].masked_fill(mask, torch.nan)}
        batch, matching = expand(v, self.shape)
        model = self.model
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        rows, glob, cond, _ = model._ion_logits(indexed)
        t = model.noise_logits(indexed, glob, cond)
        return self.matcher(batch | matching, rows, t, model.offset_ppm, model.log_sigma_ppm,
                            model.log_sigma_abs, edges=self.shape.edges, hits=self.hits, per_peak=model.per_peak_noise)


class Update(GraphedStep):
    def __init__(self, model, kernel, optimizer, ema, batch, shape, average, pool):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.optimizer, self.ema = model, kernel, optimizer, ema
        self.average = average
        self.params = list(model.parameters())
        self.peak = None
        self.inputs = batch.views
        if model.per_peak_noise:
            self.peak = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device)
            self.inputs = batch.views | {"p_feat": self.peak}
        self.totals = torch.zeros(8, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        self.optimizer.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        valid = self.inputs["n"][1]
        loss = -out["spec_ll"].sum()
        (loss / self.average).backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1., foreach=True)
            self.optimizer.step()
            self.ema.update()
            gate_count = self.inputs["s_peaks"].sum() if self.model.per_peak_noise else valid
            on = torch.arange(len(out["noise_gate"]), device=loss.device) < gate_count
            gate = torch.where(on, out["noise_gate"].sigmoid(), 0.).sum()
            self.totals.add_(torch.stack((
                loss.detach(), valid, out["explained"].sum(), out["edge_overflow"], out["hit_overflow"],
                (~torch.isfinite(norm)).float(), gate, on.sum(),
            )).double())

    def load_and_step(self, buf, peak):
        if self.peak is not None:
            self.peak.copy_(peak, non_blocking=True)
        self(buf)


def fit_config(adducts):
    return ForwardConfig(n_adducts=len(adducts), library=False, noise_gate="peak")


def order_for(epoch, epoch_id, *, offset=0):
    """Compile both occupied shapes before either starts sharing the capture pool."""
    steps = len(epoch.step_scan_count)
    order = np.random.default_rng(SEED + offset + epoch_id).permutation(steps)
    if epoch_id:
        return order
    peak = epoch.steps.bucket[order]
    first = np.concatenate([order[peak == b][:3] for b in range(len(epoch.shapes))])
    if len(first) != 3 * len(epoch.shapes):
        raise ValueError("each signed training shape requires three distinct physical warmup batches")
    return np.r_[first, order[~np.isin(order, first)]]


def replay(epoch, sidecar, order, workers):
    """Decompress the existing signed batch once and attach only its acquisition sidecar."""
    nphys = np.r_[0, np.cumsum(epoch.step_scan_count)]
    tape = epoch.steps

    def load(idx):
        bucket = int(tape.bucket[idx])
        shape = epoch.shapes[bucket]
        buf = tape.load(idx, int(tape.nbytes[idx]))
        if sidecar is None:
            return idx, bucket, buf.pin_memory(), None
        view = shape.views(buf)
        ids = epoch.roster[nphys[idx]:nphys[idx + 1], 1]
        scans, owners = np.unique(ids, return_inverse=True)
        if not np.array_equal(view["i_spec"][:len(ids)].numpy(), owners):
            raise ValueError("peak features do not bind the signed distinct scan ordering")
        peak = torch.zeros((shape.upeaks, N_PEAK_FEATURES), dtype=torch.float32, pin_memory=True)
        sidecar.copy(peak.numpy(), scans, view["s_peaks"][:len(scans)].numpy())
        return idx, bucket, buf.pin_memory(), peak

    jobs = iter(map(int, order))
    width = min(2, workers, grant())
    with ThreadPoolExecutor(max_workers=width) as pool:
        pending = deque()
        for _ in range(width):
            if (idx := next(jobs, None)) is not None:
                pending.append(pool.submit(load, idx))
        while pending:
            batch = pending.popleft().result()
            if (idx := next(jobs, None)) is not None:
                pending.append(pool.submit(load, idx))
            yield batch


def check_admission(audit, epoch_path, features, admission):
    from scripts.forward_v3.admission import open_admission
    from scripts.forward_v3.peak_features import PeakFeatureSidecar

    epoch, total, scans = open_fit(audit, epoch_path)
    open_admission(admission, audit_path=audit, epoch=epoch)
    sidecar = PeakFeatureSidecar.open(features, PACKED_SPECTRA)
    manifest = json.loads((features / "manifest.json").read_text())
    require_fit_features(manifest, receipt.file_digest(audit), epoch.receipt, scans)
    return epoch, total, scans, sidecar


def require_fit_features(manifest, audit, epoch, scans):
    for name, expected in (("audit", audit), ("epoch", epoch)):
        recorded = manifest.get("inputs", {}).get(name, {})
        if {k: recorded.get(k) for k in expected} != expected:
            raise ValueError(f"fit peak features do not bind the admitted {name}")
    if manifest.get("selected_scans") != scans:
        raise ValueError("fit peak features do not cover the admitted scan count")


def verify_update_counts(opt, ema, params, step):
    counts = [opt.state.get(p, {}).get("step") for p in params]
    if not counts or any(c is None for c in counts):
        raise RuntimeError("AdamW has no update counter for a trained parameter")
    actual = torch.stack([ema.n, *counts]).tolist()
    if any(n != step for n in actual):
        raise RuntimeError(f"optimizer or EMA update mismatch at step {step}: EMA={actual[0]}, "
                           f"AdamW range={min(actual[1:])}–{max(actual[1:])}")
    return {"adamw": step, "ema": step, "parameters": len(counts)}


def continuation(parent, audit, epoch, admission, sidecar):
    from scripts.forward_v3.score import checked_endpoint

    saved, finish = checked_endpoint(parent, audit, fresh_only=True)
    config = saved["config"]
    if (config["epoch_tape"] != epoch.receipt or config["fit_peak_features"] != sidecar.digest
            or config["endpoint_admission"] != receipt.file_digest(admission)
            or saved["step"] != EPOCHS * len(epoch.step_scan_count)):
        raise ValueError("continuation checkpoint uses a different physical fit inventory")
    return saved, {
        "run": str(parent.resolve()), "checkpoint": finish["checkpoint"],
        "result": receipt.file_digest(parent / "result.json"), "prior_updates": saved["step"],
    }


def load_parent(net, saved):
    weights = saved["weights"]
    if net.per_peak_noise:
        net.load_state_dict(weights, strict=True)
        return
    missing, unexpected = net.load_state_dict(
        {key: value for key, value in weights.items() if not key.startswith("peak_noise.")}, strict=False,
    )
    if unexpected or set(missing) != {key for key in net.state_dict() if key.startswith("noise_head.")}:
        raise ValueError("continuation must load all parameters outside the new molecule noise head")
    with torch.no_grad():
        last = net.noise_head[-1]
        last.weight.zero_()
        t = math.log(.47 / .53)
        last.bias.fill_(NOISE_GATE_BOUND * math.atanh(t / NOISE_GATE_BOUND))


def run(audit, epoch_path, features, out, workers, profile, admission, *, parent=None, noise_gate="peak"):
    epoch, per_epoch, scans, sidecar = check_admission(audit, epoch_path, features, admission)
    epochs = EPOCHS if parent is None else CONTINUATION_EPOCHS
    max_updates = epochs * per_epoch
    cfg = replace(fit_config(epoch.adducts), noise_gate=noise_gate)
    saved, initializer = (None, None) if parent is None else continuation(parent, audit, epoch, admission, sidecar)
    config = {
        "format": FORMAT, "model": asdict(cfg), "initializer": initializer, "adducts": epoch.adducts,
        "guard": receipt.file_digest(audit), "endpoint_admission": receipt.file_digest(admission),
        "epoch_tape": epoch.receipt, "fit_scans": scans, "steps_per_epoch": per_epoch,
        "epochs": epochs, "fixed_steps": max_updates, "seed": SEED,
        "lr": LR, "ce_missing": CE_MISSING, "peak_features": "native14" if cfg.noise_gate == "peak" else "none",
        "fit_peak_features": sidecar.digest,
    }
    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    use_expandable_segments()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")
    net = ForwardModel(cfg).to(device).train()
    if saved is not None:
        load_parent(net, saved)
        del saved
    params = list(net.parameters())
    lr = torch.tensor(LR, device=device)
    opt = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.01)
    ema = EMA(params, decay=.994, fused=True)
    first = torch.cuda.graph_pool_handle()
    calls = []
    for base in epoch.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES if net.per_peak_noise else 0)
        kernel = AugmentedForward(net, shape, epoch.hits)
        calls.append(Update(net, compile_static(kernel, variants=len(epoch.shapes), fullgraph=True),
                            opt, ema, StaticBatch(base, device), shape, scans / per_epoch, lambda: first))

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    schedule = np.stack([order_for(epoch, e, offset=EPOCHS if parent is not None else 0) for e in range(epochs)])
    work = (schedule[0, :64],) if profile else schedule
    np.save(out / "schedule.npy", np.asarray(work), allow_pickle=False)
    step, warm, draws = 0, [], []
    start = time.monotonic()
    waits = []
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for e, order in enumerate(work):
            count, expected, flags = 0, 0, []
            window_start = before_next = time.monotonic()
            window_wait = 0.
            feature_reader = sidecar if net.per_peak_noise else None
            for within, (idx, bucket, buf, peak) in enumerate(replay(epoch, feature_reader, order, workers)):
                window_wait += time.monotonic() - before_next
                if idx != order[within]:
                    raise ValueError("physical replay moved a sealed training step")
                runner = calls[bucket]
                flags.append(runner.graph is not None)
                if runner.calls == 0:
                    print(f"compile shape {bucket} at update {step}", flush=True)
                cosine = .1 + .9 * (1 + math.cos(math.pi * step / max_updates)) / 2
                lr.fill_(LR * min(1., (step + 1) / 120) * cosine)
                begin, end = events[len(flags) - 1]
                begin.record()
                runner.load_and_step(buf, peak)
                end.record()
                if runner.calls == runner.warmup and all(call.graph is None for call in calls):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                expected += int(epoch.step_scan_count[idx])
                step += 1
                before_next = time.monotonic()
                if len(flags) < WINDOW and within + 1 < len(order):
                    continue
                stats = sum((runner.totals for runner in calls[1:]), calls[0].totals).tolist()
                nll, n, explained, edges, hits, bad, gate, peaks = stats
                if not math.isfinite(nll) or not math.isfinite(explained) or edges or hits or bad or n != expected:
                    raise RuntimeError(f"likelihood, geometry or coverage failed at update {step}: {stats}, expected {expected}")
                count += int(n)
                times = [a.elapsed_time(b) for (a, b), reused in zip(events, flags, strict=False) if reused]
                warm.extend(times)
                wall = time.monotonic() - window_start
                msg = {
                    "step": step, "epoch": e + 1, "spectra": int(n), "nll": nll / n,
                    "explained": explained / n, "mean_noise": gate / peaks,
                    "wall_s": wall, "loader_wait_s": window_wait,
                    "cuda_p50_ms": float(np.median(times)) if times else None,
                    "device_interval_share": sum(times) / 1000 / wall,
                    "warm_updates": len(times), "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
                waits.append(msg["loader_wait_s"])
                for runner in calls:
                    runner.totals.zero_()
                expected, flags, window_wait = 0, [], 0.
                window_start = before_next = time.monotonic()
            if count != int(epoch.step_scan_count[order].sum()) or (not profile and count != scans):
                raise ValueError("epoch did not execute the sealed positive inventory")
            updated = verify_update_counts(opt, ema, params, step)
            draws.append(count)

        if not warm or not all(call.graph is not None for call in calls):
            raise RuntimeError("both training shapes must execute a captured update")
        final = {
            "format": FORMAT, "step": step, "guard": config["guard"], "epoch_tape": epoch.receipt,
            "epoch_draws": draws, "distinct_scans": scans if not profile else draws[0],
            "schedule": receipt.file_digest(out / "schedule.npy"), "wall_s": time.monotonic() - start,
            "cuda_p50_ms": float(np.median(warm)), "cuda_p90_ms": float(np.quantile(warm, .9)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "loader_wait_s": sum(waits), "profile": profile,
            "updates": updated,
        }
        if not profile:
            if step != max_updates or draws != [scans] * epochs:
                raise RuntimeError("incomplete physical training schedule")
            with ema.applied():
                save_atomic({"config": config, "step": step, "weights": to_cpu(net.state_dict())}, out / "ema_fixed.pt")
            final["checkpoint"] = receipt.file_digest(out / "ema_fixed.pt")
    final["usage"] = scope.report()
    receipt.write(out / "result.json", final)
    print(json.dumps(final), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--epoch", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--admission", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--parent", type=Path)
    p.add_argument("--noise-gate", choices=("peak", "molecule"), default="peak")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.parent is None and args.noise_gate != "peak":
        p.error("a new noise gate requires the guarded continuation parent")
    if args.check:
        epoch, count, scans, sidecar = check_admission(args.audit, args.epoch, args.features, args.admission)
        if args.parent is not None:
            continuation(args.parent, args.audit, epoch, args.admission, sidecar)
        print(json.dumps({"epoch": epoch.receipt, "batches": count, "scans": scans}))
    elif args.out is None:
        p.error("--out is required for GPU execution")
    else:
        run(args.audit, args.epoch, args.features, args.out, args.workers, args.profile, args.admission,
            parent=args.parent, noise_gate=args.noise_gate)


if __name__ == "__main__":
    main()
