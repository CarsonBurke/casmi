"""Train zero-exposure Forward-v4-cascade (BF16 inter-fragment cascade + NorMuon/AdamW)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.train import hidden_matrices
from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale
from scripts.forward_v3.train import (
    CE_MISSING,
    SEED,
    WINDOW,
    AugmentedForward,
    check_admission,
    order_for,
    replay,
)

FORMAT = "casmi-forward-v4-cascade-v1"
DEFAULT_EPOCHS = 12
LR = 4e-4
MUON_LR = 5e-3
WEIGHT_DECAY = 0.05
MUON_WD = 0.05
MIN_LR_FRAC = 0.05
WARMUP_EPOCHS = 1.0
EMA_EPOCHS = 0.5


@dataclass
class OptCfg:
    optimizer: str = "normuon"
    lr: float = LR
    muon_lr: float = MUON_LR
    weight_decay: float = WEIGHT_DECAY
    muon_wd: float = MUON_WD
    min_lr_frac: float = MIN_LR_FRAC
    ema_epochs: float = EMA_EPOCHS
    schedule: str = "cosine"


class CascadeUpdate(GraphedStep):
    """Graphed training step supporting multi-optimizer (NorMuon + AdamW) + EMA + PeakNoise."""

    def __init__(self, model, kernel, opts, ema, batch, shape, average, pool):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.opts, self.ema = model, kernel, opts, ema
        self.average = average
        self.params = ema.params
        self.peak = None
        self.inputs = batch.views
        if model.per_peak_noise:
            self.peak = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device)
            self.inputs = batch.views | {"p_feat": self.peak}
        self.ce_drop = torch.empty(shape.uspectra, device=batch.buf.device)
        self.inputs = self.inputs | {"ce_drop": self.ce_drop}
        self.totals = torch.zeros(8, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        valid = self.inputs["n"][1]
        loss = -out["spec_ll"].sum()
        (loss / self.average).backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
            for opt in self.opts:
                opt.step()
            self.ema.update()
            gate_count = self.inputs["s_peaks"].sum() if self.model.per_peak_noise else valid
            on = torch.arange(len(out["noise_gate"]), device=loss.device) < gate_count
            gate = torch.where(on, out["noise_gate"].sigmoid(), 0.0).sum()
            self.totals.add_(torch.stack((
                loss.detach(), valid, out["explained"].sum(), out["edge_overflow"], out["hit_overflow"],
                (~torch.isfinite(norm)).float(), gate, on.sum(),
            )).double())

    def load_and_step(self, buf, peak, ce_drop):
        if self.peak is not None:
            self.peak.copy_(peak, non_blocking=True)
        self.ce_drop.copy_(ce_drop, non_blocking=True)
        self(buf)


def verify_optimizers(opts, ema, step: int) -> dict[str, int]:
    """Verify every AdamW counter, Muon momentum buffer, and EMA counter reached `step`."""
    adam_steps = []
    muon_params = 0
    for opt in opts:
        if isinstance(opt, torch.optim.AdamW):
            for group in opt.param_groups:
                for p in group["params"]:
                    st = opt.state.get(p, {}).get("step")
                    if st is None:
                        raise RuntimeError("AdamW missing update counter for a trained parameter")
                    adam_steps.append(int(st.item()))
        else:
            for group in opt.param_groups:
                muon_params += len(group["params"])
            stepped = sum(len(members) for members in getattr(opt, "_stacks", {}).values())
            if not opt.state or stepped != muon_params:
                raise RuntimeError(f"NorMuon stepped {stepped} of {muon_params} hidden matrices at step {step}")
    ema_step = int(ema.n.item())
    if ema_step != step or not adam_steps or any(s != step for s in adam_steps):
        raise RuntimeError(f"update count mismatch at step {step}: EMA={ema_step}, AdamW={set(adam_steps)}")
    return {"adamw_step": step, "adamw_params": len(adam_steps), "muon_params": muon_params, "ema": ema_step}


def fit_config(adducts: tuple[str, ...], *, frag_layers: int = 2, frag_cascade: bool = True) -> ForwardConfig:
    return ForwardConfig(
        n_adducts=len(adducts),
        library=False,
        noise_gate="peak",
        frag_layers=frag_layers,
        frag_heads=4,
        frag_cascade=frag_cascade if frag_layers > 0 else False,
    )


def run(
    audit: Path,
    epoch_path: Path,
    features: Path,
    admission: Path,
    out: Path,
    workers: int,
    *,
    epochs: int = DEFAULT_EPOCHS,
    frag_layers: int = 2,
    frag_cascade: bool = True,
    profile: bool = False,
    profile_steps: int = 64,
) -> dict:
    epoch, per_epoch, scans, sidecar = check_admission(audit, epoch_path, features, admission)
    cfg = fit_config(epoch.adducts, frag_layers=frag_layers, frag_cascade=frag_cascade)
    opt_cfg = OptCfg()
    max_updates = epochs * per_epoch
    warmup = max(1, round(WARMUP_EPOCHS * per_epoch))
    decay = ema_decay(opt_cfg, per_epoch)
    config = {
        "format": FORMAT,
        "model": asdict(cfg),
        "optimizer": asdict(opt_cfg),
        "adducts": list(epoch.adducts),
        "guard": receipt.file_digest(audit),
        "endpoint_admission": receipt.file_digest(admission),
        "epoch_tape": epoch.receipt,
        "fit_scans": scans,
        "steps_per_epoch": per_epoch,
        "epochs": epochs,
        "fixed_steps": max_updates,
        "warmup_steps": warmup,
        "ema_decay": decay,
        "seed": SEED,
        "ce_missing": CE_MISSING,
        "peak_features": "native14",
        "fit_peak_features": sidecar.digest,
    }
    schedule = np.stack([order_for(epoch, e) for e in range(epochs)])

    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    use_expandable_segments()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")

    net = ForwardModel(cfg).to(device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(net) if p.requires_grad]
    opts = make_optimizers(net, hidden, opt_cfg, stacked=False)
    ema = EMA(params, decay=decay, fused=True)

    first = torch.cuda.graph_pool_handle()
    calls = []
    for base in epoch.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES)
        kernel = AugmentedForward(net, shape, epoch.hits)
        calls.append(CascadeUpdate(
            net,
            compile_static(kernel, variants=len(epoch.shapes), fullgraph=True),
            opts,
            ema,
            StaticBatch(base, device),
            shape,
            scans / per_epoch,
            lambda: first,
        ))

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    work = (schedule[0, :profile_steps],) if profile else schedule
    np.save(out / "schedule.npy", np.asarray(work), allow_pickle=False)
    # Use constant unit weights purely to reuse `replay`'s deterministic per-scan CE drop mask.
    unit_weights = np.ones(scans, dtype=np.float32)

    step, warm, draws, waits = 0, [], [], []
    start = time.monotonic()
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for e, order in enumerate(work):
            count, expected, flags = 0, 0, []
            window_start = before_next = time.monotonic()
            window_wait = 0.0
            for within, (idx, bucket, buf, peak, observations) in enumerate(
                replay(epoch, sidecar, order, workers, scan_weights=unit_weights, epoch_id=e),
            ):
                window_wait += time.monotonic() - before_next
                if idx != order[within]:
                    raise ValueError("physical replay moved a sealed training step")
                runner = calls[bucket]
                flags.append(runner.graph is not None)
                if runner.calls == 0:
                    print(f"compile shape {bucket} at update {step}", flush=True)
                scale = lr_at(step, max_updates, warmup, opt_cfg) / opt_cfg.lr
                set_lr_scale(opts, scale)
                shape_spec = epoch.shapes[bucket].spectra
                ce_drop = observations[shape_spec:]
                begin, end = events[len(flags) - 1]
                begin.record()
                runner.load_and_step(buf, peak, ce_drop)
                end.record()
                if runner.calls == runner.warmup and all(call.graph is None for call in calls):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                expected += int(epoch.step_scan_count[idx])
                step += 1
                before_next = time.monotonic()
                if len(flags) < WINDOW and within + 1 < len(order):
                    continue
                stats = sum((c.totals for c in calls[1:]), calls[0].totals).tolist()
                nll, n, explained, edges, hits, bad, gate, peaks = stats
                if not math.isfinite(nll) or not math.isfinite(explained) or edges or hits or bad or n != expected:
                    raise RuntimeError(f"likelihood/geometry failed at step {step}: {stats}, expected {expected}")
                count += int(n)
                times = [a.elapsed_time(b) for (a, b), reused in zip(events, flags, strict=False) if reused]
                warm.extend(times)
                wall = time.monotonic() - window_start
                msg = {
                    "step": step,
                    "epoch": e + 1,
                    "spectra": int(n),
                    "nll": nll / n,
                    "explained": explained / n,
                    "mean_noise": gate / peaks,
                    "lr_scale": scale,
                    "wall_s": wall,
                    "loader_wait_s": window_wait,
                    "cuda_p50_ms": float(np.median(times)) if times else None,
                    "device_interval_share": sum(times) / 1000 / wall,
                    "warm_updates": len(times),
                    "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
                waits.append(window_wait)
                for c in calls:
                    c.totals.zero_()
                expected, flags, window_wait = 0, [], 0.0
                window_start = before_next = time.monotonic()
            if count != int(epoch.step_scan_count[order].sum()) or (not profile and count != scans):
                raise ValueError("epoch did not execute the sealed positive inventory")
            updated = verify_optimizers(opts, ema, step)
            draws.append(count)

        if not warm or not all(c.graph is not None for c in calls):
            raise RuntimeError("both training shapes must execute a captured update")
        final = {
            "format": FORMAT,
            "step": step,
            "guard": config["guard"],
            "epoch_tape": epoch.receipt,
            "epoch_draws": draws,
            "distinct_scans": scans if not profile else draws[0],
            "schedule": receipt.file_digest(out / "schedule.npy"),
            "wall_s": time.monotonic() - start,
            "cuda_p50_ms": float(np.median(warm)),
            "cuda_p90_ms": float(np.quantile(warm, 0.9)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "loader_wait_s": sum(waits),
            "profile": profile,
            "updates": updated,
            "n_params": sum(p.numel() for p in params),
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
    return final


def checked_endpoint(run_dir: Path, audit: Path) -> tuple[dict, dict]:
    """Verify a completed Forward-v4-cascade endpoint bound to the exact V4 zero-exposure audit."""
    from scripts.path_ion_full.audit import open_audit

    finish = json.loads((run_dir / "result.json").read_text())
    ckpt_path = run_dir / "ema_fixed.pt"
    if (
        finish["format"] != FORMAT
        or finish["profile"]
        or finish["checkpoint"] != receipt.file_digest(ckpt_path)
        or finish["guard"] != receipt.file_digest(audit)
        or finish["schedule"] != receipt.file_digest(run_dir / "schedule.npy")
    ):
        raise ValueError("Forward-v4-cascade checkpoint lacks complete sealed receipt")
    guard = open_audit(audit)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = saved["config"]
    scans = int(guard["fit_binding"]["inventory_scans"])
    steps_per_ep = int(guard["epoch"]["steps"])
    if (
        config["format"] != FORMAT
        or config["guard"] != finish["guard"]
        or config["fit_scans"] != scans
        or finish["distinct_scans"] != scans
        or finish["epoch_draws"] != [scans] * config["epochs"]
        or not (saved["step"] == finish["step"] == config["fixed_steps"] == config["epochs"] * steps_per_ep)
        or not (config["epoch_tape"] == finish["epoch_tape"] == guard["epoch"]["manifest"])
        or finish.get("updates", {}).get("adamw_step") != finish["step"]
        or finish.get("updates", {}).get("ema") != finish["step"]
    ):
        raise ValueError("Forward-v4-cascade endpoint failed zero-exposure coverage check")
    c = ForwardConfig(**config["model"])
    if c.library or c.noise_gate != "peak" or c.n_adducts != len(config["adducts"]):
        raise ValueError("Forward-v4-cascade model violates candidate-blind peak-gate or library=False contract")
    return saved, finish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=Path("data/tmp/path_ion_full_20261126/audit.json"))
    p.add_argument("--epoch", type=Path, default=Path("data/tmp/path_ion_full_20261126/epoch"))
    p.add_argument("--features", type=Path, default=Path("data/tmp/forward_v3_20261126/fit-peak-features"))
    p.add_argument("--admission", type=Path, default=Path("data/tmp/forward_v3_20261126/admission/receipt.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--frag-layers", type=int, default=2)
    p.add_argument("--no-cascade", action="store_true")
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-steps", type=int, default=64)
    args = p.parse_args()
    run(
        args.audit,
        args.epoch,
        args.features,
        args.admission,
        args.out,
        args.workers,
        epochs=args.epochs,
        frag_layers=args.frag_layers,
        frag_cascade=not args.no_cascade,
        profile=args.profile,
        profile_steps=args.profile_steps,
    )


if __name__ == "__main__":
    main()
