"""Train zero-exposure Forward-v5-Physics on the sealed V4 positive epoch."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage

DEFAULT_REBIND = Path("/home/marvin/Documents/repositories/casmi/data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
if DEFAULT_REBIND.is_file() and "CASMI_FILE_IDENTITY_REBIND" not in os.environ:
    _boot_p = Path("/proc/sys/kernel/random/boot_id")
    if _boot_p.is_file():
        _rebind_boot = json.loads(DEFAULT_REBIND.read_text()).get("boot_id")
        if _rebind_boot == _boot_p.read_text().strip():
            os.environ["CASMI_FILE_IDENTITY_REBIND"] = str(DEFAULT_REBIND)

# Pin `casmi.forward.data` to the exact signed native14 peak law used by the fit & holdout sidecars
# (identical to `data/tmp/forward_data_scaling_20261128/stock75.py`).
_SIGNED_DATA = Path("/home/marvin/Documents/repositories/casmi/data/tmp/forward_data_scaling_20261128/forward_data_46d61740.py")
_SIGNED_DATA_DIGEST = {"bytes": 31020, "sha256": "bf6ef382a044f0cdab425aef267301ac7348ee15b1d6f6471b1982104e18d91a"}
if _SIGNED_DATA.is_file() and "casmi.forward.data" not in sys.modules:
    if receipt.file_digest(_SIGNED_DATA) != _SIGNED_DATA_DIGEST:
        raise ValueError("signed native14 peak law digest mismatch")
    _spec = spec_from_file_location("casmi.forward.data", _SIGNED_DATA)
    assert _spec is not None and _spec.loader is not None
    _mod = module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)

from casmi.checkpoint import save_atomic, to_cpu  # noqa: E402
from casmi.cuda_graph import (  # noqa: E402
    GraphedStep,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.data.domains import DOMAINS  # noqa: E402
from casmi.forward.data import N_PEAK_FEATURES  # noqa: E402
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config, RaggedForwardV5  # noqa: E402
from casmi.forward.train import hidden_matrices  # noqa: E402
from casmi.training import EMA, device_lrs, ema_decay, lr_at, make_optimizers, set_lr_scale  # noqa: E402
from scripts.forward_v3.train import (  # noqa: E402
    CE_MISSING,
    SEED,
    WINDOW,
    check_admission,
    order_for,
)
from scripts.fwd_cascade.train import DEFAULT_EPOCHS, WARMUP_EPOCHS, OptCfg, verify_optimizers  # noqa: E402

FORMAT = "casmi-forward-v5-physics-v1"
DEFAULT_DOMAIN_WEIGHTS = {"timstof": 0.55, "orbitrap": 1.25, "qtof": 2.00, "itft": 1.50}


def ce_drop_mask_rate(scan_ids, epoch_id: int, rate: float = CE_MISSING) -> np.ndarray:
    """Deterministic per-scan CE dropout mask keyed by physical scan and pass, supporting arbitrary drop rate."""
    r = float(rate)
    if r <= 0.0:
        return np.zeros(len(scan_ids), dtype=bool)
    if r >= 1.0:
        return np.ones(len(scan_ids), dtype=bool)
    bits = np.asarray(scan_ids, dtype=np.uint64) + np.uint64((epoch_id + 1) * 0x9E3779B97F4A7C15 % (1 << 64))
    bits = (bits ^ (bits >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    bits = (bits ^ (bits >> 27)) * np.uint64(0x94D049BB133111EB)
    return (bits ^ (bits >> 31)) < np.uint64(int(r * (1 << 64)))


def replay_v5(epoch, sidecar, order, workers, *, scan_weights=None, epoch_id=0, ce_missing: float = CE_MISSING):
    """Decompress signed epoch batches once and attach acquisition sidecar + configurable CE dropout rate."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from casmi.compile_cache import grant

    nphys = np.r_[0, np.cumsum(epoch.step_scan_count)]
    tape = epoch.steps

    def load(idx):
        bucket = int(tape.bucket[idx])
        shape = epoch.shapes[bucket]
        buf = tape.load(idx, int(tape.nbytes[idx]))
        if sidecar is None and scan_weights is None:
            return idx, bucket, buf.pin_memory(), None, None
        view = shape.views(buf)
        ids = epoch.roster[nphys[idx] : nphys[idx + 1], 1]
        scans, owners = np.unique(ids, return_inverse=True)
        if not np.array_equal(view["i_spec"][: len(ids)].numpy(), owners):
            raise ValueError("peak features do not bind the signed distinct scan ordering")
        peak, fixed = None, None
        if sidecar is not None:
            peak = torch.zeros((shape.upeaks, N_PEAK_FEATURES), dtype=torch.float32, pin_memory=True)
            sidecar.copy(peak.numpy(), scans, view["s_peaks"][: len(scans)].numpy())
        if scan_weights is not None:
            fixed = torch.zeros(shape.spectra + shape.uspectra, dtype=torch.float32, pin_memory=True)
            host = fixed.numpy()
            host[: len(ids)] = scan_weights[nphys[idx] : nphys[idx + 1]]
            host[shape.spectra : shape.spectra + len(scans)] = ce_drop_mask_rate(scans, epoch_id, rate=ce_missing)
        return idx, bucket, buf.pin_memory(), peak, fixed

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


class PhysicsV5Update(GraphedStep):
    """Graphed training step for ForwardPhysicsV5 (NorMuon + AdamW + EMA + bilateral censored loss)."""

    def __init__(self, model: ForwardPhysicsV5, kernel, opts, ema, batch, shape, average, pool, *, weighted: bool = True):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.opts, self.ema = model, kernel, opts, ema
        self.average = average
        self.weighted = weighted
        self.params = ema.params
        self.peak = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device)
        self.observations = torch.empty(shape.spectra + shape.uspectra, device=batch.buf.device)
        fit_weight, ce_drop = self.observations.split((shape.spectra, shape.uspectra))
        self.inputs = batch.views | {"p_feat": self.peak, "ce_drop": ce_drop}
        if weighted:
            self.inputs = self.inputs | {"fit_weight": fit_weight}
        # [obs_nll, bilat_loss, valid_n, explained, smooth_log_m, unmatched, edge_ov, hit_ov, bad_norm, gate_sum, peaks, ce_aux]
        self.totals = torch.zeros(12, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        valid = self.inputs["n"][1]
        loss = -out["weighted_bilateral"] if self.weighted else -out["bilateral_ll"].sum()
        if self.model.cfg.ce_aux_weight > 0.0:
            loss = loss + self.model.cfg.ce_aux_weight * out["weighted_ce_aux"]
        (loss / self.average).backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
            for opt in self.opts:
                opt.step()
            self.ema.update()
            gate_count = self.inputs["s_peaks"].sum()
            on = torch.arange(len(out["noise_gate"]), device=loss.device) < gate_count
            gate = torch.where(on, out["noise_gate"].sigmoid(), 0.0).sum()
            self.totals.add_(
                torch.stack(
                    (
                        -out["spec_ll"].sum().detach(),
                        -out["bilateral_ll"].sum().detach(),
                        valid,
                        out["explained"].sum(),
                        out["smooth_log_m"].sum(),
                        out["unmatched_mass"].sum(),
                        out["edge_overflow"],
                        out["hit_overflow"],
                        (~torch.isfinite(norm)).float(),
                        gate,
                        on.sum(),
                        out["ce_aux_loss"].sum().detach(),
                    )
                ).double()
            )

    def load_and_step(self, buf, peak, observations):
        self.peak.copy_(peak, non_blocking=True)
        self.observations.copy_(observations, non_blocking=True)
        self(buf)


def build_domain_scan_weights(
    roster: np.ndarray,
    data_root: Path,
    domain_mults: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Deterministic NP-balanced per-scan weights (mean-normalized to 1.0) keyed strictly by physical scan_id."""
    n = len(roster)
    mults = DEFAULT_DOMAIN_WEIGHTS if domain_mults is None else domain_mults
    if all(abs(v - 1.0) < 1e-9 for v in mults.values()):
        return np.ones(n, dtype=np.float32), {"weights": dict(mults), "weighted": False}
    scan_ids = roster[:, 1].astype(np.int64)
    meta = pl.read_parquet(data_root / "corpus/spectra_store/meta.parquet", columns=["domain"])
    doms = meta["domain"].to_numpy()[scan_ids]
    w = np.ones(n, dtype=np.float64)
    for dom, mult in mults.items():
        if dom not in DOMAINS:
            raise ValueError(f"unknown domain {dom!r} in scan weights; expected one of {DOMAINS}")
        if mult <= 0.0:
            raise ValueError(f"domain weight for {dom!r} must be positive, got {mult}")
        w = np.where(doms == dom, mult, w)
    w /= w.mean()
    shares = {}
    for dom in ("timstof", "orbitrap", "qtof", "itft"):
        m = doms == dom
        if m.any():
            shares[dom] = {
                "count": int(m.sum()),
                "raw_share": float(m.mean()),
                "effective_share": float(w[m].sum() / w.sum()),
                "mean_weight": float(w[m].mean()),
            }
    return w.astype(np.float32), {
        "weights": dict(mults),
        "weighted": True,
        "domains": shares,
        "min_w": float(w.min()),
        "max_w": float(w.max()),
    }


def observation_summary(net: ForwardPhysicsV5) -> dict:
    """Serialize learned low-DOF instrument observation parameters for the 4 active HR domains."""
    obs = net.obs
    with torch.no_grad():
        scale = torch.nn.functional.softplus(obs.ce_scale_raw).cpu().tolist()
        gamma = (1.2 * torch.sigmoid(obs.ce_gamma_raw)).cpu().tolist()
        shift_div = 20.0 / obs.ce_param_temp
        ce0_div = 30.0 / obs.ce_param_temp
        shift = (20.0 * torch.tanh(obs.ce_shift_raw / shift_div)).cpu().tolist()
        ce0 = (30.0 + 30.0 * torch.tanh(obs.ce_default_raw / ce0_div)).cpu().tolist()
        trans = obs.trans_w.cpu().tolist()
        flr = (1.5 * torch.tanh(obs.floor_shift / 1.5)).cpu().tolist()
        sdet = torch.exp(obs.log_detect_slope.clamp(-1.5, 1.5)).cpu().tolist()
        off = obs.offset_ppm.cpu().tolist()
        sppm = torch.exp(obs.log_sigma_ppm).cpu().tolist()
        sabs = torch.exp(obs.log_sigma_abs).cpu().tolist()
        quad_ce = quad_pi = step_w = None
        if obs.no_ce_quadrature:
            qc, qlp = obs.quadrature_nodes()
            quad_ce = qc.cpu().tolist()
            quad_pi = torch.exp(qlp).cpu().tolist()
        if obs.learned_stepped_weights and obs.step_pi_w is not None:
            step_w = obs.step_pi_w.cpu().tolist()
    out = {}
    for i in range(4):
        d = {
            "ce_scale": round(scale[i], 4),
            "ce_gamma": round(gamma[i], 4),
            "ce_shift": round(shift[i], 3),
            "ce_default": round(ce0[i], 2),
            "trans_w": [round(x, 4) for x in trans[i]],
            "floor_shift": round(flr[i], 4),
            "sigma_det": round(sdet[i], 4),
            "offset_ppm": [round(off[i][0], 3), round(off[i][1], 3)],
            "sigma_ppm": round(sppm[i], 3),
            "sigma_abs": round(sabs[i], 6),
        }
        if quad_ce is not None and quad_pi is not None:
            d["ce_quad"] = [round(x, 2) for x in quad_ce[i]]
            d["quad_pi"] = [round(x, 4) for x in quad_pi[i]]
        if step_w is not None:
            d["step_pi_w"] = [round(x, 4) for x in step_w[i]]
        out[DOMAINS[i]] = d
    return out


def save_resume_state(
    path: Path,
    *,
    config: dict,
    net: ForwardPhysicsV5,
    opts: list[torch.optim.Optimizer],
    ema: EMA,
    step: int,
    next_epoch: int,
    draws: list[int],
    warm: list[float],
    waits: list[float],
    wall_s: float,
) -> None:
    """Persist exact training state (model, NorMuon+AdamW moments, EMA, schedule counters) for multi-tranche fits."""
    save_atomic(
        to_cpu(
            {
                "format": FORMAT,
                "config": config,
                "step": step,
                "next_epoch": next_epoch,
                "draws": list(draws),
                "warm": list(warm),
                "waits": list(waits),
                "wall_s": float(wall_s),
                "weights": net.state_dict(),
                "ema": ema.state_dict(),
                "opts": [o.state_dict() for o in opts],
            }
        ),
        path,
    )


def load_resume_state(
    path: Path,
    *,
    config: dict,
    net: ForwardPhysicsV5,
    opts: list[torch.optim.Optimizer],
    ema: EMA,
    device: torch.device,
) -> dict:
    """Restore exact training state onto `device`, preserving CUDA-capturable optimizer states and device LRs."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT or ckpt.get("config") != config:
        raise ValueError("resume checkpoint config does not match current sealed run")
    net.load_state_dict(ckpt["weights"])
    ema.load_state_dict({"avg": [t.to(device) for t in ckpt["ema"]["avg"]], "n": ckpt["ema"]["n"]})
    if len(opts) != len(ckpt["opts"]):
        raise ValueError(f"optimizer count mismatch: {len(opts)} vs {len(ckpt['opts'])}")
    for opt, sd in zip(opts, ckpt["opts"], strict=True):
        opt.load_state_dict(sd)
        for p, state in opt.state.items():
            for k, v in state.items():
                if isinstance(v, torch.Tensor) and v.device != p.device:
                    state[k] = v.to(p.device)
    device_lrs(opts)
    return ckpt


def run(
    audit: Path,
    epoch_path: Path,
    features: Path,
    admission: Path,
    out: Path,
    workers: int,
    *,
    epochs: int = DEFAULT_EPOCHS,
    stop_epoch: int | None = None,
    resume: Path | None = None,
    d_pair: int = 128,
    frag_layers: int = 2,
    frag_heads: int = 4,
    frag_cascade_dag: bool | str = "hybrid",
    checkpoint_cascade: bool = False,
    n_energies: int = 3,
    grass_tau: float = 0.01,
    censored_floor: bool = True,
    absence_weight: float = 0.5,
    energy_before_hidden: bool = False,
    ce_noise_summary: bool = False,
    ce_param_temp: float = 1.0,
    no_ce_quadrature: bool = False,
    learned_stepped_weights: bool = False,
    denoise_mode: str = "raw",
    use_latent_ce: bool = False,
    ce_aux_weight: float = 0.0,
    ce_missing: float = CE_MISSING,
    domain_mults: dict[str, float] | None = None,
    data_root: Path = Path("data"),
    profile: bool = False,
    profile_steps: int = 64,
    init_seed: int = SEED,
) -> dict:
    epoch, per_epoch, scans, sidecar = check_admission(audit, epoch_path, features, admission)
    end_epoch = epochs if stop_epoch is None else stop_epoch
    if not (1 <= end_epoch <= epochs):
        raise ValueError(f"stop_epoch must be in 1..{epochs}, got {end_epoch}")
    if profile and resume is not None:
        raise ValueError("cannot combine --profile and --resume")

    cfg = PhysicsV5Config(
        n_adducts=len(epoch.adducts),
        library=False,
        noise_gate="peak",
        d_pair=d_pair,
        frag_layers=frag_layers,
        frag_heads=frag_heads,
        frag_cascade=True,
        frag_cascade_dag=frag_cascade_dag,
        n_energies=n_energies,
        grass_tau=grass_tau,
        censored_floor=censored_floor,
        absence_weight=absence_weight,
        checkpoint_energies=True,
        checkpoint_cascade=checkpoint_cascade,
        energy_before_hidden=energy_before_hidden,
        ce_noise_summary=ce_noise_summary,
        ce_param_temp=ce_param_temp,
        no_ce_quadrature=no_ce_quadrature,
        learned_stepped_weights=learned_stepped_weights,
        denoise_mode=denoise_mode,
        use_latent_ce=use_latent_ce,
        ce_aux_weight=ce_aux_weight,
    )
    opt_cfg = OptCfg()
    max_updates = epochs * per_epoch
    warmup = max(1, round(WARMUP_EPOCHS * per_epoch))
    decay = ema_decay(opt_cfg, per_epoch)
    scan_weights, weight_info = build_domain_scan_weights(epoch.roster, data_root, domain_mults=domain_mults)
    weighted = bool(weight_info["weighted"])

    config = {
        "format": FORMAT,
        "model": asdict(cfg),
        "optimizer": asdict(opt_cfg),
        "adducts": list(epoch.adducts),
        "scan_weighting": weight_info,
        "guard": receipt.file_digest(audit),
        "endpoint_admission": receipt.file_digest(admission),
        "epoch_tape": epoch.receipt,
        "fit_scans": scans,
        "steps_per_epoch": per_epoch,
        "epochs": epochs,
        "fixed_steps": max_updates,
        "warmup_steps": warmup,
        "ema_decay": decay,
        "seed": init_seed,
        "ce_missing": float(ce_missing),
        "peak_features": "native14",
        "fit_peak_features": sidecar.digest,
    }

    if resume is None:
        out.mkdir(parents=True, exist_ok=False)
        receipt.write(out / "config.json", config)
        seed_offset = int(init_seed) - int(SEED)
        schedule = np.stack([order_for(epoch, e, offset=seed_offset) for e in range(epochs)])
    else:
        if not out.is_dir():
            raise ValueError(f"--resume requires existing output dir {out}")
        saved_cfg = json.loads((out / "config.json").read_text())
        if saved_cfg != config:
            raise ValueError("existing config.json does not match current sealed run")
        schedule = np.load(out / "schedule.npy", allow_pickle=False)

    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(init_seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")

    net = ForwardPhysicsV5(cfg).to(device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(net) if p.requires_grad]
    opts = make_optimizers(net, hidden, opt_cfg, stacked=False)
    ema = EMA(params, decay=decay, fused=True)

    step, start_epoch, warm, draws, waits, prior_wall_s = 0, 0, [], [], [], 0.0
    if resume is not None:
        ckpt = load_resume_state(resume, config=config, net=net, opts=opts, ema=ema, device=device)
        step = int(ckpt["step"])
        start_epoch = int(ckpt["next_epoch"])
        draws = list(ckpt["draws"])
        warm = list(ckpt["warm"])
        waits = list(ckpt["waits"])
        prior_wall_s = float(ckpt["wall_s"])
        if start_epoch >= end_epoch:
            raise ValueError(f"resume checkpoint already at epoch {start_epoch} >= stop_epoch {end_epoch}")
        if step != start_epoch * per_epoch or draws != [scans] * start_epoch:
            raise ValueError("resume checkpoint step/draw counts inconsistent with start_epoch")
        # Prime both shapes at the start of the resuming epoch so CUDA graph capture sees both buckets cleanly.
        schedule[start_epoch] = order_for(epoch, start_epoch, offset=int(init_seed) - int(SEED), prime_shapes=True)

    first = torch.cuda.graph_pool_handle()
    calls = []
    for base in epoch.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES)
        static = StaticBatch(base, device)
        kernel = RaggedForwardV5(net, shape, epoch.hits, ce_missing=ce_missing)
        calls.append(
            PhysicsV5Update(
                net,
                compile_static(kernel, variants=len(epoch.shapes), fullgraph=True),
                opts,
                ema,
                static,
                shape,
                scans / per_epoch,
                lambda: first,
                weighted=weighted,
            )
        )

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    if profile:
        work = [(0, schedule[0, :profile_steps])]
        np.save(out / "schedule.npy", np.asarray([schedule[0, :profile_steps]]), allow_pickle=False)
    else:
        work = [(e, schedule[e]) for e in range(start_epoch, end_epoch)]
        np.save(out / "schedule.npy", np.asarray(schedule), allow_pickle=False)

    start = time.monotonic()
    log_mode = "a" if resume is not None else "w"
    with usage.Scope() as scope, (out / "steps.jsonl").open(log_mode) as log:
        for e, order in work:
            count, expected, flags = 0, 0, []
            window_start = before_next = time.monotonic()
            window_wait = 0.0
            for within, (idx, bucket, buf, peak, observations) in enumerate(
                replay_v5(epoch, sidecar, order, workers, scan_weights=scan_weights, epoch_id=e, ce_missing=ce_missing),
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
                begin, end = events[len(flags) - 1]
                begin.record()
                runner.load_and_step(buf, peak, observations)
                end.record()
                if runner.calls == runner.warmup and all(c.graph is None for c in calls):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                expected += int(epoch.step_scan_count[idx])
                step += 1
                before_next = time.monotonic()
                if len(flags) < WINDOW and within + 1 < len(order):
                    continue
                stats = sum((c.totals for c in calls[1:]), calls[0].totals).tolist()
                nll_obs, bilat, n, explained, slogm, unm, edges, hits, bad, gate, peaks, ce_aux = stats
                if (
                    not math.isfinite(nll_obs)
                    or not math.isfinite(bilat)
                    or not math.isfinite(explained)
                    or not math.isfinite(ce_aux)
                    or edges
                    or hits
                    or bad
                    or n != expected
                ):
                    raise RuntimeError(f"likelihood/geometry failed at step {step}: {stats}, expected {expected}")
                count += int(n)
                times = [a.elapsed_time(b) for (a, b), reused in zip(events, flags, strict=False) if reused]
                warm.extend(times)
                wall = time.monotonic() - window_start
                msg = {
                    "step": step,
                    "epoch": e + 1,
                    "spectra": int(n),
                    "nll_obs": nll_obs / n,
                    "bilateral_loss": bilat / n,
                    "ce_aux": ce_aux / n,
                    "smooth_log_m": slogm / n,
                    "unmatched_mass": unm / n,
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
        total_wall_s = prior_wall_s + (time.monotonic() - start)
        obs_snap = observation_summary(net)
        if not profile and end_epoch < epochs:
            resume_out = out / f"resume_ep{end_epoch}.pt"
            save_resume_state(
                resume_out,
                config=config,
                net=net,
                opts=opts,
                ema=ema,
                step=step,
                next_epoch=end_epoch,
                draws=draws,
                warm=warm,
                waits=waits,
                wall_s=total_wall_s,
            )
            if (
                resume is not None
                and resume.resolve() != resume_out.resolve()
                and resume.parent.resolve() == out.resolve()
                and resume.is_file()
            ):
                resume.unlink()
            tranche_report = {
                "format": FORMAT,
                "status": "tranche_complete",
                "step": step,
                "next_epoch": end_epoch,
                "epochs": epochs,
                "wall_s": total_wall_s,
                "cuda_p50_ms": float(np.median(warm)),
                "cuda_p90_ms": float(np.quantile(warm, 0.9)),
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "resume_checkpoint": str(resume_out),
                "observation_head": obs_snap,
            }
            print(json.dumps(tranche_report), flush=True)
            return tranche_report

        final = {
            "format": FORMAT,
            "step": step,
            "guard": config["guard"],
            "epoch_tape": epoch.receipt,
            "epoch_draws": draws,
            "distinct_scans": scans if not profile else draws[0],
            "schedule": receipt.file_digest(out / "schedule.npy"),
            "wall_s": total_wall_s,
            "cuda_p50_ms": float(np.median(warm)),
            "cuda_p90_ms": float(np.quantile(warm, 0.9)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "loader_wait_s": sum(waits),
            "profile": profile,
            "updates": updated,
            "n_params": sum(p.numel() for p in params),
            "observation_head": obs_snap,
        }
        if not profile:
            if step != max_updates or draws != [scans] * epochs:
                raise RuntimeError("incomplete physical training schedule")
            with ema.applied():
                final["ema_observation_head"] = observation_summary(net)
                save_atomic({"config": config, "step": step, "weights": to_cpu(net.state_dict())}, out / "ema_fixed.pt")
                best_link = out / "ema_best.pt"
                if best_link.exists() or best_link.is_symlink():
                    best_link.unlink()
                os.link(out / "ema_fixed.pt", best_link)
            final["checkpoint"] = receipt.file_digest(out / "ema_fixed.pt")
            if resume is not None and resume.parent.resolve() == out.resolve() and resume.is_file():
                resume.unlink()
    final["usage"] = scope.report()
    receipt.write(out / "result.json", final)
    print(json.dumps(final), flush=True)
    return final


def checked_v5_endpoint(run_dir: Path, audit: Path) -> tuple[dict, dict]:
    """Verify a completed Forward-v5-Physics endpoint bound to the exact V4 zero-exposure audit."""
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
        raise ValueError("Forward-v5-Physics checkpoint lacks complete sealed receipt")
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
        raise ValueError("Forward-v5-Physics endpoint failed zero-exposure coverage check")
    c = PhysicsV5Config(**config["model"])
    if c.library or c.noise_gate != "peak" or c.n_adducts != len(config["adducts"]):
        raise ValueError("Forward-v5-Physics model violates candidate-blind peak-gate or library=False contract")
    return saved, finish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=Path("data/tmp/path_ion_full_20261126/audit.json"))
    p.add_argument("--epoch", type=Path, default=Path("data/tmp/path_ion_full_20261126/epoch"))
    p.add_argument("--features", type=Path, default=Path("data/tmp/forward_v3_20261126/fit-peak-features"))
    p.add_argument("--admission", type=Path, default=Path("data/tmp/forward_v3_20261126/admission/receipt.json"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--stop-epoch", type=int, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--d-pair", type=int, default=128)
    p.add_argument("--frag-layers", type=int, default=2)
    p.add_argument("--frag-heads", type=int, default=4)
    p.add_argument("--cascade-dag", choices=("hybrid", "exact", "none"), default="hybrid")
    p.add_argument("--checkpoint-cascade", action="store_true")
    p.add_argument("--n-energies", type=int, default=3)
    p.add_argument("--grass-tau", type=float, default=0.01)
    p.add_argument("--no-censored-floor", action="store_true")
    p.add_argument("--absence-weight", type=float, default=0.5)
    p.add_argument("--energy-before-hidden", action="store_true")
    p.add_argument("--ce-noise-summary", action="store_true")
    p.add_argument("--ce-param-temp", type=float, default=1.0)
    p.add_argument("--no-ce-quadrature", action="store_true")
    p.add_argument("--learned-stepped-weights", action="store_true")
    p.add_argument("--denoise-mode", type=str, default="raw")
    p.add_argument("--use-latent-ce", action="store_true")
    p.add_argument("--ce-aux-weight", type=float, default=0.0)
    p.add_argument("--ce-missing", type=float, default=CE_MISSING)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--domain-weights", type=str, default=None, help="comma-sep dom=w, e.g. timstof=0.8,orbitrap=1.15,qtof=1.4,itft=1.25")
    p.add_argument("--unweighted", action="store_true")
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, default=SEED, help="Random seed for weight init and epoch schedule permutation")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-steps", type=int, default=64)
    args = p.parse_args()
    dag: bool | str = "hybrid" if args.cascade_dag == "hybrid" else (args.cascade_dag == "exact")
    if args.unweighted:
        dom_w = {"timstof": 1.0, "orbitrap": 1.0, "qtof": 1.0, "itft": 1.0}
    elif args.domain_weights:
        dom_w = {k.strip(): float(v) for k, v in (item.split("=", 1) for item in args.domain_weights.split(","))}
    else:
        dom_w = None
    run(
        args.audit,
        args.epoch,
        args.features,
        args.admission,
        args.out,
        args.workers,
        epochs=args.epochs,
        stop_epoch=args.stop_epoch,
        resume=args.resume,
        d_pair=args.d_pair,
        frag_layers=args.frag_layers,
        frag_heads=args.frag_heads,
        frag_cascade_dag=dag,
        checkpoint_cascade=args.checkpoint_cascade,
        n_energies=args.n_energies,
        grass_tau=args.grass_tau,
        censored_floor=not args.no_censored_floor,
        absence_weight=args.absence_weight,
        energy_before_hidden=args.energy_before_hidden,
        ce_noise_summary=args.ce_noise_summary,
        ce_param_temp=args.ce_param_temp,
        no_ce_quadrature=args.no_ce_quadrature,
        learned_stepped_weights=args.learned_stepped_weights,
        denoise_mode=args.denoise_mode,
        use_latent_ce=args.use_latent_ce,
        ce_aux_weight=args.ce_aux_weight,
        ce_missing=args.ce_missing,
        domain_mults=dom_w,
        data_root=args.data,
        profile=args.profile,
        profile_steps=args.profile_steps,
        init_seed=args.seed,
    )


if __name__ == "__main__":
    main()
