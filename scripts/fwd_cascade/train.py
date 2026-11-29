"""Train zero-exposure Forward-v4-cascade (BF16 inter-fragment cascade + NorMuon/AdamW)."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import (
    GraphedStep,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.forward.cascade import ION_MODES, adduct_ion_modes
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, ForwardModel, recorded_model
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

if TYPE_CHECKING:
    from casmi.specworld.training import FitThroughput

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
    """Graphed training step supporting multi-optimizer (NorMuon + AdamW) + EMA + PeakNoise + optional scan weights."""

    def __init__(self, model, kernel, opts, ema, batch, shape, average, pool, *, weighted: bool = False):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.opts, self.ema = model, kernel, opts, ema
        self.average = average
        self.weighted = weighted
        self.params = ema.params
        self.peak = None
        self.inputs = batch.views
        if model.per_peak_noise:
            self.peak = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device)
            self.inputs = batch.views | {"p_feat": self.peak}
        self.observations = torch.empty(shape.spectra + shape.uspectra, device=batch.buf.device)
        fit_weight, ce_drop = self.observations.split((shape.spectra, shape.uspectra))
        if weighted:
            self.inputs = self.inputs | {"fit_weight": fit_weight, "ce_drop": ce_drop}
        else:
            self.inputs = self.inputs | {"ce_drop": ce_drop}
        self.totals = torch.zeros(8, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        valid = self.inputs["n"][1]
        loss = -out["weighted_ll"] if self.weighted else -out["spec_ll"].sum()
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
                -out["spec_ll"].sum().detach(), valid, out["explained"].sum(), out["edge_overflow"],
                out["hit_overflow"], (~torch.isfinite(norm)).float(), gate, on.sum(),
            )).double())

    def load_and_step(self, buf, peak, observations):
        if self.peak is not None:
            self.peak.copy_(peak, non_blocking=True)
        self.observations.copy_(observations, non_blocking=True)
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


def fit_config(
    adducts: tuple[str, ...],
    *,
    frag_layers: int = 2,
    frag_cascade: bool = True,
    frag_cascade_scale: bool = False,
    frag_cascade_asym: bool = False,
    frag_cascade_dag: bool | str = False,
    frag_cascade_modes: int = 0,
) -> ForwardConfig:
    cascade = frag_cascade if frag_layers > 0 else False
    dag: bool | str = frag_cascade_dag if cascade else False
    scale = (frag_cascade_scale if cascade else False) and not dag
    return ForwardConfig(
        n_adducts=len(adducts),
        library=False,
        noise_gate="peak",
        frag_layers=frag_layers,
        frag_heads=4,
        frag_cascade=cascade,
        frag_cascade_scale=scale,
        frag_cascade_asym=frag_cascade_asym if scale else False,
        frag_cascade_dag=dag,
        frag_cascade_modes=frag_cascade_modes if cascade else 0,
    )


def build_scan_weights(
    roster: np.ndarray,
    data_root: Path,
    *,
    heavy_weight: float = 1.0,
    minor_weight: float = 1.0,
    weight_cap: float = 2.5,
) -> tuple[np.ndarray, dict]:
    """Deterministic per-scan calibration weights (mean-normalized to 1.0) keyed strictly by physical scan_id."""
    n = len(roster)
    if heavy_weight <= 0 or minor_weight <= 0 or weight_cap <= 0:
        raise ValueError("heavy_weight, minor_weight, and weight_cap must be strictly positive")
    if heavy_weight == 1.0 and minor_weight == 1.0:
        return np.ones(n, dtype=np.float32), {"heavy_weight": 1.0, "minor_weight": 1.0, "weight_cap": weight_cap}
    scan_ids = roster[:, 1].astype(np.int64)
    meta = pl.read_parquet(data_root / "corpus/spectra_store/meta.parquet", columns=["mol_id", "adduct"])
    mol_ids = meta["mol_id"].to_numpy()[scan_ids]
    adducts = meta["adduct"].to_numpy()[scan_ids]
    structures = pl.read_parquet(data_root / "corpus/structures.parquet", columns=["mol_id", "mass"]).sort("mol_id")
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(structures.height)):
        raise ValueError("structures.parquet must be dense-indexed by mol_id")
    mass = structures["mass"].to_numpy()[mol_ids]
    heavy = mass >= 550.0
    minor = (adducts != "[M+H]+") & (adducts != "[M-H]-")
    w = np.ones(n, dtype=np.float64)
    w *= np.where(heavy, heavy_weight, 1.0)
    w *= np.where(minor, minor_weight, 1.0)
    w = np.minimum(w, weight_cap)
    w /= w.mean()
    info = {
        "heavy_weight": heavy_weight,
        "minor_weight": minor_weight,
        "weight_cap": weight_cap,
        "heavy_raw_share": float(heavy.mean()),
        "heavy_weighted_share": float(w[heavy].sum() / w.sum()),
        "minor_raw_share": float(minor.mean()),
        "minor_weighted_share": float(w[minor].sum() / w.sum()),
        "min_w": float(w.min()),
        "max_w": float(w.max()),
    }
    return w.astype(np.float32), info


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
    frag_cascade_scale: bool = False,
    frag_cascade_asym: bool = False,
    frag_cascade_dag: bool | str = False,
    frag_cascade_modes: int = 0,
    heavy_weight: float = 1.0,
    minor_weight: float = 1.0,
    weight_cap: float = 2.5,
    data_root: Path = Path("data"),
    profile: bool = False,
    profile_steps: int = 64,
    model_factory: type[ForwardModel] = ForwardModel,
    configure_model: Callable[[ForwardConfig], ForwardConfig] | None = None,
    continue_from: Path | None = None,
    zero_rate_profile: bool = False,
    init_seed: int = SEED,
    distillation=None,
    matching_law: Literal["monoisotopic", "isotope"] = "monoisotopic",
    artifact_format: str = FORMAT,
    throughput: FitThroughput | None = None,
    admission_reader=check_admission,
) -> dict:
    epoch, per_epoch, scans, sidecar = admission_reader(audit, epoch_path, features, admission)
    cfg = fit_config(
        epoch.adducts,
        frag_layers=frag_layers,
        frag_cascade=frag_cascade,
        frag_cascade_scale=frag_cascade_scale,
        frag_cascade_asym=frag_cascade_asym,
        frag_cascade_dag=frag_cascade_dag,
        frag_cascade_modes=frag_cascade_modes,
    )
    if configure_model is not None:
        cfg = configure_model(cfg)
    if zero_rate_profile and not profile:
        raise ValueError("zero-rate operation is reserved for throughput profiling")
    opt_cfg = OptCfg()
    max_updates = epochs * per_epoch
    warmup = max(1, round(WARMUP_EPOCHS * per_epoch))
    decay = ema_decay(opt_cfg, per_epoch)
    scan_weights, weight_info = build_scan_weights(
        epoch.roster, data_root, heavy_weight=heavy_weight, minor_weight=minor_weight, weight_cap=weight_cap
    )
    weighted = heavy_weight != 1.0 or minor_weight != 1.0
    config = {
        "format": artifact_format,
        "model": asdict(cfg),
        "optimizer": asdict(opt_cfg),
        "adducts": list(epoch.adducts),
        "adduct_ion_modes": adduct_ion_modes(epoch.adducts) if cfg.frag_cascade_modes else None,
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
        "ce_missing": CE_MISSING,
        "peak_features": "native14",
        "fit_peak_features": sidecar.digest,
    }
    initial_weights = None
    prior_epochs = 0
    prior_updates = 0
    if continue_from is not None:
        parent, parent_result = checked_endpoint(continue_from, audit)
        parent_config = parent["config"].copy()
        parent_config["model"] = recorded_model(parent_config["model"])
        parent_config.setdefault("scan_weighting", {
            "heavy_weight": 1.0, "minor_weight": 1.0, "weight_cap": 2.5,
        })
        fields = (
            "model", "optimizer", "adducts", "scan_weighting", "guard", "epoch_tape",
            "endpoint_admission", "fit_scans", "steps_per_epoch", "ce_missing", "fit_peak_features", "seed",
        )
        if (parent_config.get("continuation") is not None
                or parent_config.get("matching_law", "monoisotopic") != matching_law
                or any(config[name] != parent_config[name] for name in fields)):
            raise ValueError("continuation changed the signed Forward recipe or measurements")
        initial_weights = parent["weights"]
        prior_epochs = parent_config["epochs"]
        prior_updates = parent["step"]
        config["continuation"] = {
            "run": str(continue_from.resolve()),
            "checkpoint": parent_result["checkpoint"],
            "result": receipt.file_digest(continue_from / "result.json"),
            "prior_epochs": prior_epochs,
            "prior_updates": prior_updates,
            "learning_rate": "terminal_cosine_floor",
            "optimizer_and_ema": "reset_from_stock_ema",
            "prime_both_shapes": True,
        }
        config["warmup_steps"] = 0
    if artifact_format != FORMAT or matching_law != "monoisotopic":
        config["matching_law"] = matching_law
    if distillation is not None:
        if matching_law != "monoisotopic" or weighted or continue_from is not None:
            raise ValueError("distillation uses the unweighted native monoisotopic stock recipe")
        config["distillation"] = distillation.binding(audit, epoch, sidecar)
    schedule = np.stack([
        order_for(epoch, e, prime_shapes=bool(prior_epochs) and e == prior_epochs)
        for e in range(prior_epochs, prior_epochs + epochs)
    ])

    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(init_seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")

    net = model_factory(cfg).to(device).train()
    if initial_weights is not None:
        net.load_state_dict(initial_weights, strict=True)
        del initial_weights, parent
    if cfg.frag_cascade_modes:
        net.set_adduct_modes(epoch.adducts)
    params = [p for p in net.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(net) if p.requires_grad]
    opts = make_optimizers(net, hidden, opt_cfg, stacked=False)
    ema = EMA(params, decay=decay, fused=True)
    isotope = None
    if matching_law == "isotope":
        from scripts.forward_v3.isotopes import IsotopeLikelihood

        isotope = IsotopeLikelihood(epoch.adducts).to(device)

    first = torch.cuda.graph_pool_handle()
    calls = []
    for base in epoch.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES)
        static = StaticBatch(base, device)
        if distillation is not None:
            calls.append(distillation.make_update(
                net, opts, ema, static, shape, epoch.hits, scans / per_epoch, lambda: first, len(epoch.shapes),
            ))
            continue
        kernel = AugmentedForward(net, shape, epoch.hits, isotope=isotope)
        calls.append(CascadeUpdate(
            net,
            compile_static(kernel, variants=len(epoch.shapes), fullgraph=True),
            opts,
            ema,
            static,
            shape,
            scans / per_epoch,
            lambda: first,
            weighted=weighted,
        ))

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    work = (schedule[0, :profile_steps],) if profile else schedule
    np.save(out / "schedule.npy", np.asarray(work), allow_pickle=False)

    step, warm, draws, waits = 0, [], [], []
    warm_windows = []
    start = time.monotonic()
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for e, order in enumerate(work):
            count, expected, flags = 0, 0, []
            window_start = before_next = time.monotonic()
            window_wait = 0.0
            for within, (idx, bucket, buf, peak, observations) in enumerate(
                replay(epoch, sidecar, order, workers, scan_weights=scan_weights, epoch_id=e + prior_epochs),
            ):
                window_wait += time.monotonic() - before_next
                if idx != order[within]:
                    raise ValueError("physical replay moved a sealed training step")
                runner = calls[bucket]
                flags.append(runner.graph is not None)
                if runner.calls == 0:
                    print(f"compile shape {bucket} at update {step}", flush=True)
                if zero_rate_profile:
                    scale = 0.0
                elif prior_epochs:
                    scale = opt_cfg.min_lr_frac
                else:
                    scale = lr_at(step, max_updates, warmup, opt_cfg) / opt_cfg.lr
                set_lr_scale(opts, scale)
                begin, end = events[len(flags) - 1]
                begin.record()
                if distillation is None:
                    runner.load_and_step(buf, peak, observations)
                else:
                    distillation.load_step(idx, runner, buf, peak, observations)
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
                if len(times) == len(flags):
                    warm_windows.append((window_start, wall, len(times), sum(times)))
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
                if distillation is not None:
                    msg.update(distillation.window_metrics(calls, n))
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
            "format": artifact_format,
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
            if distillation is not None:
                final["distillation"] = config["distillation"]
            if prior_epochs:
                final["total_updates"] = prior_updates + step
                final["total_epochs"] = prior_epochs + epochs
    final["usage"] = scope.report()
    if throughput is not None:
        final.update(throughput.packed_report(warm_windows))
    receipt.write(out / "result.json", final)
    print(json.dumps(final), flush=True)
    return final


def checked_endpoint(run_dir: Path, audit: Path, *, artifact_format: str = FORMAT,
                     audit_reader=None) -> tuple[dict, dict]:
    """Verify a completed Forward-v4-cascade endpoint bound to the exact V4 zero-exposure audit."""
    from scripts.path_ion_full.audit import open_audit

    finish = json.loads((run_dir / "result.json").read_text())
    ckpt_path = run_dir / "ema_fixed.pt"
    if (
        finish["format"] != artifact_format
        or finish["profile"]
        or finish["checkpoint"] != receipt.file_digest(ckpt_path)
        or finish["guard"] != receipt.file_digest(audit)
        or finish["schedule"] != receipt.file_digest(run_dir / "schedule.npy")
    ):
        raise ValueError("Forward-v4-cascade checkpoint lacks complete sealed receipt")
    guard = (audit_reader or open_audit)(audit)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = saved["config"]
    scans = int(guard["fit_binding"]["inventory_scans"])
    steps_per_ep = int(guard["epoch"]["steps"])
    if (
        config["format"] != artifact_format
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
    if c.frag_cascade_modes:
        want_modes = adduct_ion_modes(config["adducts"])
        got_modes = saved["weights"]["adduct_ion_mode"].tolist()
        if got_modes != want_modes:
            raise ValueError("Forward-v4-cascade adduct_ion_mode buffer disagrees with chemical adduct vocabulary")
    if ancestry := config.get("continuation"):
        parent_run = Path(ancestry["run"])
        if ancestry["result"] != receipt.file_digest(parent_run / "result.json"):
            raise ValueError("Forward-v4 continuation parent receipt changed")
        source = json.loads((parent_run / "result.json").read_text())
        if (source["checkpoint"] != ancestry["checkpoint"]
                or source["guard"] != finish["guard"]
                or source["epoch_tape"] != finish["epoch_tape"]
                or ancestry["checkpoint"] != receipt.file_digest(parent_run / "ema_fixed.pt")
                or ancestry["prior_updates"] != source["step"]
                or ancestry["prior_epochs"] != len(source["epoch_draws"])
                or finish.get("total_updates") != source["step"] + finish["step"]
                or finish.get("total_epochs") != len(source["epoch_draws"]) + config["epochs"]):
            raise ValueError("Forward-v4 continuation failed ancestry coverage check")
    if config.get("distillation") != finish.get("distillation"):
        raise ValueError("Forward-v4 student checkpoint and teacher receipts disagree")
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
    p.add_argument("--frag-layers", type=int, default=2)
    p.add_argument("--no-cascade", action="store_true")
    p.add_argument("--cascade-scale", action="store_true")
    p.add_argument("--cascade-asym", action="store_true")
    p.add_argument("--cascade-dag", action="store_true")
    p.add_argument("--cascade-hybrid-dag", action="store_true")
    p.add_argument("--cascade-modes", type=int, choices=(0, ION_MODES), default=0)
    p.add_argument("--heavy-weight", type=float, default=1.0)
    p.add_argument("--minor-weight", type=float, default=1.0)
    p.add_argument("--weight-cap", type=float, default=2.5)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-steps", type=int, default=64)
    args = p.parse_args()
    dag_mode: bool | str = "hybrid" if args.cascade_hybrid_dag else args.cascade_dag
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
        frag_cascade_scale=args.cascade_scale,
        frag_cascade_asym=args.cascade_asym,
        frag_cascade_dag=dag_mode,
        frag_cascade_modes=args.cascade_modes,
        heavy_weight=args.heavy_weight,
        minor_weight=args.minor_weight,
        weight_cap=args.weight_cap,
        data_root=args.data,
        profile=args.profile,
        profile_steps=args.profile_steps,
    )


if __name__ == "__main__":
    main()
