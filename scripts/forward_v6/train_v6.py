"""Train Forward-v6 (`d_model=384, n_layers=8, n_heads=12, d_pair=256, frag_layers=3, frag_heads=8`, 22.3M params)
on the strictly V4 + Sealed-H2 zero-exposure `data/library_open_v2` positive epoch.

Inherits every proven `Forward-v5-10xData-ZeroCE` physics upgrade (`frag_cascade_dag="hybrid"`, `SpecDenoise ABC`,
`ZeroCE ce_missing=0.45`, `use_latent_ce=True`, `ce_aux_weight=0.10`, `learned_stepped_weights=True`,
`no_ce_quadrature=True`, `absence_weight=0.20`, `NorMuon + AdamW + EMA`, domain-blind chemistry) while:
  1. Scaling capacity 2.3x (`9.61M -> 22.32M` params; `d_model=384, n_layers=8, n_heads=12, frag_layers=3`)
     while keeping `d_pair=256, frag_heads=8` (`head_dim=32`) 100% compatible with Make-Fast v3's SM75+
     Triton DAG FlashAttention kernel and Fused Energy Triton kernel (`<= 2.8 GiB` FP16 VRAM on Kaggle T4).
  2. Training on `+77.9k` brand-new V4+H2-clean molecules from `data/library_open_v2` (`gnps-multiplex_ext`,
     `enveda-180_ext`, `massspecgym_ext`, `massbank_ext`) with NP/heavy/Orbitrap+QTOF/minor-adduct +
     inverse-scan-count balanced loss weighting so `enveda-180` synthetics do not drown out natural products.
  3. Emitting a 100% drop-in `casmi-forward-v5-physics-v1` checkpoint compatible with
     `score_forward_v5_tta_live(..., with_latent_ce=True)` and `src/casmi/pipeline/v10_native/serve.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import (
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.data.domains import DOMAINS
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config, RaggedForwardV5
from casmi.forward.train import hidden_matrices
from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.forward_v3.train import WINDOW, order_for
from scripts.forward_v5.train import (
    FORMAT,
    PhysicsV5Update,
    load_resume_state,
    observation_summary,
    replay_v5,
    save_resume_state,
)
from scripts.forward_v6.build_libopen2_epoch import open_libopen2_epoch
from scripts.fwd_cascade.train import DEFAULT_EPOCHS, WARMUP_EPOCHS, OptCfg, verify_optimizers

DEFAULT_V6_DOMAIN_WEIGHTS = {
    "timstof": 0.65,
    "orbitrap": 1.15,
    "qtof": 1.70,
    "itft": 1.25,
}


def build_v6_scan_weights(
    roster: np.ndarray,
    scan_meta_path: Path,
    *,
    domain_mults: dict[str, float] | None = None,
    e180_mult: float = 0.80,
    scan_count_exp: float = 0.35,
    heavy_550_mult: float = 1.35,
    heavy_650_mult: float = 1.65,
    mid_350_mult: float = 1.10,
    minor_adduct_mult: float = 1.25,
    neg_adduct_mult: float = 1.10,
    w_min: float = 0.15,
    w_max: float = 6.0,
) -> tuple[np.ndarray, dict]:
    """NP / heavy / Orbitrap+QTOF / minor-adduct / inverse-scan-count balanced per-scan weights (mean=1.0)."""
    mults = DEFAULT_V6_DOMAIN_WEIGHTS if domain_mults is None else domain_mults
    for dom, mult in mults.items():
        if dom not in DOMAINS or mult <= 0.0:
            raise ValueError(f"invalid domain weight {dom}={mult}")

    meta = pl.read_parquet(scan_meta_path, columns=["scan_id", "mol_id", "lib", "domain", "adduct", "mass"])
    mol_cnts = meta.group_by("mol_id").len().rename({"len": "mol_scan_count"})
    meta = meta.join(mol_cnts, on="mol_id", how="left")

    roster_scans = pl.DataFrame({"scan_id": roster[:, 1].astype(np.int64)}).with_row_index("_pos")
    aligned = roster_scans.join(meta, on="scan_id", how="left").sort("_pos")
    if aligned["mol_id"].null_count() > 0:
        raise ValueError(f"scan_meta missing {aligned['mol_id'].null_count()} roster scan_ids")

    doms = aligned["domain"].to_numpy()
    libs = aligned["lib"].to_numpy()
    adducts = aligned["adduct"].to_numpy()
    masses = aligned["mass"].to_numpy().astype(np.float64)
    mcnt = aligned["mol_scan_count"].to_numpy().astype(np.float64).clip(min=1.0)

    w = np.ones(len(roster), dtype=np.float64)
    for dom, mult in mults.items():
        w = np.where(doms == dom, w * float(mult), w)

    is_e180 = (libs == "enveda-180") | (libs == "enveda-180_ext")
    w *= np.where(is_e180, float(e180_mult), 1.0)

    if scan_count_exp > 0.0:
        w *= np.power(mcnt, -float(scan_count_exp))

    w *= np.where(
        masses >= 650.0,
        float(heavy_650_mult),
        np.where(masses >= 550.0, float(heavy_550_mult), np.where(masses >= 350.0, float(mid_350_mult), 1.0)),
    )

    is_mh = adducts == "[M+H]+"
    is_mmh = adducts == "[M-H]-"
    w *= np.where(is_mh, 1.0, np.where(is_mmh, float(neg_adduct_mult), float(minor_adduct_mult)))

    w = np.clip(w, float(w_min), float(w_max))
    w /= w.mean()

    def _share(mask: np.ndarray) -> dict:
        return {
            "count": int(mask.sum()),
            "raw_share": round(float(mask.mean()), 4),
            "effective_share": round(float(w[mask].sum() / w.sum()), 4),
            "mean_w": round(float(w[mask].mean()), 4) if mask.any() else 0.0,
        }

    info = {
        "weighted": True,
        "params": {
            "domain_mults": dict(mults),
            "e180_mult": float(e180_mult),
            "scan_count_exp": float(scan_count_exp),
            "heavy_550_mult": float(heavy_550_mult),
            "heavy_650_mult": float(heavy_650_mult),
            "mid_350_mult": float(mid_350_mult),
            "minor_adduct_mult": float(minor_adduct_mult),
            "neg_adduct_mult": float(neg_adduct_mult),
        },
        "min_w": round(float(w.min()), 4),
        "max_w": round(float(w.max()), 4),
        "domains": {d: _share(doms == d) for d in ("timstof", "orbitrap", "qtof", "itft") if (doms == d).any()},
        "slices": {
            "enveda_180_all": _share(is_e180),
            "gnps_multiplex_ext": _share(libs == "gnps-multiplex_ext"),
            "public_all": _share(~is_e180),
            "heavy_ge550": _share(masses >= 550.0),
            "heavy_ge650": _share(masses >= 650.0),
            "minor_adduct": _share(~is_mh & ~is_mmh),
            "neg_mode": _share(is_mmh),
        },
    }
    return w.astype(np.float32), info


def run_v6(
    epoch_root: Path,
    out: Path,
    *,
    workers: int = 2,
    epochs: int = DEFAULT_EPOCHS,
    stop_epoch: int | None = None,
    resume: Path | None = None,
    d_model: int = 384,
    n_layers: int = 8,
    n_heads: int = 12,
    attn_pool_heads: int = 6,
    d_pair: int = 256,
    frag_layers: int = 3,
    frag_heads: int = 8,
    frag_cascade_dag: bool | str = "hybrid",
    checkpoint_cascade: bool = True,
    n_energies: int = 3,
    grass_tau: float = 0.0005,
    censored_floor: bool = False,
    absence_weight: float = 0.20,
    energy_before_hidden: bool = True,
    ce_noise_summary: bool = True,
    ce_param_temp: float = 4.0,
    no_ce_quadrature: bool = True,
    learned_stepped_weights: bool = True,
    denoise_mode: str = "ABC",
    use_latent_ce: bool = True,
    ce_aux_weight: float = 0.10,
    ce_missing: float = 0.45,
    e180_mult: float = 0.80,
    scan_count_exp: float = 0.35,
    heavy_550_mult: float = 1.35,
    heavy_650_mult: float = 1.65,
    mid_350_mult: float = 1.10,
    minor_adduct_mult: float = 1.25,
    neg_adduct_mult: float = 1.10,
    domain_mults: dict[str, float] | None = None,
    lineage: str = "forward-v6-libopen2-zeroce",
    profile: bool = False,
    profile_steps: int = 50,
    init_seed: int = 62026,
    save_ema_epochs: tuple[int, ...] = (6, 9),
) -> dict:
    epoch_root = epoch_root.resolve()
    epoch_dir = epoch_root / "epoch"
    packed_spec_dir = epoch_root / "packed_spectra"
    feat_dir = epoch_root / "fit-peak-features"
    scan_meta_path = epoch_root / "scan_meta.parquet"

    epoch = open_libopen2_epoch(epoch_dir)
    audit = epoch.manifest.get("audit", {})
    if "h2_alias_closure_leak_check" not in audit or audit["h2_alias_closure_leak_check"] != 0:
        raise RuntimeError(
            f"refusing to train on epoch without verified h2_alias_closure_leak_check == 0: {epoch_dir}"
        )
    sidecar = PeakFeatureSidecar.open(feat_dir, packed_spec_dir)
    per_epoch = len(epoch)
    scans = int(epoch.roster.shape[0])
    end_epoch = epochs if stop_epoch is None else stop_epoch
    if not (1 <= end_epoch <= epochs):
        raise ValueError(f"stop_epoch must be in 1..{epochs}, got {end_epoch}")
    if profile and resume is not None:
        raise ValueError("cannot combine --profile and --resume")

    if d_model % attn_pool_heads != 0 or (d_model // attn_pool_heads) > 64:
        raise ValueError(f"attn_pool_heads={attn_pool_heads} must divide d_model={d_model} with head_dim <= 64")

    cfg = PhysicsV5Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        attn_pool_heads=attn_pool_heads,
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
    scan_weights, weight_info = build_v6_scan_weights(
        epoch.roster,
        scan_meta_path,
        domain_mults=domain_mults,
        e180_mult=e180_mult,
        scan_count_exp=scan_count_exp,
        heavy_550_mult=heavy_550_mult,
        heavy_650_mult=heavy_650_mult,
        mid_350_mult=mid_350_mult,
        minor_adduct_mult=minor_adduct_mult,
        neg_adduct_mult=neg_adduct_mult,
    )

    config = {
        "format": FORMAT,
        "lineage": lineage,
        "model": asdict(cfg),
        "optimizer": asdict(opt_cfg),
        "adducts": list(epoch.adducts),
        "scan_weighting": weight_info,
        "epoch_tape": epoch.receipt,
        "audit": {
            "v4_leak_check": audit["v4_leak_check"],
            "h2_mask_leak_check": audit["h2_mask_leak_check"],
            "h2_alias_closure_leak_check": audit["h2_alias_closure_leak_check"],
            "copy_scan_leak_check": audit["copy_scan_leak_check"],
            "owner_leak_check": audit["owner_leak_check"],
            "h2_mask_sha256": audit["h2_mask_sha256"],
            "library_structures_sha256": audit["library_structures_sha256"],
            "v4_blocked_keys_sha256": audit["v4_blocked_keys_sha256"],
        },
        "fit_scans": scans,
        "fit_owners": int(epoch.manifest["totals"]["owners"]),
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
        seed_offset = int(init_seed) - 2603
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
    print(
        json.dumps(
            {
                "model_params": sum(p.numel() for p in params),
                "normuon_matrices": len(hidden),
                "steps_per_epoch": per_epoch,
                "max_updates": max_updates,
                "scans": scans,
                "owners": config["fit_owners"],
                "weighting_slices": weight_info["slices"],
                "weighting_domains": weight_info["domains"],
            }
        ),
        flush=True,
    )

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
        schedule[start_epoch] = order_for(epoch, start_epoch, offset=int(init_seed) - 2603, prime_shapes=True)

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
                weighted=True,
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

            if not profile and (e + 1) in save_ema_epochs and (e + 1) < epochs:
                with ema.applied():
                    save_atomic(
                        {"config": config, "step": step, "epoch": e + 1, "weights": to_cpu(net.state_dict())},
                        out / f"ema_ep{e + 1}.pt",
                    )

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
                "lineage": config["lineage"],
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
            "lineage": config["lineage"],
            "step": step,
            "epoch_tape": epoch.receipt,
            "audit": config["audit"],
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch-root", type=Path, default=Path("data/cache/forward_v6_libopen2_epoch_v2"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--stop-epoch", type=int, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--attn-pool-heads", type=int, default=6)
    p.add_argument("--d-pair", type=int, default=256)
    p.add_argument("--frag-layers", type=int, default=3)
    p.add_argument("--frag-heads", type=int, default=8)
    p.add_argument("--cascade-dag", choices=("hybrid", "exact", "none"), default="hybrid")
    p.add_argument("--no-checkpoint-cascade", action="store_true")
    p.add_argument("--absence-weight", type=float, default=0.20)
    p.add_argument("--grass-tau", type=float, default=0.0005)
    p.add_argument("--ce-missing", type=float, default=0.45)
    p.add_argument("--ce-aux-weight", type=float, default=0.10)
    p.add_argument("--e180-mult", type=float, default=0.80)
    p.add_argument("--scan-count-exp", type=float, default=0.35)
    p.add_argument("--heavy-550-mult", type=float, default=1.35)
    p.add_argument("--heavy-650-mult", type=float, default=1.65)
    p.add_argument("--mid-350-mult", type=float, default=1.10)
    p.add_argument("--minor-adduct-mult", type=float, default=1.25)
    p.add_argument("--neg-adduct-mult", type=float, default=1.10)
    p.add_argument("--domain-weights", type=str, default=None, help="Comma-separated dom=w overrides (e.g. timstof=0.75,orbitrap=1.20,qtof=1.45,itft=1.25)")
    p.add_argument("--lineage", type=str, default="forward-v6-libopen2-zeroce")
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, default=62026)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-steps", type=int, default=50)
    args = p.parse_args()

    dom_mults: dict[str, float] | None = None
    if args.domain_weights:
        dom_mults = {}
        for tok in args.domain_weights.split(","):
            tok = tok.strip()
            if not tok:
                continue
            k, v = tok.split("=", 1)
            dom_mults[k.strip()] = float(v.strip())

    dag: bool | str = "hybrid" if args.cascade_dag == "hybrid" else (args.cascade_dag == "exact")
    run_v6(
        args.epoch_root,
        args.out,
        workers=args.workers,
        epochs=args.epochs,
        stop_epoch=args.stop_epoch,
        resume=args.resume,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        attn_pool_heads=args.attn_pool_heads,
        d_pair=args.d_pair,
        frag_layers=args.frag_layers,
        frag_heads=args.frag_heads,
        frag_cascade_dag=dag,
        checkpoint_cascade=not args.no_checkpoint_cascade,
        absence_weight=args.absence_weight,
        grass_tau=args.grass_tau,
        ce_missing=args.ce_missing,
        ce_aux_weight=args.ce_aux_weight,
        e180_mult=args.e180_mult,
        scan_count_exp=args.scan_count_exp,
        heavy_550_mult=args.heavy_550_mult,
        heavy_650_mult=args.heavy_650_mult,
        mid_350_mult=args.mid_350_mult,
        minor_adduct_mult=args.minor_adduct_mult,
        neg_adduct_mult=args.neg_adduct_mult,
        domain_mults=dom_mults,
        lineage=args.lineage,
        profile=args.profile,
        profile_steps=args.profile_steps,
        init_seed=args.seed,
    )


if __name__ == "__main__":
    main()
