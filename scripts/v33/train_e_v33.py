#!/usr/bin/env python3
"""Modernized Sharded Streaming Trainer for ``E-v33-full`` (``BilateralPairformerV33``).

Features:
  - Streams multi-shard packs (e.g. ``25.5k + 80k = 105k`` owners) with bounded host RSS.
  - 3-bucket static ``P_pad`` batching (e.g. ``48,96,128`` or ``64,128,192``) for fast ``torch.compile``.
  - BF16 AMP, gradient clipping, NorMuon (2D Pairformer trunk) + AdamW (separated decay/no-decay),
    per-step linear warmup + WSD / cosine decay, and EMA weights (``ema_decay=0.995``).
  - Unified loss: full-union listwise CE + same-formula-only CE + Stream-A auxiliary pure-physics CE.
  - Cross-fitted OOF Stream-B calibration mode (``--fit-stream-b-only``, Rule 3).
  - Automatic Rule-5 validation gates:
      1. Same-formula precursor-matched swap AUROC gate (``<= 0.52``) on Stream A ``delta_phys``.
      2. Permuted-template control.
      3. Absent-bin candidate-permutation leak control (Red-team Upgrade #5).
      4. Cleared-prior evaluation alongside full-context and Stream-A metrics.
  - Complete Rule-8 ablation CLI flags:
      ``--context-mode {dual_stream,context_in_trunk,posthoc_pi_only}``, ``--no-templates``,
      ``--no-absent-peaks``, ``--no-candidate-axis``, ``--no-gen-negatives``,
      ``--optim {normuon,adamw}``, ``--max-obs-peaks``, ``--max-absent-peaks``,
      ``--d-model``, ``--n-layers``, ``--seed``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

_WT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_WT_ROOT / "src"), str(_WT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from casmi.v33.bilateral_packer import (
    DEFAULT_MAX_ABSENT_PEAKS,
    DEFAULT_MAX_OBS_PEAKS,
    DEFAULT_MAX_TMPL_PEAKS,
    DEFAULT_N_TEMPLATES,
    DEFAULT_SKETCH_DIM,
    assign_p_bucket,
    collate_v33_bags,
)
from casmi.v33.bilateral_pairformer import (
    CONTEXT_MODES,
    BilateralPairformerConfig,
    BilateralPairformerV33,
    ModelEMA,
    V33OptimizerBundle,
    bilateral_listwise_loss,
    build_v33_optimizers,
    compute_lr_scale,
    compute_v33_absent_bin_permutation_gate,
    compute_v33_cleared_prior_eval,
    compute_v33_permuted_template_gate,
    compute_v33_same_precursor_swap_gate,
)


from casmi.v33.forward_scoring import load_v33_pack_npz


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _strip_compiled_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def list_pack_shards(pack_paths: Sequence[str | Path]) -> list[Path]:
    """Expand one or more ``.npz`` / ``.pt`` files or shard directories into a sorted list of shard paths."""
    shards: list[Path] = []
    for raw in pack_paths:
        p = Path(raw)
        if p.is_file():
            shards.append(p)
        elif p.is_dir():
            found: list[Path] = []
            for pat in ("part-*.npz", "chunk_*.npz", "*.npz", "part-*.pt", "chunk_*.pt", "*.pt"):
                found = sorted(p.glob(pat))
                if found:
                    break
            if not found:
                raise FileNotFoundError(f"No .npz or .pt shard files found in directory: {p}")
            shards.extend(found)
        else:
            raise FileNotFoundError(f"Pack path does not exist: {p}")
    return shards


def load_shard_bags(shard_path: Path) -> list[dict[str, Any]]:
    if shard_path.suffix.lower() == ".npz":
        return load_v33_pack_npz(shard_path)
    blob = torch.load(shard_path, map_location="cpu", weights_only=False)
    return list(blob["bags"] if isinstance(blob, dict) and "bags" in blob else blob)


def resolve_p_buckets(spec: str | None, max_peaks: int) -> tuple[int, ...]:
    """Resolve 3 static ``P_pad`` buckets for ``torch.compile``."""
    mp = max(1, int(max_peaks))
    if spec and str(spec).strip().lower() not in ("", "auto"):
        vals = sorted({min(mp, max(1, int(tok.strip()))) for tok in str(spec).split(",") if tok.strip()})
        if vals:
            return tuple(vals)
    if mp <= 64:
        return (min(32, mp), mp)
    if mp <= 128:
        return (48, 96, mp)
    return (64, 128, mp)


def resolve_c_buckets(spec: str | None) -> tuple[int, ...] | None:
    """Resolve optional static ``C_pad`` buckets for ``torch.compile`` (or ``None`` when disabled)."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if s in ("", "none", "off", "0"):
        return None
    if s == "auto":
        return (32, 64, 128, 256, 608)
    vals = sorted({max(1, int(tok.strip())) for tok in s.split(",") if tok.strip()})
    return tuple(vals) if vals else None


def iter_bucketed_batches(
    bags: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    p_buckets: Sequence[int],
    c_buckets: Sequence[int] | None,
    max_peaks: int,
    shuffle: bool,
    rng: random.Random,
) -> list[tuple[int | None, int, list[Mapping[str, Any]]]]:
    """Group bags into static ``(C_pad, P_pad)`` buckets and yield ``(pad_c, pad_p, bag_slice)`` batches."""
    by_bucket: dict[tuple[int | None, int], list[Mapping[str, Any]]] = defaultdict(list)
    for b in bags:
        p_raw = min(int(b["peak_ll"].shape[1]), int(max_peaks))
        bp = assign_p_bucket(p_raw, p_buckets)
        bc = assign_p_bucket(int(b["peak_ll"].shape[0]), c_buckets) if c_buckets else None
        by_bucket[(bc, bp)].append(b)

    batches: list[tuple[int | None, int, list[Mapping[str, Any]]]] = []
    bs = max(1, int(batch_size))
    for (bc, bp), grp in by_bucket.items():
        if shuffle:
            rng.shuffle(grp)
        for i0 in range(0, len(grp), bs):
            batches.append((bc, bp, grp[i0 : i0 + bs]))
    if shuffle:
        rng.shuffle(batches)
    return batches


def train_one_step(
    model: BilateralPairformerV33,
    batch: Mapping[str, torch.Tensor],
    opt_bundle: V33OptimizerBundle,
    *,
    sf_ce_weight: float = 0.5,
    phys_aux_weight: float = 1.0,
    residual_l2: float = 1e-3,
    temperature: float = 1.0,
    grad_clip: float = 1.0,
    use_bf16: bool = False,
    stream_b_only: bool = False,
    ema: ModelEMA | None = None,
    ema_source_model: torch.nn.Module | None = None,
) -> dict[str, float]:
    """Run one forward + backward + optimizer (+ optional EMA) step on a collated v33 batch."""
    model.train()
    opt_bundle.zero_grad(set_to_none=True)
    dev_type = batch["peak_ll"].device.type
    amp_enabled = bool(use_bf16 and dev_type == "cuda")

    with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = model(
            peak_mz=batch["peak_mz"],
            peak_feat=batch["peak_feat"],
            peak_w_safe=batch["peak_w_safe"],
            peak_adduct=batch["peak_adduct"],
            peak_instrument=batch["peak_instrument"],
            peak_ce_norm=batch["peak_ce_norm"],
            peak_has_ce=batch["peak_has_ce"],
            peak_is_absent=batch["peak_is_absent"],
            peak_ll=batch["peak_ll"],
            peak_explained=batch["peak_explained"],
            peak_llr=batch["peak_llr"],
            peak_matched=batch["peak_matched"],
            p_pred=batch["p_pred"],
            ll_fwd=batch["ll_fwd"],
            cand_valid=batch["cand_valid"],
            peak_valid=batch["peak_valid"],
            same_formula=batch["same_formula"],
            attrib=batch.get("attrib"),
            cand_sketch=batch.get("cand_sketch"),
            peak_scan_id=batch.get("peak_scan_id"),
            peak_scan_pmz=batch.get("peak_scan_pmz"),
            cand_phys_feat=batch.get("cand_phys_feat"),
            ctx_feat=batch.get("ctx_feat"),
            tmpl_peak_feat=batch.get("tmpl_peak_feat"),
            tmpl_sketch=batch.get("tmpl_sketch"),
            tmpl_mz=batch.get("tmpl_mz"),
            tmpl_dpmz=batch.get("tmpl_dpmz"),
            tmpl_pmz=batch.get("tmpl_pmz"),
            tmpl_valid=batch.get("tmpl_valid"),
            precursor_survival=batch.get("precursor_survival"),
            oof_ll_phys=batch.get("oof_ll_phys") if stream_b_only else None,
        )
        loss, metrics = bilateral_listwise_loss(
            out,
            cand_valid=batch["cand_valid"],
            same_formula=batch["same_formula"],
            target=batch["target"],
            sf_ce_weight=sf_ce_weight,
            phys_aux_weight=phys_aux_weight,
            residual_l2=residual_l2,
            temperature=temperature,
            stream_b_only=stream_b_only,
        )

    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if grad_clip > 0.0 and trainable:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(grad_clip)).item())
    else:
        grad_norm = 0.0
    opt_bundle.step()
    if ema is not None:
        ema.update(ema_source_model if ema_source_model is not None else model)

    metrics["grad_norm"] = grad_norm
    return metrics


def run_validation_gates(
    model: BilateralPairformerV33,
    val_bags: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 32,
    drop_absent_peaks: bool = False,
    swap_max_auroc: float = 0.52,
    swap_n_perms: int = 3,
    seed: int = 20261212,
    ema: ModelEMA | None = None,
) -> dict[str, Any]:
    """Run all validation metrics + Rule-5 leak gates (using EMA weights when enabled).

    Collates the full validation set strictly on CPU and slices mini-batches onto ``device`` inside
    each gate so large validation panels (e.g. N=1012, C=608, P=192) never OOM GPU VRAM!
    """
    del device  # Gates slice directly to model's device per mini-batch!
    c = model.cfg
    val_batch = collate_v33_bags(
        val_bags,
        device=None,
        max_peaks=c.max_peaks,
        max_obs_peaks=c.max_obs_peaks,
        max_absent_peaks=c.max_absent_peaks if c.use_absent_peaks else 0,
        drop_absent_peaks=drop_absent_peaks or (not c.use_absent_peaks),
        separate_precursor_peak=c.separate_precursor_peak,
        cand_phys_dim=c.cand_phys_dim if c.use_cand_phys else None,
        ctx_dim=c.ctx_dim,
        sketch_dim=c.sketch_dim,
    )

    def _eval_all(m: BilateralPairformerV33) -> dict[str, Any]:
        cleared = compute_v33_cleared_prior_eval(m, val_batch, batch_size=batch_size)
        swap = compute_v33_same_precursor_swap_gate(
            m,
            val_batch,
            max_auroc=swap_max_auroc,
            n_perms=swap_n_perms,
            seed=seed,
            batch_size=batch_size,
        )
        tmpl = compute_v33_permuted_template_gate(m, val_batch, seed=seed + 1, batch_size=batch_size)
        abs_perm = compute_v33_absent_bin_permutation_gate(m, val_batch, seed=seed + 2, batch_size=batch_size)
        return {
            "eval": cleared,
            "same_precursor_swap_gate": swap,
            "permuted_template_control": tmpl,
            "absent_bin_permutation_control": abs_perm,
        }

    if ema is not None:
        with ema.average_parameters(model):
            return _eval_all(model)
    return _eval_all(model)


def build_config_from_args(args: argparse.Namespace) -> BilateralPairformerConfig:
    prior_cols = tuple(int(t.strip()) for t in str(args.prior_clear_cols).split(",") if t.strip())
    return BilateralPairformerConfig(
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        dropout=float(args.dropout),
        max_obs_peaks=int(args.max_obs_peaks),
        max_absent_peaks=0 if args.no_absent_peaks else int(args.max_absent_peaks),
        separate_precursor_peak=not bool(args.no_separate_precursor),
        use_absent_peaks=not bool(args.no_absent_peaks),
        use_template_track=not bool(args.no_templates),
        use_candidate_axis=not bool(args.no_candidate_axis),
        context_mode=str(args.context_mode),
        sketch_dim=int(args.sketch_dim),
        cand_phys_dim=int(args.cand_phys_dim),
        use_cand_phys=not bool(args.no_cand_phys),
        ctx_dim=int(args.ctx_dim),
        is_c3_col_idx=int(args.is_c3_col_idx),
        np_likeness_col_idx=int(args.np_likeness_col_idx),
        prior_clear_col_indices=prior_cols,
        prior_clear_prob=float(args.prior_clear_prob),
        learn_fwd_scale=bool(args.learn_fwd_scale),
        grad_checkpoint=bool(args.grad_checkpoint),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train E-v33-full BilateralPairformerV33 with NorMuon/WSD/EMA & Rule-5 Gates")
    # Data paths
    p.add_argument("--train-packs", nargs="+", required=True, help="One or more .pt files or shard directories")
    p.add_argument("--val-pack", type=str, default=None, help="Optional validation .pt file or shard directory")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & JSON logs")
    p.add_argument("--init-ckpt", type=str, default=None, help="Optional checkpoint to warm-start weights from")
    p.add_argument("--init-raw-weights", action="store_true", help="Load raw model_state_dict instead of EMA weights from --init-ckpt")

    # Architecture & Rule-8 ablation toggles
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-obs-peaks", type=int, default=DEFAULT_MAX_OBS_PEAKS)
    p.add_argument("--max-absent-peaks", type=int, default=DEFAULT_MAX_ABSENT_PEAKS)
    p.add_argument("--sketch-dim", type=int, default=DEFAULT_SKETCH_DIM)
    p.add_argument("--cand-phys-dim", type=int, default=16)
    p.add_argument("--ctx-dim", type=int, default=24)
    p.add_argument("--is-c3-col-idx", type=int, default=0)
    p.add_argument("--np-likeness-col-idx", type=int, default=1)
    p.add_argument("--prior-clear-cols", type=str, default="2,3,4,5")
    p.add_argument("--prior-clear-prob", type=float, default=0.5)
    p.add_argument("--context-mode", type=str, default="dual_stream", choices=CONTEXT_MODES)
    p.add_argument("--no-templates", action="store_true", help="Disable AF3 template cross-attention track")
    p.add_argument("--no-absent-peaks", action="store_true", help="Disable absent-peak columns (P_obs only)")
    p.add_argument("--no-separate-precursor", action="store_true", help="Keep surviving precursor peak inside P_obs")
    p.add_argument("--no-candidate-axis", action="store_true", help="Disable column (candidate-axis) attention")
    p.add_argument("--no-gen-negatives", action="store_true", help="Filter out generated negative candidates during training")
    p.add_argument("--no-cand-phys", action="store_true", help="Disable candidate-level physics vector")
    p.add_argument("--learn-fwd-scale", action="store_true", help="Learn positive scalar w_0 on ll_fwd")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing on Pairformer blocks")
    p.add_argument("--fit-stream-b-only", action="store_true", help="Freeze Stream A and fit Stream B on OOF scores (Rule 3)")

    # Optimization, schedule, EMA, batching
    p.add_argument("--optim", type=str, default="normuon", choices=("normuon", "adamw"))
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    p.add_argument("--muon-lr", type=float, default=5e-3, help="NorMuon learning rate for 2D trunk matrices")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--muon-wd", type=float, default=0.02)
    p.add_argument("--schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--stable-frac", type=float, default=0.70)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-batch-size", type=int, default=32)
    p.add_argument("--p-buckets", type=str, default="auto", help="Comma-separated static P_pad buckets (e.g. 48,96,128)")
    p.add_argument("--c-buckets", type=str, default="none", help="Optional static C_pad buckets (e.g. auto or 32,64,128,256,608) for --compile")
    p.add_argument("--sf-ce-weight", type=float, default=0.5)
    p.add_argument("--phys-aux-weight", type=float, default=1.0)
    p.add_argument("--residual-l2", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Runtime & gates
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true", help="Disable BF16 AMP on CUDA")
    p.add_argument("--compile", action="store_true", help="Compile Pairformer with torch.compile")
    p.add_argument("--swap-max-auroc", type=float, default=0.52)
    p.add_argument("--swap-n-perms", type=int, default=3)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    return p


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _seed_everything(int(args.seed))

    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config_from_args(args)
    model = BilateralPairformerV33(cfg).to(device)

    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if (not args.init_raw_weights) and ckpt.get("ema_model_state_dict") is not None:
                sd = ckpt["ema_model_state_dict"]
            elif "model_state_dict" in ckpt:
                sd = ckpt["model_state_dict"]
            else:
                sd = ckpt
        else:
            sd = ckpt
        incompat = model.load_state_dict(_strip_compiled_prefix(sd), strict=False)
        if incompat.missing_keys or incompat.unexpected_keys:
            print(
                json.dumps(
                    {
                        "event": "init_ckpt_incompat",
                        "missing_keys": list(incompat.missing_keys),
                        "unexpected_keys": list(incompat.unexpected_keys),
                    }
                ),
                flush=True,
            )

    if args.fit_stream_b_only:
        model.set_stream_b_only(True)

    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_shards = list_pack_shards(args.train_packs)
    val_bags: list[dict[str, Any]] = []
    if args.val_pack:
        for vs in list_pack_shards([args.val_pack]):
            val_bags.extend(load_shard_bags(vs))

    p_buckets = resolve_p_buckets(args.p_buckets, cfg.max_peaks)
    c_buckets = resolve_c_buckets(args.c_buckets if args.c_buckets != "none" else ("auto" if args.compile else "none"))

    # Estimate exact steps per epoch (including bucketed trailing batches) from shard 0, refined after epoch 1!
    first_shard_bags = load_shard_bags(train_shards[0])
    est_batches_shard0 = len(
        iter_bucketed_batches(
            first_shard_bags,
            batch_size=int(args.batch_size),
            p_buckets=p_buckets,
            c_buckets=c_buckets,
            max_peaks=cfg.max_peaks,
            shuffle=False,
            rng=random.Random(0),
        )
    )
    est_steps_per_epoch = max(1, est_batches_shard0 * len(train_shards))
    total_steps = max(1, est_steps_per_epoch * int(args.epochs))
    del first_shard_bags

    opt_bundle = build_v33_optimizers(
        model,
        optim=args.optim,
        lr=float(args.lr),
        muon_lr=float(args.muon_lr),
        weight_decay=float(args.weight_decay),
        muon_wd=float(args.muon_wd),
        compile_muon=(device.type == "cuda"),
    )
    ema = ModelEMA(model, decay=float(args.ema_decay)) if float(args.ema_decay) > 0.0 else None

    train_model: Any = torch.compile(model, dynamic=False) if (args.compile and device.type == "cuda") else model

    print(
        json.dumps(
            {
                "event": "init",
                "device": str(device),
                "bf16": use_bf16,
                "n_params_total": n_params_total,
                "n_params_trainable": n_params_train,
                "optim": args.optim,
                "optim_partition": opt_bundle.partition_summary,
                "n_train_shards": len(train_shards),
                "n_val_bags": len(val_bags),
                "p_buckets": list(p_buckets),
                "c_buckets": list(c_buckets) if c_buckets else None,
                "cfg": asdict(cfg),
            }
        ),
        flush=True,
    )

    rng = random.Random(int(args.seed))
    global_step = 0
    best_mrr = -1.0
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for epoch in range(1, int(args.epochs) + 1):
        shard_order = list(train_shards)
        rng.shuffle(shard_order)
        ep_loss_sum = 0.0
        ep_union_sum = 0.0
        ep_sf_sum = 0.0
        ep_phys_sum = 0.0
        ep_steps = 0

        for shard_path in shard_order:
            bags = load_shard_bags(shard_path)
            batches = iter_bucketed_batches(
                bags,
                batch_size=int(args.batch_size),
                p_buckets=p_buckets,
                c_buckets=c_buckets,
                max_peaks=cfg.max_peaks,
                shuffle=True,
                rng=rng,
            )
            for pad_c, pad_p, bag_slice in batches:
                lr_scale = compute_lr_scale(
                    global_step,
                    total_steps,
                    warmup_steps=int(args.warmup_steps),
                    schedule=str(args.schedule),
                    stable_frac=float(args.stable_frac),
                    min_lr_ratio=float(args.min_lr_ratio),
                )
                opt_bundle.set_lr_scale(lr_scale)

                batch_t = collate_v33_bags(
                    bag_slice,
                    device=device,
                    max_peaks=cfg.max_peaks,
                    max_obs_peaks=cfg.max_obs_peaks,
                    max_absent_peaks=cfg.max_absent_peaks if cfg.use_absent_peaks else 0,
                    pad_c=pad_c,
                    pad_p=pad_p,
                    drop_absent_peaks=bool(args.no_absent_peaks),
                    drop_gen_negatives=bool(args.no_gen_negatives),
                    separate_precursor_peak=cfg.separate_precursor_peak,
                    cand_phys_dim=cfg.cand_phys_dim if cfg.use_cand_phys else None,
                    ctx_dim=cfg.ctx_dim,
                    sketch_dim=cfg.sketch_dim,
                    pin_memory=(device.type == "cuda"),
                )
                if args.fit_stream_b_only:
                    has_oof = [b.get("oof_ll_phys") is not None for b in bag_slice]
                    if any(has_oof) and not all(has_oof):
                        raise ValueError(
                            "--fit-stream-b-only batch mixes bags with and without 'oof_ll_phys' (refusing silent in-sample fallback)"
                        )
                    if all(has_oof):
                        C_max = int(batch_t["cand_valid"].shape[1])
                        oof_t = torch.zeros((len(bag_slice), C_max), dtype=torch.float32, device=device)
                        for bi, b in enumerate(bag_slice):
                            arr = torch.as_tensor(np.asarray(b["oof_ll_phys"]), dtype=torch.float32, device=device)
                            oof_t[bi, : arr.shape[0]] = arr
                        batch_t["oof_ll_phys"] = oof_t

                m = train_one_step(
                    train_model,
                    batch_t,
                    opt_bundle,
                    sf_ce_weight=float(args.sf_ce_weight),
                    phys_aux_weight=float(args.phys_aux_weight),
                    residual_l2=float(args.residual_l2),
                    temperature=float(args.temperature),
                    grad_clip=float(args.grad_clip),
                    use_bf16=use_bf16,
                    stream_b_only=bool(args.fit_stream_b_only),
                    ema=ema,
                    ema_source_model=model,
                )
                global_step += 1
                ep_steps += 1
                ep_loss_sum += m["loss"]
                ep_union_sum += m["l_union"]
                ep_sf_sum += m["l_sf"]
                ep_phys_sum += m["l_phys_aux"]

                if int(args.log_every) > 0 and (global_step % int(args.log_every) == 0):
                    print(
                        json.dumps(
                            {
                                "event": "step",
                                "epoch": epoch,
                                "step": global_step,
                                "lr_scale": round(lr_scale, 5),
                                "loss": round(m["loss"], 4),
                                "l_union": round(m["l_union"], 4),
                                "l_sf": round(m["l_sf"], 4),
                                "l_phys_aux": round(m["l_phys_aux"], 4),
                                "grad_norm": round(m["grad_norm"], 4),
                                "rss_mb": round(_peak_rss_mb(), 1),
                            }
                        ),
                        flush=True,
                    )
            del bags, batches
            gc.collect()

        # Refine exact total_steps after epoch 1 so WSD/cosine decay hits target precisely.
        if epoch == 1 and ep_steps > 0:
            total_steps = max(1, ep_steps * int(args.epochs))

        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "steps": global_step,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "train_loss": round(ep_loss_sum / max(1, ep_steps), 4),
            "train_l_union": round(ep_union_sum / max(1, ep_steps), 4),
            "train_l_sf": round(ep_sf_sum / max(1, ep_steps), 4),
            "train_l_phys_aux": round(ep_phys_sum / max(1, ep_steps), 4),
            "rss_mb": round(_peak_rss_mb(), 1),
        }

        if val_bags:
            val_report = run_validation_gates(
                model,
                val_bags,
                device=device,
                batch_size=int(args.val_batch_size),
                drop_absent_peaks=bool(args.no_absent_peaks),
                swap_max_auroc=float(args.swap_max_auroc),
                swap_n_perms=int(args.swap_n_perms),
                seed=int(args.seed) + epoch * 17,
                ema=ema,
            )
            ep_rec["val"] = val_report
            val_mrr = float(val_report["eval"]["full_total"]["mrr25"])
            if val_mrr > best_mrr:
                best_mrr = val_mrr
                ema_model_sd = None
                if ema is not None:
                    with ema.average_parameters(model):
                        ema_model_sd = {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()}
                best_payload = {
                    "epoch": epoch,
                    "step": global_step,
                    "cfg": asdict(cfg),
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()},
                    "ema_model_state_dict": ema_model_sd,
                    "ema_state_dict": ema.state_dict() if ema is not None else None,
                    "val": val_report,
                }
                _atomic_torch_save(best_payload, out_dir / "best.pt")

        history.append(ep_rec)
        print(json.dumps({"event": "epoch_end", **ep_rec}), flush=True)

    last_ema_sd = None
    if ema is not None:
        with ema.average_parameters(model):
            last_ema_sd = {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()}
    last_payload = {
        "epoch": int(args.epochs),
        "step": global_step,
        "cfg": asdict(cfg),
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in _strip_compiled_prefix(model.state_dict()).items()},
        "ema_model_state_dict": last_ema_sd,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": opt_bundle.state_dict(),
        "history": history,
    }
    _atomic_torch_save(last_payload, out_dir / "last.pt")
    summary = {
        "n_params_total": n_params_total,
        "n_params_trainable": n_params_train,
        "best_val_mrr25": best_mrr,
        "final_step": global_step,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
