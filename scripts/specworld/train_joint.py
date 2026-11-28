"""Unified end-to-end joint trainer and profiler for SpecWorld (Modules 1 + 2 + 3 + optional 4).

Usage:
    python -m scripts.specworld.train_joint profile --out data/tmp/specworld_e2e/profile
    python -m scripts.specworld.train_joint train --steps 2000 --out data/tmp/specworld_e2e/fit_v1
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

from casmi import usage
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import use_expandable_segments
from casmi.device import amp_dtype, cuda_autocast
from casmi.specworld import (
    PadCaps,
    SpecWorld,
    SpecWorldConfig,
    SpecWorldV4Dataset,
    check_unsealed,
    specworld_joint_loss,
)
from casmi.training import EMA, lr_at, param_groups

FORMAT = "casmi-specworld-e2e-v1"
DEFAULT_FIT_DONORS = Path("data/tmp/iso_rag_20261125/wide-donors/fit-input/donors.parquet")


def _pin_batch(batch):
    """Pin all CPU tensors in a SpecWorldBatch for true non-blocking H2D transfers."""
    from dataclasses import fields, is_dataclass, replace

    def _pin(obj):
        if torch.is_tensor(obj):
            return obj.pin_memory() if obj.device.type == "cpu" else obj
        if is_dataclass(obj) and not isinstance(obj, type):
            return replace(obj, **{f.name: _pin(getattr(obj, f.name)) for f in fields(obj)})
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):
            return type(obj)(*(_pin(v) for v in obj))
        return obj

    return _pin(batch)


def _prefetch(iterable, depth: int = 3, *, pin: bool = False):
    """Overlap CPU graph/WL/analog collation with GPU compute on one daemon thread."""
    q: queue.Queue = queue.Queue(maxsize=max(1, depth))
    sentinel = object()
    err: list[BaseException] = []

    def _worker() -> None:
        try:
            for item in iterable:
                q.put(_pin_batch(item) if pin else item)
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
        finally:
            q.put(sentinel)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is sentinel:
            if err:
                raise err[0]
            return
        yield item


def _build_config(args: argparse.Namespace) -> SpecWorldConfig:
    return SpecWorldConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        mol_layers=args.mol_layers,
        spec_layers=args.spec_layers,
        judge_layers=args.judge_layers,
        k_slots=args.k_slots,
        d_slot=args.d_slot,
        max_analogs=args.max_analogs,
        top_k_db=args.top_k_db,
        top_k_gen=args.top_k_gen,
        top_k_diff=args.top_k_diff,
        wl_radii=3,
        dropout=args.dropout,
    )


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("SpecWorld joint training/profiling requires CUDA")
    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    dt = amp_dtype(device) or torch.bfloat16

    cfg = _build_config(args)
    donors_path = None if args.no_analogs else (args.fit_donors if args.fit_donors.is_file() else None)
    dataset = SpecWorldV4Dataset(
        cfg=cfg,
        max_scans=args.max_scans,
        max_peaks_per_scan=args.max_peaks_per_scan,
        max_cuts=args.max_cuts,
        analog_donors_path=donors_path,
        val_owners=args.val_owners if args.mode == "train" and args.val_every > 0 else 0,
        seed=args.seed,
    )

    torch.manual_seed(args.seed)
    model = SpecWorld(
        cfg,
        atom_dim=dataset.mol_collator.atom_dim,
        n_adducts=dataset.n_adducts,
        physics_width=args.physics_width,
        use_fidelity_head=False,
        use_judge_confidence=not args.no_judge_confidence,
        use_tanimoto_confidence=False,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups(params, model, args.weight_decay), lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    ema = EMA(params, args.ema_decay) if args.mode == "train" else None

    caps = PadCaps(atoms=args.cap_atoms, fragments=args.cap_frags, peaks=args.cap_peaks, wl_radii=cfg.wl_radii)
    budget = args.steps if args.mode == "train" else (args.warm + args.measure)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=0.05)
    loss_gen = torch.Generator(device=device).manual_seed(args.seed + 101)

    header = {
        "format": FORMAT,
        "mode": args.mode,
        "config": asdict(cfg),
        "n_params": n_params,
        "n_adducts": dataset.n_adducts,
        "analog_donors": str(donors_path) if donors_path is not None else None,
        "batch_size": args.batch_size,
        "rivals": args.rivals,
        "budget": budget,
        "amp_dtype": str(dt),
        "fit_binding": dataset.binding,
    }
    print(json.dumps(header, indent=2), flush=True)

    log_path = out_dir / "log.jsonl"
    stream = _prefetch(
        dataset.batches(
            args.batch_size,
            args.rivals,
            budget,
            caps=caps,
            training=True,
            max_frag_cells=args.max_frag_cells,
        ),
        depth=3,
        pin=True,
    )

    step_times_ms: list[float] = []
    wait_times_ms: list[float] = []
    last_metrics: dict[str, float] = {}
    val_history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    no_improve = 0
    stopped_early_step: int | None = None

    def _eval_held_val(step_now: int) -> dict[str, float]:
        model.eval()
        totals = {"val_loss": 0.0, "val_ret": 0.0, "val_phys_gen": 0.0, "val_judge": 0.0}
        n_b = 0
        ctx = ema.applied() if ema is not None else torch.no_grad()
        with torch.inference_mode(), ctx:
            for vb in dataset.val_batches(args.batch_size, args.rivals, caps=caps, max_frag_cells=args.max_frag_cells):
                vb_gpu = vb.to(device)
                with cuda_autocast(device, dt):
                    vl = specworld_joint_loss(
                        model,
                        vb_gpu.mol,
                        vb_gpu.spec,
                        vb_gpu.chemistry,
                        vb_gpu.correct,
                        vb_gpu.from_db,
                        vb_gpu.truth_idx,
                        wrong_spec=vb_gpu.wrong_spec,
                        wrong_chemistry=vb_gpu.wrong_chemistry,
                        wrong_valid=vb_gpu.wrong_valid,
                        apply_truth_deletion=not args.no_truth_deletion,
                        retrieval_weight=args.w_ret,
                        physics_weight=args.w_phys,
                        judge_weight=args.w_judge,
                        swap_weight=args.w_swap,
                        pair_weight=args.w_pair,
                        isodiff_weight=args.w_isodiff,
                        rank_cov_weight=args.w_rank_cov,
                        confidence_weight=args.w_confidence,
                    )
                totals["val_loss"] += float(vl["loss"].item())
                totals["val_ret"] += float(vl["l_ret"].item())
                totals["val_phys_gen"] += float(vl["l_phys_gen"].item())
                totals["val_judge"] += float(vl["l_judge"].item())
                n_b += 1
        model.train()
        out = {"step": step_now, **{k: round(v / max(1, n_b), 4) for k, v in totals.items()}}
        return out

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.monotonic()
    ev_start, ev_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with usage.Scope() as scope, log_path.open("w") as log_f:
        for step in range(1, budget + 1):
            t_wait0 = time.perf_counter()
            raw_batch = next(stream)
            wait_ms = (time.perf_counter() - t_wait0) * 1e3
            batch = raw_batch.to(device)

            lr_now = lr_at(step - 1, budget, max(1, int(budget * 0.05)), schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)

            is_log = args.mode == "profile" or step == 1 or step % args.log_every == 0 or step == budget
            if is_log:
                ev_start.record()
            with cuda_autocast(device, dt):
                losses = specworld_joint_loss(
                    model,
                    batch.mol,
                    batch.spec,
                    batch.chemistry,
                    batch.correct,
                    batch.from_db,
                    batch.truth_idx,
                    wrong_spec=batch.wrong_spec,
                    wrong_chemistry=batch.wrong_chemistry,
                    wrong_valid=batch.wrong_valid,
                    apply_truth_deletion=not args.no_truth_deletion,
                    retrieval_weight=args.w_ret,
                    physics_weight=args.w_phys,
                    judge_weight=args.w_judge,
                    swap_weight=args.w_swap,
                    pair_weight=args.w_pair,
                    isodiff_weight=args.w_isodiff,
                    rank_cov_weight=args.w_rank_cov,
                    confidence_weight=args.w_confidence,
                    generator=loss_gen,
                )
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update()

            if is_log:
                ev_end.record()
                torch.cuda.synchronize(device)
                gpu_ms = float(ev_start.elapsed_time(ev_end))
                if (args.mode == "profile" and step > args.warm) or (args.mode == "train" and step > 5):
                    step_times_ms.append(gpu_ms)
                    wait_times_ms.append(wait_ms)
                row = {
                    "step": step,
                    "lr": round(lr_now, 7),
                    "loss": round(float(losses["loss"].item()), 4),
                    "l_ret": round(float(losses["l_ret"].item()), 4),
                    "l_phys": round(float(losses["l_phys"].item()), 4),
                    "l_phys_gen": round(float(losses["l_phys_gen"].item()), 4),
                    "l_phys_swap": round(float(losses["l_phys_swap"].item()), 4),
                    "l_judge": round(float(losses["l_judge"].item()), 4),
                    "p_absent": round(float(losses["p_absent_mean"].item()), 4),
                    "grad_norm": round(float(grad_norm_t.item()), 3),
                    "gpu_ms": round(gpu_ms, 2),
                    "wait_ms": round(wait_ms, 2),
                }
                last_metrics = row
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                print(json.dumps(row), flush=True)

            if args.mode == "train" and args.save_every > 0 and step % args.save_every == 0 and step < budget:
                _save_ckpt(out_dir / f"step_{step:06d}.pt", model, ema, cfg, dataset, step, header)

            if args.mode == "train" and args.val_every > 0 and len(dataset.val_indices) > 0 and step % args.val_every == 0:
                vrow = _eval_held_val(step)
                val_history.append(vrow)
                log_f.write(json.dumps(vrow) + "\n")
                log_f.flush()
                print(f"[VAL] {json.dumps(vrow)}", flush=True)
                if vrow["val_loss"] < best_val_loss - args.plateau_tol:
                    best_val_loss = vrow["val_loss"]
                    no_improve = 0
                    _save_ckpt(out_dir / "best_ema.pt", model, ema, cfg, dataset, step, header)
                else:
                    no_improve += 1
                    if args.patience > 0 and no_improve >= args.patience:
                        stopped_early_step = step
                        print(f"[VAL] held-loss plateau reached at step {step} (best={best_val_loss:.4f})", flush=True)
                        break

        if args.mode == "train":
            _save_ckpt(out_dir / "last.pt", model, None, cfg, dataset, budget, header)
            if ema is not None:
                with ema.applied():
                    _save_ckpt(out_dir / "ema_fixed.pt", model, None, cfg, dataset, budget, header)

        summary = {
            **header,
            "wall_s": round(time.monotonic() - t_wall0, 2),
            "median_gpu_ms": round(float(torch.tensor(step_times_ms).median().item()), 2) if step_times_ms else None,
            "mean_gpu_ms": round(float(sum(step_times_ms) / max(1, len(step_times_ms))), 2),
            "mean_wait_ms": round(float(sum(wait_times_ms) / max(1, len(wait_times_ms))), 2),
            "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            "last_metrics": last_metrics,
            "val_history": val_history,
            "stopped_early_step": stopped_early_step,
            "scope": scope.report(),
        }

    (out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def _save_ckpt(path: Path, model: SpecWorld, ema: EMA | None, cfg: SpecWorldConfig, dataset: SpecWorldV4Dataset, step: int, header: dict) -> None:
    def _build_payload() -> dict:
        return {
            "format": FORMAT,
            "step": step,
            "config": asdict(cfg),
            "atom_dim": dataset.mol_collator.atom_dim,
            "n_adducts": dataset.n_adducts,
            "adduct_vocab": dataset.spec_collator.adduct_vocab,
            "physics_width": model.physics.width,
            "max_cuts": getattr(dataset, "max_cuts", 2),
            "use_judge_confidence": getattr(getattr(model, "judge", None), "confidence", None) is not None,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "fit_binding": header["fit_binding"],
        }

    if ema is not None:
        with ema.applied():
            save_atomic(_build_payload(), path)
    else:
        save_atomic(_build_payload(), path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("profile", "train"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--measure", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rivals", type=int, default=15)
    ap.add_argument("--max-scans", type=int, default=3)
    ap.add_argument("--max-peaks-per-scan", type=int, default=64)
    ap.add_argument("--cap-atoms", type=int, default=0)
    ap.add_argument("--cap-frags", type=int, default=0)
    ap.add_argument("--cap-peaks", type=int, default=0)
    ap.add_argument("--max-frag-cells", type=int, default=65536)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--mol-layers", type=int, default=4)
    ap.add_argument("--spec-layers", type=int, default=4)
    ap.add_argument("--judge-layers", type=int, default=3)
    ap.add_argument("--k-slots", type=int, default=8)
    ap.add_argument("--d-slot", type=int, default=64)
    ap.add_argument("--max-analogs", type=int, default=8)
    ap.add_argument("--top-k-db", type=int, default=48)
    ap.add_argument("--top-k-gen", type=int, default=24)
    ap.add_argument("--top-k-diff", type=int, default=16)
    ap.add_argument("--physics-width", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--w-ret", type=float, default=0.5)
    ap.add_argument("--w-phys", type=float, default=1.0)
    ap.add_argument("--w-judge", type=float, default=1.0)
    ap.add_argument("--w-swap", type=float, default=0.20)
    ap.add_argument("--w-pair", type=float, default=1.5)
    ap.add_argument("--w-isodiff", type=float, default=1.0)
    ap.add_argument("--w-rank-cov", type=float, default=1.0)
    ap.add_argument("--w-confidence", type=float, default=1.0)
    ap.add_argument("--max-cuts", type=int, default=3)
    ap.add_argument("--no-truth-deletion", action="store_true")
    ap.add_argument("--no-analogs", action="store_true")
    ap.add_argument("--no-judge-confidence", action="store_true")
    ap.add_argument("--val-owners", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--plateau-tol", type=float, default=1e-3)
    ap.add_argument("--fit-donors", type=Path, default=DEFAULT_FIT_DONORS)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2603)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
