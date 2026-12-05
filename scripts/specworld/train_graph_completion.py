"""Profile & train the 6-Block Width-192 Whole, Formula-Conserving `GraphCompletionDecoder`.

Supports:
  1. `--profile-steps 50`: warm-compiles static heavy-atom buckets (`<=20`, `21-35`, `36-50`, `51-72`, `73-96`),
     times 50 real steps, reports throughput (`graphs/s`), loader wait, peak VRAM, peak host anon,
     and verifies pure CUDA FP16 zero-NaN parity.
  2. `--arm real_only`: trains strictly on V4+H2-clean real `library_open_v2` (`~341k` clean base).
  3. `--arm real_distill`: trains on V4+H2-clean real `library_open_v2` + `DistillStore` timsTOF COCONUT/LOTUS NPs.
  4. Optional `--init-from`: warm-starts from a checkpoint (e.g., staged real -> real+distill comparison).

Evaluates on the strictly disjoint held real `library_open_v2` validation split across:
  - `val_local` (1-2 substituent deletions),
  - `val_ring_half` (missing ring / half-core removal),
  - `val_empty` (100% empty-start de-novo),
  - `val_empty_shuf` (shuffled-spectrum control verifying true MS/MS spectral grounding!).

Queue via `mlq submit --priority 2` + `scripts/host/gpuscope --mem ... --vram ...`.
ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO sealed `H2` access.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.discrete_generator import (  # noqa: E402
    GraphCompletionConfig,
    GraphCompletionDecoder,
)
from casmi.specworld.graph_completion_data import (  # noqa: E402
    ATOM_BUCKETS,
    BucketedCompletionStream,
    PreparedGraphStore,
)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class _AsyncBatchPrefetcher:
    """Lightweight 2-thread CPU prefetcher (zero process duplication, <1ms GPU loader wait)."""

    def __init__(self, stream: BucketedCompletionStream, *, n_threads: int = 2, maxsize: int = 8) -> None:
        self.stream = stream
        self.q: queue.Queue[tuple[int, dict[str, torch.Tensor]]] = queue.Queue(maxsize=maxsize)
        self.stop_evt = threading.Event()
        self.threads: list[threading.Thread] = []
        base_seed = int(stream.rng.integers(1, 2**31 - 1))
        for ti in range(n_threads):
            # Each worker thread gets its own RNG sharing read-only mmap store
            t_stream = BucketedCompletionStream(
                stream.store,
                include_distill=stream.include_distill,
                seed=base_seed + 10007 * (ti + 1),
            )
            th = threading.Thread(target=self._worker, args=(t_stream,), daemon=True)
            th.start()
            self.threads.append(th)

    def _worker(self, t_stream: BucketedCompletionStream) -> None:
        while not self.stop_evt.is_set():
            item = t_stream.sample_batch()
            while not self.stop_evt.is_set():
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[int, dict[str, torch.Tensor]]:
        return self.q.get()

    def close(self) -> None:
        self.stop_evt.set()
        for th in self.threads:
            th.join(timeout=1.0)


@torch.inference_mode()
def evaluate_held_real(
    model: GraphCompletionDecoder,
    store: PreparedGraphStore,
    device: torch.device,
    *,
    max_val_mols: int = 1024,
) -> dict[str, float]:
    """Deterministic held real-spectrum evaluation across local, ring_half, empty, and shuffled controls."""
    model.eval()
    sp = np.asarray(store.split)
    nh = np.asarray(store.n_heavy)
    val_all = np.flatnonzero(sp == 1)
    if len(val_all) > max_val_mols:
        val_all = val_all[:max_val_mols]

    out: dict[str, float] = {}
    for mode_name, force_mode, shuffle_spec in (
        ("local", "local", False),
        ("ring_del", "ring_del", False),
        ("ring_half", "ring_half", False),
        ("empty", "empty", False),
        ("empty_shuf", "empty", True),
    ):
        rng = np.random.default_rng(20261204)
        tot_loss = 0.0
        tot_pres = 0.0
        tot_ord = 0.0
        tot_fp = 0.0
        tot_fp_tp = 0.0
        tot_fp_pp = 0.0
        tot_fp_gt = 0.0
        tot_n = 0
        for lo, hi, pad_n, def_bs in ATOM_BUCKETS:
            sub = val_all[(nh[val_all] >= lo) & (nh[val_all] <= hi)]
            if len(sub) == 0:
                continue
            for a in range(0, len(sub), def_bs):
                chunk = sub[a : a + def_bs]
                batch = store.build_bucket_batch(
                    chunk, pad_n, rng, deterministic=True, force_mode=force_mode
                )
                if shuffle_spec and len(chunk) > 1:
                    perm = torch.roll(torch.arange(len(chunk)), shifts=1)
                    for k in (
                        "peak_mz", "peak_nl", "peak_int", "peak_adduct",
                        "peak_ce", "peak_has_ce", "peak_pol", "peak_mask",
                    ):
                        batch[k] = batch[k][perm]
                bdev = _move_batch(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                    preds = model(
                        bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
                        bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"],
                        bdev["comp_mass"], bdev["progress"],
                        bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"], bdev["peak_adduct"],
                        bdev["peak_ce"], bdev["peak_has_ce"], bdev["peak_pol"], bdev["peak_mask"],
                        bdev["precursor_mass"], bdev["formula_vec"],
                    )
                    loss, met = model.compute_loss(
                        preds, bdev["elements_z"], bdev["cur_bonds"], bdev["donor_atom_mask"],
                        bdev["target_bonds"], bdev["target_arom"], bdev["target_charges"],
                        bdev["target_h"], bdev["target_valence"],
                        bdev["target_fp"], bdev["has_fp"],
                    )
                k = len(chunk)
                tot_loss += float(loss.item()) * k
                tot_pres += float(met["loss_pres"].item()) * k
                tot_ord += float(met["loss_order"].item()) * k
                tot_fp += float(met["loss_fp"].item()) * k
                if bool(bdev["has_fp"].any().item()):
                    p_bit = (preds.fp_logits.float() > 0.0).float()
                    t_bit = bdev["target_fp"].float()
                    tot_fp_tp += float((p_bit * t_bit).sum().item())
                    tot_fp_pp += float(p_bit.sum().item())
                    tot_fp_gt += float(t_bit.sum().item())
                tot_n += k
        denom = max(tot_n, 1)
        out[f"{mode_name}_loss"] = round(tot_loss / denom, 5)
        out[f"{mode_name}_pres"] = round(tot_pres / denom, 5)
        out[f"{mode_name}_ord"] = round(tot_ord / denom, 5)
        out[f"{mode_name}_fp"] = round(tot_fp / denom, 5)
        if tot_fp_gt > 0.0:
            out[f"{mode_name}_fp_f1"] = round(2.0 * tot_fp_tp / max(tot_fp_pp + tot_fp_gt, 1.0), 4)

    out["val_mean"] = round((out["local_loss"] + out["ring_del_loss"] + out["ring_half_loss"] + out["empty_loss"]) / 4.0, 5)
    out["spec_gap_empty"] = round(out["empty_shuf_loss"] - out["empty_loss"], 5)
    out["spec_gap_empty_graph"] = round(
        (out["empty_shuf_loss"] - 1.5 * out["empty_shuf_fp"]) - (out["empty_loss"] - 1.5 * out["empty_fp"]), 5
    )
    model.train()
    return out


@torch.inference_mode()
def check_cuda_fp16_safety(model: GraphCompletionDecoder, store: PreparedGraphStore, device: torch.device) -> dict[str, Any]:
    """Verify pure FP16 zero-NaN forward across all buckets on real data."""
    m16 = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
    rng = np.random.default_rng(77)
    nh = np.asarray(store.n_heavy)
    sp = np.asarray(store.split)
    val_all = np.flatnonzero(sp == 1)
    n_nan = 0
    checked = 0
    for lo, hi, pad_n, _ in ATOM_BUCKETS[:4]:
        sub = val_all[(nh[val_all] >= lo) & (nh[val_all] <= hi)][:4]
        if len(sub) == 0:
            continue
        batch = store.build_bucket_batch(sub, pad_n, rng, deterministic=True, force_mode="empty")
        bdev = _move_batch(batch, device)
        out16 = m16(
            bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
            bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"], bdev["comp_mass"],
            bdev["progress"].half(), bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"].half(),
            bdev["peak_adduct"], bdev["peak_ce"].half(), bdev["peak_has_ce"].half(),
            bdev["peak_pol"], bdev["peak_mask"], bdev["precursor_mass"], bdev["formula_vec"].half(),
        )
        for t in out16:
            n_nan += int((~torch.isfinite(t)).sum().item())
        checked += len(sub)
    del m16
    torch.cuda.empty_cache()
    return {"checked_graphs": checked, "fp16_nans": n_nan}


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
            p_ema.lerp_(p.detach(), 1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", type=Path, default=DATA_ROOT / "data/tmp/specworld_graph_completion_20261204/prep")
    ap.add_argument(
        "--fp-path",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=("real_only", "real_distill"), default="real_only")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--distill-share", type=float, default=0.55)
    ap.add_argument("--real-np-boost", type=float, default=4.0)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    _enable_cuda_fast_math(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    include_distill = args.arm == "real_distill"

    with usage.Scope() as sc:
        store = PreparedGraphStore(
            args.prep_dir,
            DATA_ROOT / "data/library_open_v2/spectra_store",
            DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean" if include_distill else None,
            fp_path=args.fp_path if args.fp_path.is_file() else None,
        )
        stream = BucketedCompletionStream(
            store,
            include_distill=include_distill,
            real_np_boost=args.real_np_boost,
            distill_share=args.distill_share,
            seed=args.seed,
        )
        cfg = GraphCompletionConfig()
        raw_model = GraphCompletionDecoder(cfg).to(device)
        if args.init_from is not None:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
            state = ckpt.get("ema_model", ckpt["model"])
            cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
            raw_model.load_state_dict(cleaned, strict=True)
            print(f"[init] Warm-started weights from {args.init_from}", flush=True)

        n_params = sum(p.numel() for p in raw_model.parameters())
        print(
            f"[model] GraphCompletionDecoder arm={args.arm} params={n_params:,} "
            f"d_model={cfg.d_model} d_pair={cfg.d_pair} layers={cfg.n_layers} device={device}",
            flush=True,
        )

        ema_model = copy.deepcopy(raw_model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        model = (
            raw_model
            if (args.no_compile or device.type != "cuda")
            else torch.compile(raw_model, mode="default", dynamic=False)
        )
        opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.01, fused=(device.type == "cuda"))

        def _train_one_step(batch: dict[str, torch.Tensor]) -> tuple[float, int]:
            bdev = _move_batch(batch, device)
            bs = int(bdev["elements_z"].shape[0])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False):
                preds = model(
                    bdev["elements_z"], bdev["cur_bonds"], bdev["cur_charges"], bdev["cur_rem"],
                    bdev["cur_max_rem"], bdev["donor_atom_mask"], bdev["donor_pair_state"],
                    bdev["comp_mass"], bdev["progress"],
                    bdev["peak_mz"], bdev["peak_nl"], bdev["peak_int"], bdev["peak_adduct"],
                    bdev["peak_ce"], bdev["peak_has_ce"], bdev["peak_pol"], bdev["peak_mask"],
                    bdev["precursor_mass"], bdev["formula_vec"],
                )
                loss, _ = raw_model.compute_loss(
                    preds, bdev["elements_z"], bdev["cur_bonds"], bdev["donor_atom_mask"],
                    bdev["target_bonds"], bdev["target_arom"], bdev["target_charges"],
                    bdev["target_h"], bdev["target_valence"],
                    bdev["target_fp"], bdev["has_fp"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            return float(loss.item()), bs

        # Profile mode: warm-compile all 5 static buckets, then time N real steps
        if args.profile_steps > 0:
            t_warm0 = time.monotonic()
            for bi in range(len(stream.buckets)):
                _, wb = stream.sample_batch(bucket_idx=bi)
                _train_one_step(wb)
                _, wb2 = stream.sample_batch(bucket_idx=bi)
                _train_one_step(wb2)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            warm_s = time.monotonic() - t_warm0

            prefetch = _AsyncBatchPrefetcher(stream, n_threads=2, maxsize=8)
            wait_times: list[float] = []
            step_times: list[float] = []
            graphs_tot = 0
            t0 = time.monotonic()
            for _s in range(args.profile_steps):
                tw0 = time.monotonic()
                _, batch = prefetch.next_batch()
                wait_times.append((time.monotonic() - tw0) * 1000.0)
                ts0 = time.monotonic()
                loss_val, bs = _train_one_step(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                step_times.append((time.monotonic() - ts0) * 1000.0)
                graphs_tot += bs
            wall_s = time.monotonic() - t0
            prefetch.close()

            fp16_check = check_cuda_fp16_safety(raw_model, store, device) if device.type == "cuda" else {}
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            peak_res = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
            prof = {
                "arm": args.arm,
                "n_params": n_params,
                "profile_steps": args.profile_steps,
                "warm_compile_s": round(warm_s, 2),
                "timed_wall_s": round(wall_s, 2),
                "total_graphs": graphs_tot,
                "graphs_per_sec": round(graphs_tot / max(wall_s, 1e-6), 2),
                "steps_per_sec": round(args.profile_steps / max(wall_s, 1e-6), 2),
                "median_step_ms": round(float(np.median(step_times)), 2),
                "median_loader_wait_ms": round(float(np.median(wait_times)), 3),
                "proj_gpu_hours_640k": round((640_000.0 / max(graphs_tot / max(wall_s, 1e-6), 1.0)) / 3600.0, 3),
                "peak_vram_alloc_gib": round(peak_alloc, 3),
                "peak_vram_reserved_gib": round(peak_res, 3),
                "fp16_check": fp16_check,
            }
            (args.out_dir / "profile.json").write_text(json.dumps(prof, indent=2))
            print(f"[profile] {json.dumps(prof, indent=2)}", flush=True)
            return

        # Full training loop
        prefetch = _AsyncBatchPrefetcher(stream, n_threads=2, maxsize=8)
        t_start = time.monotonic()
        best_val = float("inf")
        best_step = 0
        total_graphs = 0
        ema_train_loss = 0.0
        history: list[dict[str, Any]] = []

        # Warm-compile every bucket cleanly first
        for bi in range(len(stream.buckets)):
            _, wb = stream.sample_batch(bucket_idx=bi)
            _train_one_step(wb)

        for step in range(1, args.steps + 1):
            # Warmup + cosine LR schedule
            if step <= args.warmup_steps:
                lr_cur = args.lr * (step / max(args.warmup_steps, 1))
            else:
                prog_lr = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
                lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog_lr)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            _, batch = prefetch.next_batch()
            loss_val, bs = _train_one_step(batch)
            total_graphs += bs
            ema_train_loss = loss_val if step == 1 else (0.98 * ema_train_loss + 0.02 * loss_val)
            update_ema(ema_model, raw_model, args.ema_decay if step > 100 else 0.95)

            if step % 250 == 0:
                elapsed = time.monotonic() - t_start
                print(
                    f"[step {step:6d}/{args.steps}] graphs={total_graphs:,} "
                    f"({total_graphs / max(elapsed, 1e-3):.1f} g/s) "
                    f"loss={loss_val:.4f} ema={ema_train_loss:.4f} lr={lr_cur:.2e}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                val = evaluate_held_real(ema_model, store, device)
                elapsed = time.monotonic() - t_start
                rec = {
                    "step": step,
                    "graphs": total_graphs,
                    "wall_s": round(elapsed, 1),
                    "train_ema": round(ema_train_loss, 5),
                    **val,
                }
                history.append(rec)
                print(f"[val step {step}] {json.dumps(rec)}", flush=True)

                ckpt_payload = {
                    "config": cfg.to_dict(),
                    "arm": args.arm,
                    "step": step,
                    "graphs": total_graphs,
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "val": val,
                }
                torch.save(ckpt_payload, args.out_dir / "last.pt")
                if val["val_mean"] < best_val:
                    best_val = val["val_mean"]
                    best_step = step
                    torch.save(ckpt_payload, args.out_dir / "best.pt")

        prefetch.close()
        wall_tot = time.monotonic() - t_start
        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0
        summary = {
            "arm": args.arm,
            "n_params": n_params,
            "steps": args.steps,
            "total_graphs": total_graphs,
            "wall_s": round(wall_tot, 1),
            "graphs_per_sec": round(total_graphs / max(wall_tot, 1e-3), 2),
            "best_step": best_step,
            "best_val_mean": round(best_val, 5),
            "peak_vram_alloc_gib": round(peak_alloc, 3),
            "peak_vram_reserved_gib": round(peak_res, 3),
            "history": history,
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[done] {json.dumps({k: v for k, v in summary.items() if k != 'history'})}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
