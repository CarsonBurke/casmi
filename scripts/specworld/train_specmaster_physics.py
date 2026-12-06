"""Train & Micro-Profile SpecMaster-Physics v1 (Full-Corpus 306k library_open_v2 + Clean s3_fit).

Key GPU efficiency invariants:
- Async `FIRST_COMPLETED` pinned-memory prefetcher (zero `.item()` inner-loop GPU syncs).
- `bf16` autocast training with `torch.compile` optional (`--compile`).
- Stage-1 (`0..unfreeze_step`): frozen `Forward-v6b` Head-1; Stage-2 (`unfreeze_step..total_steps`):
  gently unfrozen `Forward-v6b` at `0.05x` LR + L2-SP regularization + anchored generative NLL.
- Supports `--profile-steps 100` for fast 100-step GPU telemetry (ms/step, loader_wait_ms, VRAM, NaNs)
  + FP16 chunked T4 VRAM check (`K=128, S=12, P=160`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from casmi.e2s.kpack import GatheredStore, PackedSpectra, PackedStore
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from casmi.specworld.specmaster_physics import (
    SpecMasterPhysicsConfig,
    SpecMasterPhysicsV1,
    compute_specmaster_loss,
)
from casmi.specworld.specmaster_physics_data import (
    AsyncBatchPrefetcher,
    FullCorpusIsomerBagSource,
    pack_specmaster_bags,
)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_frac: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def _update_ema(ema: SpecMasterPhysicsV1, model: SpecMasterPhysicsV1, decay: float) -> None:
    for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema.buffers(), model.buffers(), strict=True):
        b_ema.data.copy_(b.data)


def _check_fp16_t4_vram(
    model: SpecMasterPhysicsV1,
    device: torch.device,
    data_root: Path,
    chunk_k: int = 32,
) -> dict:
    """End-to-end ragged Head-1 + cross tower + slate duel FP16 VRAM check on a real heavy H1-k128 query."""
    import polars as pl

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cfg = model.cfg
    h1_in = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
    h1_b = pl.read_parquet(h1_in / "bags.parquet")
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
    # Pick the heaviest H1 bag (most scans & candidates)
    counts = h1_c.group_by("bag_id").len().sort("len", descending=True)
    heavy_bid = int(counts["bag_id"][0])
    row_b = h1_b.filter(pl.col("bag_id") == heavy_bid).row(0, named=True)
    c_rows = [int(x) for x in h1_c.filter(pl.col("bag_id") == heavy_bid)["row"].to_list()][:128]
    scans = [int(s) for s in row_b["spectra"]][: cfg.s_max]
    h1_ms = PackedStore(h1_in / "read-table/packed", sort_formulas=True)
    h1_sp = PackedSpectra.load(h1_in / "read-table/spectra")
    packed = pack_specmaster_bags(
        [{"bag_id": heavy_bid, "spectra": scans, "mol_rows": c_rows, "truth_idx": 0}],
        h1_ms,
        h1_sp,
        c_max=len(c_rows),
        s_max=cfg.s_max,
        p_max=cfg.p_max,
        hits=8,
        b_perm=0,
        denoise_mode=cfg.denoise_mode,
        pin=True,
    )
    batch = packed.to(device, non_blocking=True)
    was_train = model.training
    model.eval()
    t0 = time.monotonic()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        spec_out = model.spec_enc(batch.spec_bag, apply_ce_dropout=False)
        meta_ext = dict(batch.meta)
        meta_ext["peak_scan_local"] = batch.spec_bag["peak_scan_local"]
        atom_bk, av_bk, ll_fwd, e_pk, g_pk, pk_phys, phys_sum = model._score_head1_and_extract_peak_phys(
            batch.raw, batch.shape, spec_out, meta_ext, n_real_pairs=batch.n_real_pairs
        )
        out = model.forward_from_precomputed_physics(
            batch.spec_bag,
            atom_bk,
            av_bk,
            batch.meta["bag_c_valid"].bool(),
            ll_fwd,
            e_pk,
            g_pk,
            pk_phys,
            phys_sum,
            chunk_k=chunk_k,
        )
    torch.cuda.synchronize(device)
    wall_ms = (time.monotonic() - t0) * 1000.0
    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    n_nan = int((~torch.isfinite(out.s_total)).sum().item())
    if was_train:
        model.train()
    return {
        "heavy_bag_id": heavy_bid,
        "k": len(c_rows),
        "n_scans": len(scans),
        "chunk_k": chunk_k,
        "peak_vram_gib": round(peak_gib, 3),
        "wall_ms": round(wall_ms, 2),
        "n_nan": n_nan,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--index-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/specmaster_physics_v1_20261205/index"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/specworld/specmaster_physics_v1"))
    ap.add_argument("--fwd-ckpt", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--total-steps", type=int, default=12000)
    ap.add_argument("--max-steps-this-run", type=int, default=6000)
    ap.add_argument("--unfreeze-step", type=int, default=2000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--b-perm", type=int, default=2)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--max-scans", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head1-lr-mult", type=float, default=0.05)
    ap.add_argument("--l2sp-weight", type=float, default=1.5)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--p-libopen2", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    # 1. Load data stores (zero-copy mmap!)
    source = FullCorpusIsomerBagSource(
        args.index_dir,
        data_root=args.data_root,
        p_libopen2=args.p_libopen2,
        k_cands=args.k_cands,
        max_scans=args.max_scans,
        seed=args.seed,
    )
    mc = MolStore(mol_cache())
    # Collect all distinct mol_cache rows referenced by owners & hard rivals into one GatheredStore!
    all_mc = np.concatenate([source.owner_mc_row, source.hard_mc_rows.reshape(-1)])
    all_mc = np.unique(all_mc[all_mc >= 0])
    mc_to_local = np.full(int(all_mc.max()) + 1, -1, dtype=np.int64)
    mc_to_local[all_mc] = np.arange(len(all_mc), dtype=np.int64)
    lib2_mol_store = GatheredStore(mc, all_mc, sort_formulas=True)
    lib2_spectra = PackedSpectra.load(check_unsealed(args.data_root / "cache/forward_v6_libopen2_epoch_v1/packed_spectra"))

    s3_mol_store = PackedStore(check_unsealed(args.data_root / "tmp/iso_unified_20261124/switch-pack/packed"), sort_formulas=True)
    s3_spectra = PackedSpectra.load(check_unsealed(args.data_root / "e2s/kmine2/spectra"))
    source.load_s3_bags()

    # 2. Build model & warm-start from clean Forward-v6b
    cfg = SpecMasterPhysicsConfig()
    model = SpecMasterPhysicsV1(cfg).to(device)
    model.load_forward_v6b_warm_start(args.fwd_ckpt)
    head1_ref = model.head1_snapshot()
    ema = copy.deepcopy(model).eval()

    start_step = 0
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        ema.load_state_dict(ck.get("ema", ck["model"]), strict=True)
        start_step = int(ck.get("step", 0))
        print(f"Resumed from {args.resume} at step {start_step}", flush=True)

    # Set initial freeze/unfreeze state
    if start_step < args.unfreeze_step:
        model.freeze_head1()
    else:
        model.unfreeze_head1()

    # Separate param groups: [head1_params (0.05x LR), main_params (1.0x LR)]
    head1_ids = {id(p) for p in model.forward_v5.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in head1_ids]
    head1_params = list(model.forward_v5.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr, "weight_decay": args.wd},
            {"params": head1_params, "lr": args.lr * args.head1_lr_mult, "weight_decay": args.wd},
        ],
        betas=(0.9, 0.98),
        fused=(device.type == "cuda"),
    )
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])

    print(
        f"SpecMasterPhysicsV1 ready: {model.param_count():,} params | start_step={start_step} | "
        f"unfreeze_step={args.unfreeze_step} | total_steps={args.total_steps}",
        flush=True,
    )

    if args.compile and device.type == "cuda":
        # In-place `.compile(dynamic=True)` preserves exact checkpoint state_dict keys for strict resume!
        model.spec_enc.compile(dynamic=True)
        model.cross_tower.compile(dynamic=True)
        model.slate_duel.compile(dynamic=True)
        print("Enabled in-place .compile(dynamic=True) on spec_enc, cross_tower, slate_duel", flush=True)

    # Check end-to-end ragged FP16 T4 VRAM right away when profiling
    t4_check = None
    if args.profile_steps > 0 and device.type == "cuda":
        t4_check = _check_fp16_t4_vram(model, device, args.data_root, chunk_k=32)
        print("FP16 T4 RAGGED E2E VRAM CHECK (real heavy H1-k128):", json.dumps(t4_check), flush=True)

    # 3. Async FIRST_COMPLETED pinned prefetcher (80% library_open_v2 + 20% clean s3_fit)
    def _make_batch(step_id: int, rng: np.random.Generator):
        use_lib2 = rng.random() < args.p_libopen2
        if use_lib2:
            bags = source.sample_libopen2_batch(args.batch_size, rng)
            # Remap mol_cache rows -> GatheredStore local indices
            for b in bags:
                b["mol_rows"] = [int(mc_to_local[r]) for r in b["mol_rows"]]
            return pack_specmaster_bags(
                bags,
                lib2_mol_store,
                lib2_spectra,
                c_max=args.k_cands,
                s_max=cfg.s_max,
                p_max=cfg.p_max,
                hits=8,
                b_perm=args.b_perm,
                denoise_mode=cfg.denoise_mode,
                pin=(device.type == "cuda"),
                rng=rng,
            )
        else:
            bags = source.sample_s3_batch(args.batch_size, rng)
            return pack_specmaster_bags(
                bags,
                s3_mol_store,
                s3_spectra,
                c_max=args.k_cands,
                s_max=cfg.s_max,
                p_max=cfg.p_max,
                hits=8,
                b_perm=args.b_perm,
                denoise_mode=cfg.denoise_mode,
                pin=(device.type == "cuda"),
                rng=rng,
            )

    prefetcher = AsyncBatchPrefetcher(
        _make_batch,
        num_workers=args.workers,
        max_inflight=args.workers * 2,
        seed=args.seed + start_step * 31,
    )
    prefetcher.start()

    target_steps = (
        min(args.total_steps, start_step + args.profile_steps)
        if args.profile_steps > 0
        else min(args.total_steps, start_step + args.max_steps_this_run)
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    loader_waits_ms: list[float] = []
    step_times_ms: list[float] = []
    log_buf = {k: torch.zeros((), device=device) for k in ("loss", "loss_list", "loss_cross", "loss_recip", "loss_swap", "loss_nll", "loss_ce_aux")}
    log_n = 0
    nan_steps = 0
    t_run0 = time.monotonic()

    try:
        for step in range(start_step, target_steps):
            # Transition Stage-1 -> Stage-2 at unfreeze_step
            if step == args.unfreeze_step and model._head1_frozen:
                model.unfreeze_head1()
                print(f"[step {step}] Stage-2: Gently unfroze Forward-v6b Head-1 at {args.head1_lr_mult}x LR + L2-SP + Anchored NLL", flush=True)

            t_wait0 = time.monotonic()
            batch_cpu = prefetcher.next_batch()
            loader_waits_ms.append((time.monotonic() - t_wait0) * 1000.0)

            t_st0 = time.monotonic()
            batch = batch_cpu.to(device, non_blocking=True)

            lr_main = _cosine_lr(step, args.total_steps, args.warmup_steps, args.lr)
            opt.param_groups[0]["lr"] = lr_main
            opt.param_groups[1]["lr"] = lr_main * args.head1_lr_mult

            opt.zero_grad(set_to_none=True)
            stage2_active = not model._head1_frozen
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    batch.raw,
                    batch.shape,
                    batch.spec_bag,
                    batch.meta,
                    apply_ce_dropout=True,
                    n_real_pairs=batch.n_real_pairs,
                )
                losses = compute_specmaster_loss(
                    out,
                    batch.meta,
                    batch.spec_bag,
                    model.log_temp,
                    anchor_nll_active=stage2_active,
                )
                total_loss = losses["loss"]
                if stage2_active and args.l2sp_weight > 0.0:
                    total_loss = total_loss + args.l2sp_weight * model.l2_sp_loss(head1_ref)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            _update_ema(ema, model, args.ema_decay)

            # Accumulate telemetry on GPU (ZERO per-step `.item()` syncs!)
            for k in log_buf:
                log_buf[k] = log_buf[k] + losses[k].detach()
            log_n += 1
            step_times_ms.append((time.monotonic() - t_st0) * 1000.0)

            if (step + 1) % args.log_every == 0 or (step + 1) == target_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                vals = {k: float((v / max(1, log_n)).item()) for k, v in log_buf.items()}
                if not math.isfinite(vals["loss"]):
                    nan_steps += 1
                p50_st = float(np.median(step_times_ms[-args.log_every :]))
                p50_ld = float(np.median(loader_waits_ms[-args.log_every :]))
                vram_g = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"step={step+1:5d}/{args.total_steps} lr={lr_main:.2e} "
                    f"loss={vals['loss']:.4f} list={vals['loss_list']:.4f} cross={vals['loss_cross']:.4f} "
                    f"recip={vals['loss_recip']:.4f} swap={vals['loss_swap']:.4f} nll={vals['loss_nll']:.4f} "
                    f"ce={vals['loss_ce_aux']:.4f} st_p50={p50_st:.1f}ms ld_p50={p50_ld:.2f}ms vram={vram_g:.2f}G",
                    flush=True,
                )
                for k in log_buf:
                    log_buf[k].zero_()
                log_n = 0

            if args.profile_steps == 0 and ((step + 1) % args.save_every == 0 or (step + 1) == target_steps):
                ckpt_path = args.out_dir / f"ckpt_step{step+1}.pt"
                payload = {
                    "step": step + 1,
                    "config": cfg.__dict__,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "audit": source.manifest["audit"],
                }
                torch.save(payload, ckpt_path)
                torch.save({"step": step + 1, "config": cfg.__dict__, "model": ema.state_dict(), "audit": source.manifest["audit"]}, args.out_dir / "ema_latest.pt")
                print(f"Saved checkpoint: {ckpt_path}", flush=True)
    finally:
        prefetcher.close()

    wall_s = time.monotonic() - t_run0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    summary = {
        "steps_run": int(target_steps - start_step),
        "start_step": int(start_step),
        "end_step": int(target_steps),
        "wall_s": round(wall_s, 2),
        "step_p50_ms": round(float(np.median(step_times_ms)), 2) if step_times_ms else 0.0,
        "loader_wait_p50_ms": round(float(np.median(loader_waits_ms)), 2) if loader_waits_ms else 0.0,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "nan_steps": int(nan_steps),
        "param_count": int(model.param_count()),
        "t4_fp16_check": t4_check,
    }
    report_name = "profile_report.json" if args.profile_steps > 0 else "train_summary.json"
    (args.out_dir / report_name).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"SUMMARY ({report_name}):", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
