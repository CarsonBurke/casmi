"""Pinpoint exact CUDA kernel breakdown of IsoFormer Stage 2 forward, backward, clip_grad_norm, and NorMuon step."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

from casmi.batchbuf import views
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.forward.train import hidden_matrices
from casmi.isoformer.backbone import extract_backbone, load_frozen_omni
from casmi.isoformer.data import (
    KMINE2,
    KSEL,
    adduct_carrier_array,
    build_peak_bag,
    load_kmine2_splits,
    transfer_precomputed,
)
from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.model import IsoFormer
from casmi.isoformer.train import (
    TrainConfig,
    UnitBatchDataset,
    _build_model_cfg,
    _load_or_pack_plan,
)
from casmi.training import make_optimizers

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "data/tmp/gemini_20261124/stage2"


def main() -> None:
    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda")
    require_fp32_matmul(device)

    cfg = TrainConfig(
        lists_path=str(STAGE2 / "lists_s2.parquet"),
        edges_path=str(STAGE2 / "edges_s2.npz"),
        plan_cache=str(STAGE2 / "plan_s2_e3_u2.pt"),
        rebalance=True,
        comparative=True,
        d_model=256,
        n_heads=8,
        cross_heads=8,
        graph_adapter_layers=2,
        graph_adapter_ffn_mult=4,
        init_graph_adapter_from_backbone=True,
        graph_adapter_lr_scale=0.25,
        l2_sp_weight=1e-2,
        frag_atom_bind=True,
        row_context=True,
        anchor_bb_log_rho=True,
        use_subformula_ann=True,
        cand_struct_bias=True,
        hard_aux_weight=0.5,
        p_max=160,
        compile=True,
        epochs=3,
    )
    splits = load_kmine2_splits(
        KMINE2, KSEL, n_val_groups=cfg.n_val_groups, seed=cfg.seed,
        lists_path=Path(cfg.lists_path), edges_path=Path(cfg.edges_path),
    )
    _, train_epochs = _load_or_pack_plan(splits, cfg)
    us, shapes, bucket = train_epochs[0]
    layouts = [sh.layout()[0] for sh in shapes]

    backbone = load_frozen_omni(Path(cfg.backbone_ckpt), device)
    model = IsoFormer(_build_model_cfg(cfg, backbone)).to(device)
    model.graph_adapter.load_from_omni(backbone)
    model.compile_hot_blocks()
    lr_scale = {id(p): cfg.graph_adapter_lr_scale for p in model.graph_adapter.parameters()}
    opts = make_optimizers(model, hidden_matrices(model), cfg, lr_scale=lr_scale)
    carrier = adduct_carrier_array(backbone)
    ds = UnitBatchDataset(
        splits.store, splits.spectra, shapes, bucket, splits.g_train, splits.lists_train, us, splits.raw_peaks, 0,
        p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=cfg.peak_dropout, compute_ann=True, adduct_carrier=carrier,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=1, prefetch_factor=4, pin_memory=True)

    # Warmup 8 steps + measure separate backward / clip / opt.step + torch.profiler on steps 12..15
    it = iter(loader)
    t_bwd, t_clip, t_opt, t_fwd, t_bb = [], [], [], [], []
    for step in range(18):
        b_id, buf_cpu, pre_cpu = next(it)
        b_id = int(b_id)
        sh = shapes[b_id]
        dev_buf = buf_cpu.to(device, non_blocking=True)
        pre = transfer_precomputed(pre_cpu, device)
        v = views(dev_buf, layouts[b_id])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb = extract_backbone(backbone, v, sh, cfg.hits)
            bag, u = build_peak_bag(v, bb, sh, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k, hard_k=cfg.hard_k,
                                    peak_dropout=cfg.peak_dropout, compute_ann=True, pre=pre)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        prof_ctx = profile(activities=[ProfilerActivity.CUDA], record_shapes=False) if step == 14 else None
        if prof_ctx is not None:
            prof_ctx.__enter__()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(bb, bag)
        U, K, C = sh.units, sh.members, sh.cands
        hc = bag.hard_cols.view(U, K, C)[:, 0, :]
        loss = isoformer_loss(
            out.ll_weighted.view(U, K, C), out.w_eff.view(U, K, C), out.r_iso.view(U, K, C), u,
            gauge_weight=0.05, hard_cols=hc, hard_aux_weight=cfg.hard_aux_weight,
        )
        total = loss.total + cfg.l2_sp_weight * model.l2_sp_loss()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        total.backward()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if prof_ctx is not None:
            prof_ctx.__exit__(None, None, None)
            print("=== TOP 25 CUDA KERNELS (FWD + BWD on step 14) ===", flush=True)
            print(prof_ctx.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t5 = time.perf_counter()
        if step >= 8:
            t_bb.append((t1 - t0) * 1000)
            t_fwd.append((t2 - t1) * 1000)
            t_bwd.append((t3 - t2) * 1000)
            t_clip.append((t4 - t3) * 1000)
            t_opt.append((t5 - t4) * 1000)

    import numpy as np
    print(
        f"MEDIANS (steps 8..17): bb={np.median(t_bb):.1f}ms fwd={np.median(t_fwd):.1f}ms "
        f"bwd_only={np.median(t_bwd):.1f}ms clip={np.median(t_clip):.1f}ms opt_step={np.median(t_opt):.1f}ms "
        f"vram_alloc={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
