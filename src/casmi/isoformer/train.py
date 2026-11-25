"""IsoFormer Stage 1 trainer & profiler (frozen omni-kin2 backbone, leak-safe kmine2 group units).

Commands:
    python -m casmi.isoformer.train profile --comparative 0 --steps 20
    python -m casmi.isoformer.train train --run-dir runs/isoformer/stage1-1a --comparative 0 --epochs 2
    python -m casmi.isoformer.train train --run-dir runs/isoformer/stage1-1b --comparative 1 --epochs 2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.forward.train import hidden_matrices
from casmi.isoformer.backbone import extract_backbone, load_frozen_omni
from casmi.isoformer.checkpoint import load_checkpoint, row_context_metadata
from casmi.isoformer.data import (
    KMINE2,
    KSEL,
    ROOT,
    PrecomputedBagCPU,
    adduct_carrier_array,
    build_peak_bag,
    load_kmine2_splits,
    pack_unit_batches,
    precompute_peak_bag_cpu,
    transfer_precomputed,
)
from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape
from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale

DEFAULT_CKPT = ROOT / "runs/omni/ladder/omni-kin2/ema_2822.pt"
EMPTY_NLL = (np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64))


@dataclass
class TrainConfig:
    run_dir: str = "runs/isoformer/stage1-1a"
    backbone_ckpt: str = str(DEFAULT_CKPT)
    groups: str = str(KMINE2)
    sel: str = str(KSEL)
    lists_path: str = ""
    edges_path: str = ""
    rebalance: bool = False
    comparative: bool = False
    d_model: int = 192
    n_heads: int = 6
    cross_heads: int = 0  # 0 => match n_heads
    q_layers: int = 3
    ax_layers: int = 3
    ffn_mult: int = 2
    graph_adapter_layers: int = 1
    graph_adapter_ffn_mult: int = 2
    init_graph_adapter_from_backbone: bool = False
    graph_adapter_lr_scale: float = 0.25
    l2_sp_weight: float = 0.0
    frag_atom_bind: bool = False
    row_context: bool = False
    anchor_bb_log_rho: bool = False
    use_subformula_ann: bool = False
    cand_struct_bias: bool = False
    compile: bool = False
    ctx_k: int = 32
    hard_k: int = 8
    hard_aux_weight: float = 0.0
    p_max: int = 256
    s_max: int = 12
    scan_sat: float = 8.0
    dropout: float = 0.1
    peak_dropout: float = 0.10
    grad_checkpoint: bool = False
    epochs: int = 2
    max_units: int = 2
    grad_accum: int = 2
    rank_pairs: int = 1_500_000
    n_val_groups: int = 500
    seed: int = 0
    optimizer: str = "normuon"
    lr: float = 3e-4
    muon_lr: float = 3e-3
    weight_decay: float = 0.02
    muon_wd: float = 0.02
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.08
    max_grad_norm: float = 1.0
    qce_weight: float = 1.0
    gauge_share: float = 0.01  # auto-sized at step 0 from L0 unless gauge_weight > 0
    gauge_weight: float = 0.0
    ema_epochs: float = 0.25
    val_every_steps: int = 0  # 0 => twice per epoch
    log_every: int = 50
    workers: int = 4
    hits: int = 16
    schedule: str = "cosine"
    stop_after_sec: float = 0.0
    plan_cache: str = ""
    resume: str = ""
    assert_no_edge_overflow: bool = False


def _epoch_batch_order(g, ct, us: odata.UnitStream, *, rebalance: bool, seed: int) -> np.ndarray:
    """Return micro-batch index order for one epoch; when `rebalance=True`, give heavy public batches (>=32 atoms) 2x exposure."""
    n_batches = len(us.ends)
    base = np.arange(n_batches, dtype=np.int64)
    if not rebalance or n_batches == 0:
        return base
    starts = np.r_[0, us.ends[:-1]]
    heavy_batches: list[int] = []
    has_e180 = hasattr(g, "e180")
    for b_idx in range(n_batches):
        u_a, u_e = int(starts[b_idx]), int(us.ends[b_idx])
        is_heavy_pub = False
        for u_i in range(u_a, u_e):
            m0 = int(us.member[us.m_off[u_i]])
            is_pub = (not bool(g.e180[m0])) if has_e180 else True
            if is_pub and int(ct.atoms[g.row[m0]]) >= 32:
                is_heavy_pub = True
                break
        if is_heavy_pub:
            heavy_batches.append(b_idx)
    if not heavy_batches:
        return base
    order = np.concatenate([base, np.asarray(heavy_batches, dtype=np.int64)])
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    return order


def _load_or_pack_plan(splits, cfg: TrainConfig):
    """Load pre-packed train/val UnitStreams + bucket shapes from `cfg.plan_cache` if present, else pack & save."""
    cache_path = Path(cfg.plan_cache) if cfg.plan_cache else None
    if cache_path is not None and cache_path.exists():
        ck = torch.load(cache_path, map_location="cpu", weights_only=False)
        def _norm_p(p: str) -> str:
            return str(Path(p).resolve()) if p else ""

        if (
            ck.get("epochs", 0) >= cfg.epochs
            and ck.get("max_units") == cfg.max_units
            and ck.get("rank_pairs") == cfg.rank_pairs
            and ck.get("seed") == cfg.seed
            and ck.get("rebalance", False) == cfg.rebalance
            and _norm_p(ck.get("lists_path", "")) == _norm_p(cfg.lists_path)
        ):
            print(f"Loaded cached unit plan ({cfg.epochs}/{ck['epochs']} epochs) from {cache_path}", flush=True)
            return ck["val_pack"], ck["train_epochs"][: cfg.epochs]

    val_pack = pack_unit_batches(
        splits.g_val,
        splits.lists_val,
        splits.ct,
        epoch=0,
        seed=cfg.seed + 1000,
        max_units=cfg.max_units,
        rank_pairs=cfg.rank_pairs,
        delete_share=0.0,
        rebalance=False,
    )
    train_epochs = [
        pack_unit_batches(
            splits.g_train,
            splits.lists_train,
            splits.ct,
            epoch=ep,
            seed=cfg.seed,
            max_units=cfg.max_units,
            rank_pairs=cfg.rank_pairs,
            rebalance=cfg.rebalance,
        )
        for ep in range(cfg.epochs)
    ]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_atomic(
            {
                "epochs": cfg.epochs,
                "max_units": cfg.max_units,
                "rank_pairs": cfg.rank_pairs,
                "seed": cfg.seed,
                "rebalance": cfg.rebalance,
                "lists_path": cfg.lists_path,
                "val_pack": val_pack,
                "train_epochs": train_epochs,
            },
            cache_path,
        )
        print(f"Saved cached unit plan to {cache_path}", flush=True)
    return val_pack, train_epochs


def shuffle_unit_stream_candidates(us: odata.UnitStream, rng: np.random.Generator) -> odata.UnitStream:
    """Randomly permute candidate columns within each unit of `us` and remap `truth` accordingly.

    Eliminates `odata.Lists` truth-at-column-0 ordering during training/validation so no block can learn
    a position-0 or `mol_idx == 0` shortcut even in principle.
    """
    n_u = len(us)
    if n_u == 0:
        return us
    new_col = us.col.copy()
    new_truth = us.truth.copy()
    for u in range(n_u):
        c0, c1 = int(us.c_off[u]), int(us.c_off[u + 1])
        n_c = c1 - c0
        if n_c <= 1:
            continue
        perm = rng.permutation(n_c)
        new_col[c0:c1] = us.col[c0:c1][perm]
        inv = np.empty(n_c, dtype=np.int64)
        inv[perm] = np.arange(n_c, dtype=np.int64)
        m0, m1 = int(us.m_off[u]), int(us.m_off[u + 1])
        new_truth[m0:m1] = inv[us.truth[m0:m1]]
    return odata.UnitStream(
        us.group,
        us.m_off,
        us.member,
        new_truth,
        us.deleted,
        us.spec_off,
        us.spec,
        us.c_off,
        new_col,
        us.ends,
    )


class UnitBatchDataset(Dataset):
    """Collates one packed `UnitStream` batch into its tight bucketed `OmniShape` AND precomputes PeakBag + Numba
    subformula annotations inside background DataLoader workers (zero main-thread CPU/sync stalls)."""

    def __init__(
        self,
        store,
        spectra,
        shapes: tuple[OmniShape, ...],
        bucket: np.ndarray,
        g,
        lists: odata.Lists,
        us: odata.UnitStream,
        raw_peaks: np.ndarray,
        seed: int = 0,
        batch_order: np.ndarray | None = None,
        *,
        p_max: int = 256,
        s_max: int = 12,
        peak_dropout: float = 0.0,
        compute_ann: bool = False,
        adduct_carrier: np.ndarray | None = None,
        shuffle_cands: bool = True,
    ):
        self.shapes = shapes
        self.layouts = [sh.layout()[0] for sh in shapes]
        self.collators = [
            odata.OmniCollator(store, spectra, sh, g, lists, raw_peaks=raw_peaks, dropout=0.0, seed=seed)
            for sh in shapes
        ]
        self.bucket = bucket
        self.us = us
        self.order = np.arange(len(us.ends), dtype=np.int64) if batch_order is None else batch_order
        self.n = len(self.order)
        self.seed = seed
        self.shuffle_cands = shuffle_cands
        self.p_max = p_max
        self.s_max = s_max
        self.peak_dropout = peak_dropout
        self.compute_ann = compute_ann
        self.adduct_carrier = adduct_carrier

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, PrecomputedBagCPU]:
        b_idx = int(self.order[idx])
        b = int(self.bucket[b_idx])
        us_b = self.us.batch(b_idx)
        if self.shuffle_cands:
            us_b = shuffle_unit_stream_candidates(us_b, np.random.default_rng((self.seed, idx, b_idx)))
        buf = self.collators[b](EMPTY_NLL, us_b, step=idx)["buf"]
        pre = precompute_peak_bag_cpu(
            buf,
            self.shapes[b],
            p_max=self.p_max,
            s_max=self.s_max,
            peak_dropout=self.peak_dropout,
            compute_ann=self.compute_ann,
            adduct_carrier=self.adduct_carrier,
            layout=self.layouts[b],
        )
        if (idx & 63) == 63:
            release_random()
        return b, buf, pre


class _BatchPrefetcher:
    """Overlaps pinned-host -> GPU async H2D transfers on a dedicated CUDA stream with the current step's compute."""

    def __init__(self, loader, device: torch.device):
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _to_device(self, item: tuple[int, torch.Tensor, PrecomputedBagCPU]):
        b_id, buf, pre = item
        return int(b_id), buf.to(self.device, non_blocking=True), transfer_precomputed(pre, self.device)

    def __iter__(self):
        it = iter(self.loader)
        if self.stream is None:
            for item in it:
                yield self._to_device(item)
            return
        try:
            first = next(it)
        except StopIteration:
            return
        with torch.cuda.stream(self.stream):
            nxt = self._to_device(first)
        def _record(item):
            cs = torch.cuda.current_stream(self.device)
            item[1].record_stream(cs)
            for t in item[2]:
                if isinstance(t, torch.Tensor):
                    t.record_stream(cs)

        for item in it:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            cur = nxt
            _record(cur)
            with torch.cuda.stream(self.stream):
                nxt = self._to_device(item)
            yield cur
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        _record(nxt)
        yield nxt


def _dev_buf_to_views(dev_buf: torch.Tensor, layout: dict) -> dict[str, torch.Tensor]:
    return views(dev_buf, layout)


@torch.no_grad()
def evaluate_val(
    backbone,
    model: IsoFormer,
    val_loader: DataLoader,
    val_shapes: tuple[OmniShape, ...],
    cfg: TrainConfig,
    device: torch.device,
    gauge_weight: float,
) -> dict[str, float]:
    model.eval()
    val_layouts = [sh.layout()[0] for sh in val_shapes]
    totals = {"ce": 0.0, "qce": 0.0, "raw_ce": 0.0, "gauge": 0.0, "gauge_spread": 0.0, "top1": 0.0, "raw_top1": 0.0, "units": 0.0}
    base_top1 = 0.0
    for b_id, dev_buf, pre in _BatchPrefetcher(val_loader, device):
        val_shape = val_shapes[b_id]
        v = _dev_buf_to_views(dev_buf, val_layouts[b_id])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bb = extract_backbone(backbone, v, val_shape, cfg.hits)
            bag, u = build_peak_bag(
                v,
                bb,
                val_shape,
                p_max=cfg.p_max,
                s_max=cfg.s_max,
                ctx_k=cfg.ctx_k,
                hard_k=cfg.hard_k,
                peak_dropout=0.0,
                compute_ann=cfg.use_subformula_ann,
                pre=pre,
            )
            out = model(bb, bag)
        U, K, C = val_shape.units, val_shape.members, val_shape.cands
        hc = bag.hard_cols.view(U, K, C)[:, 0, :] if bag.hard_cols is not None else None
        loss_out = isoformer_loss(
            out.ll_weighted.view(U, K, C),
            out.w_eff.view(U, K, C),
            out.r_iso.view(U, K, C),
            u,
            qce_weight=cfg.qce_weight,
            gauge_weight=gauge_weight,
            hard_cols=hc,
            hard_aux_weight=cfg.hard_aux_weight,
        )
        n_u = float(loss_out.units.item())
        totals["units"] += n_u
        totals["ce"] += float(loss_out.ce.item()) * n_u
        totals["qce"] += float(loss_out.qce.item()) * n_u
        totals["raw_ce"] += float(loss_out.raw_ce.item()) * n_u
        totals["gauge"] += float(loss_out.gauge.item()) * n_u
        totals["gauge_spread"] += float(loss_out.gauge_spread.item()) * n_u
        totals["top1"] += float(loss_out.top1.item())
        totals["raw_top1"] += float(loss_out.raw_top1.item())
        ll_raw = out.ll_weighted.view(U, K, C) + u.logw[:, None, :]
        two = (u.k >= 2)[:, None] & u.member
        best_base = torch.where(u.live, ll_raw, -torch.inf).argmax(-1)
        base_top1 += float((two & (best_base == u.truth)).sum().item())
    model.train()
    n = max(totals["units"], 1.0)
    return {
        "val_ce": totals["ce"] / n,
        "val_qce": totals["qce"] / n,
        "val_raw_ce": totals["raw_ce"] / n,
        "val_gauge": totals["gauge"] / n,
        "val_gauge_spread": totals["gauge_spread"] / n,
        "val_top1": totals["top1"] / n,
        "val_raw_top1": totals["raw_top1"] / n,
        "val_base_raw_top1": base_top1 / n,
        "val_units": n,
    }


def _build_model_cfg(cfg: TrainConfig, backbone) -> IsoFormerConfig:
    return IsoFormerConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        cross_heads=cfg.cross_heads or cfg.n_heads,
        q_layers=cfg.q_layers,
        ax_layers=cfg.ax_layers,
        ffn_mult=cfg.ffn_mult,
        d_mol=backbone.cfg.model.d_model,
        d_row=backbone.cfg.d_row,
        n_adducts=backbone.cfg.model.n_adducts,
        graph_adapter_layers=cfg.graph_adapter_layers,
        graph_adapter_ffn_mult=cfg.graph_adapter_ffn_mult,
        comparative=cfg.comparative,
        ctx_k=cfg.ctx_k,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        scan_sat=cfg.scan_sat,
        dropout=cfg.dropout,
        grad_checkpoint=cfg.grad_checkpoint,
        frag_atom_bind=cfg.frag_atom_bind,
        row_context=cfg.row_context,
        anchor_bb_log_rho=cfg.anchor_bb_log_rho,
        use_subformula_ann=cfg.use_subformula_ann,
        cand_struct_bias=cfg.cand_struct_bias,
    )


def run_profile(cfg: TrainConfig, steps: int = 20) -> None:
    """Measure exact per-step latency, loader wait, peak VRAM, and peak host RSS on real kmine2 batches."""
    import resource

    row_context_metadata(cfg.row_context)
    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)
    t0 = time.perf_counter()
    splits = load_kmine2_splits(
        Path(cfg.groups),
        Path(cfg.sel),
        n_val_groups=cfg.n_val_groups,
        seed=cfg.seed,
        lists_path=Path(cfg.lists_path) if cfg.lists_path else None,
        edges_path=Path(cfg.edges_path) if cfg.edges_path else None,
    )
    if cfg.plan_cache and Path(cfg.plan_cache).exists():
        _, train_epochs = _load_or_pack_plan(splits, cfg)
        us, shapes, bucket = train_epochs[0]
    else:
        us, shapes, bucket = pack_unit_batches(
            splits.g_train,
            splits.lists_train,
            splits.ct,
            epoch=0,
            seed=cfg.seed,
            max_units=cfg.max_units,
            rank_pairs=cfg.rank_pairs,
            rebalance=cfg.rebalance,
        )
    print(f"Loaded kmine2 + packed {len(us)} units into {len(us.ends)} micro-batches in {time.perf_counter()-t0:.1f}s", flush=True)
    for bi, sh in enumerate(shapes):
        cnt = int((bucket == bi).sum())
        print(f"  bucket {bi} ({cnt} batches): rows={sh.rows} chunks={sh.chunks} inst={sh.spectra} edges={sh.edges}", flush=True)

    backbone = load_frozen_omni(Path(cfg.backbone_ckpt), device)
    mcfg = _build_model_cfg(cfg, backbone)
    model = IsoFormer(mcfg).to(device)
    if cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None:
        model.graph_adapter.load_from_omni(backbone)
    if cfg.compile and device.type == "cuda":
        model.compile_hot_blocks()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"IsoFormer comparative={cfg.comparative} params={n_params:,}", flush=True)
    lr_scale = (
        {id(p): cfg.graph_adapter_lr_scale for p in model.graph_adapter.parameters()}
        if (cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None)
        else None
    )
    opts = make_optimizers(model, hidden_matrices(model), cfg, lr_scale=lr_scale)

    workers = min(cfg.workers, max(1, grant() - 1))
    carrier = adduct_carrier_array(backbone) if cfg.use_subformula_ann else None
    ds = UnitBatchDataset(
        splits.store,
        splits.spectra,
        shapes,
        bucket,
        splits.g_train,
        splits.lists_train,
        us,
        splits.raw_peaks,
        cfg.seed,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        peak_dropout=cfg.peak_dropout,
        compute_ann=cfg.use_subformula_ann,
        adduct_carrier=carrier,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None, pin_memory=(device.type == "cuda"))
    layouts = [sh.layout()[0] for sh in shapes]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_ms: list[float] = []
    wall_ms: list[float] = []
    bb_ms: list[float] = []
    fwd_ms: list[float] = []
    bwd_ms: list[float] = []
    t_prev_end = time.perf_counter()
    for idx, (b_id, dev_buf, pre) in enumerate(_BatchPrefetcher(loader, device)):
        if idx >= steps:
            break
        shape = shapes[b_id]
        t_start = time.perf_counter()
        v = _dev_buf_to_views(dev_buf, layouts[b_id])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_bb0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bb = extract_backbone(backbone, v, shape, cfg.hits)
            bag, u = build_peak_bag(
                v,
                bb,
                shape,
                p_max=cfg.p_max,
                s_max=cfg.s_max,
                ctx_k=cfg.ctx_k,
                hard_k=cfg.hard_k,
                peak_dropout=cfg.peak_dropout,
                compute_ann=cfg.use_subformula_ann,
                pre=pre,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_fwd0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(bb, bag)
        U, K, C = shape.units, shape.members, shape.cands
        hc = bag.hard_cols.view(U, K, C)[:, 0, :] if bag.hard_cols is not None else None
        loss = isoformer_loss(
            out.ll_weighted.view(U, K, C),
            out.w_eff.view(U, K, C),
            out.r_iso.view(U, K, C),
            u,
            gauge_weight=0.05,
            hard_cols=hc,
            hard_aux_weight=cfg.hard_aux_weight,
        )
        total_loss = loss.total + (cfg.l2_sp_weight * model.l2_sp_loss() if cfg.l2_sp_weight > 0.0 else 0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_bwd0 = time.perf_counter()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        if idx >= 5:  # exclude compile warmup steps
            step_ms.append((t_end - t_start) * 1000.0)
            wall_ms.append((t_end - t_prev_end) * 1000.0)
            bb_ms.append((t_fwd0 - t_bb0) * 1000.0)
            fwd_ms.append((t_bwd0 - t_fwd0) * 1000.0)
            bwd_ms.append((t_end - t_bwd0) * 1000.0)
        t_prev_end = t_end
        if idx in (0, 4, 9, steps - 1):
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"step {idx}: total={(t_end-t_start)*1000:.1f}ms (bb={(t_fwd0-t_bb0)*1000:.1f}ms "
                f"fwd={(t_bwd0-t_fwd0)*1000:.1f}ms bwd={(t_end-t_bwd0)*1000:.1f}ms) "
                f"P={bag.mz.shape[1]} E={int(bb.table.n.item())} loss={loss.total.item():.4f} vram={vram:.2f}GiB",
                flush=True,
            )

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    med_ms = float(np.median(step_ms)) if step_ms else 0.0
    med_wall_ms = float(np.median(wall_ms)) if wall_ms else 0.0
    est_epoch_min = (med_wall_ms * len(us.ends) / 1000.0) / 60.0
    summary = {
        "comparative": cfg.comparative,
        "params": n_params,
        "micro_batches_per_epoch": len(us.ends),
        "median_step_ms": round(med_ms, 2),
        "median_wall_ms": round(med_wall_ms, 2),
        "median_bb_ms": round(float(np.median(bb_ms)), 2) if bb_ms else 0.0,
        "median_fwd_ms": round(float(np.median(fwd_ms)), 2) if fwd_ms else 0.0,
        "median_bwd_ms": round(float(np.median(bwd_ms)), 2) if bwd_ms else 0.0,
        "est_epoch_min": round(est_epoch_min, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "peak_rss_gib_self": round(peak_rss, 3),
    }
    print("PROFILE SUMMARY:", json.dumps(summary), flush=True)


def run_train(cfg: TrainConfig) -> None:
    checkpoint_metadata = row_context_metadata(cfg.row_context)
    rck = load_checkpoint(Path(cfg.resume)) if cfg.resume else None
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    t_start_wall = time.monotonic()
    splits = load_kmine2_splits(
        Path(cfg.groups),
        Path(cfg.sel),
        n_val_groups=cfg.n_val_groups,
        seed=cfg.seed,
        lists_path=Path(cfg.lists_path) if cfg.lists_path else None,
        edges_path=Path(cfg.edges_path) if cfg.edges_path else None,
    )
    (val_us, val_shapes, val_bucket), train_epochs = _load_or_pack_plan(splits, cfg)
    epoch_orders = [
        _epoch_batch_order(splits.g_train, splits.ct, us, rebalance=cfg.rebalance, seed=cfg.seed + ep * 17)
        for ep, (us, _, _) in enumerate(train_epochs)
    ]
    total_micro = sum(len(o) for o in epoch_orders)
    total_steps = max(1, total_micro // cfg.grad_accum)
    steps_per_epoch = max(1, len(epoch_orders[0]) // cfg.grad_accum)
    warmup_steps = max(10, int(total_steps * cfg.warmup_frac))
    val_every = cfg.val_every_steps or max(1, steps_per_epoch // 2)

    backbone = load_frozen_omni(Path(cfg.backbone_ckpt), device)
    mcfg = _build_model_cfg(cfg, backbone)
    model = IsoFormer(mcfg).to(device)
    if cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None:
        model.graph_adapter.load_from_omni(backbone)
        print(f"Initialised {cfg.graph_adapter_layers}-layer GraphAdapter from omni-kin2 MoleculeEncoder (L2-SP={cfg.l2_sp_weight})", flush=True)
    if cfg.compile and device.type == "cuda":
        model.compile_hot_blocks()
        print("Compiled IsoFormer hot blocks (dynamic=True)", flush=True)
    lr_scale = (
        {id(p): cfg.graph_adapter_lr_scale for p in model.graph_adapter.parameters()}
        if (cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None)
        else None
    )
    opts = make_optimizers(model, hidden_matrices(model), cfg, lr_scale=lr_scale)
    ema = EMA(list(model.parameters()), decay=ema_decay(cfg, steps_per_epoch))

    (run_dir / "config.json").write_text(json.dumps({"train": asdict(cfg), "model": asdict(mcfg)}, indent=2) + "\n")
    print(
        f"Training IsoFormer (comparative={cfg.comparative}, params={sum(p.numel() for p in model.parameters()):,}) "
        f"epochs={cfg.epochs} total_steps={total_steps} warmup={warmup_steps} val_every={val_every} "
        f"rebalance={cfg.rebalance} frag_bind={cfg.frag_atom_bind} row_ctx={cfg.row_context} ann={cfg.use_subformula_ann}",
        flush=True,
    )

    workers = min(cfg.workers, max(1, grant() - 1))
    carrier = adduct_carrier_array(backbone) if cfg.use_subformula_ann else None
    val_ds = UnitBatchDataset(
        splits.store,
        splits.spectra,
        val_shapes,
        val_bucket,
        splits.g_val,
        splits.lists_val,
        val_us,
        splits.raw_peaks,
        cfg.seed + 1000,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        peak_dropout=0.0,
        compute_ann=cfg.use_subformula_ann,
        adduct_carrier=carrier,
    )
    val_loader = DataLoader(val_ds, batch_size=None, num_workers=min(2, workers), pin_memory=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    gauge_weight = cfg.gauge_weight
    opt_step = 0
    start_epoch = 0
    start_batch_idx = 0
    micro_in_step = 0
    best_val_ce = float("inf")

    if rck is not None:
        model.load_state_dict(rck["model"])
        for o, osd in zip(opts, rck["optimizers"], strict=True):
            o.load_state_dict(osd)
        ema.load_state_dict(rck["ema"])
        opt_step = int(rck["step"])
        start_epoch = int(rck["epoch"])
        start_batch_idx = int(rck.get("batch_idx", 0))
        gauge_weight = float(rck["gauge_weight"])
        best_val_ce = float(rck["best_val_ce"])
        print(
            f"Resumed from {cfg.resume}: step={opt_step}/{total_steps}, epoch={start_epoch}, batch_idx={start_batch_idx}, "
            f"gauge_weight={gauge_weight:.5f}, best_val_ce={best_val_ce:.4f}",
            flush=True,
        )
        del rck

    acc = {"ce": 0.0, "qce": 0.0, "hard_ce": 0.0, "raw_ce": 0.0, "gauge": 0.0, "gauge_spread": 0.0, "top1": 0.0, "raw_top1": 0.0, "units": 0.0}

    def _save_checkpoints(vm: dict[str, float], ep_cur: int, b_cur: int) -> None:
        nonlocal best_val_ce
        with ema.applied():
            ema_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ckpt_payload = {
            **checkpoint_metadata,
            "step": opt_step,
            "row_context_format": 1,
            "train_config": asdict(cfg),
            "model_config": asdict(mcfg),
            "backbone_ckpt": cfg.backbone_ckpt,
            "gauge_weight": gauge_weight,
            "val": vm,
            "model": ema_sd,
        }
        save_atomic(ckpt_payload, run_dir / "ema_last.pt")
        if vm["val_ce"] < best_val_ce:
            best_val_ce = vm["val_ce"]
            save_atomic(ckpt_payload, run_dir / "ema_best.pt")
        # Full resumable trainer state
        save_atomic(
            {
                **checkpoint_metadata,
                "step": opt_step,
                "row_context_format": 1,
                "epoch": ep_cur,
                "batch_idx": b_cur,
                "gauge_weight": gauge_weight,
                "best_val_ce": best_val_ce,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema": ema.state_dict(),
                "optimizers": [o.state_dict() for o in opts],
            },
            run_dir / "ckpt_last.pt",
        )

    # Step-0 validation (only on fresh runs; verifies zero-init parity!)
    if not cfg.resume:
        v0 = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight=0.05)
        print(f"step 0 VAL: {json.dumps({k: round(val, 4) for k, val in v0.items()})}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": 0, "epoch": 0, **v0}) + "\n")

    model.train()
    for o in opts:
        o.zero_grad(set_to_none=True)

    stopped = False
    for ep in range(start_epoch, len(train_epochs)):
        us, shapes, bucket = train_epochs[ep]
        order = epoch_orders[ep]
        skip = start_batch_idx if ep == start_epoch else 0
        if skip >= len(order):
            continue
        sub_order = order[skip:]
        ds = UnitBatchDataset(
            splits.store,
            splits.spectra,
            shapes,
            bucket,
            splits.g_train,
            splits.lists_train,
            us,
            splits.raw_peaks,
            cfg.seed + ep,
            batch_order=sub_order,
            p_max=cfg.p_max,
            s_max=cfg.s_max,
            peak_dropout=cfg.peak_dropout,
            compute_ann=cfg.use_subformula_ann,
            adduct_carrier=carrier,
        )
        loader = DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None, pin_memory=(device.type == "cuda"))
        ep_layouts = [sh.layout()[0] for sh in shapes]

        for local_i, (b_id, dev_buf, pre) in enumerate(_BatchPrefetcher(loader, device)):
            cur_batch_idx = skip + local_i + 1
            shape = shapes[b_id]
            v = _dev_buf_to_views(dev_buf, ep_layouts[b_id])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                bb = extract_backbone(backbone, v, shape, cfg.hits)
                if cfg.assert_no_edge_overflow and bb.edge_overflow is not None and int(bb.edge_overflow.item()) > 0:
                    raise RuntimeError(f"Edge overflow detected ({int(bb.edge_overflow.item())}) at step={opt_step}")
                bag, u = build_peak_bag(
                    v,
                    bb,
                    shape,
                    p_max=cfg.p_max,
                    s_max=cfg.s_max,
                    ctx_k=cfg.ctx_k,
                    hard_k=cfg.hard_k,
                    peak_dropout=cfg.peak_dropout,
                    compute_ann=cfg.use_subformula_ann,
                    pre=pre,
                )
                out = model(bb, bag)

            U, K, C = shape.units, shape.members, shape.cands
            hc = bag.hard_cols.view(U, K, C)[:, 0, :] if bag.hard_cols is not None else None
            if gauge_weight <= 0.0:
                probe = isoformer_loss(
                    out.ll_weighted.view(U, K, C), out.w_eff.view(U, K, C), out.r_iso.view(U, K, C), u,
                    qce_weight=cfg.qce_weight, gauge_weight=0.0, hard_cols=hc, hard_aux_weight=cfg.hard_aux_weight,
                )
                gauge_weight = max(1e-3, cfg.gauge_share * float(probe.total.item()))
                print(f"Auto-sized offdiag gauge_weight={gauge_weight:.5f} (L0={probe.total.item():.4f})", flush=True)

            loss_out = isoformer_loss(
                out.ll_weighted.view(U, K, C),
                out.w_eff.view(U, K, C),
                out.r_iso.view(U, K, C),
                u,
                qce_weight=cfg.qce_weight,
                gauge_weight=gauge_weight,
                hard_cols=hc,
                hard_aux_weight=cfg.hard_aux_weight,
            )
            step_loss = loss_out.total + (cfg.l2_sp_weight * model.l2_sp_loss() if cfg.l2_sp_weight > 0.0 else 0.0)
            if not torch.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss at opt_step={opt_step}: {loss_out}")

            (step_loss / cfg.grad_accum).backward()
            n_u = float(loss_out.units.item())
            acc["units"] += n_u
            acc["ce"] += float(loss_out.ce.item()) * n_u
            acc["qce"] += float(loss_out.qce.item()) * n_u
            acc["hard_ce"] += (float(loss_out.hard_ce.item()) if loss_out.hard_ce is not None else 0.0) * n_u
            acc["raw_ce"] += float(loss_out.raw_ce.item()) * n_u
            acc["gauge"] += float(loss_out.gauge.item()) * n_u
            acc["gauge_spread"] += float(loss_out.gauge_spread.item()) * n_u
            acc["top1"] += float(loss_out.top1.item())
            acc["raw_top1"] += float(loss_out.raw_top1.item())
            micro_in_step += 1

            if micro_in_step < cfg.grad_accum:
                continue

            micro_in_step = 0
            scale = lr_at(opt_step, total_steps, warmup_steps, cfg) / cfg.lr
            set_lr_scale(opts, scale)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            ema.update()
            opt_step += 1

            if opt_step % cfg.log_every == 0 or opt_step == total_steps:
                nu = max(acc["units"], 1.0)
                rec = {
                    "step": opt_step,
                    "epoch": ep,
                    "lr_scale": round(scale, 4),
                    "ce": round(acc["ce"] / nu, 4),
                    "qce": round(acc["qce"] / nu, 4),
                    "hard_ce": round(acc["hard_ce"] / nu, 4),
                    "raw_ce": round(acc["raw_ce"] / nu, 4),
                    "gauge": round(acc["gauge"] / nu, 5),
                    "gauge_spread": round(acc["gauge_spread"] / nu, 5),
                    "top1": round(acc["top1"] / nu, 4),
                    "raw_top1": round(acc["raw_top1"] / nu, 4),
                    "grad_norm": round(grad_norm, 3),
                    "w_ll_mean": round(float(out.w_ll.mean().item()), 4),
                    "elapsed_s": round(time.monotonic() - t_start_wall, 1),
                }
                print(f"step {opt_step}/{total_steps}: {json.dumps(rec)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                for k in acc:
                    acc[k] = 0.0
                release_random()

            if opt_step % val_every == 0 or opt_step == total_steps:
                with ema.applied():
                    vm = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight)
                print(f"step {opt_step} EMA VAL: {json.dumps({k: round(val, 4) for k, val in vm.items()})}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": opt_step, "epoch": ep, **vm}) + "\n")
                _save_checkpoints(vm, ep, cur_batch_idx)

            if cfg.stop_after_sec > 0 and (time.monotonic() - t_start_wall) >= cfg.stop_after_sec:
                print(f"Reached stop_after_sec={cfg.stop_after_sec:.0f}s at step {opt_step}; saving final EMA & resumable ckpt.", flush=True)
                with ema.applied():
                    vm = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight)
                print(f"step {opt_step} FINAL EMA VAL: {json.dumps({k: round(val, 4) for k, val in vm.items()})}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": opt_step, "epoch": ep, **vm}) + "\n")
                _save_checkpoints(vm, ep, cur_batch_idx)
                stopped = True
                break
        if stopped:
            break
    if not stopped:
        # Ensure end-of-training checkpoint is always saved even when opt_step != total_steps due to rounding
        with ema.applied():
            vm = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight)
        print(f"step {opt_step} END EMA VAL: {json.dumps({k: round(val, 4) for k, val in vm.items()})}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": opt_step, "epoch": cfg.epochs, **vm}) + "\n")
        _save_checkpoints(vm, cfg.epochs, 0)

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    result = {
        "status": "done",
        "opt_steps": opt_step,
        "best_val_ce": best_val_ce,
        "gauge_weight": gauge_weight,
        "seconds": round(time.monotonic() - t_start_wall, 1),
        "peak_vram_gib": round(peak_vram, 3),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("TRAIN DONE:", json.dumps(result), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer Stage 1 trainer & profiler")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("profile", "train"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", default="runs/isoformer/stage1-1a")
        sp.add_argument("--backbone-ckpt", default=str(DEFAULT_CKPT))
        sp.add_argument("--lists-path", default="")
        sp.add_argument("--edges-path", default="")
        sp.add_argument("--rebalance", action="store_true")
        sp.add_argument("--comparative", type=int, choices=(0, 1), default=0)
        sp.add_argument("--d-model", type=int, default=192)
        sp.add_argument("--n-heads", type=int, default=6)
        sp.add_argument("--cross-heads", type=int, default=0)
        sp.add_argument("--q-layers", type=int, default=3)
        sp.add_argument("--ax-layers", type=int, default=3)
        sp.add_argument("--ffn-mult", type=int, default=2)
        sp.add_argument("--graph-adapter-layers", type=int, default=1)
        sp.add_argument("--graph-adapter-ffn-mult", type=int, default=2)
        sp.add_argument("--init-graph-adapter-from-backbone", action="store_true")
        sp.add_argument("--graph-adapter-lr-scale", type=float, default=0.25)
        sp.add_argument("--l2-sp-weight", type=float, default=0.0)
        sp.add_argument("--frag-atom-bind", action="store_true")
        sp.add_argument("--row-context", action="store_true")
        sp.add_argument("--anchor-bb-log-rho", action="store_true")
        sp.add_argument("--use-subformula-ann", action="store_true")
        sp.add_argument("--cand-struct-bias", action="store_true")
        sp.add_argument("--compile", action="store_true")
        sp.add_argument("--ctx-k", type=int, default=32)
        sp.add_argument("--hard-k", type=int, default=8)
        sp.add_argument("--hard-aux-weight", type=float, default=0.0)
        sp.add_argument("--p-max", type=int, default=256)
        sp.add_argument("--s-max", type=int, default=12)
        sp.add_argument("--epochs", type=int, default=2)
        sp.add_argument("--max-units", type=int, default=2)
        sp.add_argument("--grad-accum", type=int, default=2)
        sp.add_argument("--rank-pairs", type=int, default=1_500_000)
        sp.add_argument("--lr", type=float, default=3e-4)
        sp.add_argument("--muon-lr", type=float, default=3e-3)
        sp.add_argument("--gauge-share", type=float, default=0.01)
        sp.add_argument("--gauge-weight", type=float, default=0.0)
        sp.add_argument("--grad-checkpoint", action="store_true")
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--stop-after-sec", type=float, default=0.0)
        sp.add_argument("--plan-cache", default="")
        sp.add_argument("--resume", default="")
        sp.add_argument("--assert-no-edge-overflow", action="store_true")
        if name == "profile":
            sp.add_argument("--steps", type=int, default=20)
    args = p.parse_args(argv)
    cfg = TrainConfig(
        run_dir=args.run_dir,
        backbone_ckpt=args.backbone_ckpt,
        lists_path=args.lists_path,
        edges_path=args.edges_path,
        rebalance=args.rebalance,
        comparative=bool(args.comparative),
        d_model=args.d_model,
        n_heads=args.n_heads,
        cross_heads=args.cross_heads,
        q_layers=args.q_layers,
        ax_layers=args.ax_layers,
        ffn_mult=args.ffn_mult,
        graph_adapter_layers=args.graph_adapter_layers,
        graph_adapter_ffn_mult=args.graph_adapter_ffn_mult,
        init_graph_adapter_from_backbone=args.init_graph_adapter_from_backbone,
        graph_adapter_lr_scale=args.graph_adapter_lr_scale,
        l2_sp_weight=args.l2_sp_weight,
        frag_atom_bind=args.frag_atom_bind,
        row_context=args.row_context,
        anchor_bb_log_rho=args.anchor_bb_log_rho,
        use_subformula_ann=args.use_subformula_ann,
        cand_struct_bias=args.cand_struct_bias,
        compile=args.compile,
        ctx_k=args.ctx_k,
        hard_k=args.hard_k,
        hard_aux_weight=args.hard_aux_weight,
        p_max=args.p_max,
        s_max=args.s_max,
        epochs=args.epochs,
        max_units=args.max_units,
        grad_accum=args.grad_accum,
        rank_pairs=args.rank_pairs,
        lr=args.lr,
        muon_lr=args.muon_lr,
        gauge_share=args.gauge_share,
        gauge_weight=args.gauge_weight,
        grad_checkpoint=args.grad_checkpoint,
        workers=args.workers,
        seed=args.seed,
        stop_after_sec=args.stop_after_sec,
        plan_cache=args.plan_cache,
        resume=args.resume,
        assert_no_edge_overflow=args.assert_no_edge_overflow,
    )
    if args.cmd == "profile":
        run_profile(cfg, steps=args.steps)
    else:
        run_train(cfg)


if __name__ == "__main__":
    main()
