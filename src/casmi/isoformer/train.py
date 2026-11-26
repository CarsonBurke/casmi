"""IsoFormer trainer and profiler with optional kinetic-backbone fine-tuning.

Commands:
    python -m casmi.isoformer.train profile --comparative 0 --steps 20
    python -m casmi.isoformer.train train --run-dir runs/isoformer/stage1-1a --comparative 0 --epochs 2
    python -m casmi.isoformer.train train --run-dir runs/isoformer/stage1-1b --comparative 1 --epochs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from casmi import receipt, usage
from casmi.batchbuf import views
from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.forward.train import hidden_matrices
from casmi.isoformer.backbone import extract_backbone, load_frozen_omni
from casmi.isoformer.checkpoints import load_checkpoint, row_context_metadata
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
from casmi.omni.model import OmniModel
from casmi.training import (
    EMA,
    GraphedUpdate,
    Waited,
    device_lrs,
    ema_decay,
    lr_at,
    make_optimizers,
    require_saved_order,
    set_lr_scale,
)

DEFAULT_CKPT = ROOT / "runs/omni/ladder/omni-kin2/ema_2822.pt"
EMPTY_NLL = (np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64))


@dataclass
class TrainConfig:
    run_dir: str = "runs/isoformer/stage1-1a"
    backbone_ckpt: str = str(DEFAULT_CKPT)
    backbone_sha256: str = ""
    unfreeze_backbone_mode: str = "none"
    backbone_lr_scale: float = 0.15
    backbone_l2_sp_weight: float = 1e-3
    backbone_grad_checkpoint: bool = False
    groups: str = str(KMINE2)
    sel: str = str(KSEL)
    lists_path: str = ""
    edges_path: str = ""
    strict_pack: str = ""
    fit_exclusions: str = ""
    raw_spectra_store: str = ""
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
    use_carrier_product: bool = False
    compile: bool = False
    ctx_k: int = 32
    hard_k: int = 8
    hard_aux_weight: float = 0.0
    r_only_weight: float = 0.0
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
    backbone_max_grad_norm: float = 0.0  # >0: clip IsoFormer & unfrozen backbone independently (stops bb clip crush)
    qce_weight: float = 1.0
    gauge_share: float = 0.01  # auto-sized at step 0 from L0 unless gauge_weight > 0
    gauge_weight: float = 0.0
    ema_epochs: float = 0.25
    val_every_steps: int = 0  # 0 => twice per epoch
    skip_initial_validation: bool = False
    log_every: int = 50
    workers: int = 4
    hits: int = 16
    schedule: str = "cosine"
    stop_after_sec: float = 0.0
    plan_cache: str = ""
    resume: str = ""
    assert_no_edge_overflow: bool = False

    def __post_init__(self) -> None:
        if self.unfreeze_backbone_mode not in ("none", "heads", "top-gnn", "full"):
            raise ValueError(f"unknown backbone unfreeze mode {self.unfreeze_backbone_mode!r}")
        if (not math.isfinite(self.backbone_lr_scale) or not 0 < self.backbone_lr_scale <= 1
                or not math.isfinite(self.backbone_l2_sp_weight) or self.backbone_l2_sp_weight < 0):
            raise ValueError("invalid backbone learning-rate scale or L2-SP weight")
        if self.strict_pack and (self.lists_path or not self.edges_path or self.hits != 32):
            raise ValueError("--strict-pack requires --edges-path and --hits 32 and excludes --lists-path")
        if (self.fit_exclusions or self.raw_spectra_store) and not self.strict_pack:
            raise ValueError("fit exclusions and raw spectra store options require --strict-pack")
        if self.strict_pack and not self.backbone_sha256:
            raise ValueError("--strict-pack requires an independently attested --backbone-sha256")
        if self.backbone_sha256 and (len(self.backbone_sha256) != 64
                                     or any(c not in "0123456789abcdef" for c in self.backbone_sha256)):
            raise ValueError("--backbone-sha256 must be a lowercase SHA-256")
        if min(self.epochs, self.grad_accum, self.max_units, self.rank_pairs, self.n_val_groups,
               self.log_every, self.hits) < 1:
            raise ValueError("epochs, accumulation, pack capacities, intervals and validation size must be positive")


def load_splits(cfg: TrainConfig):
    """Load strict Stage 3 bags or the legacy kmine2 formula-group units."""
    options = {"n_val_groups": cfg.n_val_groups, "seed": cfg.seed}
    if cfg.strict_pack:
        from casmi.isoformer.stage3 import load_stage3_splits

        return load_stage3_splits(
            Path(cfg.strict_pack), edges_path=Path(cfg.edges_path),
            fit_exclusions=Path(cfg.fit_exclusions) if cfg.fit_exclusions else None,
            raw_spectra_store=Path(cfg.raw_spectra_store) if cfg.raw_spectra_store else None, **options,
        )
    return load_kmine2_splits(
        Path(cfg.groups), Path(cfg.sel), lists_path=Path(cfg.lists_path) if cfg.lists_path else None,
        edges_path=Path(cfg.edges_path) if cfg.edges_path else None, **options,
    )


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


_PLAN_PATH_FIELDS = ("groups", "sel", "lists_path", "edges_path")


def _resolved_plan_path(path: str) -> str:
    return str(Path(path).resolve()) if path else ""


def _plan_binding(cfg: TrainConfig) -> dict:
    binding = {k: getattr(cfg, k) for k in ("max_units", "rank_pairs", "seed", "rebalance", "n_val_groups")}
    if cfg.strict_pack:
        from casmi.isoformer.stage3 import stage3_binding

        binding["strict_inputs"] = stage3_binding(
            Path(cfg.strict_pack), Path(cfg.edges_path),
            fit_exclusions=Path(cfg.fit_exclusions) if cfg.fit_exclusions else None,
            raw_spectra_store=Path(cfg.raw_spectra_store) if cfg.raw_spectra_store else None,
        )
    else:
        binding.update((name, _resolved_plan_path(getattr(cfg, name))) for name in _PLAN_PATH_FIELDS)
    return binding


def _load_or_pack_plan(splits, cfg: TrainConfig, *, require_cached: bool = False):
    """Load pre-packed train/val UnitStreams + bucket shapes from `cfg.plan_cache` if present, else pack & save."""
    cache_path = Path(cfg.plan_cache) if cfg.plan_cache else None
    binding = _plan_binding(cfg) if cache_path is not None else None
    if cache_path is not None and cache_path.exists():
        ck = torch.load(cache_path, map_location="cpu", weights_only=False)
        saved = ck.get("binding")
        if not cfg.strict_pack and saved is not None:
            saved = saved | {name: _resolved_plan_path(saved[name]) for name in _PLAN_PATH_FIELDS if name in saved}
        legacy = (not cfg.strict_pack and saved is None and cfg.n_val_groups == 500
                  and ck.get("max_units") == cfg.max_units and ck.get("rank_pairs") == cfg.rank_pairs
                  and ck.get("seed") == cfg.seed and ck.get("rebalance", False) == cfg.rebalance
                  and _resolved_plan_path(ck.get("lists_path", "")) == binding["lists_path"])
        if ck.get("epochs", 0) >= cfg.epochs and (saved == binding or legacy):
            print(f"Loaded cached unit plan ({cfg.epochs}/{ck['epochs']} epochs) from {cache_path}", flush=True)
            return ck["val_pack"], ck["train_epochs"][: cfg.epochs]
    if require_cached:
        raise ValueError("strict training/profile needs a matching CPU-built plan; run the plan subcommand first")

    pack = pack_unit_batches
    if cfg.strict_pack:
        from casmi.isoformer.stage3 import pack_stage3_batches

        pack = pack_stage3_batches
    val_pack = pack(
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
        pack(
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
                "binding": binding,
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


def run_plan(cfg: TrainConfig) -> None:
    if not cfg.plan_cache:
        raise ValueError("plan requires --plan-cache")
    with usage.Scope() as scope:
        sha = _verified_backbone_digest(cfg)
        validation, training = _load_or_pack_plan(load_splits(cfg), cfg)
    print(json.dumps({"val_batches": len(validation[0].ends), "train_batches": [len(ep[0].ends) for ep in training],
                      "backbone_sha256": sha, "usage": scope.report()}), flush=True)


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
        fp_sidecar=None,
        edge_limits: np.ndarray | None = None,
        precompute_cell_slots: bool = False,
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
        self.fp_sidecar = fp_sidecar
        self.edge_limits = edge_limits
        self.precompute_cell_slots = precompute_cell_slots

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, PrecomputedBagCPU]:
        b_idx = int(self.order[idx])
        b = int(self.bucket[b_idx])
        us_b = self.us.batch(b_idx)
        if getattr(self, "shuffle_cands", True):
            us_b = shuffle_unit_stream_candidates(us_b, np.random.default_rng([self.seed, b_idx]))
        fp_sc = getattr(self, "fp_sidecar", None)
        collated = (
            self.collators[b](EMPTY_NLL, us_b, step=b_idx, include_mols=True)
            if fp_sc is not None
            else self.collators[b](EMPTY_NLL, us_b, step=b_idx)
        )
        buf = collated["buf"]
        pre = precompute_peak_bag_cpu(
            buf,
            self.shapes[b],
            p_max=self.p_max,
            s_max=self.s_max,
            peak_dropout=self.peak_dropout,
            compute_ann=self.compute_ann,
            adduct_carrier=self.adduct_carrier,
            layout=self.layouts[b],
            rng=np.random.default_rng([self.seed, b_idx]) if self.peak_dropout else None,
            fp_sidecar=fp_sc,
            mol_rows=collated.get("mols"),
            precompute_cell_slots=getattr(self, "precompute_cell_slots", False),
        )
        edge_limits = getattr(self, "edge_limits", None)
        if edge_limits is not None:
            pre = pre._replace(edge_limit=int(edge_limits[b_idx]))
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
    totals = torch.zeros(len(_LOSS_STATS) + 1, device=device)
    for b_id, dev_buf, pre in _BatchPrefetcher(val_loader, device):
        shape = val_shapes[b_id]
        v = _dev_buf_to_views(dev_buf, val_layouts[b_id])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bb, bag, u = _batch_inputs(backbone, v, shape, cfg, pre, training=False)
            out = model(bb, bag)
        loss = _training_loss(out, bag, u, shape, cfg, gauge_weight)
        ll_raw = out.ll_weighted.view(shape.units, shape.members, shape.cands) + u.logw[:, None, :]
        supported = (u.k >= (1 if cfg.strict_pack else 2))[:, None] & u.member
        best_base = torch.where(u.live, ll_raw, -torch.inf).argmax(-1)
        totals[:-1].add_(_loss_totals(loss))
        totals[-1].add_((supported & (best_base == u.truth)).sum())
    model.train()
    result = dict(zip((*_LOSS_STATS, "base_raw_top1"), totals.tolist(), strict=True))
    count = max(result.pop("units"), 1.0)
    return {f"val_{k}": v / count for k, v in result.items()} | {"val_units": count}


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
        use_carrier_product=cfg.use_carrier_product,
    )


@dataclass
class _FitParts:
    backbone: OmniModel
    model: IsoFormer
    selected: dict[str, torch.nn.Parameter]
    anchors: tuple[torch.Tensor, ...]
    sha256: str | None
    params: list[torch.nn.Parameter]
    opts: list[torch.optim.Optimizer]


def _optimizer_parts(model: IsoFormer, backbone: OmniModel, selected: dict[str, torch.nn.Parameter],
                     cfg: TrainConfig, *, scales: dict[int, float] | None = None
                     ) -> tuple[list[torch.nn.Parameter], list[torch.optim.Optimizer]]:
    if scales is None:
        scales = ({id(p): cfg.graph_adapter_lr_scale for p in model.graph_adapter.parameters()}
                  if cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None else {})
    else:
        scales = scales.copy()
    hidden = hidden_matrices(model)
    network = model
    if selected:
        em_lr_scale = float(getattr(cfg, "backbone_emission_lr_scale", 0.0))
        if em_lr_scale > 0.0:
            for name, p in selected.items():
                scales[id(p)] = (
                    cfg.backbone_lr_scale if name.startswith("structure.encoder.mol.") else em_lr_scale
                )
        else:
            scales.update((id(p), cfg.backbone_lr_scale) for p in selected.values())
        hidden_ids = {id(p) for ps in backbone.param_sets().values() for p in ps.hidden}
        hidden.extend(p for p in selected.values() if id(p) in hidden_ids)
        network = torch.nn.ModuleDict({"isoformer": model, "backbone": backbone})
    params = [p for p in model.parameters() if p.requires_grad] + list(selected.values())
    scalar_mult = float(getattr(cfg, "scalar_lr_mult", 1.0))
    if scalar_mult != 1.0:
        for p in model.parameters():
            if p.requires_grad and getattr(p, "scalar", False):
                scales[id(p)] = scales.get(id(p), 1.0) * scalar_mult
    opts = make_optimizers(network, hidden, cfg, lr_scale=scales, params=params)
    # Give sparse 7,168-dim CountFP embedding explicit AdamW weight decay (prevents popularity memorization on table_perm)
    fp_emb_w = (
        model.mol_contrastive.fp_emb.weight
        if (getattr(model, "mol_contrastive", None) is not None and model.mol_contrastive.fp_emb is not None)
        else None
    )
    if fp_emb_w is not None and fp_emb_w.requires_grad:
        fp_id = id(fp_emb_w)
        for opt in opts:
            if isinstance(opt, torch.optim.AdamW):
                for grp in list(opt.param_groups):
                    if any(id(p) == fp_id for p in grp["params"]) and grp.get("weight_decay", 0.0) == 0.0:
                        grp["params"] = [p for p in grp["params"] if id(p) != fp_id]
                        new_grp = {k: v for k, v in grp.items() if k != "params"}
                        new_grp["params"] = [fp_emb_w]
                        new_grp["weight_decay"] = max(float(getattr(cfg, "weight_decay", 0.05)), 0.05)
                        opt.param_groups.append(new_grp)
                        break
    return params, opts


def _verified_backbone_digest(cfg: TrainConfig, path: Path | None = None) -> str | None:
    if not cfg.backbone_sha256 and cfg.unfreeze_backbone_mode == "none":
        return None
    sha = receipt.file_digest(path if path is not None else Path(cfg.backbone_ckpt))["sha256"]
    if cfg.backbone_sha256 and sha != cfg.backbone_sha256:
        raise ValueError("Omni backbone bytes do not match --backbone-sha256")
    return sha


def _select_backbone(cfg: TrainConfig, backbone: OmniModel):
    selected = {}
    if cfg.unfreeze_backbone_mode != "none":
        from casmi.isoformer.backbone import configure_unfreeze

        selected = dict(configure_unfreeze(backbone, cfg.unfreeze_backbone_mode, checkpoint=cfg.backbone_grad_checkpoint))
        if not selected:
            raise ValueError("unfreeze mode selected no backbone parameters")
    anchors = tuple(p.detach().clone() for p in selected.values()) if cfg.backbone_l2_sp_weight else ()
    return selected, anchors


def _fit_parts(cfg: TrainConfig, device: torch.device, sha: str | None) -> _FitParts:
    backbone = load_frozen_omni(Path(cfg.backbone_ckpt), device)
    model = IsoFormer(_build_model_cfg(cfg, backbone)).to(device)
    if cfg.init_graph_adapter_from_backbone and model.graph_adapter is not None:
        model.graph_adapter.load_from_omni(backbone)
    selected, anchors = _select_backbone(cfg, backbone)
    if cfg.compile and device.type == "cuda":
        model.compile_hot_blocks()
    params, opts = _optimizer_parts(model, backbone, selected, cfg)
    print(json.dumps({"backbone_mode": cfg.unfreeze_backbone_mode, "backbone_trainable": len(selected),
                      "backbone_parameters": sum(p.numel() for p in selected.values()),
                      "backbone_sha256": sha, "lr_scale": cfg.backbone_lr_scale if selected else None,
                      "backbone_l2_sp_weight": cfg.backbone_l2_sp_weight if selected else None}), flush=True)
    return _FitParts(backbone, model, selected, anchors, sha, params, opts)


def _l2_sp(learned: Sequence[torch.Tensor], anchors: Sequence[torch.Tensor]) -> torch.Tensor:
    gap = torch._foreach_sub(tuple(learned), tuple(anchors))
    return torch.stack(torch._foreach_norm(gap)).square().sum().mul(0.5)


def _regularize(loss: torch.Tensor, parts: _FitParts, cfg: TrainConfig) -> torch.Tensor:
    if cfg.l2_sp_weight:
        loss = loss + cfg.l2_sp_weight * parts.model.l2_sp_loss()
    if parts.anchors:
        loss = loss + cfg.backbone_l2_sp_weight * _l2_sp(tuple(parts.selected.values()), parts.anchors)
    return loss


def _grad_norm(params: Sequence[torch.nn.Parameter], like: torch.Tensor) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) if grads else like.new_zeros(())


def _backbone_norms(selected: dict[str, torch.nn.Parameter], like: torch.Tensor) -> dict[str, torch.Tensor]:
    kinetic_prefixes = ("structure.rows.", "structure.lattice.", "structure.encoder.cut_mlp.",
                        "structure.encoder.bond_feat_emb.")
    return {
        "backbone": _grad_norm(list(selected.values()), like),
        "mol_gnn": _grad_norm([p for name, p in selected.items() if name.startswith("structure.encoder.mol.")], like),
        "emission": _grad_norm([p for name, p in selected.items() if name.startswith("emission.")], like),
        "kinetic": _grad_norm([p for name, p in selected.items() if name.startswith(kinetic_prefixes)], like),
    }


def _update(
    parts: _FitParts, ema: EMA, cfg: TrainConfig, scale: float, *,
    diagnostics: bool, graphed: GraphedUpdate | None = None,
):
    raw_norm = _backbone_norms(parts.selected, parts.params[0]) if diagnostics else {}
    bb_clip = float(getattr(cfg, "backbone_max_grad_norm", 0.0))
    if graphed is not None and not (bb_clip > 0.0 and parts.selected):
        return graphed(scale), raw_norm
    if bb_clip > 0.0 and parts.selected:
        bb_ids = {id(p) for p in parts.selected.values()}
        iso_params = [p for p in parts.params if id(p) not in bb_ids]
        bb_params = list(parts.selected.values())
        iso_norm = (
            torch.nn.utils.clip_grad_norm_(iso_params, cfg.max_grad_norm)
            if iso_params
            else parts.params[0].new_zeros(())
        )
        bb_norm = torch.nn.utils.clip_grad_norm_(bb_params, bb_clip)
        norm = torch.hypot(iso_norm, bb_norm)
        if diagnostics:
            raw_norm = {**raw_norm, "iso_model": iso_norm}
    else:
        norm = torch.nn.utils.clip_grad_norm_(parts.params, cfg.max_grad_norm)
    torch._assert_async(torch.isfinite(norm), "nonfinite IsoFormer gradient")
    set_lr_scale(parts.opts, scale)
    for o in parts.opts:
        o.step()
        o.zero_grad(set_to_none=True)
    ema.update()
    return norm, raw_norm


def _backbone_payload(parts: _FitParts) -> dict:
    bound = {"backbone_sha256": parts.sha256} if parts.sha256 is not None else {}
    if parts.selected:
        bound["backbone_state"] = {name: p.detach().to("cpu", copy=True) for name, p in parts.selected.items()}
    return bound


@torch.no_grad()
def _restore_backbone(parts: _FitParts, saved: dict) -> None:
    state = saved.get("backbone_state", {})
    if (parts.sha256 is not None and parts.sha256 != saved.get("backbone_sha256")) or list(parts.selected) != list(state):
        raise ValueError("trainer checkpoint differs in backbone initializer or trainable parameter order")
    for name, p in parts.selected.items():
        if p.shape != state[name].shape or p.dtype != state[name].dtype:
            raise ValueError(f"trainer checkpoint type or shape differs for backbone parameter {name}")
        p.copy_(state[name])


def _training_loss(out, bag, unit, shape, cfg: TrainConfig, gauge_weight: float):
    U, K, C = shape.units, shape.members, shape.cands
    hc = bag.hard_cols.view(U, K, C)[:, 0, :] if bag.hard_cols is not None else None
    return isoformer_loss(
        out.ll_weighted.view(U, K, C), out.w_eff.view(U, K, C), out.r_iso.view(U, K, C), unit,
        qce_weight=cfg.qce_weight, gauge_weight=gauge_weight, hard_cols=hc, hard_aux_weight=cfg.hard_aux_weight,
        r_only_weight=cfg.r_only_weight, single_query=bool(cfg.strict_pack),
    )


_MEAN_STATS = ("ce", "qce", "hard_ce", "r_only_ce", "raw_ce", "gauge", "gauge_spread")
_LOSS_STATS = (*_MEAN_STATS, "top1", "raw_top1", "units")


def _loss_totals(out) -> torch.Tensor:
    n = out.units
    means = [getattr(out, name) for name in _MEAN_STATS]
    weighted = [(v.detach() * n if v is not None else n.new_zeros(())) for v in means]
    return torch.stack((*weighted, out.top1, out.raw_top1, n))


def _batch_inputs(backbone, v, shape, cfg: TrainConfig, pre, *, training: bool,
                  extract=extract_backbone, pack=build_peak_bag, backbone_done: torch.cuda.Event | None = None):
    bb_kw = {"intensity_physics": True} if getattr(cfg, "intensity_physics", False) else {}
    bb = extract(backbone, v, shape, cfg.hits, carrier_product=cfg.use_carrier_product, **bb_kw)
    if cfg.assert_no_edge_overflow and bb.edge_overflow is not None:
        torch._assert_async((bb.edge_overflow == 0).all(), "IsoFormer kinetic edge overflow")
    if backbone_done is not None:
        backbone_done.record()
    bag, units = pack(
        v, bb, shape, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k, hard_k=cfg.hard_k,
        peak_dropout=cfg.peak_dropout if training else 0.0, compute_ann=cfg.use_subformula_ann, pre=pre,
    )
    return bb, bag, units


def _loader(dataset: UnitBatchDataset, workers: int, device: torch.device, seed: int) -> DataLoader:
    return DataLoader(dataset, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
                      pin_memory=(device.type == "cuda"), generator=torch.Generator().manual_seed(seed))


def _training_epoch(splits, cfg: TrainConfig, packed, order, ep: int, backbone) -> UnitBatchDataset:
    us, shapes, bucket = packed
    return UnitBatchDataset(
        splits.store, splits.spectra, shapes, bucket, splits.g_train, splits.lists_train, us, splits.raw_peaks,
        cfg.seed + ep, batch_order=order, p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=cfg.peak_dropout,
        compute_ann=cfg.use_subformula_ann,
        adduct_carrier=adduct_carrier_array(backbone) if cfg.use_subformula_ann else None,
    )


def _execution_device(cfg: TrainConfig) -> torch.device:
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and (cfg.strict_pack or cfg.unfreeze_backbone_mode != "none"):
        raise RuntimeError("Stage 3 training and profiling require a queued CUDA device")
    if device.type == "cuda":
        require_fp32_matmul(device)
    return device


def _dispatch_stage(name: str):
    return torch.profiler.record_function(f"iso-unfreeze/{name}")


def _dispatch_op(name: str, op):
    def traced(*args, **kwargs):
        with _dispatch_stage(name):
            return op(*args, **kwargs)

    return traced


def _write_dispatch_trace(prof, path: Path) -> int:
    """Publish a complete Chrome trace and report CUDA kernels separately from copies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dispatch-", dir=path.parent) as work:
        staged = Path(work) / path.name
        prof.export_chrome_trace(str(staged))
        staged.replace(path)
    return sum(e.device_type == torch.autograd.DeviceType.CUDA
               and not any(e.name.lower().startswith(prefix) for prefix in ("memcpy", "memset"))
               for e in prof.events())


def run_profile(cfg: TrainConfig, steps: int = 20, *, trace_out: Path | None = None, trace_updates: int = 3) -> None:
    """Profile scheduled optimizer updates on the same ordered, compiled batches as training."""
    if steps < 1 or cfg.resume:
        raise ValueError("profile requires a positive number of updates and a fresh initializer")
    warm = min(5, steps - 1)
    plain_steps = steps
    if trace_out is not None:
        if not 1 <= trace_updates < steps - warm:
            raise ValueError("trace must leave the warmup and at least one uninstrumented measured update")
        plain_steps -= trace_updates
    row_context_metadata(cfg.row_context)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch._dynamo.config.recompile_limit = 32
    device = _execution_device(cfg)
    use_cuda = device.type == "cuda"
    if trace_out is not None and (not use_cuda or torch.profiler.ProfilerActivity.CUDA not in
                                  torch.profiler.supported_activities()):
        raise RuntimeError("dispatch tracing requires CUDA profiling support")
    with usage.Scope() as scope, ExitStack() as capture:
        sha = _verified_backbone_digest(cfg)
        splits = load_splits(cfg)
        _, epochs = _load_or_pack_plan(splits, cfg, require_cached=bool(cfg.strict_pack))
        orders = [_epoch_batch_order(splits.g_train, splits.ct, ep[0], rebalance=cfg.rebalance, seed=cfg.seed + i * 17)
                  for i, ep in enumerate(epochs)]
        wanted = steps * cfg.grad_accum
        if len(orders[0]) < wanted:
            raise ValueError("profile needs enough real batches in the first training epoch")
        total_steps = max(1, sum(map(len, orders)) // cfg.grad_accum)
        steps_per_epoch = max(1, len(orders[0]) // cfg.grad_accum)
        warmup_steps = max(10, int(total_steps * cfg.warmup_frac))
        parts = _fit_parts(cfg, device, sha)
        ema = EMA(parts.params, decay=ema_decay(cfg, steps_per_epoch))
        ds = _training_epoch(splits, cfg, epochs[0], orders[0][:wanted], 0, parts.backbone)
        batches = _loader(ds, min(cfg.workers, max(1, grant() - 1)), device, cfg.seed)
        us, shapes, bucket = epochs[0]
        layouts = [sh.layout()[0] for sh in shapes]
        print(json.dumps({"units": len(us), "batches": len(us.ends), "profile_updates": steps,
                          "shapes": [{"batches": int((bucket[orders[0][:wanted]] == i).sum()),
                                      "rows": s.rows, "edges": s.edges, "scans": s.spectra}
                                     for i, s in enumerate(shapes)]}), flush=True)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        norm_rows, timings, micro_timings, update_timings = [], [], [], []
        norm_names = ()
        gauge_weight = 0.0 if cfg.strict_pack else cfg.gauge_weight
        gpu_start = None
        window_start = start
        score_digest = ""
        prefetched = Waited(_BatchPrefetcher(batches, device))
        first_wait = 0.0
        profiler = None
        trace_start = elapsed = plain_wait = None
        plain_peak = None
        stage_scope = nullcontext
        stage_ops = {}

        def peaks() -> tuple[float, float]:
            if not use_cuda:
                return 0.0, 0.0
            return (torch.cuda.max_memory_allocated(device) / (1024**3),
                    torch.cuda.max_memory_reserved(device) / (1024**3))

        for i, (b_id, buf, pre) in enumerate(prefetched):
            opt_step = i // cfg.grad_accum
            if i % cfg.grad_accum == 0:
                if use_cuda and profiler is None:
                    gpu_start = torch.cuda.Event(enable_timing=True)
                    gpu_start.record()
                if opt_step == warm:
                    if use_cuda:
                        torch.cuda.synchronize(device)
                    window_start = time.perf_counter()
                    first_wait = prefetched.take()

            shape = shapes[b_id]
            v = _dev_buf_to_views(buf, layouts[b_id])
            markers = (tuple(torch.cuda.Event(enable_timing=True) for _ in range(5))
                       if use_cuda and warm <= opt_step < plain_steps else None)
            if markers is not None:
                markers[0].record()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                bb, bag, u = _batch_inputs(parts.backbone, v, shape, cfg, pre, training=True,
                                          backbone_done=markers[1] if markers else None, **stage_ops)
                if markers is not None:
                    markers[2].record()
                with stage_scope("axial-forward"):
                    out = parts.model(bb, bag)
            if markers is not None:
                markers[3].record()
            if i == 0:
                score_digest = hashlib.sha256(out.score.detach().float().contiguous().cpu().numpy()).hexdigest()
            with stage_scope("loss"):
                loss = _training_loss(out, bag, u, shape, cfg, gauge_weight)
                if not cfg.strict_pack and gauge_weight <= 0:
                    gauge_weight = max(1e-3, cfg.gauge_share * float(loss.total.item()))
                    loss = _training_loss(out, bag, u, shape, cfg, gauge_weight)
                step_loss = _regularize(loss.total, parts, cfg)
                torch._assert_async(torch.isfinite(step_loss), "nonfinite IsoFormer profile loss")
            with stage_scope("backward"):
                (step_loss / cfg.grad_accum).backward()
            if markers is not None:
                markers[4].record()
                micro_timings.append(markers)
            if (i + 1) % cfg.grad_accum == 0:
                with stage_scope("optimizer"):
                    scale = lr_at(opt_step, total_steps, warmup_steps, cfg) / cfg.lr
                    norm, components = _update(parts, ema, cfg, scale, diagnostics=True)
                norm_names = ("joint", *components, "loss")
                norm_rows.append(torch.stack((norm, *components.values(), step_loss.detach())))
                if use_cuda and profiler is None:
                    gpu_end = torch.cuda.Event(enable_timing=True)
                    gpu_end.record()
                    timings.append((gpu_start, gpu_end))
                    if markers is not None:
                        update_timings.append((markers[-1], gpu_end))
                if trace_out is not None and opt_step + 1 == plain_steps:
                    torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - window_start
                    plain_wait = prefetched.take()
                    plain_peak = peaks()
                    torch.cuda.reset_peak_memory_stats(device)
                    activity = torch.profiler.ProfilerActivity
                    profiler = capture.enter_context(torch.profiler.profile(activities=[activity.CPU, activity.CUDA]))
                    capture.enter_context(_dispatch_stage("trace-window"))
                    stage_scope = _dispatch_stage
                    stage_ops = {"extract": _dispatch_op("omni-extraction", extract_backbone),
                                 "pack": _dispatch_op("bag-pack", build_peak_bag)}
                    trace_start = time.perf_counter()
        if use_cuda:
            torch.cuda.synchronize(device)
        end = time.perf_counter()
        capture.close()
        trace_report = {}
        if profiler is not None:
            kernels = _write_dispatch_trace(profiler, trace_out)
            if not kernels:
                print("Dispatch trace recorded no CUDA kernels", flush=True)
            trace_report = {"dispatch_trace": {"path": str(trace_out), "first_update": plain_steps + 1,
                                               "last_update": steps, "cuda_kernel_events": kernels,
                                               "wall_s": end - trace_start, "peak_vram_gib": peaks()[0]}}
        else:
            elapsed = end - window_start
            plain_wait = prefetched.take()
            plain_peak = peaks()
        samples = torch.stack(norm_rows).cpu().numpy()
        gpu_ms = [a.elapsed_time(b) for a, b in timings[warm:]]
        measured = plain_steps - warm
        phases = (np.array([[a.elapsed_time(b) for a, b in zip(markers[:-1], markers[1:], strict=True)]
                            for markers in micro_timings]) if micro_timings else None)
        report = {
            "backbone_mode": cfg.unfreeze_backbone_mode,
            "backbone_sha256": parts.sha256,
            "plan_bytes": receipt.file_digest(Path(cfg.plan_cache)) if cfg.plan_cache else None,
            "updates": steps,
            "measured_updates": measured,
            "batch_order_sha256": receipt.frame_digest(pl.DataFrame({"batches": orders[0][:wanted]})),
            "initial_issued_score_sha256": score_digest,
            "median_device_window_ms": float(np.median(gpu_ms)) if gpu_ms else None,
            "mean_microbatch_stream_ms": dict(zip(
                ("backbone", "peak_bag", "isoformer_forward", "loss_backward"), phases.mean(axis=0).tolist(),
                strict=True)) if phases is not None else None,
            "mean_optimizer_stream_ms": (float(np.mean([a.elapsed_time(b) for a, b in update_timings]))
                                         if update_timings else None),
            "wall_ms_per_update": 1000 * elapsed / measured,
            "initial_loader_wait_s": first_wait,
            "prefetch_wait_ms_per_update": 1000 * plain_wait / measured,
            "peak_vram_gib": plain_peak[0],
            "peak_reserved_gib": plain_peak[1],
            "norms": {name: {"first": float(col[0]), "median": float(np.median(col)), "max": float(col.max()),
                             "zero": int((col == 0).sum())}
                      for name, col in zip(norm_names, samples.T, strict=True)},
            "nonfinite_values": int((~np.isfinite(samples)).sum()),
        } | trace_report
    print("PROFILE SUMMARY:", json.dumps(report | {"usage": scope.report()}), flush=True)


def _resume_config(cfg: TrainConfig) -> dict:
    runtime = {"run_dir", "resume", "plan_cache", "workers", "stop_after_sec", "log_every"}
    return {k: v for k, v in asdict(cfg).items() if k not in runtime}


def _resume_binding_matches(saved: dict | None, current: dict) -> bool:
    if saved is None or "config" not in saved:
        return False
    # Checkpoints predating these opt-in fields encode the disabled defaults.
    config = {"fit_exclusions": "", "raw_spectra_store": "", "use_carrier_product": False}
    return (saved | {"config": config | saved["config"]}) == current


def run_train(cfg: TrainConfig) -> None:
    checkpoint_metadata = row_context_metadata(cfg.row_context)
    resume_state = load_checkpoint(Path(cfg.resume)) if cfg.resume else None
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch._dynamo.config.recompile_limit = 32
    device = _execution_device(cfg)
    use_cuda = device.type == "cuda"
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    t_start_wall = time.monotonic()
    sha = _verified_backbone_digest(cfg)
    splits = load_splits(cfg)
    (val_us, val_shapes, val_bucket), train_epochs = _load_or_pack_plan(splits, cfg, require_cached=bool(cfg.strict_pack))
    epoch_orders = [
        _epoch_batch_order(splits.g_train, splits.ct, us, rebalance=cfg.rebalance, seed=cfg.seed + ep * 17)
        for ep, (us, _, _) in enumerate(train_epochs)
    ]
    total_steps = max(1, sum(map(len, epoch_orders)) // cfg.grad_accum)
    steps_per_epoch = max(1, len(epoch_orders[0]) // cfg.grad_accum)
    warmup_steps = max(10, int(total_steps * cfg.warmup_frac))
    val_every = cfg.val_every_steps or max(1, steps_per_epoch // 2)

    parts = _fit_parts(cfg, device, sha)
    model, backbone = parts.model, parts.backbone
    mcfg = asdict(model.cfg)
    if not model.cfg.library_flash_analog:
        del mcfg["library_flash_analog"]
    if not model.cfg.library_topology:
        del mcfg["library_topology"]
    if model.cfg.library_route_events == "none":
        mcfg.pop("library_route_events", None)
    ema = EMA(parts.params, decay=ema_decay(cfg, steps_per_epoch))
    binding = {"config": _resume_config(cfg), "plan": _plan_binding(cfg),
               "plan_bytes": receipt.file_digest(Path(cfg.plan_cache)) if cfg.plan_cache else None}
    workers = min(cfg.workers, max(1, grant() - 1))
    val_ds = UnitBatchDataset(
        splits.store, splits.spectra, val_shapes, val_bucket, splits.g_val, splits.lists_val,
        val_us, splits.raw_peaks, cfg.seed + 1000, p_max=cfg.p_max, s_max=cfg.s_max, compute_ann=cfg.use_subformula_ann,
        adduct_carrier=adduct_carrier_array(backbone) if cfg.use_subformula_ann else None,
    )
    val_loader = _loader(val_ds, min(2, workers), device, cfg.seed + 1000)

    gauge_weight = 0.0 if cfg.strict_pack else cfg.gauge_weight
    opt_step, start_epoch, start_batch_idx, micro_in_step = 0, 0, 0, 0
    best_val_ce = float("inf")
    if resume_state is not None:
        state = resume_state
        del resume_state
        if (cfg.strict_pack or parts.selected) and not _resume_binding_matches(state.get("fit_binding"), binding):
            raise ValueError("resume must use the same optimizer recipe, initializers and packed roster")
        require_saved_order(model, list(model.parameters()), state["model"])
        model.load_state_dict(state["model"])
        _restore_backbone(parts, state)
        for o, osd in zip(parts.opts, state["optimizers"], strict=True):
            o.load_state_dict(osd)
        device_lrs(parts.opts)
        ema.load_state_dict(state["ema"])
        opt_step = int(state["step"])
        start_epoch = int(state["epoch"])
        start_batch_idx = int(state.get("batch_idx", 0))
        gauge_weight = float(state["gauge_weight"])
        best_val_ce = float(state["best_val_ce"])
        if "cpu_rng" in state:
            torch.random.set_rng_state(state["cpu_rng"])
            if use_cuda:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"Resumed {cfg.resume} at step {opt_step}/{total_steps}, epoch {start_epoch}, batch {start_batch_idx}", flush=True)
        del state

    (run_dir / "config.json").write_text(json.dumps({"train": asdict(cfg), "model": mcfg, "fit_binding": binding}, indent=2) + "\n")
    print(json.dumps({"mode": cfg.unfreeze_backbone_mode, "comparative": cfg.comparative, "epochs": cfg.epochs,
                      "total_steps": total_steps, "warmup_steps": warmup_steps, "val_every": val_every,
                      "strict_pack": bool(cfg.strict_pack)}), flush=True)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def record(values: dict) -> None:
        with log_path.open("a") as log:
            log.write(json.dumps(values) + "\n")

    def publish(vm: dict | None, ep: int, batch: int) -> None:
        nonlocal best_val_ce
        shared = {**checkpoint_metadata, "step": opt_step, "train_config": asdict(cfg), "model_config": mcfg,
                  "backbone_ckpt": cfg.backbone_ckpt, "gauge_weight": gauge_weight, "fit_binding": binding}
        with ema.applied():
            averaged = shared | _backbone_payload(parts) | {
                "val": vm, "model": {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()},
            }
        save_atomic(averaged, run_dir / "ema_last.pt")
        if vm is not None and vm["val_ce"] < best_val_ce:
            best_val_ce = vm["val_ce"]
            save_atomic(averaged, run_dir / "ema_best.pt")
        save_atomic(shared | _backbone_payload(parts) | {
            "epoch": ep, "batch_idx": batch, "best_val_ce": best_val_ce,
            "model": {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()},
            "ema": ema.state_dict(), "optimizers": [o.state_dict() for o in parts.opts],
            "cpu_rng": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if use_cuda else None,
        }, run_dir / "ckpt_last.pt")

    def validate(ep: int, *, averaged: bool) -> dict:
        if averaged:
            with ema.applied():
                stats = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight)
        else:
            stats = evaluate_val(backbone, model, val_loader, val_shapes, cfg, device, gauge_weight or 0.05)
        print(f"step {opt_step} VAL: {json.dumps({k: round(v, 4) for k, v in stats.items()})}", flush=True)
        record({"step": opt_step, "epoch": ep, **stats})
        return stats

    if not cfg.resume and not cfg.skip_initial_validation:
        validate(0, averaged=False)
    model.train()
    for opt in parts.opts:
        opt.zero_grad(set_to_none=True)
    acc = torch.zeros(len(_LOSS_STATS), device=device)
    stopped = False
    last_validation = -1
    for ep in range(start_epoch, len(train_epochs)):
        _, shapes, _ = train_epochs[ep]
        order = epoch_orders[ep]
        skip = start_batch_idx if ep == start_epoch else 0
        if skip >= len(order):
            continue
        dataset = _training_epoch(splits, cfg, train_epochs[ep], order[skip:], ep, backbone)
        loader = _loader(dataset, workers, device, cfg.seed + ep)
        layouts = [sh.layout()[0] for sh in shapes]
        for i, (b_id, dev_buf, pre) in enumerate(_BatchPrefetcher(loader, device), start=skip + 1):
            shape = shapes[b_id]
            v = _dev_buf_to_views(dev_buf, layouts[b_id])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                bb, bag, u = _batch_inputs(backbone, v, shape, cfg, pre, training=True)
                out = model(bb, bag)
            loss = _training_loss(out, bag, u, shape, cfg, gauge_weight)
            if not cfg.strict_pack and gauge_weight <= 0:
                gauge_weight = max(1e-3, cfg.gauge_share * float(loss.total.item()))
                loss = _training_loss(out, bag, u, shape, cfg, gauge_weight)

            step_loss = _regularize(loss.total, parts, cfg)
            torch._assert_async(torch.isfinite(step_loss), "nonfinite IsoFormer training loss")
            (step_loss / cfg.grad_accum).backward()
            acc.add_(_loss_totals(loss))
            micro_in_step += 1
            if micro_in_step < cfg.grad_accum:
                continue
            micro_in_step = 0
            scale = lr_at(opt_step, total_steps, warmup_steps, cfg) / cfg.lr
            log_step = (opt_step + 1) % cfg.log_every == 0 or opt_step + 1 == total_steps
            norm, components = _update(parts, ema, cfg, scale, diagnostics=log_step and bool(parts.selected))
            opt_step += 1

            if log_step:
                totals = dict(zip(_LOSS_STATS, acc.tolist(), strict=True))
                count = max(totals.pop("units"), 1.0)
                diagnostics = {f"grad_norm/{name}": round(float(v), 5) for name, v in components.items()}
                entry = {
                    "step": opt_step, "epoch": ep, "lr_scale": round(scale, 4),
                    **{k: round(v / count, 5) for k, v in totals.items()}, **diagnostics,
                    "grad_norm": round(float(norm), 4), "w_ll_mean": round(float(out.w_ll.detach().mean()), 4),
                    "elapsed_s": round(time.monotonic() - t_start_wall, 1),
                }
                print(f"step {opt_step}/{total_steps}: {json.dumps(entry)}", flush=True)
                record(entry)
                acc.zero_()
                release_random()

            due = opt_step % val_every == 0 or opt_step == total_steps
            stopped = bool(cfg.stop_after_sec and time.monotonic() - t_start_wall >= cfg.stop_after_sec and opt_step < total_steps)
            if due or stopped:
                vm = validate(ep, averaged=True) if due or (stopped and not cfg.strict_pack) else None
                if vm is not None:
                    last_validation = opt_step
                publish(vm, ep, i)
            if stopped:
                break
        if stopped:
            break
    if not stopped and last_validation != opt_step:
        publish(validate(cfg.epochs, averaged=True), cfg.epochs, 0)

    result = {
        "status": "paused" if stopped else "done", "opt_steps": opt_step,
        "best_val_ce": best_val_ce if math.isfinite(best_val_ce) else None,
        "gauge_weight": gauge_weight, "seconds": round(time.monotonic() - t_start_wall, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if use_cuda else 0.0,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("TRAIN RESULT:", json.dumps(result), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer trainer, profiler and CPU batch planner")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("profile", "train", "plan"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", default="runs/isoformer/stage1-1a")
        sp.add_argument("--backbone-ckpt", default=str(DEFAULT_CKPT))
        sp.add_argument("--backbone-sha256", default="")
        sp.add_argument("--unfreeze-backbone-mode", choices=("none", "heads", "top-gnn", "full"), default="none")
        sp.add_argument("--backbone-lr-scale", type=float, default=0.15)
        sp.add_argument("--backbone-l2-sp-weight", type=float, default=1e-3)
        sp.add_argument("--backbone-grad-checkpoint", action="store_true")
        sp.add_argument("--lists-path", default="")
        sp.add_argument("--edges-path", default="")
        sp.add_argument("--strict-pack", default="")
        sp.add_argument("--fit-exclusions", default="")
        sp.add_argument("--raw-spectra-store", default="")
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
        sp.add_argument("--use-carrier-product", action="store_true")
        sp.add_argument("--compile", action="store_true")
        sp.add_argument("--ctx-k", type=int, default=32)
        sp.add_argument("--hard-k", type=int, default=8)
        sp.add_argument("--hard-aux-weight", type=float, default=0.0)
        sp.add_argument("--r-only-weight", type=float, default=0.0)
        sp.add_argument("--p-max", type=int, default=256)
        sp.add_argument("--s-max", type=int, default=12)
        sp.add_argument("--epochs", type=int, default=2)
        sp.add_argument("--max-units", type=int, default=2)
        sp.add_argument("--grad-accum", type=int, default=2)
        sp.add_argument("--rank-pairs", type=int, default=1_500_000)
        sp.add_argument("--n-val-groups", type=int, default=500)
        sp.add_argument("--val-every-steps", type=int, default=0)
        sp.add_argument("--skip-initial-validation", action="store_true")
        sp.add_argument("--log-every", type=int, default=50)
        sp.add_argument("--hits", type=int, default=16)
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
            sp.add_argument("--trace-out", type=Path, help="save a Chrome CPU+CUDA trace of the tail updates")
            sp.add_argument("--trace-updates", type=int, default=3, help="number of tail updates to trace")
    args = p.parse_args(argv)
    cfg = TrainConfig(
        run_dir=args.run_dir,
        backbone_ckpt=args.backbone_ckpt,
        backbone_sha256=args.backbone_sha256,
        unfreeze_backbone_mode=args.unfreeze_backbone_mode,
        backbone_lr_scale=args.backbone_lr_scale,
        backbone_l2_sp_weight=args.backbone_l2_sp_weight,
        backbone_grad_checkpoint=args.backbone_grad_checkpoint,
        lists_path=args.lists_path,
        edges_path=args.edges_path,
        strict_pack=args.strict_pack,
        fit_exclusions=args.fit_exclusions,
        raw_spectra_store=args.raw_spectra_store,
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
        use_carrier_product=args.use_carrier_product,
        compile=args.compile,
        ctx_k=args.ctx_k,
        hard_k=args.hard_k,
        hard_aux_weight=args.hard_aux_weight,
        r_only_weight=args.r_only_weight,
        p_max=args.p_max,
        s_max=args.s_max,
        epochs=args.epochs,
        max_units=args.max_units,
        grad_accum=args.grad_accum,
        rank_pairs=args.rank_pairs,
        n_val_groups=args.n_val_groups,
        val_every_steps=args.val_every_steps,
        skip_initial_validation=args.skip_initial_validation,
        log_every=args.log_every,
        hits=args.hits,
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
        run_profile(cfg, steps=args.steps, trace_out=args.trace_out, trace_updates=args.trace_updates)
    elif args.cmd == "plan":
        run_plan(cfg)
    else:
        run_train(cfg)


if __name__ == "__main__":
    main()
