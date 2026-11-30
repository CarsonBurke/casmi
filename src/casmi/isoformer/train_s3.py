"""IsoFormer Stage 3 Unified Co-Trainer (`lists_s2` donor-centred + `lists_s3` multi-formula/C3/`ABSENT`).

Warm-starts cleanly from Stage 2 (`ema_best.pt`) with bit-exact step-0 parity:
  - New Stage 3 zero-init heads (`absent_head`, `ev_proj`, `fit_summary_proj`, `same_formula_bias`) train at 1.0x LR.
  - Stage 2 trunk trains at `--trunk-lr-scale 0.15` with `--trunk-l2-sp-weight 1e-2` L2-SP anchoring.
  - Each update accumulates one donor-centred `lists_s2` batch with the off-diagonal gauge and one
    unified `lists_s3` batch for absence detection, multi-formula arbitration, and evidence fusion.
  - A signed backbone can train jointly with the axial model and publishes its selected weights in the EMA.

Commands:
    python -m casmi.isoformer.train_s3 profile --s3-dir data/tmp/iso_unified_20261124/lists-s3-strict --steps 20
    python -m casmi.isoformer.train_s3 train --run-dir runs/isoformer/stage3-v1 \
        --s3-dir data/tmp/iso_unified_20261124/lists-s3-strict --epochs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from functools import cache, partial
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from casmi import receipt
from casmi.batchbuf import views
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import BACKBONE_MODES, extract_backbone, load_frozen_omni
from casmi.isoformer.checkpoints import (
    checkpoint_digest,
    load_checkpoint,
    require_frozen_backbone,
    row_context_metadata,
)
from casmi.isoformer.data import (
    KSEL,
    ROOT,
    PrecomputedBagCPU,
    adduct_carrier_array,
    build_peak_bag,
    load_kmine2_splits,
    transfer_precomputed,
)
from casmi.isoformer.intensity import truth_instance_mask
from casmi.isoformer.library_data import LibrarySidecar
from casmi.isoformer.loss import (
    contrastive_s2_loss,
    intensity_aux_loss,
    isoformer_loss,
    library_aux_loss,
    s3_con_perm_gauge_loss,
    s3_r_iso_perm_loss,
    stage3_bag_loss,
)
from casmi.isoformer.model import IsoFormer, IsoFormerConfig, p_absent_from_scores
from casmi.isoformer.stage3 import stage3_binding
from casmi.isoformer.stage3_data import (
    Stage3BagDataset,
    Stage3MetaBatch,
    Stage3Pack,
    load_stage3_splits,
    transfer_s3_meta,
)
from casmi.isoformer.train import (
    TrainConfig,
    UnitBatchDataset,
    _backbone_payload,
    _BatchPrefetcher,
    _epoch_batch_order,
    _FitParts,
    _l2_sp,
    _load_or_pack_plan,
    _optimizer_parts,
    _restore_backbone,
    _resume_config,
    _select_backbone,
    _update,
    _verified_backbone_digest,
    evaluate_val,
)
from casmi.omni.contracts import OmniShape
from casmi.omni.contracts import units as native_units
from casmi.omni.data import unit_instances
from casmi.omni.model import mask_ce_by_query
from casmi.training import EMA, GraphedUpdate, anchored_l2, device_lrs, ema_decay, lr_at, require_saved_order


@dataclass
class Stage3TrainConfig:
    run_dir: str = "runs/isoformer/stage3-strict-comp"
    s3_dir: str = "data/tmp/iso_unified_20261124/lists-s3-final"
    init_stage2: str = ""  # empty => strict fresh fit from sealed omni-np backbone (certified zero legacy exposure!)
    backbone_ckpt: str = "runs/omni/omni-np/sealed-v1/ema_3209.pt"
    backbone_sha256: str = ""
    unfreeze_backbone_mode: str = "none"
    backbone_lr_scale: float = 0.15
    backbone_emission_lr_scale: float = 0.0  # >0: separate gentler LR scale for non-mol_gnn backbone (emission/kinetic/query)
    backbone_l2_sp_weight: float = 0.001
    detach_ll_in_ce: bool = False  # detach bb.spec_ll inside ll_weighted during training (blocks CE corruption of V4 ll)
    backbone_grad_checkpoint: bool = False
    fast_counted_fit: bool = False
    groups: str = "data/tmp/omni_np_20261124/input-v1/groups"
    sel: str = str(KSEL)
    lists_s2_path: str = "data/tmp/omni_np_20261124/rivals-v1/lists.parquet"
    edges_s2_path: str = "data/tmp/omni_np_20261124/input-v1/edges.npz"
    plan_s2_cache: str = ""
    donor_plan_receipt: str = ""
    rebalance_s2: bool = False  # omni-np input-v1 is already balanced (14.1% e180, 19.3% pub NP)
    comparative: bool = True  # True = comparative arm; False = exact matched independent control
    d_model: int = 256
    n_heads: int = 8
    cross_heads: int = 8
    q_layers: int = 3
    ax_layers: int = 3
    ffn_mult: int = 2
    graph_adapter_layers: int = 2
    graph_adapter_ffn_mult: int = 4
    graph_adapter_lr_scale: float = 0.25
    l2_sp_weight: float = 1e-2
    epochs: int = 3
    s3_max_units: int = 4
    s2_max_units: int = 2
    p_max: int = 160
    s_max: int = 12
    ctx_k: int = 32
    hard_k: int = 8
    hits: int = 16
    peak_dropout: float = 0.10
    ev_dropout: float = 0.25
    n_ev_channels: int = 4
    n_val_groups: int = 500
    seed: int = 0
    optimizer: str = "normuon"
    lr: float = 3e-4
    muon_lr: float = 3e-3
    trunk_lr_scale: float = 0.15
    trunk_l2_sp_weight: float = 1e-2
    weight_decay: float = 0.02
    muon_wd: float = 0.02
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.08
    max_grad_norm: float = 1.0
    backbone_max_grad_norm: float = 0.0
    s2_loss_weight: float = 1.0
    s3_loss_weight: float = 1.0
    absent_bce_weight: float = 0.5
    qce_weight: float = 1.0
    hard_aux_weight: float = 0.5
    r_only_weight: float = 0.0
    s3_r_only_weight: float = 0.0
    s3_ll_att_weight: float = 0.0
    s3_ll_att_scale: float = 0.30
    s2_every: int = 1
    s2_accum: int = 1
    shuffle_s2: bool = False
    gauge_weight: float = 0.03
    truth_gauge_weight: float = 0.0
    s3_gauge_weight: float = 0.0
    s3_con_perm_gauge_weight: float = 0.0
    s3_perm_weight: float = 0.0
    s3_perm_p_sd_floor: float = 0.05
    s3_perm_var_weight: float = 1.0
    s3_perm_truth_weight: float = 1.0
    s3_perm_cov_weight: float = 0.5
    s3_perm_z_clip: float = 0.0
    dead_scan_safe_smin: bool = False
    grass_tau: float = 0.0
    ema_epochs: float = 0.25
    val_every_steps: int = 0
    log_every: int = 50
    workers: int = 2
    compile: bool = True
    schedule: str = "cosine"
    stop_after_sec: float = 0.0
    resume: str = ""
    use_cand_ev: bool = True
    use_fit_summary: bool = True
    use_absent_head: bool = True
    library_sidecar: str = ""
    library_dropout: float = 0.45
    library_separate_alignments: bool = False
    use_carrier_product: bool = False
    library_donor_readout: bool = False
    library_flash_analog: bool = False
    library_direct_logit: bool = False
    library_direct_gate_scale: float = 1.0
    library_topology: bool = False
    library_route_events: str = "none"
    lib_aux_weight: float = 0.0
    axial_peak_atom: bool = False
    frag_atom_bind: bool = True
    frag_atom_mask: bool = False
    frag_atom_mask_soft: bool = False
    spec_energy_physics: bool = False
    ce_dropout: float = 0.0
    mol_contrastive: bool = False
    mol_contrastive_fp: bool = False
    fp_sidecar: str = ""
    con_aux_weight: float = 0.0
    intensity_physics: bool = False
    conserved_peak_mass: bool = False
    int_aux_weight: float = 0.0
    gen_loss_weight: float = 0.0
    native_gen_physics: bool = False
    fragment_energy_pathways: bool = False
    gen_lin_weight: float = 0.5
    gen_miss_weight: float = 0.5
    strict_split: bool = False
    fixed_steps: int = 0  # A predetermined update count with no model selection on internal packs.
    fit_exclusions: str = ""
    # Stage 4 / E2E v6 upgrades (all default to exact legacy values for v1-v5 parity)
    d_q: int = 0
    q_heads: int = 0
    q_ffn_mult: int = 0
    n_fourier: int = 16
    q_peak_mlp: bool = False
    q_strip_density: bool = False
    d_con: int = 256
    fp_hidden: int = 0
    fp_mlp_dropout: float = 0.0
    con_zero_init_mol: bool = False
    con_init_scale: float = 0.0
    use_omni_readout: bool = False
    omni_r_dropout: float = 0.0
    init_qbag: str = ""
    qbag_lr_scale: float = 0.20
    qbag_l2_sp_weight: float = 1e-2
    scalar_lr_mult: float = 1.0


class _S3Prefetcher:
    """Overlaps H2D transfer for Stage 3 `(b_id, buf, pre, meta)` tuples on a dedicated CUDA stream."""

    def __init__(self, loader, device: torch.device):
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _to_dev(self, item: tuple[int, torch.Tensor, PrecomputedBagCPU, Stage3MetaBatch]):
        bk, buf, pre, meta = item
        return (
            int(bk),
            buf.to(self.device, non_blocking=True),
            transfer_precomputed(pre, self.device),
            transfer_s3_meta(meta, self.device),
        )

    def __iter__(self):
        it = iter(self.loader)
        if self.stream is None:
            for item in it:
                yield self._to_dev(item)
            return
        try:
            first = next(it)
        except StopIteration:
            return
        with torch.cuda.stream(self.stream):
            nxt = self._to_dev(first)

        def _rec(item):
            cs = torch.cuda.current_stream(self.device)
            item[1].record_stream(cs)
            for t in item[2]:
                if isinstance(t, torch.Tensor):
                    t.record_stream(cs)
            if item[2].route_plan is not None and item[2].route_plan.active_count:
                for t in item[2].route_plan:
                    if t.is_cuda:
                        t.record_stream(cs)
            for t in item[3]:
                if isinstance(t, torch.Tensor):
                    t.record_stream(cs)
            if item[3].library_features is not None:
                for t in item[3].library_features:
                    if t is not None:
                        t.record_stream(cs)

        for item in it:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            cur = nxt
            _rec(cur)
            with torch.cuda.stream(self.stream):
                nxt = self._to_dev(item)
            yield cur
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        _rec(nxt)
        yield nxt


def _build_stage3_model(cfg: Stage3TrainConfig, device: torch.device) -> tuple[IsoFormer, IsoFormerConfig, Path, object]:
    """Build Stage 3 model + frozen backbone: either strict fresh fit from sealed `omni-np` OR warm-start from Stage 2."""
    if cfg.init_stage2:
        init_path = Path(cfg.init_stage2)
        checkpoint_digest(init_path)
        ck = load_checkpoint(init_path)
        require_frozen_backbone(ck, init_path)
        base_cfg = IsoFormerConfig(**ck["model_config"])
        mcfg = replace(
            base_cfg,
            comparative=cfg.comparative,
            use_absent_head=cfg.use_absent_head,
            use_cand_ev=cfg.use_cand_ev,
            n_ev_channels=cfg.n_ev_channels,
            ev_dropout=cfg.ev_dropout,
            use_fit_summary=cfg.use_fit_summary,
            library_analog=bool(cfg.library_sidecar),
            library_dropout=cfg.library_dropout,
            library_separate_alignments=cfg.library_separate_alignments,
            use_carrier_product=cfg.use_carrier_product or base_cfg.use_carrier_product,
            library_donor_readout=cfg.library_donor_readout,
            library_flash_analog=cfg.library_flash_analog,
            library_direct_logit=cfg.library_direct_logit,
            library_direct_gate_scale=cfg.library_direct_gate_scale,
            library_topology=cfg.library_topology,
            library_route_events=cfg.library_route_events,
            axial_peak_atom=cfg.axial_peak_atom or base_cfg.axial_peak_atom,
            frag_atom_mask=cfg.frag_atom_mask or base_cfg.frag_atom_mask,
            frag_atom_mask_soft=cfg.frag_atom_mask_soft or base_cfg.frag_atom_mask_soft,
            spec_energy_physics=cfg.spec_energy_physics or base_cfg.spec_energy_physics,
            ce_dropout=cfg.ce_dropout or base_cfg.ce_dropout,
            mol_contrastive=cfg.mol_contrastive or base_cfg.mol_contrastive,
            mol_contrastive_fp=cfg.mol_contrastive_fp or base_cfg.mol_contrastive_fp,
            intensity_physics=cfg.intensity_physics or base_cfg.intensity_physics,
            conserved_peak_mass=cfg.conserved_peak_mass or base_cfg.conserved_peak_mass,
            detach_ll_in_ce=cfg.detach_ll_in_ce or base_cfg.detach_ll_in_ce,
        )
        bb_path = Path(ck.get("backbone_ckpt", cfg.backbone_ckpt))
        if ".snap" in bb_path.parts and "runs" in bb_path.parts:
            cand_rel = ROOT / Path(*bb_path.parts[bb_path.parts.index("runs") :])
            if cand_rel.exists():
                bb_path = cand_rel
        if not bb_path.is_absolute():
            bb_path = ROOT / bb_path
        backbone = load_frozen_omni(bb_path, device, fragment_energy_pathways=cfg.fragment_energy_pathways)
        model = IsoFormer(mcfg).to(device)
        model.load_stage2_weights(ck["model"], anchor_trunk=True)
        return model, mcfg, bb_path, backbone

    row_context_metadata(True)
    bb_path = Path(cfg.backbone_ckpt)
    if not bb_path.is_absolute():
        bb_path = ROOT / bb_path
    backbone = load_frozen_omni(bb_path, device, fragment_energy_pathways=cfg.fragment_energy_pathways)
    mcfg = IsoFormerConfig(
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
        dropout=0.1,
        frag_atom_bind=cfg.frag_atom_bind,
        row_context=True,
        anchor_bb_log_rho=True,
        use_subformula_ann=True,
        cand_struct_bias=cfg.comparative,
        use_absent_head=cfg.use_absent_head,
        use_cand_ev=cfg.use_cand_ev,
        n_ev_channels=cfg.n_ev_channels,
        ev_dropout=cfg.ev_dropout,
        use_fit_summary=cfg.use_fit_summary,
        library_analog=bool(cfg.library_sidecar),
        library_dropout=cfg.library_dropout,
        library_separate_alignments=cfg.library_separate_alignments,
        use_carrier_product=cfg.use_carrier_product,
        library_donor_readout=cfg.library_donor_readout,
        library_flash_analog=cfg.library_flash_analog,
        library_direct_logit=cfg.library_direct_logit,
        library_direct_gate_scale=cfg.library_direct_gate_scale,
        library_topology=cfg.library_topology,
        library_route_events=cfg.library_route_events,
        axial_peak_atom=cfg.axial_peak_atom,
        frag_atom_mask=cfg.frag_atom_mask,
        frag_atom_mask_soft=cfg.frag_atom_mask_soft,
        spec_energy_physics=cfg.spec_energy_physics,
        ce_dropout=cfg.ce_dropout,
        mol_contrastive=cfg.mol_contrastive,
        mol_contrastive_fp=cfg.mol_contrastive_fp,
        intensity_physics=cfg.intensity_physics,
        conserved_peak_mass=cfg.conserved_peak_mass,
        detach_ll_in_ce=cfg.detach_ll_in_ce,
        d_q=cfg.d_q,
        q_heads=cfg.q_heads,
        q_ffn_mult=cfg.q_ffn_mult,
        n_fourier=cfg.n_fourier,
        q_peak_mlp=cfg.q_peak_mlp,
        q_strip_density=cfg.q_strip_density,
        d_con=cfg.d_con,
        fp_hidden=cfg.fp_hidden,
        fp_mlp_dropout=cfg.fp_mlp_dropout,
        con_zero_init_mol=cfg.con_zero_init_mol or bool(cfg.init_qbag),
        con_init_scale=cfg.con_init_scale,
        use_omni_readout=cfg.use_omni_readout,
        omni_r_dropout=cfg.omni_r_dropout,
        dead_scan_safe_smin=cfg.dead_scan_safe_smin,
        grass_tau=cfg.grass_tau,
    )
    model = IsoFormer(mcfg).to(device)
    if cfg.init_qbag:
        qbag_path = Path(cfg.init_qbag)
        if not qbag_path.is_absolute():
            qbag_path = ROOT / qbag_path
        qck = load_checkpoint(qbag_path)
        loaded_q, missing_q = model.load_pretrained_qbag(
            qck.get("model", qck), anchor=cfg.qbag_l2_sp_weight > 0.0, zero_init_mol=True
        )
        print(
            f"Loaded pretrained Q_bag+Contrastive from {qbag_path.name}: {len(loaded_q)} tensors "
            f"(missing={len(missing_q)}, lr_scale={cfg.qbag_lr_scale}, l2_sp={cfg.qbag_l2_sp_weight})",
            flush=True,
        )
    if model.graph_adapter is not None:
        model.graph_adapter.load_from_omni(backbone)
        print(f"Initialised {cfg.graph_adapter_layers}L GraphAdapter from sealed backbone {bb_path.name} (L2-SP={cfg.l2_sp_weight})", flush=True)
    return model, mcfg, bb_path, backbone


@torch.no_grad()
def evaluate_s3_val(
    backbone,
    model: IsoFormer,
    val_loader: DataLoader,
    val_shapes: tuple[OmniShape, ...],
    cfg: Stage3TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Stage 3 validation bags: bag CE, absent AUROC/Brier, present Top-1, wrong-formula & anti-edit bias."""
    model.eval()
    layouts = [sh.layout()[0] for sh in val_shapes]
    tot = {"bag_ce": 0.0, "absent_bce": 0.0, "rank_ce": 0.0, "top1_p": 0.0, "n": 0.0, "np": 0.0, "na": 0.0}
    p_abs_all: list[np.ndarray] = []
    y_abs_all: list[np.ndarray] = []
    wf_top1 = 0.0
    edit_r_sum = 0.0
    edit_cnt = 0.0
    sf_r_sum = 0.0
    sf_cnt = 0.0

    for bk, dev_buf, pre, meta in _S3Prefetcher(val_loader, device):
        sh = val_shapes[bk]
        v = views(dev_buf, layouts[bk])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            bb_kw = {"intensity_physics": True} if model.cfg.intensity_physics else {}
            if model.cfg.library_route_events != "none" and meta.library_features is not None and pre.route_plan is None:
                bb_kw["fragment_routes"] = True
            bb = extract_backbone(backbone, v, sh, cfg.hits, read=True, carrier_product=model.cfg.use_carrier_product,
                                  omni_readout=model.cfg.use_omni_readout, **bb_kw)
            bag, _u = build_peak_bag(
                v, bb, sh, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k,
                peak_dropout=0.0, compute_ann=model.cfg.use_subformula_ann, pre=pre,
            )
            bag = bag._replace(
                cand_formula_id=meta.cand_formula_id,
                cand_ev=meta.cand_ev,
                cand_ev_valid=meta.cand_ev_valid,
            )
            out = model(bb, bag, library_features=meta.library_features, route_plan=pre.route_plan)
        assert out.z_absent is not None
        lo = stage3_bag_loss(
            out.score, out.z_absent, bag.cand_valid, meta.truth_idx, meta.bag_has_truth, meta.active,
            absent_bce_weight=cfg.absent_bce_weight, r_iso=out.r_iso, r_only_weight=cfg.s3_r_only_weight,
        )
        nb = float(lo.n_bags.item())
        np_ = float(lo.n_present.item())
        na_ = float(lo.n_absent.item())
        tot["n"] += nb
        tot["np"] += np_
        tot["na"] += na_
        tot["bag_ce"] += float(lo.bag_ce.item()) * nb
        tot["absent_bce"] += float(lo.absent_bce.item()) * nb
        tot["rank_ce"] += float(lo.rank_ce.item()) * np_
        tot["top1_p"] += float(lo.top1_present.item()) * np_

        act = meta.active & bag.cand_valid.any(dim=-1)
        if act.any():
            pa = p_absent_from_scores(out.score, out.z_absent, bag.cand_valid)[act].cpu().numpy()
            ya = (~meta.bag_has_truth[act]).cpu().numpy().astype(np.float32)
            p_abs_all.append(pa)
            y_abs_all.append(ya)

            # Wrong-formula Top-1 mistake rate on present bags
            pres = act & meta.bag_has_truth
            if pres.any():
                s_m = out.score.masked_fill(~bag.cand_valid, -1e9)
                top_idx = s_m.argmax(dim=-1)
                is_wf_top = meta.cand_is_wrong_formula.gather(1, top_idx[:, None]).squeeze(1)
                wf_top1 += float((is_wf_top & pres).sum().item())

            # Anti-edit prior audit: compare mean r_iso on non-truth certified_edit vs same_formula rivals
            is_truth_cell = torch.zeros_like(bag.cand_valid)
            if pres.any():
                is_truth_cell.scatter_(1, meta.truth_idx.clamp(0, bag.cand_valid.shape[1] - 1)[:, None], pres[:, None])
            neg = bag.cand_valid & (~is_truth_cell) & act[:, None]
            ed_m = neg & meta.cand_is_edit
            sf_m = neg & (~meta.cand_is_edit) & (~meta.cand_is_wrong_formula)
            if ed_m.any():
                edit_r_sum += float(out.r_iso[ed_m].sum().item())
                edit_cnt += float(ed_m.sum().item())
            if sf_m.any():
                sf_r_sum += float(out.r_iso[sf_m].sum().item())
                sf_cnt += float(sf_m.sum().item())

    model.train()
    n = max(tot["n"], 1.0)
    np_ = max(tot["np"], 1.0)
    p_cat = np.concatenate(p_abs_all) if p_abs_all else np.zeros(0)
    y_cat = np.concatenate(y_abs_all) if y_abs_all else np.zeros(0)
    auroc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) == 2 else float("nan")
    brier = float(np.mean((p_cat - y_cat) ** 2)) if len(p_cat) else float("nan")
    delta_edit_r = (edit_r_sum / max(edit_cnt, 1.0)) - (sf_r_sum / max(sf_cnt, 1.0)) if (edit_cnt > 0 and sf_cnt > 0) else 0.0
    return {
        "s3_bag_ce": round(tot["bag_ce"] / n, 4),
        "s3_absent_bce": round(tot["absent_bce"] / n, 4),
        "s3_absent_auroc": round(auroc, 4),
        "s3_absent_brier": round(brier, 4),
        "s3_rank_ce": round(tot["rank_ce"] / np_, 4),
        "s3_present_top1": round(tot["top1_p"] / np_, 4),
        "s3_wf_top1_rate": round(wf_top1 / np_, 4),
        "s3_edit_vs_sf_delta_r": round(delta_edit_r, 4),
        "s3_val_bags": tot["n"],
    }


def _make_s2_train_cfg(cfg: Stage3TrainConfig, mcfg: IsoFormerConfig, bb_path: Path) -> TrainConfig:
    return TrainConfig(
        run_dir=cfg.run_dir,
        backbone_ckpt=str(bb_path),
        groups=cfg.groups,
        sel=cfg.sel,
        lists_path=cfg.lists_s2_path,
        edges_path=cfg.edges_s2_path,
        plan_cache=cfg.plan_s2_cache,
        rebalance=cfg.rebalance_s2,
        comparative=mcfg.comparative,
        d_model=mcfg.d_model,
        n_heads=mcfg.n_heads,
        cross_heads=mcfg.cross_heads,
        q_layers=mcfg.q_layers,
        ax_layers=mcfg.ax_layers,
        ffn_mult=mcfg.ffn_mult,
        graph_adapter_layers=mcfg.graph_adapter_layers,
        graph_adapter_ffn_mult=mcfg.graph_adapter_ffn_mult,
        frag_atom_bind=mcfg.frag_atom_bind,
        row_context=mcfg.row_context,
        anchor_bb_log_rho=mcfg.anchor_bb_log_rho,
        use_subformula_ann=mcfg.use_subformula_ann,
        cand_struct_bias=mcfg.cand_struct_bias,
        use_carrier_product=mcfg.use_carrier_product,
        ctx_k=cfg.ctx_k,
        hard_k=cfg.hard_k,
        hard_aux_weight=cfg.hard_aux_weight,
        r_only_weight=cfg.r_only_weight,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        epochs=cfg.epochs if cfg.backbone_sha256 else max(cfg.epochs, 3),
        max_units=cfg.s2_max_units,
        grad_accum=2,
        n_val_groups=cfg.n_val_groups,
        seed=cfg.seed,
        hits=cfg.hits,
    )


def _joint_fit_parts(cfg: Stage3TrainConfig, model, backbone, sha: str | None) -> _FitParts:
    if cfg.init_stage2:
        head_ids = {id(p) for p in model.stage3_head_parameters()}
        scales = {id(p): (1.0 if id(p) in head_ids else cfg.trunk_lr_scale) for p in model.parameters()}
    elif model.graph_adapter is not None:
        scales = {id(p): cfg.graph_adapter_lr_scale for p in model.graph_adapter.parameters()}
    else:
        scales = {}
    if cfg.init_qbag:
        for p in model.pretrained_qbag_parameters():
            if not getattr(p, "scalar", False):
                scales[id(p)] = cfg.qbag_lr_scale
    selected, anchors = _select_backbone(cfg, backbone)
    params, opts = _optimizer_parts(model, backbone, selected, cfg, scales=scales)
    return _FitParts(backbone, model, selected, anchors, sha, params, opts)


def _s3_geometry(pack: Stage3Pack) -> dict:
    hasher = hashlib.sha256()
    arrays = (pack.query_to_bag, pack.unit_has_truth, pack.rs.u_off, pack.rs.item_off,
              pack.rs.i_mol, pack.rs.i_spec, pack.rs.i_cell, pack.rs.ends, pack.bucket,
              pack.cell_fid, pack.cell_is_true, pack.cell_ev, pack.cell_ev_valid)
    for values in arrays:
        hasher.update(f"{values.dtype.str}:{values.shape}".encode())
        hasher.update(memoryview(np.ascontiguousarray(values).reshape(-1)).cast("B"))
    return {"sha256": hasher.hexdigest(), "shapes": [asdict(shape) for shape in pack.shapes]}


def _stage3_optimizer_config(cfg: Stage3TrainConfig) -> dict:
    """Serialize Stage 3 optimizer config for signed resume receipts, preserving legacy equality only when semantics match."""
    optimizer_config = _resume_config(cfg)
    if not cfg.fast_counted_fit:
        optimizer_config.pop("fast_counted_fit", None)
    if not cfg.library_flash_analog:
        del optimizer_config["library_flash_analog"]  # Legacy optimizer receipts omit the disabled flag.
    if not cfg.library_direct_logit:
        optimizer_config.pop("library_direct_logit", None)
    if cfg.library_direct_gate_scale == 1.0:
        optimizer_config.pop("library_direct_gate_scale", None)
    if not cfg.library_topology:
        optimizer_config.pop("library_topology", None)
    if cfg.library_route_events == "none":
        optimizer_config.pop("library_route_events", None)
    if cfg.lib_aux_weight == 0.0:
        optimizer_config.pop("lib_aux_weight", None)
    if not cfg.intensity_physics:
        optimizer_config.pop("intensity_physics", None)
    if not cfg.conserved_peak_mass:
        optimizer_config.pop("conserved_peak_mass", None)
    if not cfg.detach_ll_in_ce:
        optimizer_config.pop("detach_ll_in_ce", None)
    if cfg.backbone_emission_lr_scale == 0.0:
        optimizer_config.pop("backbone_emission_lr_scale", None)
    if cfg.int_aux_weight == 0.0:
        optimizer_config.pop("int_aux_weight", None)
    if cfg.frag_atom_bind:
        optimizer_config.pop("frag_atom_bind", None)
    if not cfg.frag_atom_mask:
        optimizer_config.pop("frag_atom_mask", None)
    if not cfg.frag_atom_mask_soft:
        optimizer_config.pop("frag_atom_mask_soft", None)
    if not cfg.spec_energy_physics:
        optimizer_config.pop("spec_energy_physics", None)
    if cfg.ce_dropout == 0.0:
        optimizer_config.pop("ce_dropout", None)
    if not cfg.mol_contrastive:
        optimizer_config.pop("mol_contrastive", None)
    if not cfg.mol_contrastive_fp:
        optimizer_config.pop("mol_contrastive_fp", None)
    if not cfg.fp_sidecar:
        optimizer_config.pop("fp_sidecar", None)
    if cfg.con_aux_weight == 0.0:
        optimizer_config.pop("con_aux_weight", None)
    if not cfg.native_gen_physics:
        optimizer_config.pop("native_gen_physics", None)
    if not cfg.fragment_energy_pathways:
        optimizer_config.pop("fragment_energy_pathways", None)
    if cfg.gen_loss_weight == 0.0:
        optimizer_config.pop("gen_loss_weight", None)
        optimizer_config.pop("gen_lin_weight", None)
        optimizer_config.pop("gen_miss_weight", None)
    if cfg.s3_r_only_weight == 0.0 and cfg.r_only_weight == 0.0:
        optimizer_config.pop("s3_r_only_weight", None)
    if cfg.s3_ll_att_weight == 0.0:
        optimizer_config.pop("s3_ll_att_weight", None)
        optimizer_config.pop("s3_ll_att_scale", None)
    if cfg.s2_every == 1:
        optimizer_config.pop("s2_every", None)
    if cfg.truth_gauge_weight == 0.0:
        optimizer_config.pop("truth_gauge_weight", None)
    for k, default in (
        ("d_q", 0), ("q_heads", 0), ("q_ffn_mult", 0), ("n_fourier", 16),
        ("q_peak_mlp", False), ("q_strip_density", False), ("d_con", 256),
        ("fp_hidden", 0), ("fp_mlp_dropout", 0.0), ("con_zero_init_mol", False), ("con_init_scale", 0.0),
        ("use_omni_readout", False), ("omni_r_dropout", 0.0), ("init_qbag", ""), ("scalar_lr_mult", 1.0),
        ("backbone_max_grad_norm", 0.0), ("s2_accum", 1), ("shuffle_s2", False),
        ("s3_perm_p_sd_floor", 0.05), ("s3_perm_var_weight", 1.0), ("s3_perm_truth_weight", 1.0),
        ("s3_perm_cov_weight", 0.5), ("s3_perm_z_clip", 0.0), ("dead_scan_safe_smin", False), ("grass_tau", 0.0),
    ):
        if getattr(cfg, k) == default:
            optimizer_config.pop(k, None)
    if not cfg.init_qbag:
        optimizer_config.pop("qbag_lr_scale", None)
        optimizer_config.pop("qbag_l2_sp_weight", None)
    return optimizer_config


def _joint_fit_binding(cfg: Stage3TrainConfig, train: Stage3Pack, val: Stage3Pack, sha: str | None,
                       exclusion: dict | None, library: dict | None, *,
                       raw_spectra_store: Path | None = None) -> dict | None:
    if sha is None:
        return None
    s3 = Path(cfg.s3_dir)
    groups = Path(cfg.groups)
    paths = {
        "s2_members": groups / "members.parquet", "s2_candidates": groups / "cands.parquet",
        "s2_lists": Path(cfg.lists_s2_path), "s2_edges": Path(cfg.edges_s2_path),
        "s2_selection": Path(cfg.sel) / "s2.parquet",
        "s2_plan": Path(cfg.plan_s2_cache), "s3_manifest": s3 / "manifest.json",
        "s3_bags": s3 / "bags.parquet", "s3_lists": s3 / "lists_s3.parquet", "s3_edges": s3 / "edges.npz",
    }
    if cfg.init_stage2:
        paths["axial_init"] = Path(cfg.init_stage2)
    if cfg.fp_sidecar:
        paths["fp_sidecar"] = Path(cfg.fp_sidecar) / "manifest.json"
    s2_inputs = {"members": "s2_members", "candidates": "s2_candidates", "lists": "s2_lists",
                 "selection": "s2_selection", "edges": "s2_edges", "plan": "s2_plan"}
    digests = {name: receipt.file_digest(path) for name, path in paths.items()}
    witness = Path(cfg.donor_plan_receipt)
    staged = json.loads(witness.read_text())
    stage_cfg = staged["config"]
    stage_inputs = staged["inputs"]
    fit, development = _s3_geometry(train), _s3_geometry(val)
    if "backbone_checkpoint" in stage_inputs:
        from casmi.spectra import CORPUS

        raw = CORPUS / "spectra_store" if raw_spectra_store is None else raw_spectra_store
        if (stage_inputs["backbone_checkpoint"]["sha256"] != sha
                or library not in (stage_inputs["fit_r4"], stage_inputs["fit_r25"])
                or stage_inputs["raw_peak_offsets"] != receipt.file_digest(raw / "peak_off.npy")
                or stage_inputs["spectra_offsets"] != receipt.file_digest(groups / "spectra/off.npy")):
            raise ValueError("the backbone, Flash sidecar or spectra differ from the counted V4 fit")
    if (stage_cfg["donor_missing"] or cfg.fixed_steps <= 0 or cfg.fixed_steps > stage_cfg["steps"]
            or stage_cfg["s3_units"] != cfg.s3_max_units
            or stage_cfg["s3_inputs"] != stage3_binding(s3, s3 / "edges.npz")
            or max(stage_cfg["donor_widest"], stage_cfg["s3_widest"]) > cfg.hits
            or stage_cfg["s3_fit"] != fit or stage_cfg["s3_val"] != development
            or stage_inputs["blocked_bags"] != exclusion
            or any(stage_inputs[role] != digests[name] for role, name in s2_inputs.items())):
        raise ValueError("the signed donor/S3 plan differs from its exact CPU coverage and packing receipt")
    optimizer_config = _stage3_optimizer_config(cfg)
    if cfg.library_topology:
        digests["library_topology"] = receipt.file_digest(Path(cfg.library_sidecar) / "topology" / "manifest.json")
    return {
        "format": "stage3-kinetic-axial-v1", "config": optimizer_config, "backbone_sha256": sha,
        "inputs": digests, "donor_witness": receipt.file_digest(witness),
        "s3_plan": stage_inputs["s3_plan"], "fit_exclusions": exclusion, "library": library,
        "fit": fit, "val": development,
    }


def _fixed_result(run_dir: Path, step: int) -> None:
    receipt.write(run_dir / "result.json", {"step": step, "selection": "fixed_steps", "checkpoint": "ema_fixed.pt"})


def _native_truth_instances(v, shape, meta):
    """Use native cell IDs to select all measured candidate–scan rows of signed truths."""
    if meta is None:
        packed = native_units(v, shape)
        truth, active = packed.truth.reshape(-1), packed.member.reshape(-1)
    else:
        truth, active = meta.truth_idx, meta.bag_has_truth & meta.active
    cell = v["i_cell"].long()
    bag = cell.clamp(0, shape.cells - 1) // shape.cands
    live = torch.arange(shape.spectra, device=cell.device) < v["n"][1]
    scan = v["i_spec"].long().clamp(0, shape.uspectra - 1)
    query = v["q_query"].reshape(-1)[bag]
    owned = (query >= 0) & (v["s_query"][scan] == query)
    return live & owned & (cell >= 0) & (cell < shape.cells) & active[bag] & (cell % shape.cands == truth[bag])


def _s2_edge_limits(splits, us) -> np.ndarray:
    """Exact counts in packed batch order, independent of the sampled candidate permutation."""
    mol, scan, item_off, *_ = unit_instances(us, splits.lists_train)
    counts = splits.ct.instance_edges(mol, scan)
    if counts is None:
        raise ValueError("signed Stage 2 training requires counted instance edges")
    starts = np.r_[0, us.ends[:-1]]
    return np.add.reduceat(counts, item_off[starts], dtype=np.int64)


def _counted_capacity(shape, name, required, alignment=64):
    cap = getattr(shape, name)
    if required > cap:
        raise ValueError(f"live {name} count exceeds its signed capacity")
    quantum = max(alignment, 1 << max(0, required.bit_length() - 4))
    return min(cap, -(-required // quantum) * quantum)


def _tight_expansion(shape, pre):
    """Reduce device-only padded axes without recollating or remapping live rows."""
    counts = (pre.native_row_count, pre.native_pair_count, pre.native_peak_count, pre.edge_limit)
    if shape.lattice or any(n is None for n in counts):
        return shape
    limits = {}
    for name, live in zip(("item_rows", "pairs", "peaks", "edges"), counts, strict=True):
        # Native rows, pairs and peaks need a final dummy. The edge tape
        # needs only a nonempty capacity. Size classes avoid per-draw kernels.
        required = max(1, live + int(name != "edges"))
        limits[name] = _counted_capacity(shape, name, required)
    return replace(shape, **limits)


def _compact_native_extents(v, shape, chunks, formulas):
    """Keep the token-row and compact tape layout while shortening unused native output prefixes."""
    if chunks is None or formulas is None or shape.lattice or shape.edits:
        return v, shape
    tight = replace(shape,
                    chunks=_counted_capacity(shape, "chunks", max(1, chunks), alignment=32),
                    formulas=_counted_capacity(shape, "formulas", max(1, formulas)))
    return v | {
        "chunk_row": v["chunk_row"][:tight.chunks],
        "formulas": v["formulas"][:tight.formulas],
        "formula_mass": v["formula_mass"][:tight.formulas],
    }, tight


def _slice_forward(model, backbone, v, shape, pre, cfg: Stage3TrainConfig, mcfg: IsoFormerConfig, device,
                   *, meta: Stage3MetaBatch | None = None, require_edges: bool = False, compact_cell: bool = False,
                   tight_expansion: bool = False, compact_native: bool = False, apply_ce_dropout: bool = False):
    if require_edges and pre is not None:
        if tight_expansion:
            shape = _tight_expansion(shape, pre)
        if compact_native:
            v, shape = _compact_native_extents(v, shape, pre.native_chunk_count, pre.native_formula_count)
    ce_dropped = False
    if apply_ce_dropout and mcfg.ce_dropout > 0.0:
        v = mask_ce_by_query(v, mcfg.ce_dropout, shape.queries)
        ce_dropped = True
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        legacy_gen = cfg.gen_loss_weight > 0.0 and not cfg.native_gen_physics
        bb_kw = {}
        route_plan = pre.route_plan if pre is not None else None
        edge_limit = pre.edge_limit if pre is not None and require_edges else None
        if mcfg.intensity_physics or legacy_gen:
            bb_kw["intensity_physics"] = True
        if (mcfg.library_route_events != "none" and meta is not None and meta.library_features is not None
                and route_plan is None):
            bb_kw["fragment_routes"] = True
        if cfg.native_gen_physics:
            bb_kw.update(physics_mask=_native_truth_instances(v, shape, meta),
                         gen_lin_weight=cfg.gen_lin_weight, gen_veto_weight=cfg.gen_miss_weight)
        if mcfg.use_omni_readout:
            bb_kw["omni_readout"] = True
            if compact_cell and edge_limit is not None and pre.native_peak_count is not None:
                bb_kw["omni_cell_limits"] = (pre.native_peak_count, edge_limit)
        unfrozen = getattr(backbone, "_iso_unfrozen", False)
        bb = extract_backbone(backbone, v, shape, cfg.hits, read=(meta is not None and not unfrozen),
                              carrier_product=mcfg.use_carrier_product, **bb_kw)
        model_kw = {}
        if require_edges:
            torch._assert_async((bb.edge_overflow == 0).all(), "Stage 3 co-trainer kinetic edge overflow")
            if edge_limit is not None:
                torch._assert_async(bb.table.n == edge_limit, "Stage 3 co-trainer counted edge mismatch")
                model_kw["edge_limit"] = edge_limit
        if pre is not None and pre.active_rows is not None:
            model_kw["active_rows"] = pre.active_rows
        hard = {"hard_k": cfg.hard_k} if meta is None else {}
        bag, units = build_peak_bag(
            v, bb, shape, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k,
            peak_dropout=cfg.peak_dropout, compute_ann=mcfg.use_subformula_ann, pre=pre,
            ce_dropped=ce_dropped, **hard,
        )
        t_mask = None
        if legacy_gen and bag.inst_for_all is not None:
            if meta is None and units is not None:
                t_mask = truth_instance_mask(
                    bag.inst_for_all, bag.all_scan_valid,
                    units.truth.reshape(-1), units.member.reshape(-1), bb.spec_ll.shape[0],
                )
            elif meta is not None:
                t_mask = truth_instance_mask(
                    bag.inst_for_all, bag.all_scan_valid,
                    meta.truth_idx, meta.bag_has_truth & meta.active, bb.spec_ll.shape[0],
                )
        gen_kw = (
            {"truth_inst_mask": t_mask, "gen_lin_weight": cfg.gen_lin_weight, "gen_miss_weight": cfg.gen_miss_weight}
            if t_mask is not None
            else {}
        )
        if meta is None:
            out = model(bb, bag, **model_kw, **gen_kw)
        else:
            bag = bag._replace(cand_formula_id=meta.cand_formula_id, cand_ev=meta.cand_ev,
                               cand_ev_valid=meta.cand_ev_valid)
            perm_kw = (
                {"compute_s3_perm": True, "perm_truth_idx": torch.where(meta.bag_has_truth & meta.active, meta.truth_idx, -1)}
                if cfg.s3_perm_weight > 0.0 and model.training
                else {}
            )
            out = model(bb, bag, library_features=meta.library_features, route_plan=route_plan,
                        **model_kw, **gen_kw, **perm_kw)
    if cfg.native_gen_physics:
        out = out._replace(gen_loss=bb.native_gen_loss)
    return out, bag, units


def _stage2_objective(model, out2, bag2, u2, sh2, cfg):
    U2, K2, C2 = sh2.units, sh2.members, sh2.cands
    hc2 = bag2.hard_cols.view(U2, K2, C2)[:, 0, :] if bag2.hard_cols is not None else None
    lo2 = isoformer_loss(
        out2.ll_weighted.view(U2, K2, C2), out2.w_eff.view(U2, K2, C2), out2.r_iso.view(U2, K2, C2), u2,
        qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight, truth_gauge_weight=cfg.truth_gauge_weight,
        hard_cols=hc2, hard_aux_weight=cfg.hard_aux_weight, r_only_weight=cfg.r_only_weight,
    )
    l2_tot = lo2.total
    if cfg.int_aux_weight > 0.0 and out2.s_int is not None and model.intensity_physics is not None:
        tau_i = torch.exp(model.intensity_physics.log_tau_int.clamp(-2.0, 3.0))
        s_int2 = (out2.s_int * tau_i).view(U2, K2, C2)
        lo2_int = isoformer_loss(
            torch.zeros_like(s_int2), torch.ones_like(s_int2), s_int2, u2,
            qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight, truth_gauge_weight=cfg.truth_gauge_weight,
        )
        l2_tot = l2_tot + cfg.int_aux_weight * lo2_int.total
    if cfg.con_aux_weight > 0.0 and out2.s_con is not None and model.mol_contrastive is not None:
        tau_c = torch.exp(model.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
        l2_con = contrastive_s2_loss(
            out2.s_con.view(U2, K2, C2), tau_c, u2,
            qce_weight=cfg.qce_weight, gauge_weight=cfg.gauge_weight,
            truth_gauge_weight=cfg.truth_gauge_weight,
        )
        l2_tot = l2_tot + cfg.con_aux_weight * l2_con
    if cfg.gen_loss_weight > 0.0 and out2.gen_loss is not None:
        l2_tot = l2_tot + cfg.gen_loss_weight * out2.gen_loss
    return lo2, l2_tot


@cache
def _compiled_stage2_objective():
    return torch.compile(_stage2_objective, dynamic=True, fullgraph=True)


def _stage3_objective(model, out3, bag3, meta3, parts, cfg, mcfg, *, fast_anchor: bool = False):
    assert out3.z_absent is not None
    lo3 = stage3_bag_loss(
        out3.score, out3.z_absent, bag3.cand_valid, meta3.truth_idx, meta3.bag_has_truth, meta3.active,
        absent_bce_weight=cfg.absent_bce_weight, r_iso=out3.r_iso, r_only_weight=cfg.s3_r_only_weight,
        ll_weighted=out3.ll_weighted, ll_att_weight=cfg.s3_ll_att_weight, ll_att_scale=cfg.s3_ll_att_scale,
        s3_gauge_weight=cfg.s3_gauge_weight,
    )
    l3_tot = 0.5 * cfg.s3_loss_weight * lo3.total
    if cfg.int_aux_weight > 0.0 and out3.s_int is not None and model.intensity_physics is not None:
        tau_i = torch.exp(model.intensity_physics.log_tau_int.clamp(-2.0, 3.0))
        l_int_aux = intensity_aux_loss(
            out3.s_int, bag3.cand_valid, meta3.truth_idx, meta3.bag_has_truth, meta3.active,
            tau_int=tau_i,
        )
        l3_tot = l3_tot + 0.5 * cfg.s3_loss_weight * cfg.int_aux_weight * l_int_aux
    if cfg.con_aux_weight > 0.0 and out3.s_con is not None and model.mol_contrastive is not None:
        tau_c = torch.exp(model.mol_contrastive.log_tau_con.clamp(0.0, 3.5))
        l_con_aux = intensity_aux_loss(
            out3.s_con, bag3.cand_valid, meta3.truth_idx, meta3.bag_has_truth, meta3.active,
            tau_int=tau_c,
        )
        # Keep donor-centred S2 strictly dominant over un-centred S3 when CountFP is active (protects table_perm)
        s3_con_mult = 0.25 if mcfg.mol_contrastive_fp else 1.0
        l3_tot = l3_tot + 0.5 * s3_con_mult * cfg.s3_loss_weight * cfg.con_aux_weight * l_con_aux
        if cfg.s3_con_perm_gauge_weight > 0.0 and out3.s_con_perm is not None:
            l_con_perm = s3_con_perm_gauge_loss(
                out3.s_con_perm, tau_c, bag3.cand_mol, bag3.cand_valid,
                meta3.truth_idx, meta3.bag_has_truth, meta3.active,
            )
            l3_tot = l3_tot + 0.5 * cfg.s3_loss_weight * cfg.s3_con_perm_gauge_weight * l_con_perm
    if cfg.gen_loss_weight > 0.0 and out3.gen_loss is not None:
        l3_tot = l3_tot + 0.5 * cfg.s3_loss_weight * cfg.gen_loss_weight * out3.gen_loss
    if cfg.s3_perm_weight > 0.0 and out3.r_iso_perm is not None:
        l_s3_perm = s3_r_iso_perm_loss(
            out3.r_iso, out3.r_iso_perm, out3.perm_cols,
            bag3.cand_mol, bag3.cand_valid, meta3.truth_idx, meta3.bag_has_truth, meta3.active,
            var_weight=cfg.s3_perm_var_weight,
            truth_contrast_weight=cfg.s3_perm_truth_weight,
            cov_weight=cfg.s3_perm_cov_weight,
            p_sd_floor=cfg.s3_perm_p_sd_floor,
            z_clip=cfg.s3_perm_z_clip,
        )
        l3_tot = l3_tot + 0.5 * cfg.s3_loss_weight * cfg.s3_perm_weight * l_s3_perm
    if cfg.lib_aux_weight > 0.0 and out3.lib_out is not None and model.library_donor is not None:
        tau_a = torch.exp(model.library_donor.log_tau_analog.clamp(-2.0, 3.0))
        tau_e = torch.exp(model.library_donor.log_tau_exact.clamp(-2.0, 3.0))
        l_lib_aux = library_aux_loss(
            out3.lib_out.s_analog, out3.lib_out.s_exact,
            out3.lib_out.has_analog, out3.lib_out.has_exact,
            bag3.cand_valid, meta3.truth_idx, meta3.bag_has_truth, meta3.active,
            tau_analog=tau_a, tau_exact=tau_e,
        )
        l3_tot = l3_tot + 0.5 * cfg.s3_loss_weight * cfg.lib_aux_weight * l_lib_aux
    if cfg.init_stage2 and cfg.trunk_l2_sp_weight > 0.0:
        l3_tot = l3_tot + cfg.trunk_l2_sp_weight * model.trunk_l2_sp_loss()
    elif not cfg.init_stage2 and cfg.l2_sp_weight > 0.0:
        l3_tot = l3_tot + cfg.l2_sp_weight * model.l2_sp_loss()
    if cfg.init_qbag and cfg.qbag_l2_sp_weight > 0.0:
        l3_tot = l3_tot + cfg.qbag_l2_sp_weight * model.qbag_l2_sp_loss()
    if parts.anchors:
        penalty = anchored_l2 if fast_anchor else _l2_sp
        l3_tot = l3_tot + cfg.backbone_l2_sp_weight * penalty(tuple(parts.selected.values()), parts.anchors)
    return lo3, l3_tot


_PROBE_COLS = ("score", "ll_weighted", "r_iso")


def _frozen_reference(forward, backbone, device) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    active = backbone._iso_unfrozen
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            backbone._iso_unfrozen = False
            out, bag, _ = forward()
            values = tuple(getattr(out, name).detach().clone() for name in _PROBE_COLS)
            return values, bag.cand_valid.detach().clone()
    finally:
        backbone._iso_unfrozen = active


def _compare_initial_scores(reference, actual, bag) -> dict:
    values, live = reference
    torch.testing.assert_close(live, bag.cand_valid, rtol=0, atol=0)
    result = {}
    for column, before in zip(_PROBE_COLS, values, strict=True):
        after = getattr(actual, column).detach()
        a, b = before[live], after[live]
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)
        result[column] = {"max_abs": float((a - b).abs().max()), "equal_bytes": torch.equal(a, b)}
    tops = [scores.masked_fill(~live, -torch.inf).argmax(-1) for scores in (values[0], actual.score.detach())]
    torch.testing.assert_close(*tops, rtol=0, atol=0)
    return result | {"identical_top1": True, "live_cells": int(live.sum())}


def run_train_s3(cfg: Stage3TrainConfig, *, profile_steps: int = 0, verify_initial: bool = False) -> None:
    if cfg.native_gen_physics and (cfg.unfreeze_backbone_mode != "full" or cfg.gen_loss_weight <= 0.):
        raise ValueError("--native-gen-physics needs full unfreezing and a positive generative loss weight")
    if cfg.fragment_energy_pathways and not cfg.native_gen_physics:
        raise ValueError("--fragment-energy-pathways requires native generative supervision")
    if cfg.fixed_steps < 0:
        raise ValueError("the fixed update count must be nonnegative")
    if cfg.fixed_steps and profile_steps and (not cfg.backbone_sha256 or profile_steps > cfg.fixed_steps):
        raise ValueError("a throughput profile cannot issue a fixed-update checkpoint")
    if cfg.library_sidecar and cfg.use_cand_ev:
        raise ValueError("turn off scalar evidence in both arms when testing the library sidecar")
    if cfg.library_separate_alignments and not cfg.library_sidecar:
        raise ValueError("separate library alignments require a signed library sidecar")
    if cfg.library_flash_analog and (not cfg.library_sidecar or not cfg.library_donor_readout):
        raise ValueError("Flash analog training requires a signed library sidecar and library donor readout")
    if cfg.library_direct_logit and (not cfg.library_sidecar or not cfg.library_donor_readout):
        raise ValueError("direct library logit readout requires a signed library sidecar and library donor readout")
    if cfg.library_topology and (not cfg.library_flash_analog or not cfg.backbone_sha256):
        raise ValueError("library topology training requires signed Flash evidence and a counted backbone fit")
    if cfg.library_route_events == "live" and cfg.unfreeze_backbone_mode == "none":
        raise ValueError("live library route gradients require an unfrozen backbone")
    if cfg.lib_aux_weight < 0.0:
        raise ValueError("lib_aux_weight must be nonnegative")
    if cfg.lib_aux_weight > 0.0 and not cfg.library_direct_logit:
        raise ValueError("lib_aux_weight requires --library-direct-logit")
    if cfg.mol_contrastive_fp and not cfg.mol_contrastive:
        raise ValueError("--mol-contrastive-fp requires --mol-contrastive")
    if cfg.mol_contrastive_fp and not cfg.fp_sidecar:
        raise ValueError("--mol-contrastive-fp requires --fp-sidecar")
    if cfg.unfreeze_backbone_mode != "none" and not cfg.backbone_sha256:
        raise ValueError("joint Stage 3 training requires the independently attested backbone SHA-256")
    if verify_initial and (not profile_steps or cfg.unfreeze_backbone_mode == "none"):
        raise ValueError("initial parity requires a treatment profile")
    if cfg.backbone_sha256 and not cfg.plan_s2_cache:
        raise ValueError("signed Stage 3 training requires a matching CPU-built donor plan")
    if cfg.backbone_sha256 and (not cfg.donor_plan_receipt or not cfg.fixed_steps):
        raise ValueError("signed Stage 3 training requires an exact donor plan receipt and fixed update count")
    if cfg.backbone_lr_scale <= 0 or cfg.backbone_emission_lr_scale < 0 or cfg.backbone_l2_sp_weight < 0:
        raise ValueError("backbone LR scale must be positive and emission LR scale / L2-SP weight nonnegative")
    if not (0.0 <= cfg.ce_dropout <= 1.0):
        raise ValueError("ce_dropout must be in [0, 1]")
    rck = load_checkpoint(Path(cfg.resume)) if cfg.resume and profile_steps == 0 else None
    excluded = Path(cfg.fit_exclusions) if cfg.fit_exclusions else None
    exclusion_receipt = receipt.file_digest(excluded) if excluded is not None else None
    blocked_bags = pl.read_parquet(excluded, columns=["bag_id"])["bag_id"] if excluded is not None else None
    sidecar_path = Path(cfg.library_sidecar) if cfg.library_sidecar else None
    if sidecar_path is not None:
        sidecar_manifest = json.loads((sidecar_path / "manifest.json").read_text())
        required = sidecar_manifest["inputs"].get("blocked-fit-bags.parquet")
        if required is not None and required != exclusion_receipt:
            raise ValueError("the fit exclusions must match the library sidecar's signed blocked bags")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch._dynamo.config.recompile_limit = 32
    use_expandable_segments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        require_fp32_matmul(device)

    run_dir = Path(cfg.run_dir)
    if profile_steps == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    t_wall0 = time.monotonic()

    model, mcfg, bb_path, backbone = _build_stage3_model(cfg, device)
    backbone_sha = _verified_backbone_digest(cfg, bb_path)
    checkpoint_metadata = row_context_metadata(mcfg.row_context)
    model_config = asdict(mcfg)
    if not mcfg.library_flash_analog:
        del model_config["library_flash_analog"]  # Older serving archives accept the unchanged architecture.
    if not mcfg.library_direct_logit:
        model_config.pop("library_direct_logit", None)
    if mcfg.library_direct_gate_scale == 1.0:
        model_config.pop("library_direct_gate_scale", None)
    if not mcfg.library_topology:
        model_config.pop("library_topology", None)
    if mcfg.library_route_events == "none":
        model_config.pop("library_route_events", None)
    if not mcfg.intensity_physics:
        model_config.pop("intensity_physics", None)
    if not mcfg.conserved_peak_mass:
        model_config.pop("conserved_peak_mass", None)
    if not mcfg.frag_atom_mask:
        model_config.pop("frag_atom_mask", None)
    if not mcfg.frag_atom_mask_soft:
        model_config.pop("frag_atom_mask_soft", None)
    if not mcfg.spec_energy_physics:
        model_config.pop("spec_energy_physics", None)
    if mcfg.ce_dropout == 0.0:
        model_config.pop("ce_dropout", None)
    if not mcfg.mol_contrastive:
        model_config.pop("mol_contrastive", None)
    if not mcfg.mol_contrastive_fp:
        model_config.pop("mol_contrastive_fp", None)
    if not mcfg.detach_ll_in_ce:
        model_config.pop("detach_ll_in_ce", None)
    if cfg.compile and device.type == "cuda":
        model.compile_hot_blocks()

    splits = load_kmine2_splits(
        Path(cfg.groups), Path(cfg.sel),
        n_val_groups=cfg.n_val_groups, seed=cfg.seed,
        lists_path=Path(cfg.lists_s2_path), edges_path=Path(cfg.edges_s2_path),
    )
    s2_cfg = _make_s2_train_cfg(cfg, mcfg, bb_path)
    (val_us, val_shapes, val_bucket), s2_epochs = _load_or_pack_plan(
        splits, s2_cfg, require_cached=backbone_sha is not None,
    )
    s3_plan = None
    if backbone_sha is not None:
        witness = Path(cfg.donor_plan_receipt)
        s3_plan = witness.with_name("s3-plan.pt")
        expected = json.loads(witness.read_text())["inputs"]["s3_plan"]
        if receipt.file_digest(s3_plan) != expected:
            raise ValueError("the shared Stage 3 CPU plan does not match its exact packing receipt")
    # Open Stage 3 receipt stores independently (uses switch-pack/packed with appended switch rows, never legacy prefix!)
    s3_tr_pack, s3_val_pack, s3_store, s3_spectra, s3_raw_peaks = load_stage3_splits(
        Path(cfg.s3_dir), splits.val_groups,
        cands=64, max_units=cfg.s3_max_units, n_ev_channels=cfg.n_ev_channels, seed=cfg.seed,
        require_sealed_edges=(profile_steps == 0 or backbone_sha is not None),
        require_inherited_val=cfg.strict_split or bool(cfg.library_sidecar) or cfg.fixed_steps > 0,
        blocked_bags=blocked_bags,
        plan=s3_plan,
    )
    sidecar = None
    library_receipt = None
    if sidecar_path is not None:
        bags_dir = Path(cfg.s3_dir)
        stores = json.loads((bags_dir / "manifest.json").read_text())["stores"]
        sidecar = LibrarySidecar.open(sidecar_path, bags_dir, Path(stores["spectra"]), Path(stores["packed"]),
                                      donor_readout=mcfg.library_donor_readout, flash_analog=mcfg.library_flash_analog,
                                      topology=mcfg.library_topology, topology_fit=True)
        library_receipt = receipt.file_digest(sidecar_path / "manifest.json")
    tr_edge_counts = val_edge_counts = None
    edge_archive = Path(cfg.s3_dir) / "edges.npz"
    has_routes = mcfg.library_route_events != "none" and sidecar is not None
    if edge_archive.is_file() and (backbone_sha is not None or has_routes):
        costs = CostTables(s3_store, s3_spectra, edge_archive)
        tr_rs, val_rs = s3_tr_pack.rs, s3_val_pack.rs
        tr_edge_counts = costs.instance_edges(tr_rs.i_mol, tr_rs.i_spec)
        if not cfg.fixed_steps:
            val_edge_counts = costs.instance_edges(val_rs.i_mol, val_rs.i_spec)
        del costs
    print(
        f"Stage 3 loaded (comparative={mcfg.comparative}, strict_fresh={not bool(cfg.init_stage2)}, bb={bb_path.name}): "
        f"s3_store={len(s3_store.atom_off)-1:,} mols, s3_train={s3_tr_pack.n_bags} bags "
        f"(pres={s3_tr_pack.n_present}, abs={s3_tr_pack.n_absent}, batches={len(s3_tr_pack.rs.ends)}), "
        f"s3_val={s3_val_pack.n_bags} bags, enabled_ev={s3_tr_pack.enabled_ev_channels}",
        flush=True,
    )

    binding = _joint_fit_binding(cfg, s3_tr_pack, s3_val_pack, backbone_sha, exclusion_receipt, library_receipt)
    if cfg.fast_counted_fit and (binding is None or device.type != "cuda"):
        raise ValueError("fast counted fit requires a signed CUDA training plan")
    fast_geometry = (
        {"compact_cell": True, "tight_expansion": True, "compact_native": True} if cfg.fast_counted_fit else {}
    )
    stage2_objective = _compiled_stage2_objective() if cfg.fast_counted_fit and cfg.compile else _stage2_objective
    parts = _joint_fit_parts(cfg, model, backbone, backbone_sha)
    opts = parts.opts

    steps_per_epoch = len(s3_tr_pack.rs.ends)
    budget = steps_per_epoch * cfg.epochs
    if cfg.fixed_steps > budget:
        raise ValueError(f"the fixed update count exceeds the {budget} planned updates")
    total_steps = cfg.fixed_steps or max(1, budget)
    warmup_steps = max(10, int(total_steps * cfg.warmup_frac))
    val_every = cfg.val_every_steps or max(1, steps_per_epoch // 2)
    ema = EMA(parts.params, decay=ema_decay(cfg, steps_per_epoch))

    workers = min(cfg.workers, max(1, (grant() - 1) // 2))
    carrier = adduct_carrier_array(backbone) if mcfg.use_subformula_ann else None
    fp_sidecar = None
    if cfg.fp_sidecar:
        from casmi.isoformer.fp_sidecar import FpSidecar

        fp_sidecar = FpSidecar(Path(cfg.fp_sidecar))

    if not cfg.fixed_steps:
        s2_val_ds = UnitBatchDataset(
            splits.store, splits.spectra, val_shapes, val_bucket, splits.g_val, splits.lists_val, val_us, splits.raw_peaks,
            cfg.seed + 1000, p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=0.0, compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier, fp_sidecar=fp_sidecar,
        )
        s2_val_loader = DataLoader(s2_val_ds, batch_size=None, num_workers=min(2, workers),
                                   pin_memory=(device.type == "cuda"))
        s3_val_ds = Stage3BagDataset(
            s3_store, s3_spectra, s3_val_pack, s3_raw_peaks,
            p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=0.0, compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier, library_sidecar=sidecar, fp_sidecar=fp_sidecar,
            native_library_routes=mcfg.library_route_events != "none", instance_edges=val_edge_counts,
            precompute_cell_slots=True,
        )
        s3_val_loader = DataLoader(s3_val_ds, batch_size=None, num_workers=min(2, workers),
                                   pin_memory=(device.type == "cuda"))

    opt_step = 0
    start_epoch = 0
    start_batch = 0
    best_metric = float("inf")
    if rck is not None:
        if rck.get("fit_binding") != binding:
            raise ValueError("the signed Stage 3 optimizer recipe or physical plan changed since the checkpoint was written")
        if rck.get("library_receipt") != library_receipt:
            raise ValueError("the library sidecar changed since the checkpoint was written")
        if IsoFormerConfig(**rck["model_config"]) != mcfg:
            raise ValueError("the IsoFormer model configuration changed since the checkpoint was written")
        if rck.get("fixed_steps", 0) != cfg.fixed_steps:
            raise ValueError("the predetermined update budget changed since the checkpoint was written")
        if rck.get("fit_exclusion_receipt") != exclusion_receipt:
            raise ValueError("the Stage 3 fit exclusions changed since the checkpoint was written")
        if binding is not None:
            require_saved_order(model, list(model.parameters()), rck["model"])
        model.load_state_dict(rck["model"])
        _restore_backbone(parts, rck)
        for o, osd in zip(opts, rck["optimizers"], strict=True):
            o.load_state_dict(osd)
        device_lrs(opts)
        ema.load_state_dict(rck["ema"])
        opt_step = int(rck["step"])
        start_epoch = int(rck["epoch"])
        start_batch = int(rck.get("batch_idx", 0))
        best_metric = float(rck.get("best_metric", float("inf")))
        if cfg.fixed_steps:
            if opt_step > cfg.fixed_steps:
                raise ValueError("checkpoint is beyond the predetermined update count")
            if opt_step == cfg.fixed_steps:
                final = load_checkpoint(run_dir / "ema_fixed.pt")
                if (final.get("step") != opt_step or final.get("fixed_steps") != cfg.fixed_steps
                        or final.get("fit_binding") != binding
                        or final.get("backbone_sha256") != backbone_sha):
                    raise ValueError("the averaged checkpoint differs from the completed optimizer endpoint")
                _fixed_result(run_dir, opt_step)
                return
        if cfg.fixed_steps or binding is not None:
            torch.set_rng_state(rck["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(rck["gpu_rng"], device)
        print(f"Resumed Stage 3 from {cfg.resume}: step={opt_step}/{total_steps}, ep={start_epoch}, b={start_batch}", flush=True)
        del rck

    if profile_steps == 0:
        (run_dir / "config.json").write_text(json.dumps({
            "train": asdict(cfg), "model": model_config, "fit_binding": binding,
        }, indent=2) + "\n")

    def _save_all(vm: dict[str, float], ep_c: int, b_c: int) -> None:
        nonlocal best_metric
        with ema.applied():
            ema_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            ema_backbone = _backbone_payload(parts)
        payload = {
            **checkpoint_metadata,
            **ema_backbone,
            "step": opt_step,
            "train_config": asdict(cfg),
            "model_config": model_config,
            "backbone_ckpt": str(bb_path),
            "library_receipt": library_receipt,
            "fixed_steps": cfg.fixed_steps,
            "fit_exclusion_receipt": exclusion_receipt,
            "fit_binding": binding,
            "model": ema_sd,
            "val": vm,
        }
        save_atomic(payload, run_dir / "ema_last.pt")
        if cfg.fixed_steps:
            if opt_step == cfg.fixed_steps:
                save_atomic(payload, run_dir / "ema_fixed.pt")
        else:
            score_m = vm["s3_bag_ce"] + 0.5 * vm["val_ce"]
            if score_m < best_metric:
                best_metric = score_m
                save_atomic(payload, run_dir / "ema_best.pt")
        save_atomic(
            {
                **checkpoint_metadata,
                **_backbone_payload(parts),
                "step": opt_step,
                "epoch": ep_c,
                "batch_idx": b_c,
                "best_metric": best_metric,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizers": [o.state_dict() for o in opts],
                "ema": ema.state_dict(),
                "model_config": model_config,
                "library_receipt": library_receipt,
                "fixed_steps": cfg.fixed_steps,
                "fit_exclusion_receipt": exclusion_receipt,
                "fit_binding": binding,
                "rng": torch.get_rng_state(),
                "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            run_dir / "ckpt_last.pt",
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if profile_steps == 0 and opt_step == 0 and not cfg.fixed_steps:
        # Step-0 baseline val read (verifies exact Stage 2 parity + initial z_absent baseline!)
        with ema.applied():
            v2 = evaluate_val(backbone, model, s2_val_loader, val_shapes, s2_cfg, device, cfg.gauge_weight)
            v3 = evaluate_s3_val(backbone, model, s3_val_loader, s3_val_pack.shapes, cfg, device)
        vm0 = {**{k: round(float(v), 4) for k, v in v2.items()}, **v3}
        print(f"step 0 EMA VAL: {json.dumps(vm0)}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"step": 0, "kind": "val", **vm0}) + "\n")

    graphed = GraphedUpdate(parts.params, opts, ema, cfg.max_grad_norm) if cfg.fast_counted_fit else None
    step_times: list[float] = []
    prof_norms: list[torch.Tensor] = []
    init_scores = {}
    initial_parity = {}
    stop_now = False
    for ep in range(start_epoch, cfg.epochs):
        s2_us, s2_shapes, s2_bucket = s2_epochs[ep % len(s2_epochs)]
        s2_layouts = [sh.layout()[0] for sh in s2_shapes]
        s2_order = _epoch_batch_order(splits.g_train, splits.ct, s2_us, rebalance=cfg.rebalance_s2, seed=cfg.seed + ep * 31)
        if cfg.shuffle_s2 and not cfg.rebalance_s2 and len(s2_order) > 1:
            s2_order = np.random.default_rng(cfg.seed + ep * 31 + 7).permutation(s2_order)
        s3_rng = np.random.default_rng(cfg.seed + ep * 97 + 13)
        s3_order = s3_rng.permutation(len(s3_tr_pack.rs.ends))
        if ep == start_epoch and start_batch > 0:
            s3_order = s3_order[start_batch:]
            s2_runs = start_batch if cfg.s2_every <= 1 else (start_batch + cfg.s2_every - 1) // cfg.s2_every
            s2_consumed = s2_runs * max(1, cfg.s2_accum)
            if len(s2_order) > 0:
                s2_order = np.roll(s2_order, -(s2_consumed % len(s2_order)))

        s2_ds = UnitBatchDataset(
            splits.store, splits.spectra, s2_shapes, s2_bucket, splits.g_train, splits.lists_train, s2_us, splits.raw_peaks,
            cfg.seed + ep, batch_order=s2_order, p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=cfg.peak_dropout,
            compute_ann=mcfg.use_subformula_ann, adduct_carrier=carrier, fp_sidecar=fp_sidecar,
            precompute_cell_slots=True,
            edge_limits=_s2_edge_limits(splits, s2_us) if binding is not None and device.type == "cuda" else None,
        )
        s3_ds = Stage3BagDataset(
            s3_store, s3_spectra, s3_tr_pack, s3_raw_peaks,
            p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=cfg.peak_dropout, compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier, batch_order=s3_order,
            library_sidecar=sidecar, fp_sidecar=fp_sidecar,
            seed=cfg.seed + ep, native_library_routes=mcfg.library_route_events != "none",
            instance_edges=tr_edge_counts, precompute_cell_slots=True,        )
        loader_opts = dict(batch_size=None, num_workers=workers, prefetch_factor=3 if workers else None,
                           pin_memory=(device.type == "cuda"))
        s2_loader = DataLoader(s2_ds, **loader_opts, generator=torch.Generator().manual_seed(cfg.seed + ep * 2))
        s3_loader = DataLoader(s3_ds, **loader_opts, generator=torch.Generator().manual_seed(cfg.seed + ep * 2 + 1))
        s2_it = iter(_BatchPrefetcher(s2_loader, device))
        s3_layouts = [sh.layout()[0] for sh in s3_tr_pack.shapes]

        # Match the original Python float sums, in update order, without reading back every step.
        acc = torch.zeros(5, dtype=torch.float64, device=device)
        acc_count = 0
        last_s2_ce = torch.zeros((), dtype=torch.float32, device=device)
        b_offset = start_batch if ep == start_epoch else 0

        for loc_i, (bk3, buf3, pre3, meta3) in enumerate(_S3Prefetcher(s3_loader, device)):
            if profile_steps:
                t_s0 = time.perf_counter()

            # 1. Stage 2 donor-centred micro-batch(es) (pins b(c)=0 via offdiag_gauge/truth_gauge + sharpens isomers)
            run_s2 = (cfg.s2_every <= 1) or (opt_step % cfg.s2_every == 0)
            check_initial = verify_initial and opt_step == 0
            if run_s2:
                n_s2_sub = max(1, cfg.s2_accum)
                s2_ce_sum = torch.zeros((), dtype=torch.float32, device=device)
                for s2_sub in range(n_s2_sub):
                    try:
                        bk2, buf2, pre2 = next(s2_it)
                    except StopIteration:
                        s2_it = iter(_BatchPrefetcher(s2_loader, device))
                        bk2, buf2, pre2 = next(s2_it)
                    sh2 = s2_shapes[bk2]
                    v2 = views(buf2, s2_layouts[bk2])
                    call2 = (model, backbone, v2, sh2, pre2, cfg, mcfg, device)
                    if check_initial and s2_sub == 0:
                        ref2 = _frozen_reference(partial(_slice_forward, *call2, require_edges=True, apply_ce_dropout=True, **fast_geometry), backbone, device)
                    out2, bag2, u2 = _slice_forward(*call2, require_edges=binding is not None, apply_ce_dropout=True, **fast_geometry)
                    if check_initial and s2_sub == 0:
                        initial_parity["s2"] = _compare_initial_scores(ref2, out2, bag2)
                        del ref2
                    if profile_steps and opt_step == 0 and s2_sub == 0:
                        init_scores["s2"] = hashlib.sha256(out2.score.detach().float().contiguous().cpu().numpy()).hexdigest()
                    lo2, l2_tot = stage2_objective(model, out2, bag2, u2, sh2, cfg)
                    torch._assert_async(torch.isfinite(l2_tot), "nonfinite Stage 2 donor loss")
                    ((0.5 * cfg.s2_loss_weight / n_s2_sub) * l2_tot).backward()
                    s2_ce_sum = lo2.ce.detach() if n_s2_sub == 1 else (s2_ce_sum + lo2.ce.detach())
                    del bag2, out2, u2
                last_s2_ce = s2_ce_sum if n_s2_sub == 1 else (s2_ce_sum / n_s2_sub)

            # 2. Stage 3 unified multi-formula + certified_edit + ABSENT micro-batch
            sh3 = s3_tr_pack.shapes[bk3]
            v3 = views(buf3, s3_layouts[bk3])
            call3 = (model, backbone, v3, sh3, pre3, cfg, mcfg, device)
            if check_initial:
                ref3 = _frozen_reference(partial(_slice_forward, *call3, meta=meta3, require_edges=True, apply_ce_dropout=True, **fast_geometry), backbone, device)
            out3, bag3, _u3 = _slice_forward(*call3, meta=meta3, require_edges=binding is not None, apply_ce_dropout=True, **fast_geometry)
            if check_initial:
                initial_parity["s3"] = _compare_initial_scores(ref3, out3, bag3)
                del ref3
            if profile_steps and opt_step == 0:
                init_scores["s3"] = hashlib.sha256(out3.score.detach().float().contiguous().cpu().numpy()).hexdigest()
            lo3, l3_tot = _stage3_objective(model, out3, bag3, meta3, parts, cfg, mcfg, fast_anchor=cfg.fast_counted_fit)
            torch._assert_async(torch.isfinite(l3_tot), "nonfinite Stage 3 bag loss")
            l3_tot.backward()

            lrs = lr_at(opt_step, total_steps, warmup_steps, cfg) / cfg.lr
            log_step = (opt_step + 1) % cfg.log_every == 0
            gnorm, components = _update(parts, ema, cfg, lrs, diagnostics=bool(parts.selected) and (
                bool(profile_steps) or log_step), graphed=graphed)
            opt_step += 1

            acc.add_(torch.stack((last_s2_ce, lo3.bag_ce.detach(), lo3.absent_bce.detach(),
                                  lo3.top1_present.detach(), lo3.absent_acc.detach())))
            acc_count += 1

            if profile_steps > 0:
                if components:
                    prof_norms.append(torch.stack(tuple(components.values())))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t_s0) * 1000.0
                if loc_i >= 5:
                    step_times.append(dt_ms)
                if loc_i in (0, 4, 9, profile_steps - 1):
                    vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"profile step {loc_i}: {dt_ms:.1f}ms s2_ce={last_s2_ce.item():.4f} s3_ce={lo3.bag_ce.item():.4f} "
                        f"abs_bce={lo3.absent_bce.item():.4f} vram={vram:.2f}GiB",
                        flush=True,
                    )
                if loc_i + 1 >= profile_steps:
                    med = float(np.median(step_times)) if step_times else dt_ms
                    vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    norms = {}
                    if prof_norms:
                        samples = torch.stack(prof_norms).cpu().numpy()
                        norms = {name: {"median": float(np.median(values)), "zero": int((values == 0).sum())}
                                 for name, values in zip(components, samples.T, strict=True)}
                    print(
                        "STAGE3 PROFILE SUMMARY:",
                        json.dumps({
                            "steps_per_epoch": steps_per_epoch,
                            "median_step_ms": round(med, 2),
                            "mean_step_ms": round(float(np.mean(step_times)) if step_times else dt_ms, 2),
                            "est_epoch_min": round(med * steps_per_epoch / 60000.0, 2),
                            "peak_vram_gib": round(vram, 3),
                            "initial_score_sha256": init_scores,
                            "initial_parity": initial_parity,
                            "backbone_mode": cfg.unfreeze_backbone_mode,
                            "norms": norms,
                            "plan_s2": binding["inputs"]["s2_plan"] if binding is not None else None,
                            "plan_s3": binding["fit"]["sha256"] if binding is not None else None,
                        }),
                        flush=True,
                    )
                    return

            if opt_step % cfg.log_every == 0:
                s2_ce, s3_ce, abs_bce, top1_p, abs_acc, norm = torch.cat((acc, gnorm.reshape(1))).tolist()
                rec = {
                    "step": opt_step,
                    "epoch": ep,
                    "lr_scale": round(lrs, 4),
                    "s2_ce": round(s2_ce / acc_count, 4),
                    "s3_ce": round(s3_ce / acc_count, 4),
                    "abs_bce": round(abs_bce / acc_count, 4),
                    "top1_p": round(top1_p / acc_count, 4),
                    "abs_acc": round(abs_acc / acc_count, 4),
                    "grad_norm": round(norm, 3),
                    "elapsed_s": round(time.monotonic() - t_wall0, 1),
                }
                rec.update({f"grad_norm/{name}": round(float(norm), 5) for name, norm in components.items()})
                print(f"step {opt_step}/{total_steps}: {json.dumps(rec)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"kind": "train", **rec}) + "\n")
                acc.zero_()
                acc_count = 0

            if cfg.fixed_steps and opt_step == cfg.fixed_steps:
                _save_all({}, ep, b_offset + loc_i + 1)
                _fixed_result(run_dir, opt_step)
                return

            if not cfg.fixed_steps and opt_step % val_every == 0:
                with ema.applied():
                    v2m = evaluate_val(backbone, model, s2_val_loader, val_shapes, s2_cfg, device, cfg.gauge_weight)
                    v3m = evaluate_s3_val(backbone, model, s3_val_loader, s3_val_pack.shapes, cfg, device)
                vm = {**{k: round(float(v), 4) for k, v in v2m.items()}, **v3m}
                print(f"step {opt_step} EMA VAL: {json.dumps(vm)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": opt_step, "kind": "val", **vm}) + "\n")
                _save_all(vm, ep, b_offset + loc_i + 1)

            if cfg.stop_after_sec > 0 and (time.monotonic() - t_wall0) >= cfg.stop_after_sec:
                print(f"Reached stop_after_sec={cfg.stop_after_sec:.0f}s at step {opt_step}; saving resumable checkpoint.", flush=True)
                vm = {}
                if not cfg.fixed_steps:
                    with ema.applied():
                        v2m = evaluate_val(backbone, model, s2_val_loader, val_shapes, s2_cfg, device, cfg.gauge_weight)
                        v3m = evaluate_s3_val(backbone, model, s3_val_loader, s3_val_pack.shapes, cfg, device)
                    vm = {**{k: round(float(v), 4) for k, v in v2m.items()}, **v3m}
                    print(f"step {opt_step} STOP EMA VAL: {json.dumps(vm)}", flush=True)
                _save_all(vm, ep, b_offset + loc_i + 1)
                stop_now = True
                break
        if stop_now:
            break

    if not stop_now and profile_steps == 0:
        if cfg.fixed_steps:
            raise RuntimeError("training exhausted its plan before the predetermined update count")
        with ema.applied():
            v2m = evaluate_val(backbone, model, s2_val_loader, val_shapes, s2_cfg, device, cfg.gauge_weight)
            v3m = evaluate_s3_val(backbone, model, s3_val_loader, s3_val_pack.shapes, cfg, device)
        vm = {**{k: round(float(v), 4) for k, v in v2m.items()}, **v3m}
        print(f"FINAL step {opt_step} EMA VAL: {json.dumps(vm)}", flush=True)
        _save_all(vm, cfg.epochs, 0)
        (run_dir / "result.json").write_text(json.dumps({"step": opt_step, **vm}, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IsoFormer Stage 3 Unified Co-Trainer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("profile", "train"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", default="runs/isoformer/stage3-strict-comp")
        sp.add_argument("--s3-dir", default="data/tmp/iso_unified_20261124/lists-s3-strict")
        sp.add_argument("--init-stage2", default="")
        sp.add_argument("--backbone-ckpt", default="runs/omni/omni-np/sealed-v1/ema_3209.pt")
        sp.add_argument("--backbone-sha256", default="")
        sp.add_argument("--unfreeze-backbone-mode", choices=BACKBONE_MODES, default="none")
        sp.add_argument("--backbone-lr-scale", type=float, default=0.15)
        sp.add_argument("--backbone-emission-lr-scale", type=float, default=0.0,
                        help="separate LR scale for non-mol_gnn backbone modules (emission/kinetic/query); 0=match backbone-lr-scale")
        sp.add_argument("--backbone-l2-sp-weight", type=float, default=0.001)
        sp.add_argument("--detach-ll-in-ce", action="store_true",
                        help="detach bb.spec_ll inside ll_weighted during training so discriminative CE never corrupts V4 ll")
        sp.add_argument("--backbone-grad-checkpoint", action="store_true")
        sp.add_argument("--fast-counted-fit", action="store_true",
                        help="compact signed extents and R_cell, fuse the S2 loss when compiling, and capture stable updates")
        sp.add_argument("--groups", default="data/tmp/omni_np_20261124/input-v1/groups")
        sp.add_argument("--lists-s2-path", default="data/tmp/omni_np_20261124/rivals-v1/lists.parquet")
        sp.add_argument("--edges-s2-path", default="data/tmp/omni_np_20261124/input-v1/edges.npz")
        sp.add_argument("--plan-s2-cache", default="")
        sp.add_argument("--donor-plan-receipt", default="")
        sp.add_argument("--rebalance-s2", action="store_true")
        sp.add_argument("--comparative", type=int, default=1)
        sp.add_argument("--epochs", type=int, default=3)
        sp.add_argument("--s3-max-units", type=int, default=4)
        sp.add_argument("--s2-max-units", type=int, default=2)
        sp.add_argument("--p-max", type=int, default=160)
        sp.add_argument("--hits", type=int, default=16)
        sp.add_argument("--trunk-lr-scale", type=float, default=0.15)
        sp.add_argument("--trunk-l2-sp-weight", type=float, default=1e-2)
        sp.add_argument("--absent-bce-weight", type=float, default=0.5)
        sp.add_argument("--r-only-weight", type=float, default=0.0)
        sp.add_argument("--s3-r-only-weight", type=float, default=0.0,
                        help="un-centred r_iso-only CE on single-query S3 bags (default 0.0 to prevent NP structure prior drift)")
        sp.add_argument("--s3-ll-att-weight", type=float, default=0.0,
                        help="soft ll_weighted-attenuated present-bag CE weight (wakes trunk on close isomers without NP prior)")
        sp.add_argument("--s3-ll-att-scale", type=float, default=0.30,
                        help="scale applied to detached ll_weighted in soft-attenuated S3 ranking CE")
        sp.add_argument("--s2-every", type=int, default=1,
                        help="run Stage 2 donor-centred micro-batch every N steps (default 1; 2 cuts step time ~35-40%%)")
        sp.add_argument("--s2-accum", type=int, default=1,
                        help="Stage 2 donor micro-batches accumulated per Stage 3 step (default 1; 2 covers 100%% of S2 in 1 S3 epoch)")
        sp.add_argument("--shuffle-s2", action="store_true",
                        help="deterministically shuffle S2 batch order each epoch instead of iterating unshuffled prefix")
        sp.add_argument("--backbone-max-grad-norm", type=float, default=0.0,
                        help=">0: clip unfrozen backbone grads independently at this norm so backbone spikes never starve IsoFormer")
        sp.add_argument("--gauge-weight", type=float, default=0.03)
        sp.add_argument("--truth-gauge-weight", type=float, default=0.0,
                        help="off-diagonal gauge weight focused on unit truth columns under non-matching same-formula donors")
        sp.add_argument("--s3-gauge-weight", type=float, default=0.0,
                        help="off-diagonal and absent-bag gauge weight on S3 r_iso (zero shrinkage on truth cells)")
        sp.add_argument("--s3-con-perm-gauge-weight", type=float, default=0.0,
                        help="cross-bag permuted-spectrum cosine gauge on S3 MolContrastiveHead (kills CountFP NP prior)")
        sp.add_argument("--s3-perm-weight", type=float, default=0.0,
                        help="scale-normalized wrong-spectrum S3 r_iso anti-prior weight (truth contrast + var + cov)")
        sp.add_argument("--ev-dropout", type=float, default=0.25)
        sp.add_argument("--no-cand-ev", action="store_true")
        sp.add_argument("--library-sidecar", default="")
        sp.add_argument("--library-dropout", type=float, default=0.45)
        sp.add_argument("--library-separate-alignments", action="store_true")
        sp.add_argument("--use-carrier-product", action="store_true")
        sp.add_argument("--library-donor-readout", action="store_true")
        sp.add_argument("--library-flash-analog", action="store_true",
                        help="read Flash-Entropy features and exclude literal self-matches from donor analogs")
        sp.add_argument("--library-direct-logit", action="store_true",
                        help="add direct gated r_lib skip + neighbor_analog aggregates + C1/C3 absent split")
        sp.add_argument("--library-direct-gate-scale", type=float, default=1.0,
                        help="multiplier on zero-init library direct_gate (5.0 breaks <=15m AdamW gate stall)")
        sp.add_argument("--library-topology", action="store_true",
                        help="read signed native ion/site masks and the full-scan exact comparator")
        sp.add_argument("--library-route-events", choices=("none", "detach", "live"), default="none",
                        help="native joint drawn-fragment events with detached or live ion responsibilities")
        sp.add_argument("--lib-aux-weight", type=float, default=0.0,
                        help="auxiliary zero-prior CE weight on s_lib_analog / s_lib_exact (requires --library-direct-logit)")
        sp.add_argument("--axial-peak-atom", action="store_true")
        sp.add_argument("--graph-adapter-layers", type=int, default=2,
                        help="GraphAdapter layers on top of backbone tok_h (set 0 for end-to-end unfrozen trunk)")
        sp.add_argument("--no-frag-atom-bind", action="store_true",
                        help="disable redundant FragAtomRowBinder second fragment_pool (recommended for E2E unfrozen trunk)")
        sp.add_argument("--frag-atom-mask", action="store_true",
                        help="enable exact fragment-ion vs neutral-loss atom membership bias in Stream B Peak->Atom attention")
        sp.add_argument("--frag-atom-mask-soft", action="store_true",
                        help="soft head bank: half free global (0/0), 1/4 ion (+1.5/-1.5), 1/4 loss (-1/+1.5)")
        sp.add_argument("--spec-energy-physics", action="store_true",
                        help="spectrum-inferred effective CE (f_prec, mean/std rel_mz, w_entropy) for missing-CE H1/NP500")
        sp.add_argument("--ce-dropout", type=float, default=0.0,
                        help="training query-level CE->NaN dropout probability (bridges 92%-CE train to 0%-CE H1)")
        sp.add_argument("--mol-contrastive", action="store_true",
                        help="enable cleavage-free donor-centred contrastive Spectrum<->Graph dual-encoder head")
        sp.add_argument("--mol-contrastive-fp", action="store_true",
                        help="fuse 7,168-dim CountFP CSR tower into MolContrastiveHead z_mol")
        sp.add_argument("--fp-sidecar", default="",
                        help="path to CSR CountFP sidecar directory matching switch-pack/kmine2 rows")
        sp.add_argument("--con-aux-weight", type=float, default=0.0,
                        help="auxiliary contrastive CE (+ S2 donor-centred gauge) weight on s_con")
        sp.add_argument("--intensity-physics", action="store_true",
                        help="enable continuous MS2 peak-intensity residuals, full-spectrum distribution matching & competitor readout")
        sp.add_argument("--conserved-peak-mass", action="store_true",
                        help="use exact isotope-item conserved projected peak mass & JSD (`casmi.forward.peak_mass`)")
        sp.add_argument("--int-aux-weight", type=float, default=0.0,
                        help="auxiliary pure-spectral CE (+ S2 donor-centred gauge) on s_int (requires --intensity-physics)")
        sp.add_argument("--gen-loss-weight", type=float, default=0.0,
                        help="generative bilateral MS2 peak-intensity anchor L_gen on truth instances (anchors E2E unfreezing)")
        sp.add_argument("--native-gen-physics", action="store_true",
                        help="train with native conserved linear intensity and censored bright-peak absence")
        sp.add_argument("--fragment-energy-pathways", action="store_true",
                        help="condition cleavage fragments at each native energy node before formula pooling")
        sp.add_argument("--gen-lin-weight", type=float, default=0.5,
                        help="linear-intensity JSD or legacy intensity term weight inside L_gen")
        sp.add_argument("--gen-miss-weight", type=float, default=0.5,
                        help="missing-mass false-positive veto weight inside L_gen")
        sp.add_argument("--q-layers", type=int, default=3)
        sp.add_argument("--d-q", type=int, default=0)
        sp.add_argument("--q-heads", type=int, default=0)
        sp.add_argument("--q-ffn-mult", type=int, default=0)
        sp.add_argument("--n-fourier", type=int, default=16)
        sp.add_argument("--q-peak-mlp", action="store_true")
        sp.add_argument("--q-strip-density", action="store_true")
        sp.add_argument("--d-con", type=int, default=256)
        sp.add_argument("--fp-hidden", type=int, default=0)
        sp.add_argument("--fp-mlp-dropout", type=float, default=0.0)
        sp.add_argument("--con-zero-init-mol", action="store_true")
        sp.add_argument("--con-init-scale", type=float, default=0.0)
        sp.add_argument("--use-omni-readout", action="store_true")
        sp.add_argument("--omni-r-dropout", type=float, default=0.0)
        sp.add_argument("--s3-perm-p-sd-floor", type=float, default=0.05)
        sp.add_argument("--s3-perm-var-weight", type=float, default=1.0)
        sp.add_argument("--s3-perm-truth-weight", type=float, default=1.0)
        sp.add_argument("--s3-perm-cov-weight", type=float, default=0.5)
        sp.add_argument("--s3-perm-z-clip", type=float, default=0.0)
        sp.add_argument("--dead-scan-safe-smin", action="store_true")
        sp.add_argument("--grass-tau", type=float, default=0.0)
        sp.add_argument("--init-qbag", default="")
        sp.add_argument("--qbag-lr-scale", type=float, default=0.20)
        sp.add_argument("--qbag-l2-sp-weight", type=float, default=1e-2)
        sp.add_argument("--scalar-lr-mult", type=float, default=1.0)
        sp.add_argument("--strict-split", action="store_true")
        sp.add_argument("--fixed-steps", type=int, default=0)
        sp.add_argument("--fit-exclusions", default="", help="signed blocked-fit-bags.parquet for both arms")
        sp.add_argument("--workers", type=int, default=2)
        sp.add_argument("--stop-after-sec", type=float, default=0.0)
        sp.add_argument("--resume", default="")
        sp.add_argument("--no-compile", action="store_true")
        if name == "profile":
            sp.add_argument("--steps", type=int, default=20)
            sp.add_argument("--verify-initial-parity", action="store_true")
    args = p.parse_args(argv)
    cfg = Stage3TrainConfig(
        run_dir=args.run_dir,
        s3_dir=args.s3_dir,
        init_stage2=args.init_stage2,
        backbone_ckpt=args.backbone_ckpt,
        backbone_sha256=args.backbone_sha256,
        unfreeze_backbone_mode=args.unfreeze_backbone_mode,
        backbone_lr_scale=args.backbone_lr_scale,
        backbone_emission_lr_scale=args.backbone_emission_lr_scale,
        backbone_l2_sp_weight=args.backbone_l2_sp_weight,
        detach_ll_in_ce=args.detach_ll_in_ce,
        backbone_grad_checkpoint=args.backbone_grad_checkpoint,
        fast_counted_fit=args.fast_counted_fit,
        groups=args.groups,
        lists_s2_path=args.lists_s2_path,
        edges_s2_path=args.edges_s2_path,
        plan_s2_cache=args.plan_s2_cache,
        donor_plan_receipt=args.donor_plan_receipt,
        rebalance_s2=args.rebalance_s2,
        comparative=bool(args.comparative),
        epochs=args.epochs,
        s3_max_units=args.s3_max_units,
        s2_max_units=args.s2_max_units,
        p_max=args.p_max,
        hits=args.hits,
        trunk_lr_scale=args.trunk_lr_scale,
        trunk_l2_sp_weight=args.trunk_l2_sp_weight,
        absent_bce_weight=args.absent_bce_weight,
        r_only_weight=args.r_only_weight,
        s3_r_only_weight=args.s3_r_only_weight,
        s3_ll_att_weight=args.s3_ll_att_weight,
        s3_ll_att_scale=args.s3_ll_att_scale,
        s2_every=args.s2_every,
        s2_accum=args.s2_accum,
        shuffle_s2=args.shuffle_s2,
        backbone_max_grad_norm=args.backbone_max_grad_norm,
        gauge_weight=args.gauge_weight,
        truth_gauge_weight=args.truth_gauge_weight,
        s3_gauge_weight=args.s3_gauge_weight,
        s3_con_perm_gauge_weight=args.s3_con_perm_gauge_weight,
        s3_perm_weight=args.s3_perm_weight,
        s3_perm_p_sd_floor=args.s3_perm_p_sd_floor,
        s3_perm_var_weight=args.s3_perm_var_weight,
        s3_perm_truth_weight=args.s3_perm_truth_weight,
        s3_perm_cov_weight=args.s3_perm_cov_weight,
        s3_perm_z_clip=args.s3_perm_z_clip,
        dead_scan_safe_smin=args.dead_scan_safe_smin,
        grass_tau=args.grass_tau,
        ev_dropout=args.ev_dropout,
        use_cand_ev=not args.no_cand_ev,
        library_sidecar=args.library_sidecar,
        library_dropout=args.library_dropout,
        library_separate_alignments=args.library_separate_alignments,
        use_carrier_product=args.use_carrier_product,
        library_donor_readout=args.library_donor_readout,
        library_flash_analog=args.library_flash_analog,
        library_direct_logit=args.library_direct_logit,
        library_direct_gate_scale=args.library_direct_gate_scale,
        library_topology=args.library_topology,
        library_route_events=args.library_route_events,
        lib_aux_weight=args.lib_aux_weight,
        axial_peak_atom=args.axial_peak_atom,
        graph_adapter_layers=args.graph_adapter_layers,
        frag_atom_bind=not args.no_frag_atom_bind,
        frag_atom_mask=args.frag_atom_mask,
        frag_atom_mask_soft=args.frag_atom_mask_soft,
        spec_energy_physics=args.spec_energy_physics,
        ce_dropout=args.ce_dropout,
        mol_contrastive=args.mol_contrastive,
        mol_contrastive_fp=args.mol_contrastive_fp,
        fp_sidecar=args.fp_sidecar,
        con_aux_weight=args.con_aux_weight,
        intensity_physics=args.intensity_physics,
        conserved_peak_mass=args.conserved_peak_mass,
        int_aux_weight=args.int_aux_weight,
        gen_loss_weight=args.gen_loss_weight,
        native_gen_physics=args.native_gen_physics,
        fragment_energy_pathways=args.fragment_energy_pathways,
        gen_lin_weight=args.gen_lin_weight,
        gen_miss_weight=args.gen_miss_weight,
        q_layers=args.q_layers,
        d_q=args.d_q,
        q_heads=args.q_heads,
        q_ffn_mult=args.q_ffn_mult,
        n_fourier=args.n_fourier,
        q_peak_mlp=args.q_peak_mlp,
        q_strip_density=args.q_strip_density,
        d_con=args.d_con,
        fp_hidden=args.fp_hidden,
        fp_mlp_dropout=args.fp_mlp_dropout,
        con_zero_init_mol=args.con_zero_init_mol,
        con_init_scale=args.con_init_scale,
        use_omni_readout=args.use_omni_readout,
        omni_r_dropout=args.omni_r_dropout,
        init_qbag=args.init_qbag,
        qbag_lr_scale=args.qbag_lr_scale,
        qbag_l2_sp_weight=args.qbag_l2_sp_weight,
        scalar_lr_mult=args.scalar_lr_mult,
        strict_split=args.strict_split,
        fixed_steps=args.fixed_steps,
        fit_exclusions=args.fit_exclusions,
        workers=args.workers,
        stop_after_sec=args.stop_after_sec,
        resume=args.resume,
        compile=not args.no_compile,
    )
    run_train_s3(cfg, profile_steps=args.steps if args.cmd == "profile" else 0,
                 verify_initial=getattr(args, "verify_initial_parity", False))


if __name__ == "__main__":
    main()
