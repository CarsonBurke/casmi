"""Train an arm of the bag inverse model on the fit bags of one held-out fold, then judge that fold.

    uv run python -m casmi.models.inverse.bag.train --arm full --held 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.models.inverse.model import hidden_matrices
from casmi.models.inverse.regularization import muon_parity
from casmi.nn.batchring import BatchRing
from casmi.nn.cuda_graph import GraphedStep, StaticBatch, use_blocking_sync, use_expandable_segments
from casmi.nn.training import EMA, freeze_gc, lr_at, make_optimizers, set_lr_scale
from casmi.pipeline.crossfit import ROOT, folds

from . import hard, mine_s1_hard
from .batch import Shape
from .data import Fit, Loader, Recipe, Sampler
from .model import NOMINAL, BagConfig, BagEncoder, BagModel, unpack_bits
from .mol_pretrain import load_mol_pretrain_init
from .molecules import BITS, BITS_COUNT, WORDS, WORDS_COUNT, Molecules, bit_words, bit_words_count
from .spectra import CROSS_PEAKS, KIND_PEAK, UnitShape
from .structure import StructureConfig, StructureModel

RUNS = ROOT / "runs/inverse_base"
MASK_RATE = 0.15


@dataclass
class TrainConfig:
    arm: str = "full"
    held: int = 0
    held_extra: tuple[int, ...] = ()
    model: BagConfig = field(default_factory=BagConfig)
    recipe: Recipe = field(default_factory=Recipe)
    objective: str = "window"
    units: int = 128
    rows: int = 44
    row_len: int = 512
    entries: int = 1_600_000
    graph_rows: int = 960
    epochs: float = 12.0
    lr: float = 5e-4
    weight_decay: float = 0.05
    optimizer: str = "normuon"
    muon_lr: float = 5e-3
    muon_wd: float = 0.05
    ema_epochs: float = 0.5
    warmup_epochs: float = 1.0
    min_lr_frac: float = 0.05
    max_grad_norm: float = 1.0
    bit_weight: float = 100.0
    formula_loss_weight: float = 0.1
    inbatch_weight: float = 0.0
    swapguard_weight: float = 0.0
    cross_only_weight: float = 0.0
    cross_z_reg: float = 0.0
    cross_spec_grad_scale: float = 1.0
    s1_linear_weight: float = 0.0
    cross_unweighted: bool = False
    detach_s1_in_joint: bool = False
    muon_parity_opt: bool = False
    adam_io: bool = False
    head_lr_mult: float = 1.0
    balance: str = "np2"
    workers: int = 8
    seed: int = 0
    max_steps: int = 0
    save_epochs: tuple[int, ...] = ()

    def __post_init__(self):
        self.save_epochs = tuple(int(e) for e in self.save_epochs)
        self.held_extra = tuple(int(h) for h in self.held_extra)
        assert not hasattr(self.model, "raw_iso") or self.model.raw_iso == self.recipe.raw_iso
        assert not hasattr(self.model, "raw_iso_m2") or self.model.raw_iso_m2 == self.recipe.raw_iso_m2
        assert not hasattr(self.model, "balanced_cross_pool") or self.model.balanced_cross_pool == self.recipe.balanced_cross_pool
        assert not hasattr(self.model, "count_bits") or self.model.count_bits == self.recipe.count_bits

    @property
    def structure(self) -> bool:
        return isinstance(self.model, StructureConfig)

    def shape(self) -> Shape:
        C = self.recipe.cands
        K = self.recipe.cross_cands
        cp = getattr(self.model, "cross_peaks", CROSS_PEAKS)
        ws = WORDS_COUNT if getattr(self.model, "count_bits", False) else WORDS
        us = UnitShape(self.units, self.rows, self.row_len, cross_peaks=cp)
        if K:
            assert not self.model.use_ret
            M = self.units * K + 1
            return Shape(us, M, self.entries, self.graph_rows,
                         self.units * K if self.recipe.cross else 0, C, self.recipe.cross, self.structure,
                         word_cands=self.units * C, cross_cands=K, words=ws, cross_peaks=cp)
        M = self.units * C + 1
        return Shape(us, M, self.entries, self.graph_rows,
                     self.units * C if self.recipe.cross else 0, C, self.recipe.cross, self.structure,
                     words=ws, cross_peaks=cp)

    def record(self) -> dict:
        return asdict(self)


def arm_config(arm: str, held: int) -> TrainConfig:
    base = TrainConfig(arm=arm, held=held)
    if arm in ("full", "pretrained"):
        return base
    if arm == "fast":
        return replace(base, model=replace(base.model, cross_tokens=96, attn_dropout=0.0),
                       recipe=replace(base.recipe, same=11, other=4),
                       entries=900_000, graph_rows=512, epochs=10.0, inbatch_weight=0.25)
    if arm == "hard":
        return replace(base, model=replace(base.model, cross_tokens=96, attn_dropout=0.0),
                       recipe=replace(base.recipe, hard=8, same=4, other=3),
                       entries=900_000, graph_rows=512, epochs=10.0,
                       inbatch_weight=0.25, cross_only_weight=0.25, cross_unweighted=True)
    if arm == "no_multi":
        return replace(base, model=replace(base.model, multi=False), recipe=replace(base.recipe, multi=False))
    if arm == "no_bits":
        return replace(base, model=replace(base.model, bits=False))
    if arm == "no_formula":
        return replace(base, model=replace(base.model, formula=False), recipe=replace(base.recipe, other=0, same=31))
    if arm == "no_cross":
        return replace(base, model=replace(base.model, cross_layers=0), recipe=replace(base.recipe, cross=False))
    if arm == "control_a":
        m = BagConfig(d_model=384, n_layers=6, multi=False, bits=False, formula=False)
        r = Recipe(same=15, other=0, single_scan=True, multi=False, total_peaks=96, p_top=0.0, p_floor=0.0, p_ce_drop=0.0, ce_jitter=0.0)
        return replace(base, model=m, recipe=r, objective="inbatch", balance="uniform", units=256, rows=48, epochs=7.0, warmup_epochs=2.0)
    if arm == "v2":
        return replace(base,
                       model=replace(base.model, cross_layers=4, cross_tokens=96, fragment_cuts=3),
                       recipe=replace(base.recipe, hard=6, same=9, other=8, cuts=3),
                       entries=1_300_000, graph_rows=768, epochs=12.0)
    if arm == "v3":
        return replace(base,
                       model=replace(base.model, cross_layers=4, cross_tokens=96, fragment_cuts=3,
                                     use_ret=False, formula_laplace=True, bit_scale_max=100.0, bit_dropout=0.1),
                       recipe=replace(base.recipe, hard=6, same=9, other=8, cuts=3),
                       entries=1_300_000, graph_rows=768, epochs=12.0)
    if arm == "v4":
        return replace(base,
                       model=replace(base.model, cross_layers=3, cross_tokens=64, fragment_cuts=3,
                                     use_ret=False, formula_laplace=True, bit_scale_max=100.0, bit_dropout=0.1,
                                     attn_dropout=0.0, cross_physics=True, graph_fp_dropout=0.25,
                                     n_pool_queries=4, bit_mlp_hidden=1024, bit_joint_d=256,
                                     bit_bank_gate=True, mass_student_t=True),
                       recipe=replace(base.recipe, hard=10, same=11, other=10, cuts=3, cross_cands=7,
                                      p_ce_drop=0.40, p_single_scan=0.30, p_peak_drop=0.08, inten_jitter=0.15),
                       balance="np3",
                       units=256, rows=44, entries=520_000, graph_rows=416,
                       lr=7e-4, muon_lr=7e-3, epochs=12.0,
                       inbatch_weight=0.25, swapguard_weight=0.15, cross_only_weight=0.20,
                       muon_parity_opt=True, adam_io=True, head_lr_mult=2.0)
    if arm == "v4_1":
        return replace(base,
                       model=replace(base.model, cross_layers=3, cross_tokens=64, fragment_cuts=3,
                                     use_ret=False, formula_laplace=True, bit_scale_max=100.0, bit_dropout=0.20,
                                     attn_dropout=0.0, cross_physics=True, graph_fp_dropout=0.25,
                                     n_pool_queries=4, bit_mlp_hidden=768, bit_joint_d=0,
                                     bit_bank_gate=False, bit_bank_norm=True, mass_student_t=True),
                       recipe=replace(base.recipe, hard=8, same=8, other=7, cuts=3, cross_cands=7,
                                      p_ce_drop=0.35, p_single_scan=0.25, p_peak_drop=0.05, inten_jitter=0.12),
                       balance="np2",
                       units=256, rows=44, entries=520_000, graph_rows=416,
                       lr=6e-4, muon_lr=6e-3, epochs=12.0,
                       inbatch_weight=0.15, swapguard_weight=0.0, cross_only_weight=0.20,
                       muon_parity_opt=True, adam_io=True, head_lr_mult=1.0)
    if arm == "v5":
        return replace(base,
                       model=replace(base.model, n_layers=10, cross_layers=4, cross_tokens=96, fragment_cuts=3,
                                     use_ret=False, formula_laplace=True, formula_all_elements=True,
                                     bit_scale_max=100.0, bit_dropout=0.20, attn_dropout=0.0,
                                     cross_physics=True, graph_fp_dropout=0.25, rich_bonds=True,
                                     n_pool_queries=6, bit_mlp_hidden=768, bit_joint_d=0,
                                     bit_bank_gate=False, bit_bank_norm=True, bit_bank_weights=True,
                                     mass_student_t=True, mz_rope=True, attn_gate=True, v0_res=True, raw_iso=True),
                       recipe=replace(base.recipe, hard=8, same=8, other=7, cuts=3, cross_cands=7,
                                      p_ce_drop=0.35, p_single_scan=0.25, p_peak_drop=0.05, inten_jitter=0.12,
                                      raw_iso=True),
                       balance="np2",
                       units=256, rows=44, entries=520_000, graph_rows=416,
                       lr=6e-4, muon_lr=6e-3, epochs=14.0,
                       inbatch_weight=0.15, swapguard_weight=0.0, cross_only_weight=0.20,
                       muon_parity_opt=True, adam_io=True, head_lr_mult=1.0)
    if arm == "v5_1":
        return replace(base,
                       model=replace(base.model, n_layers=10, cross_layers=4, cross_tokens=96, fragment_cuts=3,
                                     use_ret=False, formula_laplace=True, formula_all_elements=True,
                                     bit_scale_max=100.0, bit_dropout=0.20, attn_dropout=0.0,
                                     cross_physics=True, graph_fp_dropout=0.25, rich_bonds=True,
                                     n_pool_queries=6, bit_mlp_hidden=768, bit_joint_d=0,
                                     bit_bank_gate=False, bit_bank_norm=True, bit_bank_weights=False,
                                     mass_student_t=True, mz_rope=True, attn_gate=True, v0_res=True, raw_iso=True),
                       recipe=replace(base.recipe, hard=8, same=8, other=7, cuts=3, cross_cands=7,
                                      p_ce_drop=0.35, p_single_scan=0.25, p_peak_drop=0.05, inten_jitter=0.12,
                                      raw_iso=True),
                       balance="np2",
                       units=256, rows=44, entries=520_000, graph_rows=416,
                       lr=6e-4, muon_lr=6e-3, epochs=12.0,
                       inbatch_weight=0.15, swapguard_weight=0.0, cross_only_weight=0.20,
                       muon_parity_opt=True, adam_io=True, head_lr_mult=1.0)
    if arm == "v6":
        return replace(base,
                       model=replace(base.model, n_layers=10, cross_layers=4, cross_tokens=129, cross_peaks=96,
                                     cross_buckets=((1344, 36), (320, 64), (128, 129)),
                                     fragment_cuts=3, use_ret=False, formula_laplace=True, formula_all_elements=True,
                                     bit_scale_max=100.0, bit_dropout=0.20, attn_dropout=0.0, graph_attn_dropout=0.0,
                                     cross_physics=True, graph_fp_dropout=0.25, rich_bonds=True,
                                     n_pool_queries=6, bit_mlp_hidden=1024, bit_joint_d=0,
                                     bit_bank_gate=False, bit_bank_norm=True, bit_bank_weights=False,
                                     count_bits=True, mass_student_t=True, mz_rope=True, attn_gate=True,
                                     v0_res=True, raw_iso=True),
                       recipe=replace(base.recipe, hard=8, same=8, other=7, cuts=3, cross_cands=7,
                                      p_ce_drop=0.35, p_single_scan=0.25, p_single_adduct=0.25,
                                      p_peak_drop=0.05, inten_jitter=0.12, raw_iso=True, count_bits=True,
                                      clean_scan_ppm=15.0, sort_by_glen=True),
                       balance="np2",
                       units=256, rows=44, entries=520_000, graph_rows=416,
                       lr=6e-4, muon_lr=6e-3, epochs=12.0,
                       inbatch_weight=0.15, swapguard_weight=0.0, cross_only_weight=0.20,
                       detach_s1_in_joint=True, muon_parity_opt=True, adam_io=True, head_lr_mult=1.0,
                       save_epochs=(6, 8, 10))
    if arm == "v7":
        return replace(base,
                       model=replace(base.model, n_layers=10, cross_layers=4, cross_tokens=129, cross_peaks=96,
                                     cross_buckets=((1728, 36), (416, 64), (160, 129)), cross_attn_gate=True,
                                     fragment_cuts=3, use_ret=False, formula_laplace=True, formula_all_elements=True,
                                     bit_scale_max=75.0, bit_dropout=0.28, attn_dropout=0.0, graph_attn_dropout=0.0,
                                     cross_physics=True, graph_fp_dropout=0.25, rich_bonds=True,
                                     n_pool_queries=6, bit_mlp_hidden=1024, bit_joint_d=0,
                                     bit_bank_gate=False, bit_bank_norm=True, bit_bank_weights=False,
                                     count_bits=True, mass_student_t=True, mz_rope=True, attn_gate=True,
                                     v0_res=True, raw_iso=True, raw_iso_m2=True, peak_iso=True),
                       recipe=replace(base.recipe, hard=10, same=8, other=5, cuts=3, cross_cands=9,
                                      p_ce_drop=0.35, p_single_scan=0.25, p_single_adduct=0.25,
                                      p_peak_drop=0.05, inten_jitter=0.12, raw_iso=True, raw_iso_m2=True,
                                      p_iso_drop=0.20, ppm_jitter_heavy=0.12, count_bits=True,
                                      clean_scan_ppm=15.0, sort_by_glen=True),
                       balance="np1_75",
                       units=256, rows=44, entries=700_000, graph_rows=576,
                       lr=6e-4, muon_lr=6e-3, epochs=9.0,
                       inbatch_weight=0.15, swapguard_weight=0.0, cross_only_weight=0.20,
                       detach_s1_in_joint=True, muon_parity_opt=True, adam_io=True, head_lr_mult=1.0,
                       save_epochs=(6, 7, 8))
    if arm == "v7_1":
        v7 = arm_config("v7", held)
        return replace(
            v7,
            arm="v7_1",
            recipe=replace(v7.recipe, window_ppm=15.0, ppm_jitter_heavy=0.15, unique_adduct_sample=True),
            rows=46,
        )
    if arm == "v8":
        v7_1 = arm_config("v7_1", held)
        return replace(
            v7_1,
            arm="v8",
            model=replace(
                v7_1.model,
                peak_iso=False,
                peak_physics=True,
                cross_curve=True,
                iso_physics=True,
                bit_joint_d=512,
            ),
            epochs=10.0,
            s1_linear_weight=0.5,
            save_epochs=(7, 8, 9),
        )
    if arm == "v8_1":
        v7_1 = arm_config("v7_1", held)
        return replace(
            v7_1,
            arm="v8_1",
            model=replace(
                v7_1.model,
                peak_iso=False,
                peak_physics=True,
                cross_curve=True,
                iso_physics=True,
                cross_logit_cap=15.0,
            ),
            recipe=replace(
                v7_1.recipe,
                p_cal_jitter=0.25,
                p_rare_adduct=0.5,
            ),
            cross_z_reg=2e-3,
        )
    if arm == "v9":
        v8_1 = arm_config("v8_1", held)
        return replace(
            v8_1,
            arm="v9",
            model=replace(v8_1.model, balanced_cross_pool=True),
            recipe=replace(v8_1.recipe, balanced_cross_pool=True, p_rare_adduct=0.35),
            cross_z_reg=5e-4,
        )
    if arm == "v9_1":
        v9 = arm_config("v9", held)
        return replace(
            v9,
            arm="v9_1",
            recipe=replace(v9.recipe, p_rare_adduct=0.40),
            cross_z_reg=7e-4,
            cross_spec_grad_scale=0.25,
        )
    if arm == "v10":
        v9_1 = arm_config("v9_1", held)
        return replace(
            v9_1,
            arm="v10",
            model=replace(v9_1.model, cross_bit_summary=True, cross_kv_ffn=True),
            recipe=replace(v9_1.recipe, s1_hard=6, s1_hard_pool=32, hard=5, same=7, other=5, p_rare_adduct=0.40),
            cross_z_reg=1e-3,
            cross_spec_grad_scale=0.35,
        )
    if arm == "pretrain_v5":
        return replace(base,
                       model=replace(base.model, n_layers=10, pretrain=True, attn_dropout=0.0,
                                     mz_rope=True, attn_gate=True, v0_res=True, raw_iso=True),
                       recipe=Recipe(same=0, other=0, cuts=0, cross=False, raw_iso=True),
                       entries=64_000, graph_rows=0, objective="pretrain", epochs=4.0, warmup_epochs=0.25)
    if arm == "pretrain":
        return replace(base, model=replace(base.model, pretrain=True, attn_dropout=0.0),
                       recipe=Recipe(same=0, other=0, cuts=0, cross=False),
                       entries=64_000, graph_rows=0, objective="pretrain", epochs=4.0, warmup_epochs=0.25)
    if arm == "control_b":
        r = Recipe(same=7, other=8, p_top=0.0, p_floor=0.0, p_ce_drop=0.0, ce_jitter=0.0, cuts=0, cross=False)
        return replace(base, model=StructureConfig(), recipe=r, objective="structure", balance="uniform", units=512, rows=1, row_len=8,
                       entries=512 * 16 * 330, graph_rows=0, epochs=24.0, warmup_epochs=0.96, lr=2.5e-3,
                       weight_decay=0.025, min_lr_frac=0.55, ema_epochs=0.5, bit_weight=64.0, max_grad_norm=0.0)
    raise ValueError(arm)


def pretrain_objective(model: BagModel, cfg: TrainConfig, v: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked peaks: `MASK_RATE` of a bag's peak m/z values (0.1 Da bins, so a peak is masked in every scan of the
    bag that has it, never copied from another) read as the mask token; from its state each predicts its nominal m/z
    (2,048 classes), its mass defect and its log intensity."""
    kind = v["tok_kind"]
    salt = torch.randint(1, 1 << 30, (1,), device=kind.device)
    key = (v["tok_unit"].long() * 1_000_003 + (v["tok_mz"] * 10).round().long()) * 2 + 1
    draw = ((key * (salt * 2 + 1) * -7046029254386353131) >> 40) & ((1 << 20) - 1)
    masked = (draw < int(MASK_RATE * (1 << 20))) & (kind == KIND_PEAK)
    out = model.peak_head(model.spec(v, masked)).float()
    mz, inten = v["tok_mz"], v["tok_int"]
    nominal = mz.round()
    l_nom = F.cross_entropy(out[:, :NOMINAL], nominal.long().clamp(0, NOMINAL - 1), reduction="none")
    l_def = (out[:, NOMINAL] - 10 * (mz - nominal)).square()
    l_int = (out[:, NOMINAL + 1] - torch.log(inten.clamp(min=1e-4)) / 4).square()
    w = masked.float()
    n = w.sum().clamp(min=1)
    terms = [(t * w).sum() / n for t in (l_nom, l_def, l_int)]
    acc = ((out[:, :NOMINAL].argmax(-1) == nominal.long()).float() * w).sum() / n
    return sum(terms), torch.stack([*terms, acc, torch.zeros_like(acc), n]).detach()


def objective(model: BagModel, cfg: TrainConfig, v: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if cfg.objective == "pretrain":
        return pretrain_objective(model, cfg, v)
    u, x = model.units(v)
    mol, states, valid = model.molecules(v)
    U, C = v["cand_valid"].shape
    cand_valid = v["cand_valid"]
    unit = cand_valid[:, 0]
    n_units = unit.sum().clamp(min=1)
    dev = cand_valid.device
    stats = []
    loss = torch.zeros((), device=dev)
    mols = mol[: U * C].view(U, C, -1) if mol is not None else None
    neg = torch.finfo(torch.float32).min
    K = cfg.recipe.cross_cands or C
    cross = None
    if cfg.objective == "inbatch":
        if model.cross is not None:
            s_g = cfg.cross_spec_grad_scale
            x_c = x if s_g >= 1.0 else (s_g * x + (1.0 - s_g) * x.detach())
            logits = model.cross_logits(x_c, v, states, valid, v["pair_unit"].long(), v["pair_mol"].long(), u=u).float()
            cross = torch.zeros(U * K + 1, device=dev).index_copy(0, v["pair_mol"].long(), logits)[: U * K].view(U, K)
        ret = model.scale() * (u["emb"] @ mol[: U * C].T).float()
        target = torch.arange(U, device=mol.device) * C
        key = _key(v["words"][: U * C])
        twin = (key[None] == key[target][:, None]) & (torch.arange(U * C, device=mol.device)[None] != target[:, None])
        ret = ret.masked_fill(~cand_valid.flatten()[None] | twin, neg)
        l_ret = (F.cross_entropy(ret, target, reduction="none") * unit).sum() / n_units
        loss = loss + l_ret
        stats.append(l_ret)
        own = ret.view(U, U, C)[torch.arange(U), torch.arange(U)]
        if cross is not None:
            c = cross.masked_fill(~cand_valid, neg)
            l_cross = (F.cross_entropy(c, torch.zeros(U, dtype=torch.long, device=c.device), reduction="none") * unit).sum() / n_units
            loss = loss + l_ret.new_tensor(1.0) * l_cross
            stats.append(l_cross)
            own = own + cross
        else:
            stats.append(torch.zeros_like(l_ret))
        joint = own.masked_fill(~cand_valid, neg)
    else:
        words = v["words"][: U * C].view(U, C, -1)
        need_s1_cache = bool(cfg.swapguard_weight or model.cfg.bits or getattr(model.cfg, "cross_bit_summary", False))
        s1_cache: dict[str, torch.Tensor] | None = {} if need_s1_cache else None
        terms = model.stage1(u, mols, words, v["cand_formula"], v["cand_ppm"], cache_out=s1_cache)
        s1 = sum(terms.values())
        if model.cross is not None:
            s_g = cfg.cross_spec_grad_scale
            x_c = x if s_g >= 1.0 else (s_g * x + (1.0 - s_g) * x.detach())
            p_mol = v["pair_mol"].long()
            pair_bits = None
            if getattr(model.cfg, "cross_bit_summary", False) and s1_cache is not None and "bits" in s1_cache:
                bits_k = s1_cache["bits"][:, :K].reshape(U * K, -1)
                pair_bits = F.pad(bits_k, (0, 0, 0, 1))[p_mol]
            logits = model.cross_logits(
                x_c, v, states, valid, v["pair_unit"].long(), p_mol, u=u, pair_bits=pair_bits
            ).float()
            cross = torch.zeros(U * K + 1, device=dev).index_copy(0, p_mol, logits)[: U * K].view(U, K)
        logw = v["cand_logw"]
        zero = torch.zeros(U, dtype=torch.long, device=dev)
        l1 = (F.cross_entropy((s1 + logw).masked_fill(~cand_valid, neg), zero, reduction="none") * unit).sum() / n_units
        if cfg.s1_linear_weight > 0.0 and "jcov" in terms:
            s1_lin = sum(val for k, val in terms.items() if k != "jcov")
            l1_lin = (F.cross_entropy((s1_lin + logw).masked_fill(~cand_valid, neg), zero, reduction="none") * unit).sum() / n_units
            l1 = (1.0 - cfg.s1_linear_weight) * l1 + cfg.s1_linear_weight * l1_lin
        loss = loss + l1
        stats.append(l1)
        joint = s1
        cv_j = cand_valid
        if cross is not None:
            s1_x = s1[:, :K]
            cv_j = cand_valid[:, :K]
            lw_x = v["cand_cross_logw"] if cfg.recipe.cross_cands else logw
            joint = s1_x + cross
            if cfg.cross_unweighted:
                j_logits = s1_x.detach() + cross
            elif cfg.detach_s1_in_joint:
                j_logits = s1_x.detach() + cross + lw_x
            else:
                j_logits = joint + lw_x
            l2 = (F.cross_entropy(j_logits.masked_fill(~cv_j, neg), zero, reduction="none") * unit).sum() / n_units
            loss = loss + l2
            if cfg.cross_z_reg > 0.0:
                valid_x = cv_j & unit[:, None]
                loss = loss + cfg.cross_z_reg * ((cross * cross) * valid_x).sum() / valid_x.float().sum().clamp(min=1.0)
            if cfg.cross_only_weight:
                same_f = (v["cand_formula"][:, :K] == v["cand_formula"][:, :1]).all(-1) & cv_j
                lx = (F.cross_entropy(cross.masked_fill(~same_f, neg), zero, reduction="none") * unit).sum() / n_units
                loss = loss + cfg.cross_only_weight * lx
            stats.append(l2)
        else:
            stats.append(torch.zeros_like(l1))
        pos_bits = s1_cache["bits"][:, 0] if (s1_cache is not None and "bits" in s1_cache) else None
        pos_zm = s1_cache["zm"][:, 0] if (s1_cache is not None and "zm" in s1_cache) else None
        if model.cfg.bits:
            truth = (pos_bits if pos_bits is not None else unpack_bits(words[:, 0])).float()
            bce = F.binary_cross_entropy_with_logits(u["bits"], truth, reduction="none").mean(-1)
            l_bit = (bce * unit).sum() / n_units
            loss = loss + cfg.bit_weight * l_bit
            stats.append(l_bit)
        else:
            stats.append(torch.zeros_like(l1))
        if model.cfg.formula:
            nll = -model.formula.loglik(u["formula"], v["cand_formula"][:, 0])
            l_f = (nll * unit).sum() / n_units
            loss = loss + cfg.formula_loss_weight * l_f
            stats.append(l_f)
        elif cfg.objective == "structure":
            l_r = _in_batch(model, u, mols[:, 0], words[:, 0], unit, bits_in=pos_bits) / n_units
            loss = loss + l_r
            stats.append(l_r)
        else:
            stats.append(torch.zeros_like(l1))
        if cfg.inbatch_weight:
            l_ib = _in_batch(model, u, mols[:, 0] if mols is not None else None, words[:, 0], unit,
                             bits_in=pos_bits, zm_in=pos_zm) / n_units
            loss = loss + cfg.inbatch_weight * l_ib
        if cfg.swapguard_weight:
            u_perm = {k: val.roll(1, 0) for k, val in u.items()}
            s_perm = sum(
                model.stage1_bits_and_jcov(
                    u_perm, None, bits_in=s1_cache["bits"], zm_in=s1_cache.get("zm")
                ).values()
            ).float()
            sf_p = (v["cand_formula"] == v["cand_formula"][:, :1]).all(-1) & cand_valid
            k_all = _key(words)
            twin_p = (k_all == k_all[:, 0].roll(1, 0)[:, None]).any(1)
            cnt_p = sf_p.sum(1)
            ok_p = unit & unit.roll(1, 0) & ~twin_p & (cnt_p >= 2)
            safe_p = torch.where(sf_p, s_perm, torch.full_like(s_perm, -1e9))
            safe_p = torch.where(ok_p[:, None], safe_p, torch.zeros_like(safe_p))
            logp_p = F.log_softmax(safe_p, dim=1)
            kl_p = -(torch.where(sf_p, logp_p, torch.zeros_like(logp_p)).sum(1) / cnt_p.clamp(min=1).float()) - torch.log(
                cnt_p.clamp(min=1).float()
            )
            l_sg = (kl_p * ok_p.float()).sum() / ok_p.float().sum().clamp(min=1)
            loss = loss + cfg.swapguard_weight * l_sg
        joint = joint.masked_fill(~cv_j, neg)
    top1 = ((joint[:, 1:] < joint[:, :1]).all(1).float() * unit).sum() / n_units
    stats += [top1, n_units.float()]
    return loss, torch.stack([s.detach().float() for s in stats])


KEY_MULT = torch.from_numpy(np.random.default_rng(0).integers(1 << 62, size=WORDS_COUNT, dtype=np.int64) * 2 + 1)
_KEY_MULTS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _key(words: torch.Tensor) -> torch.Tensor:
    w = words.shape[-1]
    k = (words.device, w)
    mult = _KEY_MULTS.get(k)
    if mult is None:
        mult = _KEY_MULTS[k] = KEY_MULT[:w].to(words.device)
    return (words * mult).sum(-1)


def _in_batch(model, u: dict, mol: torch.Tensor, words: torch.Tensor, unit: torch.Tensor,
              bits_in: torch.Tensor | None = None, zm_in: torch.Tensor | None = None) -> torch.Tensor:
    s = sum(model.stage1(u, mol, words, None, None, bits_in=bits_in, zm_in=zm_in).values()).float()
    key = _key(words)
    twin = (key[:, None] == key[None]) & ~torch.eye(len(words), dtype=torch.bool, device=s.device)
    live = unit[None] & unit[:, None] & ~twin
    neg = torch.finfo(torch.float32).min
    rows = s.masked_fill(~live, neg).logsumexp(1)
    cols = s.masked_fill(~live, neg).logsumexp(0)
    return torch.where(unit, 0.5 * (rows + cols) - s.diagonal(), 0.0).sum()


def bit_prior(fit: Fit, count_bits: bool = False) -> torch.Tensor:
    m = Molecules()
    ids = m.mol0 + np.unique(fit.mol_id)
    nb = BITS_COUNT if count_bits else BITS
    nw = WORDS_COUNT if count_bits else WORDS
    total = np.zeros(nb, np.float64)
    for a in range(0, len(ids), 8192):
        part = ids[a:a + 8192]
        off, idx, val = m.fingerprints(part)
        words = np.zeros((len(part), nw), np.uint64)
        if count_bits:
            bit_words_count(m.morgan(part), off, idx, val, words)
        else:
            bit_words(m.morgan(part), off, idx, words)
        total += np.unpackbits(words.view(np.uint8), axis=1, bitorder="little").sum(0)
    return torch.logit(torch.tensor((total + 0.5) / (len(ids) + 1), dtype=torch.float32))


class Step(GraphedStep):
    def __init__(self, model, cfg, opts, ema, batch, fn):
        super().__init__(batch, warmup=3)
        self.model, self.cfg, self.opts, self.ema, self.fn = model, cfg, opts, ema, fn
        self.params = [p for p in model.parameters() if p.requires_grad]
        dev = self.params[0].device
        self.totals = torch.zeros(8, device=dev, dtype=torch.float64)
        self.grad_norm = torch.zeros((), device=dev)

    def _prepare(self) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=True)

    def _body(self) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, stats = self.fn(self.batch.views)
        loss.backward()
        with torch.no_grad():
            if self.cfg.max_grad_norm:
                self.grad_norm.copy_(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm, foreach=True))
            else:
                self.grad_norm.copy_(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in self.params])))
            for o in self.opts:
                o.step()
            for o in self.opts:
                o.zero_grad(set_to_none=False)
            self.ema.update()
            self.totals[: len(stats)] += stats.double()
            self.totals[-1] += 1


def _epoch_indices(fit: Fit, balance: str, epoch_idx: int, rng: np.random.Generator, half_perm: list[np.ndarray]) -> np.ndarray:
    if balance == "uniform":
        return rng.permutation(len(fit.bag))
    if balance == "np2":
        nat = np.flatnonzero(fit.natural)
        mid = np.flatnonzero(~fit.natural & ~fit.synth & ~fit.timstof)
        half = np.flatnonzero(~fit.natural & (fit.timstof | fit.synth))
        if epoch_idx % 2 == 0 or not half_perm:
            half_perm[:] = [rng.permutation(half)]
        p = half_perm[0]
        split = len(p) // 2
        part = p[:split] if epoch_idx % 2 == 0 else p[split:]
        pool = np.concatenate([nat, nat, mid, part])
        return pool[rng.permutation(len(pool))]
    if balance == "np3":
        nat = np.flatnonzero(fit.natural)
        mid = np.flatnonzero(~fit.natural & ~fit.synth & ~fit.timstof)
        half = np.flatnonzero(~fit.natural & (fit.timstof | fit.synth))
        if epoch_idx % 4 == 0 or not half_perm:
            half_perm[:] = [rng.permutation(half)]
        p = half_perm[0]
        q = len(p) // 4
        k = epoch_idx % 4
        part = p[k * q : (k + 1) * q] if k < 3 else p[3 * q :]
        pool = np.concatenate([nat, nat, nat, mid, part])
        return pool[rng.permutation(len(pool))]
    if balance == "np1_75":
        nat = np.flatnonzero(fit.natural)
        mid = np.flatnonzero(~fit.natural & ~fit.synth & ~fit.timstof)
        half = np.flatnonzero(~fit.natural & (fit.timstof | fit.synth))
        if epoch_idx % 4 == 0 or not half_perm:
            half_perm[:] = [rng.permutation(half)]
        p = half_perm[0]
        q = len(p) // 4
        k = epoch_idx % 4
        skip_a = k * q
        skip_b = (k + 1) * q if k < 3 else len(p)
        part = np.concatenate([p[:skip_a], p[skip_b:]])
        pool = np.concatenate([nat, mid, part])
        return pool[rng.permutation(len(pool))]
    raise ValueError(balance)


def _steps_per_epoch(fit: Fit, balance: str, units: int) -> int:
    if balance == "uniform":
        return len(fit.bag) // units
    if balance == "np2":
        n_nat = int(fit.natural.sum())
        n_mid = int((~fit.natural & ~fit.synth & ~fit.timstof).sum())
        n_half = int((~fit.natural & (fit.timstof | fit.synth)).sum())
        return (2 * n_nat + n_mid + n_half // 2) // units
    if balance == "np3":
        n_nat = int(fit.natural.sum())
        n_mid = int((~fit.natural & ~fit.synth & ~fit.timstof).sum())
        n_half = int((~fit.natural & (fit.timstof | fit.synth)).sum())
        return (3 * n_nat + n_mid + n_half // 4) // units
    if balance == "np1_75":
        n_nat = int(fit.natural.sum())
        n_mid = int((~fit.natural & ~fit.synth & ~fit.timstof).sum())
        n_half = int((~fit.natural & (fit.timstof | fit.synth)).sum())
        return (n_nat + n_mid + n_half - n_half // 4) // units
    raise ValueError(balance)


def _bag_hidden_matrices(model: BagModel, adam_io: bool) -> list[torch.nn.Parameter]:
    hidden = hidden_matrices(model)
    if not adam_io:
        return hidden
    exclude: set[int] = set()
    exclude.update(id(m[0].weight) for m in (model.spec.peak_in, model.spec.scan_in, model.spec.bag_in))
    if getattr(model.spec, "peak_iso", None) is not None:
        exclude.add(id(model.spec.peak_iso.weight))
    if getattr(model.spec, "peak_phys", None) is not None:
        exclude.add(id(model.spec.peak_phys.weight))
    if model.cross is not None:
        exclude.add(id(model.cross.ann_in.weight))
        if getattr(model.cross, "curve_in", None) is not None:
            exclude.add(id(model.cross.curve_in.weight))
        if getattr(model.cross, "bit_summary", None) is not None:
            exclude.add(id(model.cross.bit_summary.weight))
        if getattr(model.cross, "kv_out_proj", None) is not None:
            exclude.add(id(model.cross.kv_out_proj.weight))
    if hasattr(model, "bit_head"):
        w = model.bit_head[-1].weight if isinstance(model.bit_head, torch.nn.Sequential) else model.bit_head.weight
        exclude.add(id(w))
    if hasattr(model, "formula"):
        exclude.add(id(model.formula.net[-1].weight))
    if hasattr(model, "mol_joint"):
        exclude.add(id(model.mol_joint.fc_in.weight))
    if hasattr(model, "spec_joint"):
        exclude.add(id(model.spec_joint[-1].weight))
    if hasattr(model, "bank_gate"):
        exclude.add(id(model.bank_gate[-1].weight))
    for layer in model.spec.layers:
        if getattr(layer, "attn_gate", None) is not None:
            exclude.add(id(layer.attn_gate.weight))
    if model.cross is not None:
        for layer in model.cross.blocks:
            if getattr(layer, "attn_gate", None) is not None:
                exclude.add(id(layer.attn_gate.weight))
    if getattr(model, "peak_head", None) is not None:
        exclude.add(id(model.peak_head[-1].weight))
    if model.out is not None:
        exclude.add(id(model.out.weight))
    if isinstance(model.mol.out, torch.nn.Linear):
        exclude.add(id(model.mol.out.weight))
    return [p for p in hidden if id(p) not in exclude]


def train(cfg: TrainConfig, run_dir: Path, init: dict[str, torch.Tensor] | None = None) -> tuple[BagModel, EMA, dict]:
    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    fold_gen = folds.generation()
    (run_dir / "config.json").write_text(json.dumps(cfg.record() | {"fold_generation": fold_gen}, indent=2) + "\n")
    dev = torch.device("cuda")
    if cfg.recipe.hard > 0 and not hard.is_current(cfg.held, cfg.recipe.hard):
        hard.build(cfg.held)
    if cfg.recipe.s1_hard > 0:
        s1_path = Path(cfg.recipe.s1_hard_dir) if cfg.recipe.s1_hard_dir else None
        min_s1_k = max(cfg.recipe.s1_hard, cfg.recipe.s1_hard_pool)
        assert mine_s1_hard.is_current(cfg.held, min_s1_k, path=s1_path), (
            f"missing or stale s1_hard bank for held={cfg.held}; run python -m casmi.models.inverse.bag.mine_s1_hard"
        )
    fit = Fit(cfg.held, clean_scan_ppm=cfg.recipe.clean_scan_ppm, held_extra=cfg.held_extra)
    n = len(fit.bag)
    steps_per_epoch = _steps_per_epoch(fit, cfg.balance, cfg.units)
    total = int(cfg.epochs * steps_per_epoch) if not cfg.max_steps else cfg.max_steps
    rng = np.random.default_rng(cfg.seed)
    plan: list[np.ndarray] = []
    half_perm: list[np.ndarray] = []
    ep = 0
    while len(plan) < total:
        order = _epoch_indices(fit, cfg.balance, ep, rng, half_perm)
        plan += [order[i:i + cfg.units] for i in range(0, len(order) - cfg.units + 1, cfg.units)]
        ep += 1
    plan = plan[:total]
    model = (StructureModel if cfg.structure else BagModel)(cfg.model).to(dev)
    if cfg.structure:
        with torch.no_grad():
            model.net.prior.copy_(bit_prior(fit).to(dev))
    elif cfg.model.bits and cfg.objective != "pretrain":
        with torch.no_grad():
            model.bit_prior.copy_(bit_prior(fit, count_bits=cfg.model.count_bits).to(dev))
    if init is not None:
        own = model.state_dict()
        assert init and all(k in own and own[k].shape == t.shape for k, t in init.items())
        model.load_state_dict(init, strict=False)
    if cfg.structure:
        opts = make_optimizers(model, [], cfg, stacked=False)
    else:
        hidden = _bag_hidden_matrices(model, cfg.adam_io)
        hidden_ids = {id(p) for p in hidden}
        lr_scale, blocks = muon_parity(model) if cfg.muon_parity_opt else ({}, {})
        blocks = {k: v for k, v in blocks.items() if k in hidden_ids}
        if init is not None and cfg.head_lr_mult != 1.0:
            for name, p in model.named_parameters():
                if p.requires_grad and id(p) not in hidden_ids and name not in init and not getattr(p, "scalar", False):
                    lr_scale[id(p)] = lr_scale.get(id(p), 1.0) * cfg.head_lr_mult
        opts = make_optimizers(model, hidden, cfg, lr_scale=lr_scale, blocks=blocks, stacked=True)
    ema = EMA([p for p in model.parameters() if p.requires_grad],
              1 - 1 / max(1.0, cfg.ema_epochs * steps_per_epoch), fused=True)
    shape = cfg.shape()
    batch = StaticBatch(shape, dev)
    fn = torch.compile(lambda v: objective(model, cfg, v), dynamic=False)
    step = Step(model, cfg, opts, ema, batch, fn)
    warmup = int(cfg.warmup_epochs * steps_per_epoch)
    names = {"window": ["l_stage1", "l_joint", "l_bit", "l_formula", "top1", "units"],
             "structure": ["l_stage1", "-", "l_bit", "l_in_batch", "top1", "units"],
             "inbatch": ["l_ret", "l_cross", "-", "-", "top1", "units"],
             "pretrain": ["l_nominal", "l_defect", "l_intensity", "accuracy", "-", "masked"]}[cfg.objective]
    use_ring = cfg.workers >= 2 and dev.type == "cuda"
    if use_ring:
        sampler = Sampler(fit, cfg.recipe, shape, cfg.seed, frag_cache_cap=16384)
        adduct_names = list(sampler.spectra.names)
        nbytes = shape.layout()[1]
        sizes = np.full(len(plan), nbytes, np.int64)
        ring = BatchRing(sizes, lambda j, b: sampler.batch(plan[j], j, b, zero=False),
                         cfg.workers, dev, slots=2 * cfg.workers)
        loader = None
        pinned = None
    else:
        ring = None
        loader = Loader(cfg.held, cfg.recipe, shape, cfg.seed, max(cfg.workers, 1), fit=fit)
        adduct_names = list(loader.sampler.spectra.names)
        pinned = torch.empty(shape.layout()[1], dtype=torch.uint8).pin_memory()
    save_at = {int(ep * steps_per_epoch): ep for ep in cfg.save_epochs if 0 < int(ep * steps_per_epoch) < total}
    with open(run_dir / "train.jsonl", "a") as log:
        start = time.time()
        model.train()
        waited = 0.0
        if ring is not None:
            uploads = ring.uploads()
            try:
                with freeze_gc():
                    for i, _, dev_buf in uploads:
                        waited = ring.waited
                        set_lr_scale(opts, lr_at(i, total, warmup, cfg) / cfg.lr)
                        step(dev_buf)
                        if (i + 1) % 100 == 0 or i + 1 == total:
                            t = step.totals.cpu().numpy()
                            step.totals.zero_()
                            k = max(t[-1], 1)
                            rec = {"step": i + 1, "of": total, "epoch": (i + 1) / steps_per_epoch, "seconds": time.time() - start,
                                   "waited": waited, "grad_norm": float(step.grad_norm), "lr_scale": lr_at(i, total, warmup, cfg) / cfg.lr}
                            rec |= {nm: float(t[j] / k) for j, nm in enumerate(names) if nm != "-"}
                            if not all(math.isfinite(x) for x in rec.values() if isinstance(x, float)):
                                raise FloatingPointError(rec)
                            log.write(json.dumps(rec) + "\n")
                            log.flush()
                            print(json.dumps(rec), flush=True)
                        if (i + 1) in save_at:
                            ep_s = save_at[i + 1]
                            torch.cuda.synchronize()
                            info_ep = {"steps": i + 1, "steps_per_epoch": steps_per_epoch, "fit_bags": n,
                                       "fold_generation": fold_gen, "epoch": ep_s,
                                       "train_seconds": time.time() - start, "waited_seconds": ring.waited}
                            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                                        "config": cfg.record(), "info": info_ep, "adduct_names": adduct_names},
                                       run_dir / f"ep{ep_s:02d}.pt")
            finally:
                uploads.close()
            waited = ring.waited
        else:
            try:
                with freeze_gc():
                    t_wait = time.time()
                    for i, buf, _ in loader(plan):
                        waited += time.time() - t_wait
                        set_lr_scale(opts, lr_at(i, total, warmup, cfg) / cfg.lr)
                        pinned.copy_(torch.from_numpy(buf))
                        step(pinned)
                        if (i + 1) % 100 == 0 or i + 1 == total:
                            t = step.totals.cpu().numpy()
                            step.totals.zero_()
                            k = max(t[-1], 1)
                            rec = {"step": i + 1, "of": total, "epoch": (i + 1) / steps_per_epoch, "seconds": time.time() - start,
                                   "waited": waited, "grad_norm": float(step.grad_norm), "lr_scale": lr_at(i, total, warmup, cfg) / cfg.lr}
                            rec |= {nm: float(t[j] / k) for j, nm in enumerate(names) if nm != "-"}
                            if not all(math.isfinite(x) for x in rec.values() if isinstance(x, float)):
                                raise FloatingPointError(rec)
                            log.write(json.dumps(rec) + "\n")
                            log.flush()
                            print(json.dumps(rec), flush=True)
                        if (i + 1) in save_at:
                            ep_s = save_at[i + 1]
                            if dev.type == "cuda":
                                torch.cuda.synchronize()
                            info_ep = {"steps": i + 1, "steps_per_epoch": steps_per_epoch, "fit_bags": n,
                                       "fold_generation": fold_gen, "epoch": ep_s,
                                       "train_seconds": time.time() - start, "waited_seconds": waited}
                            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                                        "config": cfg.record(), "info": info_ep, "adduct_names": adduct_names},
                                       run_dir / f"ep{ep_s:02d}.pt")
                        t_wait = time.time()
            finally:
                loader.close()
    torch.cuda.synchronize()
    info = {"steps": total, "steps_per_epoch": steps_per_epoch, "fit_bags": n, "fold_generation": fold_gen,
            "train_seconds": time.time() - start, "waited_seconds": waited}
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "config": cfg.record(), "info": info,
                "adduct_names": adduct_names}, run_dir / "last.pt")
    return model, ema, info


def load_pretrain_init(path: str | Path, held: int) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    held_pre = ckpt["config"]["held"]
    assert held_pre in (held, -2), f"pretrain held {held_pre} != {held} (and != -2 all-excluded)"
    if held != -1:
        assert ckpt.get("info", {}).get("fold_generation") == folds.generation(), "pretrain fold_generation mismatch"
    sd = ckpt["model"]
    valid_fields = set(BagConfig.__dataclass_fields__)
    pcfg = BagConfig(**{k: v for k, v in ckpt["config"]["model"].items() if k in valid_fields})
    if ckpt.get("ema") is None and sd and all(k.startswith("spec.") for k in sd):
        spec_sd = BagEncoder(pcfg).state_dict()
        want = {f"spec.{k}": v.shape for k, v in spec_sd.items() if k != "mask_token"}
        got = {k: t.detach().clone() for k, t in sd.items() if k != "spec.mask_token"}
        assert set(got) == set(want) and all(got[k].shape == want[k] for k in want)
        return got
    pmodel = BagModel(pcfg)
    pmodel.load_state_dict(sd, strict=False)
    if "ema" in ckpt and ckpt["ema"] is not None:
        with torch.no_grad():
            for p, avg in zip((p for p in pmodel.parameters() if p.requires_grad), ckpt["ema"]["avg"], strict=True):
                p.data.copy_(avg)
    return {k: t.detach().clone() for k, t in pmodel.state_dict().items()
            if k.startswith("spec.") and k != "spec.mask_token"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--held-extra", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--balance", default="")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--init-pretrain", default="")
    ap.add_argument("--init-mol-pretrain", default="")
    ap.add_argument("--s1-hard-dir", default="")
    ap.add_argument("--save-epochs", default=None)
    a = ap.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data/cache/inductor"))
    held_extra = tuple(int(x) for x in a.held_extra.split(",") if x.strip())
    cfg = arm_config(a.arm, a.held)
    if held_extra:
        cfg = replace(cfg, held_extra=held_extra)
    if a.max_steps:
        cfg = replace(cfg, max_steps=a.max_steps)
    if a.epochs:
        cfg = replace(cfg, epochs=a.epochs)
    if a.workers:
        cfg = replace(cfg, workers=a.workers)
    if a.balance:
        cfg = replace(cfg, balance=a.balance)
    if a.s1_hard_dir:
        cfg = replace(cfg, recipe=replace(cfg.recipe, s1_hard_dir=a.s1_hard_dir))
    if a.save_epochs is not None:
        if a.save_epochs.strip().lower() in ("", "none"):
            cfg = replace(cfg, save_epochs=())
        else:
            cfg = replace(cfg, save_epochs=tuple(int(x) for x in a.save_epochs.split(",") if x.strip()))
    tag = "_".join(str(h) for h in sorted({a.held, *held_extra}))
    run_dir = RUNS / (a.name or f"{a.arm}-f{tag}")
    init: dict[str, torch.Tensor] | None = None
    if a.init_pretrain:
        init = load_pretrain_init(a.init_pretrain, -2 if held_extra else a.held)
    elif a.arm in ("pretrained", "v2", "v3", "v4", "v4_1", "v5", "v5_1", "v6", "v7", "v7_1", "v8", "v8_1", "v9", "v9_1", "v10"):
        pcfg = arm_config("pretrain_v5" if a.arm in ("v5", "v5_1", "v6", "v7", "v7_1", "v8", "v8_1", "v9", "v9_1", "v10") else "pretrain", a.held)
        pcfg = replace(pcfg, held_extra=held_extra, workers=cfg.workers, max_steps=cfg.max_steps)
        pmodel, pema, pinfo = train(pcfg, run_dir / "pretrain")
        print(json.dumps(pinfo), flush=True)
        with pema.applied():
            init = {k: t.detach().clone() for k, t in pmodel.state_dict().items()
                    if k.startswith("spec.") and k != "spec.mask_token"}
        del pmodel, pema
        torch.cuda.empty_cache()
    if a.init_mol_pretrain:
        mol_init = load_mol_pretrain_init(a.init_mol_pretrain, -2 if held_extra else a.held)
        init = dict(mol_init) if init is None else {**init, **mol_init}
    model, ema, info = train(cfg, run_dir, init)
    print(json.dumps(info), flush=True)
    if not a.no_eval:
        from .evaluate import evaluate

        with ema.applied():
            evaluate(model, cfg, run_dir, a.eval_limit)


if __name__ == "__main__":
    main()
