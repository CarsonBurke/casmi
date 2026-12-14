from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.core import device as casmi_device
from casmi.core.molgraph import MAX_ATOMS
from casmi.models.inverse.bag import hard
from casmi.models.inverse.bag.model import unpack_bits
from casmi.models.inverse.bag.mol_pretrain import load_mol_pretrain_init
from casmi.models.inverse.bag.molecules import WORDS_COUNT
from casmi.models.inverse.bag.spectra import UnitShape
from casmi.models.inverse.bag.train import (
    _epoch_indices,
    _steps_per_epoch,
    bit_prior,
    load_pretrain_init,
)
from casmi.models.inverse.model import hidden_matrices
from casmi.models.inverse.regularization import muon_parity
from casmi.nn.batchring import BatchRing
from casmi.nn.cuda_graph import StaticBatch, compiled, use_blocking_sync, use_expandable_segments
from casmi.nn.training import EMA, freeze_gc, lr_at, make_optimizers, set_lr_scale
from casmi.pipeline.crossfit import ROOT, folds

from .data import A_EFF_BUCKETS, Fit, ListwiseSampler, ListwiseShape, Recipe
from .model import ListwiseConfig, ListwiseMolSpecReranker, _CandSetBlock, _PeakRivalAttn

RUNS = ROOT / "runs/listwise_reranker"


@dataclass
class ListwiseTrainConfig:
    held: int = 0
    model: ListwiseConfig = field(default_factory=ListwiseConfig)
    units: int = 32
    cands: int = 16
    hard: int = 10
    same: int = 5
    min_k_eff: int = 4
    rows: int = 10
    row_len: int = 512
    entries: int = 560_000
    graph_rows: int = 512
    balance: str = "np1_75"
    optimizer: str = "normuon"
    lr: float = 4e-4
    muon_lr: float = 4e-3
    weight_decay: float = 0.05
    muon_wd: float = 0.05
    epochs: float = 6.0
    warmup_epochs: float = 0.35
    min_lr_frac: float = 0.05
    ema_epochs: float = 0.25
    max_grad_norm: float = 1.0
    margin_weight: float = 0.25
    margin_tau: float = 1.5
    mid_weight: float = 0.20
    z_reg: float = 5e-4
    bit_weight: float = 24.0
    formula_weight: float = 0.05
    spec_lr_mult: float = 0.5
    workers: int = 8
    seed: int = 0
    max_steps: int = 0
    save_epochs: tuple[int, ...] = (2, 4, 6)
    compile_model: bool = True
    mass_grouped: bool = True

    def recipe(self) -> Recipe:
        assert self.cands == 1 + self.hard + self.same
        return Recipe(
            hard=self.hard,
            same=self.same,
            other=0,
            cuts=self.model.fragment_cuts,
            cross=True,
            cross_cands=0,
            window_ppm=15.0,
            p_ce_drop=0.35,
            p_single_scan=0.25,
            p_single_adduct=0.25,
            p_peak_drop=0.05,
            inten_jitter=0.12,
            raw_iso=True,
            raw_iso_m2=True,
            p_iso_drop=0.20,
            ppm_jitter_heavy=0.15,
            p_cal_jitter=0.25,
            p_rare_adduct=0.35,
            unique_adduct_sample=True,
            balanced_cross_pool=True,
            count_bits=True,
            clean_scan_ppm=15.0,
            sort_by_glen=False,
        )

    def shape(self) -> ListwiseShape:
        p_tot = self.units * self.cands
        rows = max(self.rows, int(math.ceil(self.units * 0.3125)))
        g_rows = max(self.graph_rows, p_tot)
        entries = max(self.entries, p_tot * 1100)
        u_sh = UnitShape(
            self.units,
            rows,
            self.row_len,
            cross_peaks=self.model.cross_peaks,
        )
        mols = p_tot + 1
        return ListwiseShape(
            units=u_sh,
            mols=mols,
            entries=entries,
            graph_rows=g_rows,
            cands=self.cands,
            words=WORDS_COUNT,
            cross_peaks=self.model.cross_peaks,
        )

    def record(self) -> dict:
        return asdict(self)


def listwise_objective(
    model: ListwiseMolSpecReranker,
    cfg: ListwiseTrainConfig,
    v: dict[str, torch.Tensor],
    a_eff: int = MAX_ATOMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(v, a_eff=a_eff)
    s_list = out["s_list"]
    s_mid = out["s_mid"]
    same_f = out["same_f"]
    cand_valid = v["cand_valid"].bool()
    target = v["target_idx"].long()
    u_n, k_n = cand_valid.shape
    dev = s_list.device
    u_ar = torch.arange(u_n, device=dev)

    t_same = same_f[u_ar, target] & cand_valid
    t_valid = cand_valid[u_ar, target]
    t_eye = F.one_hot(target, k_n).bool()
    rivals = t_same & ~t_eye
    active = t_valid & rivals.any(dim=-1)
    n_act = active.float().sum().clamp(min=1.0)
    neg = -1e9

    ce_list = F.cross_entropy(s_list.masked_fill(~t_same, neg), target, reduction="none")
    l_list = (ce_list * active.float()).sum() / n_act

    ce_mid = F.cross_entropy(s_mid.masked_fill(~t_same, neg), target, reduction="none")
    l_mid = (ce_mid * active.float()).sum() / n_act

    s_pos = s_list[u_ar, target][:, None]
    p_riv = F.softmax((s_list.detach() / cfg.margin_tau).masked_fill(~rivals, neg), dim=-1) * rivals.float()
    p_riv = p_riv / p_riv.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    marg = (p_riv * F.softplus(-(s_pos - s_list))).sum(dim=-1)
    l_margin = (marg * active.float()).sum() / n_act

    val_act = t_same & active[:, None]
    l_zreg = ((s_list * s_list) * val_act.float()).sum() / val_act.float().sum().clamp(min=1.0)

    loss = l_list + cfg.margin_weight * l_margin + cfg.mid_weight * l_mid + cfg.z_reg * l_zreg

    u_dict = out["u"]
    l_bit = torch.zeros((), device=dev)
    if "bits" in u_dict and cfg.bit_weight > 0.0:
        w_uk = v["words"][: u_n * k_n].view(u_n, k_n, -1)
        w_pos = w_uk[u_ar, target]
        truth_bits = unpack_bits(w_pos).float()
        bce = F.binary_cross_entropy_with_logits(u_dict["bits"], truth_bits, reduction="none").mean(dim=-1)
        l_bit = (bce * t_valid.float()).sum() / t_valid.float().sum().clamp(min=1.0)
        loss = loss + cfg.bit_weight * l_bit

    l_form = torch.zeros((), device=dev)
    if model.formula is not None and "formula" in u_dict and cfg.formula_weight > 0.0:
        f_pos = v["cand_formula"][u_ar, target]
        nll = -model.formula.loglik(u_dict["formula"], f_pos)
        l_form = (nll * t_valid.float()).sum() / t_valid.float().sum().clamp(min=1.0)
        loss = loss + cfg.formula_weight * l_form

    with torch.no_grad():
        pred = s_list.masked_fill(~t_same, neg).argmax(dim=-1)
        top1 = ((pred == target).float() * active.float()).sum() / n_act
        stats = torch.stack([l_list, l_margin, l_mid, l_bit, top1, n_act]).detach()
    return loss, stats


def _listwise_hidden_matrices(model: ListwiseMolSpecReranker) -> list[torch.nn.Parameter]:
    out = [p for p in hidden_matrices(model) if p.requires_grad]
    seen = {id(p) for p in out}
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen or p.ndim != 2:
            continue
        if any(tok in name for tok in (".qkv.", ".out.", ".o_proj.", ".fc1.", ".fc2.", "cand_fuse.1.", "cand_fuse.3.", "mcs.proj")):
            out.append(p)
            seen.add(id(p))
    exclude: set[int] = set()
    for m in (model.spec.peak_in, model.spec.scan_in, model.spec.bag_in):
        exclude.add(id(m[0].weight))
    if getattr(model.spec, "peak_iso", None) is not None:
        exclude.add(id(model.spec.peak_iso.weight))
    if getattr(model.spec, "peak_phys", None) is not None:
        exclude.add(id(model.spec.peak_phys.weight))
    exclude.add(id(model.cross.ann_in.weight))
    if getattr(model.cross, "curve_in", None) is not None:
        exclude.add(id(model.cross.curve_in.weight))
    if model.bit_head is not None:
        exclude.add(id(model.bit_head[-1].weight))
    if model.formula is not None:
        exclude.add(id(model.formula.net[-1].weight))
    for layer in model.spec.layers:
        if getattr(layer, "attn_gate", None) is not None:
            exclude.add(id(layer.attn_gate.weight))
    for layer in model.cross.blocks:
        if getattr(layer, "attn_gate", None) is not None:
            exclude.add(id(layer.attn_gate.weight))
    for m in model.modules():
        if isinstance(m, (_PeakRivalAttn, _CandSetBlock)):
            exclude.add(id(m.gate.weight))
    return [p for p in out if id(p) not in exclude]


def _listwise_muon_parity(model: ListwiseMolSpecReranker, hidden_ids: set[int]) -> tuple[dict[int, float], dict[int, int]]:
    lr_scale, blocks = muon_parity(model)
    for m in model.modules():
        if isinstance(m, (_PeakRivalAttn, _CandSetBlock)):
            blocks[id(m.qkv.weight)] = 3
        if isinstance(m, _CandSetBlock):
            fc_w, proj_w = m.fc1.weight, m.fc2.weight
            s_fc = max(1.0, fc_w.shape[0] / fc_w.shape[1]) ** 0.5
            s_proj = max(1.0, proj_w.shape[0] / proj_w.shape[1]) ** 0.5
            lr_scale[id(proj_w)] = 2.0 * s_fc / s_proj
    blocks = {k: v for k, v in blocks.items() if k in hidden_ids}
    lr_scale = {k: v for k, v in lr_scale.items() if k in hidden_ids}
    return lr_scale, blocks


def _make_epoch_plan(fit: Fit, balance: str, ep: int, units_n: int, rng: np.random.Generator, half_perm: list[np.ndarray], mass_grouped: bool) -> list[np.ndarray]:
    order = _epoch_indices(fit, balance, ep, rng, half_perm)
    n_use = (len(order) // units_n) * units_n
    order = order[:n_use]
    if mass_grouped and n_use > 0:
        key = fit.true_mass[order] + rng.normal(0.0, 15.0, size=n_use)
        order = order[np.argsort(key, kind="mergesort")]
    chunks = [order[i : i + units_n] for i in range(0, n_use, units_n)]
    if mass_grouped and len(chunks) > 1:
        perm = rng.permutation(len(chunks))
        chunks = [chunks[int(k)] for k in perm]
    return chunks


def train_listwise(
    cfg: ListwiseTrainConfig,
    run_dir: Path,
    gems_ckpt: Path | None = None,
    mol_ckpt: Path | None = None,
) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_expandable_segments()
    if dev.type == "cuda" and torch.version.cuda is not None:
        use_blocking_sync()
    torch.manual_seed(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    fold_gen = folds.generation()
    (run_dir / "config.json").write_text(json.dumps(cfg.record() | {"fold_generation": fold_gen}, indent=2) + "\n")

    amp_dt = casmi_device.amp_dtype(dev) if dev.type == "cuda" else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dt == torch.float16))
    rec = cfg.recipe()
    if rec.hard > 0 and not hard.is_current(cfg.held, rec.hard):
        hard.build(cfg.held)
    fit = Fit(cfg.held, clean_scan_ppm=rec.clean_scan_ppm)
    n_bags = len(fit.bag)
    steps_per_ep = _steps_per_epoch(fit, cfg.balance, cfg.units)
    total = int(cfg.epochs * steps_per_ep) if not cfg.max_steps else int(cfg.max_steps)

    rng = np.random.default_rng(cfg.seed)
    plan: list[np.ndarray] = []
    half_perm: list[np.ndarray] = []
    ep = 0
    while len(plan) < total:
        plan += _make_epoch_plan(fit, cfg.balance, ep, cfg.units, rng, half_perm, cfg.mass_grouped)
        ep += 1
    plan = plan[:total]

    model = ListwiseMolSpecReranker(cfg.model).to(dev)
    if cfg.model.use_bits_aux:
        with torch.no_grad():
            model.bit_prior.copy_(bit_prior(fit, count_bits=True).to(dev))

    gems_sd = load_pretrain_init(gems_ckpt, cfg.held) if gems_ckpt is not None else None
    mol_sd = load_mol_pretrain_init(mol_ckpt, cfg.held) if mol_ckpt is not None else None
    init_stats = model.init_from_ssl(gems_sd, mol_sd)

    hidden = _listwise_hidden_matrices(model)
    hidden_ids = {id(p) for p in hidden}
    lr_scale, blocks = _listwise_muon_parity(model, hidden_ids)
    if cfg.spec_lr_mult != 1.0:
        for name, p in model.named_parameters():
            if p.requires_grad and name.startswith("spec."):
                lr_scale[id(p)] = lr_scale.get(id(p), 1.0) * cfg.spec_lr_mult
    opts = make_optimizers(model, hidden, cfg, lr_scale=lr_scale, blocks=blocks, stacked=True)
    ema = EMA(
        [p for p in model.parameters() if p.requires_grad],
        1.0 - 1.0 / max(1.0, cfg.ema_epochs * steps_per_ep),
        fused=(dev.type == "cuda"),
    )

    shape = cfg.shape()
    sampler = ListwiseSampler(fit, rec, shape, cfg.seed, frag_cache_cap=16384, min_k_eff=cfg.min_k_eff)
    adduct_names = list(sampler.spectra.names)
    static_b = StaticBatch(shape, dev) if dev.type == "cuda" else None

    def _step_bucket(vb: dict[str, torch.Tensor], a_b: int) -> tuple[torch.Tensor, torch.Tensor]:
        return listwise_objective(model, cfg, vb, a_eff=a_b)

    step_fn = (
        compiled(_step_bucket, variants=len(A_EFF_BUCKETS), dynamic=False)
        if (cfg.compile_model and dev.type == "cuda")
        else _step_bucket
    )

    warmup = int(cfg.warmup_epochs * steps_per_ep)
    save_at = {int(e * steps_per_ep): e for e in cfg.save_epochs if 0 < int(e * steps_per_ep) < total}
    nbytes = shape.layout()[1]
    sizes = np.full(len(plan), nbytes, np.int64)
    ring_dev = dev if (dev.type == "cuda" and torch.version.cuda is not None) else torch.device("cpu")
    ring = BatchRing(sizes, lambda j, b: sampler.batch(plan[j], j, b, zero=False), max(cfg.workers, 2), ring_dev, slots=2 * max(cfg.workers, 2))
    uploads = ring.uploads()

    totals = torch.zeros(7, device=dev)
    a_eff_sum = 0.0
    t0 = time.time()
    model.train()
    try:
        with open(run_dir / "train.jsonl", "a", encoding="utf-8") as log, freeze_gc():
            for i, host_buf, dev_buf in uploads:
                scale = lr_at(i, total, warmup, cfg) / cfg.lr
                set_lr_scale(opts, scale)
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                a_b = int(shape.views(host_buf.numpy())["a_eff"][0])
                if a_b not in A_EFF_BUCKETS:
                    a_b = MAX_ATOMS
                a_eff_sum += a_b
                if static_b is not None:
                    static_b.load(dev_buf)
                    views = static_b.views
                else:
                    views = shape.views(dev_buf)
                with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                    loss, st = step_fn(views, a_b)
                scaler.scale(loss).backward()
                for opt in opts:
                    scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm
                )
                for opt in opts:
                    scaler.step(opt)
                scaler.update()
                ema.update()
                totals[:6] += st
                totals[6] += 1.0
                if (i + 1) % 100 == 0 or (i + 1) == total:
                    t_np = totals.cpu().numpy()
                    totals.zero_()
                    k_n = max(float(t_np[6]), 1.0)
                    rec_log = {
                        "step": i + 1,
                        "of": total,
                        "epoch": round((i + 1) / max(steps_per_ep, 1), 4),
                        "seconds": round(time.time() - t0, 1),
                        "waited": round(ring.waited, 1),
                        "a_eff": round(a_eff_sum / k_n, 1),
                        "grad_norm": round(float(grad_norm), 3),
                        "lr_scale": round(float(scale), 4),
                        "l_list": round(float(t_np[0] / k_n), 4),
                        "l_margin": round(float(t_np[1] / k_n), 4),
                        "l_mid": round(float(t_np[2] / k_n), 4),
                        "l_bit": round(float(t_np[3] / k_n), 4),
                        "top1": round(float(t_np[4] / k_n), 4),
                        "active_u": round(float(t_np[5] / k_n), 2),
                    }
                    a_eff_sum = 0.0
                    if not all(math.isfinite(x) for x in rec_log.values() if isinstance(x, float)):
                        raise FloatingPointError(rec_log)
                    log.write(json.dumps(rec_log) + "\n")
                    log.flush()
                    print(json.dumps(rec_log), flush=True)
                if (i + 1) in save_at:
                    ep_s = save_at[i + 1]
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    info_ep = {
                        "steps": i + 1,
                        "steps_per_epoch": steps_per_ep,
                        "fit_bags": n_bags,
                        "fold_generation": fold_gen,
                        "epoch": ep_s,
                        "init": init_stats,
                        "train_seconds": round(time.time() - t0, 1),
                    }
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "ema": ema.state_dict(),
                            "config": cfg.record(),
                            "info": info_ep,
                            "adduct_names": adduct_names,
                        },
                        run_dir / f"ep{ep_s:02d}.pt",
                    )
    finally:
        uploads.close()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    info = {
        "steps": total,
        "steps_per_epoch": steps_per_ep,
        "fit_bags": n_bags,
        "fold_generation": fold_gen,
        "init": init_stats,
        "train_seconds": round(time.time() - t0, 1),
        "waited_seconds": round(ring.waited, 1),
    }
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "config": cfg.record(),
            "info": info,
            "adduct_names": adduct_names,
        },
        run_dir / "last.pt",
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--init-gems", type=Path, default=None)
    ap.add_argument("--init-mol", type=Path, default=None)
    ap.add_argument("--units", type=int, default=32)
    ap.add_argument("--cands", type=int, default=16)
    ap.add_argument("--hard", type=int, default=10)
    ap.add_argument("--same", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--muon-lr", type=float, default=4e-3)
    ap.add_argument("--spec-lr-mult", type=float, default=0.5)
    ap.add_argument("--balance", type=str, default="np1_75")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    cfg = ListwiseTrainConfig(
        held=a.held,
        units=a.units,
        cands=a.cands,
        hard=a.hard,
        same=a.same,
        epochs=a.epochs,
        max_steps=a.max_steps,
        lr=a.lr,
        muon_lr=a.muon_lr,
        spec_lr_mult=a.spec_lr_mult,
        balance=a.balance,
        workers=a.workers,
        seed=a.seed,
        compile_model=not a.no_compile,
    )
    run_dir = RUNS / (a.name or f"listwise-v1-f{a.held}")
    info = train_listwise(cfg, run_dir, gems_ckpt=a.init_gems, mol_ckpt=a.init_mol)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
