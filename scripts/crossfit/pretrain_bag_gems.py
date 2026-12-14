from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import torch

from casmi.models.inverse.bag.gems_pretrain import (
    GemsLoader,
    GemsPack,
    GemsPretrainConfig,
    GemsPretrainModel,
    default_gems_pack_dir,
    gems_hidden_matrices,
    gems_pretrain_objective,
    load_resume_state,
    save_gems_checkpoint,
)
from casmi.models.inverse.regularization import muon_parity
from casmi.nn.cuda_graph import GraphedStep, StaticBatch, use_blocking_sync, use_expandable_segments
from casmi.nn.training import EMA, device_lrs, freeze_gc, lr_at, make_optimizers, param_groups, set_lr_scale
from casmi.pipeline.crossfit import ROOT

RUNS = ROOT / "runs/gems_pretrain"
STAT_NAMES = ("l_nominal", "l_defect", "l_intensity", "l_bag", "accuracy", "masked")
PINNED_SLOTS = 4


class PretrainStep(GraphedStep):
    def __init__(self, model, cfg: GemsPretrainConfig, opts, ema: EMA, batch: StaticBatch, fn):
        super().__init__(batch, warmup=3)
        self.model = model
        self.cfg = cfg
        self.opts = opts
        self.ema = ema
        self.fn = fn
        self.params = [p for p in model.parameters() if p.requires_grad]
        dev = self.params[0].device
        self.totals = torch.zeros(len(STAT_NAMES) + 1, device=dev, dtype=torch.float64)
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
                self.grad_norm.copy_(
                    torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm, foreach=True)
                )
            else:
                self.grad_norm.copy_(
                    torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in self.params]))
                )
            for o in self.opts:
                o.step()
            for o in self.opts:
                o.zero_grad(set_to_none=False)
            self.ema.update()
            self.totals[: len(stats)] += stats.double()
            self.totals[-1] += 1


def _build_optimizers(model: GemsPretrainModel, cfg: GemsPretrainConfig, dev: torch.device):
    if dev.type == "cuda":
        hidden = gems_hidden_matrices(model)
        hidden_ids = {id(p) for p in hidden}
        lr_scale, blocks = muon_parity(model)
        blocks = {k: v for k, v in blocks.items() if k in hidden_ids}
        return make_optimizers(model, hidden, cfg, lr_scale=lr_scale, blocks=blocks, stacked=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups(params, model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.98))
    opts = [opt]
    device_lrs(opts)
    return opts


def run_pretrain(
    cfg: GemsPretrainConfig,
    run_dir: Path,
    pack_dir: Path | None = None,
    resume: bool = False,
    device: str = "cuda",
    use_compile: bool = True,
    use_graph: bool = True,
    max_rows: int | None = None,
    save_cache: bool = True,
) -> dict:
    dev = torch.device(device)
    if dev.type == "cuda":
        use_expandable_segments()
        use_blocking_sync()
    torch.manual_seed(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    pdir = default_gems_pack_dir() if pack_dir is None else Path(pack_dir)
    shape = cfg.shape()
    loader = GemsLoader(
        pack_dir=pdir,
        shape=shape,
        held=cfg.held,
        workers=cfg.workers,
        seed=cfg.seed,
        multi_frac=cfg.multi_frac,
        total_peaks=cfg.total_peaks,
        adduct_drop=cfg.adduct_drop,
        release_every=cfg.release_every,
        max_rows=max_rows,
        save_cache=save_cache,
    )
    fold_gen = loader.fold_generation
    (run_dir / "config.json").write_text(
        json.dumps(
            cfg.record()
            | {
                "pack_dir": str(pdir),
                "fold_generation": fold_gen,
                "n_clusters": loader.n_clusters,
                "n_multi": loader.n_multi,
                "n_excluded": loader.n_excluded,
                "n_active_rows": loader.n_active_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    bcfg = cfg.bag_config()
    model = GemsPretrainModel(bcfg, bag_loss=(cfg.bag_loss_weight > 0.0)).to(dev)
    opts = _build_optimizers(model, cfg, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(params, 1.0 - 1.0 / max(1.0, float(cfg.ema_steps)), fused=(dev.type == "cuda"))
    start_step = 0
    best_loss = math.inf
    last_ckpt = run_dir / "last.pt"
    if resume and last_ckpt.exists():
        start_step, best_loss = load_resume_state(last_ckpt, model, ema, opts, dev)
    if start_step >= cfg.steps:
        loader.close()
        return {
            "step": start_step,
            "steps": cfg.steps,
            "best_loss": best_loss,
            "fold_generation": fold_gen,
            "resumed_complete": True,
        }
    def obj_fn(v):
        return gems_pretrain_objective(model, v, cfg.mask_rate, cfg.bag_loss_weight)

    compiled_fn = (
        torch.compile(obj_fn, dynamic=False) if (dev.type == "cuda" and use_compile) else obj_fn
    )
    graphed = None
    pinned_ring: list[torch.Tensor] = []
    pinned_done: list[torch.cuda.Event | None] = []
    if dev.type == "cuda":
        nbytes = shape.layout()[1]
        pinned_ring = [torch.empty(nbytes, dtype=torch.uint8).pin_memory() for _ in range(PINNED_SLOTS)]
        pinned_done = [None] * PINNED_SLOTS
        if use_graph:
            batch = StaticBatch(shape, dev)
            graphed = PretrainStep(model, cfg, opts, ema, batch, compiled_fn)
    totals = torch.zeros(len(STAT_NAMES) + 1, device=dev, dtype=torch.float64)
    grad_norm = torch.zeros((), device=dev)
    t_start = time.time()
    waited = 0.0
    spectra_seen = 0
    units_seen = 0
    tokens_seen = 0
    cur_step = start_step
    time_limit_s = cfg.minutes * 60.0 if cfg.minutes > 0.0 else 0.0
    stopped_by_time = False

    def _make_info(step_done: int) -> dict:
        return {
            "step": step_done,
            "steps": cfg.steps,
            "held": cfg.held,
            "fold_generation": fold_gen,
            "n_clusters": loader.n_clusters,
            "n_multi": loader.n_multi,
            "n_excluded": loader.n_excluded,
            "n_active_rows": loader.n_active_rows,
            "spectra_seen": spectra_seen,
            "units_seen": units_seen,
            "tokens_seen": tokens_seen,
            "best_loss": best_loss if math.isfinite(best_loss) else None,
            "train_seconds": time.time() - t_start,
            "waited_seconds": waited,
            "stopped_by_time": stopped_by_time,
        }

    def _on_sigterm(_signum, _frame):
        raise SystemExit(143)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _on_sigterm)
    model.train()
    with open(run_dir / "train.jsonl", "a", encoding="utf-8") as log:
        try:
            with freeze_gc():
                t_wait = time.time()
                for step_idx, buf, bstats in loader.iter_batches(start_step, cfg.steps):
                    waited += time.time() - t_wait
                    scale = lr_at(step_idx, cfg.steps, cfg.warmup_steps, cfg) / cfg.lr
                    set_lr_scale(opts, scale)
                    if graphed is not None:
                        p_slot = step_idx % PINNED_SLOTS
                        if pinned_done[p_slot] is not None:
                            pinned_done[p_slot].synchronize()
                        pin = pinned_ring[p_slot]
                        pin.copy_(torch.from_numpy(buf))
                        graphed(pin)
                        ev = torch.cuda.Event()
                        ev.record(graphed.batch.copy_stream)
                        pinned_done[p_slot] = ev
                    else:
                        if dev.type == "cuda":
                            p_slot = step_idx % PINNED_SLOTS
                            if pinned_done[p_slot] is not None:
                                pinned_done[p_slot].synchronize()
                            pin = pinned_ring[p_slot]
                            pin.copy_(torch.from_numpy(buf))
                            dev_buf = pin.to(dev, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(torch.cuda.current_stream(dev))
                            pinned_done[p_slot] = ev
                        else:
                            dev_buf = torch.from_numpy(buf).clone()
                        views = shape.views(dev_buf)
                        for o in opts:
                            o.zero_grad(set_to_none=True)
                        if dev.type == "cuda":
                            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                loss, stats = compiled_fn(views)
                        else:
                            loss, stats = compiled_fn(views)
                        loss.backward()
                        with torch.no_grad():
                            if cfg.max_grad_norm:
                                gn = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                            else:
                                gn = torch.linalg.vector_norm(
                                    torch.stack([torch.linalg.vector_norm(p.grad) for p in params if p.grad is not None])
                                )
                            grad_norm.copy_(gn)
                            for o in opts:
                                o.step()
                            ema.update()
                            totals[: len(stats)] += stats.double()
                            totals[-1] += 1
                    cur_step = step_idx + 1
                    spectra_seen += bstats["scans"]
                    units_seen += bstats["units"]
                    tokens_seen += bstats["tokens"]
                    elapsed = time.time() - t_start
                    hit_time = time_limit_s > 0.0 and elapsed >= time_limit_s
                    do_log = (cur_step % cfg.log_every == 0) or (cur_step == cfg.steps) or hit_time
                    if do_log:
                        src_tot = graphed.totals if graphed is not None else totals
                        src_gn = graphed.grad_norm if graphed is not None else grad_norm
                        t_np = src_tot.cpu().numpy()
                        src_tot.zero_()
                        k = max(float(t_np[-1]), 1.0)
                        rec = {
                            "step": cur_step,
                            "of": cfg.steps,
                            "seconds": elapsed,
                            "waited": waited,
                            "grad_norm": float(src_gn),
                            "lr_scale": scale,
                            "spectra_seen": spectra_seen,
                            "steps_per_s": (cur_step - start_step) / max(elapsed, 1e-6),
                            "spectra_per_s": spectra_seen / max(elapsed, 1e-6),
                            "tokens_per_step": tokens_seen / max(cur_step - start_step, 1),
                        }
                        rec |= {nm: float(t_np[j] / k) for j, nm in enumerate(STAT_NAMES)}
                        rec["loss"] = (
                            rec["l_nominal"]
                            + rec["l_defect"]
                            + rec["l_intensity"]
                            + cfg.bag_loss_weight * rec["l_bag"]
                        )
                        if not all(math.isfinite(x) for x in rec.values() if isinstance(x, float)):
                            raise FloatingPointError(rec)
                        log.write(json.dumps(rec) + "\n")
                        log.flush()
                        print(json.dumps(rec), flush=True)
                        if cur_step >= min(cfg.warmup_steps, cfg.steps) and rec["loss"] < best_loss:
                            best_loss = rec["loss"]
                            if dev.type == "cuda":
                                torch.cuda.synchronize()
                            save_gems_checkpoint(
                                run_dir / "best.pt",
                                model,
                                ema,
                                cfg,
                                _make_info(cur_step),
                                step=cur_step,
                                best_loss=best_loss,
                                include_resume=False,
                            )
                    if cfg.save_every > 0 and cur_step % cfg.save_every == 0 and cur_step < cfg.steps and not hit_time:
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        save_gems_checkpoint(
                            last_ckpt,
                            model,
                            ema,
                            cfg,
                            _make_info(cur_step),
                            opts=opts,
                            step=cur_step,
                            best_loss=best_loss,
                            include_resume=True,
                        )
                    if hit_time:
                        stopped_by_time = True
                        break
                    t_wait = time.time()
        finally:
            loader.close()
            signal.signal(signal.SIGTERM, prev_sigterm)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    info = _make_info(cur_step)
    save_gems_checkpoint(
        last_ckpt,
        model,
        ema,
        cfg,
        info,
        opts=opts,
        step=cur_step,
        best_loss=best_loss,
        include_resume=True,
    )
    if not (run_dir / "best.pt").exists():
        save_gems_checkpoint(
            run_dir / "best.pt",
            model,
            ema,
            cfg,
            info,
            step=cur_step,
            best_loss=best_loss,
            include_resume=False,
        )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--row-len", type=int, default=1024)
    ap.add_argument("--units", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--muon-lr", type=float, default=6e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--muon-wd", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--ema-steps", type=int, default=300)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mask-rate", type=float, default=0.30)
    ap.add_argument("--bag-loss-weight", type=float, default=0.25)
    ap.add_argument("--multi-frac", type=float, default=0.50)
    ap.add_argument("--total-peaks", type=int, default=384)
    ap.add_argument("--adduct-drop", type=float, default=0.25)
    ap.add_argument("--release-every", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pack-dir", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pdir = Path(a.pack_dir) if a.pack_dir else default_gems_pack_dir()
    if a.build_cache_only:
        t0 = time.perf_counter()
        with GemsPack(pack_dir=pdir, held=a.held, save_cache=True) as pack:
            out = {
                "pack_dir": str(pdir),
                "held": a.held,
                "fold_generation": pack.fold_generation,
                "n_rows": pack.n_rows,
                "n_excluded": pack.n_excluded,
                "n_clusters": pack.n_clusters,
                "n_multi": pack.n_multi,
                "n_active_rows": pack.n_active_rows,
                "elapsed_s": time.perf_counter() - t0,
            }
        print(json.dumps(out), flush=True)
        return
    cfg = GemsPretrainConfig(
        held=a.held,
        rows=a.rows,
        row_len=a.row_len,
        units=a.units,
        steps=a.steps,
        lr=a.lr,
        muon_lr=a.muon_lr,
        weight_decay=a.weight_decay,
        muon_wd=a.muon_wd,
        warmup_steps=a.warmup_steps,
        min_lr_frac=a.min_lr_frac,
        ema_steps=a.ema_steps,
        max_grad_norm=a.max_grad_norm,
        dropout=a.dropout,
        mask_rate=a.mask_rate,
        bag_loss_weight=a.bag_loss_weight,
        multi_frac=a.multi_frac,
        total_peaks=a.total_peaks,
        adduct_drop=a.adduct_drop,
        workers=a.workers,
        release_every=a.release_every,
        seed=a.seed,
        minutes=a.minutes,
        save_every=a.save_every,
        log_every=a.log_every,
    )
    default_name = "gems-all" if a.held == -1 else f"gems-f{a.held}"
    run_dir = Path(a.out) if a.out else (RUNS / (a.name or default_name))
    info = run_pretrain(
        cfg,
        run_dir,
        pack_dir=pdir,
        resume=a.resume,
        device=a.device,
        use_compile=not a.no_compile,
        use_graph=not a.no_graph,
    )
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
