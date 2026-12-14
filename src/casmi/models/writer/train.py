from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from casmi.core.device import amp_dtype, cuda_autocast
from casmi.models.writer.data import (
    DEFAULT_DISTILL_DIR,
    DEFAULT_WRITER_CACHE,
    MEASURED_BUCKETS,
    SYNTH_BUCKETS,
    WRITER_DATA_SCHEMA,
    WRITER_DATA_SCHEMA_V2,
    BatchShape,
    Bucket,
    CrossfitWriterCorpus,
    WriterBatchDataset,
    build_eval_batches,
    make_buckets,
)
from casmi.models.writer.model import (
    AnalogWriter,
    WriterConfig,
    context_fields,
    evidence_fields,
    fp_fields,
    teacher_sums,
)
from casmi.models.writer.vocab import Vocab
from casmi.nn.checkpoint import Checkpointer, save_atomic
from casmi.nn.cuda_graph import compiled, use_expandable_segments
from casmi.nn.training import EMA, Waited, lr_at, make_optimizers, set_lr_scale


@dataclass
class TrainRecipe:
    held: tuple[int, ...] = (0,)
    steps: int = 20_000
    lr: float = 3e-4
    min_lr_frac: float = 0.05
    weight_decay: float = 0.01
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    warmup: int = 300
    schedule: str = "wsd"
    decay: int = 3_000
    grad_clip: float = 1.0
    seed: int = 0
    ema_steps: int = 500
    eval_every: int = 500
    log_every: int = 100
    ckpt_minutes: float = 5.0
    minutes: float = 0.0
    workers: int = 4
    use_synth: bool = False
    use_np_prior: bool = False
    hard_analog_curriculum: bool = False
    fp_drop_p: float = 0.15
    alone_fp_drop_p: float = 0.05
    alone_weight: float = -1.0
    aug_rate: float = 0.5
    ce_drop_p: float = 0.15
    ctx_drop_p: float = 0.20
    random_smiles_p: float = 0.50
    compile_model: bool = True
    eval_queries: int = 256
    analog_idx_dir: str = ""
    analog_nbrs_dir: str = ""
    distill_dir: str = str(DEFAULT_DISTILL_DIR)
    cache_dir: str = str(DEFAULT_WRITER_CACHE)


def unpack_fp_bits(fp_bits_u8: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, device=fp_bits_u8.device, dtype=torch.uint8)
    return ((fp_bits_u8[..., None] >> shifts) & 1).flatten(-2).float()


def sample_noisy_fp_probs(
    fp_bits_u8: torch.Tensor,
    *,
    queries: int | None = None,
    fp_drop_p: float = 0.15,
    alone_fp_drop_p: float = 0.05,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = fp_bits_u8.device
    y = unpack_fp_bits(fp_bits_u8)
    b, d = y.shape
    q = torch.empty((b, 1), device=dev, dtype=torch.float32).uniform_(0.25, 1.0, generator=generator)
    g = torch.randn((b, d), device=dev, dtype=torch.float32, generator=generator)
    u = torch.rand((b, d), device=dev, dtype=torch.float32, generator=generator)
    p_fn = 0.50 - 0.34 * q
    z_pos = torch.where(u < p_fn, -3.5 + 1.2 * g, 2.4 * q + 1.8 * g)
    fp_rate = 0.017 - 0.012 * q
    z_neg = torch.where(u < fp_rate, -0.1 + 1.4 * g, -4.7 + 1.3 * g)
    p_hat = torch.sigmoid(torch.where(y > 0.5, z_pos, z_neg))
    has_bits = fp_bits_u8.any(dim=-1).bool()
    if fp_drop_p <= 0.0 and alone_fp_drop_p <= 0.0:
        return p_hat, has_bits
    q_n = b if queries is None else max(0, min(int(queries), b))
    drop_p = torch.full((b,), float(alone_fp_drop_p), device=dev, dtype=torch.float32)
    if q_n > 0:
        drop_p[:q_n] = float(fp_drop_p)
    keep = torch.rand((b,), device=dev, dtype=torch.float32, generator=generator) >= drop_p
    return p_hat, has_bits & keep


def _split_views(v: dict[str, torch.Tensor], config: WriterConfig) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    ev_keys = (*evidence_fields(config), *context_fields(config), *fp_fields(config))
    ev = {k: v[k] for k in ev_keys if k in v}
    return v["tokens"], v["formula"], ev


def _attach_fp_evidence(
    ev: dict[str, torch.Tensor],
    config: WriterConfig,
    *,
    use_fp: bool,
    fp_drop_p: float,
    alone_fp_drop_p: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    if not config.fp_cond:
        return ev
    fp_bits = ev.pop("fp_bits", None)
    if not use_fp or fp_bits is None:
        n = int(fp_bits.shape[0]) if fp_bits is not None else int(ev["p_slot"].shape[0])
        dev = fp_bits.device if fp_bits is not None else ev["p_slot"].device
        ev["fp_probs"] = torch.zeros((n, config.fp_bits), device=dev, dtype=torch.float32)
        ev["fp_valid"] = torch.zeros((n,), device=dev, dtype=torch.bool)
        return ev
    q_n = int(ev["p_slot"].shape[0]) if "p_slot" in ev else int(fp_bits.shape[0])
    fp_probs, fp_valid = sample_noisy_fp_probs(
        fp_bits,
        queries=q_n,
        fp_drop_p=fp_drop_p,
        alone_fp_drop_p=alone_fp_drop_p,
        generator=generator,
    )
    ev["fp_probs"] = fp_probs
    ev["fp_valid"] = fp_valid
    return ev


def _batch_nll(
    model: AnalogWriter,
    tokens: torch.Tensor,
    formula: torch.Tensor,
    ev: dict[str, torch.Tensor],
    pad: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(tokens[:, :-1], formula, ev)
    sums = teacher_sums(logits, tokens[:, 1:].long(), pad)
    total_nll = sums[:, 0].sum()
    total_tok = sums[:, 1].sum().clamp(min=1.0)
    return total_nll / total_tok, sums


@torch.inference_mode()
def evaluate_nll(
    model: AnalogWriter,
    eval_batches: list[tuple[Bucket, torch.Tensor]],
    config: WriterConfig,
    device: torch.device,
    dtype: torch.dtype | None,
    *,
    use_fp: bool = False,
    fp_seed: int = 20261214,
) -> float:
    if not eval_batches:
        return float("nan")
    was_training = model.training
    model.eval()
    tot_nll = 0.0
    tot_tok = 0.0
    try:
        for bi, (b, buf) in enumerate(eval_batches):
            sh = BatchShape(b, config)
            dev_buf = buf.to(device, non_blocking=(device.type == "cuda"))
            v = sh.views(dev_buf)
            tokens, formula, ev = _split_views(v, config)
            if config.fp_cond:
                gen = torch.Generator(device=device).manual_seed(int(fp_seed) + bi) if use_fp else None
                _attach_fp_evidence(
                    ev,
                    config,
                    use_fp=use_fp,
                    fp_drop_p=0.0,
                    alone_fp_drop_p=0.0,
                    generator=gen,
                )
            with cuda_autocast(device, dtype):
                _, sums = _batch_nll(model, tokens, formula, ev, config.pad)
            tot_nll += float(sums[:, 0].sum().item())
            tot_tok += float(sums[:, 1].sum().item())
    finally:
        if was_training:
            model.train()
    return tot_nll / max(tot_tok, 1.0)


def _collate_single(items):
    return items[0]


def train_writer(
    out_dir: Path,
    config: WriterConfig | None = None,
    recipe: TrainRecipe | None = None,
    *,
    device: torch.device | str | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = recipe or TrainRecipe()
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        use_expandable_segments()
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(recipe.seed)

    vocab = Vocab.default()
    max_len = config.max_len if config is not None else WriterConfig().max_len
    use_fp = bool(config.fp_cond) if config is not None else False
    corpus_kwargs = {
        "held": recipe.held,
        "vocab": vocab,
        "max_len": max_len,
        "analog_idx_dir": Path(recipe.analog_idx_dir) if recipe.analog_idx_dir else None,
        "analog_nbrs_dir": Path(recipe.analog_nbrs_dir) if recipe.analog_nbrs_dir else None,
        "distill_dir": Path(recipe.distill_dir) if recipe.distill_dir else None,
        "use_synth": recipe.use_synth,
        "use_np_prior": recipe.use_np_prior,
        "use_fp": use_fp,
        "cache_dir": Path(recipe.cache_dir),
        "workers": max(1, recipe.workers),
    }
    corpus = CrossfitWriterCorpus(**corpus_kwargs)
    cfg = config or WriterConfig(vocab=len(vocab), pad=vocab.pad, adducts=len(corpus.adduct_vocab))
    if cfg.adducts != len(corpus.adduct_vocab):
        cfg = WriterConfig(**(asdict(cfg) | {"adducts": len(corpus.adduct_vocab)}))

    base_buckets = SYNTH_BUCKETS if (recipe.use_synth and corpus.distill is not None) else MEASURED_BUCKETS
    buckets = make_buckets(base_buckets, recipe.alone_weight)
    shapes = [BatchShape(b, cfg) for b in buckets]

    eval_batches_blind = build_eval_batches(
        corpus,
        cfg,
        max_queries=recipe.eval_queries,
        batch_size=32,
        seed=recipe.seed + 99991,
        with_analog=False,
    )
    eval_batches_ctx = (
        build_eval_batches(
            corpus,
            cfg,
            max_queries=recipe.eval_queries,
            batch_size=32,
            seed=recipe.seed + 99991,
            with_analog=True,
        )
        if (cfg.context > 0 and corpus.analog is not None)
        else []
    )
    if recipe.workers > 0:
        corpus.release_cache()
        corpus_for_ds = None
        del corpus
        corpus_ref = None
    else:
        corpus_for_ds = corpus
        corpus_ref = corpus

    model = AnalogWriter(cfg, vocab).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    hidden = model.hidden_matrices()
    opts = make_optimizers(model, hidden, recipe)
    ema_decay = 1.0 - 1.0 / max(1, recipe.ema_steps)
    ema = EMA(params, ema_decay)

    step = 0
    best_eval = math.inf
    last_ckpt = out_dir / "last.pt"
    if last_ckpt.is_file():
        saved = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        if "ema" in saved:
            ema_st = saved["ema"]
            if "avg" in ema_st:
                ema_st = dict(ema_st, avg=[t.to(dev) for t in ema_st["avg"]])
            if isinstance(ema_st.get("n"), torch.Tensor):
                ema_st["n"] = ema_st["n"].to(dev)
            ema.load_state_dict(ema_st)
        if "opts" in saved:
            for opt, st in zip(opts, saved["opts"], strict=True):
                opt.load_state_dict(st)
                for g in opt.param_groups:
                    if isinstance(g["lr"], torch.Tensor):
                        g["lr"] = g["lr"].to(dev)
                    else:
                        g["lr"] = torch.tensor(float(g["lr"]), device=dev)
        step = int(saved.get("step", 0))
        best_eval = float(saved.get("best_eval", math.inf))

    dtype = amp_dtype(dev) if dev.type == "cuda" else None
    use_scaler = dev.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def _forward_loss(tok: torch.Tensor, fm: torch.Tensor, ev: dict[str, torch.Tensor]):
        return _batch_nll(model, tok, fm, ev, cfg.pad)

    if recipe.compile_model and dev.type == "cuda":
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, len(buckets) + 8)
        forward_loss = compiled(
            _forward_loss,
            variants=len(buckets) + 2,
            fullgraph=False,
            dynamic=False,
        )
    else:
        forward_loss = _forward_loss

    ds = WriterBatchDataset(
        corpus_for_ds,
        cfg,
        corpus_kwargs=corpus_kwargs if recipe.workers > 0 else None,
        buckets=buckets,
        seed=recipe.seed + step,
        aug_rate=recipe.aug_rate,
        ce_drop_p=recipe.ce_drop_p,
        ctx_drop_p=recipe.ctx_drop_p,
        random_smiles_p=recipe.random_smiles_p,
        hard_analog_curriculum=recipe.hard_analog_curriculum,
    )
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=recipe.workers,
        collate_fn=_collate_single,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(recipe.workers > 0),
        prefetch_factor=2 if recipe.workers > 0 else None,
        multiprocessing_context="forkserver" if recipe.workers > 0 else None,
    )

    schema_tag = WRITER_DATA_SCHEMA_V2 if cfg.fp_cond else WRITER_DATA_SCHEMA

    def _weights_state() -> dict:
        with ema.applied():
            ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {
            "schema": schema_tag,
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ema_model": ema_state,
            "config": asdict(cfg),
            "recipe": asdict(recipe),
            "vocab": vocab.tokens,
            "held": recipe.held,
            "step": step,
            "best_eval": best_eval,
        }

    def _state() -> dict:
        return _weights_state() | {
            "ema": ema.state_dict(),
            "opts": [o.state_dict() for o in opts],
        }

    ckpt = Checkpointer(last_ckpt, _state, minutes=recipe.ckpt_minutes)
    t_start = time.monotonic()
    t_log = t_start
    logged_step = step
    run_nll = torch.zeros((), device=dev, dtype=torch.float32)
    run_tok = torch.zeros((), device=dev, dtype=torch.float32)
    waited = Waited(loader)
    model.train()
    last_eval_blind = math.inf
    last_eval_fp = math.inf
    last_eval_ctx = math.inf

    try:
        for b_id, cpu_buf in waited:
            if step >= recipe.steps:
                break
            if recipe.minutes > 0.0 and (time.monotonic() - t_start) >= recipe.minutes * 60.0:
                break
            dev_buf = cpu_buf.to(dev, non_blocking=(dev.type == "cuda"))
            v = shapes[b_id].views(dev_buf)
            tokens, formula, ev = _split_views(v, cfg)
            if cfg.fp_cond:
                _attach_fp_evidence(
                    ev,
                    cfg,
                    use_fp=True,
                    fp_drop_p=recipe.fp_drop_p,
                    alone_fp_drop_p=recipe.alone_fp_drop_p,
                )

            scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
            set_lr_scale(opts, scale)
            for opt in opts:
                opt.zero_grad(set_to_none=True)

            with cuda_autocast(dev, dtype):
                loss, sums = forward_loss(tokens, formula, ev)

            if use_scaler:
                scaler.scale(loss).backward()
                if recipe.grad_clip > 0.0:
                    for opt in opts:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, recipe.grad_clip)
                for opt in opts:
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if recipe.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(params, recipe.grad_clip)
                for opt in opts:
                    opt.step()

            ema.update()
            step += 1
            with torch.no_grad():
                run_nll.add_(sums[:, 0].sum())
                run_tok.add_(sums[:, 1].sum())

            if step % recipe.log_every == 0 or step == recipe.steps:
                now = time.monotonic()
                dt = max(now - t_log, 1e-6)
                rate = (step - logged_step) / dt
                wait_share = waited.take() / dt
                nll_val = float((run_nll / run_tok.clamp(min=1.0)).item())
                run_nll.zero_()
                run_tok.zero_()
                rec = {
                    "step": step,
                    "train_nll": round(nll_val, 5),
                    "lr_scale": round(scale, 5),
                    "steps_per_s": round(rate, 3),
                    "wait_share": round(wait_share, 3),
                }
                print(json.dumps(rec), flush=True)
                t_log = now
                logged_step = step

            if step % recipe.eval_every == 0 or step == recipe.steps:
                fp_eval_seed = recipe.seed + 77773
                with ema.applied():
                    val_blind = evaluate_nll(model, eval_batches_blind, cfg, dev, dtype, use_fp=False)
                    val_fp = (
                        evaluate_nll(model, eval_batches_blind, cfg, dev, dtype, use_fp=True, fp_seed=fp_eval_seed)
                        if cfg.fp_cond
                        else float("nan")
                    )
                    val_ctx = (
                        evaluate_nll(
                            model,
                            eval_batches_ctx,
                            cfg,
                            dev,
                            dtype,
                            use_fp=bool(cfg.fp_cond),
                            fp_seed=fp_eval_seed,
                        )
                        if eval_batches_ctx
                        else float("nan")
                    )
                last_eval_blind = val_blind
                last_eval_fp = val_fp
                last_eval_ctx = val_ctx
                sel_val = (
                    val_ctx
                    if math.isfinite(val_ctx)
                    else (val_fp if math.isfinite(val_fp) else val_blind)
                )
                if math.isfinite(sel_val) and sel_val < best_eval:
                    best_eval = sel_val
                    save_atomic(_weights_state(), out_dir / "best.pt")
                eval_rec: dict[str, object] = {
                    "step": step,
                    "val_nll_blind": round(val_blind, 5) if math.isfinite(val_blind) else None,
                    "val_nll_ctx": round(val_ctx, 5) if math.isfinite(val_ctx) else None,
                    "best_val_nll": round(best_eval, 5) if math.isfinite(best_eval) else None,
                }
                if cfg.fp_cond:
                    eval_rec["val_nll_fp"] = round(val_fp, 5) if math.isfinite(val_fp) else None
                print(json.dumps(eval_rec), flush=True)
                ckpt.maybe_save(force=True)
            else:
                ckpt.maybe_save()
    finally:
        ckpt.maybe_save(force=True)
        ckpt.close()
        if corpus_ref is not None:
            corpus_ref.release_cache()

    if step >= recipe.steps:
        save_atomic(_weights_state(), out_dir / "final.pt")

    summary = {
        "schema": schema_tag,
        "step": step,
        "target_steps": recipe.steps,
        "held": list(recipe.held),
        "val_nll_blind": last_eval_blind,
        "val_nll_fp": last_eval_fp,
        "val_nll_ctx": last_eval_ctx,
        "best_val_nll": best_eval,
        "params": sum(p.numel() for p in model.parameters()),
        "wall_s": round(time.monotonic() - t_start, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if dev.type == "cuda" else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
