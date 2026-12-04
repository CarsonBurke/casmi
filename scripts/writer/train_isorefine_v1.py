"""Train `IsoRefine v1` (Same-Formula Isomer-Swap Supervised Refiner conditioned on `Atom-pLDDT` Error Maps).

Supports all 3 arms of the Track H AF-Style Flipped Self-Distillation experiment:
  1. `--mode distill`  (Phase 2a): Warm-start from `SpecGen v4 best.pt`, pretrain on `~2.44M` flipped-distilled
     `timsTOF` COCONUT+LOTUS dual-pol `{20, 40, 60} eV` same-formula isomer pairs (`source=1`).
  2. `--mode real`     (Phase 2b when initialized from Phase 2a, OR Arm A `RealOnly` matched ablation when
     initialized directly from `SpecGen v4 best.pt`): fine-tune on strictly V4-clean real `WriterPack` MS/MS
     same-formula isomer pairs (`source=0`).

Speed & Hygiene (`codex-speedwatch` compliant):
  - ZERO per-step CUDA->CPU `.item()` syncs (accumulates loss on-device, logs every `log_every` steps).
  - Static 3-bucket shapes (`IsoBucket(56, 96)`, `IsoBucket(88, 64)`, `IsoBucket(162, 32)`), `torch.compile`,
    `bf16` autocast, `AdamW(fused=True)`, pinned async DataLoader prefetching.
  - Evaluates held-out `z_np` teacher-forced NLL under BOTH real spectra AND shuffled foreign spectra
    (`spec_gap = shuf - real`) to prove genuine spectrum reading (anti-copy / anti-prior collapse).

ZERO NIST, ZERO `pc_sids`, ZERO sealed `H2` access, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import load_znp_panel  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.tokens import stereo_free  # noqa: E402
from casmi.distill.store import DEFAULT_DISTILL_DIR  # noqa: E402
from casmi.writer.isorefine import (  # noqa: E402
    ISOREFINE_BUCKETS,
    DistilledIsomerBatches,
    IsoRefineShape,
    IsoRefineWriter,
    RealIsomerBatches,
    apply_isorefine_perturbations,
    fill_isorefine_context_chunk,
)
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_SPECUNI_DATA10X,
    DEFAULT_WPACK,
    SpecUniTrunkWrapper,
    build_v4_clean_wpack_filter,
    gpu_buf_views,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_SPECGEN_V4_BEST = Path("runs/specgen/v4_analog_maxrl/best.pt")


def _build_znp_val_cache(pack: WriterPack, vocab) -> dict:
    """Prepare held-out `z_np` validation queries with blind same-formula DB isomer seeds (ZERO truth in seeds!)."""
    novel_z = DATA_ROOT / "data/aligned/holdouts/novel_z.parquet"
    hq = holdout_queries(pack, novel_z).filter(pl.col("pool") == "z_np").sort("qid")
    qids = hq["qid"].to_numpy()
    mols = hq["mol"].to_numpy()
    spectra = [np.asarray(s, dtype=np.int64) for s in hq["spectra"].to_list()]
    formula = np.asarray(pack.m_formula[mols], dtype=np.int16)

    _, _, db, _, _ = load_znp_panel()
    q_formula_str = {}
    z_q204, _, _, _, _ = load_znp_panel()
    for r in z_q204.iter_rows(named=True):
        q_formula_str[int(r["qid"])] = str(r["formula"])

    db_by_q: dict[int, list[str]] = defaultdict(list)
    for r in db.sort("qid", "rank").iter_rows(named=True):
        qid = int(r["qid"])
        if qid in q_formula_str and str(r["formula"]) == q_formula_str[qid] and len(db_by_q[qid]) < 4:
                m = Chem.MolFromSmiles(r["smiles"])
                if m is not None:
                    csmi = Chem.MolToSmiles(stereo_free(m), canonical=True, isomericSmiles=False)
                    if csmi not in db_by_q[qid]:
                        db_by_q[qid].append(csmi)

    # Filter to queries that actually have >=1 same-formula DB isomer seed
    keep_idx = [i for i, q in enumerate(qids.tolist()) if len(db_by_q.get(int(q), [])) > 0]
    qids_k = qids[keep_idx]
    mols_k = mols[keep_idx]
    spectra_k = [spectra[i] for i in keep_idx]
    formula_k = formula[keep_idx]
    seeds_k = [db_by_q[int(q)] for q in qids_k.tolist()]

    max_len = 162
    pad_id = vocab.pad
    toks = np.full((len(mols_k), max_len), pad_id, dtype=np.uint8)
    for i, m in enumerate(mols_k.tolist()):
        sp_idx = int(pack.m_sp[m])
        a, b = int(pack.sp_off[sp_idx]), int(pack.sp_off[sp_idx + 1])
        n = min(b - a, max_len)
        toks[i, :n] = pack.sp_tok[a : a + n]

    return {
        "qids": qids_k,
        "formula": formula_k,
        "spectra": spectra_k,
        "tokens": toks,
        "seeds": seeds_k,
    }


@torch.no_grad()
def eval_znp_isorefine_nll(
    model: IsoRefineWriter,
    trunk: SpecUniTrunkWrapper,
    pack: WriterPack,
    val_cache: dict,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate held-out `z_np` teacher-forced NLL: real+seeds vs shuffled-spectrum+seeds vs real+no-seeds."""
    model.eval()
    qids = val_cache["qids"]
    formula = val_cache["formula"]
    spectra = val_cache["spectra"]
    toks = val_cache["tokens"]
    seeds = val_cache["seeds"]
    n = len(qids)
    pad_id = pack.vocab.pad
    ev_fields = evidence_fields(model.config)
    ctx_keys = ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid")

    # Mass-adjacent circular shift for shuffled spectrum anti-shortcut diagnostic
    shuf_spectra = [spectra[(i + 1) % n] for i in range(n)]

    nll_real_seed, nll_shuf_seed, nll_real_noseed = [], [], []
    for a in range(0, n, batch_size):
        z = min(a + batch_size, n)
        rows_r = hypothesis_rows(pack, model.config, spectra[a:z], formula[a:z])
        rows_s = hypothesis_rows(pack, model.config, shuf_spectra[a:z], formula[a:z])
        ctx_np = fill_isorefine_context_chunk(
            model.config,
            pack.vocab,
            formula[a:z],
            seeds[a:z],
            [[None] * len(s) for s in seeds[a:z]],
            use_error_maps=False,
        )
        ev_r = {k: torch.as_tensor(rows_r[k], device=device) for k in ev_fields}
        ev_s = {k: torch.as_tensor(rows_s[k], device=device) for k in ev_fields}
        ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
        ev_r_seed = {**ev_r, **ctx_t}
        ev_s_seed = {**ev_s, **ctx_t}
        ev_r_noseed = {**ev_r, **ctx_t, "c_tok": torch.full_like(ctx_t["c_tok"], pad_id)}

        tok_t = torch.from_numpy(toks[a:z]).to(device=device, dtype=torch.long)
        frm_t = torch.from_numpy(formula[a:z]).to(device=device, dtype=torch.int16)
        targets = tok_t[:, 1:]

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            qp_r, pv_r = trunk.encode_writer_evidence(ev_r)
            qp_s, pv_s = trunk.encode_writer_evidence(ev_s)
            lg_rs = model.forward_v4(tok_t[:, :-1], frm_t, ev_r_seed, specuni_qp=qp_r, specuni_mask=pv_r)
            lg_ss = model.forward_v4(tok_t[:, :-1], frm_t, ev_s_seed, specuni_qp=qp_s, specuni_mask=pv_s)
            lg_rn = model.forward_v4(tok_t[:, :-1], frm_t, ev_r_noseed, specuni_qp=qp_r, specuni_mask=pv_r)

        for lg, dst in ((lg_rs, nll_real_seed), (lg_ss, nll_shuf_seed), (lg_rn, nll_real_noseed)):
            el = F.cross_entropy(
                lg.float().reshape(-1, lg.shape[-1]),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="none",
            ).view_as(targets)
            dst.append(el.sum(dim=1).cpu().numpy())

    rs = np.concatenate(nll_real_seed)
    ss = np.concatenate(nll_shuf_seed)
    rn = np.concatenate(nll_real_noseed)
    return {
        "n": int(n),
        "med_nll_real_seed": round(float(np.median(rs)), 4),
        "mean_nll_real_seed": round(float(rs.mean()), 4),
        "med_nll_shuf_seed": round(float(np.median(ss)), 4),
        "mean_nll_shuf_seed": round(float(ss.mean()), 4),
        "med_nll_real_noseed": round(float(np.median(rn)), 4),
        "spec_gap_med": round(float(np.median(ss) - np.median(rs)), 4),
        "seed_gain_med": round(float(np.median(rn) - np.median(rs)), 4),
    }


def _collate_single(items: list[tuple[int, torch.Tensor]]) -> tuple[int, torch.Tensor]:
    return items[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train IsoRefine v1 (Same-Formula Isomer-Swap Refiner)")
    ap.add_argument("--mode", choices=("distill", "real"), required=True)
    ap.add_argument("--init-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECGEN_V4_BEST)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--distill-dir", type=Path, default=DATA_ROOT / DEFAULT_DISTILL_DIR)
    ap.add_argument("--pairs-dir", type=Path, default=DATA_ROOT / "data/tmp/distill_20261203/isomer_pairs")
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr-err", type=float, default=3.0e-4)
    ap.add_argument("--lr-ctx", type=float, default=1.5e-4)
    ap.add_argument("--lr-decoder", type=float, default=4.0e-5)
    ap.add_argument("--lr-encoder", type=float, default=2.0e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--err-drop-prob", type=float, default=0.25)
    ap.add_argument("--seed-drop-prob", type=float, default=0.10)
    ap.add_argument("--ce-drop-prob", type=float, default=0.25)
    ap.add_argument("--bucket-probs", type=str, default="0.35,0.35,0.30")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--freeze-backbone", action="store_true", help="Freeze enc+dec; train err_adapter+ctx_*+specuni_adapter only")
    ap.add_argument("--freeze-decoder", action="store_true", help="Freeze decoder; adapt enc+specuni_adapter+ctx_*+err_adapter")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    os.chdir(DATA_ROOT)
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    pack = WriterPack(args.pack)
    vocab = pack.vocab
    pad_id = vocab.pad

    model, init_state = IsoRefineWriter.from_checkpoint(args.init_ckpt, device=device)
    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device).eval()

    # Parameter groups: higher LR for AtomErrorAdapter + ctx_*, gentle LR for pretrained enc/dec
    err_params, ctx_params, dec_params, enc_params = [], [], [], []
    seen: set[int] = set()
    dec_prefixes = ("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "output.")
    for name, p in model.named_parameters():
        if name.startswith(("formula_head.", "se_adapter.")) or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        is_err = name.startswith(("err_adapter.", "specuni_adapter."))
        is_ctx = name.startswith(("ctx_", "peak_analog_"))
        is_dec = name.startswith(dec_prefixes)
        if args.freeze_backbone and not (is_err or is_ctx):
            p.requires_grad_(False)
            continue
        if args.freeze_decoder and is_dec:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if id(p) in seen:
            continue
        seen.add(id(p))
        if is_err:
            err_params.append(p)
        elif is_ctx:
            ctx_params.append(p)
        elif is_dec:
            dec_params.append(p)
        else:
            enc_params.append(p)

    print(
        f"[IsoRefine v1 ({args.mode})] init={args.init_ckpt} | steps={args.steps} accum={args.grad_accum} | "
        f"compile={args.compile} | err={sum(p.numel() for p in err_params):,} "
        f"ctx={sum(p.numel() for p in ctx_params):,} dec={sum(p.numel() for p in dec_params):,} "
        f"enc={sum(p.numel() for p in enc_params):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())

    param_groups = []
    for params, lr in (
        (err_params, args.lr_err),
        (ctx_params, args.lr_ctx),
        (dec_params, args.lr_decoder),
        (enc_params, args.lr_encoder),
    ):
        if params:
            param_groups.append({"params": params, "lr": lr, "base_lr": lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=True)

    # Build held-out z_np validation cache (strictly blind DB seeds, real vs shuffled spectra)
    val_cache = _build_znp_val_cache(pack, vocab)
    init_metrics = eval_znp_isorefine_nll(model, trunk, pack, val_cache, device)
    print(f"[IsoRefine v1 step=0] z_np_val={json.dumps(init_metrics)}", flush=True)

    # Build training dataset stream (total micro-batches = steps * grad_accum)
    total_micro = args.steps * args.grad_accum
    shapes = tuple(IsoRefineShape(b, model.config) for b in ISOREFINE_BUCKETS)
    layouts = tuple(s.layout()[0] for s in shapes)
    b_probs = tuple(float(x.strip()) for x in args.bucket_probs.split(",") if x.strip())
    assert len(b_probs) == len(ISOREFINE_BUCKETS), f"Expected {len(ISOREFINE_BUCKETS)} bucket probs, got {b_probs}"

    if args.mode == "distill":
        dataset = DistilledIsomerBatches(
            args.distill_dir,
            args.pairs_dir / "distill_pairs",
            model.config,
            vocab,
            pack.adduct_deltas,
            buckets=ISOREFINE_BUCKETS,
            bucket_probs=b_probs,
            seed=args.seed,
            steps=total_micro,
        )
    else:
        v4_filter_path = args.out / "v4_clean_filter.npz"
        _, _, _, v4_audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, args.analog_store, save_path=v4_filter_path)
        (args.out / "v4_clean_audit.json").write_text(json.dumps(v4_audit, indent=2) + "\n")
        dataset = RealIsomerBatches(
            args.pack,
            args.pairs_dir / "real_pairs",
            v4_filter_path,
            model.config,
            buckets=ISOREFINE_BUCKETS,
            bucket_probs=b_probs,
            seed=args.seed,
            steps=total_micro,
        )

    loader_kw: dict = {"batch_size": None, "shuffle": False, "num_workers": max(0, args.workers), "pin_memory": True}
    if args.workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["prefetch_factor"] = 2
        loader_kw["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kw)

    if args.compile:
        trunk.compile_trunk(mode="default", dynamic=False)
        train_forward = torch.compile(model.forward_v4, mode="default", dynamic=False)
    else:
        train_forward = model.forward_v4
    gpu_gen = torch.Generator(device=device).manual_seed(args.seed + 777)

    best_nll = float("inf")
    history: list[dict] = [{"step": 0, "val": init_metrics}]

    def _save_ckpt(path: Path, m_obj: IsoRefineWriter, step: int, metrics: dict) -> None:
        torch.save(
            {
                "model": m_obj.state_dict(),
                "config": vars(m_obj.config),
                "vocab": vocab.tokens,
                "d_specuni": m_obj.d_specuni,
                "d_se": m_obj.d_se,
                "specuni_ckpt": str(args.specuni_ckpt),
                "init_ckpt": str(args.init_ckpt),
                "mode": args.mode,
                "step": int(step),
                "metrics": metrics,
            },
            path,
        )

    # Save step-0 baseline reference only if improved later, or save initial best
    _save_ckpt(args.out / "best.pt", ema_model, 0, init_metrics)

    model.train()
    opt.zero_grad(set_to_none=True)
    # Zero-sync on-device loss accumulators!
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    tok_acc = torch.zeros((), device=device, dtype=torch.float32)
    step = 0
    micro_in_step = 0
    t_log = time.monotonic()

    with usage.Scope(whole=True) as scope:
        for b_idx, raw_cpu in loader:
            raw_gpu = raw_cpu.to(device, non_blocking=True)
            views = gpu_buf_views(raw_gpu, layouts[int(b_idx)])
            tokens = views["tokens"].long()
            formula = views["formula"]
            ev = {k: views[k] for k in views if k not in ("tokens", "formula")}

            ev = apply_isorefine_perturbations(
                ev,
                pad_id,
                err_drop_prob=args.err_drop_prob,
                seed_drop_prob=args.seed_drop_prob,
                ce_drop_prob=args.ce_drop_prob,
                calibrate_mcs_noise=True,
                generator=gpu_gen,
            )

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                qp, pv = trunk.encode_writer_evidence(ev)

            inp_tok = tokens[:, :-1]
            tgt_tok = tokens[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits = train_forward(inp_tok, formula, ev, specuni_qp=qp, specuni_mask=pv)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    tgt_tok.reshape(-1),
                    ignore_index=pad_id,
                    label_smoothing=float(args.label_smoothing),
                    reduction="mean",
                )

            (loss / float(args.grad_accum)).backward()
            n_valid_tok = (tgt_tok != pad_id).sum().float()
            loss_acc.add_(loss.detach() * n_valid_tok)
            tok_acc.add_(n_valid_tok)
            micro_in_step += 1

            if micro_in_step < args.grad_accum:
                continue

            step += 1
            micro_in_step = 0

            # Cosine LR schedule
            if step <= args.warmup:
                scale = float(step) / float(max(1, args.warmup))
            else:
                prog = float(step - args.warmup) / float(max(1, args.steps - args.warmup))
                scale = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            torch.nn.utils.clip_grad_norm_(
                [p for pg in opt.param_groups for p in pg["params"]], 1.0
            )
            opt.step()
            opt.zero_grad(set_to_none=True)

            # Fast EMA update (in-place foreach, zero sync!)
            with torch.no_grad():
                d_ema = min(args.ema_decay, 1.0 - 1.0 / float(step + 10))
                torch._foreach_lerp_(ema_params, src_params, 1.0 - d_ema)

            if step == 10 or step % args.log_every == 0 or step == args.steps:
                mean_tok_nll = float((loss_acc / tok_acc.clamp(min=1.0)).item())
                loss_acc.zero_()
                tok_acc.zero_()
                dt = time.monotonic() - t_log
                t_log = time.monotonic()
                n_s = 10 if step == 10 else args.log_every
                print(
                    f"[IsoRefine v1 ({args.mode}) step {step:4d}/{args.steps}] "
                    f"tok_nll={mean_tok_nll:.4f} | lr_scale={scale:.3f} | "
                    f"{n_s / max(dt, 1e-6):.2f} step/s | wall={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                val_m = eval_znp_isorefine_nll(ema_model, trunk, pack, val_cache, device)
                history.append({"step": step, "val": val_m})
                print(f"[IsoRefine v1 ({args.mode}) EVAL step={step}] z_np_val={json.dumps(val_m)}", flush=True)
                if val_m["med_nll_real_seed"] < best_nll:
                    best_nll = float(val_m["med_nll_real_seed"])
                    _save_ckpt(args.out / "best.pt", ema_model, step, val_m)
                _save_ckpt(args.out / "last.pt", ema_model, step, val_m)
                model.train()

            if step >= args.steps:
                break

    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
    summary = {
        "mode": args.mode,
        "init_ckpt": str(args.init_ckpt),
        "steps": int(step),
        "best_med_nll_real_seed": round(best_nll, 4),
        "peak_vram_gib": peak_vram,
        "total_wall_s": round(time.monotonic() - t0, 2),
        "history": history,
        "scope": scope.report(),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[IsoRefine v1 ({args.mode})] DONE: best_med_nll={best_nll:.4f} | "
        f"VRAM {peak_vram:.2f} GiB | wall {summary['total_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
