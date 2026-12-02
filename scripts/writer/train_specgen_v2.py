"""SpecGen v2: Fast Compiled + Pure Hard CE (eps=0.0) + 235k V4-Clean Real MS/MS Owners + 644k Open-NP Co-Training.

Fixes all three SpecGen v1 bottlenecks in a single fast compiled run (ZERO DPO):
  1. Eliminates the 37.5% dead-end bug (`eps=0.0` pure fused hard CE, zero uniform grammar smoothing)
     and co-trains spectral + Open-NP prior jointly from `analog_v5_24k/best.pt` (no Stage 1 drift).
  2. Unlocks all ~238k strictly V4-clean real MS/MS owners (~1.56M clean scans) via `V4CleanBatches`
     (50% V4-clean real MS/MS + 25% heavy-NP synth + 25% 644k Open-NP prior replay, 0 overlap with
     selection/W1/H1/NP500/z_np/wfsr_tuebingen_v2/CLEAN_SERIES/Omni-V4, NEVER touching sealed H2).
  3. ~5x faster training via `torch.compile` on both `SpecGenWriter` and frozen `SpecUni` (`data10x_v1_c1rag`
     with automatic pure-physics `SpecDenoise ABC`), fused `F.cross_entropy`, single-DMA pinned async H2D
     prefetch, fused AdamW, `_foreach` EMA, and zero CPU-GPU syncs in the inner loop.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import Bucket, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.batchbuf import layout as buf_layout  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_ANALOG_V5,
    DEFAULT_SPECUNI_DATA10X,
    DEFAULT_SYNTH_ANALOG_V5,
    DEFAULT_SYNTH_V5,
    DEFAULT_WPACK,
    SpecGenWriter,
    SpecUniTrunkWrapper,
    V4CleanBatches,
    apply_analog_dropout,
    build_v4_clean_wpack_filter,
    compute_specgen_v2_loss,
    gpu_buf_views,
)
from scripts.aligned.stage1_guided_decode import _fill_context_chunk, _load_analog_list  # noqa: E402

# 50% strictly V4-clean real MS/MS owners + 25% heavy-NP synth + 25% 644k Open-NP prior replay
SPECGEN_V2_BUCKETS = (
    Bucket(56, 144, 72, 72),
    Bucket(88, 90, 45, 45),
    Bucket(162, 48, 24, 24),
)


class _AsyncGpuPrefetcher:
    """Overlaps single-DMA pinned H2D transfer on a dedicated CUDA stream with GPU compute."""

    def __init__(self, loader_iter, device: torch.device):
        self._it = loader_iter
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._next: tuple[int, torch.Tensor] | None = None
        self._preload()

    def _preload(self) -> None:
        b_idx, raw_buf = next(self._it)
        with torch.cuda.stream(self._stream):
            gpu_buf = raw_buf.to(device=self._device, non_blocking=True)
        self._next = (int(b_idx), gpu_buf)

    def next_batch(self) -> tuple[int, torch.Tensor]:
        assert self._next is not None
        torch.cuda.current_stream(self._device).wait_stream(self._stream)
        item = self._next
        item[1].record_stream(torch.cuda.current_stream(self._device))
        self._preload()
        return item


@torch.no_grad()
def _eval_znp_cond_nll(
    model: SpecGenWriter,
    trunk: SpecUniTrunkWrapper,
    pack: WriterPack,
    an_store: AnalogStore,
    an_store_dir: Path,
    device: torch.device,
    *,
    analog_mode: str = "mixed",
    batch_size: int = 16,
) -> dict[str, float]:
    """Diagnostic teacher-forced conditional NLL on `z_np` (both with analogs and analog-free)."""
    model.eval()
    novel_z = DATA_ROOT / "data/aligned/holdouts/novel_z.parquet"
    hq = holdout_queries(pack, novel_z).filter(pl.col("pool") == "z_np").sort("qid")
    qids = hq["qid"].to_numpy()
    mols = hq["mol"].to_numpy()
    spectra = [np.asarray(s, dtype=np.int64) for s in hq["spectra"].to_list()]
    formula = np.asarray(pack.m_formula[mols], dtype=np.int16)
    max_len = model.config.max_len
    pad_id = pack.vocab.pad

    toks = np.full((len(mols), max_len), pad_id, dtype=np.uint8)
    for i, m in enumerate(mols.tolist()):
        sp_idx = int(pack.m_sp[m])
        a, b = int(pack.sp_off[sp_idx]), int(pack.sp_off[sp_idx + 1])
        n = min(b - a, max_len)
        toks[i, :n] = pack.sp_tok[a : a + n]

    an_list = _load_analog_list(an_store_dir, "clean_z", analog_mode, qids)
    ev_fields = evidence_fields(model.config)

    nll_with = []
    nll_no_an = []
    for a in range(0, len(qids), batch_size):
        z = min(a + batch_size, len(qids))
        rows = hypothesis_rows(pack, model.config, spectra[a:z], formula[a:z])
        ctx_np = _fill_context_chunk(rows, model.config, formula[a:z], an_store, an_list[a:z], pack)
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
        ev_t |= {k: torch.as_tensor(ctx_np[k], device=device) for k in ("c_tok", "c_formula", "c_feat", "p_analog")}
        tok_t = torch.from_numpy(toks[a:z]).to(device=device, dtype=torch.long)
        frm_t = torch.from_numpy(formula[a:z]).to(device=device, dtype=torch.int16)

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t)
            logits_w = model.forward_with_specuni(tok_t[:, :-1], frm_t, ev_t, specuni_qp=qp, specuni_mask=pv)
            ev_no = apply_analog_dropout(ev_t, 1.0, pad_id)
            logits_n = model.forward_with_specuni(tok_t[:, :-1], frm_t, ev_no, specuni_qp=qp, specuni_mask=pv)

        targets = tok_t[:, 1:]
        for logits, dst in ((logits_w, nll_with), (logits_n, nll_no_an)):
            el = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="none",
            ).view_as(targets)
            dst.append(el.sum(dim=1).cpu().numpy())

    w_arr = np.concatenate(nll_with)
    n_arr = np.concatenate(nll_no_an)
    return {
        "n": int(len(qids)),
        "med_seq_nll_mixed": round(float(np.median(w_arr)), 4),
        "mean_seq_nll_mixed": round(float(w_arr.mean()), 4),
        "med_seq_nll_no_analog": round(float(np.median(n_arr)), 4),
        "mean_seq_nll_no_analog": round(float(n_arr.mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init-ckpt", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_V5 / "best.pt")
    ap.add_argument("--corpus", type=Path, default=DATA_ROOT / "data/tmp/specgen_v1_20261201/open_np_corpus")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--synth", type=Path, default=DATA_ROOT / DEFAULT_SYNTH_V5)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--synth-analog", type=Path, default=DATA_ROOT / DEFAULT_SYNTH_ANALOG_V5)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr-adapter", type=float, default=3.0e-4)
    ap.add_argument("--lr-decoder", type=float, default=1.0e-4)
    ap.add_argument("--lr-encoder", type=float, default=5.0e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.0, help="0.0 = pure hard CE (SpecGen v2 default)")
    ap.add_argument("--analog-drop-prob", type=float, default=0.40)
    ap.add_argument("--ce-drop-p", type=float, default=0.35)
    ap.add_argument("--single-scan-p", type=float, default=0.25)
    ap.add_argument("--synth-focus-share", type=float, default=0.45)
    ap.add_argument("--min-bucket2-p", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)

    # 1. Build strictly V4-clean filter over wpack2 (~238k real MS/MS owners, ~1.56M clean scans, 0 overlap)
    v4_filter_path = args.out / "v4_clean_filter.npz"
    _, _, _, v4_audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, args.analog_store, save_path=v4_filter_path)
    (args.out / "v4_clean_audit.json").write_text(json.dumps(v4_audit, indent=2) + "\n")
    print(
        f"[SpecGen v2] V4-clean real MS/MS stream: {v4_audit['n_clean_owners']:,} owners, "
        f"{v4_audit['n_clean_scans']:,} clean scans, buckets={v4_audit['bucket_counts']}, "
        f"zero-exposure overlaps={v4_audit['overlap_counts']}",
        flush=True,
    )

    model, init_state = SpecGenWriter.from_checkpoint(args.init_ckpt, device=device)
    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device)
    trunk.eval()
    vocab = pack.vocab
    pad_id = vocab.pad

    # Unfreeze all SpecGenWriter params (except unused formula_head)
    adapter_params, dec_params, enc_params = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("formula_head.") or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if name.startswith("specuni_adapter."):
            adapter_params.append(p)
        elif name.startswith(
            ("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "ctx_attn.", "output.")
        ):
            dec_params.append(p)
        else:
            enc_params.append(p)

    seen: set[int] = set()

    def _dedup(ps: list[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
        out = []
        for p in ps:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    adapter_params = _dedup(adapter_params)
    dec_params = _dedup(dec_params)
    enc_params = _dedup(enc_params)

    print(
        f"[SpecGen v2] Warm-start={args.init_ckpt} | trunk={args.specuni_ckpt} "
        f"(denoise={trunk.denoise_cfg.name}) | eps={args.eps} | compile={args.compile} | "
        f"adapter={sum(p.numel() for p in adapter_params):,} "
        f"dec={sum(p.numel() for p in dec_params):,} "
        f"enc={sum(p.numel() for p in enc_params):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())

    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.lr_adapter, "base_lr": args.lr_adapter},
            {"params": dec_params, "lr": args.lr_decoder, "base_lr": args.lr_decoder},
            {"params": enc_params, "lr": args.lr_encoder, "base_lr": args.lr_encoder},
        ],
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / max(args.warmup, 1)
        prog = float(step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    # Step 0 diagnostic (eager, before compile)
    base_znp = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
    print(f"[SpecGen v2 step 0] z_np_cond={base_znp}", flush=True)

    # Compile model forward & frozen SpecUni trunk for fast training (static 3-bucket shapes -> dynamic=False)
    if args.compile:
        trunk.compile_trunk(mode="default", dynamic=False)
        fwd_fn = torch.compile(model.forward_with_specuni, mode="default", dynamic=False)
    else:
        fwd_fn = model.forward_with_specuni

    # Strictly V4-clean DataLoader with in-worker Open-NP prior replay
    focus_path = args.synth / "heavy_np_focus_rows.npy"
    ds = V4CleanBatches(
        args.pack,
        model.config,
        buckets=SPECGEN_V2_BUCKETS,
        seed=args.seed,
        synth=args.synth,
        np_share=0.50,
        focus=focus_path,
        focus_share=args.synth_focus_share,
        analog_store=args.analog_store,
        synth_analog=args.synth_analog,
        ce_drop_p=args.ce_drop_p,
        min_bucket2_p=args.min_bucket2_p,
        single_scan_p=args.single_scan_p,
        v4_filter_path=v4_filter_path,
        open_np_corpus_path=args.corpus,
    )
    loader_kw: dict = {"batch_size": None, "num_workers": args.workers, "pin_memory": True}
    if args.workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["prefetch_factor"] = 2
    loader = DataLoader(ds, **loader_kw)
    prefetcher = _AsyncGpuPrefetcher(iter(loader), device)

    drop_gen = torch.Generator(device=device).manual_seed(args.seed + 17)
    ev_keys = set(evidence_fields(model.config)) | {"c_idx", "p_analog", "c_tok", "c_formula", "c_feat"}
    bucket_layouts = [buf_layout(b.fields(model.config))[0] for b in SPECGEN_V2_BUCKETS]

    def _save(tag: str, src_model: SpecGenWriter, step: int, metrics: dict) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in src_model.state_dict().items()},
            "config": init_state["config"],
            "vocab": init_state["vocab"],
            "d_specuni": src_model.d_specuni,
            "specuni_ckpt": str(args.specuni_ckpt),
            "denoise_mode": trunk.denoise_cfg.name,
            "step": step,
            "stage": "specgen_v2",
            "metrics": metrics,
        }
        torch.save(payload, args.out / f"{tag}.pt")

    history = [{"step": 0, "z_np_cond": base_znp}]
    best_score = float("inf")
    _save("best", ema_model, 0, {"z_np_cond": base_znp})

    all_trainable = adapter_params + dec_params + enc_params
    t_train_start = time.monotonic()
    t_warm_start = None
    with usage.Scope() as scope:
        loss_ema = 0.0
        loss_window = torch.zeros((), device=device, dtype=torch.float32)
        window_cnt = 0
        for step in range(1, args.steps + 1):
            sc = lr_scale(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * sc

            model.train()
            opt.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device, dtype=torch.float32)
            b_len = 0
            for _micro in range(args.grad_accum):
                b_idx, gpu_buf = prefetcher.next_batch()
                v = gpu_buf_views(gpu_buf, bucket_layouts[b_idx])
                tok_t = v["tokens"].long()
                frm_t = v["formula"]
                b_len = int(tok_t.shape[1])
                ev_t = {k: v[k] for k in ev_keys if k in v}
                ev_t = apply_analog_dropout(ev_t, args.analog_drop_prob, pad_id, generator=drop_gen)

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    qp, pv = trunk.encode_writer_evidence(ev_t)

                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    logits = fwd_fn(tok_t[:, :-1], frm_t, ev_t, specuni_qp=qp, specuni_mask=pv)
                    loss = compute_specgen_v2_loss(
                        logits,
                        tok_t[:, 1:],
                        pad_id,
                        eps=args.eps,
                        tokens=tok_t if args.eps > 0.0 else None,
                        formula=frm_t if args.eps > 0.0 else None,
                        vocab=vocab if args.eps > 0.0 else None,
                    )
                (loss / args.grad_accum).backward()
                step_loss = step_loss + loss.detach().float() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()

            # Vectorized foreach EMA update
            with torch.no_grad():
                d = min(args.ema_decay, 1.0 - 1.0 / (step + 10.0))
                torch._foreach_mul_(ema_params, d)
                torch._foreach_add_(ema_params, src_params, alpha=1.0 - d)

            loss_window = loss_window + step_loss
            window_cnt += 1
            if step == 20:
                torch.cuda.synchronize()
                t_warm_start = time.monotonic()

            if step % args.log_every == 0 or step == 1:
                lv = float((loss_window / max(window_cnt, 1)).item())
                loss_window.zero_()
                window_cnt = 0
                loss_ema = lv if step == 1 else 0.90 * loss_ema + 0.10 * lv
                g_norm = float(model.specuni_adapter.gate.detach().abs().mean().item())
                elapsed = time.monotonic() - t_train_start
                s_per_step = (
                    (time.monotonic() - t_warm_start) / max(step - 20, 1)
                    if (t_warm_start is not None and step > 20)
                    else elapsed / step
                )
                print(
                    f"[SpecGen v2 step {step}/{args.steps}] loss={lv:.4f} ema={loss_ema:.4f} "
                    f"gate_abs={g_norm:.4f} b_len={b_len} lr_a={opt.param_groups[0]['lr']:.2e} "
                    f"s/step={s_per_step:.3f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if window_cnt > 0:
                    lv = float((loss_window / window_cnt).item())
                    loss_window.zero_()
                    window_cnt = 0
                    loss_ema = lv if loss_ema == 0.0 else 0.90 * loss_ema + 0.10 * lv
                ev_znp = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
                g_norm = float(ema_model.specuni_adapter.gate.detach().abs().mean().item())
                rec = {
                    "step": step,
                    "loss_ema": round(loss_ema, 5),
                    "gate_abs_mean": round(g_norm, 5),
                    "z_np_cond": ev_znp,
                }
                history.append(rec)
                # Track best by combined z_np conditional NLL (mixed + no_analog)
                znp_score = 0.5 * (ev_znp["med_seq_nll_mixed"] + ev_znp["med_seq_nll_no_analog"])
                if znp_score < best_score:
                    best_score = znp_score
                    _save("best", ema_model, step, rec)
                _save("last", ema_model, step, rec)
                print(
                    f"[SpecGen v2 EVAL step {step}] loss_ema={loss_ema:.4f} gate={g_norm:.4f} "
                    f"z_np_mixed={ev_znp['med_seq_nll_mixed']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_mixed'] - base_znp['med_seq_nll_mixed']:+.2f}) "
                    f"z_np_no_an={ev_znp['med_seq_nll_no_analog']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_no_analog'] - base_znp['med_seq_nll_no_analog']:+.2f})",
                    flush=True,
                )

    summary = {
        "stage": "specgen_v2",
        "steps": args.steps,
        "eps": args.eps,
        "compile": args.compile,
        "specuni_ckpt": str(args.specuni_ckpt),
        "denoise_mode": trunk.denoise_cfg.name,
        "analog_drop_prob": args.analog_drop_prob,
        "ce_drop_p": args.ce_drop_p,
        "single_scan_p": args.single_scan_p,
        "synth_focus_share": args.synth_focus_share,
        "v4_clean_audit": v4_audit,
        "base_z_np_cond": base_znp,
        "final": history[-1],
        "history": history,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "specgen_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
