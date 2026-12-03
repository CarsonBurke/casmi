"""SpecGen v4 Stage-1: Analog-Conditioned Hard-CE Fine-Tune from `SpecGen v2 best.pt`.

Trains `SpecGenWriterV4` (`SpecGenWriter` + zero-init `SpecEmbedDonorAdapter`) with:
  - 100% of strictly V4-clean real MS/MS queries (`237,795` owners, `0` overlap across all 9 forbidden sets)
    receiving top-`K=4` `SpecEmbed-ANN v2` donors from `data/library_open_v2` (`~380k` V4-clean bank,
    strictly `ik14_donor != ik14_target`), with exact carrier-class ModiFinder peak-shift alignment,
    `delta_F`, `delta_M`, `cos_sim`, and `z_query / z_donor` interaction embeddings.
  - On-GPU `p_drop=0.35` donor dropout (zeroing BOTH `ctx_attn` donors and `SpecEmbedDonorAdapter` donors
    while keeping `z_query`), plus rank jitter & 15% near-mass hard-negative distractor swap.
  - Capped Bucket-2 real-query repetition (`SPECGEN_V4_BUCKETS`: `Bucket(162, queries=24, alone=36, synth=36)`)
    and gentle decoder/encoder LRs (`lr_adapter/ctx=2.5e-4`, `lr_dec=3.0e-5`, `lr_enc=1.5e-5`) to prevent
    the post-step-500 Bucket-2 over-sharpening diagnosed in `SpecGen v2`.

ZERO DPO, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, NEVER touches sealed H2.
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
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_SPECUNI_DATA10X,
    DEFAULT_SYNTH_V5,
    DEFAULT_WPACK,
    SpecUniTrunkWrapper,
    build_v4_clean_wpack_filter,
    compute_specgen_v2_loss,
    gpu_buf_views,
)
from casmi.writer.specgen_v4 import (  # noqa: E402
    DEFAULT_DONOR_STORE,
    DEFAULT_SPECGEN_V2_BEST,
    SPECGEN_V4_BUCKETS,
    SpecEmbedDonorStore,
    SpecGenWriterV4,
    V4AnalogBatches,
    V4AnalogShape,
    apply_se_donor_dropout,
    fill_se_context_chunk,
)
from scripts.writer.train_specgen_v2 import _AsyncGpuPrefetcher  # noqa: E402


@torch.no_grad()
def eval_znp_v4_nll(
    model: SpecGenWriterV4,
    trunk: SpecUniTrunkWrapper,
    pack: WriterPack,
    donor_store: SpecEmbedDonorStore,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, float]:
    """Diagnostic teacher-forced conditional NLL on `z_np` (both with `SpecEmbed-v2` donors and zero-analog)."""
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

    ev_panel = donor_store.load_eval_panel("z_np", qids)
    ev_fields = evidence_fields(model.config)
    ctx_keys = (
        "c_idx", "c_tok", "c_formula", "c_feat", "p_analog",
        "se_q", "se_q_valid", "se_d", "se_sim", "se_dm", "se_d_valid",
    )

    nll_with = []
    nll_no_an = []
    for a in range(0, len(qids), batch_size):
        z = min(a + batch_size, len(qids))
        rows = hypothesis_rows(pack, model.config, spectra[a:z], formula[a:z])
        ctx_np = fill_se_context_chunk(
            rows,
            model.config,
            formula[a:z],
            donor_store,
            ev_panel["q_emb"][a:z],
            ev_panel["nb"][a:z],
            ev_panel["sim"][a:z],
        )
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
        ev_t |= {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
        tok_t = torch.from_numpy(toks[a:z]).to(device=device, dtype=torch.long)
        frm_t = torch.from_numpy(formula[a:z]).to(device=device, dtype=torch.int16)

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t)
            logits_w = model.forward_v4(tok_t[:, :-1], frm_t, ev_t, specuni_qp=qp, specuni_mask=pv)
            ev_no = apply_se_donor_dropout(ev_t, 1.0, pad_id)
            logits_n = model.forward_v4(tok_t[:, :-1], frm_t, ev_no, specuni_qp=qp, specuni_mask=pv)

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
        "med_seq_nll_se_analog": round(float(np.median(w_arr)), 4),
        "mean_seq_nll_se_analog": round(float(w_arr.mean()), 4),
        "med_seq_nll_no_analog": round(float(np.median(n_arr)), 4),
        "mean_seq_nll_no_analog": round(float(n_arr.mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECGEN_V2_BEST)
    ap.add_argument("--donor-store", type=Path, default=DATA_ROOT / DEFAULT_DONOR_STORE)
    ap.add_argument("--corpus", type=Path, default=DATA_ROOT / "data/tmp/specgen_v1_20261201/open_np_corpus")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--synth", type=Path, default=DATA_ROOT / DEFAULT_SYNTH_V5)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr-adapter", type=float, default=2.5e-4)
    ap.add_argument("--lr-ctx", type=float, default=1.5e-4)
    ap.add_argument("--lr-decoder", type=float, default=3.0e-5)
    ap.add_argument("--lr-encoder", type=float, default=1.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--donor-drop-prob", type=float, default=0.35)
    ap.add_argument("--q-drop-prob", type=float, default=0.10)
    ap.add_argument("--distractor-prob", type=float, default=0.15)
    ap.add_argument("--ce-drop-p", type=float, default=0.35)
    ap.add_argument("--single-scan-p", type=float, default=0.25)
    ap.add_argument("--synth-focus-share", type=float, default=0.45)
    ap.add_argument("--min-bucket2-p", type=float, default=0.18)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--freeze-backbone", action="store_true", help="Freeze enc/dec/specuni_adapter; train only se_adapter + ctx/peak_analog")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    donor_store = SpecEmbedDonorStore(args.donor_store)

    v4_filter_path = args.out / "v4_clean_filter.npz"
    _, _, _, v4_audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, args.analog_store, save_path=v4_filter_path)
    (args.out / "v4_clean_audit.json").write_text(json.dumps(v4_audit, indent=2) + "\n")
    print(
        f"[SpecGen v4 Stage-1] V4-clean stream: {v4_audit['n_clean_owners']:,} owners, "
        f"{v4_audit['n_clean_scans']:,} scans | donor_bank={donor_store.n_donors:,} | "
        f"zero-exposure={v4_audit['overlap_counts']}",
        flush=True,
    )

    model, init_state = SpecGenWriterV4.from_checkpoint(args.init_ckpt, device=device, d_se=donor_store.d_emb)
    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device).eval()
    vocab = pack.vocab
    pad_id = vocab.pad

    adapter_params, ctx_params, dec_params, enc_params = [], [], [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if name.startswith("formula_head.") or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        if args.freeze_backbone and not name.startswith(("se_adapter.", "ctx_", "peak_analog_")):
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith(("se_adapter.", "specuni_adapter.")):
            adapter_params.append(p)
        elif name.startswith(("ctx_", "peak_analog_")):
            ctx_params.append(p)
        elif name.startswith(("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "output.")):
            dec_params.append(p)
        else:
            enc_params.append(p)

    print(
        f"[SpecGen v4 Stage-1] Warm-start={args.init_ckpt} | trunk={args.specuni_ckpt} "
        f"(denoise={trunk.denoise_cfg.name}) | p_drop={args.donor_drop_prob} | compile={args.compile} | "
        f"adapter={sum(p.numel() for p in adapter_params):,} ctx={sum(p.numel() for p in ctx_params):,} "
        f"dec={sum(p.numel() for p in dec_params):,} enc={sum(p.numel() for p in enc_params):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())

    param_groups = []
    for params, lr in (
        (adapter_params, args.lr_adapter),
        (ctx_params, args.lr_ctx),
        (dec_params, args.lr_decoder),
        (enc_params, args.lr_encoder),
    ):
        if params:
            param_groups.append({"params": params, "lr": lr, "base_lr": lr})
    opt = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / max(args.warmup, 1)
        prog = float(step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    # Step 0 zero-shot diagnostic (exact SpecGen v2 parity + SpecEmbed-v2 donors!)
    base_znp = eval_znp_v4_nll(ema_model, trunk, pack, donor_store, device)
    print(f"[SpecGen v4 Stage-1 step 0] z_np_cond={base_znp}", flush=True)

    if args.compile:
        trunk.compile_trunk(mode="default", dynamic=False)
        fwd_fn = torch.compile(model.forward_v4, mode="default", dynamic=False)
    else:
        fwd_fn = model.forward_v4

    focus_path = args.synth / "heavy_np_focus_rows.npy"
    ds = V4AnalogBatches(
        args.pack,
        model.config,
        buckets=SPECGEN_V4_BUCKETS,
        seed=args.seed,
        synth=args.synth,
        np_share=0.50,
        focus=focus_path,
        focus_share=args.synth_focus_share,
        ce_drop_p=args.ce_drop_p,
        min_bucket2_p=args.min_bucket2_p,
        single_scan_p=args.single_scan_p,
        v4_filter_path=v4_filter_path,
        open_np_corpus_path=args.corpus,
        donor_store_path=args.donor_store,
        distractor_prob=args.distractor_prob,
    )
    loader_kw: dict = {"batch_size": None, "num_workers": args.workers, "pin_memory": True}
    if args.workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["prefetch_factor"] = 2
    loader = DataLoader(ds, **loader_kw)
    prefetcher = _AsyncGpuPrefetcher(iter(loader), device)

    drop_gen = torch.Generator(device=device).manual_seed(args.seed + 31)
    ev_keys = set(evidence_fields(model.config)) | {
        "c_idx", "p_analog", "c_tok", "c_formula", "c_feat",
        "se_q", "se_q_valid", "se_d", "se_sim", "se_dm", "se_d_valid",
    }
    bucket_layouts = [V4AnalogShape(b, model.config, d_se=donor_store.d_emb).layout()[0] for b in SPECGEN_V4_BUCKETS]

    def _save(tag: str, src_model: SpecGenWriterV4, step: int, metrics: dict) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in src_model.state_dict().items()},
            "config": init_state["config"],
            "vocab": init_state["vocab"],
            "d_specuni": int(src_model.d_specuni),
            "d_se": int(src_model.d_se),
            "specuni_ckpt": str(args.specuni_ckpt),
            "donor_store": str(args.donor_store),
            "denoise_mode": trunk.denoise_cfg.name,
            "step": int(step),
            "stage": "specgen_v4_stage1",
            "metrics": metrics,
        }
        torch.save(payload, args.out / f"{tag}.pt")

    history = [{"step": 0, "z_np_cond": base_znp}]
    best_score = 0.7 * base_znp["med_seq_nll_se_analog"] + 0.3 * base_znp["med_seq_nll_no_analog"]
    best_step = 0
    _save("best", ema_model, 0, {"z_np_cond": base_znp})

    all_trainable = adapter_params + ctx_params + dec_params + enc_params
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
                ev_t = apply_se_donor_dropout(
                    ev_t, args.donor_drop_prob, pad_id, q_drop_prob=args.q_drop_prob, generator=drop_gen
                )

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    qp, pv = trunk.encode_writer_evidence(ev_t)

                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    logits = fwd_fn(tok_t[:, :-1], frm_t, ev_t, specuni_qp=qp, specuni_mask=pv)
                    loss = compute_specgen_v2_loss(logits, tok_t[:, 1:], pad_id, eps=0.0)
                (loss / args.grad_accum).backward()
                step_loss = step_loss + loss.detach().float() / args.grad_accum

            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()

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
                gq = float(model.se_adapter.gate_q.detach().abs().mean().item())
                gd = float(model.se_adapter.gate_d.detach().abs().mean().item())
                gc = float(model.se_adapter.gate_ctx.detach().abs().mean().item())
                elapsed = time.monotonic() - t_train_start
                s_per_step = (
                    (time.monotonic() - t_warm_start) / max(step - 20, 1)
                    if (t_warm_start is not None and step > 20)
                    else elapsed / step
                )
                print(
                    f"[SpecGen v4 S1 step {step}/{args.steps}] loss={lv:.4f} ema={loss_ema:.4f} "
                    f"se_gates=(q={gq:.4f},d={gd:.4f},c={gc:.4f}) b_len={b_len} "
                    f"lr_a={opt.param_groups[0]['lr']:.2e} s/step={s_per_step:.3f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if window_cnt > 0:
                    lv = float((loss_window / window_cnt).item())
                    loss_window.zero_()
                    window_cnt = 0
                    loss_ema = lv if loss_ema == 0.0 else 0.90 * loss_ema + 0.10 * lv
                ev_znp = eval_znp_v4_nll(ema_model, trunk, pack, donor_store, device)
                gq = float(ema_model.se_adapter.gate_q.detach().abs().mean().item())
                gd = float(ema_model.se_adapter.gate_d.detach().abs().mean().item())
                gc = float(ema_model.se_adapter.gate_ctx.detach().abs().mean().item())
                rec = {
                    "step": step,
                    "loss_ema": round(loss_ema, 5),
                    "se_gates": {"q": round(gq, 5), "d": round(gd, 5), "ctx": round(gc, 5)},
                    "z_np_cond": ev_znp,
                }
                history.append(rec)
                znp_score = 0.7 * ev_znp["med_seq_nll_se_analog"] + 0.3 * ev_znp["med_seq_nll_no_analog"]
                if znp_score < best_score:
                    best_score = znp_score
                    best_step = step
                    _save("best", ema_model, step, rec)
                _save("last", ema_model, step, rec)
                print(
                    f"[SpecGen v4 S1 EVAL step {step}] loss_ema={loss_ema:.4f} "
                    f"z_np_se_an={ev_znp['med_seq_nll_se_analog']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_se_analog'] - base_znp['med_seq_nll_se_analog']:+.2f}) "
                    f"z_np_no_an={ev_znp['med_seq_nll_no_analog']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_no_analog'] - base_znp['med_seq_nll_no_analog']:+.2f}) "
                    f"best_step={best_step}",
                    flush=True,
                )

    summary = {
        "stage": "specgen_v4_stage1",
        "init_ckpt": str(args.init_ckpt),
        "donor_store": str(args.donor_store),
        "steps": args.steps,
        "best_step": best_step,
        "donor_drop_prob": args.donor_drop_prob,
        "distractor_prob": args.distractor_prob,
        "base_z_np_cond": base_znp,
        "final": history[-1],
        "history": history,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "specgen_v4_s1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[SpecGen v4 Stage-1 DONE] wall={summary['seconds']}s best_step={best_step} peak_vram={summary['gpu_peak_gb']}G", flush=True)


if __name__ == "__main__":
    main()
