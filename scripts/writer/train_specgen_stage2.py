"""Stage 2: Frozen `SpecUni v7-arch` Trunk Adapter + Supervised Spectral Fine-Tuning (`SpecGen v1`, Zero DPO).

Attaches frozen `SpecUni v7-arch` `MultiScanBagEncoder` peak tokens `qp (B, P<=160, 384)` via
`SpecUniMemoryAdapter` (`Linear(384, 512) + LayerNorm` + zero-init output gate) into `Writer`'s
decoder cross-attention memory (`extra_memory` + `extra_mask`), keeping `1` formula token +
lossless annotated peak tokens + `4` analog `ctx_attn` slots.

Trains purely supervised (ZERO DPO!) with:
  - `grammar_smoothed_nll_loss(eps=0.003)`
  - `analog_drop_prob = 0.40`
  - `ce_drop_p = 0.35`
  - `single_scan_p = 0.25`
  - `synth_focus_share = 0.45` on heavy open-NPs (`>= 450 Da`)
  - Formula-only `alone` rows drawn from our Stage 0 V4-clean Open-NP corpus so the Stage 1 prior stays sharp.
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.holdout import NOVEL_Z  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import Bucket, Batches, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.batchbuf import layout as buf_layout  # noqa: E402
from casmi.batchbuf import views as buf_views  # noqa: E402

# Half-width HEAVY_SYNTH_BUCKETS paired with grad_accum=2 -> exact same effective batch size
# at ~12 GiB VRAM (half of 31 GiB with 192 + 160 = 352 memory tokens across 8 decoder layers).
SPECGEN_BUCKETS = (
    Bucket(56, 96, 96, 96),
    Bucket(88, 36, 60, 84),
    Bucket(162, 8, 32, 56),
)
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.dpo import compute_grammar_valid_masks, grammar_smoothed_nll_loss  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_SPECUNI_V7,
    DEFAULT_SYNTH_ANALOG_V5,
    DEFAULT_SYNTH_V5,
    DEFAULT_WPACK,
    OpenNPCorpus,
    SpecGenWriter,
    SpecUniTrunkWrapper,
    apply_analog_dropout,
)
from scripts.aligned.stage1_guided_decode import _fill_context_chunk, _load_analog_list  # noqa: E402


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
            el = torch.nn.functional.cross_entropy(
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
    ap.add_argument("--init-ckpt", type=Path, required=True, help="Stage 1 best.pt checkpoint")
    ap.add_argument("--corpus", type=Path, required=True, help="Stage 0 Open-NP corpus dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--specuni-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_V7)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--synth", type=Path, default=DATA_ROOT / DEFAULT_SYNTH_V5)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--synth-analog", type=Path, default=DATA_ROOT / DEFAULT_SYNTH_ANALOG_V5)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--lr-adapter", type=float, default=3.0e-4)
    ap.add_argument("--lr-decoder", type=float, default=1.0e-4)
    ap.add_argument("--lr-encoder", type=float, default=5.0e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.003)
    ap.add_argument("--analog-drop-prob", type=float, default=0.40)
    ap.add_argument("--ce-drop-p", type=float, default=0.35)
    ap.add_argument("--single-scan-p", type=float, default=0.25)
    ap.add_argument("--synth-focus-share", type=float, default=0.45)
    ap.add_argument("--min-bucket2-p", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    corpus = OpenNPCorpus(args.corpus)
    model, init_state = SpecGenWriter.from_checkpoint(args.init_ckpt, device=device)
    trunk = SpecUniTrunkWrapper(args.specuni_ckpt).to(device)
    trunk.eval()
    vocab = pack.vocab
    pad_id = vocab.pad

    # Unfreeze all SpecGenWriter params (except formula_head which is unused in C3 decoding)
    adapter_params, dec_params, enc_params = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("formula_head.") or name == "formula_unknown":
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if name.startswith("specuni_adapter."):
            adapter_params.append(p)
        elif name.startswith(("token.", "position.", "remaining.", "decoder.", "decoder_norm.", "ctx_attn.", "output.")):
            dec_params.append(p)
        else:
            enc_params.append(p)

    # Deduplicate shared output.weight / token.weight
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
        f"[Stage 2] Loaded {args.init_ckpt} + frozen SpecUni v7_arch ({args.specuni_ckpt}) | "
        f"adapter={sum(p.numel() for p in adapter_params):,} "
        f"dec={sum(p.numel() for p in dec_params):,} "
        f"enc={sum(p.numel() for p in enc_params):,}",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.lr_adapter, "base_lr": args.lr_adapter},
            {"params": dec_params, "lr": args.lr_decoder, "base_lr": args.lr_decoder},
            {"params": enc_params, "lr": args.lr_encoder, "base_lr": args.lr_encoder},
        ],
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / max(args.warmup, 1)
        prog = float(step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    # DataLoader over wpack2_p128_guarded + synth_v5_clean (heavy NP focus) + analogs
    focus_path = args.synth / "heavy_np_focus_rows.npy"
    ds = Batches(
        args.pack,
        model.config,
        buckets=SPECGEN_BUCKETS,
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
    )
    loader_kw: dict = {"batch_size": None, "num_workers": args.workers, "pin_memory": True}
    if args.workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["multiprocessing_context"] = "spawn"
    loader = DataLoader(ds, **loader_kw)
    it = iter(loader)

    # Step 0 diagnostic
    base_znp = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
    print(f"[Stage 2 step 0] z_np_cond={base_znp}", flush=True)

    rng = np.random.default_rng(args.seed + 99)
    drop_gen = torch.Generator(device=device).manual_seed(args.seed + 17)
    ev_keys = set(evidence_fields(model.config)) | {"c_idx", "p_analog", "c_tok", "c_formula", "c_feat"}
    bucket_layouts = [buf_layout(b.fields(model.config))[0] for b in SPECGEN_BUCKETS]

    def _save(tag: str, src_model: SpecGenWriter, step: int, metrics: dict) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in src_model.state_dict().items()},
            "config": init_state["config"],
            "vocab": init_state["vocab"],
            "d_specuni": src_model.d_specuni,
            "specuni_ckpt": str(args.specuni_ckpt),
            "step": step,
            "stage": "specgen_v1_stage2",
            "metrics": metrics,
        }
        torch.save(payload, args.out / f"{tag}.pt")

    history = [{"step": 0, "z_np_cond": base_znp}]
    best_score = float("inf")
    _save("best", ema_model, 0, {"z_np_cond": base_znp})

    all_trainable = adapter_params + dec_params + enc_params
    with usage.Scope() as scope:
        loss_ema = 0.0
        for step in range(1, args.steps + 1):
            sc = lr_scale(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * sc

            model.train()
            opt.zero_grad(set_to_none=True)
            lv = 0.0
            b_len = 0
            for _micro in range(args.grad_accum):
                b_idx, raw_buf = next(it)
                v = buf_views(raw_buf.numpy(), bucket_layouts[int(b_idx)])
                # Replace formula-only `alone` rows with V4-clean Open-NP corpus draws to keep Stage 1 prior sharp!
                tokens_np = v["tokens"].copy()
                formula_np = v["formula"].copy()
                n_ev = int(v["p_slot"].shape[0])
                n_alone = tokens_np.shape[0] - n_ev
                b_len = int(tokens_np.shape[1])
                if n_alone > 0 and b_len in corpus.buckets:
                    op_tok, op_frm = corpus.sample_bucket(b_len, n_alone, rng, pad_id=pad_id)
                    tokens_np[n_ev:] = op_tok
                    formula_np[n_ev:] = op_frm

                tok_t = torch.from_numpy(tokens_np).to(device=device, dtype=torch.long, non_blocking=True)
                frm_t = torch.from_numpy(formula_np).to(device=device, dtype=torch.int16, non_blocking=True)
                ev_t = {k: torch.from_numpy(v[k]).to(device=device, non_blocking=True) for k in ev_keys if k in v}

                # Apply analog_drop_prob = 0.40
                ev_t = apply_analog_dropout(ev_t, args.analog_drop_prob, pad_id, generator=drop_gen)

                # Frozen SpecUni v7-arch trunk encoding on evidence rows
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    qp, pv = trunk.encode_writer_evidence(ev_t)

                valid_mask = compute_grammar_valid_masks(tok_t, frm_t, vocab)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    logits = model.forward_with_specuni(
                        tok_t[:, :-1], frm_t, ev_t, specuni_qp=qp, specuni_mask=pv
                    )
                    loss = grammar_smoothed_nll_loss(logits, tok_t[:, 1:], valid_mask, pad_id, eps=args.eps)
                (loss / args.grad_accum).backward()
                lv += float(loss.item()) / args.grad_accum
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()

            # EMA update
            with torch.no_grad():
                d = min(args.ema_decay, 1.0 - 1.0 / (step + 10.0))
                for pe, p in zip(ema_model.parameters(), model.parameters(), strict=True):
                    pe.mul_(d).add_(p, alpha=1.0 - d)

            loss_ema = lv if step == 1 else 0.96 * loss_ema + 0.04 * lv

            if step % 100 == 0 or step == 1:
                g_norm = float(model.specuni_adapter.gate.detach().abs().mean().item())
                print(
                    f"[Stage 2 step {step}/{args.steps}] loss={lv:.4f} ema={loss_ema:.4f} "
                    f"gate_abs={g_norm:.4f} b_len={b_len} lr_a={opt.param_groups[0]['lr']:.2e} "
                    f"elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev_znp = _eval_znp_cond_nll(ema_model, trunk, pack, an_store, args.analog_store, device)
                g_norm = float(ema_model.specuni_adapter.gate.detach().abs().mean().item())
                rec = {
                    "step": step,
                    "loss_ema": round(loss_ema, 5),
                    "gate_abs_mean": round(g_norm, 5),
                    "z_np_cond": ev_znp,
                }
                history.append(rec)
                if loss_ema < best_score:
                    best_score = loss_ema
                    _save("best", ema_model, step, rec)
                _save("last", ema_model, step, rec)
                print(
                    f"[Stage 2 EVAL step {step}] loss_ema={loss_ema:.4f} gate={g_norm:.4f} "
                    f"z_np_mixed={ev_znp['med_seq_nll_mixed']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_mixed'] - base_znp['med_seq_nll_mixed']:+.2f}) "
                    f"z_np_no_an={ev_znp['med_seq_nll_no_analog']:.2f} "
                    f"(delta={ev_znp['med_seq_nll_no_analog'] - base_znp['med_seq_nll_no_analog']:+.2f})",
                    flush=True,
                )

    summary = {
        "stage": "specgen_v1_stage2",
        "steps": args.steps,
        "eps": args.eps,
        "analog_drop_prob": args.analog_drop_prob,
        "ce_drop_p": args.ce_drop_p,
        "single_scan_p": args.single_scan_p,
        "synth_focus_share": args.synth_focus_share,
        "base_z_np_cond": base_znp,
        "final": history[-1],
        "history": history,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "stage2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
