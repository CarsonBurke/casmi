"""Stage 1: Formula-Conditioned Open-NP Structure Prior Pretraining for `SpecGen v1` (Zero DPO).

Pretrains `SpecGenWriter`'s formula-conditioned decoder on all V4-clean open-NP structures
(`np_share=0.90` from Stage 0 Open-NP corpus + `0.10` measured-train `wpack2_p128_guarded`)
using pure `grammar_smoothed_nll_loss(eps=0.005)` (ZERO DPO, ZERO uniform label smoothing).

Preserves `Writer.encode`, `ctx_encoder`, `ctx_attn`, and `formula_head` frozen during Stage 1
so spectral/analog representations stay intact for Stage 2.

Selects `best.pt` strictly on an internal V4-clean Open-NP dev split (zero test-set selection)
and logs `z_np` formula-prior truth NLL as Kill-gate 1 diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import NOVEL_Z  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.dpo import compute_grammar_valid_masks, grammar_smoothed_nll_loss  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_V5,
    DEFAULT_WPACK,
    OpenNPCorpus,
    SpecGenWriter,
)

DECODER_STAGE1_PREFIXES = (
    "token.",
    "position.",
    "remaining.",
    "decoder.",
    "decoder_norm.",
    "output.",
)

# Length buckets: (length, batch_size, prob)
STAGE1_BUCKETS: tuple[tuple[int, int, float], ...] = (
    (56, 384, 0.35),
    (88, 256, 0.40),
    (162, 128, 0.25),
)


def _sample_wpack_train(
    pack: WriterPack,
    train_buckets: dict[int, np.ndarray],
    bucket_len: int,
    count: int,
    rng: np.random.Generator,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    pool = train_buckets[bucket_len]
    mids = pool[rng.integers(0, len(pool), size=count)]
    toks = np.full((count, bucket_len), pad_id, dtype=np.uint8)
    for i, m in enumerate(mids.tolist()):
        sp_idx = int(pack.m_sp[m])
        a, b = int(pack.sp_off[sp_idx]), int(pack.sp_off[sp_idx + 1])
        n = min(b - a, bucket_len)
        toks[i, :n] = pack.sp_tok[a : a + n]
    forms = np.asarray(pack.m_formula[mids], dtype=np.int16)
    return toks, forms


@torch.no_grad()
def _eval_prior_nll(
    model: SpecGenWriter,
    tokens_np: np.ndarray,
    formula_np: np.ndarray,
    device: torch.device,
    pad_id: int,
    batch_size: int = 128,
) -> dict[str, float]:
    model.eval()
    n = len(tokens_np)
    seq_nll = []
    tok_nll_sum = 0.0
    tok_cnt = 0.0
    for a in range(0, n, batch_size):
        z = min(a + batch_size, n)
        tok = torch.from_numpy(tokens_np[a:z]).to(device=device, dtype=torch.long)
        frm = torch.from_numpy(formula_np[a:z]).to(device=device, dtype=torch.int16)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = model.prior_logits(tok[:, :-1], frm)
        targets = tok[:, 1:]
        loss_el = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).view_as(targets)
        valid = targets != pad_id
        s = loss_el.sum(dim=1)
        seq_nll.append(s.cpu().numpy())
        tok_nll_sum += float(s.sum().item())
        tok_cnt += float(valid.sum().item())
    all_seq = np.concatenate(seq_nll)
    return {
        "n": int(n),
        "tok_nll": round(tok_nll_sum / max(tok_cnt, 1.0), 5),
        "mean_seq_nll": round(float(all_seq.mean()), 4),
        "med_seq_nll": round(float(np.median(all_seq)), 4),
    }


def _load_znp_truth(pack: WriterPack, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    novel_z = DATA_ROOT / "data/aligned/holdouts/novel_z.parquet"
    hq = holdout_queries(pack, novel_z).filter(pl.col("pool") == "z_np").sort("qid")
    mols = hq["mol"].to_numpy()
    toks = np.full((len(mols), max_len), pack.vocab.pad, dtype=np.uint8)
    for i, m in enumerate(mols.tolist()):
        sp_idx = int(pack.m_sp[m])
        a, b = int(pack.sp_off[sp_idx]), int(pack.sp_off[sp_idx + 1])
        n = min(b - a, max_len)
        toks[i, :n] = pack.sp_tok[a : a + n]
    forms = np.asarray(pack.m_formula[mols], dtype=np.int16)
    return toks, forms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-run", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_V5)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--np-share", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack = WriterPack(args.pack)
    corpus = OpenNPCorpus(args.corpus)
    model, init_state = SpecGenWriter.from_checkpoint(args.init_run / "best.pt", device=device)
    vocab = pack.vocab
    pad_id = vocab.pad

    # Freeze everything outside the Stage 1 decoder prior path
    trainable = []
    for name, p in model.named_parameters():
        if name.startswith(DECODER_STAGE1_PREFIXES):
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
    n_train_params = sum(p.numel() for p in trainable)
    print(
        f"[Stage 1] Loaded {args.init_run / 'best.pt'} | corpus={corpus.n:,} "
        f"| trainable_params={n_train_params:,} | eps={args.eps} | np_share={args.np_share}",
        flush=True,
    )

    # Split 2,000 Open-NP rows as internal V4-clean dev set (stratified across buckets)
    rng = np.random.default_rng(args.seed)
    dev_toks_list, dev_forms_list = [], []
    train_corpus_buckets: dict[int, np.ndarray] = {}
    for b_len, _, _ in STAGE1_BUCKETS:
        pool = corpus.buckets[b_len].copy()
        rng.shuffle(pool)
        n_dev_b = min(700, max(100, len(pool) // 50))
        dev_idx = pool[:n_dev_b]
        train_corpus_buckets[b_len] = pool[n_dev_b:]
        dt = np.full((len(dev_idx), model.config.max_len), pad_id, dtype=np.uint8)
        for i, r in enumerate(dev_idx.tolist()):
            a, b = int(corpus.off[r]), int(corpus.off[r + 1])
            n = min(b - a, model.config.max_len)
            dt[i, :n] = corpus.tok[a : a + n]
        dev_toks_list.append(dt)
        dev_forms_list.append(np.asarray(corpus.formula[dev_idx], dtype=np.int16))
    dev_toks = np.concatenate(dev_toks_list, axis=0)
    dev_forms = np.concatenate(dev_forms_list, axis=0)

    # Index measured-train wpack2 molecules by canonical length bucket
    mols_df = pl.read_parquet(pack.path / "molecules.parquet", columns=["train", "canonical"])
    tr_mask = mols_df["train"].to_numpy() & mols_df["canonical"].to_numpy()
    tr_mids = np.flatnonzero(tr_mask)
    tr_sp = pack.m_sp[tr_mids]
    tr_lens = pack.sp_off[tr_sp + 1] - pack.sp_off[tr_sp]
    wpack_train_buckets = {
        56: tr_mids[tr_lens <= 56],
        88: tr_mids[(tr_lens > 56) & (tr_lens <= 88)],
        162: tr_mids[(tr_lens > 88) & (tr_lens <= 162)],
    }

    znp_toks, znp_forms = _load_znp_truth(pack, model.config.max_len)

    # Baseline step-0 evaluation
    base_dev = _eval_prior_nll(model, dev_toks, dev_forms, device, pad_id)
    base_znp = _eval_prior_nll(model, znp_toks, znp_forms, device, pad_id)
    print(f"[Stage 1 step 0] open_np_dev={base_dev} | z_np_prior={base_znp}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * float(step + 1) / max(args.warmup, 1)
        prog = float(step - args.warmup) / max(args.steps - args.warmup, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    bucket_probs = np.array([b[2] for b in STAGE1_BUCKETS], dtype=np.float64)
    bucket_probs /= bucket_probs.sum()

    best_dev_nll = base_dev["tok_nll"]
    history = [{"step": 0, "open_np_dev": base_dev, "z_np_prior": base_znp}]

    def _save(tag: str, step: int, metrics: dict) -> None:
        payload = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": init_state["config"],
            "vocab": init_state["vocab"],
            "d_specuni": model.d_specuni,
            "step": step,
            "stage": "specgen_v1_stage1",
            "metrics": metrics,
        }
        torch.save(payload, args.out / f"{tag}.pt")

    _save("best", 0, {"open_np_dev": base_dev, "z_np_prior": base_znp})

    with usage.Scope() as scope:
        loss_ema = 0.0
        for step in range(1, args.steps + 1):
            lr = lr_at(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr

            bi = int(rng.choice(len(STAGE1_BUCKETS), p=bucket_probs))
            b_len, b_sz, _ = STAGE1_BUCKETS[bi]
            n_np = int(round(b_sz * args.np_share))
            n_wp = b_sz - n_np

            # Sample Open-NP rows
            pool = train_corpus_buckets[b_len]
            idx = pool[rng.integers(0, len(pool), size=n_np)]
            toks_np = np.full((n_np, b_len), pad_id, dtype=np.uint8)
            for i, r in enumerate(idx.tolist()):
                a, b = int(corpus.off[r]), int(corpus.off[r + 1])
                n = min(b - a, b_len)
                toks_np[i, :n] = corpus.tok[a : a + n]
            forms_np = np.asarray(corpus.formula[idx], dtype=np.int16)

            if n_wp > 0:
                toks_wp, forms_wp = _sample_wpack_train(pack, wpack_train_buckets, b_len, n_wp, rng, pad_id)
                toks_b = np.concatenate([toks_np, toks_wp], axis=0)
                forms_b = np.concatenate([forms_np, forms_wp], axis=0)
            else:
                toks_b, forms_b = toks_np, forms_np

            tok_t = torch.from_numpy(toks_b).to(device=device, dtype=torch.long, non_blocking=True)
            frm_t = torch.from_numpy(forms_b).to(device=device, dtype=torch.int16, non_blocking=True)

            valid_mask = compute_grammar_valid_masks(tok_t, frm_t, vocab)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits = model.prior_logits(tok_t[:, :-1], frm_t)
                loss = grammar_smoothed_nll_loss(logits, tok_t[:, 1:], valid_mask, pad_id, eps=args.eps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

            lv = float(loss.item())
            loss_ema = lv if step == 1 else 0.95 * loss_ema + 0.05 * lv

            if step % 100 == 0 or step == 1:
                print(
                    f"[Stage 1 step {step}/{args.steps}] loss={lv:.4f} ema={loss_ema:.4f} "
                    f"lr={lr:.2e} b_len={b_len} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev_dev = _eval_prior_nll(model, dev_toks, dev_forms, device, pad_id)
                ev_znp = _eval_prior_nll(model, znp_toks, znp_forms, device, pad_id)
                rec = {"step": step, "open_np_dev": ev_dev, "z_np_prior": ev_znp, "loss_ema": round(loss_ema, 5)}
                history.append(rec)
                improved = ev_dev["tok_nll"] < best_dev_nll
                if improved:
                    best_dev_nll = ev_dev["tok_nll"]
                    _save("best", step, rec)
                print(
                    f"[Stage 1 EVAL step {step}] open_np_dev={ev_dev['tok_nll']:.5f} "
                    f"(med={ev_dev['med_seq_nll']:.2f}) | z_np_prior={ev_znp['tok_nll']:.5f} "
                    f"(med={ev_znp['med_seq_nll']:.2f}, delta_med={ev_znp['med_seq_nll'] - base_znp['med_seq_nll']:+.2f}) "
                    f"{'*BEST*' if improved else ''}",
                    flush=True,
                )

        _save("last", args.steps, history[-1])

    summary = {
        "stage": "specgen_v1_stage1",
        "steps": args.steps,
        "eps": args.eps,
        "np_share": args.np_share,
        "base_open_np_dev": base_dev,
        "base_z_np_prior": base_znp,
        "best_dev_tok_nll": best_dev_nll,
        "final": history[-1],
        "history": history,
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "stage1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
