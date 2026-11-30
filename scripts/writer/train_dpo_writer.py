"""Truth-anchored on-policy DPO + NLL fine-tuning of `analog_v5_24k` (`C3-Writer-DPO`).

Freezes the spectral encoder, analog-context encoder, and FormulaHead; caches all encoded query
memories and reference `analog_v5_24k` log-probabilities once on GPU; fine-tunes the decoder with
`dpo_nll_loss` (`L_dpo + sft_weight * L_nll + pos_weight * L_pos`) and saves `best.pt` in exact
`analog_v5_24k` checkpoint format for zero-shot evaluation via `bench_constrained_decode.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned import writer  # noqa: E402
from casmi.aligned.preference import CONTEXT_FIELDS, CanonicalReader, QueryEncoder  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.writer.dpo import (  # noqa: E402
    DECODER_DPO_PREFIXES,
    compute_grammar_valid_masks,
    dpo_nll_loss,
    grammar_smoothed_nll_loss,
)

DEFAULT_RUN = DATA_ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k"


def _pack_batches(
    owner: np.ndarray,
    fit_dev: np.ndarray,
    max_queries: int,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group intact queries into fixed-shape minibatches separated by `fit_dev`."""
    n_q = len(fit_dev)
    sizes = np.bincount(owner.astype(np.int64), minlength=n_q)
    if sizes.max() > max_candidates:
        raise ValueError(f"max_candidates={max_candidates} < largest query size {sizes.max()}")
    starts = np.r_[0, sizes.cumsum()]
    order = np.lexsort((np.arange(n_q), -sizes, fit_dev))

    batches: list[list[int]] = []
    cur: list[int] = []
    used = 0
    for q in order:
        qi = int(q)
        sz = int(sizes[qi])
        if sz < 2:
            continue
        if cur and (len(cur) == max_queries or used + sz > max_candidates or fit_dev[cur[0]] != fit_dev[qi]):
            batches.append(cur)
            cur, used = [], 0
        cur.append(qi)
        used += sz
    if cur:
        batches.append(cur)

    n_b = len(batches)
    b_queries = np.empty((n_b, max_queries), dtype=np.int64)
    b_rows = np.empty((n_b, max_candidates), dtype=np.int64)
    b_owners = np.zeros((n_b, max_candidates), dtype=np.int64)
    b_valid = np.zeros((n_b, max_candidates), dtype=bool)
    b_dev = np.zeros(n_b, dtype=bool)

    for i, qs in enumerate(batches):
        b_queries[i].fill(qs[0])
        b_queries[i, : len(qs)] = qs
        b_rows[i].fill(starts[qs[0]])
        b_dev[i] = bool(fit_dev[qs[0]])
        off = 0
        for local_i, q in enumerate(qs):
            a, b = int(starts[q]), int(starts[q + 1])
            n = b - a
            b_rows[i, off : off + n] = np.arange(a, b)
            b_owners[i, off : off + n] = local_i
            b_valid[i, off : off + n] = True
            off += n
    return b_queries, b_rows, b_owners, b_valid, b_dev


@torch.no_grad()
def _cache_encoded_queries(
    model: writer.Writer,
    formula_t: torch.Tensor,
    evidence_np: dict[str, np.ndarray],
    device: torch.device,
    block: int = 32,
) -> tuple[torch.Tensor, ...]:
    encoder = QueryEncoder(model)
    stored: tuple[torch.Tensor, ...] | None = None
    n_q = formula_t.shape[0]
    for a in range(0, n_q, block):
        z = min(a + block, n_q)
        inp = {k: torch.from_numpy(v[a:z]).to(device) for k, v in evidence_np.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            part = encoder(formula_t[a:z], inp)
        if stored is None:
            stored = tuple(t.new_empty((n_q, *t.shape[1:])) for t in part)
        for dst, src in zip(stored, part, strict=True):
            dst[a:z].copy_(src)
    assert stored is not None
    return stored


@torch.no_grad()
def _eval_batches(
    reader: CanonicalReader,
    batch_indices: np.ndarray,
    b_queries: torch.Tensor,
    b_rows: torch.Tensor,
    b_owners: torch.Tensor,
    b_valid: torch.Tensor,
    tokens_t: torch.Tensor,
    formula_t: torch.Tensor,
    is_truth_t: torch.Tensor,
    cached_mem: tuple[torch.Tensor, ...],
    ref_scores_t: torch.Tensor,
    batch_queries: int,
    beta: float,
    sft_weight: float,
    pos_weight: float,
) -> dict[str, float]:
    sums: dict[str, float] = {
        "loss": 0.0,
        "l_dpo": 0.0,
        "l_nll": 0.0,
        "l_pos": 0.0,
        "margin_gain": 0.0,
        "w_drift": 0.0,
        "l_drift": 0.0,
        "raw_gap": 0.0,
        "ref_gap": 0.0,
    }
    top1_cur = 0
    top1_ref = 0
    n_q_eval = 0

    for bi in batch_indices.tolist():
        q = b_queries[bi]
        rows = b_rows[bi]
        own = b_owners[bi]
        val = b_valid[bi]
        ev = tuple(m[q] for m in cached_mem)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            terms = reader(tokens_t[rows], own, formula_t[q], ev)
        sc, cnt = terms[:, 0], terms[:, 1]
        loss, met = dpo_nll_loss(
            sc, ref_scores_t[rows], cnt, is_truth_t[rows], own, val, batch_queries,
            beta=beta, sft_weight=sft_weight, pos_weight=pos_weight,
        )
        sums["loss"] += float(loss.item())
        for k, v in met.items():
            sums[k] += float(v.item())

        # Truth top-1 vs hard negatives on dev
        sc_np = sc.float().cpu().numpy()
        ref_np = ref_scores_t[rows].float().cpu().numpy()
        own_np = own.cpu().numpy()
        val_np = val.cpu().numpy()
        tr_np = is_truth_t[rows].cpu().numpy()
        for local_q in np.unique(own_np[val_np]):
            m = val_np & (own_np == local_q)
            if not (m & tr_np).any() or not (m & ~tr_np).any():
                continue
            n_q_eval += 1
            if sc_np[m & tr_np][0] > sc_np[m & ~tr_np].max():
                top1_cur += 1
            if ref_np[m & tr_np][0] > ref_np[m & ~tr_np].max():
                top1_ref += 1

    nb = max(len(batch_indices), 1)
    out = {k: round(v / nb, 5) for k, v in sums.items()}
    out["dev_top1"] = round(top1_cur / max(n_q_eval, 1), 4)
    out["dev_ref_top1"] = round(top1_ref / max(n_q_eval, 1), 4)
    out["dev_n_q"] = int(n_q_eval)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--batch-queries", type=int, default=16)
    ap.add_argument("--batch-candidates", type=int, default=112)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--sft-weight", type=float, default=0.5)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--hard-only", action="store_true", help="keep only queries where ref_logq(truth) < max(decoy)")
    ap.add_argument("--label-smooth", type=float, default=0.0, help="label smoothing epsilon on truth NLL anchor")
    ap.add_argument(
        "--grammar-smooth",
        action="store_true",
        help="restrict label smoothing mass strictly to FormulaConstrainedGrammar valid tokens M_valid(t)",
    )
    ap.add_argument(
        "--ref-smooth-temp",
        type=float,
        default=0.0,
        help="if > 0 with --grammar-smooth, distribute eps along tempered ref logits softmax(ref/T) masked to M_valid(t)",
    )
    ap.add_argument(
        "--analog-drop-prob",
        type=float,
        default=0.0,
        help="per-query probability of dropping analog context mask during DPO training",
    )
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    base = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    cfg = writer.config_of(base["config"])
    vocab = writer.Vocab(tuple(base["vocab"]))
    base_header = {k: base[k] for k in ("config", "vocab", "holdout", "seed", "cursor") if k in base}

    with np.load(args.cohort, allow_pickle=False) as data:
        formula_np = data["formula"]
        fit_dev_np = data["fit_dev"]
        tokens_np = data["tokens"]
        owner_np = data["owner"]
        is_truth_np = data["is_truth"]
        ev_keys = list(writer.evidence_fields(cfg)) + list(CONTEXT_FIELDS)
        evidence_np = {k: data[k] for k in ev_keys}

    b_q_np, b_r_np, b_o_np, b_v_np, b_dev_np = _pack_batches(
        owner_np, fit_dev_np, args.batch_queries, args.batch_candidates
    )
    train_batches = np.flatnonzero(~b_dev_np)
    dev_batches = np.flatnonzero(b_dev_np)
    print(
        f"[DPO] queries={len(formula_np)} cands={len(tokens_np)} "
        f"train_batches={len(train_batches)} dev_batches={len(dev_batches)}",
        flush=True,
    )

    with usage.Scope() as scope:
        model = writer.Writer(cfg, vocab).to(device).eval()
        model.load_state_dict(base["model"], strict=True)
        del base

        # Freeze encoder, context encoder, FormulaHead; tune decoder + cross-attention + output head
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith(DECODER_DPO_PREFIXES))
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[DPO] trainable={n_trainable:,d} / {n_total:,d} params", flush=True)

        formula_t = torch.from_numpy(formula_np).to(device)
        tokens_t = torch.from_numpy(tokens_np).to(device)
        is_truth_t = torch.from_numpy(is_truth_np).to(device)
        b_queries = torch.from_numpy(b_q_np).to(device)
        b_rows = torch.from_numpy(b_r_np).to(device)
        b_owners = torch.from_numpy(b_o_np).to(device)
        b_valid = torch.from_numpy(b_v_np).to(device)

        t_cache = time.monotonic()
        cached_mem = _cache_encoded_queries(model, formula_t, evidence_np, device, block=32)
        del evidence_np
        reader = CanonicalReader(model, encoded=True)

        # Compute frozen reference log-probabilities once
        ref_scores_t = torch.empty(len(tokens_np), dtype=torch.float32, device=device)
        with torch.no_grad():
            for bi in range(len(b_q_np)):
                q = b_queries[bi]
                rows = b_rows[bi]
                own = b_owners[bi]
                val = b_valid[bi]
                ev = tuple(m[q] for m in cached_mem)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    terms = reader(tokens_t[rows], own, formula_t[q], ev)
                n_real = int(val.sum().item())
                ref_scores_t[rows[:n_real]] = terms[:n_real, 0].float()
        cache_s = round(time.monotonic() - t_cache, 2)

        if args.hard_only:
            # Filter to queries where reference analog_v5_24k is beaten by a decoy (ref_gap < 0)
            ref_np = ref_scores_t.cpu().numpy()
            hard_q_mask = np.zeros(len(formula_np), dtype=bool)
            for qi in range(len(formula_np)):
                m = owner_np == qi
                t_m = m & is_truth_np
                d_m = m & (~is_truth_np)
                if t_m.any() and d_m.any() and ref_np[t_m][0] < ref_np[d_m].max():
                    hard_q_mask[qi] = True
            keep_cand = hard_q_mask[owner_np]
            old_to_new = np.full(len(formula_np), -1, dtype=np.int64)
            kept_qs = np.flatnonzero(hard_q_mask)
            old_to_new[kept_qs] = np.arange(len(kept_qs), dtype=np.int64)
            owner_np = old_to_new[owner_np[keep_cand]]
            fit_dev_np = fit_dev_np[kept_qs]
            formula_t = formula_t[kept_qs]
            cached_mem = tuple(m[kept_qs] for m in cached_mem)
            tokens_t = tokens_t[keep_cand]
            is_truth_t = is_truth_t[keep_cand]
            ref_scores_t = ref_scores_t[keep_cand]
            b_q_np, b_r_np, b_o_np, b_v_np, b_dev_np = _pack_batches(
                owner_np, fit_dev_np, args.batch_queries, args.batch_candidates
            )
            train_batches = np.flatnonzero(~b_dev_np)
            dev_batches = np.flatnonzero(b_dev_np)
            b_queries = torch.from_numpy(b_q_np).to(device)
            b_rows = torch.from_numpy(b_r_np).to(device)
            b_owners = torch.from_numpy(b_o_np).to(device)
            b_valid = torch.from_numpy(b_v_np).to(device)
            print(
                f"[HARD-ONLY] kept {len(kept_qs)}/{len(hard_q_mask)} hard queries "
                f"(train_b={len(train_batches)}, dev_b={len(dev_batches)})",
                flush=True,
            )

        # Step 0 baseline dev evaluation
        dev0 = _eval_batches(
            reader, dev_batches, b_queries, b_rows, b_owners, b_valid,
            tokens_t, formula_t, is_truth_t, cached_mem, ref_scores_t,
            args.batch_queries, args.beta, args.sft_weight, args.pos_weight,
        )
        print(f"[STEP 0 DEV] {dev0} (cache_s={cache_s}s)", flush=True)

        # Precompute exact no-analog reference scores if analog dropout is enabled
        ref_scores_no_ctx_t: torch.Tensor | None = None
        if args.analog_drop_prob > 0.0 and len(cached_mem) > 2:
            ref_scores_no_ctx_t = torch.empty_like(ref_scores_t)
            with torch.no_grad():
                for bi in range(len(b_q_np)):
                    q = b_queries[bi]
                    rows = b_rows[bi]
                    own = b_owners[bi]
                    val = b_valid[bi]
                    ev_nc = (cached_mem[0][q], cached_mem[1][q], cached_mem[2][q], torch.zeros_like(cached_mem[3][q]))
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        terms_nc = reader(tokens_t[rows], own, formula_t[q], ev_nc)
                    n_real = int(val.sum().item())
                    ref_scores_no_ctx_t[rows[:n_real]] = terms_nc[:n_real, 0].float()
            print(f"[ANALOG-DROP] cached no-ctx ref scores (drop_prob={args.analog_drop_prob})", flush=True)

        # Precompute FormulaConstrainedGrammar valid-token masks (and optional ref logits) for all truth rows once
        truth_valid_masks: torch.Tensor | None = None
        truth_ref_logits: torch.Tensor | None = None
        row_to_truth_idx: torch.Tensor | None = None
        if args.grammar_smooth and args.label_smooth > 0.0:
            t_gm = time.monotonic()
            truth_rows_idx = torch.nonzero(is_truth_t, as_tuple=False).squeeze(-1)
            owner_t = torch.from_numpy(owner_np).to(device=device, dtype=torch.long)
            truth_q_idx = owner_t[truth_rows_idx]
            truth_valid_masks = compute_grammar_valid_masks(
                tokens_t[truth_rows_idx], formula_t[truth_q_idx], vocab
            )
            row_to_truth_idx = torch.full((tokens_t.shape[0],), -1, dtype=torch.long, device=device)
            row_to_truth_idx[truth_rows_idx] = torch.arange(len(truth_rows_idx), device=device, dtype=torch.long)
            mean_k = float(
                truth_valid_masks.sum(dim=-1)[tokens_t[truth_rows_idx, 1:] != vocab.pad].float().mean().item()
            )
            if args.ref_smooth_temp > 0.0:
                n_tr = len(truth_rows_idx)
                truth_ref_logits = torch.empty(
                    (n_tr, tokens_t.shape[1] - 1, len(vocab.tokens)), dtype=torch.bfloat16, device=device
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    for a in range(0, n_tr, 64):
                        z = min(a + 64, n_tr)
                        r_sub = truth_rows_idx[a:z]
                        q_sub = truth_q_idx[a:z]
                        inp_sub = tokens_t[r_sub, :-1].long()
                        rem_sub = model.heavy(formula_t[q_sub])[:, None] - model.token_atoms[inp_sub].cumsum(1)
                        ev_sub = tuple(m[q_sub] for m in cached_mem)
                        ctx_m, ctx_mk = (ev_sub[2], ev_sub[3]) if len(ev_sub) > 2 else (None, None)
                        loc_own = torch.arange(z - a, device=device, dtype=torch.long)
                        lg = model.decode(inp_sub, rem_sub, ev_sub[0], ev_sub[1], ctx_m, ctx_mk, None, loc_own)
                        truth_ref_logits[a:z] = lg.to(torch.bfloat16)
            print(
                f"[GRAMMAR-MASK] precomputed {tuple(truth_valid_masks.shape)} in "
                f"{time.monotonic() - t_gm:.2f}s (mean |M_valid|={mean_k:.2f} / {len(vocab.tokens)}, "
                f"ref_temp={args.ref_smooth_temp})",
                flush=True,
            )

        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, fused=True)
        history = [{"step": 0, "dev": dev0}]
        best_score = -1e9
        best_step = 0
        best_dev = dev0

        def _lr_at(step_i: int) -> float:
            if step_i < args.warmup:
                return args.lr * float(step_i + 1) / max(args.warmup, 1)
            prog = float(step_i - args.warmup) / max(args.steps - args.warmup, 1)
            return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        rng = np.random.default_rng(args.seed)
        order = rng.permutation(train_batches)
        pos = 0
        t_train = time.monotonic()

        tr_acc = {"loss": 0.0, "l_dpo": 0.0, "l_nll": 0.0, "l_pos": 0.0, "margin_gain": 0.0, "w_drift": 0.0, "l_drift": 0.0}
        tr_n = 0

        for step in range(1, args.steps + 1):
            if pos >= len(order):
                order = rng.permutation(train_batches)
                pos = 0
            bi = int(order[pos])
            pos += 1

            lr_cur = _lr_at(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            q = b_queries[bi]
            rows = b_rows[bi]
            own = b_owners[bi]
            val = b_valid[bi]
            ev = tuple(m[q] for m in cached_mem)
            ref_batch = ref_scores_t[rows]
            if ref_scores_no_ctx_t is not None and args.analog_drop_prob > 0.0:
                drop_q = torch.from_numpy(rng.random(len(q)) < args.analog_drop_prob).to(device)
                if bool(drop_q.any()):
                    ev = (ev[0], ev[1], ev[2], ev[3].masked_fill(drop_q[:, None], False))
                    drop_row = drop_q[own]
                    ref_batch = torch.where(drop_row, ref_scores_no_ctx_t[rows], ref_batch)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                if args.label_smooth > 0.0:
                    toks_l = tokens_t[rows].long()
                    inputs, targets = toks_l[:, :-1], toks_l[:, 1:]
                    remaining = model.heavy(formula_t[q])[own][:, None] - model.token_atoms[inputs].cumsum(1)
                    mem_b, mask_b = ev[0], ev[1]
                    ctx_m, ctx_mk = (ev[2], ev[3]) if len(ev) > 2 else (None, None)
                    logits = model.decode(inputs, remaining, mem_b[own], mask_b[own], ctx_m, ctx_mk, None, own)
                    tsums = writer.teacher_sums(logits, targets, model.config.pad).float()
                    terms = torch.stack((-tsums[:, 0], tsums[:, 1]), dim=1)
                else:
                    logits = None
                    terms = reader(tokens_t[rows], own, formula_t[q], ev)
            loss, met = dpo_nll_loss(
                terms[:, 0], ref_batch, terms[:, 1], is_truth_t[rows], own, val,
                args.batch_queries, beta=args.beta,
                sft_weight=0.0 if args.label_smooth > 0.0 else args.sft_weight,
                pos_weight=args.pos_weight,
            )
            if args.label_smooth > 0.0 and args.sft_weight > 0.0:
                w_m = val & is_truth_t[rows]
                if w_m.any():
                    if truth_valid_masks is not None and row_to_truth_idx is not None:
                        t_idx = row_to_truth_idx[rows[w_m]]
                        ref_lg = truth_ref_logits[t_idx] if truth_ref_logits is not None else None
                        ls_nll = grammar_smoothed_nll_loss(
                            logits[w_m],
                            targets[w_m],
                            truth_valid_masks[t_idx],
                            model.config.pad,
                            args.label_smooth,
                            ref_logits=ref_lg,
                            ref_temp=args.ref_smooth_temp if args.ref_smooth_temp > 0.0 else 1.5,
                        )
                    else:
                        ls_nll = torch.nn.functional.cross_entropy(
                            logits[w_m].float().reshape(-1, logits.shape[-1]),
                            targets[w_m].reshape(-1),
                            ignore_index=model.config.pad,
                            label_smoothing=args.label_smooth,
                        )
                    loss = loss + args.sft_weight * ls_nll
                    met["l_nll"] = ls_nll.detach()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()

            tr_acc["loss"] += float(loss.item())
            for k in ("l_dpo", "l_nll", "l_pos", "margin_gain", "w_drift", "l_drift"):
                tr_acc[k] += float(met[k].item())
            tr_n += 1

            if step % args.eval_every == 0 or step == args.steps:
                tr_avg = {k: round(v / max(tr_n, 1), 5) for k, v in tr_acc.items()}
                tr_acc = {k: 0.0 for k in tr_acc}
                tr_n = 0
                dev_m = _eval_batches(
                    reader, dev_batches, b_queries, b_rows, b_owners, b_valid,
                    tokens_t, formula_t, is_truth_t, cached_mem, ref_scores_t,
                    args.batch_queries, args.beta, args.sft_weight, args.pos_weight,
                )
                print(f"[STEP {step} lr={lr_cur:.2e}] train={tr_avg} | dev={dev_m}", flush=True)
                history.append({"step": step, "lr": lr_cur, "train": tr_avg, "dev": dev_m})
                # Select best by dev margin_gain - 2*l_pos (requires truth not to degrade!)
                sel_score = dev_m["margin_gain"] - 2.0 * dev_m["l_pos"]
                if np.isfinite(dev_m["loss"]) and sel_score > best_score:
                    best_score = sel_score
                    best_step = step
                    best_dev = dev_m
                    torch.save(
                        base_header | {"model": model.state_dict(), "step": step, "dev": dev_m},
                        args.out / "best.pt",
                    )

        train_s = round(time.monotonic() - t_train, 2)
        torch.save(
            base_header | {"model": model.state_dict(), "step": args.steps, "dev": history[-1]["dev"]},
            args.out / "last.pt",
        )

    summary = {
        "run": str(args.run),
        "cohort": str(args.cohort),
        "steps": args.steps,
        "lr": args.lr,
        "beta": args.beta,
        "sft_weight": args.sft_weight,
        "pos_weight": args.pos_weight,
        "label_smooth": args.label_smooth,
        "grammar_smooth": bool(args.grammar_smooth),
        "ref_smooth_temp": args.ref_smooth_temp,
        "analog_drop_prob": args.analog_drop_prob,
        "hard_only": bool(args.hard_only),
        "trainable_params": n_trainable,
        "total_params": n_total,
        "cache_s": cache_s,
        "train_s": train_s,
        "best_step": best_step,
        "dev0": dev0,
        "best_dev": best_dev,
        "history": history,
        "seconds": round(time.monotonic() - t0, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "scope": scope.report(),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
