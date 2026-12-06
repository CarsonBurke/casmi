"""Train & Evaluate SpecDelta v2-FullCorpus (`SpecDeltaNetV2`: 4L Cross-Analog + 2L Sibling-Contrast).

- Streams prepacked FP16 memmaps (`~250k-302k` owners x `K=10` x `M=8` x `F=44`) directly to GPU VRAM
  (keeping host anon RSS `< 3 GB` while saturating RTX 5090 at `>= 450 W` via BF16 + `torch.compile`).
- Selects checkpoint strictly by formula-disjoint validation MRR (zero peek at H1/NP500/W1).
- Evaluates variable-`K` `(bag_id, formula)` sibling-contrast slates in FP16 across H1-k128, NP500-k128,
  W1 Strict (`2,736q`), BOTH closed-Kuhn `k64 & k128` SwapGuard (`n_panel_total=975`) AND registered
  `table_perm/queries.parquet` `k64 & k128` SwapGuard (`n_panel_total=975`).
- Promotes immutable generation symlink (`promote_verified_artifacts`) ONLY if closed-Kuhn `k64 & k128`
  strict SwapGuard PASS, exporting `sg_perm.parquet` from exact `500/500`-qid registered `table_perm`
  for 100% donor alignment with `Clean Slim-Stack Issuer v2.1`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import usage  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.specdelta import (  # noqa: E402
    N_PAIR_FEATURES_V2,
    expected_rr25_canonical,
    issuer_swapguard_metrics,
    promote_verified_artifacts,
    swapguard_metrics,
)
from casmi.specworld.specdelta_model import (  # noqa: E402
    SpecDeltaNetV2,
    SpecDeltaV2Config,
    specdelta_loss,
)
from scripts.specworld.specdelta_phase1_diag import (  # noqa: E402
    FWD6_DIR,
    within_formula_auc,
)
from scripts.specworld.train_eval_specdelta_v1 import eval_vs_fwd6  # noqa: E402

DATA = _DATA_ROOT / "data"


def _stream_memmap_to_device(
    mm_path: Path,
    indices: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 32_768,
) -> torch.Tensor:
    """Copy selected rows of a `.npy` memmap directly to `device` in chunks (minimal host RSS)."""
    mm = np.load(mm_path, mmap_mode="r")
    n = len(indices)
    out = torch.empty((n, *mm.shape[1:]), dtype=torch.from_numpy(np.empty(0, dtype=mm.dtype)).dtype, device=device)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        blk = np.array(mm[indices[i0:i1]], copy=True)
        out[i0:i1].copy_(torch.from_numpy(blk), non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return out


@torch.no_grad()
def _val_mrr_v2(
    model: torch.nn.Module,
    x_r: torch.Tensor,
    v_r: torch.Tensor,
    x_p: torch.Tensor,
    v_p: torch.Tensor,
    c_val: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    n = x_r.shape[0]
    rr_f, rr_s, z_pf, z_ps = [], [], [], []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        cv = c_val[i0:i1]
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            sf, ss = model(x_r[i0:i1].float(), v_r[i0:i1], cv)
            pf, ps = model(x_p[i0:i1].float(), v_p[i0:i1], cv)
        sf, ss, pf, ps = sf.float(), ss.float(), pf.float(), ps.float()
        for s_mat, acc in ((sf, rr_f), (ss, rr_s)):
            s_m = s_mat.masked_fill(~cv, -1e9)
            t_sc = s_m[:, :1]
            gt = (s_m > t_sc).sum(dim=-1).float()
            eq = (s_m == t_sc).sum(dim=-1).float().clamp(min=1.0)
            avg_rank = gt + 0.5 * (eq + 1.0)
            acc.append((1.0 / avg_rank).cpu().numpy())
        for p_mat, acc in ((pf, z_pf), (ps, z_ps)):
            vf = cv.float()
            cnt = vf.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mu = (p_mat * vf).sum(dim=-1, keepdim=True) / cnt
            sd = torch.sqrt(((p_mat - mu) ** 2 * vf).sum(dim=-1, keepdim=True) / cnt + 1e-4)
            acc.append(((p_mat[:, 0] - mu[:, 0]) / sd[:, 0]).cpu().numpy())
    return {
        "val_mrr_full": round(float(np.concatenate(rr_f).mean()), 5),
        "val_mrr_shift": round(float(np.concatenate(rr_s).mean()), 5),
        "val_perm_z_full": round(float(np.concatenate(z_pf).mean()), 5),
        "val_perm_z_shift": round(float(np.concatenate(z_ps).mean()), 5),
    }


@torch.no_grad()
def score_prepacked_eval_v2(
    model: SpecDeltaNetV2,
    panel_dir: Path,
    device: torch.device,
    *,
    max_batch_cands: int = 8192,
    keep_bag_ik_keys: set[tuple[int, str]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Score prepacked eval panel grouped by `(bag_id, formula)` sibling-contrast slates in FP16.

    When `keep_bag_ik_keys` is provided (e.g. for `k64` SwapGuard), filters rows BEFORE
    grouping into sibling-contrast slates so `SpecDeltaNetV2` scores the actual `k64` slates
    rather than filtering post-attention `k128` logits!
    """
    x_np = np.load(panel_dir / "x.npy", mmap_mode="r")
    v_np = np.load(panel_dir / "valid.npy", mmap_mode="r")
    meta = pl.read_parquet(panel_dir / "meta.parquet")
    n_orig, top_m, n_feat = x_np.shape

    if keep_bag_ik_keys is not None:
        keep_mask = np.array(
            [
                (int(b), str(ik)) in keep_bag_ik_keys
                for b, ik in zip(meta["bag_id"].to_list(), meta["ik14"].to_list(), strict=True)
            ],
            dtype=np.bool_,
        )
        active_orig_idx = np.flatnonzero(keep_mask)
        meta = meta.filter(pl.Series(keep_mask))
    else:
        active_orig_idx = np.arange(n_orig, dtype=np.int64)

    n = len(active_orig_idx)
    # Group LOCAL row indices `0..n-1` by (bag_id, formula) so same-formula isomers attend to each other!
    bids = meta["bag_id"].to_numpy()
    forms = meta["formula"].to_list()
    groups_dict: dict[tuple[int, str], list[int]] = {}
    for row_idx, (b_val, f_val) in enumerate(zip(bids, forms, strict=True)):
        groups_dict.setdefault((int(b_val), str(f_val or "")), []).append(row_idx)

    # Sort slates by K ascending for tight bucketed batching (minimal padding!)
    slates = sorted(groups_dict.values(), key=len)
    out_full = np.empty(n, dtype=np.float32)
    out_shift = np.empty(n, dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    model.eval()

    si = 0
    n_slates = len(slates)
    while si < n_slates:
        batch_slates: list[list[int]] = []
        k_max = 0
        while si < n_slates:
            cand_k = len(slates[si])
            new_k_max = max(k_max, cand_k)
            if batch_slates and (len(batch_slates) + 1) * new_k_max > max_batch_cands:
                break
            batch_slates.append(slates[si])
            k_max = new_k_max
            si += 1

        bsz = len(batch_slates)
        xb_np = np.zeros((bsz, k_max, top_m, n_feat), dtype=np.float16)
        vb_np = np.zeros((bsz, k_max, top_m), dtype=np.bool_)
        cb_np = np.zeros((bsz, k_max), dtype=np.bool_)
        for bi, row_idxs in enumerate(batch_slates):
            kl = len(row_idxs)
            orig_arr = active_orig_idx[np.asarray(row_idxs, dtype=np.int64)]
            xb_np[bi, :kl] = x_np[orig_arr]
            vb_np[bi, :kl] = v_np[orig_arr]
            cb_np[bi, :kl] = True

        xb = torch.from_numpy(xb_np).to(device, dtype=torch.float32, non_blocking=True)
        vb = torch.from_numpy(vb_np).to(device, non_blocking=True)
        cb = torch.from_numpy(cb_np).to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            sf, ss = model(xb, vb, cb)
        sf_np = sf.float().cpu().numpy()
        ss_np = ss.float().cpu().numpy()
        for bi, row_idxs in enumerate(batch_slates):
            kl = len(row_idxs)
            idx_arr = np.asarray(row_idxs, dtype=np.int64)
            out_full[idx_arr] = sf_np[bi, :kl]
            out_shift[idx_arr] = ss_np[bi, :kl]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.monotonic() - t0
    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0

    df = meta.with_columns(
        pl.Series("sdelta_score", out_full),
        pl.Series("sdelta_shift_align", out_shift),
    )
    stats = {
        "n_rows": n,
        "n_slates": n_slates,
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": round(peak_gib, 4),
        "n_nan": int((~np.isfinite(out_full)).sum() + (~np.isfinite(out_shift)).sum()),
    }
    return df, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed-dir", type=Path, default=DATA / "tmp/specdelta_v2_20261205/packed")
    ap.add_argument("--out-dir", type=Path, default=_DATA_ROOT / "runs/specworld/specdelta_v2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--w-shift", type=float, default=0.35)
    ap.add_argument("--w-perm-z", type=float, default=2.5)
    ap.add_argument("--w-perm-var", type=float, default=0.0)
    ap.add_argument("--w-corr", type=float, default=1.0)
    ap.add_argument("--w-perm-floor", type=float, default=0.20)
    ap.add_argument("--perm-std-floor", type=float, default=0.03)
    ap.add_argument("--w-perm-unif", type=float, default=2.0)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-analog-layers", type=int, default=4)
    ap.add_argument("--n-sibling-layers", type=int, default=2)
    ap.add_argument("--ffn-dim", type=int, default=256)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-only-ckpt", type=Path, default=None, help="Skip training and re-evaluate/export an existing checkpoint")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261205)
    np.random.seed(20261205)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t0 = time.monotonic()
    with usage.Scope() as scope:
        if args.eval_only_ckpt is not None:
            ck = torch.load(args.eval_only_ckpt, map_location="cpu", weights_only=False)
            cfg = SpecDeltaV2Config(**ck["config"])
            ema_model = SpecDeltaNetV2(cfg).to(device).eval()
            ema_model.load_state_dict(ck["model"])
            best_val = float(ck.get("best_val_mrr", 0.0))
            n_tr = int(ck.get("n_train", 249_044))
            n_va = int(ck.get("n_val", 12_484))
            cand_ckpt_path = args.eval_only_ckpt.resolve()
            train_wall_s = 0.0
            print(
                f"[SpecDelta v2 Eval-Only] loaded {cand_ckpt_path} (params={ema_model.param_count():,}, best_val_mrr={best_val:.5f})",
                flush=True,
            )
        else:
            tr_dir = args.packed_dir / "train"
            is_val = np.load(tr_dir / "is_val.npy")
            tr_idx = np.flatnonzero(~is_val)
            va_idx = np.flatnonzero(is_val)
            n_va = len(va_idx)

            # Keep large FP16 feature arrays disk-backed (mmap) and copy only each batch (7.2 MB) to GPU:
            # cuts VRAM from ~7 GiB -> ~1.5 GiB and host anon RSS -> ~1.5 GB while keeping 5090 saturated!
            x_real_mm = np.load(tr_dir / "x_real.npy", mmap_mode="r")
            x_perm_mm = np.load(tr_dir / "x_perm.npy", mmap_mode="r")
            v_real_all = torch.from_numpy(np.load(tr_dir / "v_real.npy"))
            v_perm_all = torch.from_numpy(np.load(tr_dir / "v_perm.npy"))
            c_all = torch.from_numpy(np.load(tr_dir / "cand_valid.npy"))

            # Uniform owner_self_mask: eliminate 7-vs-8 valid-analog-count shortcut on library_open_v2 owners
            owner_self_mask = (~v_real_all[:, 0:1, :]) & (v_real_all[:, 1:, :].any(dim=1, keepdim=True))
            v_real_all.bitwise_and_(~owner_self_mask)
            del owner_self_mask

            # Small val split (~12.5k bags = ~175 MB FP16) fits directly on GPU for instant val MRR
            x_va_r = _stream_memmap_to_device(tr_dir / "x_real.npy", va_idx, device)
            v_va_r = v_real_all[va_idx].to(device)
            x_va_p = _stream_memmap_to_device(tr_dir / "x_perm.npy", va_idx, device)
            v_va_p = v_perm_all[va_idx].to(device)
            c_va = c_all[va_idx].to(device)

            n_feat = int(x_real_mm.shape[-1])
            assert n_feat == N_PAIR_FEATURES_V2, f"Expected {N_PAIR_FEATURES_V2} features, got {n_feat}"
            cfg = SpecDeltaV2Config(
                n_features=n_feat,
                d_model=args.d_model,
                n_analog_layers=args.n_analog_layers,
                n_sibling_layers=args.n_sibling_layers,
                ffn_dim=args.ffn_dim,
            )
            base_model = SpecDeltaNetV2(cfg).to(device)
            ema_model = copy.deepcopy(base_model).eval()
            train_model: torch.nn.Module = base_model
            if device.type == "cuda" and not args.no_compile:
                train_model = torch.compile(base_model)

            opt = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=1e-2)
            n_tr = len(tr_idx)
            steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
            total_steps = args.epochs * steps_per_ep
            warmup_steps = min(steps_per_ep, 200)

            def _lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.01 + 0.99 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

            print(
                f"[SpecDelta v2 Train] device={device}, dtype={amp_dtype}, params={base_model.param_count():,}, "
                f"n_train={n_tr:,}, n_val={n_va:,}, epochs={args.epochs}, bs={args.batch_size}",
                flush=True,
            )

            best_val = -1.0
            best_state = None
            history = []
            ema_decay = 0.995
            rng = np.random.default_rng(20261205)

            for ep in range(1, args.epochs + 1):
                train_model.train()
                perm_rows = tr_idx[rng.permutation(n_tr)]
                ep_loss = 0.0
                ep_steps = 0
                for i0 in range(0, n_tr, args.batch_size):
                    b_rows = perm_rows[i0 : i0 + args.batch_size]
                    xr_b = torch.from_numpy(np.array(x_real_mm[b_rows], copy=True)).to(device, non_blocking=True)
                    xp_b = torch.from_numpy(np.array(x_perm_mm[b_rows], copy=True)).to(device, non_blocking=True)
                    vr_b = v_real_all[b_rows].to(device, non_blocking=True)
                    vp_b = v_perm_all[b_rows].to(device, non_blocking=True)
                    cb = c_all[b_rows].to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        sf_r, ss_r = train_model(xr_b.float(), vr_b, cb)
                        sf_p, ss_p = train_model(xp_b.float(), vp_b, cb)
                        loss, _ = specdelta_loss(
                            sf_r,
                            ss_r,
                            cb,
                            sf_p,
                            ss_p,
                            w_shift=args.w_shift,
                            w_perm_z=args.w_perm_z,
                            w_perm_var=args.w_perm_var,
                            w_corr=args.w_corr,
                            w_perm_floor=args.w_perm_floor,
                            perm_std_floor=args.perm_std_floor,
                            w_perm_unif=args.w_perm_unif,
                        )
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    with torch.no_grad():
                        for p_ema, p_cur in zip(ema_model.parameters(), base_model.parameters(), strict=True):
                            p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

                    ep_loss += float(loss.detach().item())
                    ep_steps += 1

                val_m = _val_mrr_v2(ema_model, x_va_r, v_va_r, x_va_p, v_va_p, c_va, device)
                val_m["epoch"] = ep
                val_m["train_loss"] = round(ep_loss / max(1, ep_steps), 5)
                history.append(val_m)
                if ep == 1 or ep % 2 == 0 or ep == args.epochs:
                    print(f"  ep={ep:02d} {json.dumps(val_m)}", flush=True)
                if val_m["val_mrr_full"] > best_val:
                    best_val = val_m["val_mrr_full"]
                    best_state = copy.deepcopy(ema_model.state_dict())

            # Free training tensors before FP16 inference benchmarking so peak VRAM reflects serving!
            del x_va_r, v_va_r, x_va_p, v_va_p, c_va, v_real_all, v_perm_all, c_all, train_model, base_model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

            ema_model.load_state_dict(best_state)
            cand_ckpt_path = args.out_dir / f"candidate_{os.getpid()}_{time.time_ns()}.pt"
            torch.save(
                {
                    "version": "v2",
                    "config": cfg.__dict__,
                    "model": best_state,
                    "best_val_mrr": best_val,
                    "n_train": n_tr,
                    "n_val": n_va,
                    "param_count": ema_model.param_count(),
                    "history": history,
                },
                cand_ckpt_path,
            )
            train_wall_s = time.monotonic() - t0
            print(
                f"[SpecDelta v2 Train DONE] best_val_mrr={best_val:.5f}, wall_s={train_wall_s:.2f}s, candidate={cand_ckpt_path}",
                flush=True,
            )

        # ---- FULL KILL-GATE EVALUATION (FP16 SERVING PARITY) ----
        ev_dir = args.packed_dir / "eval"
        report: dict = {
            "version": "v2",
            "candidate_ckpt": str(cand_ckpt_path),
            "param_count": ema_model.param_count(),
            "n_train": int(n_tr),
            "n_val": int(n_va),
            "best_val_mrr": best_val,
            "train_wall_s": round(train_wall_s, 2),
        }

        # 1. H1-k128
        h1_lbl = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet"))
        h1_df, h1_st = score_prepacked_eval_v2(ema_model, ev_dir / "h1", device)
        h1_auc_f, h1_n = within_formula_auc(h1_df, "bag_id", "is_true", "sdelta_score")
        h1_auc_s, _ = within_formula_auc(h1_df, "bag_id", "is_true", "sdelta_shift_align")
        report["h1_k128"] = {
            "stats": h1_st,
            "mrr_score": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "sdelta_score", h1_lbl.height), 5),
            "mrr_shift": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "sdelta_shift_align", h1_lbl.height), 5),
            "sf_auc_score": round(h1_auc_f, 4),
            "sf_auc_shift": round(h1_auc_s, 4),
            "sf_auc_n": h1_n,
            "vs_fwd6": eval_vs_fwd6(h1_df, FWD6_DIR / "fwd6_lce_h1.parquet", h1_lbl.height),
        }

        # 2. NP500-k128 + Closed-Kuhn SwapGuard + Registered table_perm SwapGuard
        np_lbl = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet"))
        np_df, np_st = score_prepacked_eval_v2(ema_model, ev_dir / "np500", device)
        np_perm_df, _ = score_prepacked_eval_v2(ema_model, ev_dir / "np500_perm", device)
        np_perm_reg_df, _ = score_prepacked_eval_v2(ema_model, ev_dir / "np500_perm_registered", device)
        np_auc_f, np_n = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_score")
        np_auc_s, _ = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_shift_align")

        np_c64 = (
            pl.read_parquet(check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/lists_s3.parquet"))
            .group_by("bag_id", maintain_order=True)
            .head(64)
        )
        k64_keys = np_c64.select("bag_id", "ik14").unique()
        k64_key_set = {(int(b), str(ik)) for b, ik in k64_keys.iter_rows()}
        # Rescore actual k64-filtered slates through SpecDeltaNetV2 (NEVER filter post-sibling-attention k128 logits!)
        sg64_r, _ = score_prepacked_eval_v2(ema_model, ev_dir / "np500", device, keep_bag_ik_keys=k64_key_set)
        sg64_p, _ = score_prepacked_eval_v2(ema_model, ev_dir / "np500_perm", device, keep_bag_ik_keys=k64_key_set)
        sg64_p_reg, _ = score_prepacked_eval_v2(
            ema_model, ev_dir / "np500_perm_registered", device, keep_bag_ik_keys=k64_key_set
        )

        # Filter strictly to natural unmasked primary bags ONLY (`variant == "primary"`, 500 queries!)
        # BEFORE computing ALL FOUR SwapGuard gates (NEVER include 475 truth_masked 0-MRR bags in denominator!).
        np_primary_bids = (
            np_lbl.filter(pl.col("variant") == "primary").select("bag_id").unique()
            if "variant" in np_lbl.columns
            else np_lbl.select("bag_id").unique()
        )
        n_np_primary = int(np_primary_bids.height)
        np_df_p = np_df.join(np_primary_bids, on="bag_id", how="semi")
        np_perm_df_p = np_perm_df.join(np_primary_bids, on="bag_id", how="semi")
        np_perm_reg_df_p = np_perm_reg_df.join(np_primary_bids, on="bag_id", how="semi")
        sg64_r_p = sg64_r.join(np_primary_bids, on="bag_id", how="semi")
        sg64_p_p = sg64_p.join(np_primary_bids, on="bag_id", how="semi")
        sg64_p_reg_p = sg64_p_reg.join(np_primary_bids, on="bag_id", how="semi")

        report["np500_k128"] = {
            "stats": np_st,
            "n_primary_queries": n_np_primary,
            "mrr_score": round(expected_rr25_canonical(np_df_p, "bag_id", "is_true", "sdelta_score", n_np_primary), 5),
            "mrr_shift": round(expected_rr25_canonical(np_df_p, "bag_id", "is_true", "sdelta_shift_align", n_np_primary), 5),
            "sf_auc_score": round(np_auc_f, 4),
            "sf_auc_shift": round(np_auc_s, 4),
            "sf_auc_n": np_n,
            "swapguard_k128_score": swapguard_metrics(np_df_p, np_perm_df_p, "sdelta_score", n_panel_total=n_np_primary),
            "swapguard_k128_shift": swapguard_metrics(np_df_p, np_perm_df_p, "sdelta_shift_align", n_panel_total=n_np_primary),
            "swapguard_k64_score": swapguard_metrics(sg64_r_p, sg64_p_p, "sdelta_score", n_panel_total=n_np_primary),
            "swapguard_k64_shift": swapguard_metrics(sg64_r_p, sg64_p_p, "sdelta_shift_align", n_panel_total=n_np_primary),
            "swapguard_registered_k128_score": swapguard_metrics(
                np_df_p, np_perm_reg_df_p, "sdelta_score", n_panel_total=n_np_primary
            ),
            "swapguard_registered_k64_score": swapguard_metrics(
                sg64_r_p, sg64_p_reg_p, "sdelta_score", n_panel_total=n_np_primary
            ),
            "vs_fwd6": eval_vs_fwd6(np_df_p, FWD6_DIR / "fwd6_lce_np500.parquet", n_np_primary),
        }

        # 3. W1 Strict (2,736q)
        w1_df, w1_st = score_prepacked_eval_v2(ema_model, ev_dir / "w1", device)
        from scripts.w1_autopsy.inputs import load as w1_load
        from scripts.w1_autopsy.report import rank as w1_rank

        pack = w1_load(DATA, include_v3=True)
        w1_auc_f, w1_n = within_formula_auc(w1_df, "bag_id", "is_true", "sdelta_score")
        w1_auc_s, _ = within_formula_auc(w1_df, "bag_id", "is_true", "sdelta_shift_align")
        w1_res: dict = {
            "stats": w1_st,
            "sf_auc_score": round(w1_auc_f, 4),
            "sf_auc_shift": round(w1_auc_s, 4),
            "sf_auc_n": w1_n,
        }
        for col in ("sdelta_score", "sdelta_shift_align"):
            agg = w1_df.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
            df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
            per = w1_rank(pack.queries, df_j, ("_sc",))
            strict = per.filter("guarded")
            disj = strict.filter(~pl.col("any_candidate_identity_donor"))
            w1_res[col] = {
                "strict_2736": round(float(strict["_sc"].mean()), 5),
                "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
                "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                "C1": round(float(strict.filter(pl.col("cls") == "C1")["_sc"].mean()), 5),
                "C2": round(float(strict.filter(pl.col("cls") == "C2")["_sc"].mean()), 5),
                "C3": round(float(strict.filter(pl.col("cls") == "C3")["_sc"].mean()), 5),
                "w1_pool_np": round(float(strict.filter(pl.col("pool") == "np")["_sc"].mean()), 5),
            }
        w1_res["vs_fwd6"] = eval_vs_fwd6(w1_df, FWD6_DIR / "fwd6_lce_w1_k96.parquet", 2736)
        report["w1"] = w1_res
        report["scope"] = scope.report()

        # 4. Score the actual published Issuer `sg_perm` slate BEFORE promotion and gate on ALL 5 SwapGuard gates!
        sg_perm_issuer_dir = ev_dir / "sg_perm_issuer"
        sg_perm_exp, sg_perm_st = score_prepacked_eval_v2(ema_model, sg_perm_issuer_dir, device)
        # Attach canonical truth labels (`metric_key == truth_key`) for the published Issuer sg_perm slate
        sg_perm_slate = pl.read_parquet(
            check_unsealed(DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates/sg_perm.parquet")
        ).select("qid", "ik14", "metric_key")
        np_truth_map = (
            np_lbl.filter(pl.col("variant") == "primary")
            if "variant" in np_lbl.columns
            else np_lbl
        ).select(pl.col("qid").cast(sg_perm_slate["qid"].dtype), "truth_key").unique("qid")
        sg_perm_truth = (
            sg_perm_slate.join(np_truth_map, on="qid", how="left")
            .with_columns((pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("_is_true"))
            .group_by([pl.col("qid").cast(sg_perm_exp["qid"].dtype), pl.col("ik14").cast(pl.String)])
            .agg(pl.col("_is_true").any().alias("_is_true"))
        )
        sg_perm_eval = (
            sg_perm_exp.drop("is_true")
            .join(sg_perm_truth, on=["qid", "ik14"], how="left")
            .with_columns(pl.col("_is_true").fill_null(False).alias("is_true"))
            .drop("_is_true")
        )
        issuer_sg_res = issuer_swapguard_metrics(
            sg64_r_p,
            sg_perm_eval,
            "sdelta_score",
            id_col="qid",
            n_panel_total=n_np_primary,
            expected_perm_keys=sg_perm_slate.select("qid", "ik14").unique(),
        )
        report["sg_perm_issuer_stats"] = sg_perm_st
        report["np500_k128"]["swapguard_issuer_sg_perm_score"] = issuer_sg_res

        # Require ALL FIVE strict SwapGuard gates (closed-Kuhn primary k128/k64, registered primary k128/k64,
        # AND the actual published Issuer `sg_perm` slate) before promotion!
        sg_np = report["np500_k128"]
        score_sg_pass = bool(
            sg_np["swapguard_k128_score"]["pass_strict"]
            and sg_np["swapguard_k64_score"]["pass_strict"]
            and sg_np["swapguard_registered_k128_score"]["pass_strict"]
            and sg_np["swapguard_registered_k64_score"]["pass_strict"]
            and sg_np["swapguard_issuer_sg_perm_score"]["pass_strict"]
        )
        if not score_sg_pass:
            report["promoted"] = False
            (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
            raise RuntimeError("SpecDelta v2 sdelta_score failed one or more of the 5 strict SwapGuard gates; refusing to promote!")

        # Filter H1 & NP500 / SwapGuard exports strictly to natural unmasked primary bags ONLY (`variant == "primary"`):
        h1_primary_bids = (
            h1_lbl.filter(pl.col("variant") == "primary").select("bag_id").unique()
            if "variant" in h1_lbl.columns
            else h1_lbl.select("bag_id").unique()
        )
        h1_exp = h1_df.join(h1_primary_bids, on="bag_id", how="semi")
        np_exp = np_df_p
        sg64_r_exp = sg64_r_p

        report["promoted"] = True
        export_cols = ["sdelta_score"]
        report["exported_cols"] = export_cols
        gen_dir = promote_verified_artifacts(
            cand_ckpt_path,
            args.out_dir,
            {
                "h1.parquet": h1_exp,
                "np500.parquet": np_exp,
                "sg_right.parquet": sg64_r_exp,
                "sg_perm.parquet": sg_perm_exp,
                "w1.parquet": w1_df,
            },
            export_cols,
            report,
        )
        report["generation_dir"] = str(gen_dir.resolve())
        report["ckpt"] = str((gen_dir / "best.pt").resolve())
        report["export_dir"] = str((gen_dir / "export").resolve())

    print("[SpecDelta v2 EVAL REPORT]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
