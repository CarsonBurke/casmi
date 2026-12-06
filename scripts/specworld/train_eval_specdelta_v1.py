"""Train & Evaluate Neural SpecDelta v1 (`SpecDeltaNetV1`) on Prepacked Clean Library Pairs.

- Trains strictly on formula-disjoint V4+H2-clean `library_open_v2` hard same-formula isomer bags
  with paired acquisition-matched SwapGuard permutation loss.
- Selects checkpoint strictly by formula-disjoint validation MRR (zero peek at H1/NP500/W1).
- Evaluates standalone + orthogonal lift on top of `Fwd6b` across H1, NP500, W1 Strict,
  strict k64 & k128 SwapGuard (`perm <= 0.095`, `med_rho <= 0.10`, `z_perm_true <= 0.02`),
  and exports clean pure-physics parquets (`sdelta_score`, `sdelta_shift_align`) for
  `Clean Slim-Stack Issuer v2` (`--extra-physics-dir`).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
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
from casmi.specworld.specdelta_model import (  # noqa: E402
    SpecDeltaConfig,
    SpecDeltaNetV1,
    specdelta_loss,
)
from scripts.specworld.eval_specmaster_physics import same_formula_oracle_gap_closure  # noqa: E402
from scripts.specworld.specdelta_phase1_diag import (  # noqa: E402
    FWD6_DIR,
    _swapguard_metrics,
    expected_rr25_canonical,
    within_formula_auc,
)

DATA = _DATA_ROOT / "data"


@torch.no_grad()
def _val_mrr(
    model: SpecDeltaNetV1,
    x_r: torch.Tensor,
    v_r: torch.Tensor,
    x_p: torch.Tensor,
    v_p: torch.Tensor,
    c_val: torch.Tensor,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    n = x_r.shape[0]
    rr_f, rr_s, z_pf, z_ps = [], [], [], []
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        sf, ss = model(x_r[i0:i1].float(), v_r[i0:i1])
        pf, ps = model(x_p[i0:i1].float(), v_p[i0:i1])
        cv = c_val[i0:i1]
        for s_mat, acc in ((sf, rr_f), (ss, rr_s)):
            s_m = s_mat.masked_fill(~cv, -1e9)
            t_sc = s_m[:, :1]
            gt = (s_m > t_sc).sum(dim=-1).float()
            eq = (s_m == t_sc).sum(dim=-1).float().clamp(min=1.0)
            # Expected RR approximation for fast val selection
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
def score_prepacked_eval(
    model: SpecDeltaNetV1,
    panel_dir: Path,
    device: torch.device,
    *,
    batch_rows: int = 16384,
) -> tuple[pl.DataFrame, dict]:
    x_np = np.load(panel_dir / "x.npy", mmap_mode="r")
    v_np = np.load(panel_dir / "valid.npy", mmap_mode="r")
    meta = pl.read_parquet(panel_dir / "meta.parquet")
    n = x_np.shape[0]
    out_full = np.empty(n, dtype=np.float32)
    out_shift = np.empty(n, dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.monotonic()
    model.eval()
    for i0 in range(0, n, batch_rows):
        i1 = min(i0 + batch_rows, n)
        xb = torch.from_numpy(np.array(x_np[i0:i1], dtype=np.float32, copy=True)).to(device, non_blocking=True)
        vb = torch.from_numpy(np.array(v_np[i0:i1], dtype=np.bool_, copy=True)).to(device, non_blocking=True)
        sf, ss = model(xb, vb)
        out_full[i0:i1] = sf.float().cpu().numpy()
        out_shift[i0:i1] = ss.float().cpu().numpy()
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
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": round(peak_gib, 4),
        "n_nan": int((~np.isfinite(out_full)).sum() + (~np.isfinite(out_shift)).sum()),
    }
    return df, stats


def eval_vs_fwd6(df: pl.DataFrame, fwd6_path: Path, denom: int, id_col: str = "bag_id") -> dict:
    f6 = pl.read_parquet(check_unsealed(fwd6_path)).select("qid", "ik14", fwd6=pl.col("fwd5_lce_bilat"))
    f6 = f6.group_by(["qid", "ik14"]).agg(pl.col("fwd6").max())
    j = df.join(f6, on=["qid", "ik14"], how="inner")
    if j.height == 0:
        return {"joined_rows": 0}
    j = j.with_columns(
        ((pl.col("fwd6") - pl.col("fwd6").mean().over(id_col)) / pl.col("fwd6").std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zf6"),
        ((pl.col("sdelta_score") - pl.col("sdelta_score").mean().over(id_col)) / pl.col("sdelta_score").std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zsd"),
        ((pl.col("sdelta_score") - pl.col("sdelta_score").mean().over([id_col, "formula"])) / pl.col("sdelta_score").std().over([id_col, "formula"]).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zsd_sf"),
        ((pl.col("sdelta_shift_align") - pl.col("sdelta_shift_align").mean().over([id_col, "formula"])) / pl.col("sdelta_shift_align").std().over([id_col, "formula"]).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zsa_sf"),
    )
    base_mrr = expected_rr25_canonical(j, id_col, "is_true", "fwd6", denom)
    sd_mrr = expected_rr25_canonical(j, id_col, "is_true", "sdelta_score", denom)
    sa_mrr = expected_rr25_canonical(j, id_col, "is_true", "sdelta_shift_align", denom)

    blends_bag, blends_sf, blends_shift_sf = {}, {}, {}
    best_blend_col = "_b_sf_020"
    j_best = j.with_columns((pl.col("_zf6") + 0.20 * pl.col("_zsd_sf")).alias(best_blend_col))
    for alpha in (0.05, 0.10, 0.20, 0.35, 0.50):
        jb = j.with_columns(
            (pl.col("_zf6") + alpha * pl.col("_zsd")).alias("_bb"),
            (pl.col("_zf6") + alpha * pl.col("_zsd_sf")).alias("_bsf"),
            (pl.col("_zf6") + alpha * pl.col("_zsa_sf")).alias("_bsasf"),
        )
        mb = expected_rr25_canonical(jb, id_col, "is_true", "_bb", denom)
        msf = expected_rr25_canonical(jb, id_col, "is_true", "_bsf", denom)
        msasf = expected_rr25_canonical(jb, id_col, "is_true", "_bsasf", denom)
        blends_bag[f"a={alpha}"] = {"mrr": round(mb, 5), "delta": round(mb - base_mrr, 5)}
        blends_sf[f"a={alpha}"] = {"mrr": round(msf, 5), "delta": round(msf - base_mrr, 5)}
        blends_shift_sf[f"a={alpha}"] = {"mrr": round(msasf, 5), "delta": round(msasf - base_mrr, 5)}

    return {
        "joined_rows": int(j.height),
        "fwd6_mrr": round(base_mrr, 5),
        "sdelta_score_mrr": round(sd_mrr, 5),
        "sdelta_shift_mrr": round(sa_mrr, 5),
        "blends_bag": blends_bag,
        "blends_within_formula": blends_sf,
        "blends_shift_within_formula": blends_shift_sf,
        "same_formula_gap_closure_a020": same_formula_oracle_gap_closure(
            j_best, id_col, "is_true", "fwd6", best_blend_col, denom
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed-dir", type=Path, default=DATA / "tmp/specdelta_v1_20261205/packed")
    ap.add_argument("--out-dir", type=Path, default=_DATA_ROOT / "runs/specworld/specdelta_v1")
    ap.add_argument("--export-dir", type=Path, default=DATA / "tmp/specdelta_v1_20261205/export")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--w-perm-z", type=float, default=2.0)
    ap.add_argument("--w-perm-var", type=float, default=0.15)
    ap.add_argument("--w-corr", type=float, default=0.75)
    ap.add_argument("--d-model", type=int, default=128)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.export_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261205)
    np.random.seed(20261205)

    t0 = time.monotonic()
    with usage.Scope():
        tr_dir = args.packed_dir / "train"
        x_real = torch.from_numpy(np.load(tr_dir / "x_real.npy"))
        v_real = torch.from_numpy(np.load(tr_dir / "v_real.npy"))
        x_perm = torch.from_numpy(np.load(tr_dir / "x_perm.npy"))
        v_perm = torch.from_numpy(np.load(tr_dir / "v_perm.npy"))
        cand_valid = torch.from_numpy(np.load(tr_dir / "cand_valid.npy"))
        is_val = np.load(tr_dir / "is_val.npy")

        tr_idx = torch.from_numpy(np.flatnonzero(~is_val))
        va_idx = torch.from_numpy(np.flatnonzero(is_val))

        # Keep entire compact dataset resident on GPU (only ~300 MB) for zero-stall training!
        # Guard against owner-self-slot count shortcut: if analog slot m is masked for the owner (ci=0)
        # while unmasked for rivals (because owner is in library_open_v2), mask slot m for ALL candidates
        # in that bag so truth and rivals always see the exact same non-exact analog set (matching eval!).
        owner_self_mask = (~v_real[:, 0:1, :]) & (v_real[:, 1:, :].any(dim=1, keepdim=True))
        v_real = v_real & (~owner_self_mask)

        x_tr_r = x_real[tr_idx].to(device)
        v_tr_r = v_real[tr_idx].to(device)
        x_tr_p = x_perm[tr_idx].to(device)
        v_tr_p = v_perm[tr_idx].to(device)
        c_tr = cand_valid[tr_idx].to(device)

        x_va_r = x_real[va_idx].to(device)
        v_va_r = v_real[va_idx].to(device)
        x_va_p = x_perm[va_idx].to(device)
        v_va_p = v_perm[va_idx].to(device)
        c_va = cand_valid[va_idx].to(device)
        del x_real, v_real, x_perm, v_perm, cand_valid

        cfg = SpecDeltaConfig(d_model=args.d_model)
        model = SpecDeltaNetV1(cfg).to(device)
        ema_model = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        n_tr = x_tr_r.shape[0]
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        print(
            f"[SpecDelta Train] device={device}, params={model.param_count():,}, n_train={n_tr}, n_val={len(va_idx)}, epochs={args.epochs}",
            flush=True,
        )

        best_val = -1.0
        best_state = None
        history = []
        ema_decay = 0.992

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            ep_loss = 0.0
            ep_steps = 0
            for i0 in range(0, n_tr, args.batch_size):
                idx = perm[i0 : i0 + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    sf_r, ss_r = model(x_tr_r[idx].float(), v_tr_r[idx])
                    sf_p, ss_p = model(x_tr_p[idx].float(), v_tr_p[idx])
                    loss, _ = specdelta_loss(
                        sf_r,
                        ss_r,
                        c_tr[idx],
                        sf_p,
                        ss_p,
                        w_perm_z=args.w_perm_z,
                        w_perm_var=args.w_perm_var,
                        w_corr=args.w_corr,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters(), strict=True):
                        p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

                ep_loss += float(loss.detach().item())
                ep_steps += 1

            val_m = _val_mrr(ema_model, x_va_r, v_va_r, x_va_p, v_va_p, c_va)
            val_m["epoch"] = ep
            val_m["train_loss"] = round(ep_loss / max(1, ep_steps), 5)
            history.append(val_m)
            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                print(f"  ep={ep:02d} {json.dumps(val_m)}", flush=True)
            if val_m["val_mrr_full"] > best_val:
                best_val = val_m["val_mrr_full"]
                best_state = copy.deepcopy(ema_model.state_dict())

        ema_model.load_state_dict(best_state)
        cand_ckpt_path = args.out_dir / "candidate.pt"
        best_ckpt_path = args.out_dir / "best.pt"
        torch.save(
            {
                "config": cfg.__dict__,
                "model": best_state,
                "best_val_mrr": best_val,
                "param_count": ema_model.param_count(),
                "history": history,
            },
            cand_ckpt_path,
        )
        train_wall_s = time.monotonic() - t0
        print(f"[SpecDelta Train DONE] best_val_mrr={best_val:.5f}, wall_s={train_wall_s:.2f}s, candidate={cand_ckpt_path}", flush=True)

        # ---- FULL KILL-GATE EVALUATION ----
        ev_dir = args.packed_dir / "eval"
        report: dict = {
            "candidate_ckpt": str(cand_ckpt_path),
            "param_count": ema_model.param_count(),
            "best_val_mrr": best_val,
            "train_wall_s": round(train_wall_s, 2),
        }

        # 1. H1-k128
        h1_lbl = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet"))
        h1_df, h1_st = score_prepacked_eval(ema_model, ev_dir / "h1", device)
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

        # 2. NP500-k128 + SwapGuard k128 & k64
        np_lbl = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet"))
        np_df, np_st = score_prepacked_eval(ema_model, ev_dir / "np500", device)
        np_perm_df, _ = score_prepacked_eval(ema_model, ev_dir / "np500_perm", device)
        np_auc_f, np_n = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_score")
        np_auc_s, _ = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_shift_align")

        np_c64 = pl.read_parquet(check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/lists_s3.parquet")).group_by(
            "bag_id", maintain_order=True
        ).head(64)
        k64_keys = np_c64.select("bag_id", "ik14").unique()
        sg64_r = np_df.join(k64_keys, on=["bag_id", "ik14"], how="semi")
        sg64_p = np_perm_df.join(k64_keys, on=["bag_id", "ik14"], how="semi")

        report["np500_k128"] = {
            "stats": np_st,
            "mrr_score": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "sdelta_score", np_lbl.height), 5),
            "mrr_shift": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "sdelta_shift_align", np_lbl.height), 5),
            "sf_auc_score": round(np_auc_f, 4),
            "sf_auc_shift": round(np_auc_s, 4),
            "sf_auc_n": np_n,
            "swapguard_k128_score": _swapguard_metrics(np_df, np_perm_df, "sdelta_score", n_panel_total=np_lbl.height),
            "swapguard_k128_shift": _swapguard_metrics(np_df, np_perm_df, "sdelta_shift_align", n_panel_total=np_lbl.height),
            "swapguard_k64_score": _swapguard_metrics(sg64_r, sg64_p, "sdelta_score", n_panel_total=np_lbl.height),
            "swapguard_k64_shift": _swapguard_metrics(sg64_r, sg64_p, "sdelta_shift_align", n_panel_total=np_lbl.height),
            "vs_fwd6": eval_vs_fwd6(np_df, FWD6_DIR / "fwd6_lce_np500.parquet", np_lbl.height),
        }

        # 3. W1 Strict (2,736q)
        w1_df, w1_st = score_prepacked_eval(ema_model, ev_dir / "w1", device)
        from scripts.w1_autopsy.inputs import load as w1_load
        from scripts.w1_autopsy.report import rank as w1_rank

        pack = w1_load(DATA, include_v3=True)
        w1_auc_f, w1_n = within_formula_auc(w1_df, "bag_id", "is_true", "sdelta_score")
        w1_auc_s, _ = within_formula_auc(w1_df, "bag_id", "is_true", "sdelta_shift_align")
        w1_res: dict = {"stats": w1_st, "sf_auc_score": round(w1_auc_f, 4), "sf_auc_shift": round(w1_auc_s, 4), "sf_auc_n": w1_n}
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

        # 4. Require `sdelta_score` specifically to pass BOTH k64 and k128 strict SwapGuard before
        # promoting `candidate.pt -> best.pt` and exporting `sdelta_score` for Clean Slim-Stack Issuer v2.
        sg_np = report["np500_k128"]
        score_sg_pass = bool(
            sg_np["swapguard_k128_score"]["pass_strict"] and sg_np["swapguard_k64_score"]["pass_strict"]
        )
        if not score_sg_pass:
            report["promoted"] = False
            (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
            raise RuntimeError("sdelta_score failed k64/k128 strict SwapGuard; refusing to promote best.pt or export!")

        shutil.copy2(cand_ckpt_path, best_ckpt_path)
        report["ckpt"] = str(best_ckpt_path)
        report["promoted"] = True
        export_cols = ["sdelta_score"]

        def _export(df_in: pl.DataFrame, name: str) -> None:
            df_in.group_by(["qid", "ik14"]).agg(
                [pl.col(c).max().alias(c) for c in export_cols]
            ).write_parquet(args.export_dir / name)

        _export(h1_df, "h1.parquet")
        _export(np_df, "np500.parquet")
        _export(sg64_r, "sg_right.parquet")
        _export(sg64_p, "sg_perm.parquet")
        _export(w1_df, "w1.parquet")
        report["export_dir"] = str(args.export_dir)
        report["exported_cols"] = export_cols

    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[SpecDelta v1 EVAL REPORT]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
