"""Single-job fast-decision runner for SpecUni v9-obs.

Runs in ONE GPU job:
  Phase 0: Zero-retrain p_max={160, 256, 320} eval of v7-arch on H1-k128 + NP500-k128 (+ SwapGuard NP500-k64).
  Phase 1: Warm-start v9-obs (use_latent_ce + use_prec_iso_obs + ce_drop=0.40 + ce_aux=0.15 + p_max=224)
           from runs/specuni/v7_arch/ema_stage2a.pt and train 4,000 steps.
  Phase 2: In-process eval of v9-obs EMA on SwapGuard NP500-k64 + NP500-k128 + H1-k128 (NoRAG) with
           paired 5,000-draw family-bootstrap CIs vs v7-arch (unified score + Head-1 ll_fwd).

NEVER touches sealed H2.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import polars as pl
import torch

from casmi.cache import release_random
from casmi.checkpoint import save_atomic
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import (
    ROOT,
    FastBagPacker,
    compute_domain_bag_weights,
    run_unified_step_from_raw,
)
from casmi.specuni.eval import (
    _eval_swapguard,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.losses import (
    build_l2sp_anchors,
    build_specuni_param_groups,
    compute_specuni_loss,
)
from casmi.specuni.model import SpecUni
from casmi.specuni.train import (
    KMINE2_PACKED,
    KMINE2_SPECTRA,
    S3_STRICT_DIR,
    _AsyncDevicePrefetcher,
    _build_adduct_map,
    _ema_update,
    _enable_cuda_fast_math,
    _load_s3_bags,
    _maybe_compile_model,
    _parse_domain_weights,
    _PrefetchBatches,
)


def _top1_denom(df: pl.DataFrame, q_col: str, t_col: str, sc_col: str, denom: int) -> float:
    pq = mrr25_per_query(df, q_col, t_col, sc_col)
    return float((pq["mrr25"] >= 0.9999).sum()) / float(max(1, denom))


def _load_np500_k128():
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    return np_lbl_b, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed"


def _load_h1_k128():
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    h1_ids = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
    h1_c = (
        pl.read_parquet(h1_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(h1_ids))
        .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    return h1_lbl_b, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed"


def _eval_panel_stats(
    model: SpecUni,
    lbl_b: pl.DataFrame,
    b_df: pl.DataFrame,
    c_df: pl.DataFrame,
    sp_dir: Path,
    pk_dir: Path,
    device: torch.device,
    *,
    p_max: int,
    batch_queries: int,
) -> tuple[dict, pl.DataFrame]:
    old_p = model.cfg.p_max
    model.cfg.p_max = int(p_max)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    sc = score_specuni_panel(
        model, b_df, c_df, sp_dir, pk_dir, device, id_col="bag_id", batch_queries=batch_queries, library_sidecar=None
    )
    wall_s = time.monotonic() - t0
    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    model.cfg.p_max = old_p
    n_b = lbl_b.height
    stats = {
        "p_max": int(p_max),
        "norag_mrr25": round(mrr25_denom(sc, "bag_id", "is_true", "specuni_score", n_b), 5),
        "norag_top1": round(_top1_denom(sc, "bag_id", "is_true", "specuni_score", n_b), 5),
        "head1_fwd_mrr25": round(mrr25_denom(sc, "bag_id", "is_true", "specuni_ll_fwd", n_b), 5),
        "head1_fwd_top1": round(_top1_denom(sc, "bag_id", "is_true", "specuni_ll_fwd", n_b), 5),
        "wall_s": round(wall_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
    }
    return stats, sc


def _bootstrap_pair(
    new_df: pl.DataFrame,
    ref_df: pl.DataFrame,
    lbl_b: pl.DataFrame,
    sc_col: str,
) -> dict:
    pq_new = mrr25_per_query(new_df, "bag_id", "is_true", sc_col).rename({"mrr25": "new"})
    pq_ref = mrr25_per_query(ref_df, "bag_id", "is_true", sc_col).rename({"mrr25": "ref"})
    fam_col = "family" if "family" in lbl_b.columns else ("qid" if "qid" in lbl_b.columns else "bag_id")
    j = (
        lbl_b.select("bag_id", pl.col(fam_col).alias("_fam"))
        .join(pq_new, on="bag_id", how="left")
        .join(pq_ref, on="bag_id", how="left")
        .with_columns(pl.col("new").fill_null(0.0), pl.col("ref").fill_null(0.0))
    )
    return paired_family_bootstrap(j["new"].to_numpy(), j["ref"].to_numpy(), j["_fam"].to_numpy())


def main() -> None:
    p = argparse.ArgumentParser(description="Single-job fast-decision runner for SpecUni v9-obs")
    p.add_argument("--init-ckpt", type=Path, default=ROOT / "runs/specuni/v7_arch/ema_stage2a.pt")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/specuni/v9_obs")
    p.add_argument("--report-dir", type=Path, default=ROOT / "data/tmp/specuni_v9_obs_20261201")
    p.add_argument("--train-p-max", type=int, default=224)
    p.add_argument("--batch-bags", type=int, default=6)
    p.add_argument("--cands", type=int, default=24)
    p.add_argument("--train-s-max", type=int, default=6)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--ce-drop-prob", type=float, default=0.40)
    p.add_argument("--ce-aux-weight", type=float, default=0.15)
    p.add_argument("--s3-perm-weight", type=float, default=0.25)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_all0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "init_ckpt": str(args.init_ckpt),
        "train_p_max": args.train_p_max,
        "batch_bags": args.batch_bags,
        "cands": args.cands,
        "steps": args.steps,
        "lr": args.lr,
        "ce_drop_prob": args.ce_drop_prob,
        "ce_aux_weight": args.ce_aux_weight,
    }

    # Load eval panels once
    np_lbl_b, np_b, np_c, np_sp, np_pk = _load_np500_k128()
    h1_lbl_b, h1_b, h1_c, h1_sp, h1_pk = _load_h1_k128()

    # =========================================================================
    # PHASE 0: Zero-retrain p_max={160, 256, 320} eval on v7-arch + SG baseline
    # =========================================================================
    print("=== PHASE 0: Zero-retrain v7-arch p_max check (160 / 256 / 320) ===", flush=True)
    ck_v7 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg_v7 = SpecUniConfig(**ck_v7["config"])
    m_v7 = SpecUni(cfg_v7).to(device)
    m_v7.load_state_dict(ck_v7["model"], strict=True)
    m_v7.eval()

    (args.report_dir / "v7_sg").mkdir(parents=True, exist_ok=True)
    sg_v7 = _eval_swapguard(m_v7, args.report_dir / "v7_sg", device, batch_queries=2, use_tta=False)
    report["v7_swapguard_k64_p160"] = {k: v for k, v in sg_v7.items() if not k.endswith("_df")}
    print("v7-arch SG(p=160):", json.dumps(report["v7_swapguard_k64_p160"]), flush=True)

    p_ablation: dict = {"h1_k128": {}, "np500_k128": {}}
    v7_h1_p160_df = None
    v7_np_p160_df = None
    for pm in (160, 256, 320):
        h1_st, h1_df = _eval_panel_stats(m_v7, h1_lbl_b, h1_b, h1_c, h1_sp, h1_pk, device, p_max=pm, batch_queries=1)
        np_st, np_df = _eval_panel_stats(m_v7, np_lbl_b, np_b, np_c, np_sp, np_pk, device, p_max=pm, batch_queries=2)
        p_ablation["h1_k128"][str(pm)] = h1_st
        p_ablation["np500_k128"][str(pm)] = np_st
        if pm == 160:
            v7_h1_p160_df = h1_df
            v7_np_p160_df = np_df
        print(f"v7-arch p_max={pm}: H1={json.dumps(h1_st)} | NP500={json.dumps(np_st)}", flush=True)
    report["v7_zero_retrain_p_max"] = p_ablation
    del m_v7
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 1: Warm-start SpecUni v9-obs from v7-arch & train 4,000 steps
    # =========================================================================
    print("=== PHASE 1: Training SpecUni v9-obs (4,000 steps, warm-start v7-arch) ===", flush=True)
    cfg_v9 = SpecUniConfig(**ck_v7["config"])
    cfg_v9.p_max = int(args.train_p_max)
    cfg_v9.use_latent_ce = True
    cfg_v9.use_prec_iso_obs = True
    cfg_v9.ce_drop_prob = float(args.ce_drop_prob)
    cfg_v9.ce_aux_weight = float(args.ce_aux_weight)

    model = SpecUni(cfg_v9).to(device)
    missing, unexpected = model.load_state_dict(ck_v7["model"], strict=False)
    assert unexpected == [], f"Unexpected keys when warm-starting v9-obs from v7-arch: {unexpected}"
    print(f"[v9-obs] warm-started from {args.init_ckpt} (new zero-init tensors={len(missing)}, params={sum(p.numel() for p in model.parameters()):,})", flush=True)
    ema = copy.deepcopy(model).eval()

    anchors = build_l2sp_anchors(model)
    param_groups = build_specuni_param_groups(
        model,
        base_lr=args.lr,
        backbone_lr_scale=0.10,
        bottom_gnn_lr_scale=0.05,
        bottom_gnn_layers=3,
        cascade_lr_scale=0.05,
        weight_decay=0.02,
        freeze_bottom_gnn_layers=0,
    )
    opt = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    base_lrs = [g["lr"] for g in opt.param_groups]

    store = PackedStore(KMINE2_PACKED)
    spectra = PackedSpectra.load(KMINE2_SPECTRA)
    adduct_map = _build_adduct_map(spectra, cfg_v9.adducts)
    train_s_max = min(cfg_v9.s_max, args.train_s_max)
    fit_bags = _load_s3_bags(S3_STRICT_DIR, split="fit", max_cands=args.cands, max_scans=train_s_max, seed=args.seed)
    bag_weights, dom_summary = compute_domain_bag_weights(fit_bags, spectra, _parse_domain_weights(""))
    print(f"[v9-obs] loaded {len(fit_bags):,} fit bags (domain_rebalance={json.dumps(dom_summary)})", flush=True)

    _maybe_compile_model(model, enable=args.compile)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=cfg_v9.p_max)
    B = args.batch_bags
    perm_b = max(2, B // 2)
    pf = _AsyncDevicePrefetcher(
        _PrefetchBatches(
            packer,
            fit_bags,
            batch_bags=B,
            c_max=args.cands,
            s_max=train_s_max,
            perm_b=perm_b,
            seed=args.seed,
            n_workers=4,
            q_size=8,
            pin=(device.type == "cuda"),
            bag_weights=bag_weights,
        ),
        device,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_tr0 = time.monotonic()
    warmup = min(200, args.steps // 10)
    log_path = args.run_dir / "steps.jsonl"
    ema_cache = None
    oom_skips = 0
    model.train()
    try:
        for step in range(1, args.steps + 1):
            if step <= warmup:
                lr_fac = step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr_fac = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * lr_fac

            raw, shape, meta = pf.next_batch()
            opt.zero_grad(set_to_none=True)
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
                    loss_out = compute_specuni_loss(
                        out,
                        truth_idx=meta["truth_idx"][:B],
                        cand_valid=meta["cand_valid"][:B],
                        bag_has_truth=meta["bag_has_truth"][:B],
                        active=torch.ones(B, dtype=torch.bool, device=device),
                        truth_inst_mask=meta["inst_is_truth"],
                        r_cross_perm=perm_out["r_cross_perm"] if perm_out else None,
                        s_duel_perm=perm_out["s_duel_perm"] if perm_out else None,
                        A_neural_perm=perm_out["A_neural_perm"] if perm_out else None,
                        bag_spec_gate_perm=perm_out["bag_spec_gate_perm"] if perm_out else None,
                        cand_valid_perm=perm_out.get("cand_valid_perm") if perm_out else None,
                        l2sp_anchors=anchors,
                        s3_perm_weight=args.s3_perm_weight,
                        p_sd_floor=0.05,
                        var_weight=1.0,
                        ce_aux_weight=cfg_v9.ce_aux_weight,
                    )
                loss_out.total.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
                opt.step()
                ema_cache = _ema_update(ema, model, decay=0.995, _cache=ema_cache)
            except torch.cuda.OutOfMemoryError:
                oom_skips += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"[v9-obs step {step:04d}] skipped OOM heavy-frag batch (total_skips={oom_skips})", flush=True)
                continue

            if step % 100 == 0 and device.type == "cuda" and torch.cuda.memory_reserved(device) > 22 * (1024**3):
                torch.cuda.empty_cache()
            if step % 500 == 0:
                release_random()
            if step % 200 == 0 or step == args.steps:
                rec = {
                    "step": step,
                    "lr": round(opt.param_groups[0]["lr"], 6),
                    "tot": round(float(loss_out.total.item()), 4),
                    "list": round(float(loss_out.l_list.item()), 4),
                    "bilat": round(float(loss_out.l_bilat_gen.item()), 4),
                    "ce_aux": round(float(loss_out.l_ce_aux.item()), 4) if loss_out.l_ce_aux is not None else 0.0,
                    "rc_perm": round(float(loss_out.l_rcross_perm.item()), 4),
                    "duel_null": round(float(loss_out.l_duel_null.item()), 4),
                    "elapsed_s": round(time.monotonic() - t_tr0, 1),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[v9-obs {step:04d}/{args.steps}] {json.dumps(rec)}", flush=True)
    finally:
        pf.close()

    train_wall_s = time.monotonic() - t_tr0
    train_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    raw_e = {k.replace("_orig_mod.", ""): v for k, v in ema.state_dict().items()}
    ckpt_out = args.run_dir / "ema_stage2a.pt"
    save_atomic({"config": asdict(cfg_v9), "step": args.steps, "model": raw_e}, ckpt_out)
    report["train"] = {
        "wall_s": round(train_wall_s, 1),
        "ms_per_step": round(1000.0 * train_wall_s / max(1, args.steps - oom_skips), 1),
        "peak_vram_gib": round(train_peak_gib, 3),
        "oom_skips": oom_skips,
        "ckpt": str(ckpt_out),
    }
    print(f"[v9-obs] saved {ckpt_out} ({json.dumps(report['train'])})", flush=True)

    # Free training state before eval
    del model, opt, anchors, trainable_params, ema_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: In-process Fast Eval of v9-obs EMA vs v7-arch (NoRAG)
    # =========================================================================
    print("=== PHASE 2: In-process Fast Eval of v9-obs EMA (SG NP500-k64 + NP500-k128 + H1-k128) ===", flush=True)
    ema.eval()
    (args.report_dir / "v9_sg").mkdir(parents=True, exist_ok=True)
    sg_v9 = _eval_swapguard(ema, args.report_dir / "v9_sg", device, batch_queries=2, use_tta=False)
    report["v9_swapguard_k64"] = {k: v for k, v in sg_v9.items() if not k.endswith("_df")}
    print("v9-obs SG:", json.dumps(report["v9_swapguard_k64"]), flush=True)

    v9_eval: dict = {"h1_k128": {}, "np500_k128": {}}
    v9_h1_df = None
    v9_np_df = None
    for pm in (args.train_p_max, 256):
        h1_st, h1_df = _eval_panel_stats(ema, h1_lbl_b, h1_b, h1_c, h1_sp, h1_pk, device, p_max=pm, batch_queries=1)
        np_st, np_df = _eval_panel_stats(ema, np_lbl_b, np_b, np_c, np_sp, np_pk, device, p_max=pm, batch_queries=2)
        v9_eval["h1_k128"][str(pm)] = h1_st
        v9_eval["np500_k128"][str(pm)] = np_st
        if pm == args.train_p_max:
            v9_h1_df = h1_df
            v9_np_df = np_df
            h1_df.write_parquet(args.report_dir / "v9_h1_k128.parquet")
            np_df.write_parquet(args.report_dir / "v9_np500_k128.parquet")
        print(f"v9-obs p_max={pm}: H1={json.dumps(h1_st)} | NP500={json.dumps(np_st)}", flush=True)
    report["v9_eval"] = v9_eval

    assert v9_h1_df is not None and v7_h1_p160_df is not None
    assert v9_np_df is not None and v7_np_p160_df is not None
    report["bootstrap_v9_vs_v7_p160"] = {
        "h1_k128_score": _bootstrap_pair(v9_h1_df, v7_h1_p160_df, h1_lbl_b, "specuni_score"),
        "h1_k128_head1_fwd": _bootstrap_pair(v9_h1_df, v7_h1_p160_df, h1_lbl_b, "specuni_ll_fwd"),
        "np500_k128_score": _bootstrap_pair(v9_np_df, v7_np_p160_df, np_lbl_b, "specuni_score"),
        "np500_k128_head1_fwd": _bootstrap_pair(v9_np_df, v7_np_p160_df, np_lbl_b, "specuni_ll_fwd"),
    }
    report["total_elapsed_s"] = round(time.monotonic() - t_all0, 1)

    rep_path = args.report_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print("=== FINAL REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
