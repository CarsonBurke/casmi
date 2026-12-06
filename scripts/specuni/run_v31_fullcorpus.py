"""End-to-end pure-physics pipeline for `SpecUni v31-FullCorpus`.

Combines:
  1. `SpecUni`'s proven peak-to-matched-fragment-atom architecture (`use_real_frag_atoms=True`,
     `use_p2a_hit_bias=True`, Top-K `s_duel` / `PeakResidualDuel`, `Anchored Latent-CE`,
     Hybrid-DAG 256-dim `Forward-v6b` Head-1, `SpecDenoise ABC`, `edge_overflow=0`).
  2. 100% tautomer-canonical `metric_key` V4+H2-clean full-corpus `LibOpen2RecipBagSource`
     (`302.5k` clean `library_open_v2` owners / `1.75M` HR scans) + **Top-24 big-endian
     Morgan2-2048 Tanimoto hard same-formula rivals** (`80%` full-corpus + `20%` clean `s3_fit`).
  3. Two-Stage Training:
     - Stage 1 (Frozen `Forward-v6b`): Train Heads 2/3/cross-attn/duel on 80/20 full-corpus
       with `s3_perm_weight=0.40`, `recip_weight=0.35`, `tanimoto_hard_frac=0.55`.
     - Stage 2 (Gently Unfrozen `Forward-v6b`): Unfreeze `Forward-v6b` with `0.05x` LR,
       strong `L2-SP=1500.0` (matching `FragAttrScorer v1` Arm 2's `1.5 * 1e3` mean-sq scale),
       anchored generative `bilat_gen_weight=0.25`, `s3_perm_weight=0.45`, `recip_weight=0.35`.
  4. Pure `NoRAG` spectrum-structure physics (ZERO RAG, ZERO `in_library`, ZERO `pc_sids`,
     ZERO `C1 v4` priors), ready to plug into `Clean Slim-Stack Open-Support Issuer v1`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.compile_cache import grant  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import (  # noqa: E402
    ROOT,
    FastBagPacker,
    run_unified_step_from_raw,
)
from casmi.specuni.denoise import DenoiseConfig  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_swapguard,
    build_acquisition_matched_derangement,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.expanded_data import (  # noqa: E402
    DEFAULT_LIBOPEN2_TANIMOTO_HARD_DIR,
    LibOpen2RecipBagSource,
    build_libopen2_tanimoto_hard_index,
    load_v4_h2_blocked_keys,
)
from casmi.specuni.losses import (  # noqa: E402
    build_l2sp_anchors,
    build_specuni_param_groups,
    compute_specuni_loss,
)
from casmi.specuni.model import SpecUni  # noqa: E402
from casmi.specuni.train import (  # noqa: E402
    _AsyncDevicePrefetcher,
    _build_adduct_map,
    _enable_cuda_fast_math,
    _maybe_compile_model,
    _PrefetchBatches,
)
from casmi.specuni.train import main as train_main  # noqa: E402
from casmi.v8_unify.serve_specuni import _split_heavy_bags_by_frags  # noqa: E402
from scripts.specuni.run_v30_libopen2_recip_c1v4 import (  # noqa: E402
    V6B_RUN_DIR,
    _compute_z_perm_true,
    _score_w1_slices,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"
V30_S2A_CKPT = RUNS / "specuni/v30_libopen2_recip_stage2a_clean/ema_stage2a.pt"


def _count_non_finite(df: pl.DataFrame, col: str) -> int:
    s = df[col].cast(pl.Float64)
    return int((s.is_null() | (~s.is_finite())).sum())


def _overflow_remaining_total(ov: dict[str, int] | None) -> int:
    if not ov:
        return 0
    return int(ov.get("edge_overflow_remaining", 0)) + int(ov.get("hit_overflow_remaining", 0))


def _audit_sampled_batches_embargo(
    lo2: LibOpen2RecipBagSource,
    *,
    n_batches: int = 20,
    batch_bags: int = 12,
    c_max: int = 20,
    s_max: int = 4,
    tanimoto_hard_frac: float = 0.55,
    seed: int = 20261205,
) -> dict:
    """Verify ZERO V4 and ZERO H2 canonical key leaks across sampled training batches."""
    all_blocked, blk_rec = load_v4_h2_blocked_keys(ROOT)
    from casmi.specuni.expanded_data import _hash_keys_array

    blk_kh = set(_hash_keys_array(sorted(all_blocked)).tolist())
    rng = np.random.default_rng(seed)
    n_bags = 0
    n_cands = 0
    n_leaks = 0
    n_recip = 0
    for bi in range(n_batches):
        n_pairs = batch_bags // 2
        n_singles = batch_bags - 2 * n_pairs
        recip_oids = np.flatnonzero(lo2.owner_has_recip)
        for pi in range(n_pairs):
            oid = int(recip_oids[int(rng.integers(0, len(recip_oids)))])
            pair = lo2.sample_reciprocal_pair(
                oid,
                rng,
                c_max=c_max,
                s_max=s_max,
                cross_formula_prob=0.25,
                recip_group_id=bi * 100 + pi + 1,
                tanimoto_hard_frac=tanimoto_hard_frac,
            )
            if len(pair) == 2:
                n_recip += 1
            for b in pair:
                n_bags += 1
                khs = b.get("cand_khs", [])
                n_cands += len(khs)
                for kh in khs:
                    if int(kh) in blk_kh:
                        n_leaks += 1
                if int(b.get("truth_kh", 0)) in blk_kh:
                    n_leaks += 1
        for _ in range(n_singles):
            oid = int(rng.integers(0, len(lo2)))
            b = lo2.sample_bag(
                oid,
                rng,
                c_max=c_max,
                s_max=s_max,
                absent_frac=0.15,
                cross_formula_prob=0.25,
                tanimoto_hard_frac=tanimoto_hard_frac,
            )
            n_bags += 1
            khs = b.get("cand_khs", [])
            n_cands += len(khs)
            for kh in khs:
                if int(kh) in blk_kh:
                    n_leaks += 1
            if int(b.get("truth_kh", 0)) in blk_kh:
                n_leaks += 1
    if n_leaks != 0:
        raise RuntimeError(f"Sampled-batch embargo audit FAILED: n_leaks={n_leaks}!")
    return {
        "n_batches_audited": n_batches,
        "n_bags_audited": n_bags,
        "n_cands_audited": n_cands,
        "n_recip_pairs": n_recip,
        "embargo_leaks": n_leaks,
        "h2_embargo_mask_sha256": blk_rec["h2_embargo_mask_sha256"],
    }


def run_build_index(args: argparse.Namespace) -> dict:
    meta = build_libopen2_tanimoto_hard_index(
        root=ROOT,
        out_dir=args.tanimoto_hard_dir,
        k=24,
        max_db_per_formula=96,
    )
    print("[v31 build_index DONE]", json.dumps(meta, indent=2), flush=True)
    return meta


def run_profile(args: argparse.Namespace, device: torch.device) -> dict:
    """50-step GPU micro-profile + embargo batch audit + T4 FP16 heavy20 VRAM & overflow gate."""
    _enable_cuda_fast_math(device)
    t0 = time.monotonic()

    cfg = SpecUniConfig.from_v5_run_dir(
        args.v5_run_dir,
        d_cross=256,
        cross_layers=4,
        duel_axial_layers=3,
        layerscale_init=0.28,
        grad_checkpoint_layers=True,
        checkpoint_energies=True,
        p_max=160,
        use_real_frag_atoms=True,
        use_p2a_hit_bias=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_latent_ce=True,
        ce_drop_prob=0.50,
        ce_aux_weight=0.10,
        use_mass_self_cal=True,
        use_atom_peak=True,
        atom_peak_gate_init=0.05,
        use_bilat_unmatched=True,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        clean_head1_math=True,
        denoise_mode="ABC",
    )
    model = SpecUni(cfg).to(device)
    v5_ckpt = args.v5_run_dir / args.v5_ckpt_name
    model.load_forward_v5_warm_start(v5_ckpt)
    n_frozen = 0
    if bool(args.freeze_head1):
        n_frozen = model.freeze_head1(freeze_latent_ce=bool(args.freeze_latent_ce))
    _maybe_compile_model(model, enable=bool(args.compile))
    anchors = [] if bool(args.freeze_head1) else build_l2sp_anchors(model)
    opt = torch.optim.AdamW(
        build_specuni_param_groups(
            model,
            base_lr=3e-4,
            backbone_lr_scale=0.05,
            bottom_gnn_lr_scale=0.05,
            bottom_gnn_layers=3,
            cascade_lr_scale=0.05,
            weight_decay=0.02,
        ),
        fused=(device.type == "cuda"),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable))

    lo2 = LibOpen2RecipBagSource.load(
        root=ROOT,
        domain_rebalance=True,
        use_tanimoto_hard=True,
        tanimoto_hard_dir=args.tanimoto_hard_dir,
    )
    embargo_audit = _audit_sampled_batches_embargo(
        lo2,
        n_batches=20,
        batch_bags=int(args.lo2_batch_bags),
        c_max=int(args.cands),
        s_max=int(args.train_s_max),
        tanimoto_hard_frac=float(args.tanimoto_hard_frac),
        seed=int(args.seed),
    )
    print("[v31 profile embargo_audit]", json.dumps(embargo_audit), flush=True)

    lo2_add = _build_adduct_map(lo2.spectra, cfg.adducts)
    denoise_cfg = DenoiseConfig.from_mode("ABC")
    lo2_packer = FastBagPacker(lo2.store, lo2.spectra, adduct_map=lo2_add, p_max=cfg.p_max, denoise_cfg=denoise_cfg)

    B = int(args.lo2_batch_bags)
    n_pf = max(1, int(args.prefetch_workers))
    pf = _AsyncDevicePrefetcher(
        _PrefetchBatches(
            lo2_packer,
            [],
            batch_bags=B,
            c_max=int(args.cands),
            s_max=int(args.train_s_max),
            perm_b=max(2, B // 2),
            seed=int(args.seed),
            n_workers=n_pf,
            q_size=max(8, 2 * n_pf),
            pin=(device.type == "cuda"),
            libopen2_packer=lo2_packer,
            libopen2_source=lo2,
            libopen2_frac=1.0,
            libopen2_batch_bags=B,
            recip_pair_frac=0.75,
            libopen2_absent_frac=0.15,
            libopen2_cross_formula_prob=0.25,
            libopen2_tanimoto_hard_frac=float(args.tanimoto_hard_frac),
        ),
        device,
    )

    watts: list[float] = []
    sm_utils: list[float] = []
    _pw_stop = threading.Event()
    _pw_active = threading.Event()

    def _poll_gpu() -> None:
        while not _pw_stop.is_set():
            if _pw_active.is_set():
                try:
                    out_s = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                        text=True,
                        timeout=1.5,
                    ).strip().splitlines()[0]
                    p_str, u_str = [x.strip() for x in out_s.split(",")[:2]]
                    watts.append(float(p_str))
                    sm_utils.append(float(u_str))
                except Exception:
                    pass
            time.sleep(0.25)

    pw_thr = threading.Thread(target=_poll_gpu, daemon=True) if device.type == "cuda" else None
    if pw_thr is not None:
        pw_thr.start()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    step_times: list[float] = []
    wait_times: list[float] = []
    n_nan = 0
    n_steps = int(args.profile_steps)
    t_steady0: float | None = None
    try:
        for step in range(n_steps):
            if step == 10:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_steady0 = time.perf_counter()
                _pw_active.set()
            ts = time.perf_counter()
            raw, shape, meta = pf.next_batch()
            tw = time.perf_counter() - ts
            wait_times.append(tw)

            opt.zero_grad(set_to_none=True)
            b_cur = int(meta["b_right"])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
                loss_out = compute_specuni_loss(
                    out,
                    truth_idx=meta["truth_idx"][:b_cur],
                    cand_valid=meta["cand_valid"][:b_cur],
                    bag_has_truth=meta["bag_has_truth"][:b_cur],
                    active=torch.ones(b_cur, dtype=torch.bool, device=device),
                    truth_inst_mask=meta["inst_is_truth"],
                    r_cross_perm=perm_out["r_cross_perm"] if perm_out else None,
                    s_duel_perm=perm_out["s_duel_perm"] if perm_out else None,
                    A_neural_perm=perm_out["A_neural_perm"] if perm_out else None,
                    bag_spec_gate_perm=perm_out["bag_spec_gate_perm"] if perm_out else None,
                    cand_valid_perm=perm_out.get("cand_valid_perm") if perm_out else None,
                    perm_target_idx=perm_out.get("perm_target_idx") if perm_out else None,
                    l2sp_anchors=anchors,
                    l2sp_weight=0.0 if bool(args.freeze_head1) else 1500.0,
                    bilat_gen_weight=0.0 if bool(args.freeze_head1) else 0.25,
                    s3_perm_weight=0.40,
                    ce_aux_weight=0.0 if (bool(args.freeze_head1) and bool(args.freeze_latent_ce)) else cfg.ce_aux_weight,
                    recip_partner_idx=meta.get("recip_partner_idx"),
                    recip_mate_bag=meta.get("recip_mate_bag"),
                    recip_weight=0.35,
                )
            loss_out.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            dt = time.perf_counter() - ts
            step_times.append(dt)
            if step in (0, 4, 9, 19, 29, n_steps - 1):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tot_v = float(loss_out.total.item())
                if not np.isfinite(tot_v):
                    n_nan += 1
                print(
                    f"[v31 profile {step+1:02d}/{n_steps}] dt={dt*1000:.1f}ms wait={tw*1000:.2f}ms "
                    f"tot={tot_v:.4f} list={loss_out.l_list.item():.4f} "
                    f"recip={loss_out.l_recip.item() if loss_out.l_recip is not None else 0.0:.4f} "
                    f"perm={loss_out.l_rcross_perm.item():.4f}",
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_steady_total = (time.perf_counter() - t_steady0) if t_steady0 is not None else sum(step_times)
        n_steady = max(1, n_steps - 10) if t_steady0 is not None else max(1, n_steps)
    finally:
        _pw_active.clear()
        _pw_stop.set()
        if pw_thr is not None:
            pw_thr.join(timeout=2.0)
        pf.close()

    train_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    train_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
    steady_ms = 1000.0 * t_steady_total / n_steady
    steady_wait_ms = float(np.median(wait_times[10:])) * 1000.0 if len(wait_times) > 10 else float(np.mean(wait_times)) * 1000.0
    mean_w = float(np.mean(watts)) if watts else 0.0
    mean_sm = float(np.mean(sm_utils)) if sm_utils else 0.0

    # FP16 T4 VRAM check on heaviest H1-k128 and NP500-k128 bags (chunk_k=32, max_frags=120k)
    del opt, anchors, lo2, lo2_packer, pf, model
    gc.collect()
    eval_model = SpecUni(cfg).to(device)
    eval_model.load_forward_v5_warm_start(v5_ckpt)
    eval_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    inf_checks: dict = {}
    for pname, p_in_rel, p_ev_rel, bq, max_frags in (
        ("h1_heavy20_t4cap120k", "wide-donors/h1-k128-input", "eval/h1-k128", 1, 120_000),
        ("np500_heavy20_t4cap120k", "wide-donors/np500-k128-input", "eval/np500-k128", 2, 120_000),
    ):
        p_in = DATA / "tmp/iso_rag_20261125" / p_in_rel
        p_ev = DATA / "tmp/iso_unified_20261124" / p_ev_rel
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = pl.read_parquet(p_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(p_ids))
        q_cnt = cdf.group_by("bag_id").len().rename({"len": "_nc"})
        top_ids = (
            qdf.join(q_cnt, on="bag_id", how="inner")
            .with_columns(pl.col("spectra").list.len().alias("_ns"))
            .sort(["_nc", "_ns"], descending=True)
            .head(20)["bag_id"]
            .implode()
        )
        q_sub = qdf.filter(pl.col("bag_id").is_in(top_ids))
        c_sub = cdf.filter(pl.col("bag_id").is_in(top_ids))
        norm_df, heavy_chunks = _split_heavy_bags_by_frags(
            c_sub, p_in / "read-table/packed", "bag_id", max_frags_per_unit=max_frags
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ov: dict[str, int] = {}
        t_i0 = time.monotonic()
        tot_rows = 0
        tot_nan = 0
        if not norm_df.is_empty():
            df_n = score_specuni_panel(
                eval_model, q_sub, norm_df, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode="ABC", overflow_stats=ov,
            )
            tot_rows += int(df_n.height)
            tot_nan += int(df_n["specuni_score"].is_nan().sum())
        for h_ch in heavy_chunks:
            df_h = score_specuni_panel(
                eval_model, q_sub, h_ch, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=1, chunk_k=32, denoise_mode="ABC", overflow_stats=ov,
            )
            tot_rows += int(df_h.height)
            tot_nan += int(df_h["specuni_score"].is_nan().sum())
        inf_s = time.monotonic() - t_i0
        alloc_g = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res_g = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        inf_checks[pname] = {
            "bq": bq,
            "max_frags_per_unit": max_frags,
            "n_heavy_chunks": len(heavy_chunks),
            "rows": tot_rows,
            "n_nan": tot_nan,
            "peak_alloc_gib": round(alloc_g, 3),
            "peak_reserved_gib": round(res_g, 3),
            "ms_per_q": round(1000.0 * inf_s / max(1, q_sub.height), 1),
            "overflow_stats": ov,
        }

    rep = {
        "v5_run_dir": str(args.v5_run_dir),
        "n_params": int(sum(p.numel() for p in eval_model.parameters())),
        "n_frozen_params": n_frozen,
        "n_trainable_params": n_trainable,
        "freeze_head1": bool(args.freeze_head1),
        "freeze_latent_ce": bool(args.freeze_latent_ce),
        "lo2_batch_bags": B,
        "cands": int(args.cands),
        "train_s_max": int(args.train_s_max),
        "compile": bool(args.compile),
        "train_steady_ms": round(steady_ms, 1),
        "train_steady_wait_ms": round(steady_wait_ms, 3),
        "train_mean_watts": round(mean_w, 1),
        "train_mean_sm_util": round(mean_sm, 1),
        "train_peak_alloc_gib": round(train_alloc_gib, 3),
        "train_peak_reserved_gib": round(train_res_gib, 3),
        "train_n_nan": n_nan,
        "est_8k_steps_min": round(8000.0 * steady_ms / 60000.0, 1),
        "est_4k_steps_min": round(4000.0 * steady_ms / 60000.0, 1),
        "embargo_audit": embargo_audit,
        "fp16_inf_checks": inf_checks,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    args.out_work.mkdir(parents=True, exist_ok=True)
    (args.out_work / f"profile_report_B{B}_{'frozen' if args.freeze_head1 else 'unfrozen'}.json").write_text(
        json.dumps(rep, indent=2) + "\n"
    )
    print("[v31 profile REPORT]", json.dumps(rep, indent=2), flush=True)
    return rep


def run_gate(
    ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v31",
    export_issuer_dir: Path | None = None,
) -> dict:
    """Comprehensive standalone pure-physics evaluation (H1, Zero-CE H1, NP500, W1 Strict, k64 & k128 SwapGuard, T4 FP16 VRAM)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    _enable_cuda_fast_math(device)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    # 1. SwapGuard NP500-k64 (NoRAG) + per-head breakdown
    sg = _eval_swapguard(model, out_dir, device, batch_queries=4, use_tta=False, denoise_mode=dmode)
    z_perm_true = _compute_z_perm_true(sg["perm_df"], "specuni_score", "qid")
    z_perm_heads = {
        col: round(_compute_z_perm_true(sg["perm_df"], col, "qid"), 5)
        for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score")
        if col in sg["perm_df"].columns
    }
    head_k64 = {}
    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score"):
        if col in sg["right_df"].columns and col in sg["perm_df"].columns:
            head_k64[col] = {
                "right": round(mrr25_denom(sg["right_df"], "qid", "is_true", col, 500), 5),
                "perm": round(mrr25_denom(sg["perm_df"], "qid", "is_true", col, 500), 5),
                "z_perm_true": round(_compute_z_perm_true(sg["perm_df"], col, "qid"), 5),
            }
    sg_rep = {
        "right": round(float(sg["right"]), 5),
        "perm": round(float(sg["perm"]), 5),
        "median_rho": round(float(sg["median_rho"]), 5),
        "z_perm_true": round(z_perm_true, 5),
        "z_perm_heads": z_perm_heads,
        "head_k64": head_k64,
        "head1_fwd_right": round(float(sg["head1_fwd_right"]), 5),
        "head1_fwd_perm": round(float(sg["head1_fwd_perm"]), 5),
        "n_non_finite": _count_non_finite(sg["right_df"], "specuni_score") + _count_non_finite(sg["perm_df"], "specuni_score"),
        "gate_pass": bool(
            np.isfinite(sg["perm"])
            and np.isfinite(sg["median_rho"])
            and np.isfinite(z_perm_true)
            and sg["perm"] <= 0.100
            and sg["median_rho"] <= 0.100
            and z_perm_true <= 0.020
            and (_count_non_finite(sg["right_df"], "specuni_score") + _count_non_finite(sg["perm_df"], "specuni_score")) == 0
        ),
    }
    sg["right_df"].write_parquet(out_dir / f"{tag}_sg_right.parquet")
    sg["perm_df"].write_parquet(out_dir / f"{tag}_sg_perm.parquet")
    print(f"[v31 {tag} SG k64] {json.dumps(sg_rep)}", flush=True)

    # 2. H1-k128 (normal + Zero-CE) & NP500-k128 (normal + Zero-CE) + live T4 FP16 peak VRAM
    res: dict = {"tag": tag, "ckpt": str(ckpt_path), "swapguard_k64": sg_rep, "panels": {}, "t4_vram_gib": {}}
    scored: dict[str, pl.DataFrame] = {}
    for pname, p_in_rel, p_ev_rel, bq in (
        ("h1", "wide-donors/h1-k128-input", "eval/h1-k128", 1),
        ("np500", "wide-donors/np500-k128-input", "eval/np500-k128", 1),
    ):
        p_in = DATA / "tmp/iso_rag_20261125" / p_in_rel
        p_ev = DATA / "tmp/iso_unified_20261124" / p_ev_rel
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        ov: dict[str, int] = {}
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t_p0 = time.monotonic()
        df_n = score_specuni_panel(
            model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode=dmode, overflow_stats=ov,
        )
        p_wall = time.monotonic() - t_p0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res["t4_vram_gib"][pname] = {
            "peak_alloc_gib": round(peak_alloc, 3),
            "peak_reserved_gib": round(peak_res, 3),
            "ms_per_q": round(1000.0 * p_wall / max(1, lbl_b.height), 1),
        }
        df_n.write_parquet(out_dir / f"{tag}_{pname}.parquet")
        scored[pname] = df_n

        # Zero-CE check (exact intact slate, chunk_k=32)
        df_z = score_specuni_panel(
            model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode=dmode, mask_zero_ce=True,
        )
        df_z.write_parquet(out_dir / f"{tag}_{pname}_zeroce.parquet")

        n_q = lbl_b.height
        m_norag = mrr25_denom(df_n, "bag_id", "is_true", "specuni_score", n_q)
        m_zeroce = mrr25_denom(df_z, "bag_id", "is_true", "specuni_score", n_q)
        res["panels"][pname] = {
            "norag": round(m_norag, 5),
            "zeroce_norag": round(m_zeroce, 5),
            "zeroce_drop": round(m_zeroce - m_norag, 5),
            "ll_fwd": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_ll_fwd", n_q), 5),
            "r_cross": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_r_cross", n_q), 5),
            "s_duel": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_s_duel", n_q), 5),
            "n_nan": _count_non_finite(df_n, "specuni_score") + _count_non_finite(df_z, "specuni_score"),
            "overflow_stats": ov,
        }
        print(f"[v31 {tag} {pname}] {json.dumps(res['panels'][pname])} vram={res['t4_vram_gib'][pname]}", flush=True)

    # 3. k128 SwapGuard (acquisition-matched disjoint-scan derangement, NEVER naive circular shift)
    from casmi.e2s.kpack import PackedSpectra as _PackedSpectra

    np_in_sg = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev_sg = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b_sg = pl.read_parquet(np_ev_sg / "bags.parquet").filter(pl.col("variant") == "primary").sort("bag_id")
    np_lbl_c_sg = pl.read_parquet(np_ev_sg / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids_sg = np_lbl_b_sg["bag_id"].implode()
    qdf_np = pl.read_parquet(np_in_sg / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids_sg)).sort("bag_id")
    cdf_np = (
        pl.read_parquet(np_in_sg / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids_sg))
        .join(np_lbl_c_sg, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    sp_store_np = _PackedSpectra.load(np_in_sg / "read-table/spectra")
    sp_col = qdf_np["spectra"].to_list()
    dom_arr = np.asarray(sp_store_np.domain_id) if sp_store_np.domain_id is not None else None
    add_arr = np.asarray(sp_store_np.adduct_id) if sp_store_np.adduct_id is not None else None
    acq_sigs: list[tuple[int, int]] = []
    for ss in sp_col:
        s0 = int(ss[0]) if ss else -1
        d_id = int(dom_arr[s0]) if (dom_arr is not None and 0 <= s0 < len(dom_arr)) else -1
        a_id = int(add_arr[s0]) if (add_arr is not None and 0 <= s0 < len(add_arr)) else -1
        acq_sigs.append((d_id, a_id))
    tkeys_np = (
        np_lbl_b_sg["truth_key"].cast(pl.String).fill_null("").to_list()
        if "truth_key" in np_lbl_b_sg.columns and np_lbl_b_sg.height == qdf_np.height
        else None
    )
    perm_sp_col, matched_mask = build_acquisition_matched_derangement(sp_col, acq_sigs, truth_keys=tkeys_np, seed=20261205)
    qdf_np_perm = (
        qdf_np.with_columns(
            pl.Series("spectra", perm_sp_col),
            pl.Series("_matched", matched_mask),
        )
        .filter(pl.col("_matched"))
        .drop("_matched")
    )
    n_k128_total = int(qdf_np.height)
    n_k128_matched = int(qdf_np_perm.height)
    ov_k128: dict[str, int] = {}
    rhos_128: list[float] = []
    if n_k128_matched == 0:
        k128_right = float("nan")
        k128_perm = float("nan")
        k128_rho = float("nan")
        k128_z = float("nan")
        k128_nonfin = 0
    else:
        matched_ids = qdf_np_perm["bag_id"].implode()
        cdf_np_perm = cdf_np.filter(pl.col("bag_id").is_in(matched_ids))
        df_np_k128_perm = score_specuni_panel(
            model, qdf_np_perm, cdf_np_perm, np_in_sg / "read-table/spectra", np_in_sg / "read-table/packed",
            device, id_col="bag_id", batch_queries=2, chunk_k=32, denoise_mode=dmode, overflow_stats=ov_k128,
        )
        df_np_k128_right = scored["np500"].filter(pl.col("bag_id").is_in(matched_ids))
        rp_128 = df_np_k128_right.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_r")).join(
            df_np_k128_perm.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_p")), on=["bag_id", "ik14"], how="inner"
        )
        from scipy.stats import spearmanr as _spearmanr

        for _q, g in rp_128.group_by("bag_id"):
            if g.height >= 10:
                a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                if np.isfinite(a).all() and np.isfinite(b).all() and np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos_128.append(float(_spearmanr(a, b).statistic))
        k128_right = round(mrr25_denom(df_np_k128_right, "bag_id", "is_true", "specuni_score", n_k128_matched), 5)
        k128_perm = round(mrr25_denom(df_np_k128_perm, "bag_id", "is_true", "specuni_score", n_k128_matched), 5)
        k128_rho = round(float(np.median(rhos_128)), 5) if rhos_128 else float("nan")
        k128_z = round(_compute_z_perm_true(df_np_k128_perm, "specuni_score", "bag_id"), 5)
        k128_nonfin = _count_non_finite(df_np_k128_perm, "specuni_score") + _count_non_finite(df_np_k128_right, "specuni_score")
    min_k128_comp = max(10, int(0.80 * n_k128_total))
    res["swapguard_k128"] = {
        "right": k128_right,
        "perm": k128_perm,
        "median_rho": k128_rho,
        "n_total_queries": n_k128_total,
        "n_matched_queries": n_k128_matched,
        "n_comparable_queries": len(rhos_128),
        "min_comparable_required": min_k128_comp,
        "z_perm_true": k128_z,
        "n_non_finite": k128_nonfin,
        "overflow_stats": ov_k128,
        "gate_pass": bool(
            n_k128_matched > 0
            and len(rhos_128) >= min_k128_comp
            and np.isfinite(k128_right)
            and np.isfinite(k128_perm)
            and np.isfinite(k128_rho)
            and np.isfinite(k128_z)
            and k128_perm <= 0.100
            and k128_rho <= 0.100
            and k128_z <= 0.020
            and k128_nonfin == 0
            and _overflow_remaining_total(ov_k128) == 0
        ),
    }
    print(f"[v31 {tag} SG k128] {json.dumps(res['swapguard_k128'])}", flush=True)

    # 4. W1 Strict (2,736 queries) NoRAG
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    ov_w1: dict[str, int] = {}
    w1_sc = score_specuni_panel(
        model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
        device, id_col="bag_id", batch_queries=4, chunk_k=32, denoise_mode=dmode, overflow_stats=ov_w1,
    )
    w1_sc.write_parquet(out_dir / f"{tag}_w1.parquet")
    w1_sl, _ = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "ll_fwd": w1_fwd_sl,
        "n_nan": _count_non_finite(w1_sc, "specuni_score"),
        "overflow_stats": ov_w1,
    }
    print(f"[v31 {tag} w1] norag={json.dumps(w1_sl)} ll_fwd={json.dumps(w1_fwd_sl)}", flush=True)

    # 5. Optional Clean Slim-Stack Open-Support Issuer v1 plug-in parquet export
    if export_issuer_dir is not None:
        export_issuer_dir.mkdir(parents=True, exist_ok=True)
        col_map = {
            "specuni_score": "su31_score",
            "specuni_ll_fwd": "su31_ll_fwd",
            "specuni_r_cross": "su31_r_cross",
            "specuni_s_duel": "su31_s_duel",
        }

        def _export_one(df_in: pl.DataFrame, out_name: str, qid_col: str = "qid") -> None:
            qcol = qid_col if qid_col in df_in.columns else "bag_id"
            keep = [pl.col(qcol).cast(pl.Int64).alias("qid")]
            if "metric_key" in df_in.columns:
                keep.append(pl.col("metric_key").cast(pl.String))
            if "ik14" in df_in.columns:
                keep.append(pl.col("ik14").cast(pl.String))
            for src_c, dst_c in col_map.items():
                if src_c in df_in.columns:
                    keep.append(pl.col(src_c).cast(pl.Float64).alias(dst_c))
            df_in.select(keep).write_parquet(export_issuer_dir / out_name)

        _export_one(w1_sc, "w1.parquet", qid_col="qid")
        _export_one(scored["h1"], "h1.parquet", qid_col="qid")
        _export_one(scored["np500"], "np500.parquet", qid_col="qid")
        _export_one(sg["right_df"], "sg_right.parquet", qid_col="qid")
        _export_one(sg["perm_df"], "sg_perm.parquet", qid_col="qid")
        res["export_issuer_dir"] = str(export_issuer_dir)
        print(f"[v31 {tag}] Exported Clean Slim-Stack Issuer plug-in parquets to {export_issuer_dir}", flush=True)

    # 6. Paired comparison vs v30 clean baseline if parquets exist
    v30_dir = DATA / "tmp/specuni_v30_libopen2_recip_c1v4_20261205/gate_v30_s2a_clean"
    if (v30_dir / "v30_s2a_clean_h1.parquet").is_file():
        res["vs_v30"] = {}
        for pn, ev_rel, v30_fn in (
            ("h1", "eval/h1-k128", "v30_s2a_clean_h1.parquet"),
            ("np500", "eval/np500-k128", "v30_s2a_clean_np500.parquet"),
        ):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored[pn]
            db = pl.read_parquet(v30_dir / v30_fn)
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v30"][pn] = {
                "v31": round(float(ma.mean()), 5),
                "v30": round(float(mb.mean()), 5),
                "boot": paired_family_bootstrap(ma, mb, fams),
            }

    all_n_nan = sum(int(res["panels"][p]["n_nan"]) for p in ("h1", "np500", "w1"))
    all_ov_rem = sum(_overflow_remaining_total(res["panels"][p].get("overflow_stats")) for p in ("h1", "np500", "w1"))
    res["overall_gate_pass"] = bool(
        sg_rep["gate_pass"]
        and res["swapguard_k128"]["gate_pass"]
        and all_n_nan == 0
        and all_ov_rem == 0
        and abs(res["panels"]["h1"]["zeroce_drop"]) <= 0.005
        and res["panels"]["h1"]["norag"] > 0.31110
        and res["panels"]["w1"]["norag"]["strict_2736"] > 0.39438
        and res["panels"]["np500"]["norag"] > 0.62646
    )
    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v31 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni v31-FullCorpus driver")
    ap.add_argument(
        "--stages",
        type=str,
        required=True,
        help="Comma-separated stages: build_index,profile,stage1,stage2,gate",
    )
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--tanimoto-hard-dir", type=Path, default=ROOT / DEFAULT_LIBOPEN2_TANIMOTO_HARD_DIR)
    ap.add_argument("--tanimoto-hard-frac", type=float, default=0.55)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v31_fullcorpus_20261205")
    ap.add_argument("--s1-dir", type=Path, default=RUNS / "specuni/v31_fullcorpus_stage1")
    ap.add_argument("--s2-dir", type=Path, default=RUNS / "specuni/v31_fullcorpus_stage2")
    ap.add_argument("--gate-ckpt", type=Path, default=None)
    ap.add_argument("--gate-tag", type=str, default="v31")
    ap.add_argument("--export-issuer-dir", type=Path, default=None)
    ap.add_argument("--s1-steps", type=int, default=8000)
    ap.add_argument("--s2-steps", type=int, default=4000)
    ap.add_argument("--batch-bags", type=int, default=14)
    ap.add_argument("--lo2-batch-bags", type=int, default=14)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--train-s-max", type=int, default=4)
    ap.add_argument("--lo2-frac", type=float, default=0.80)
    ap.add_argument("--recip-pair-frac", type=float, default=0.75)
    ap.add_argument("--recip-weight", type=float, default=0.35)
    ap.add_argument("--s1-perm-weight", type=float, default=0.40)
    ap.add_argument("--s2-perm-weight", type=float, default=0.45)
    ap.add_argument("--s2-lr", type=float, default=1.5e-4)
    ap.add_argument("--s2-l2sp-weight", type=float, default=1500.0)
    ap.add_argument("--s2-bilat-gen-weight", type=float, default=0.25)
    ap.add_argument("--prefetch-workers", type=int, default=min(4, max(2, grant())))
    ap.add_argument("--profile-steps", type=int, default=50)
    ap.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--freeze-latent-ce", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if st == "build_index":
            run_build_index(args)
        elif st == "profile":
            run_profile(args, device)
        elif st == "stage1":
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(args.s1_dir),
                    "--v5-run-dir", str(args.v5_run_dir),
                    "--v5-ckpt-name", str(args.v5_ckpt_name),
                    "--h2-embargo-filter",
                    "--libopen2-recip-data",
                    "--libopen2-recip-frac", str(args.lo2_frac),
                    "--libopen2-batch-bags", str(args.lo2_batch_bags),
                    "--libopen2-tanimoto-hard",
                    "--libopen2-tanimoto-hard-frac", str(args.tanimoto_hard_frac),
                    "--libopen2-tanimoto-hard-dir", str(args.tanimoto_hard_dir),
                    "--libopen2-cross-formula-prob", "0.25",
                    "--libopen2-absent-frac", "0.15",
                    "--recip-pair-frac", str(args.recip_pair_frac),
                    "--recip-weight", str(args.recip_weight),
                    "--batch-bags", str(args.batch_bags),
                    "--cands", str(args.cands),
                    "--train-s-max", str(args.train_s_max),
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--use-real-frag-atoms",
                    "--use-nl-pair-bias",
                    "--use-nl-triangle",
                    "--use-attn-pooling",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.50",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-bilat-unmatched",
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--clean-head1-math",
                    "--denoise-mode", "ABC",
                    "--domain-rebalance",
                    "--no-grad-checkpoint-layers",
                    "--freeze-head1",
                    "--freeze-latent-ce",
                    "--lr", "3e-4",
                    "--l2sp-weight", "0.0",
                    "--bilat-gen-weight", "0.0",
                    "--s3-perm-weight", str(args.s1_perm_weight),
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "1200",
                    "--total-steps", str(args.s1_steps),
                    "--wall-budget-s", "0",
                    "--warmup-steps", "400",
                    "--prefetch-workers", str(args.prefetch_workers),
                    "--compile" if args.compile else "--no-compile",
                    "--seed", str(args.seed),
                ]
            )
        elif st == "stage2":
            s1_ema = args.s1_dir / "ema_stage2a.pt"
            if not s1_ema.is_file():
                raise FileNotFoundError(f"Missing Stage-1 EMA checkpoint: {s1_ema}")
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(args.s2_dir),
                    "--init-ckpt", str(s1_ema),
                    "--v5-run-dir", str(args.v5_run_dir),
                    "--v5-ckpt-name", str(args.v5_ckpt_name),
                    "--h2-embargo-filter",
                    "--libopen2-recip-data",
                    "--libopen2-recip-frac", str(args.lo2_frac),
                    "--libopen2-batch-bags", str(args.lo2_batch_bags),
                    "--libopen2-tanimoto-hard",
                    "--libopen2-tanimoto-hard-frac", str(args.tanimoto_hard_frac),
                    "--libopen2-tanimoto-hard-dir", str(args.tanimoto_hard_dir),
                    "--libopen2-cross-formula-prob", "0.25",
                    "--libopen2-absent-frac", "0.15",
                    "--recip-pair-frac", str(args.recip_pair_frac),
                    "--recip-weight", str(args.recip_weight),
                    "--batch-bags", str(args.batch_bags),
                    "--cands", str(args.cands),
                    "--train-s-max", str(args.train_s_max),
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--use-real-frag-atoms",
                    "--use-nl-pair-bias",
                    "--use-nl-triangle",
                    "--use-attn-pooling",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.50",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-bilat-unmatched",
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--clean-head1-math",
                    "--denoise-mode", "ABC",
                    "--domain-rebalance",
                    "--no-freeze-head1",
                    "--freeze-latent-ce",
                    "--lr", str(args.s2_lr),
                    "--backbone-lr-scale", "0.05",
                    "--bottom-gnn-lr-scale", "0.05",
                    "--bottom-gnn-layers", "3",
                    "--cascade-lr-scale", "0.05",
                    "--l2sp-weight", str(args.s2_l2sp_weight),
                    "--bilat-gen-weight", str(args.s2_bilat_gen_weight),
                    "--s3-perm-weight", str(args.s2_perm_weight),
                    "--perm-ramp-start", "0",
                    "--perm-ramp-steps", "200",
                    "--total-steps", str(args.s2_steps),
                    "--wall-budget-s", "0",
                    "--warmup-steps", "200",
                    "--prefetch-workers", str(args.prefetch_workers),
                    "--compile" if args.compile else "--no-compile",
                    "--seed", str(args.seed + 1000),
                ]
            )
        elif st == "gate":
            ckpt = args.gate_ckpt or (args.s2_dir / "ema_stage2a.pt")
            run_gate(
                ckpt,
                args.out_work / f"gate_{args.gate_tag}",
                device,
                tag=args.gate_tag,
                export_issuer_dir=args.export_issuer_dir,
            )
        else:
            raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
