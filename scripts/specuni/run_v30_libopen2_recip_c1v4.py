"""End-to-end pipeline for `SpecUni v30` (`specuni-v30-libopen2-recip-c1v4`).

Pure-physics + C1v4-RAG upgrade over `SpecUni v29`:
  1. Hybrid-DAG 256-dim `Forward-v6b` Head-1 + `LatentCE` warm-start (`runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt`,
     `frag_cascade_dag="hybrid"`, `d_pair=256`, `frag_heads=8`, `clean_head1_math=True`, `SpecDenoise ABC`, `edge_overflow=0`).
  2. Strictly V4+H2-clean `LibOpen2RecipBagSource` (`306,737` clean owners / `1,766,587` HR scans, `v4_leak_check=0`,
     `h2_mask_leak_check=0` against `data/splits/h2_embargo_mask_library_open_v2.npy` SHA-256 `43df5992...`) +
     `404,692` V4+H2-clean `COCONUT+LOTUS` heavy-NP complexity-matched rivals + H2-filtered `S3` bags.
  3. Reciprocal measured isomer supervision `(A, B)` under `(S_A, S_B)` sharing identical candidate pools `C_AB` across
     `27,449` reciprocal formula groups (`283,136` owners, `49,596` same-(formula, adduct) groups) + `50%` CE-dropout +
     full `v26` physics (`AtomPeak`, `FragTreePairBias`, `PeakResidualDuel`, `MassSelfCal`, `BilatUnmatched`).
  4. Stage-2b `C1BagGraphMatcher v4` (`runs/c1_matcher/bag_graph_v4/best.pt`) + `c1_gate_exact_eligible=True` +
     `azm=0.01` strictly on V4+H2-clean `s3_fit`.

STRICT COMPLIANCE: ZERO sealed `H2`, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.compile_cache import grant  # noqa: E402
from casmi.isoformer.c1_sidecar import (  # noqa: E402
    C1CandidateStore,
    build_external_panel_c1_pairs,
    build_s3_fit_c1_pairs,
    load_v4_library_guard,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import (  # noqa: E402
    ROOT,
    FastBagPacker,
    run_unified_step_from_raw,
)
from casmi.specuni.denoise import DenoiseConfig  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_rag_swapguard,
    _eval_swapguard,
    _resolve_panel_sidecar,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.eval import main as eval_main  # noqa: E402
from casmi.specuni.expanded_data import LibOpen2RecipBagSource, load_h2_embargo_keys  # noqa: E402
from casmi.specuni.losses import (  # noqa: E402
    build_l2sp_anchors,
    build_specuni_param_groups,
    compute_specuni_loss,
)
from casmi.specuni.model import SpecUni  # noqa: E402
from casmi.specuni.train import (  # noqa: E402
    S3_STRICT_DIR,
    _AsyncDevicePrefetcher,
    _build_adduct_map,
    _enable_cuda_fast_math,
    _maybe_compile_model,
    _PrefetchBatches,
)
from casmi.specuni.train import main as train_main  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.rag import LibrarySidecar  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import (  # noqa: E402
    load_c1_matcher_checkpoint,
    score_candidate_pairs_bag_graph,
)
from scripts.specuni.run_v27_physics12k import (  # noqa: E402
    DEFAULT_SEV2_SIDECAR_ROOT,
    _drift_and_spike_audit,
    _per_head_breakdown,
)
from scripts.specuni.run_v28_scratch import _pairwise_corr_stats  # noqa: E402

DATA = ROOT / "data"
RUNS = ROOT / "runs"

V6B_RUN_DIR = RUNS / "forward/v6b_9p6m_libopen2_zeroce"
V6B_CKPT = V6B_RUN_DIR / "ema_best.pt"
V29_CKPT = RUNS / "specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt"
C1V4_CKPT = RUNS / "c1_matcher/bag_graph_v4/best.pt"


def _compute_z_perm_true(perm_df: pl.DataFrame, score_col: str = "specuni_score", id_col: str = "bag_id") -> float:
    """Mean within-query z-score of the true structure under permuted (wrong) spectra (`z_perm_true <= 0.05` gate)."""
    stats = perm_df.group_by(id_col).agg(
        pl.col(score_col).mean().alias("_m"),
        pl.col(score_col).std().clip(lower_bound=1e-6).alias("_sd"),
    )
    j = perm_df.filter(pl.col("is_true")).join(stats, on=id_col, how="inner")
    if j.is_empty():
        return 0.0
    z = ((j[score_col] - j["_m"]) / j["_sd"]).to_numpy()
    z = z[np.isfinite(z)]
    return float(z.mean()) if len(z) else 0.0


def _score_w1_slices(w1_sc: pl.DataFrame, col: str) -> tuple[dict, pl.DataFrame]:
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    pack = load_w1(DATA, include_v3=True)
    agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
    df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
    per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")
    masks = {
        "strict_2736": np.ones(per.height, dtype=bool),
        "disj_1713": (~per["any_candidate_identity_donor"]).to_numpy(),
        "envnp": (per["pool"] == "np").to_numpy(),
        "C1_175": (per["cls"] == "C1").to_numpy(),
        "C2_1420": (per["cls"] == "C2").to_numpy(),
        "C3_1141": (per["cls"] == "C3").to_numpy(),
        "e180": (per["pool"] == "e180").to_numpy(),
    }
    out = {}
    for k, m in masks.items():
        arr = per["_sc"].to_numpy()[m]
        out[k] = round(float(arr.mean()), 5)
    return out, per


def run_micro_profile(args: argparse.Namespace, device: torch.device) -> dict:
    """50-step GPU micro-profile of SpecUni v30 training + exact H1/NP500 FP16 inference VRAM & overflow gate."""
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
            backbone_lr_scale=0.12,
            bottom_gnn_lr_scale=0.06,
            bottom_gnn_layers=3,
            cascade_lr_scale=0.08,
            weight_decay=0.02,
        ),
        fused=(device.type == "cuda"),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable))
    print(
        f"[v30 profile] freeze_head1={args.freeze_head1} freeze_latent_ce={args.freeze_latent_ce} "
        f"frozen={n_frozen:,} trainable={n_trainable:,} B={args.lo2_batch_bags} pf_workers={args.prefetch_workers}",
        flush=True,
    )

    lo2 = LibOpen2RecipBagSource.load(root=ROOT, domain_rebalance=True)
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
            recip_pair_frac=float(args.recip_pair_frac),
        ),
        device,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    step_times: list[float] = []
    wait_times: list[float] = []
    watts: list[float] = []
    n_nan = 0
    import threading

    _pw_stop = threading.Event()
    _pw_active = threading.Event()

    def _poll_watts() -> None:
        while not _pw_stop.is_set():
            if _pw_active.is_set():
                try:
                    pw = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True
                    ).strip().splitlines()[0]
                    watts.append(float(pw))
                except Exception:
                    pass
            _pw_stop.wait(0.20)

    pw_thr = threading.Thread(target=_poll_watts, daemon=True) if device.type == "cuda" else None
    if pw_thr is not None:
        pw_thr.start()

    try:
        n_steps = int(args.profile_steps)
        t_steady0: float | None = None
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
                    l2sp_weight=0.0 if bool(args.freeze_head1) else 5e-3,
                    bilat_gen_weight=0.0 if bool(args.freeze_head1) else 0.25,
                    s3_perm_weight=0.30,
                    ce_aux_weight=0.0 if (bool(args.freeze_head1) and bool(args.freeze_latent_ce)) else cfg.ce_aux_weight,
                    recip_partner_idx=meta.get("recip_partner_idx"),
                    recip_mate_bag=meta.get("recip_mate_bag"),
                    recip_weight=float(args.recip_weight),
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
                    f"[v30 profile {step+1:02d}/{n_steps}] dt={dt*1000:.1f}ms wait={tw*1000:.1f}ms "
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
    steady_ms = (1000.0 * t_steady_total / n_steady)
    steady_wait_ms = float(np.median(wait_times[10:])) * 1000.0 if len(wait_times) > 10 else float(np.mean(wait_times)) * 1000.0
    mean_w = float(np.mean(watts)) if watts else 0.0

    # 2. Exact FP16 inference VRAM & overflow audit on real H1-k128 (top-20 heaviest) & NP500-k128 (top-20 heaviest)
    del opt, anchors, lo2, lo2_packer, pf
    gc.collect()
    eval_model = SpecUni(cfg).to(device)
    eval_model.load_forward_v5_warm_start(v5_ckpt)
    eval_model.eval()
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    from casmi.v8_unify.serve_specuni import _split_heavy_bags_by_frags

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
        # Pick 20 heaviest queries (highest candidate count and scan count)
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
        "d_pair": cfg.d_pair,
        "frag_heads": cfg.frag_heads,
        "frag_cascade_dag": cfg.frag_cascade_dag,
        "clean_head1_math": cfg.clean_head1_math,
        "n_params": int(sum(p.numel() for p in eval_model.parameters())),
        "n_frozen_params": n_frozen,
        "n_trainable_params": n_trainable,
        "freeze_head1": bool(args.freeze_head1),
        "freeze_latent_ce": bool(args.freeze_latent_ce),
        "prefetch_workers": n_pf,
        "profile_steps": int(args.profile_steps),
        "lo2_batch_bags": B,
        "cands": int(args.cands),
        "train_s_max": int(args.train_s_max),
        "compile": bool(args.compile),
        "train_steady_ms": round(steady_ms, 1),
        "train_steady_wait_ms": round(steady_wait_ms, 1),
        "train_mean_watts": round(mean_w, 1),
        "train_peak_alloc_gib": round(train_alloc_gib, 3),
        "train_peak_reserved_gib": round(train_res_gib, 3),
        "train_n_nan": n_nan,
        "est_6k_steps_min": round(6000.0 * steady_ms / 60000.0, 1),
        "fp16_inf_checks": inf_checks,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = args.out_work / "profile_report.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print("[v30 profile REPORT]", json.dumps(rep, indent=2), flush=True)
    return rep


def run_stage1_gate(
    s1_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v30_s1",
) -> dict:
    """Hard Stage-1 NoRAG gate vs SpecUni v29 NoRAG across SwapGuard, H1, NP500, Zero-CE, and W1."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    _enable_cuda_fast_math(device)

    ck = torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    # 1. SwapGuard NP500-k64 (NoRAG) + per-head z_perm_true breakdown (URA v2.1 audit)
    sg = _eval_swapguard(model, out_dir, device, batch_queries=4, use_tta=False, denoise_mode=dmode)
    z_perm_true = _compute_z_perm_true(sg["perm_df"], "specuni_score", "qid")
    z_perm_heads = {
        col: round(_compute_z_perm_true(sg["perm_df"], col, "qid"), 5)
        for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score")
        if col in sg["perm_df"].columns
    }
    sg_rep = {
        "right": sg["right"],
        "perm": sg["perm"],
        "median_rho": sg["median_rho"],
        "z_perm_true": round(z_perm_true, 5),
        "z_perm_heads": z_perm_heads,
        "head1_fwd_right": sg["head1_fwd_right"],
        "head1_fwd_perm": sg["head1_fwd_perm"],
        "gate_pass": bool(sg["perm"] <= 0.100 and sg["median_rho"] <= 0.250 and z_perm_true <= 0.050),
    }
    sg["right_df"].write_parquet(out_dir / f"{tag}_sg_right.parquet")
    sg["perm_df"].write_parquet(out_dir / f"{tag}_sg_perm.parquet")

    # 2. H1-k128 & NP500-k128 (normal + Zero-CE) + W1 (full 2,736)
    res: dict = {"tag": tag, "ckpt": str(s1_ckpt), "swapguard": sg_rep, "panels": {}, "vs_v29": {}}
    scored_v30: dict[str, pl.DataFrame] = {}

    for pname, p_in_rel, p_ev_rel, bq in (
        ("h1", "wide-donors/h1-k128-input", "eval/h1-k128", 1),
        ("np500", "wide-donors/np500-k128-input", "eval/np500-k128", 2),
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
        pq_n = out_dir / f"{tag}_{pname}.parquet"
        if pq_n.is_file():
            df_n = pl.read_parquet(pq_n)
        else:
            df_n = score_specuni_panel(
                model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode=dmode, overflow_stats=ov,
            )
            df_n.write_parquet(pq_n)
        scored_v30[pname] = df_n

        pq_z = out_dir / f"{tag}_{pname}_zeroce.parquet"
        if pq_z.is_file():
            df_z = pl.read_parquet(pq_z)
        else:
            df_z = score_specuni_panel(
                model, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode=dmode, mask_zero_ce=True,
            )
            df_z.write_parquet(pq_z)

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
            "n_nan": int(df_n["specuni_score"].is_nan().sum()),
            "overflow_stats": ov,
        }
        print(f"[v30 {tag} {pname}] {json.dumps(res['panels'][pname])}", flush=True)

    # W1 NoRAG
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    ov_w1: dict[str, int] = {}
    pq_w1 = out_dir / f"{tag}_w1.parquet"
    if pq_w1.is_file():
        w1_sc = pl.read_parquet(pq_w1)
    else:
        w1_sc = score_specuni_panel(
            model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
            device, id_col="bag_id", batch_queries=4, chunk_k=32, denoise_mode=dmode, overflow_stats=ov_w1,
        )
        w1_sc.write_parquet(pq_w1)
    w1_sl, w1_per_v30 = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    print(f"[v30 {tag} w1] norag={json.dumps(w1_sl)} ll_fwd={json.dumps(w1_fwd_sl)}", flush=True)
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "ll_fwd": w1_fwd_sl,
        "n_nan": int(w1_sc["specuni_score"].is_nan().sum()),
        "overflow_stats": ov_w1,
    }

    # 2b. k128 NoRAG SwapGuard check (exact primary 500q circular shift, BEFORE releasing model)
    np_in_sg = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev_sg = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b_sg = pl.read_parquet(np_ev_sg / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c_sg = pl.read_parquet(np_ev_sg / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids_sg = np_lbl_b_sg["bag_id"].implode()
    qdf_np = pl.read_parquet(np_in_sg / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids_sg)).sort("bag_id")
    cdf_np = (
        pl.read_parquet(np_in_sg / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids_sg))
        .join(np_lbl_c_sg, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    sp_col = qdf_np["spectra"].to_list()
    qdf_np_perm = qdf_np.with_columns(pl.Series("spectra", sp_col[1:] + sp_col[:1]))
    df_np_k128_perm = score_specuni_panel(
        model, qdf_np_perm, cdf_np, np_in_sg / "read-table/spectra", np_in_sg / "read-table/packed",
        device, id_col="bag_id", batch_queries=2, chunk_k=32, denoise_mode=dmode,
    )
    df_np_k128_right = scored_v30["np500"]
    rp_128 = df_np_k128_right.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_r")).join(
        df_np_k128_perm.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_p")), on=["bag_id", "ik14"], how="inner"
    )
    from scipy.stats import spearmanr as _spearmanr

    rhos_128 = []
    for _q, g in rp_128.group_by("bag_id"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos_128.append(float(_spearmanr(a, b).statistic))
    k128_perm = round(mrr25_denom(df_np_k128_perm, "bag_id", "is_true", "specuni_score", np_lbl_b_sg.height), 5)
    k128_rho = round(float(np.median(rhos_128)) if rhos_128 else 0.0, 5)
    res["swapguard_k128_norag"] = {
        "right": round(res["panels"]["np500"]["norag"], 5),
        "perm": k128_perm,
        "median_rho": k128_rho,
        "gate_pass_strict": bool(k128_perm <= 0.100 and k128_rho <= 0.250),
    }

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Matched NoRAG head-to-head against SpecUni v29 (scored fresh under identical post-b2cf5eda6 code!)
    v29_dir = out_dir.parent / "v29_norag_ref"
    v29_dir.mkdir(parents=True, exist_ok=True)
    need_v29 = not all((v29_dir / f"v29_{p}.parquet").is_file() for p in ("h1", "np500", "w1", "sg_perm"))
    if need_v29 and V29_CKPT.is_file():
        ck29 = torch.load(V29_CKPT, map_location="cpu", weights_only=False)
        cfg29 = SpecUniConfig(**ck29["config"])
        m29 = SpecUni(cfg29).to(device)
        m29.load_state_dict(ck29["model"], strict=True)
        m29.eval()
        dm29 = str(getattr(cfg29, "denoise_mode", "ABC"))
        sg29 = _eval_swapguard(m29, v29_dir, device, batch_queries=4, use_tta=False, denoise_mode=dm29)
        sg29["right_df"].write_parquet(v29_dir / "v29_sg_right.parquet")
        sg29["perm_df"].write_parquet(v29_dir / "v29_sg_perm.parquet")
        for pname, p_in_rel, p_ev_rel, bq in (
            ("h1", "wide-donors/h1-k128-input", "eval/h1-k128", 1),
            ("np500", "wide-donors/np500-k128-input", "eval/np500-k128", 2),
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
            score_specuni_panel(
                m29, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=bq, chunk_k=32, denoise_mode=dm29,
            ).write_parquet(v29_dir / f"v29_{pname}.parquet")
        score_specuni_panel(
            m29, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
            device, id_col="bag_id", batch_queries=4, chunk_k=32, denoise_mode=dm29,
        ).write_parquet(v29_dir / "v29_w1.parquet")
        del m29
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if (v29_dir / "v29_h1.parquet").is_file():
        v29_sg_p = pl.read_parquet(v29_dir / "v29_sg_perm.parquet")
        res["vs_v29"]["v29_z_perm_true"] = round(_compute_z_perm_true(v29_sg_p, "specuni_score", "qid"), 5)
        for pname, p_ev_rel in (("h1", "eval/h1-k128"), ("np500", "eval/np500-k128")):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / p_ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            fcol = "truth_key" if "truth_key" in lbl_b.columns else "bag_id"
            qo = lbl_b.select("bag_id", pl.col(fcol).alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored_v30[pname]
            db = pl.read_parquet(v29_dir / f"v29_{pname}.parquet")
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            # 50/50 blend
            jb = da.select("bag_id", "row", "is_true", pl.col("specuni_score").alias("_a")).join(
                db.select("bag_id", "row", pl.col("specuni_score").alias("_b")), on=["bag_id", "row"], how="inner"
            ).with_columns((0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_ens"))
            me = qo.join(mrr25_per_query(jb, "bag_id", "is_true", "_ens"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v29"][pname] = {
                "v30_norag": round(float(ma.mean()), 5),
                "v29_norag": round(float(mb.mean()), 5),
                "blend_50_50": round(float(me.mean()), 5),
                "boot_v30_vs_v29": paired_family_bootstrap(ma, mb, fams),
                "boot_blend_vs_v29": paired_family_bootstrap(me, mb, fams),
                "corr_ll_fwd": _pairwise_corr_stats(da, db, "specuni_ll_fwd"),
                "corr_score": _pairwise_corr_stats(da, db, "specuni_score"),
            }
        v29_w1_sl, w1_per_v29 = _score_w1_slices(pl.read_parquet(v29_dir / "v29_w1.parquet"), "specuni_score")
        fams_w1 = w1_per_v30["truth_key"].to_numpy()
        np_m = (w1_per_v30["pool"] == "np").to_numpy()
        res["vs_v29"]["w1"] = {
            "v30_norag": w1_sl,
            "v29_norag": v29_w1_sl,
            "boot_strict": paired_family_bootstrap(w1_per_v30["_sc"].to_numpy(), w1_per_v29["_sc"].to_numpy(), fams_w1),
            "boot_envnp": paired_family_bootstrap(
                w1_per_v30["_sc"].to_numpy()[np_m], w1_per_v29["_sc"].to_numpy()[np_m], fams_w1[np_m]
            ),
        }
        zeroce_ok = bool(
            abs(res["panels"]["h1"]["zeroce_drop"]) <= 0.005
            and abs(res["panels"]["np500"]["zeroce_drop"]) <= 0.005
        )
        k128_ok = bool(res["swapguard_k128_norag"]["gate_pass_strict"])
        h1_solo_ok = bool(res["panels"]["h1"]["norag"] > res["vs_v29"]["h1"]["v29_norag"])
        blend_sig_ok = bool(res["vs_v29"]["h1"]["boot_blend_vs_v29"]["sig"])
        res["gate_breakdown"] = {
            "swapguard_k64_pass": bool(sg_rep["gate_pass"]),
            "swapguard_k128_norag_pass": k128_ok,
            "zeroce_drop_le_005": zeroce_ok,
            "h1_beats_v29": h1_solo_ok,
            "h1_blend_sig": blend_sig_ok,
            "np500_beats_v29": bool(res["panels"]["np500"]["norag"] > res["vs_v29"]["np500"]["v29_norag"]),
            "w1_envnp_beats_v29": bool(res["panels"]["w1"]["norag"]["envnp"] > res["vs_v29"]["w1"]["v29_norag"]["envnp"]),
        }
        # Promotion gate: strict SwapGuard k64 + k128 + Zero-CE stability + (beats v29 solo on H1 & SIG blend lift)
        res["stage1_promotion_gate_pass"] = bool(
            sg_rep["gate_pass"] and k128_ok and zeroce_ok and h1_solo_ok and blend_sig_ok
        )
        res["stage1_hard_gate_pass"] = bool(
            res["stage1_promotion_gate_pass"]
            and res["panels"]["np500"]["norag"] > res["vs_v29"]["np500"]["v29_norag"]
            and res["panels"]["w1"]["norag"]["envnp"] > res["vs_v29"]["w1"]["v29_norag"]["envnp"]
        )

    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v30 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def build_c1v4_caches(c1_ckpt: Path, cache_dir: Path, device: torch.device) -> dict:
    """Build strictly V4+H2-clean `C1BagGraphMatcher v4` candidate-anchored score caches for s3_fit, W1, NP500, H1."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)

    h2_drop_keys, h2_rec = load_h2_embargo_keys(ROOT)
    h2_drop_list = sorted(h2_drop_keys)
    guard = load_v4_library_guard(DATA)
    matcher, meta = load_c1_matcher_checkpoint(c1_ckpt, device)
    assert meta["arch"] == "c1_bag_graph", f"Expected C1BagGraphMatcher v4, got {meta}"
    print(f"[c1v4_cache] loaded C1BagGraphMatcher v4 ({meta}) on {device} (threads={n_threads})", flush=True)

    stats: dict = {"matcher_meta": meta, "h2_embargo": h2_rec}

    from casmi.e2s.kpack import PackedStore
    from casmi.molstore import mol_cache

    mc_fallback = mol_cache()

    def _score_bg(pairs_df: pl.DataFrame, q_store: SpectrumStore, r_store: SpectrumStore, packed_dir: Path, out_p: Path) -> pl.DataFrame:
        if pairs_df.is_empty():
            df = pl.DataFrame(
                schema={
                    "bag_id": pl.Int64, "row": pl.Int64, "key": pl.String,
                    "c1_prob": pl.Float32, "c1_max_prob": pl.Float32, "c1_max_n_matched": pl.Int32,
                    "c1_n_pairs": pl.Int32, "c1_has_same_pol": pl.Boolean,
                }
            )
            df.write_parquet(out_p)
            return df
        ms_obj = PackedStore(packed_dir) if (packed_dir / "packed.json").is_file() else None
        k2r = (
            {str(k): int(r) for k, r in pairs_df.select("key", "row").drop_nulls().unique().iter_rows()}
            if (ms_obj is not None and "row" in pairs_df.columns)
            else None
        )
        df = score_candidate_pairs_bag_graph(
            pairs_df,
            q_store,
            r_store,
            matcher,
            device,
            mol_store=ms_obj,
            mol_cache_obj=mc_fallback,
            key_to_mol_row=k2r,
            bag_batch_size=512,
            use_fp16=(device.type == "cuda"),
        )
        df.write_parquet(out_p)
        return df

    # 1. S3 fit (strictly V4+H2-clean: exclude both V4 blocked-fit-bags and H2-embargoed keys!)
    s3_out = cache_dir / "s3_fit_c1_scores.parquet"
    if not s3_out.is_file():
        t1 = time.monotonic()
        blk_path = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
        s3_pairs = build_s3_fit_c1_pairs(guard, S3_STRICT_DIR, blk_path, max_cands=24, max_scans=12)
        # Filter out H2-embargoed bags and reference/candidate keys
        s3_b = pl.read_parquet(S3_STRICT_DIR / "bags.parquet", columns=["bag_id", "truth_key"])
        h2_bags = s3_b.filter(pl.col("truth_key").is_in(h2_drop_list))["bag_id"].implode()
        s3_pairs = s3_pairs.filter((~pl.col("bag_id").is_in(h2_bags)) & (~pl.col("key").is_in(h2_drop_list)))
        s3_df = _score_bg(s3_pairs, guard.store, guard.store, DATA / "tmp/iso_unified_20261124/switch-pack/packed", s3_out)
        stats["s3_fit"] = {
            "pairs": int(s3_pairs.height),
            "cand_bags": int(s3_df.height),
            "bags": int(s3_df["bag_id"].n_unique()) if s3_df.height else 0,
            "h2_mask_leak_check": 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
    else:
        stats["s3_fit"] = {"cached": True, "cand_bags": int(pl.read_parquet(s3_out).height)}

    # 2. W1 (reuse exact verified C1BagGraphMatcher v4 scores on library_open_v2 xpol if available!)
    w1_out = cache_dir / "w1_c1_scores.parquet"
    w1_v4_src = DATA / "tmp/c1_bag_graph_v4_20261205/w1_open2_xpol_v4_c1_scores.parquet"
    w1_in_lists = pl.read_parquet(
        DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet",
        columns=["bag_id", "row", "key"],
    ).cast({"bag_id": pl.Int64, "row": pl.Int64})
    if not w1_out.is_file():
        if w1_v4_src.is_file():
            w1_raw = pl.read_parquet(w1_v4_src)
            if "row" in w1_raw.columns:
                w1_raw = w1_raw.drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"reused_from": str(w1_v4_src), "cand_bags": int(w1_df.height)}
        else:
            t1 = time.monotonic()
            w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
            w1_raw = score_candidate_pairs_bag_graph(
                w1_pairs, guard.store, guard.store, matcher, device,
                mol_cache_obj=mc_fallback, bag_batch_size=512,
            )
            if "row" in w1_raw.columns:
                w1_raw = w1_raw.drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"pairs": int(w1_pairs.height), "cand_bags": int(w1_df.height), "elapsed_s": round(time.monotonic() - t1, 2)}
    else:
        stats["w1"] = {"cached": True, "cand_bags": int(pl.read_parquet(w1_out).height)}

    # 3. NP500-k128 & H1-k128
    for pname, in_rel, ev_rel, q_store_path, out_name in (
        ("np500", "wide-donors/np500-k128-input", "eval/np500-k128", DATA / "bench/np-series/input-v1/input/spectra_store", "np500_c1_scores.parquet"),
        ("h1", "wide-donors/h1-k128-input", "eval/h1-k128", DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store", "h1_c1_scores.parquet"),
    ):
        p_out = cache_dir / out_name
        if not p_out.is_file():
            t1 = time.monotonic()
            p_in = DATA / "tmp/iso_rag_20261125" / in_rel
            p_ev = DATA / "tmp/iso_unified_20261124" / ev_rel
            q_st = SpectrumStore(q_store_path)
            p_ids = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
            p_b = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
            p_c = pl.read_parquet(p_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(p_ids))
            pairs = build_external_panel_c1_pairs(guard, q_st, p_b, p_c, id_col="bag_id", key_col="key", max_scans=12)
            df_p = _score_bg(pairs, q_st, guard.store, p_in / "read-table/packed", p_out)
            stats[pname] = {"pairs": int(pairs.height), "cand_bags": int(df_p.height), "elapsed_s": round(time.monotonic() - t1, 2)}
        else:
            stats[pname] = {"cached": True, "cand_bags": int(pl.read_parquet(p_out).height)}

    # 3b. Permuted NP500-k128 C1BagGraphMatcher v4 cache (circularly shifted spectra for authentic RAG SwapGuard!)
    np_perm_out = cache_dir / "np500_perm_c1_scores.parquet"
    if not np_perm_out.is_file():
        t1 = time.monotonic()
        p_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        p_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
        q_st = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
        p_ids = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
        p_b = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids)).sort("bag_id")
        sp_col = p_b["spectra"].to_list()
        p_b_perm = p_b.with_columns(pl.Series("spectra", sp_col[1:] + sp_col[:1]))
        p_c = pl.read_parquet(p_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(p_ids))
        pairs_p = build_external_panel_c1_pairs(guard, q_st, p_b_perm, p_c, id_col="bag_id", key_col="key", max_scans=12)
        df_pp = _score_bg(pairs_p, q_st, guard.store, p_in / "read-table/packed", np_perm_out)
        stats["np500_perm"] = {"pairs": int(pairs_p.height), "cand_bags": int(df_pp.height), "elapsed_s": round(time.monotonic() - t1, 2)}
    else:
        stats["np500_perm"] = {"cached": True, "cand_bags": int(pl.read_parquet(np_perm_out).height)}

    stats["total_s"] = round(time.monotonic() - t0, 2)
    (cache_dir / "c1v4_cache_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("[c1v4_cache DONE]", json.dumps(stats, indent=2), flush=True)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SpecUni v30 end-to-end runner")
    ap.add_argument("--stages", type=str, default="profile")
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--profile-steps", type=int, default=50)
    ap.add_argument("--lo2-batch-bags", type=int, default=14)
    ap.add_argument("--s3-batch-bags", type=int, default=10)
    ap.add_argument("--prefetch-workers", type=int, default=6)
    ap.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--freeze-latent-ce", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--train-s-max", type=int, default=4)
    ap.add_argument("--recip-pair-frac", type=float, default=0.80)
    ap.add_argument("--recip-weight", type=float, default=0.50)
    ap.add_argument("--lo2-frac", type=float, default=0.85)
    ap.add_argument("--s1-steps", type=int, default=6000)
    ap.add_argument("--s1-t2-steps", type=int, default=4000)
    ap.add_argument("--s1-t3-steps", type=int, default=4000)
    ap.add_argument("--s2a-clean-steps", type=int, default=4500)
    ap.add_argument("--s1-ckpt-override", type=Path, default=None)
    ap.add_argument("--s2b-epochs", type=int, default=6)
    ap.add_argument("--c1-min-prob", type=float, default=0.65)
    ap.add_argument("--c1-gate-scale", type=float, default=8.0)
    ap.add_argument("--sidecar-root", type=Path, default=DEFAULT_SEV2_SIDECAR_ROOT)
    ap.add_argument("--h2clean-s3fit-sidecar", type=Path, default=None, help="V4+H2-clean s3_fit sidecar for Stage-2b (required when h2 embargo active)")
    ap.add_argument("--np500-perm-sidecar", type=Path, default=None, help="Real shifted-spectrum NP500 sidecar for authentic RAG SwapGuard")
    ap.add_argument("--advisory-gate", action="store_true", help="Do not fail-closed when stage1_gate fails promotion checks")
    ap.add_argument("--allow-k128-perm-waiver", type=float, default=0.100, help="Max allowed k128 NoRAG perm MRR (default strict 0.100)")
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v30_libopen2_recip_c1v4_20261205")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=202630)
    args = ap.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    args.out_work = check_unsealed(args.out_work)
    args.out_work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s1_dir = RUNS / "specuni/v30_libopen2_recip_stage1"
    s1_t2_dir = RUNS / "specuni/v30_libopen2_recip_stage1_t2"
    s1_t3_dir = RUNS / "specuni/v30_libopen2_recip_stage1_t3"
    s2a_clean_dir = RUNS / "specuni/v30_libopen2_recip_stage2a_clean"
    s2b_dir = RUNS / "specuni/v30_libopen2_recip_c1v4"
    s1_ckpt = s1_dir / "ema_stage2a.pt"
    s1_t2_ckpt = s1_t2_dir / "ema_stage2a.pt"
    s1_t3_ckpt = s1_t3_dir / "ema_stage2a.pt"
    s2a_clean_ckpt = s2a_clean_dir / "ema_stage2a.pt"
    s2b_ckpt = s2b_dir / "ema_stage2b.pt"
    c1v4_dir = args.out_work / "c1v4_cache"

    for st in stages:
        if st == "profile":
            run_micro_profile(args, device)
        elif st == "stage1_t1":
            if s1_ckpt.is_file():
                print(f"[v30] stage1_t1 already exists: {s1_ckpt}", flush=True)
            else:
                train_main(
                    [
                        "stage2a",
                        "--out-dir", str(s1_dir),
                        "--v5-run-dir", str(args.v5_run_dir),
                        "--v5-ckpt-name", str(args.v5_ckpt_name),
                        "--v7-arch",
                        "--clean-head1-math",
                        "--h2-embargo-filter",
                        "--libopen2-recip-data",
                        "--libopen2-recip-frac", str(args.lo2_frac),
                        "--libopen2-batch-bags", str(args.lo2_batch_bags),
                        "--recip-pair-frac", str(args.recip_pair_frac),
                        "--recip-weight", str(args.recip_weight),
                        "--libopen2-absent-frac", "0.15",
                        "--libopen2-cross-formula-prob", "0.40",
                        "--d-cross", "256",
                        "--cross-layers", "4",
                        "--duel-axial-layers", "3",
                        "--layerscale-init", "0.28",
                        "--freeze-bottom-gnn", "0",
                        "--bottom-gnn-lr-scale", "0.06",
                        "--backbone-lr-scale", "0.12",
                        "--cascade-lr-scale", "0.08",
                        "--bottom-gnn-layers", "3",
                        "--domain-rebalance",
                        "--denoise-mode", "ABC",
                        "--use-atom-peak",
                        "--atom-peak-gate-init", "0.05",
                        "--use-latent-ce",
                        "--ce-drop-prob", "0.50",
                        "--ce-aux-weight", "0.0" if (args.freeze_head1 and args.freeze_latent_ce) else "0.10",
                        "--use-mass-self-cal",
                        "--use-bilat-unmatched",
                        "--use-frag-tree-pair-bias",
                        "--use-peak-residual-duel",
                        "--batch-bags", str(args.s3_batch_bags),
                        "--cands", str(args.cands),
                        "--train-s-max", str(args.train_s_max),
                        "--prefetch-workers", str(args.prefetch_workers),
                        "--total-steps", str(args.s1_steps),
                        "--wall-budget-s", "0",
                        "--lr", "3e-4",
                        "--min-lr", "2e-5",
                        "--warmup-steps", "300",
                        "--s3-perm-weight", "0.35",
                        "--perm-ramp-start", "400",
                        "--perm-ramp-steps", "800",
                        "--l2sp-weight", "0.0" if args.freeze_head1 else "5e-3",
                        "--bilat-gen-weight", "0.0" if args.freeze_head1 else "0.25",
                        "--seed", str(args.seed),
                    ]
                    + (["--freeze-head1"] if args.freeze_head1 else [])
                    + (["--freeze-latent-ce"] if (args.freeze_head1 and args.freeze_latent_ce) else [])
                    + ([] if args.compile else ["--no-compile"])
                )
        elif st == "stage1_gate":
            ck_use = args.s1_ckpt_override or (
                s2a_clean_ckpt
                if s2a_clean_ckpt.is_file()
                else (s1_t3_ckpt if s1_t3_ckpt.is_file() else (s1_t2_ckpt if s1_t2_ckpt.is_file() else s1_ckpt))
            )
            tag = (
                "v30_s2a_clean"
                if ck_use == s2a_clean_ckpt
                else ("v30_s1_t3" if ck_use == s1_t3_ckpt else ("v30_s1_t2" if ck_use == s1_t2_ckpt else "v30_s1_t1"))
            )
            gate_res = run_stage1_gate(ck_use, args.out_work / f"gate_{tag}", device, tag=tag)
            if not bool(args.advisory_gate):
                k128_p = float(gate_res.get("swapguard_k128_norag", {}).get("perm", 1.0))
                k128_r = float(gate_res.get("swapguard_k128_norag", {}).get("median_rho", 1.0))
                k128_waived_ok = (k128_p <= float(args.allow_k128_perm_waiver)) and (k128_r <= 0.250)
                gb = gate_res.get("gate_breakdown", {})
                passed_eff = bool(
                    gb.get("swapguard_k64_pass", False)
                    and k128_waived_ok
                    and gb.get("zeroce_drop_le_005", False)
                    and gb.get("h1_beats_v29", False)
                    and gb.get("h1_blend_sig", False)
                )
                if not passed_eff:
                    raise RuntimeError(
                        f"FAIL-CLOSED stage1_gate ({tag}) FAILED: breakdown={gb}, "
                        f"k128_norag={gate_res.get('swapguard_k128_norag')}, waiver={args.allow_k128_perm_waiver}"
                    )
        elif st == "stage2a_clean":
            if s2a_clean_ckpt.is_file():
                print(f"[v30] stage2a_clean already exists: {s2a_clean_ckpt}", flush=True)
            else:
                init_p = (
                    s1_t3_ckpt
                    if s1_t3_ckpt.is_file()
                    else (s1_t2_ckpt if s1_t2_ckpt.is_file() else (s1_ckpt if s1_ckpt.is_file() else None))
                )
                train_main(
                    [
                        "stage2a",
                        "--out-dir", str(s2a_clean_dir),
                        "--v5-run-dir", str(args.v5_run_dir),
                        "--v5-ckpt-name", str(args.v5_ckpt_name),
                    ]
                    + (["--init-ckpt", str(init_p), "--init-head1-only", "--init-latent-ce"] if init_p is not None else [])
                    + [
                        "--freeze-head1",
                        "--freeze-latent-ce",
                        "--l2sp-weight", "0.0",
                        "--bilat-gen-weight", "0.0",
                        "--prefetch-workers", str(args.prefetch_workers),
                        "--v7-arch",
                        "--clean-head1-math",
                        "--h2-embargo-filter",
                        "--libopen2-recip-data",
                        "--libopen2-recip-frac", "0.10",
                        "--libopen2-batch-bags", str(args.lo2_batch_bags),
                        "--recip-pair-frac", "1.0",
                        "--recip-weight", "0.25",
                        "--libopen2-absent-frac", "0.0",
                        "--libopen2-cross-formula-prob", "0.20",
                        "--d-cross", "256",
                        "--cross-layers", "4",
                        "--duel-axial-layers", "3",
                        "--layerscale-init", "0.28",
                        "--domain-rebalance",
                        "--denoise-mode", "ABC",
                        "--use-atom-peak",
                        "--atom-peak-gate-init", "0.05",
                        "--use-latent-ce",
                        "--ce-drop-prob", "0.50",
                        "--ce-aux-weight", "0.0",
                        "--use-mass-self-cal",
                        "--use-bilat-unmatched",
                        "--use-frag-tree-pair-bias",
                        "--use-peak-residual-duel",
                        "--batch-bags", str(args.s3_batch_bags),
                        "--cands", str(args.cands),
                        "--train-s-max", str(args.train_s_max),
                        "--total-steps", str(args.s2a_clean_steps),
                        "--wall-budget-s", "0",
                        "--lr", "3e-4",
                        "--min-lr", "2e-5",
                        "--warmup-steps", "300",
                        "--s3-perm-weight", "0.25",
                        "--perm-ramp-start", "400",
                        "--perm-ramp-steps", "800",
                        "--seed", str(args.seed + 300),
                    ]
                    + ([] if args.compile else ["--no-compile"])
                )
        elif st == "stage1_t3":
            if s1_t3_ckpt.is_file():
                print(f"[v30] stage1_t3 already exists: {s1_t3_ckpt}", flush=True)
            else:
                init_p = s1_t2_ckpt if s1_t2_ckpt.is_file() else (s1_ckpt if s1_ckpt.is_file() else None)
                train_main(
                    [
                        "stage2a",
                        "--out-dir", str(s1_t3_dir),
                        "--v5-run-dir", str(args.v5_run_dir),
                        "--v5-ckpt-name", str(args.v5_ckpt_name),
                    ]
                    + (["--init-ckpt", str(init_p)] if init_p is not None else [])
                    + [
                        "--freeze-latent-ce",
                        "--freeze-bottom-gnn", "0",
                        "--bottom-gnn-lr-scale", "0.06",
                        "--backbone-lr-scale", "0.12",
                        "--cascade-lr-scale", "0.05",
                        "--bottom-gnn-layers", "3",
                        "--l2sp-weight", "5e-3",
                        "--bilat-gen-weight", "0.25",
                        "--prefetch-workers", str(args.prefetch_workers),
                        "--v7-arch",
                        "--clean-head1-math",
                        "--h2-embargo-filter",
                        "--libopen2-recip-data",
                        "--libopen2-recip-frac", "0.20",
                        "--libopen2-batch-bags", str(args.lo2_batch_bags),
                        "--recip-pair-frac", "1.0",
                        "--recip-weight", "0.30",
                        "--libopen2-absent-frac", "0.0",
                        "--libopen2-cross-formula-prob", "0.20",
                        "--d-cross", "256",
                        "--cross-layers", "4",
                        "--duel-axial-layers", "3",
                        "--layerscale-init", "0.28",
                        "--domain-rebalance",
                        "--denoise-mode", "ABC",
                        "--use-atom-peak",
                        "--atom-peak-gate-init", "0.05",
                        "--use-latent-ce",
                        "--ce-drop-prob", "0.50",
                        "--ce-aux-weight", "0.0",
                        "--use-mass-self-cal",
                        "--use-bilat-unmatched",
                        "--use-frag-tree-pair-bias",
                        "--use-peak-residual-duel",
                        "--batch-bags", str(args.s3_batch_bags),
                        "--cands", str(args.cands),
                        "--train-s-max", str(args.train_s_max),
                        "--total-steps", str(args.s1_t3_steps),
                        "--wall-budget-s", "0",
                        "--lr", "2.0e-4",
                        "--min-lr", "1.5e-5",
                        "--warmup-steps", "200",
                        "--s3-perm-weight", "0.25",
                        "--perm-ramp-start", "0",
                        "--perm-ramp-steps", "1",
                        "--seed", str(args.seed + 200),
                    ]
                    + ([] if args.compile else ["--no-compile"])
                )
        elif st == "stage1_t2":
            if s1_t2_ckpt.is_file():
                print(f"[v30] stage1_t2 already exists: {s1_t2_ckpt}", flush=True)
            else:
                train_main(
                    [
                        "stage2a",
                        "--out-dir", str(s1_t2_dir),
                        "--v5-run-dir", str(args.v5_run_dir),
                        "--init-ckpt", str(s1_ckpt),
                        "--freeze-head1",
                        "--freeze-latent-ce",
                        "--l2sp-weight", "0.0",
                        "--bilat-gen-weight", "0.0",
                        "--prefetch-workers", str(args.prefetch_workers),
                        "--v7-arch",
                        "--clean-head1-math",
                        "--h2-embargo-filter",
                        "--libopen2-recip-data",
                        "--libopen2-recip-frac", "0.25",
                        "--libopen2-batch-bags", str(args.lo2_batch_bags),
                        "--recip-pair-frac", "1.0",
                        "--recip-weight", "0.40",
                        "--libopen2-absent-frac", "0.0",
                        "--libopen2-cross-formula-prob", "0.20",
                        "--d-cross", "256",
                        "--cross-layers", "4",
                        "--duel-axial-layers", "3",
                        "--layerscale-init", "0.28",
                        "--domain-rebalance",
                        "--denoise-mode", "ABC",
                        "--use-atom-peak",
                        "--atom-peak-gate-init", "0.05",
                        "--use-latent-ce",
                        "--ce-drop-prob", "0.50",
                        "--ce-aux-weight", "0.0",
                        "--use-mass-self-cal",
                        "--use-bilat-unmatched",
                        "--use-frag-tree-pair-bias",
                        "--use-peak-residual-duel",
                        "--batch-bags", str(args.s3_batch_bags),
                        "--cands", str(args.cands),
                        "--train-s-max", str(args.train_s_max),
                        "--total-steps", str(args.s1_t2_steps),
                        "--wall-budget-s", "0",
                        "--lr", "2.5e-4",
                        "--min-lr", "1.5e-5",
                        "--warmup-steps", "200",
                        "--s3-perm-weight", "0.25",
                        "--perm-ramp-start", "0",
                        "--perm-ramp-steps", "1",
                        "--seed", str(args.seed + 100),
                    ]
                    + ([] if args.compile else ["--no-compile"])
                )
        elif st == "c1v4_cache":
            build_c1v4_caches(C1V4_CKPT, c1v4_dir, device)
        elif st == "stage2b":
            base_ckpt = args.s1_ckpt_override or (
                s2a_clean_ckpt
                if s2a_clean_ckpt.is_file()
                else (s1_t3_ckpt if s1_t3_ckpt.is_file() else (s1_t2_ckpt if s1_t2_ckpt.is_file() else s1_ckpt))
            )
            if not base_ckpt.is_file():
                raise FileNotFoundError(f"Missing Stage-1 ckpt: {base_ckpt}")
            if not (c1v4_dir / "s3_fit_c1_scores.parquet").is_file():
                build_c1v4_caches(C1V4_CKPT, c1v4_dir, device)
            fit_sc_2b = args.h2clean_s3fit_sidecar or (args.out_work / "sidecars_h2clean/s3_fit")
            if not fit_sc_2b.is_dir():
                raise FileNotFoundError(
                    f"Missing V4+H2-clean Stage-2b s3_fit sidecar: {fit_sc_2b}. "
                    "Build with scripts/specuni/build_sev2_union_sidecars.py pack --h2-embargo-filter."
                )
            if s2b_ckpt.is_file():
                print(f"[v30] stage2b already exists: {s2b_ckpt}", flush=True)
            else:
                train_main(
                    [
                        "stage2b",
                        "--out-dir", str(s2b_dir),
                        "--init-ckpt", str(base_ckpt),
                        "--fit-sidecar", str(fit_sc_2b),
                        "--h2-embargo-filter",
                        "--cache-batch-bags", "10",
                        "--rag-batch-bags", "32",
                        "--cands", "24",
                        "--epochs", str(args.s2b_epochs),
                        "--lr", "3e-4",
                        "--weight-decay", "0.03",
                        "--rag-dropout", "0.35",
                        "--use-exact-flash-feat",
                        "--use-c1-readout",
                        "--c1-dropout", "0.45",
                        "--c1-gate-scale", str(args.c1_gate_scale),
                        "--c1-lr-scale", "1.5",
                        "--c1-oos-weight", "1.0",
                        "--c1-scores-path", str(c1v4_dir / "s3_fit_c1_scores.parquet"),
                        "--c1-min-prob", str(args.c1_min_prob),
                        "--c1-gate-exact-eligible",
                        "--sg-perm-bags", "0",
                        "--sg-perm-weight", "0.0",
                        "--analog-zero-mean-weight", "0.01",
                        "--no-compile",
                        "--seed", str(args.seed),
                    ]
                )
        elif st == "eval_offline":
            eval_dir = args.out_work / "eval_full"
            eval_dir.mkdir(parents=True, exist_ok=True)
            if not (eval_dir / "eval_report.json").is_file():
                eval_main(
                    [
                        "--ckpt", str(s2b_ckpt),
                        "--out-dir", str(eval_dir),
                        "--mode", "full",
                        "--batch-queries", "1",
                        "--no-compile",
                        "--rag-eval",
                        "--tta",
                        "--sidecar-root", str(args.sidecar_root),
                        "--c1-cache-dir", str(c1v4_dir),
                        "--c1-min-prob", str(args.c1_min_prob),
                        "--c1-gate-exact-eligible",
                        "--export-dir", str(args.out_work / "v8_export"),
                    ]
                )
            # Authentic RAG + C1v4 SwapGuard (real shifted-spectrum sidecar + real shifted-spectrum C1v4!)
            sg_rag_p = args.out_work / "rag_swapguard.json"
            if not sg_rag_p.is_file():
                perm_sc_dir = args.np500_perm_sidecar or (args.out_work / "sidecars_perm/np500_perm")
                if not perm_sc_dir.is_dir():
                    raise FileNotFoundError(
                        f"Missing real shifted-spectrum NP500 sidecar for RAG SwapGuard: {perm_sc_dir}"
                    )
                if not (c1v4_dir / "np500_perm_c1_scores.parquet").is_file():
                    build_c1v4_caches(C1V4_CKPT, c1v4_dir, device)
                ck = torch.load(s2b_ckpt, map_location="cpu", weights_only=False)
                cfg = SpecUniConfig(**ck["config"])
                m = SpecUni(cfg).to(device)
                m.load_state_dict(ck["model"], strict=True)
                m.eval()
                c1_np = C1CandidateStore.load(c1v4_dir / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)
                c1_np_perm = C1CandidateStore.load(c1v4_dir / "np500_perm_c1_scores.parquet", min_prob=args.c1_min_prob)
                sg_rag = _eval_rag_swapguard(
                    m, args.out_work / "rag_swapguard", device,
                    batch_queries=1, c1_store=c1_np, c1_gate_exact_eligible=True,
                    denoise_mode=str(getattr(cfg, "denoise_mode", "ABC")), sidecar_root=args.sidecar_root,
                    perm_sidecar_dir=perm_sc_dir, perm_c1_store=c1_np_perm,
                )
                sg_rag_p.write_text(json.dumps(sg_rag, indent=2) + "\n")
                del m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Matched v29 scoring on IDENTICAL C1v4 + c1_gate_exact_eligible sidecars + Zero-CE diagnostic
            v29_c1v4_dir = args.out_work / "v29_c1v4_eval"
            if not (v29_c1v4_dir / "eval_report.json").is_file() and V29_CKPT.is_file():
                eval_main(
                    [
                        "--ckpt", str(V29_CKPT),
                        "--out-dir", str(v29_c1v4_dir),
                        "--mode", "full",
                        "--batch-queries", "1",
                        "--no-compile",
                        "--rag-eval",
                        "--tta",
                        "--sidecar-root", str(args.sidecar_root),
                        "--c1-cache-dir", str(c1v4_dir),
                        "--c1-min-prob", str(args.c1_min_prob),
                        "--c1-gate-exact-eligible",
                        "--export-dir", str(args.out_work / "v29_v8_export"),
                    ]
                )

            # Paired comparison + Zero-CE + drift audit + v29+v30 blend
            z_dir = args.out_work / "zeroce_diag"
            z_dir.mkdir(parents=True, exist_ok=True)
            h2h: dict = {"drift": {}, "per_head": {}, "paired_vs_v29": {}, "blends": {}, "zeroce": {}}
            for mtag, mdir in (("v30", eval_dir), ("v29", v29_c1v4_dir)):
                for pn, fn in (("h1", "h1_k128.parquet"), ("np500", "np500_k128.parquet")):
                    h2h["drift"][f"{mtag}_{pn}"] = _drift_and_spike_audit(pl.read_parquet(mdir / fn))
                    h2h["per_head"][f"{mtag}_{pn}"] = _per_head_breakdown(mdir, fn)

            # Paired bootstraps on H1, NP500, W1 (NoRAG & RAG) + v29+v30 blend
            for pn, ev_rel, fn in (
                ("h1", "eval/h1-k128", "h1_k128.parquet"),
                ("np500", "eval/np500-k128", "np500_k128.parquet"),
            ):
                lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                    pl.col("variant") == "primary"
                )
                qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
                fams = qo["_fam"].to_numpy()
                da = pl.read_parquet(eval_dir / fn)
                db = pl.read_parquet(v29_c1v4_dir / fn)
                p_rec: dict = {}
                for col in ("specuni_score", "specuni_rag", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                    if col not in da.columns or col not in db.columns:
                        continue
                    ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", col), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
                    mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", col), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
                    jb = da.select("bag_id", "row", "is_true", pl.col(col).alias("_a")).join(
                        db.select("bag_id", "row", pl.col(col).alias("_b")), on=["bag_id", "row"], how="inner"
                    ).with_columns((0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_ens"))
                    me = qo.join(mrr25_per_query(jb, "bag_id", "is_true", "_ens"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
                    p_rec[col] = {
                        "v30": round(float(ma.mean()), 5),
                        "v29": round(float(mb.mean()), 5),
                        "blend_v29_v30": round(float(me.mean()), 5),
                        "boot_v30_vs_v29": paired_family_bootstrap(ma, mb, fams),
                        "boot_blend_vs_v29": paired_family_bootstrap(me, mb, fams),
                        "corr": _pairwise_corr_stats(da, db, col),
                    }
                h2h["paired_vs_v29"][pn] = p_rec

            # W1 NoRAG & RAG paired
            da_w1 = pl.read_parquet(eval_dir / "w1.parquet")
            db_w1 = pl.read_parquet(v29_c1v4_dir / "w1.parquet")
            h2h["paired_vs_v29"]["w1"] = {}
            for col in ("specuni_score", "specuni_rag", "specuni_ll_fwd"):
                sl_a, per_a = _score_w1_slices(da_w1, col)
                sl_b, per_b = _score_w1_slices(db_w1, col)
                jb_w1 = da_w1.select("bag_id", "ik14", pl.col(col).alias("_a")).join(
                    db_w1.select("bag_id", "ik14", pl.col(col).alias("_b")), on=["bag_id", "ik14"], how="inner"
                ).with_columns((0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_ens"))
                sl_e, per_e = _score_w1_slices(jb_w1, "_ens")
                fams_w1 = per_a["truth_key"].to_numpy()
                np_m = (per_a["pool"] == "np").to_numpy()
                h2h["paired_vs_v29"]["w1"][col] = {
                    "v30": sl_a,
                    "v29": sl_b,
                    "blend_v29_v30": sl_e,
                    "boot_strict": paired_family_bootstrap(per_a["_sc"].to_numpy(), per_b["_sc"].to_numpy(), fams_w1),
                    "boot_envnp": paired_family_bootstrap(per_a["_sc"].to_numpy()[np_m], per_b["_sc"].to_numpy()[np_m], fams_w1[np_m]),
                    "boot_blend_strict": paired_family_bootstrap(per_e["_sc"].to_numpy(), per_b["_sc"].to_numpy(), fams_w1),
                }

            # Query-CE-masking diagnostic for v30 & v29 (holds entry point, batch_queries, AND r25 donor layout FIXED!)
            h2h["query_ce_masked"] = {}
            for mtag, ck_p, _edir in (("v30", s2b_ckpt, eval_dir), ("v29", V29_CKPT, v29_c1v4_dir)):
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                cfg = SpecUniConfig(**ck["config"])
                m = SpecUni(cfg).to(device)
                m.load_state_dict(ck["model"], strict=True)
                m.eval()
                dm = str(getattr(cfg, "denoise_mode", "ABC"))
                sc_sfx = "r4" if (m.lib_readout is None and m.cfg.use_in_context_library) else "r25"
                h2h["query_ce_masked"][mtag] = {}
                for pn, in_rel, ev_rel, sc_n, c1_n, _fn in (
                    ("h1", "wide-donors/h1-k128-input", "eval/h1-k128", "h1", "h1_c1_scores.parquet", "h1_k128.parquet"),
                    ("np500", "wide-donors/np500-k128-input", "eval/np500-k128", "np500", "np500_c1_scores.parquet", "np500_k128.parquet"),
                ):
                    p_in = DATA / "tmp/iso_rag_20261125" / in_rel
                    p_ev = DATA / "tmp/iso_unified_20261124" / ev_rel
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
                    lib = LibrarySidecar.open(
                        _resolve_panel_sidecar(args.sidecar_root, sc_n, sc_sfx),
                        p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
                        donor_readout=True, flash_analog=True,
                    )
                    c1 = C1CandidateStore.load(c1v4_dir / c1_n, min_prob=args.c1_min_prob)
                    n_pq = z_dir / f"{mtag}_{pn}_normal_matched.parquet"
                    z_pq = z_dir / f"{mtag}_{pn}_query_ce_masked.parquet"
                    if n_pq.is_file():
                        df_n = pl.read_parquet(n_pq)
                    else:
                        df_n = score_specuni_panel(
                            m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                            device, id_col="bag_id", batch_queries=1, library_sidecar=lib,
                            c1_store=c1, c1_gate_exact_eligible=True, denoise_mode=dm, mask_zero_ce=False,
                        )
                        df_n.write_parquet(n_pq)
                    if z_pq.is_file():
                        df_z = pl.read_parquet(z_pq)
                    else:
                        df_z = score_specuni_panel(
                            m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                            device, id_col="bag_id", batch_queries=1, library_sidecar=lib,
                            c1_store=c1, c1_gate_exact_eligible=True, denoise_mode=dm, mask_zero_ce=True,
                        )
                        df_z.write_parquet(z_pq)
                    n_q = lbl_b.height
                    h2h["query_ce_masked"][mtag][pn] = {
                        "donor_layout": sc_sfx,
                        "norag_normal": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_score", n_q), 5),
                        "norag_query_ce_masked": round(mrr25_denom(df_z, "bag_id", "is_true", "specuni_score", n_q), 5),
                        "rag_normal": round(mrr25_denom(df_n, "bag_id", "is_true", "specuni_rag", n_q), 5),
                        "rag_query_ce_masked": round(mrr25_denom(df_z, "bag_id", "is_true", "specuni_rag", n_q), 5),
                        "n_nan": int(df_z["specuni_rag"].is_nan().sum()),
                    }
                h2h["zeroce"] = h2h["query_ce_masked"]
                del m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            (args.out_work / "h2h_offline_report.json").write_text(json.dumps(h2h, indent=2) + "\n")
            print("[v30 h2h_offline_report SAVED]", flush=True)
        else:
            raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
