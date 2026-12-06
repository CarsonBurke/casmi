"""End-to-end pure-physics pipeline for `SpecUni v32-DeepScale`.

Upgrades over `SpecUni v31-FullCorpus`:
  1. Balanced `65/35` (`library_open_v2` V4+H2-clean `302.5k` owners + Top-24 Tanimoto hard rivals /
     clean `s3_fit`) with `2x` Orbitrap upsampling (`orbitrap=2.70`) and whole-bag `0%-CE` dropout
     (`bag_ce_drop_prob=0.25` on top of per-scan `ce_drop_prob=0.50`).
  2. Deeper `6L` cross-attention / `4L` axial duel (`d_cross=256`).
  3. Stage 2 True End-to-End Unfrozen `Forward-v6b`:
     - `detach_fwd_from_list=False` (allows `L_list` and `L_recip` to sharpen `Forward-v6b`)
     - Shift-invariant SwapGuard anti-prior loss directly on `ll_fwd_perm` (`fwd_perm_weight=0.45`,
       `off_weight=0.0`, zero extra forward passes) to drive `head1_fwd_perm` from `0.107 -> <= 0.090`
     - Gentle `0.03x` LR on `Forward-v6b` + `L2-SP=1500.0` + anchored `bilat_gen_weight=0.30`
       + `s3_perm_weight=0.45` + `--freeze-latent-ce` + mid-run check at step `2,500`.
  4. FP16 T4 Eval tuned with `chunk_k=24` so intact H1, NP500, and 300+ cand W1 slates stay `<= 4.5 GiB`.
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
    LibOpen2RecipBagSource,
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
    _parse_domain_weights,
    _PrefetchBatches,
)
from casmi.specuni.train import main as train_main  # noqa: E402
from casmi.v8_unify.serve_specuni import _split_heavy_bags_by_frags  # noqa: E402
from scripts.specuni.run_v30_libopen2_recip_c1v4 import (  # noqa: E402
    V6B_RUN_DIR,
    _compute_z_perm_true,
    _score_w1_slices,
)
from scripts.specuni.run_v31_fullcorpus import (  # noqa: E402
    _audit_sampled_batches_embargo,
    _count_non_finite,
    _overflow_remaining_total,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"
DEFAULT_DOMAIN_WEIGHTS = "timstof=0.65,qtof=1.50,orbitrap=2.70,itft=1.30"


def _score_panel_cap120k(
    model: SpecUni,
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    sp_dir: Path,
    pk_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    batch_queries: int = 1,
    chunk_k: int = 24,
    dmode: str = "ABC",
    max_frags_per_unit: int = 120_000,
    mask_zero_ce: bool = False,
    overflow_stats: dict[str, int] | None = None,
) -> pl.DataFrame:
    """Score a panel with optional `_split_heavy_bags_by_frags(max_frags_per_unit)` so FP16 VRAM stays <= 4.5 GiB."""
    if max_frags_per_unit <= 0:
        return score_specuni_panel(
            model,
            qdf,
            cdf,
            sp_dir,
            pk_dir,
            device,
            id_col=id_col,
            batch_queries=batch_queries,
            chunk_k=chunk_k,
            denoise_mode=dmode,
            mask_zero_ce=mask_zero_ce,
            overflow_stats=overflow_stats,
        )
    norm_df, heavy_chunks = _split_heavy_bags_by_frags(cdf, pk_dir, id_col, max_frags_per_unit=max_frags_per_unit)
    parts: list[pl.DataFrame] = []
    if not norm_df.is_empty():
        parts.append(
            score_specuni_panel(
                model,
                qdf,
                norm_df,
                sp_dir,
                pk_dir,
                device,
                id_col=id_col,
                batch_queries=batch_queries,
                chunk_k=chunk_k,
                denoise_mode=dmode,
                mask_zero_ce=mask_zero_ce,
                overflow_stats=overflow_stats,
            )
        )
    for ch in heavy_chunks:
        parts.append(
            score_specuni_panel(
                model,
                qdf,
                ch,
                sp_dir,
                pk_dir,
                device,
                id_col=id_col,
                batch_queries=1,
                chunk_k=chunk_k,
                denoise_mode=dmode,
                mask_zero_ce=mask_zero_ce,
                overflow_stats=overflow_stats,
            )
        )
    return pl.concat(parts, how="vertical_relaxed") if len(parts) > 1 else parts[0]


def _eval_k64_closed_kuhn_swapguard(
    model: SpecUni,
    scored_right_df: pl.DataFrame,
    device: torch.device,
    *,
    dmode: str,
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
) -> dict:
    """Closed-Kuhn acquisition-matched derangement SwapGuard on NP500-k64 with >=80% (400/500) coverage floor."""
    from scipy.stats import spearmanr as _spearmanr

    from casmi.e2s.kpack import PackedSpectra as _PackedSpectra

    tdir = DATA / "tmp/verifier_20261122/np500/table"
    qdf = pl.read_parquet(tdir / "queries.parquet").sort("qid")
    tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
    prop = pl.read_parquet(tdir / "scores/kin2.parquet")
    sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
    jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
    sub = (
        tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
        .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
        .filter(pl.col("_prk") <= 64)
    )
    sp_store = _PackedSpectra.load(tdir / "spectra")
    sp_col = qdf["spectra"].to_list()
    dom_arr = np.asarray(sp_store.domain_id) if sp_store.domain_id is not None else None
    add_arr = np.asarray(sp_store.adduct_id) if sp_store.adduct_id is not None else None
    acq_sigs: list[tuple[int, int]] = []
    for ss in sp_col:
        s0 = int(ss[0]) if ss else -1
        d_id = int(dom_arr[s0]) if (dom_arr is not None and 0 <= s0 < len(dom_arr)) else -1
        a_id = int(add_arr[s0]) if (add_arr is not None and 0 <= s0 < len(add_arr)) else -1
        acq_sigs.append((d_id, a_id))
    tmap = dict(
        tdf.filter(pl.col("is_true"))
        .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        .unique("qid", keep="first")
        .iter_rows()
    )
    tkeys = [tmap.get(int(q), "") for q in qdf["qid"].to_list()]
    perm_sp_col, matched_mask = build_acquisition_matched_derangement(sp_col, acq_sigs, truth_keys=tkeys, seed=20261205)
    qdf_perm = (
        qdf.with_columns(pl.Series("spectra", perm_sp_col), pl.Series("_matched", matched_mask))
        .filter(pl.col("_matched"))
        .drop("_matched")
    )
    n_total = int(qdf.height)
    n_matched = int(qdf_perm.height)
    ov_k64: dict[str, int] = {}
    rhos_64: list[float] = []
    head_k64: dict = {}
    if n_matched == 0:
        k64_right = k64_perm = k64_rho = k64_z = float("nan")
        k64_nonfin = 0
        h1_r = h1_p = float("nan")
    else:
        matched_ids = qdf_perm["qid"].implode()
        sub_perm = sub.filter(pl.col("qid").is_in(matched_ids))
        df_perm = _score_panel_cap120k(
            model,
            qdf_perm,
            sub_perm,
            tdir / "spectra",
            tdir / "packed",
            device,
            id_col="qid",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            overflow_stats=ov_k64,
        )
        df_right = scored_right_df.filter(pl.col("qid").is_in(matched_ids))
        rp = df_right.select("qid", "ik14", pl.col("specuni_score").alias("sc_r")).join(
            df_perm.select("qid", "ik14", pl.col("specuni_score").alias("sc_p")), on=["qid", "ik14"], how="inner"
        )
        for _q, g in rp.group_by("qid"):
            if g.height >= 10:
                a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
                if np.isfinite(a).all() and np.isfinite(b).all() and np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos_64.append(float(_spearmanr(a, b).statistic))
        k64_right = round(mrr25_denom(df_right, "qid", "is_true", "specuni_score", n_matched), 5)
        k64_perm = round(mrr25_denom(df_perm, "qid", "is_true", "specuni_score", n_matched), 5)
        k64_rho = round(float(np.median(rhos_64)), 5) if rhos_64 else float("nan")
        k64_z = round(_compute_z_perm_true(df_perm, "specuni_score", "qid"), 5)
        k64_nonfin = _count_non_finite(df_perm, "specuni_score") + _count_non_finite(df_right, "specuni_score")
        for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score"):
            if col in df_right.columns and col in df_perm.columns:
                head_k64[col] = {
                    "right": round(mrr25_denom(df_right, "qid", "is_true", col, n_matched), 5),
                    "perm": round(mrr25_denom(df_perm, "qid", "is_true", col, n_matched), 5),
                    "z_perm_true": round(_compute_z_perm_true(df_perm, col, "qid"), 5),
                }
        h1_r = head_k64.get("specuni_ll_fwd", {}).get("right", float("nan"))
        h1_p = head_k64.get("specuni_ll_fwd", {}).get("perm", float("nan"))
    min_comp = max(10, int(0.80 * n_total))
    return {
        "protocol": "closed_kuhn_acquisition_matched_derangement",
        "right": k64_right,
        "perm": k64_perm,
        "median_rho": k64_rho,
        "n_total_queries": n_total,
        "n_matched_queries": n_matched,
        "n_comparable_queries": len(rhos_64),
        "min_comparable_required": min_comp,
        "z_perm_true": k64_z,
        "head_k64": head_k64,
        "head1_fwd_right": h1_r,
        "head1_fwd_perm": h1_p,
        "n_non_finite": k64_nonfin,
        "overflow_stats": ov_k64,
        "gate_pass": bool(
            n_matched > 0
            and len(rhos_64) >= min_comp
            and np.isfinite(k64_right)
            and np.isfinite(k64_perm)
            and np.isfinite(k64_rho)
            and np.isfinite(k64_z)
            and k64_perm <= 0.100
            and k64_rho <= 0.100
            and k64_z <= 0.020
            and k64_nonfin == 0
            and _overflow_remaining_total(ov_k64) == 0
        ),
    }


def _eval_k128_swapguard(
    model: SpecUni,
    scored_np500: pl.DataFrame,
    device: torch.device,
    *,
    dmode: str,
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
) -> dict:
    from scipy.stats import spearmanr as _spearmanr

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
        head_k128 = {}
    else:
        matched_ids = qdf_np_perm["bag_id"].implode()
        cdf_np_perm = cdf_np.filter(pl.col("bag_id").is_in(matched_ids))
        df_np_k128_perm = _score_panel_cap120k(
            model,
            qdf_np_perm,
            cdf_np_perm,
            np_in_sg / "read-table/spectra",
            np_in_sg / "read-table/packed",
            device,
            id_col="bag_id",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            overflow_stats=ov_k128,
        )
        df_np_k128_right = scored_np500.filter(pl.col("bag_id").is_in(matched_ids))
        rp_128 = df_np_k128_right.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_r")).join(
            df_np_k128_perm.select("bag_id", "ik14", pl.col("specuni_score").alias("sc_p")), on=["bag_id", "ik14"], how="inner"
        )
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
        head_k128 = {}
        for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score"):
            if col in df_np_k128_right.columns and col in df_np_k128_perm.columns:
                head_k128[col] = {
                    "right": round(mrr25_denom(df_np_k128_right, "bag_id", "is_true", col, n_k128_matched), 5),
                    "perm": round(mrr25_denom(df_np_k128_perm, "bag_id", "is_true", col, n_k128_matched), 5),
                    "z_perm_true": round(_compute_z_perm_true(df_np_k128_perm, col, "bag_id"), 5),
                }
    min_k128_comp = max(10, int(0.80 * n_k128_total))
    return {
        "right": k128_right,
        "perm": k128_perm,
        "median_rho": k128_rho,
        "n_total_queries": n_k128_total,
        "n_matched_queries": n_k128_matched,
        "n_comparable_queries": len(rhos_128),
        "min_comparable_required": min_k128_comp,
        "z_perm_true": k128_z,
        "head_k128": head_k128,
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


def run_profile(args: argparse.Namespace, device: torch.device) -> dict:
    """50-step GPU micro-profile + embargo audit + FP16 chunk_k=24 VRAM gate on H1, NP500, and 300+ cand W1."""
    _enable_cuda_fast_math(device)
    t0 = time.monotonic()

    cfg = SpecUniConfig.from_v5_run_dir(
        args.v5_run_dir,
        d_cross=256,
        cross_layers=int(args.cross_layers),
        duel_axial_layers=int(args.duel_axial_layers),
        layerscale_init=0.28,
        grad_checkpoint_layers=bool(args.grad_checkpoint_layers),
        checkpoint_energies=True,
        p_max=160,
        use_real_frag_atoms=True,
        use_p2a_hit_bias=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_latent_ce=True,
        ce_drop_prob=0.50,
        bag_ce_drop_prob=float(args.bag_ce_drop_prob),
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
    elif bool(args.freeze_latent_ce) and model.latent_ce_est is not None:
        model.latent_ce_est.eval()
        for p in model.latent_ce_est.parameters():
            p.requires_grad_(False)
    _maybe_compile_model(model, enable=bool(args.compile))
    anchors = [] if bool(args.freeze_head1) else build_l2sp_anchors(model)
    opt = torch.optim.AdamW(
        build_specuni_param_groups(
            model,
            base_lr=3e-4 if bool(args.freeze_head1) else float(args.s2_lr),
            backbone_lr_scale=0.03,
            bottom_gnn_lr_scale=0.03,
            bottom_gnn_layers=3,
            cascade_lr_scale=0.03,
            weight_decay=0.02,
        ),
        fused=(device.type == "cuda"),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable))

    lo2 = LibOpen2RecipBagSource.load(
        root=ROOT,
        domain_rebalance=True,
        domain_weights=_parse_domain_weights(args.domain_weights),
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
    print("[v32 profile embargo_audit]", json.dumps(embargo_audit), flush=True)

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
                    ll_fwd_perm=perm_out.get("ll_fwd_perm") if perm_out else None,
                    r_cross_perm=perm_out["r_cross_perm"] if perm_out else None,
                    s_duel_perm=perm_out["s_duel_perm"] if perm_out else None,
                    A_neural_perm=perm_out["A_neural_perm"] if perm_out else None,
                    bag_spec_gate_perm=perm_out["bag_spec_gate_perm"] if perm_out else None,
                    cand_valid_perm=perm_out.get("cand_valid_perm") if perm_out else None,
                    perm_target_idx=perm_out.get("perm_target_idx") if perm_out else None,
                    l2sp_anchors=anchors,
                    l2sp_weight=0.0 if bool(args.freeze_head1) else float(args.s2_l2sp_weight),
                    bilat_gen_weight=0.0 if bool(args.freeze_head1) else float(args.s2_bilat_gen_weight),
                    s3_perm_weight=float(args.s1_perm_weight if args.freeze_head1 else args.s2_perm_weight),
                    fwd_perm_weight=0.0 if bool(args.freeze_head1) else float(args.s2_fwd_perm_weight),
                    ce_aux_weight=0.0 if bool(args.freeze_latent_ce) else cfg.ce_aux_weight,
                    recip_partner_idx=meta.get("recip_partner_idx"),
                    recip_mate_bag=meta.get("recip_mate_bag"),
                    recip_weight=float(args.recip_weight),
                    detach_fwd_from_list=bool(args.freeze_head1),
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
                    f"[v32 profile {step+1:02d}/{n_steps}] dt={dt*1000:.1f}ms wait={tw*1000:.2f}ms "
                    f"tot={tot_v:.4f} list={loss_out.l_list.item():.4f} "
                    f"rc_perm={loss_out.l_rcross_perm.item():.4f} "
                    f"fwd_perm={loss_out.l_fwd_perm.item() if loss_out.l_fwd_perm is not None else 0.0:.4f}",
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

    # FP16 T4 VRAM check on heaviest H1-k128, NP500-k128, and W1 300+ cand slates at chunk_k=args.eval_chunk_k
    del opt, anchors, lo2, lo2_packer, pf, model
    gc.collect()
    eval_model = SpecUni(cfg).to(device)
    eval_model.load_forward_v5_warm_start(v5_ckpt)
    eval_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ck_eval = int(args.eval_chunk_k)
    inf_checks: dict = {}
    for pname, p_in_rel, p_ev_rel in (
        ("h1_heavy20_intact", "wide-donors/h1-k128-input", "eval/h1-k128"),
        ("np500_heavy20_intact", "wide-donors/np500-k128-input", "eval/np500-k128"),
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
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ov: dict[str, int] = {}
        t_i0 = time.monotonic()
        df_n = score_specuni_panel(
            eval_model, q_sub, c_sub, p_in / "read-table/spectra", p_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=1, chunk_k=ck_eval, denoise_mode="ABC", overflow_stats=ov,
        )
        inf_s = time.monotonic() - t_i0
        alloc_g = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        res_g = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        inf_checks[pname] = {
            "chunk_k": ck_eval,
            "rows": int(df_n.height),
            "n_nan": _count_non_finite(df_n, "specuni_score"),
            "peak_alloc_gib": round(alloc_g, 3),
            "peak_reserved_gib": round(res_g, 3),
            "ms_per_q": round(1000.0 * inf_s / max(1, q_sub.height), 1),
            "overflow_stats": ov,
        }

    # Heavy W1 300+ cand slates check
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_cnt = w1_c.group_by("bag_id").len().rename({"len": "_nc"})
    w1_top_ids = (
        w1_b.join(w1_cnt, on="bag_id", how="inner")
        .with_columns(pl.col("spectra").list.len().alias("_ns"))
        .sort(["_nc", "_ns"], descending=True)
        .head(20)["bag_id"]
        .implode()
    )
    w1_qb = w1_b.filter(pl.col("bag_id").is_in(w1_top_ids))
    w1_cb = w1_c.filter(pl.col("bag_id").is_in(w1_top_ids))
    max_w1_cands = int(w1_cb.group_by("bag_id").len()["len"].max())
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    ov_w1: dict[str, int] = {}
    t_w0 = time.monotonic()
    df_w1h = score_specuni_panel(
        eval_model, w1_qb, w1_cb, w1_pk / "spectra", w1_pk / "packed",
        device, id_col="bag_id", batch_queries=1, chunk_k=ck_eval, denoise_mode="ABC", overflow_stats=ov_w1,
    )
    inf_checks["w1_heavy20_intact"] = {
        "chunk_k": ck_eval,
        "max_cands": max_w1_cands,
        "rows": int(df_w1h.height),
        "n_nan": _count_non_finite(df_w1h, "specuni_score"),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "ms_per_q": round(1000.0 * (time.monotonic() - t_w0) / max(1, w1_qb.height), 1),
        "overflow_stats": ov_w1,
    }

    rep = {
        "v5_run_dir": str(args.v5_run_dir),
        "cross_layers": int(args.cross_layers),
        "duel_axial_layers": int(args.duel_axial_layers),
        "n_params": int(sum(p.numel() for p in eval_model.parameters())),
        "n_frozen_params": n_frozen,
        "n_trainable_params": n_trainable,
        "freeze_head1": bool(args.freeze_head1),
        "freeze_latent_ce": bool(args.freeze_latent_ce),
        "grad_checkpoint_layers": bool(args.grad_checkpoint_layers),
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
        "est_10k_steps_min": round(10000.0 * steady_ms / 60000.0, 1),
        "est_5k_steps_min": round(5000.0 * steady_ms / 60000.0, 1),
        "embargo_audit": embargo_audit,
        "fp16_inf_checks": inf_checks,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    args.out_work.mkdir(parents=True, exist_ok=True)
    mode_s = "frozen" if args.freeze_head1 else "unfrozen"
    (args.out_work / f"profile_report_B{B}_{mode_s}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("[v32 profile REPORT]", json.dumps(rep, indent=2), flush=True)
    return rep


def run_gate(
    ckpt_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    tag: str = "v32",
    chunk_k: int = 24,
    max_frags_per_unit: int = 120_000,
    fast_mid_check: bool = False,
    export_issuer_dir: Path | None = None,
    allow_diagnostic_export: bool = False,
) -> dict:
    """Comprehensive standalone pure-physics evaluation (H1, Zero-CE H1, NP500, W1 Strict, closed-Kuhn k64 & k128 SwapGuard, T4 FP16 cap120k VRAM)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    _enable_cuda_fast_math(device)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    dmode = str(getattr(cfg, "denoise_mode", "ABC"))

    # 1a. Registered NP500-k64 table & table_perm (issuer-alignment export only)
    sg_reg = _eval_swapguard(model, out_dir, device, batch_queries=1, chunk_k=chunk_k, use_tta=False, denoise_mode=dmode)
    z_reg = _compute_z_perm_true(sg_reg["perm_df"], "specuni_score", "qid")
    sg_reg_rep = {
        "role": "issuer_alignment_export_only",
        "right": round(float(sg_reg["right"]), 5),
        "perm": round(float(sg_reg["perm"]), 5),
        "median_rho": round(float(sg_reg["median_rho"]), 5),
        "z_perm_true": round(z_reg, 5),
        "head1_fwd_right": round(float(sg_reg["head1_fwd_right"]), 5),
        "head1_fwd_perm": round(float(sg_reg["head1_fwd_perm"]), 5),
        "n_non_finite": _count_non_finite(sg_reg["right_df"], "specuni_score") + _count_non_finite(sg_reg["perm_df"], "specuni_score"),
    }
    sg_reg["right_df"].write_parquet(out_dir / f"{tag}_sg_right.parquet")
    sg_reg["perm_df"].write_parquet(out_dir / f"{tag}_sg_perm.parquet")

    # 1b. Primary Gate: Closed-Kuhn acquisition-matched derangement k64 SwapGuard (>=400/500 comparable floor)
    sg_rep = _eval_k64_closed_kuhn_swapguard(
        model, sg_reg["right_df"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v32 {tag} SG k64 closed-Kuhn] {json.dumps(sg_rep)}", flush=True)
    print(f"[v32 {tag} SG k64 registered (issuer export only)] {json.dumps(sg_reg_rep)}", flush=True)

    # 2. H1-k128 (normal + Zero-CE) & NP500-k128 (normal + Zero-CE) + live T4 FP16 cap120k peak VRAM
    res: dict = {
        "tag": tag,
        "ckpt": str(ckpt_path),
        "chunk_k": chunk_k,
        "max_frags_per_unit": max_frags_per_unit,
        "swapguard_k64": sg_rep,
        "swapguard_k64_registered_table_perm": sg_reg_rep,
        "panels": {},
        "t4_vram_gib": {},
    }
    scored: dict[str, pl.DataFrame] = {}
    for pname, p_in_rel, p_ev_rel in (
        ("h1", "wide-donors/h1-k128-input", "eval/h1-k128"),
        ("np500", "wide-donors/np500-k128-input", "eval/np500-k128"),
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
        df_n = _score_panel_cap120k(
            model,
            qdf,
            cdf,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            device,
            id_col="bag_id",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            overflow_stats=ov,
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

        # Zero-CE check
        df_z = _score_panel_cap120k(
            model,
            qdf,
            cdf,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            device,
            id_col="bag_id",
            batch_queries=1,
            chunk_k=chunk_k,
            dmode=dmode,
            max_frags_per_unit=max_frags_per_unit,
            mask_zero_ce=True,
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
        print(f"[v32 {tag} {pname}] {json.dumps(res['panels'][pname])} vram={res['t4_vram_gib'][pname]}", flush=True)

    # 3. k128 SwapGuard (closed-Kuhn acquisition-matched derangement)
    res["swapguard_k128"] = _eval_k128_swapguard(
        model, scored["np500"], device, dmode=dmode, chunk_k=chunk_k, max_frags_per_unit=max_frags_per_unit
    )
    print(f"[v32 {tag} SG k128] {json.dumps(res['swapguard_k128'])}", flush=True)

    if fast_mid_check:
        res["elapsed_s"] = round(time.monotonic() - t0, 1)
        (out_dir / f"{tag}_mid_report.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"[v32 {tag} MID REPORT]", json.dumps(res, indent=2), flush=True)
        return res

    # 4. W1 Strict (2,736 queries) NoRAG + live T4 FP16 cap120k peak VRAM
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    ov_w1: dict[str, int] = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t_w0 = time.monotonic()
    w1_sc = _score_panel_cap120k(
        model,
        w1_b,
        w1_c,
        w1_pk / "spectra",
        w1_pk / "packed",
        device,
        id_col="bag_id",
        batch_queries=1,
        chunk_k=chunk_k,
        dmode=dmode,
        max_frags_per_unit=max_frags_per_unit,
        overflow_stats=ov_w1,
    )
    w1_wall = time.monotonic() - t_w0
    res["t4_vram_gib"]["w1"] = {
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
        "ms_per_q": round(1000.0 * w1_wall / max(1, w1_b.height), 1),
    }
    w1_sc.write_parquet(out_dir / f"{tag}_w1.parquet")
    w1_sl, _ = _score_w1_slices(w1_sc, "specuni_score")
    w1_fwd_sl, _ = _score_w1_slices(w1_sc, "specuni_ll_fwd")
    res["panels"]["w1"] = {
        "norag": w1_sl,
        "ll_fwd": w1_fwd_sl,
        "n_nan": _count_non_finite(w1_sc, "specuni_score"),
        "overflow_stats": ov_w1,
    }
    print(f"[v32 {tag} w1] norag={json.dumps(w1_sl)} ll_fwd={json.dumps(w1_fwd_sl)} vram={res['t4_vram_gib']['w1']}", flush=True)

    # 5. Compute honest gates BEFORE exporting issuer parquets
    all_n_nan = sum(int(res["panels"][p]["n_nan"]) for p in ("h1", "np500", "w1"))
    all_ov_rem = sum(_overflow_remaining_total(res["panels"][p].get("overflow_stats")) for p in ("h1", "np500", "w1"))
    max_vram = max(float(res["t4_vram_gib"][p]["peak_alloc_gib"]) for p in ("h1", "np500", "w1"))
    res["max_fp16_alloc_gib"] = round(max_vram, 3)
    res["stage1_promotion_pass"] = bool(
        sg_rep["gate_pass"]
        and res["swapguard_k128"]["gate_pass"]
        and all_n_nan == 0
        and all_ov_rem == 0
        and abs(res["panels"]["h1"]["zeroce_drop"]) <= 0.005
        and max_vram <= 4.5
        and res["panels"]["h1"]["norag"] > 0.29677
        and res["panels"]["w1"]["norag"]["strict_2736"] > 0.40944
        and res["panels"]["np500"]["norag"] > 0.63873
    )
    res["beats_v30_h1_ceiling"] = bool(res["panels"]["h1"]["norag"] > 0.31110)
    res["overall_gate_pass"] = bool(res["stage1_promotion_pass"] and res["beats_v30_h1_ceiling"])

    # 6. Export pure-physics parquets (gated on stage1_promotion_pass unless allow_diagnostic_export=True)
    if export_issuer_dir is not None and (res["stage1_promotion_pass"] or allow_diagnostic_export):
        export_issuer_dir.mkdir(parents=True, exist_ok=True)
        col_map = {
            "specuni_score": "su32_score",
            "specuni_ll_fwd": "su32_ll_fwd",
            "specuni_r_cross": "su32_r_cross",
            "specuni_s_duel": "su32_s_duel",
        }

        def _export_one(df_in: pl.DataFrame, out_name: str, qid_col: str = "qid") -> None:
            qcol = qid_col if qid_col in df_in.columns else "bag_id"
            keep = [pl.col(qcol).cast(pl.Int64).alias("qid")]
            if "ik14" in df_in.columns:
                keep.append(pl.col("ik14").cast(pl.String))
            if "metric_key" in df_in.columns:
                keep.append(pl.col("metric_key").cast(pl.String))
            for src_c, dst_c in col_map.items():
                if src_c in df_in.columns:
                    keep.append(pl.col(src_c).cast(pl.Float64).alias(dst_c))
            df_in.select(keep).write_parquet(export_issuer_dir / out_name)

        _export_one(w1_sc, "w1.parquet", qid_col="qid")
        _export_one(scored["h1"], "h1.parquet", qid_col="qid")
        _export_one(scored["np500"], "np500.parquet", qid_col="qid")
        _export_one(sg_reg["right_df"], "sg_right.parquet", qid_col="qid")
        _export_one(sg_reg["perm_df"], "sg_perm.parquet", qid_col="qid")
        res["export_issuer_dir"] = str(export_issuer_dir)
        res["export_mode"] = "promoted_stage1" if res["stage1_promotion_pass"] else "diagnostic_only"
        print(f"[v32 {tag}] Exported Clean Slim-Stack Issuer v2.1 plug-in parquets ({res['export_mode']}) to {export_issuer_dir}", flush=True)
    elif export_issuer_dir is not None:
        res["export_issuer_dir"] = None
        res["export_mode"] = "blocked_by_gate"
        print(f"[v32 {tag}] Blocked Issuer export because stage1_promotion_pass=False", flush=True)

    # 7. Paired comparison vs v31 Stage 1 if parquets exist
    v31_dir = DATA / "tmp/specuni_v31_fullcorpus_20261205/gate_v31_s1_8000"
    if (v31_dir / "v31_s1_8000_h1.parquet").is_file():
        res["vs_v31_s1"] = {}
        for pn, ev_rel, v31_fn in (
            ("h1", "eval/h1-k128", "v31_s1_8000_h1.parquet"),
            ("np500", "eval/np500-k128", "v31_s1_8000_np500.parquet"),
        ):
            lbl_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124" / ev_rel / "bags.parquet").filter(
                pl.col("variant") == "primary"
            )
            qo = lbl_b.select("bag_id", pl.col("truth_key" if "truth_key" in lbl_b.columns else "bag_id").alias("_fam"))
            fams = qo["_fam"].to_numpy()
            da = scored[pn]
            db = pl.read_parquet(v31_dir / v31_fn)
            ma = qo.join(mrr25_per_query(da, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            mb = qo.join(mrr25_per_query(db, "bag_id", "is_true", "specuni_score"), on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()
            res["vs_v31_s1"][pn] = {
                "v32": round(float(ma.mean()), 5),
                "v31_s1": round(float(mb.mean()), 5),
                "boot": paired_family_bootstrap(ma, mb, fams),
            }

    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / f"{tag}_gate_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[v32 {tag} GATE REPORT]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SpecUni v32-DeepScale driver")
    ap.add_argument(
        "--stages",
        type=str,
        required=True,
        help="Comma-separated stages: profile,stage1,stage2,mid_check,gate",
    )
    ap.add_argument("--v5-run-dir", type=Path, default=V6B_RUN_DIR)
    ap.add_argument("--v5-ckpt-name", type=str, default="ema_best.pt")
    ap.add_argument("--tanimoto-hard-dir", type=Path, default=DATA / "cache/specuni_libopen2_tanimoto_hard_v4h2_k24_v2")
    ap.add_argument("--tanimoto-hard-frac", type=float, default=0.55)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v32_deepscale_20261205")
    ap.add_argument("--s1-dir", type=Path, default=RUNS / "specuni/v32_deepscale_stage1")
    ap.add_argument("--s2-dir", type=Path, default=RUNS / "specuni/v32_deepscale_stage2")
    ap.add_argument("--gate-ckpt", type=Path, default=None)
    ap.add_argument("--gate-tag", type=str, default="v32")
    ap.add_argument("--export-issuer-dir", type=Path, default=None)
    ap.add_argument("--cross-layers", type=int, default=6)
    ap.add_argument("--duel-axial-layers", type=int, default=4)
    ap.add_argument("--s1-steps", type=int, default=10000)
    ap.add_argument("--s2-steps", type=int, default=5000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch-bags", type=int, default=12)
    ap.add_argument("--lo2-batch-bags", type=int, default=12)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--train-s-max", type=int, default=4)
    ap.add_argument("--lo2-frac", type=float, default=0.65)
    ap.add_argument("--domain-weights", type=str, default=DEFAULT_DOMAIN_WEIGHTS)
    ap.add_argument("--bag-ce-drop-prob", type=float, default=0.25)
    ap.add_argument("--recip-pair-frac", type=float, default=0.75)
    ap.add_argument("--recip-weight", type=float, default=0.35)
    ap.add_argument("--s1-perm-weight", type=float, default=0.40)
    ap.add_argument("--s2-perm-weight", type=float, default=0.45)
    ap.add_argument("--s2-fwd-perm-weight", type=float, default=0.45)
    ap.add_argument("--s2-lr", type=float, default=1.5e-4)
    ap.add_argument("--s2-fwd-lr-scale", type=float, default=0.03)
    ap.add_argument("--s2-l2sp-weight", type=float, default=1500.0)
    ap.add_argument("--s2-bilat-gen-weight", type=float, default=0.30)
    ap.add_argument("--eval-chunk-k", type=int, default=24)
    ap.add_argument("--max-frags-per-unit", type=int, default=120000)
    ap.add_argument("--allow-diagnostic-export", action="store_true")
    ap.add_argument("--prefetch-workers", type=int, default=min(4, max(2, grant())))
    ap.add_argument("--profile-steps", type=int, default=50)
    ap.add_argument("--freeze-head1", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--freeze-latent-ce", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-checkpoint-layers", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if st == "profile":
            run_profile(args, device)
        elif st == "stage1":
            cli = [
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
                "--cross-layers", str(args.cross_layers),
                "--duel-axial-layers", str(args.duel_axial_layers),
                "--layerscale-init", "0.28",
                "--use-real-frag-atoms",
                "--use-nl-pair-bias",
                "--use-nl-triangle",
                "--use-attn-pooling",
                "--use-latent-ce",
                "--ce-drop-prob", "0.50",
                "--bag-ce-drop-prob", str(args.bag_ce_drop_prob),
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
                "--domain-weights", str(args.domain_weights),
                "--grad-checkpoint-layers" if args.grad_checkpoint_layers else "--no-grad-checkpoint-layers",
                "--freeze-head1",
                "--freeze-latent-ce",
                "--detach-fwd-from-list",
                "--lr", "3e-4",
                "--l2sp-weight", "0.0",
                "--bilat-gen-weight", "0.0",
                "--s3-perm-weight", str(args.s1_perm_weight),
                "--fwd-perm-weight", "0.0",
                "--perm-ramp-start", "400",
                "--perm-ramp-steps", "1200",
                "--total-steps", str(args.s1_steps),
                "--stop-step", str(args.stop_step),
                "--wall-budget-s", "0",
                "--warmup-steps", "400",
                "--prefetch-workers", str(args.prefetch_workers),
                "--compile" if args.compile else "--no-compile",
                "--seed", str(args.seed),
            ]
            train_main(cli)
        elif st == "stage2":
            s1_ema = args.s1_dir / "ema_stage2a.pt"
            if not s1_ema.is_file():
                raise FileNotFoundError(f"Missing Stage-1 EMA checkpoint: {s1_ema}")
            cli = [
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
                "--cross-layers", str(args.cross_layers),
                "--duel-axial-layers", str(args.duel_axial_layers),
                "--layerscale-init", "0.28",
                "--use-real-frag-atoms",
                "--use-nl-pair-bias",
                "--use-nl-triangle",
                "--use-attn-pooling",
                "--use-latent-ce",
                "--ce-drop-prob", "0.50",
                "--bag-ce-drop-prob", str(args.bag_ce_drop_prob),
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
                "--domain-weights", str(args.domain_weights),
                "--grad-checkpoint-layers",
                "--no-freeze-head1",
                "--freeze-latent-ce",
                "--no-detach-fwd-from-list",
                "--lr", str(args.s2_lr),
                "--backbone-lr-scale", str(args.s2_fwd_lr_scale),
                "--bottom-gnn-lr-scale", str(args.s2_fwd_lr_scale),
                "--bottom-gnn-layers", "3",
                "--cascade-lr-scale", str(args.s2_fwd_lr_scale),
                "--l2sp-weight", str(args.s2_l2sp_weight),
                "--bilat-gen-weight", str(args.s2_bilat_gen_weight),
                "--s3-perm-weight", str(args.s2_perm_weight),
                "--fwd-perm-weight", str(args.s2_fwd_perm_weight),
                "--perm-ramp-start", "0",
                "--perm-ramp-steps", "200",
                "--total-steps", str(args.s2_steps),
                "--stop-step", str(args.stop_step),
                "--wall-budget-s", "0",
                "--warmup-steps", "200",
                "--prefetch-workers", str(args.prefetch_workers),
                "--compile" if args.compile else "--no-compile",
                "--seed", str(args.seed + 1000),
            ]
            train_main(cli)
        elif st == "mid_check":
            ckpt = args.gate_ckpt or (args.s2_dir / "ema_step2500.pt")
            run_gate(
                ckpt,
                args.out_work / f"mid_{args.gate_tag}",
                device,
                tag=args.gate_tag,
                chunk_k=int(args.eval_chunk_k),
                max_frags_per_unit=int(args.max_frags_per_unit),
                fast_mid_check=True,
            )
        elif st == "gate":
            ckpt = args.gate_ckpt or (args.s2_dir / "ema_stage2a.pt")
            run_gate(
                ckpt,
                args.out_work / f"gate_{args.gate_tag}",
                device,
                tag=args.gate_tag,
                chunk_k=int(args.eval_chunk_k),
                max_frags_per_unit=int(args.max_frags_per_unit),
                fast_mid_check=False,
                export_issuer_dir=args.export_issuer_dir,
                allow_diagnostic_export=bool(args.allow_diagnostic_export),
            )
        else:
            raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
