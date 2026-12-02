"""Benchmark `Stage1-v15-Rescore`: Pure-physics `Stage1-Unified v5` shortlist rescue on H1 & NP500 + live `v10-Native` Arm D.

Measures:
  1. H1 (`154q`, `ranked.parquet` top-1,000 & top-2,000, ZERO `pc_sids`):
     - `Recall@48`, `Recall@80`, `Recall@128` for legacy `release` vs union (`48+32`, `64+16`, `72+8`)
       and log-rank blends (`alpha in {0.25, 0.50, 0.75}`).
     - Exact recovery of the `8/154` Stage-1 shortlist misses (`ranks 615-5358`) and `2/154` `release`-cut misses.
     - GPU runtime, throughput (`mols/s`), projected 400q runtime, and peak VRAM (`< 2 GiB`).
  2. NP500 (`500q`, `table.parquet` `815k` DB rows & `table_perm`):
     - `Recall@48`, `Recall@80`, `Recall@128` for `kin2` vs `kin2 + alpha * v5` and union policies.
     - Exact SwapGuard gate (`table_perm <= 0.100`, `median_rho <= 0.250`).
  3. End-to-End Live FP16 `v10-Native` (`Arm D`, `k_member=80 / top_k=96`, `library_gnps 404k` + `SpecEmbed-ANN v1` + `C1PeakFormer v2`):
     - Control (`release` top-80) vs rescued `Stage1-v15-Rescore` slate(s) on `H1` (`154q`):
       `MRR@25`, `Top-1`, `Top-5`, `Recall@25` across `default`, `wc2_light`, `wc2=0`, and `norag`.

Strict compliance: ZERO NIST, ZERO `pc_sids`, ZERO `s2` as Stage-2 feature, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_R0 = Path(__file__).resolve().parents[2]
_REPO_ROOT = _R0 if (_R0 / "data/corpus").is_dir() else (
    _R0.parents[1] if len(_R0.parents) >= 2 and (_R0.parents[1] / "data/corpus").is_dir() else _R0
)
if str(_R0 / "src") not in sys.path:
    sys.path.insert(0, str(_R0 / "src"))
os.environ.setdefault("CASMI_CACHE_ROOT", str(_REPO_ROOT / "data/cache"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.stage1_unified.eval import (  # noqa: E402
    _score_df_per_scan,
    encode_molecules_packed_eval,
    encode_scans_packed,
    load_stage1_unified,
)
from casmi.treecross.eval import _mrr25_denom  # noqa: E402
from casmi.v8_unify.replay import eval_issued_rr, load_h1_panel  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_CKPT,
    DEFAULT_SPECEMBED_INDEX,
    DEFAULT_SPECUNI_CKPTS,
    V10NativeConfig,
    allocate_v10_native_slots,
    serve_v10_native,
)
from casmi.v10_native.stage1_rescore import (  # noqa: E402
    DEFAULT_STAGE1_UNIFIED_CKPT,
    Stage1RescoreConfig,
    compute_blended_score,
    fuse_stage1_rescore_slate,
    rescore_candidates_stage1_v5,
)

WC2_PROFILES: dict[str, dict[str, float]] = {
    "default": {"w_c2_lo": 0.55, "w_c2_hi": 1.65},
    "wc2_light": {"w_c2_lo": 0.20, "w_c2_hi": 0.60},
    "wc2_0_pure_rag": {"w_c2_lo": 0.0, "w_c2_hi": 0.0},
}


def _recall_at_ks(
    df: pl.DataFrame,
    owners: pl.DataFrame,
    score_col: str,
    ks: tuple[int, ...] = (48, 80, 128),
    *,
    n_total: int,
) -> dict[str, float | int]:
    """Compute Recall@K on `df` (`qid`, `ik14`, `score_col`) against `owners` (`qid`, `t_ik14`)."""
    dedup = (
        df.select("qid", "ik14", pl.col(score_col).cast(pl.Float64).alias("__sc"))
        .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("__rk"))
    )
    hits = (
        dedup.join(owners, on="qid", how="inner")
        .filter(pl.col("ik14") == pl.col("t_ik14"))
        .group_by("qid")
        .agg(pl.col("__rk").min().alias("rk"))
    )
    out: dict[str, float | int] = {"n_total": n_total, "in_pool": hits.height}
    for k in ks:
        c = hits.filter(pl.col("rk") <= k).height
        out[f"r{k}_hits"] = c
        out[f"r{k}"] = round(c / max(n_total, 1), 5)
        out[f"miss{k}"] = n_total - c
    return out


def _eval_union_recall(
    legacy_df: pl.DataFrame,
    pool_df: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    k_legacy: int,
    k_total: int,
    legacy_col: str,
    v5_col: str,
    n_total: int,
) -> tuple[dict[str, float | int], set[int]]:
    """Compute exact Recall@`k_total` for `legacy` top-`k_legacy` UNION `v5` top-`(k_total - k_legacy)`."""
    leg_top = (
        legacy_df.select("qid", "ik14", pl.col(legacy_col).cast(pl.Float64).alias("__leg"))
        .sort(["qid", "__leg", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(k_legacy)
        .select("qid", "ik14")
    )
    k_v5 = k_total - k_legacy
    if k_v5 > 0:
        v5_top = (
            pool_df.select("qid", "ik14", pl.col(v5_col).cast(pl.Float64).alias("__v5"))
            .sort(["qid", "__v5", "ik14"], descending=[False, True, False], nulls_last=True)
            .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
            .join(leg_top, on=["qid", "ik14"], how="anti")
            .group_by("qid", maintain_order=True)
            .head(k_v5)
            .select("qid", "ik14")
        )
        union_df = pl.concat([leg_top, v5_top], how="vertical")
    else:
        union_df = leg_top
    hits = (
        union_df.join(owners, on="qid", how="inner")
        .filter(pl.col("ik14") == pl.col("t_ik14"))["qid"]
        .unique()
        .to_list()
    )
    hit_set = {int(q) for q in hits}
    return {
        "k_legacy": k_legacy,
        "k_v5": k_v5,
        "k_total": k_total,
        "hits": len(hit_set),
        "recall": round(len(hit_set) / max(n_total, 1), 5),
        "misses": n_total - len(hit_set),
    }, hit_set


def bench_h1_stage1(
    data_root: Path,
    model,
    device: torch.device,
) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """Benchmark Stage1-Unified v5 rescue on H1 (`154q`, `ranked.parquet` top-1,000 & top-2,000)."""
    panel = load_h1_panel(data_root, include_archived_plugins=False)
    owners = panel.owners.with_columns(pl.col("truth_key").str.slice(0, 14).alias("t_ik14")).select("qid", "t_ik14")
    n_q = owners.height
    h1_base = check_unsealed(data_root / "tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1")
    plan = json.loads((h1_base / "plan.json").read_text())
    ranked_path = check_unsealed(Path(plan["ranked"]))
    h1_q = pl.read_parquet(h1_base / "queries.parquet")
    q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in h1_q.select("qid", "spectra").iter_rows()}
    spec_store = check_unsealed(h1_base / "frozen/data/test/spectra_store")

    # Control: legacy release on base-slots member (~hyp)
    mem_slots = panel.slots.filter(~pl.col("hyp"))
    ctrl_rec = _recall_at_ks(mem_slots, owners, "release", (48, 80, 128), n_total=n_q)
    ctrl_top80_hits = set(
        mem_slots.sort(["qid", "release", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(80)
        .join(owners, on="qid", how="inner")
        .filter(pl.col("ik14") == pl.col("t_ik14"))["qid"]
        .unique()
        .to_list()
    )
    all_slots_hits = set(
        panel.slots.join(owners, on="qid", how="inner")
        .filter(pl.col("ik14") == pl.col("t_ik14"))["qid"]
        .unique()
        .to_list()
    )

    # Load top-2,000 DB-member (~generated) rows per query from ranked.parquet (score used ONLY to define pool)
    pool2k = (
        pl.scan_parquet(ranked_path)
        .with_columns(pl.col("qid").cast(pl.Int64))
        .select("qid", "ik14", "smiles", "formula", "score", "generated")
        .filter(~pl.col("generated").fill_null(False))
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .group_by("qid", maintain_order=True)
        .head(2000)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("pool_rk"))
        .collect()
    )
    pool1k = pool2k.filter(pl.col("pool_rk") <= 1000)

    # Time top-1,000 and top-2,000 with Stage1-Unified v5 (pure physics, ZERO pc_sids, ZERO s2)
    sc_1k, perf_1k = rescore_candidates_stage1_v5(
        pool1k.drop("score"),
        q_to_sids,
        device,
        model=model,
        spectra_store_dir=spec_store,
        agg="colbert",
        block_queries=16,
    )
    sc_2k, perf_2k = rescore_candidates_stage1_v5(
        pool2k.drop("score"),
        q_to_sids,
        device,
        model=model,
        spectra_store_dir=spec_store,
        agg="colbert",
        block_queries=16,
    )
    perf_1k["proj_400q_gpu_s"] = round(perf_1k["gpu_encode_s"] * 400.0 / n_q, 3)
    perf_2k["proj_400q_gpu_s"] = round(perf_2k["gpu_encode_s"] * 400.0 / n_q, 3)
    print(
        f"[H1 Stage1-v5] top-1000: {perf_1k['n_unique_mols']:,} uniq mols in {perf_1k['gpu_encode_s']:.2f}s GPU "
        f"({perf_1k['mols_per_s']:,.0f} mols/s, proj 400q={perf_1k['proj_400q_gpu_s']:.2f}s, "
        f"VRAM={perf_1k['peak_vram_gib']:.3f} GiB)",
        flush=True,
    )
    print(
        f"[H1 Stage1-v5] top-2000: {perf_2k['n_unique_mols']:,} uniq mols in {perf_2k['gpu_encode_s']:.2f}s GPU "
        f"({perf_2k['mols_per_s']:,.0f} mols/s, proj 400q={perf_2k['proj_400q_gpu_s']:.2f}s, "
        f"VRAM={perf_2k['peak_vram_gib']:.3f} GiB)",
        flush=True,
    )

    pool1k = pool1k.with_columns(pl.Series("s1_v5_score", sc_1k))
    pool2k = pool2k.with_columns(pl.Series("s1_v5_score", sc_2k))

    # Inspect the exact 8 Stage-1 shortlist misses (in ranked.parquet, NOT in base-slots)
    stage1_miss_qids = set(
        pool2k.join(owners, on="qid", how="inner")
        .filter(pl.col("ik14") == pl.col("t_ik14"))["qid"]
        .unique()
        .to_list()
    ) - all_slots_hits

    results: dict = {
        "n_queries": n_q,
        "control_release": ctrl_rec,
        "stage1_misses_in_top2k": sorted(int(q) for q in stage1_miss_qids),
        "perf_top1000": perf_1k,
        "perf_top2000": perf_2k,
        "pools": {},
    }

    for pname, pdf in (("top1000", pool1k), ("top2000", pool2k)):
        p_res: dict = {}
        p_res["v5_standalone"] = _recall_at_ks(pdf, owners, "s1_v5_score", (48, 80, 128), n_total=n_q)
        # Union policies into k_member=80 (and also k=48 / k=128 variants)
        unions: dict = {}
        for k_leg, k_tot in ((48, 80), (64, 80), (72, 80), (32, 48), (96, 128), (112, 128)):
            urec, hset = _eval_union_recall(
                mem_slots,
                pdf,
                owners,
                k_legacy=k_leg,
                k_total=k_tot,
                legacy_col="release",
                v5_col="s1_v5_score",
                n_total=n_q,
            )
            gained = sorted(hset - ctrl_top80_hits)
            lost = sorted(ctrl_top80_hits - hset)
            rescued_s1 = sorted(hset & stage1_miss_qids)
            urec["gained_vs_ctrl80"] = gained
            urec["lost_vs_ctrl80"] = lost
            urec["rescued_s1_misses"] = rescued_s1
            unions[f"union_{k_leg}_{k_tot - k_leg}_k{k_tot}"] = urec
        p_res["unions"] = unions

        # Pure-rank blend (-log1p(pool_rk) + alpha * -log1p(v5_rk))
        blends: dict = {}
        q_np = pdf["qid"].to_numpy()
        leg_rk_neg = -pdf["pool_rk"].to_numpy().astype(np.float64)
        v5_np = pdf["s1_v5_score"].to_numpy().astype(np.float64)
        for alpha in (0.25, 0.50, 0.75):
            bl = compute_blended_score(leg_rk_neg, v5_np, q_np, alpha=alpha, kind="logrank")
            bdf = pdf.with_columns(pl.Series("bl_score", bl))
            blends[f"logrk_a{int(alpha * 100)}"] = _recall_at_ks(bdf, owners, "bl_score", (48, 80, 128), n_total=n_q)
        p_res["blends"] = blends
        results["pools"][pname] = p_res
        print(
            f"[H1 {pname}] ctrl R@80={ctrl_rec['r80']:.5f} ({ctrl_rec['r80_hits']}/{n_q}) | "
            f"union_48_32={unions['union_48_32_k80']['recall']:.5f} ({unions['union_48_32_k80']['hits']}/{n_q}, "
            f"+{len(unions['union_48_32_k80']['gained_vs_ctrl80'])}/-{len(unions['union_48_32_k80']['lost_vs_ctrl80'])}) | "
            f"union_64_16={unions['union_64_16_k80']['recall']:.5f} ({unions['union_64_16_k80']['hits']}/{n_q}, "
            f"+{len(unions['union_64_16_k80']['gained_vs_ctrl80'])}/-{len(unions['union_64_16_k80']['lost_vs_ctrl80'])}) | "
            f"union_72_8={unions['union_72_8_k80']['recall']:.5f} ({unions['union_72_8_k80']['hits']}/{n_q}, "
            f"+{len(unions['union_72_8_k80']['gained_vs_ctrl80'])}/-{len(unions['union_72_8_k80']['lost_vs_ctrl80'])})",
            flush=True,
        )

    return results, pool1k.drop("score"), pool2k.drop("score")


def bench_np500_stage1_and_swapguard(
    data_root: Path,
    model,
    device: torch.device,
) -> dict:
    """Benchmark Stage1-Unified v5 rescue + SwapGuard on NP500 (`500q`, `table.parquet` `815k` DB rows)."""
    arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    fp_sidecar = check_unsealed(data_root / "tmp/gemini_20261125/fp_sidecars/np500")
    tau = float(model.tau().item())
    alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
    scored_sg: dict[str, pl.DataFrame] = {}
    res: dict = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()

    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]

        qids = qdf["qid"].to_list()
        q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in qdf.select("qid", "spectra").iter_rows()}
        z_q_map = encode_scans_packed(model, qids, q_to_sids, tdir / "spectra", device)

        if name == "table_perm":
            eval_df = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("kin2")), on=jcols, how="inner")
                .with_columns(pl.col("kin2").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
            )
        else:
            eval_df = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("kin2")), on=jcols, how="left")
                .with_columns(pl.col("kin2").fill_null(-1e9))
                .with_columns(pl.col("kin2").rank(method="ordinal", descending=True).over("qid").alias("kin2_rk"))
            )

        uniq_rows = eval_df["row"].unique().sort().to_numpy().astype(np.int64)
        r2m = {int(r): i for i, r in enumerate(uniq_rows.tolist())}
        z_m, z_mf = encode_molecules_packed_eval(model, tdir / "packed", fp_sidecar, uniq_rows, device)
        sc = _score_df_per_scan(eval_df, "qid", "row", z_q_map, z_m, z_mf, r2m, tau, agg="colbert", alpha_form=alpha_f)
        eval_df = eval_df.with_columns(pl.Series("s1_v5_score", sc))

        if name == "table":
            n_q = qdf.height
            owners = (
                eval_df.filter(pl.col("is_true"))
                .select("qid", pl.col("ik14").alias("t_ik14"))
                .unique(subset=["qid"])
            )
            res["n_queries"] = n_q
            res["control_kin2_full"] = _recall_at_ks(eval_df, owners, "kin2", (48, 80, 128), n_total=n_q)
            res["pools"] = {}
            for pname, cap in (("top1000", 1000), ("top2000", 2000)):
                sub = eval_df.filter(pl.col("kin2_rk") <= cap)
                p_res: dict = {
                    "kin2": _recall_at_ks(sub, owners, "kin2", (48, 80, 128), n_total=n_q),
                    "v5_standalone": _recall_at_ks(sub, owners, "s1_v5_score", (48, 80, 128), n_total=n_q),
                    "blends": {},
                    "unions": {},
                }
                q_np = sub["qid"].to_numpy()
                kn_np = sub["kin2"].to_numpy().astype(np.float64)
                v5_np = sub["s1_v5_score"].to_numpy().astype(np.float64)
                for alpha in (0.25, 0.50, 0.75):
                    bl = compute_blended_score(kn_np, v5_np, q_np, alpha=alpha, kind="zscore")
                    bdf = sub.with_columns(pl.Series("bl_score", bl))
                    p_res["blends"][f"kin2_plus_v5_a{int(alpha * 100)}"] = _recall_at_ks(
                        bdf, owners, "bl_score", (48, 80, 128), n_total=n_q
                    )
                for k_leg, k_tot in ((48, 80), (64, 80), (72, 80), (32, 48), (96, 128)):
                    urec, _ = _eval_union_recall(
                        sub,
                        sub,
                        owners,
                        k_legacy=k_leg,
                        k_total=k_tot,
                        legacy_col="kin2",
                        v5_col="s1_v5_score",
                        n_total=n_q,
                    )
                    p_res["unions"][f"union_{k_leg}_{k_tot - k_leg}_k{k_tot}"] = urec
                res["pools"][pname] = p_res
                b50 = p_res["blends"]["kin2_plus_v5_a50"]
                u48 = p_res["unions"]["union_48_32_k80"]
                u64 = p_res["unions"]["union_64_16_k80"]
                print(
                    f"[NP500 {pname}] kin2 R@48/80/128={p_res['kin2']['r48']:.4f}/{p_res['kin2']['r80']:.4f}/{p_res['kin2']['r128']:.4f} | "
                    f"kin2+0.5*v5={b50['r48']:.4f}/{b50['r80']:.4f}/{b50['r128']:.4f} | "
                    f"union_48_32 R@80={u48['recall']:.4f} ({u48['hits']}/500) | "
                    f"union_64_16 R@80={u64['recall']:.4f} ({u64['hits']}/500)",
                    flush=True,
                )

            sg_df = eval_df.filter(pl.col("kin2_rk") <= 64)
            scored_sg["table"] = sg_df
            res["swapguard_table_mrr25"] = round(_mrr25_denom(sg_df, "qid", "is_true", "s1_v5_score", n_q), 5)
        else:
            scored_sg["table_perm"] = eval_df
            res["swapguard_table_perm_mrr25"] = round(
                _mrr25_denom(eval_df, "qid", "is_true", "s1_v5_score", qdf.height), 5
            )

    j_rp = (
        scored_sg["table"]
        .select("qid", "ik14", pl.col("s1_v5_score").alias("s_r"))
        .join(
            scored_sg["table_perm"].select("qid", "ik14", pl.col("s1_v5_score").alias("s_p")),
            on=["qid", "ik14"],
            how="inner",
        )
    )
    rhos = []
    for _, grp in j_rp.group_by("qid"):
        if grp.height >= 5:
            r = spearmanr(grp["s_r"].to_numpy(), grp["s_p"].to_numpy()).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    res["swapguard_median_rho"] = round(float(np.median(rhos)), 5) if rhos else float("nan")
    res["swapguard_pass"] = bool(res["swapguard_table_perm_mrr25"] <= 0.100 and res["swapguard_median_rho"] <= 0.250)
    res["np500_wall_s"] = round(time.monotonic() - t0, 2)
    res["peak_vram_gib"] = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 4) if device.type == "cuda" else 0.0
    )
    print(
        f"[NP500 SwapGuard] table={res['swapguard_table_mrr25']:.5f}, "
        f"perm={res['swapguard_table_perm_mrr25']:.5f} (<=0.100), "
        f"med_rho={res['swapguard_median_rho']:.5f} (<=0.250) -> "
        f"{'PASS' if res['swapguard_pass'] else 'FAIL'} (wall={res['np500_wall_s']:.1f}s, VRAM={res['peak_vram_gib']:.3f}G)",
        flush=True,
    )
    return res


def _run_v10_native_h1_arm(
    arm_name: str,
    slots: pl.DataFrame,
    owners: pl.DataFrame,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    workers: int,
) -> dict:
    """Run live FP16 `v10-Native Arm D` (`library_gnps 404k` + `SpecEmbed-ANN v1` + `C1PeakFormer v2`) on H1."""
    arm_out = out_dir / arm_name
    arm_out.mkdir(parents=True, exist_ok=True)
    pack_dir = check_unsealed(data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    pack_queries = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    cfg = V10NativeConfig(top_k=96, k_member=80, k_written=8, k_edit=8, batch_queries=1)
    ckpt_paths = [_REPO_ROOT / p for p in DEFAULT_SPECUNI_CKPTS]
    c1_ckpt = _REPO_ROOT / DEFAULT_C1_CKPT
    specembed_ckpt = _REPO_ROOT / DEFAULT_SPECEMBED_CKPT
    specembed_idx = _REPO_ROOT / DEFAULT_SPECEMBED_INDEX
    lib_gnps = _REPO_ROOT / DEFAULT_LIBRARY_GNPS

    h1_corpus = check_unsealed(data_root / "tmp/lead/h1e2e/run/tree/data/corpus")
    summary = serve_v10_native(
        slots=slots,
        pack_queries=pack_queries,
        spectra_dir=pack_dir / "spectra",
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=arm_out,
        config=cfg,
        workers=workers,
        query_store_dir=check_unsealed(data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"),
        reference_root=lib_gnps,
        hybrid_hits=check_unsealed(data_root / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet"),
        hybrid_queries=pack_dir / "queries.parquet",
        specembed_ckpt=specembed_ckpt,
        specembed_index_dir=specembed_idx,
        flash_reference_root=h1_corpus,
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=lib_gnps,
        c1_allow_cross_polarity=True,
        force_fp16=True,
    )
    scored_slate = pl.read_parquet(arm_out / "scored_slate.parquet")
    sweeps: dict[str, dict] = {}
    key_map: dict[str, str] | None = None
    for prof_name, overrides in WC2_PROFILES.items():
        dec_p = replace(cfg.decision, **overrides)
        _, top25, key_map, dec_diag = allocate_v10_native_slots(
            scored_slate, params=dec_p, top_slots=cfg.top_slots, key_map=key_map, workers=workers
        )
        rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
        sweeps[prof_name] = {
            "mrr25": round(float(rr.mean()), 5),
            "top1": round(float((ranks == 1).mean()), 5),
            "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
            "recall25": round(float((ranks >= 1).mean()), 5),
            "dup_metric_key_qids": dec_diag["dup_metric_key_qids"],
        }
    norag_slate = scored_slate.with_columns(pl.col("specuni_norag").alias("specuni_rag"))
    _, top25_nr, key_map, _ = allocate_v10_native_slots(
        norag_slate, params=cfg.decision, top_slots=cfg.top_slots, key_map=key_map, workers=workers
    )
    rr_nr, ranks_nr, _ = eval_issued_rr(top25_nr, owners, workers=workers)
    sweeps["norag"] = {
        "mrr25": round(float(rr_nr.mean()), 5),
        "top1": round(float((ranks_nr == 1).mean()), 5),
        "top5": round(float(((ranks_nr >= 1) & (ranks_nr <= 5)).mean()), 5),
        "recall25": round(float((ranks_nr >= 1).mean()), 5),
    }

    su_meta = summary.get("specuni", {})
    res = {
        "arm": arm_name,
        "slate_rows": scored_slate.height,
        "coverage": su_meta.get("coverage", 1.0),
        "nan_count": su_meta.get("nan_count", 0),
        "peak_vram_gib": su_meta.get("peak_vram_gib", 0.0),
        "specuni_wall_s": su_meta.get("wall_s", 0.0),
        "sweeps": sweeps,
    }
    print(
        f"[H1 v10-Native Arm D][{arm_name}] default={sweeps['default']['mrr25']:.5f} "
        f"(Top1={sweeps['default']['top1']:.4f}, Top5={sweeps['default']['top5']:.4f}, R@25={sweeps['default']['recall25']:.4f}) | "
        f"wc2_light={sweeps['wc2_light']['mrr25']:.5f} | wc2=0={sweeps['wc2_0_pure_rag']['mrr25']:.5f} "
        f"(R@25={sweeps['wc2_0_pure_rag']['recall25']:.4f}) | norag={sweeps['norag']['mrr25']:.5f} | "
        f"VRAM={res['peak_vram_gib']:.3f}G",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Stage1-v15-Rescore on H1 & NP500 + live v10-Native Arm D")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage1-ckpt", type=Path, default=_REPO_ROOT / DEFAULT_STAGE1_UNIFIED_CKPT)
    ap.add_argument("--skip-v10-native", action="store_true", help="Only run Stage-1 recall & SwapGuard")
    args = ap.parse_args()

    workers = compile_cache.grant()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = _REPO_ROOT / "data"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    with usage.Scope() as sc:
        model = load_stage1_unified(args.stage1_ckpt, device)
        h1_s1, pool1k, pool2k = bench_h1_stage1(data_root, model, device)
        np500_s1 = bench_np500_stage1_and_swapguard(data_root, model, device)

        # Free Stage1-Unified v5 before running live FP16 v10-Native Arm D
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        e2e_h1: dict = {}
        if not args.skip_v10_native:
            panel = load_h1_panel(data_root, include_archived_plugins=False)
            # 1. Control: legacy release top-80
            e2e_h1["ctrl_release_80"] = _run_v10_native_h1_arm(
                "ctrl_release_80", panel.slots, panel.owners, data_root, args.out_dir / "e2e_h1", device, workers
            )
            # 2. Treatment A: release top-64 union Stage1-Unified v5 top-16 (from top-1,000, highest H1 R@80)
            cfg_64_16 = Stage1RescoreConfig(mode="union", k_member=80, k_legacy=64, pool_top_n=1000)
            slots_64_16, fuse_64_16 = fuse_stage1_rescore_slate(panel.slots, pool1k, cfg=cfg_64_16)
            e2e_h1["union_64_16_top1k"] = _run_v10_native_h1_arm(
                "union_64_16_top1k", slots_64_16, panel.owners, data_root, args.out_dir / "e2e_h1", device, workers
            )
            e2e_h1["union_64_16_top1k"]["fuse_stats"] = fuse_64_16

            # 3. Treatment B: release top-48 union Stage1-Unified v5 top-32 (from top-1,000)
            cfg_48_32 = Stage1RescoreConfig(mode="union", k_member=80, k_legacy=48, pool_top_n=1000)
            slots_48_32, fuse_48_32 = fuse_stage1_rescore_slate(panel.slots, pool1k, cfg=cfg_48_32)
            e2e_h1["union_48_32_top1k"] = _run_v10_native_h1_arm(
                "union_48_32_top1k", slots_48_32, panel.owners, data_root, args.out_dir / "e2e_h1", device, workers
            )
            e2e_h1["union_48_32_top1k"]["fuse_stats"] = fuse_48_32

    report = {
        "stage1_ckpt": str(args.stage1_ckpt),
        "total_wall_s": round(time.monotonic() - t_all, 2),
        "usage": str(sc.report()),
        "h1_stage1": h1_s1,
        "np500_stage1": np500_s1,
        "h1_v10_native_arm_d": e2e_h1,
    }
    out_json = args.out_dir / "stage1_rescore_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[DONE] Saved report to {out_json} in {report['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
