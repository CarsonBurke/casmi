"""Comprehensive Head-to-Head Solo & Fused Evaluation for `E2E-v2-10xData-ZeroCE` vs Incumbent `E2E v10.2`.

Measures (strictly unsealed — NEVER touches sealed `H2`, zero NIST, zero `pc_sids`):
  1. Solo (`score_packed` FP16 + `score_s3_bags`):
     - `SwapGuard NP500-k64` (`table` + `table_perm`, `norag`, FP16): exact `right`, `perm` (MUST PASS `<= 0.100`),
       `median_rho` (MUST PASS `<= 0.250`), `r_iso_perm`, `ll_perm`, exact FP16 peak VRAM at `max_candidates=64`
       (target `<= 5.5 GiB`), and projected 2xT4 400q latency.
     - `NP500-K128` (`500q`, RAG & `norag`, stock & `fast_v1`) + **`NP500-ZeroCE`** (`100% CE=NaN` diagnostic vs `E2E v10.2`!).
     - `H1-K128` (`154q`, `0% CE`, RAG & `norag`, stock & `fast_v1`, plus `heavy >= 550 Da` & `minor`).
     - `W1` (`strict_2736`, `disjoint_1713`, `EnvNP`, `C1_175`, `C3 p_absent AUROC/Brier`).
  2. Live FP16 Fused Head-to-Head (`v10.5` / `v11` `SEv2-5m-V25` & `Alt4-orig`):
     - Scores 100.0% of exact `v10-Native` slates on `H1`, `NP500`, and `SwapGuard` via production
       `score_v10_native_orthogonal_physics` (`E2E-v2-10xData-ZeroCE`, `fast_v1` TTA, FP16), reusing cached
       `SEv2-5m-V25`, `Alt4-orig`, incumbent `E2E v10.2`, `TreeCross-TTA norag`, and `Fwd4.0b` arrays.
     - 5,000-draw paired family-cluster bootstrap comparing `+E2E-v2-10xData-ZeroCE` vs `+E2E v10.2` solo & 3-engine!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi import compile_cache, receipt  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.e2s.ktrain import keys_of  # noqa: E402
from casmi.isoformer.eval import score_bags  # noqa: E402
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.serve import score_packed  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.omni import evaluate as oeval  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_ORTHO_PACKAGE_V7,
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    fuse_orthogonal_physics_consensus,
    pack_v10_native_candidates,
)
from scripts.iso_unified.evaluate import paired  # noqa: E402
from scripts.v10_native.eval_v105_super_consensus import (  # noqa: E402
    _build_v4_clean_np500_hits,
    _compute_swapguard_metrics,
    _load_per_model_npz,
    _proj_2xt4_400q_min,
    _score_panel_ortho_live,
)
from scripts.w1_autopsy.inputs import load as load_w1_archive  # noqa: E402

DEFAULT_CKPT = Path("runs/isoformer/e2e_v2_10x_zeroce/best.pt")
DEFAULT_INCUMBENT = Path("runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt")
DEFAULT_BACKBONE = Path("runs/omni/omni-np/v5-cascade/ema_5176.pt")
DEFAULT_OUT = Path("data/tmp/e2e_v2_10x_zeroce_20261203/eval")

SEV2_5M_V25: list[str] = [
    "data10x_v1_sev2_pf3",
    "v7_arch_sev2_pf3",
    "v23_scale384_sev2_pf3",
    "data10x_v3_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
]
ALT4_ORIG: list[str] = [
    "data10x_v1_pf3_g8",
    "v7_arch_pf3_g8",
    "v23_scale384_zeroce_pf3",
    "data10x_v3_c1rag",
]


def _bag_rr(df: pl.DataFrame, id_col: str, score_cols: list[str], key_col: str = "key") -> pl.DataFrame:
    s = df.sort([id_col, "ik14"])
    ids = s[id_col].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    truth = s["is_true"].to_numpy()
    keys = s[key_col].to_numpy()
    out = {id_col: ids[starts]}
    for c in score_cols:
        out[c] = np.nan_to_num(grouped_rr(starts, truth, s[c].to_numpy().astype(np.float64), keys))
    return pl.DataFrame(out)


def _compare_pair(rr_df: pl.DataFrame, new_col: str, ref_col: str, fam_col: str, draws: int = 5000) -> dict:
    fam = rr_df[fam_col].to_numpy() if fam_col in rr_df.columns else np.arange(rr_df.height)
    a = rr_df[new_col].to_numpy()
    b = rr_df[ref_col].to_numpy()
    p = paired(a - b, fam, draws=draws)
    return {
        "n": int(rr_df.height),
        "new": round(float(a.mean()), 5),
        "ref": round(float(b.mean()), 5),
        "delta": round(float(p["delta"]), 5),
        "ci95": [round(float(x), 5) for x in p["ci95"]],
        "sig": bool(float(p["ci95"][0]) > 0.0 or float(p["ci95"][1]) < 0.0),
    }


def _ensure_bound_fp_sidecar(
    table_dir: Path,
    slate_qik: pl.DataFrame,
    row_smiles: pl.DataFrame,
    out_fp_dir: Path,
    *,
    workers: int = 2,
) -> tuple[Path, str]:
    """Build a trusted packed-header-bound CountFP sidecar for `score_packed` in ~2s (zero RDKit)."""
    mf = out_fp_dir / "manifest.json"
    if not mf.is_file():
        packed_hdr = table_dir / "packed/packed.json"
        n_packed = int(json.loads(packed_hdr.read_text())["molecules"])
        tbl = pl.read_parquet(table_dir / "table.parquet", columns=["qid", "ik14", "row", "ok"]).filter("ok").with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        need = tbl.join(slate_qik.select(pl.col("qid").cast(pl.Int64), "ik14").unique(), on=["qid", "ik14"], how="semi")
        uniq_rows = need.select(pl.col("row").cast(pl.Int64)).unique().join(
            row_smiles.select(pl.col("row").cast(pl.Int64), "smiles").unique("row"), on="row", how="inner"
        ).sort("row")
        build_fp_sidecar(
            out_fp_dir,
            n_packed,
            uniq_rows["row"].to_numpy(),
            uniq_rows["smiles"].to_list(),
            compute_missing=True,
            workers=workers,
            packed_header=packed_hdr,
        )
    return out_fp_dir, receipt.file_digest(mf)["sha256"]


def _ensure_edge_counts(table_dir: Path, bb_path: Path, slate_qik: pl.DataFrame | None = None) -> None:
    """Ensure `edges.npz` and `count.json` exist and match `count_basis` for `score_packed`."""
    if (table_dir / "edges.npz").is_file() and (table_dir / "count.json").is_file():
        return
    bb_cfg = oeval.network_config(bb_path, None)
    adducts = tuple(torch.load(bb_path, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    tbl = pl.read_parquet(table_dir / "table.parquet", columns=["qid", "ik14", "row", "ok"]).filter("ok")
    if slate_qik is not None:
        sl = slate_qik.select(pl.col("qid").cast(tbl.schema["qid"]), "ik14").unique()
        tbl = tbl.join(sl, on=["qid", "ik14"], how="semi")
    q_df = pl.read_parquet(table_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(tbl.schema["qid"])
    )
    rs_pairs = tbl.select("qid", "row").join(q_df, on="qid", validate="m:1").explode("spectra", empty_as_null=False)
    oeval.count(
        table_dir,
        bb_cfg,
        adducts,
        np.unique(keys_of(rs_pairs["row"], rs_pairs["spectra"])),
        lambda _msg: None,
    )
    gc.collect()
    torch.cuda.empty_cache()


def _swapguard_k64_solo(
    ckpt: Path,
    bb_path: Path,
    bb_sha: str,
    data_root: Path,
    out_dir: Path,
    *,
    workers: int,
    tta_mode: str | None = None,
    tag: str = "stock",
    resume: bool = False,
) -> dict:
    """Score SwapGuard NP500-k64 (`table` + `table_perm`) via `score_packed` in FP16 and measure VRAM + latency."""
    sg_arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    rc2_sg = check_unsealed(data_root / "tmp/v10_rc2_final_sel_20261202/unsealed_eval/swapguard")
    sg_sm = pl.read_parquet(sg_arch / "rows.parquet", columns=["qid", "ik14", "smiles"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).unique(["qid", "ik14"], keep="first")

    out_dir.mkdir(parents=True, exist_ok=True)
    res_pqs: dict[str, Path] = {}
    tel: dict[str, dict] = {}
    for split in ("table", "table_perm"):
        pq_out = out_dir / f"sg_{split}_{tag}.parquet"
        tel_out = out_dir / f"sg_{split}_{tag}.tel.json"
        res_pqs[split] = pq_out
        if resume and pq_out.is_file() and tel_out.is_file():
            tel[split] = json.loads(tel_out.read_text())
            continue
        slate_src = pl.read_parquet(rc2_sg / f"np500_{split}_k64.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        orig_fml = (
            pl.read_parquet(sg_arch / split / "table.parquet", columns=["qid", "ik14", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"], keep="first")
        )
        mat_dir = out_dir / f"mat_{split}"
        packed_dir = mat_dir / "packed"
        if not (packed_dir / "packed.json").is_file():
            mat_dir.mkdir(parents=True, exist_ok=True)
            work_in = (
                slate_src.drop("row")
                .join(sg_sm, on=["qid", "ik14"], how="inner")
                .join(orig_fml, on=["qid", "ik14"], how="left")
            )
            mat_slate, _ = pack_v10_native_candidates(work_in, packed_dir, workers=workers)
            mat_slate.select(
                pl.col("qid").cast(pl.UInt32),
                "ik14",
                pl.col("formula").fill_null("C"),
                pl.col("row").cast(pl.Int64),
                pl.lit(True).alias("ok"),
            ).write_parquet(mat_dir / "table.parquet")
            mat_slate.select(pl.col("row").cast(pl.Int64), "smiles").unique("row").write_parquet(mat_dir / "row_smiles.parquet")
            for name in ("spectra", "queries.parquet"):
                dst = mat_dir / name
                if not dst.exists():
                    dst.symlink_to((sg_arch / split / name).resolve())
        if not (mat_dir / "build.json").is_file():
            orig_b = json.loads((sg_arch / split / "build.json").read_text())
            pack_h = json.loads((packed_dir / "packed.json").read_text())
            (mat_dir / "build.json").write_text(
                json.dumps({"rows_id": pack_h["rows_id"], "store": orig_b["store"]}) + "\n"
            )
        slate_p = out_dir / f"slate_{split}.parquet"
        slate_src.select(pl.col("qid").cast(pl.UInt32), "ik14").write_parquet(slate_p)
        tbl_sm = pl.read_parquet(mat_dir / "row_smiles.parquet")
        fp_dir, fp_sha = _ensure_bound_fp_sidecar(
            mat_dir, slate_src, tbl_sm, out_dir / f"fp_bound_{split}", workers=workers
        )
        _ensure_edge_counts(mat_dir, bb_path, slate_src)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        configure_fp16()
        t0 = time.monotonic()
        rep = score_packed(
            ckpt,
            mat_dir,
            pq_out,
            slate=slate_p,
            backbone=bb_path,
            backbone_sha=bb_sha,
            allow_tuned_backbone=True,
            p_max_eval=256,
            max_candidates=64,
            max_units=1,
            workers=workers,
            compile_iso=False,
            graph_backbone=False,
            fp_sidecar=fp_dir,
            fp_sidecar_sha=fp_sha,
            also_norag=False,
            tta_mode=tta_mode,
        )
        wall_s = time.monotonic() - t0
        torch.use_deterministic_algorithms(False)
        n_q = int(slate_src["qid"].n_unique())
        tel[split] = {
            "wall_s": round(wall_s, 2),
            "n_queries": n_q,
            "ms_per_q": round(1000.0 * wall_s / max(1, n_q), 2),
            "proj_2xt4_400q_min": _proj_2xt4_400q_min(wall_s, n_q),
            "vram_reserved_gib": round(float(rep["reserved_bytes"]) / (1024**3), 3),
            "vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        }
        tel_out.write_text(json.dumps(tel[split], indent=2) + "\n")
        gc.collect()
        torch.cuda.empty_cache()

    # Compute exact SwapGuard metrics (score, ll_weighted, r_iso)
    base_rt = pl.read_parquet(rc2_sg / "np500_table_k64.parquet")
    base_pm = pl.read_parquet(rc2_sg / "np500_table_perm_k64.parquet")
    sc_rt = pl.read_parquet(res_pqs["table"]).with_columns(pl.col("qid").cast(pl.Int64))
    sc_pm = pl.read_parquet(res_pqs["table_perm"]).with_columns(pl.col("qid").cast(pl.Int64))
    j_rt = base_rt.join(sc_rt.select("qid", "ik14", "score", "ll_weighted", "r_iso"), on=["qid", "ik14"], how="left")
    j_pm = base_pm.join(sc_pm.select("qid", "ik14", "score", "ll_weighted", "r_iso"), on=["qid", "ik14"], how="left")
    assert j_rt["score"].is_finite().all() and j_pm["score"].is_finite().all(), "Non-finite SwapGuard scores!"

    metrics: dict[str, dict] = {}
    for col in ("score", "ll_weighted", "r_iso"):
        m = _compute_swapguard_metrics(j_rt, j_pm, col)
        # Also compute exact per-query median Spearman over the scored k=64 candidates
        rhos = []
        rt_g = j_rt.sort(["qid", "ik14"])
        pm_g = j_pm.sort(["qid", "ik14"])
        qids = rt_g["qid"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(qids) != 0) + 1, len(qids)]
        va = rt_g[col].to_numpy()
        vb = pm_g[col].to_numpy()
        for s0, s1 in zip(starts[:-1], starts[1:], strict=True):
            if s1 - s0 >= 3 and np.std(va[s0:s1]) > 0 and np.std(vb[s0:s1]) > 0:
                rho = spearmanr(va[s0:s1], vb[s0:s1]).statistic
                if np.isfinite(rho):
                    rhos.append(float(rho))
        m["median_rho_k64"] = round(float(np.median(rhos)) if rhos else 0.0, 5)
        metrics[col] = m

    return {
        "tag": tag,
        "telemetry": tel,
        "metrics": metrics,
        "pass_gate": bool(metrics["score"]["perm"] <= 0.100 and metrics["score"]["median_rho_k64"] <= 0.250),
    }


def _score_np500_zeroce(
    ckpt: Path,
    bb_path: Path,
    bb_sha: str,
    data_root: Path,
    out_pq: Path,
    *,
    workers: int,
    tta_mode: str | None = None,
    resume: bool = False,
) -> tuple[pl.DataFrame, dict]:
    """Score NP500-K128 with 100% CE=NaN (Zero-CE diagnostic) using a lightweight cloned read-table."""
    if resume and out_pq.is_file():
        return pl.read_parquet(out_pq), {"cached": True}

    src_tdir = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/read-table")
    bags_dir = check_unsealed(data_root / "tmp/iso_unified_20261124/eval/np500-k128")
    drawings_df = pl.read_parquet(
        check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/drawings.parquet"),
        columns=["row", "smiles"],
    )

    # Build a Zero-CE lightweight symlink view of read-table where ONLY spectra/ce.npy is all-NaN
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    bags = pl.read_parquet(bags_dir / "bags.parquet").filter(pl.col("variant") == "primary")
    lists = pl.read_parquet(bags_dir / "lists_s3.parquet").join(bags.select("bag_id"), on="bag_id", how="semi")
    slate_df = lists.select("qid", "ik14").unique(["qid", "ik14"])
    fp_dir, fp_sha = _ensure_bound_fp_sidecar(
        src_tdir, slate_df, drawings_df, out_pq.parent / "fp_bound_np500_k128", workers=workers
    )
    # Build a reusable Zero-CE symlink view of read-table where ONLY spectra/ce.npy is all-NaN
    zdir = out_pq.parent / "zdir_np500_zeroce"
    if not (zdir / "spectra/ce.npy").is_file():
        zdir.mkdir(parents=True, exist_ok=True)
        for item in src_tdir.iterdir():
            if item.name in ("edges.npz", "count.json"):
                continue
            if item.name == "spectra":
                sp_d = zdir / "spectra"
                sp_d.mkdir(parents=True, exist_ok=True)
                for f in item.iterdir():
                    if f.name == "ce.npy":
                        ce = np.load(f)
                        np.save(sp_d / "ce.npy", np.full_like(ce, np.nan))
                    elif not (sp_d / f.name).exists():
                        (sp_d / f.name).symlink_to(f.resolve())
            elif not (zdir / item.name).exists():
                (zdir / item.name).symlink_to(item.resolve())
    _ensure_edge_counts(zdir, bb_path, slate_df)

    slate_p = zdir / "slate_zeroce.parquet"
    if not slate_p.is_file():
        slate_df.write_parquet(slate_p)

    torch.cuda.empty_cache()
    configure_fp16()
    t0 = time.monotonic()
    rep = score_packed(
        ckpt,
        zdir,
        out_pq,
        slate=slate_p,
        backbone=bb_path,
        backbone_sha=bb_sha,
        allow_tuned_backbone=True,
        p_max_eval=256,
        max_candidates=128,
        max_units=1,
        workers=workers,
        compile_iso=False,
        graph_backbone=False,
        fp_sidecar=fp_dir,
        fp_sidecar_sha=fp_sha,
        also_norag=False,
        tta_mode=tta_mode,
    )
    wall_s = time.monotonic() - t0
    torch.use_deterministic_algorithms(False)
    gc.collect()
    torch.cuda.empty_cache()
    return pl.read_parquet(out_pq), {"wall_s": round(wall_s, 2), "vram_res_gib": round(float(rep["reserved_bytes"]) / (1024**3), 3)}


def _run_solo_eval(
    ckpt: Path,
    incumbent: Path,
    bb_path: Path,
    data_root: Path,
    out_dir: Path,
    *,
    workers: int,
    draws: int = 5000,
    resume: bool = False,
) -> dict:
    bb_sha = receipt.file_digest(bb_path)["sha256"]
    solo_dir = out_dir / "solo"
    solo_dir.mkdir(parents=True, exist_ok=True)
    eval_root = check_unsealed(data_root / "tmp/iso_unified_20261124/eval")
    wide_root = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors")
    fp_root = check_unsealed(data_root / "tmp/gemini_20261125/fp_sidecars")
    topo_lanes = check_unsealed(data_root / "tmp/iso_rag_20261125/e2e-topology-lanes")
    topo_w1 = check_unsealed(data_root / "tmp/iso_rag_20261125/e2e-topology-w1-full/w1-r25")
    tta_exp = check_unsealed(data_root / "tmp/e2e_tta_20261129/export/e2e_tta")

    report: dict = {}

    # 1. SwapGuard NP500-k64 (stock & fast_v1 TTA, FP16 VRAM <= 5.5 GiB check!)
    print("[SOLO 1/5] SwapGuard NP500-k64 (stock & fast_v1 FP16)...", flush=True)
    report["swapguard_stock"] = _swapguard_k64_solo(
        ckpt, bb_path, bb_sha, data_root, solo_dir / "sg", workers=workers, tta_mode=None, tag="stock", resume=resume
    )
    report["swapguard_fast_v1"] = _swapguard_k64_solo(
        ckpt, bb_path, bb_sha, data_root, solo_dir / "sg", workers=workers, tta_mode="fast_v1", tag="fast_v1", resume=resume
    )
    print(f"  SwapGuard stock: {json.dumps(report['swapguard_stock']['metrics']['score'])} vram={report['swapguard_stock']['telemetry']['table']['vram_reserved_gib']}G", flush=True)
    print(f"  SwapGuard fast_v1: {json.dumps(report['swapguard_fast_v1']['metrics']['score'])} vram={report['swapguard_fast_v1']['telemetry']['table']['vram_reserved_gib']}G", flush=True)

    # 2. H1-K128 (154q, 0% CE, RAG & norag)
    print("[SOLO 2/5] H1-K128 (RAG & norag)...", flush=True)
    h1_out = solo_dir / "h1-k128.parquet"
    h1_nr = solo_dir / "h1-k128-norag.parquet"
    if not (resume and h1_out.is_file() and h1_nr.is_file()):
        score_bags(
            ckpt, wide_root / "h1-k128-input",
            {"default": wide_root / "h1-k128-input/read-table"},
            h1_out,
            library_map={"default": topo_lanes / "h1-k128"},
            fp_map={"default": fp_root / "h1-k128"},
            backbone_ckpt=bb_path, backbone_sha256=bb_sha, cands=128, max_units=1, p_max_override=256,
            also_norag_out=h1_nr,
        )
        gc.collect()
        torch.cuda.empty_cache()

    h1_new = pl.read_parquet(h1_out)
    h1_new_nr = pl.read_parquet(h1_nr)
    h1_tta = pl.read_parquet(tta_exp / "h1-k128.parquet")
    h1_bags = pl.read_parquet(eval_root / "h1-k128/bags.parquet")
    h1_rows = pl.read_parquet(eval_root / "h1-k128/lists_s3.parquet").select("bag_id", "qid", "ik14", "key", "is_true")
    h1_j = (
        h1_rows
        .join(h1_new.select("bag_id", "qid", "ik14", new="score", new_ll="ll_weighted", new_r="r_iso"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(h1_new_nr.select("bag_id", "qid", "ik14", new_nr="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(h1_tta.select("bag_id", "qid", "ik14", v102="score_stock", v102_tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    h1_pri = h1_bags.filter(pl.col("variant") == "primary") if "variant" in h1_bags.columns else h1_bags
    h1_rr = h1_pri.join(_bag_rr(h1_j, "bag_id", ["new", "new_nr", "new_ll", "new_r", "v102", "v102_tta"]), on="bag_id", how="inner")
    fam_h1 = "family" if "family" in h1_rr.columns else "qid"
    report["h1_k128"] = {
        "vs_v102_stock": _compare_pair(h1_rr, "new", "v102", fam_h1, draws),
        "vs_v102_tta": _compare_pair(h1_rr, "new", "v102_tta", fam_h1, draws),
        "norag_mean": round(float(h1_rr["new_nr"].mean()), 5),
        "ll_mean": round(float(h1_rr["new_ll"].mean()), 5),
        "r_iso_mean": round(float(h1_rr["new_r"].mean()), 5),
    }
    print(f"  H1-K128: new={report['h1_k128']['vs_v102_stock']['new']} vs v10.2={report['h1_k128']['vs_v102_stock']['ref']} (delta={report['h1_k128']['vs_v102_stock']['delta']:+.5f}, norag={report['h1_k128']['norag_mean']}, ll={report['h1_k128']['ll_mean']})", flush=True)

    # 3. NP500-K128 (RAG & norag) + NP500-ZeroCE (new vs incumbent!)
    print("[SOLO 3/5] NP500-K128 (RAG & norag) + NP500-ZeroCE...", flush=True)
    np_out = solo_dir / "np500-k128.parquet"
    np_nr = solo_dir / "np500-k128-norag.parquet"
    if not (resume and np_out.is_file() and np_nr.is_file()):
        score_bags(
            ckpt, wide_root / "np500-k128-input",
            {"default": wide_root / "np500-k128-input/read-table"},
            np_out,
            library_map={"default": topo_lanes / "np500-k128"},
            fp_map={"default": fp_root / "np500"},
            backbone_ckpt=bb_path, backbone_sha256=bb_sha, cands=128, max_units=1, p_max_override=256,
            also_norag_out=np_nr,
        )
        gc.collect()
        torch.cuda.empty_cache()

    np_new = pl.read_parquet(np_out)
    np_new_nr = pl.read_parquet(np_nr)
    np_tta = pl.read_parquet(tta_exp / "np500-k128.parquet")
    np_bags = pl.read_parquet(eval_root / "np500-k128/bags.parquet")
    np_rows = pl.read_parquet(eval_root / "np500-k128/lists_s3.parquet").select("bag_id", "qid", "ik14", "key", "is_true")
    np_j = (
        np_rows
        .join(np_new.select("bag_id", "qid", "ik14", new="score", new_ll="ll_weighted", new_r="r_iso"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(np_new_nr.select("bag_id", "qid", "ik14", new_nr="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(np_tta.select("bag_id", "qid", "ik14", v102="score_stock", v102_tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    np_pri = np_bags.filter(pl.col("variant") == "primary") if "variant" in np_bags.columns else np_bags
    np_rr = np_pri.join(_bag_rr(np_j, "bag_id", ["new", "new_nr", "new_ll", "new_r", "v102", "v102_tta"]), on="bag_id", how="inner")
    fam_np = "family" if "family" in np_rr.columns else "qid"
    report["np500_k128"] = {
        "vs_v102_stock": _compare_pair(np_rr, "new", "v102", fam_np, draws),
        "vs_v102_tta": _compare_pair(np_rr, "new", "v102_tta", fam_np, draws),
        "norag_mean": round(float(np_rr["new_nr"].mean()), 5),
        "ll_mean": round(float(np_rr["new_ll"].mean()), 5),
        "r_iso_mean": round(float(np_rr["new_r"].mean()), 5),
    }

    # NP500-ZeroCE diagnostic (norag normal vs norag 100% CE=NaN for BOTH new & incumbent!)
    zce_new_df, zce_new_tel = _score_np500_zeroce(
        ckpt, bb_path, bb_sha, data_root, solo_dir / "np500_zeroce_new.parquet", workers=workers, resume=resume
    )
    zce_inc_df, zce_inc_tel = _score_np500_zeroce(
        incumbent, bb_path, bb_sha, data_root, solo_dir / "np500_zeroce_v102.parquet", workers=workers, resume=resume
    )
    np_inc_nr = pl.read_parquet(data_root / "tmp/e2e_v10_2_20261127/eval/np500-k128-norag.parquet")
    zce_j = (
        np_rows.join(np_pri.select("bag_id"), on="bag_id", how="semi")
        .join(np_new_nr.select("bag_id", "qid", "ik14", new_norm="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(np_inc_nr.select("bag_id", "qid", "ik14", v102_norm="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .with_columns(pl.col("qid").cast(pl.Int64))
        .join(zce_new_df.select(pl.col("qid").cast(pl.Int64), "ik14", new_zce="score"), on=["qid", "ik14"], how="inner")
        .join(zce_inc_df.select(pl.col("qid").cast(pl.Int64), "ik14", v102_zce="score"), on=["qid", "ik14"], how="inner")
    )
    zce_rr = np_pri.join(_bag_rr(zce_j, "bag_id", ["new_norm", "new_zce", "v102_norm", "v102_zce"]), on="bag_id", how="inner")
    report["np500_zeroce"] = {
        "new_vs_v102_zce": _compare_pair(zce_rr, "new_zce", "v102_zce", fam_np, draws),
        "new_zce_drop": round(float(zce_rr["new_zce"].mean() - zce_rr["new_norm"].mean()), 5),
        "v102_zce_drop": round(float(zce_rr["v102_zce"].mean() - zce_rr["v102_norm"].mean()), 5),
        "new_norm_norag": round(float(zce_rr["new_norm"].mean()), 5),
        "v102_norm_norag": round(float(zce_rr["v102_norm"].mean()), 5),
        "telemetry": {"new": zce_new_tel, "v102": zce_inc_tel},
    }
    print(
        f"  NP500-K128: new={report['np500_k128']['vs_v102_stock']['new']} vs v10.2={report['np500_k128']['vs_v102_stock']['ref']} "
        f"| ZeroCE: new={report['np500_zeroce']['new_vs_v102_zce']['new']} (drop={report['np500_zeroce']['new_zce_drop']:+.5f}) "
        f"vs v10.2={report['np500_zeroce']['new_vs_v102_zce']['ref']} (drop={report['np500_zeroce']['v102_zce_drop']:+.5f})",
        flush=True,
    )

    # 4. W1 (strict_2736, disjoint_1713, EnvNP, C1_175, C3 p_absent AUROC/Brier)
    print("[SOLO 4/5] W1 (2,736q RAG & norag)...", flush=True)
    w1_out = solo_dir / "w1.parquet"
    w1_nr = solo_dir / "w1-norag.parquet"
    if not (resume and w1_out.is_file() and w1_nr.is_file()):
        torch._dynamo.reset()
        torch._dynamo.config.recompile_limit = 64
        score_bags(
            ckpt, wide_root / "w1-input",
            {"default": data_root / "tmp/iso_unified_20261124/w1-packed"},
            w1_out,
            library_map={"default": topo_w1},
            fp_map={"default": fp_root / "w1"},
            backbone_ckpt=bb_path, backbone_sha256=bb_sha, cands=128, max_units=1, p_max_override=256,
            also_norag_out=w1_nr,
        )
        gc.collect()
        torch.cuda.empty_cache()

    w1_new = pl.read_parquet(w1_out)
    w1_new_nr = pl.read_parquet(w1_nr)
    w1_tta = pl.read_parquet(tta_exp / "w1.parquet")
    w1_eval_bags = pl.read_parquet(eval_root / "w1/bags.parquet")
    pack = load_w1_archive(data_root, include_v3=True)
    w1_q = pack.queries
    w1_r = (
        pack.rows.select("bag_id", "qid", "ik14", "key", "formula", "is_true")
        .join(w1_new.select("bag_id", "qid", "ik14", new="score", new_ll="ll_weighted", new_r="r_iso", new_p_abs="p_absent"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(w1_new_nr.select("bag_id", "qid", "ik14", new_nr="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(w1_tta.select("bag_id", "qid", "ik14", v102="score_stock", v102_tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    w1_rr = w1_q.join(_bag_rr(w1_r, "bag_id", ["new", "new_nr", "new_ll", "new_r", "v102", "v102_tta"]), on="bag_id", how="inner")
    strict = w1_rr.filter("guarded")
    disj = strict.filter(~pl.col("any_candidate_identity_donor"))
    envnp = strict.filter(pl.col("pool") == "np")
    c1_sub = strict.filter(pl.col("cls") == "C1")

    c3_df = (
        w1_new.group_by("bag_id").agg(pl.col("p_absent").first())
        .join(w1_eval_bags.select("bag_id", "bag_has_truth"), on="bag_id", how="inner")
    )
    y_abs = (~c3_df["bag_has_truth"].to_numpy()).astype(np.int32)
    p_abs = np.clip(c3_df["p_absent"].to_numpy().astype(np.float64), 0.0, 1.0)
    report["w1"] = {
        "strict_2736": _compare_pair(strict, "new", "v102", "family", draws),
        "strict_2736_vs_tta": _compare_pair(strict, "new", "v102_tta", "family", draws),
        "strict_norag": round(float(strict["new_nr"].mean()), 5),
        "disjoint_1713": _compare_pair(disj, "new", "v102", "family", draws),
        "envnp": _compare_pair(envnp, "new", "v102", "family", draws),
        "c1_175": _compare_pair(c1_sub, "new", "v102", "family", draws),
        "c3_p_absent": {
            "n": int(len(y_abs)),
            "auroc": round(float(roc_auc_score(y_abs, p_abs)), 5),
            "brier": round(float(np.mean((p_abs - y_abs) ** 2)), 5),
        },
    }
    print(
        f"  W1 strict={report['w1']['strict_2736']['new']} (vs {report['w1']['strict_2736']['ref']}, {report['w1']['strict_2736']['delta']:+.5f}), "
        f"disj={report['w1']['disjoint_1713']['new']}, EnvNP={report['w1']['envnp']['new']}, "
        f"C1={report['w1']['c1_175']['new']}, C3_AUROC={report['w1']['c3_p_absent']['auroc']}",
        flush=True,
    )
    return report


def _load_merged_per_model(panel: str, data_root: Path) -> dict[str, dict[str, np.ndarray]]:
    """Merge cached per-model SpecUni arrays across RC2, SEv2-406k, and SEv2-all4 on identical v10-Native slates."""
    merged: dict[str, dict[str, np.ndarray]] = {}
    if panel == "h1":
        paths = [
            data_root / "tmp/v10_rc2_final_sel_20261202/unsealed_eval/h1/per_model.npz",
            data_root / "tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/h1/per_model.npz",
            data_root / "tmp/specuni_stage2b_sev2_all4_20261202/live_h1_sg/h1/per_model.npz",
        ]
    elif panel == "np500":
        paths = [
            data_root / "tmp/v10_rc2_final_sel_20261202/unsealed_eval/np500/per_model.npz",
            data_root / "tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/np500/per_model.npz",
            data_root / "tmp/specuni_stage2b_sev2_all4_20261202/live_np500/np500/per_model.npz",
        ]
    elif panel in ("sg_table", "sg_table_perm"):
        s = "table" if panel == "sg_table" else "table_perm"
        paths = [
            data_root / f"tmp/v10_rc2_final_sel_20261202/unsealed_eval/swapguard/per_model_{s}.npz",
            data_root / f"tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/swapguard/per_model_{s}.npz",
            data_root / f"tmp/specuni_stage2b_sev2_all4_20261202/live_sg/swapguard/per_model_{s}.npz",
        ]
    else:
        raise ValueError(panel)
    for p in paths:
        if p.is_file():
            merged.update(_load_per_model_npz(p))
    return merged


def _eval_fused_panel(
    panel_name: str,
    slate_df: pl.DataFrame,
    v105_ortho: pl.DataFrame,
    new_e2e_col: np.ndarray,
    per_model: dict[str, dict[str, np.ndarray]],
    owners: pl.DataFrame,
    *,
    workers: int,
    draws: int = 5000,
) -> dict:
    """Compare SEv2-5m-V25 & Alt4 solo vs +E2E_v10.2 vs +E2E_v2_10x (both 1-eng and 3-eng v10.5/v11)."""
    qids = slate_df["qid"].to_numpy()
    dec = V10NativeDecisionParams()
    fams = owners["family"].to_numpy() if "family" in owners.columns else owners["truth_key"].to_numpy()
    key_map: dict[str, str] | None = None

    def _run_df(df_in: pl.DataFrame) -> tuple[float, float, np.ndarray]:
        nonlocal key_map
        _, top25, key_map, _diag = allocate_v10_native_slots(
            df_in, params=dec, top_slots=25, key_map=key_map, workers=workers, preserve_specuni_cross_channel=True
        )
        rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
        return float(rr.mean()), float((ranks == 1).mean()), rr

    base_ortho = slate_df.with_columns(
        pl.Series("phys_e2e_v102", v105_ortho["phys_e2e_tta"].to_numpy()),
        pl.Series("phys_e2e_v2", new_e2e_col),
        pl.Series("phys_tc_tta_norag", v105_ortho["phys_tc_tta_norag"].to_numpy()),
        pl.Series("phys_fwd40_bilat", v105_ortho["phys_fwd40_bilat"].to_numpy()),
    )
    out: dict = {}
    for arm_name, models in (("SEv2-5m-V25", SEV2_5M_V25), ("Alt4-orig", ALT4_ORIG)):
        if not all(m in per_model for m in models):
            continue
        s_rag, s_nr, s_fwd, s_pabs = combine_specuni_ensemble(
            [per_model[m]["rag"] for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            qids,
        )
        df_arm = base_ortho.with_columns(
            pl.Series("specuni_rag", s_rag),
            pl.Series("specuni_norag", s_nr),
            pl.Series("specuni_fwd", s_fwd),
            pl.Series("specuni_p_absent", s_pabs),
        )
        solo_mrr, solo_t1, solo_rr = _run_df(df_arm)
        arm_res: dict = {"solo": {"mrr25": round(solo_mrr, 5), "t1": round(solo_t1, 4)}}

        # Compare (a) +E2E_only (w_e2e=0.20 and 0.30) and (b) 3-engine v10.5 (0.20/0.15/0.20 and 0.30/0.15/0.30)
        for tag, cfg_o in (
            ("e2e_w20", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.0, w_fwd40=0.0)),
            ("e2e_w30", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.0, w_fwd40=0.0)),
            ("3eng_bal_20_15_20", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.15, w_fwd40=0.20)),
            ("3eng_v105_30_15_30", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.15, w_fwd40=0.30)),
        ):
            df_old, _ = fuse_orthogonal_physics_consensus(
                df_arm.with_columns(pl.col("phys_e2e_v102").alias("phys_e2e_tta")), cfg_o
            )
            df_new, _ = fuse_orthogonal_physics_consensus(
                df_arm.with_columns(pl.col("phys_e2e_v2").alias("phys_e2e_tta")), cfg_o
            )
            old_mrr, old_t1, old_rr = _run_df(df_old)
            new_mrr, new_t1, new_rr = _run_df(df_new)
            boot_vs_old = paired_family_bootstrap(old_rr, new_rr, fams, draws=draws)
            boot_vs_solo = paired_family_bootstrap(solo_rr, new_rr, fams, draws=draws)
            arm_res[tag] = {
                "e2e_v102": {"mrr25": round(old_mrr, 5), "t1": round(old_t1, 4)},
                "e2e_v2_10x": {"mrr25": round(new_mrr, 5), "t1": round(new_t1, 4)},
                "delta_v2_vs_v102": round(float(boot_vs_old["delta"]), 5),
                "ci_v2_vs_v102": [round(float(x), 5) for x in boot_vs_old["ci95"]],
                "delta_v2_vs_solo": round(float(boot_vs_solo["delta"]), 5),
                "ci_v2_vs_solo": [round(float(x), 5) for x in boot_vs_solo["ci95"]],
            }
        out[arm_name] = arm_res
    return out


def _run_fused_eval(
    ckpt: Path,
    bb_path: Path,
    data_root: Path,
    out_dir: Path,
    *,
    workers: int,
    draws: int = 5000,
    resume: bool = False,
) -> dict:
    device = torch.device("cuda")
    bb_sha = receipt.file_digest(bb_path)["sha256"]
    fused_dir = out_dir / "fused"
    fused_dir.mkdir(parents=True, exist_ok=True)

    rc2_dir = check_unsealed(data_root / "tmp/v10_rc2_final_sel_20261202/unsealed_eval")
    v105_dir = check_unsealed(data_root / "tmp/v105_super_consensus_20261202")
    ortho_cfg_e2e_only = OrthogonalPhysicsConfig(
        enabled=True, w_e2e=0.30, w_tc=0.0, w_fwd40=0.0, e2e_tta_mode="fast_v1", e2e_max_candidates=96
    )
    ortho_ckpts = replace(
        OrthogonalPhysicsCheckpoints.from_package_v7(DEFAULT_ORTHO_PACKAGE_V7),
        e2e_ckpt=ckpt,
        e2e_backbone_ckpt=bb_path,
        e2e_backbone_sha=bb_sha,
    )

    # 1. H1 live FP16 100%-coverage slate scoring
    print("[FUSED 1/3] Scoring 100% of v10-Native H1 slate with E2E-v2-10xData-ZeroCE...", flush=True)
    h1_panel = load_h1_panel(data_root, include_archived_plugins=False)
    h1_slate = pl.read_parquet(rc2_dir / "h1/scored_slate.parquet")
    h1_pack_dir = check_unsealed(data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    h1_q = pl.read_parquet(h1_pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    h1_new_o, h1_tel = _score_panel_ortho_live(
        panel_name="h1_e2e_v2",
        slate_df=h1_slate,
        pack_queries=h1_q,
        spectra_dir=h1_pack_dir / "spectra",
        query_store_dir=data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        ortho_cfg=ortho_cfg_e2e_only,
        ortho_ckpts=ortho_ckpts,
        device=device,
        workers=workers,
        out_dir=fused_dir / "h1",
        reference_root=data_root / "tmp/lead/h1e2e/run/tree/data/corpus",
        hybrid_hits=data_root / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
        hybrid_queries=h1_pack_dir / "queries.parquet",
        resume=resume,
    )

    # 2. NP500 live FP16 100%-coverage slate scoring (V4-clean hits)
    print("[FUSED 2/3] Scoring 100% of v10-Native NP500 slate with E2E-v2-10xData-ZeroCE...", flush=True)
    np_panel = load_np500_panel(data_root, include_archived_plugins=False)
    np_slate = pl.read_parquet(rc2_dir / "np500/scored_slate.parquet")
    np_tdir = check_unsealed(data_root / "tmp/verifier_20261122/np500/table")
    np_q = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    v4_hits_p, v4_excl, _ = _build_v4_clean_np500_hits(
        data_root, set(np_panel.owners["truth_key"].to_list()), fused_dir / "np500/np500_v4_clean_hits.parquet"
    )
    np_new_o, np_tel = _score_panel_ortho_live(
        panel_name="np500_e2e_v2",
        slate_df=np_slate,
        pack_queries=np_q,
        spectra_dir=np_tdir / "spectra",
        query_store_dir=data_root / "bench/np-series/input-v1/input/spectra_store",
        ortho_cfg=ortho_cfg_e2e_only,
        ortho_ckpts=ortho_ckpts,
        device=device,
        workers=workers,
        out_dir=fused_dir / "np500",
        reference_root=data_root / "library",
        hybrid_hits=v4_hits_p,
        hybrid_queries=np_tdir / "queries.parquet",
        rag_exclude_keys=v4_excl,
        resume=resume,
    )

    # 3. SwapGuard live FP16 100%-coverage slate scoring (`norag`)
    print("[FUSED 3/3] Scoring SwapGuard v10-Native slates with E2E-v2-10xData-ZeroCE...", flush=True)
    sg_arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    sg_rows_sm = (
        pl.read_parquet(sg_arch / "rows.parquet", columns=["qid", "ik14", "smiles", "formula"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .unique(["qid", "ik14"], keep="first")
    )
    sg_new_o: dict[str, pl.DataFrame] = {}
    sg_tel: dict[str, dict] = {}
    for split in ("table", "table_perm"):
        df_s = pl.read_parquet(rc2_dir / f"swapguard/np500_{split}_k64.parquet")
        enr = df_s.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        tdir_s = sg_arch / split
        q_s = pl.read_parquet(tdir_s / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sg_new_o[split], sg_tel[split] = _score_panel_ortho_live(
            panel_name=f"sg_{split}_e2e_v2",
            slate_df=enr,
            pack_queries=q_s,
            spectra_dir=tdir_s / "spectra",
            query_store_dir=data_root / "bench/np-series/input-v1/input/spectra_store",
            ortho_cfg=ortho_cfg_e2e_only,
            ortho_ckpts=ortho_ckpts,
            device=device,
            workers=workers,
            out_dir=fused_dir / "swapguard",
            reference_root=None,
            resume=resume,
        )

    # Evaluate fused head-to-head vs v10.5 incumbent
    h1_v105 = pl.read_parquet(v105_dir / "h1/h1_cap16_ortho_scores.parquet")
    np_v105 = pl.read_parquet(v105_dir / "np500/np500_ortho_scores.parquet")
    sg_rt_v105 = pl.read_parquet(v105_dir / "swapguard/sg_table_ortho_scores.parquet")
    sg_pm_v105 = pl.read_parquet(v105_dir / "swapguard/sg_table_perm_ortho_scores.parquet")

    h1_res = _eval_fused_panel(
        "h1", h1_slate, h1_v105, h1_new_o["phys_e2e_tta"].to_numpy(),
        _load_merged_per_model("h1", data_root), h1_panel.owners, workers=workers, draws=draws,
    )
    np_res = _eval_fused_panel(
        "np500", np_slate, np_v105, np_new_o["phys_e2e_tta"].to_numpy(),
        _load_merged_per_model("np500", data_root), np_panel.owners, workers=workers, draws=draws,
    )

    # SwapGuard fused comparison
    rt_base = pl.read_parquet(rc2_dir / "swapguard/np500_table_k64.parquet").with_columns(
        pl.Series("phys_e2e_v102", sg_rt_v105["phys_e2e_tta"].to_numpy()),
        pl.Series("phys_e2e_v2", sg_new_o["table"]["phys_e2e_tta"].to_numpy()),
        pl.Series("phys_tc_tta_norag", sg_rt_v105["phys_tc_tta_norag"].to_numpy()),
        pl.Series("phys_fwd40_bilat", sg_rt_v105["phys_fwd40_bilat"].to_numpy()),
    )
    pm_base = pl.read_parquet(rc2_dir / "swapguard/np500_table_perm_k64.parquet").with_columns(
        pl.Series("phys_e2e_v102", sg_pm_v105["phys_e2e_tta"].to_numpy()),
        pl.Series("phys_e2e_v2", sg_new_o["table_perm"]["phys_e2e_tta"].to_numpy()),
        pl.Series("phys_tc_tta_norag", sg_pm_v105["phys_tc_tta_norag"].to_numpy()),
        pl.Series("phys_fwd40_bilat", sg_pm_v105["phys_fwd40_bilat"].to_numpy()),
    )
    sg_pm_rt = _load_merged_per_model("sg_table", data_root)
    sg_pm_pm = _load_merged_per_model("sg_table_perm", data_root)
    sg_res: dict = {
        "standalone_v102": _compute_swapguard_metrics(rt_base, pm_base, "phys_e2e_v102"),
        "standalone_v2_10x": _compute_swapguard_metrics(rt_base, pm_base, "phys_e2e_v2"),
        "arms": {},
    }
    rt_q = rt_base["qid"].to_numpy()
    pm_q = pm_base["qid"].to_numpy()
    for arm_name, models in (("SEv2-5m-V25", SEV2_5M_V25), ("Alt4-orig", ALT4_ORIG)):
        if not all(m in sg_pm_rt for m in models):
            continue
        _, rt_nr, _, _ = combine_specuni_ensemble(
            [sg_pm_rt[m]["rag"] for m in models], [sg_pm_rt[m]["norag"] for m in models],
            [sg_pm_rt[m]["fwd"] for m in models], [sg_pm_rt[m]["p_absent"] for m in models], rt_q,
        )
        _, pm_nr, _, _ = combine_specuni_ensemble(
            [sg_pm_pm[m]["rag"] for m in models], [sg_pm_pm[m]["norag"] for m in models],
            [sg_pm_pm[m]["fwd"] for m in models], [sg_pm_pm[m]["p_absent"] for m in models], pm_q,
        )
        rt_a = rt_base.with_columns(pl.Series("specuni_norag", rt_nr))
        pm_a = pm_base.with_columns(pl.Series("specuni_norag", pm_nr))
        arm_sg: dict = {"solo": _compute_swapguard_metrics(rt_a, pm_a, "specuni_norag")}
        for tag, cfg_o in (
            ("e2e_w20", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.0, w_fwd40=0.0)),
            ("e2e_w30", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.0, w_fwd40=0.0)),
            ("3eng_bal_20_15_20", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.20, w_tc=0.15, w_fwd40=0.20)),
            ("3eng_v105_30_15_30", OrthogonalPhysicsConfig(enabled=True, w_e2e=0.30, w_tc=0.15, w_fwd40=0.30)),
        ):
            r_old, _ = fuse_orthogonal_physics_consensus(rt_a.with_columns(pl.col("phys_e2e_v102").alias("phys_e2e_tta")), cfg_o, specuni_col="specuni_norag", group=("qid",))
            p_old, _ = fuse_orthogonal_physics_consensus(pm_a.with_columns(pl.col("phys_e2e_v102").alias("phys_e2e_tta")), cfg_o, specuni_col="specuni_norag", group=("qid",))
            r_new, _ = fuse_orthogonal_physics_consensus(rt_a.with_columns(pl.col("phys_e2e_v2").alias("phys_e2e_tta")), cfg_o, specuni_col="specuni_norag", group=("qid",))
            p_new, _ = fuse_orthogonal_physics_consensus(pm_a.with_columns(pl.col("phys_e2e_v2").alias("phys_e2e_tta")), cfg_o, specuni_col="specuni_norag", group=("qid",))
            arm_sg[tag] = {
                "e2e_v102": _compute_swapguard_metrics(r_old, p_old, "phys_consensus"),
                "e2e_v2_10x": _compute_swapguard_metrics(r_new, p_new, "phys_consensus"),
            }
        sg_res["arms"][arm_name] = arm_sg

    return {
        "telemetry": {"h1": h1_tel, "np500": np_tel, "swapguard": sg_tel},
        "h1": h1_res,
        "np500": np_res,
        "swapguard": sg_res,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--incumbent", type=Path, default=DEFAULT_INCUMBENT)
    ap.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--phase", choices=("solo", "fused", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    use_expandable_segments()
    workers = compile_cache.pool_size(args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    full_report: dict = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256": receipt.file_digest(args.ckpt)["sha256"],
        "incumbent": str(args.incumbent),
        "backbone": str(args.backbone),
    }

    if args.phase in ("solo", "all"):
        full_report["solo"] = _run_solo_eval(
            args.ckpt, args.incumbent, args.backbone, args.data_root, args.out,
            workers=workers, draws=args.draws, resume=args.resume,
        )
    if args.phase in ("fused", "all"):
        full_report["fused"] = _run_fused_eval(
            args.ckpt, args.backbone, args.data_root, args.out,
            workers=workers, draws=args.draws, resume=args.resume,
        )

    full_report["wall_s"] = round(time.monotonic() - t0, 1)
    rep_path = args.out / "e2e_v2_10x_zeroce_report.json"
    rep_path.write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"\n[DONE] Saved full report to {rep_path} ({full_report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
