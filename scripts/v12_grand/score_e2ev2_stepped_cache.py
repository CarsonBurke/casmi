"""Score E2E-v2-10xData-ZeroCE (`fast_v2_step_e3_nan`) on ONLY the stepped-CE queries of
W1 K=96 (1,016q), NP500 (67q), and SwapGuard (67 right + 71 perm), using the EXACT live
`score_v10_native_orthogonal_physics` / `score_packed` serving codepath.

Non-stepped queries (and all 154 H1 queries, which have 0 stepped scans) are 0.0 ULP identical
to `fast_v1` and are reused directly from the existing `v11_unify` caches.

Strict compliance: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import compile_cache, receipt  # noqa: E402
from casmi.e2s.kpack import rows_id as kpack_rows_id  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_np500_panel, load_w1_held_panel  # noqa: E402
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    pack_v10_native_candidates,
    score_v10_native_orthogonal_physics,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
DEFAULT_OUT = check_unsealed(DATA / "tmp/v12_grand_20261204/e2ev2_stepped")
E2E_V2_CKPT = check_unsealed(MAIN_ROOT / "runs/isoformer/e2e_v2_10x_zeroce/best.pt")
E2E_BB_CKPT = check_unsealed(MAIN_ROOT / "runs/omni/omni-np/v5-cascade/ema_5176.pt")


def _stepped_qids(qdf: pl.DataFrame, st: SpectrumStore) -> list[int]:
    return sorted(
        int(q)
        for q, sps in qdf.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows()
        if any(int(np.sum(np.isfinite(st.ce[int(s)]) & (st.ce[int(s)] > 0))) >= 2 for s in (sps or ()))
    )


def _prep_panel(
    name: str,
    keys_df: pl.DataFrame,
    smiles_df: pl.DataFrame,
    qdf: pl.DataFrame,
    spec_src: Path,
    q_store_dir: Path,
    pack_dir: Path,
    workers: int,
) -> dict:
    t0 = time.monotonic()
    pack_dir.mkdir(parents=True, exist_ok=True)
    slate = (
        keys_df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
        .join(
            smiles_df.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("smiles").cast(pl.String),
                *(["formula"] if "formula" in smiles_df.columns else []),
            ).unique(["qid", "ik14"], keep="first"),
            on=["qid", "ik14"],
            how="left",
            maintain_order="left",
        )
    )
    if "formula" not in slate.columns or bool(slate["formula"].is_null().any()):
        slate = _fill_missing_formulas_by_smiles(slate, workers=workers)
    slate = slate.filter(
        pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_chars() > 0)
    )
    packed_dir = pack_dir / "packed"
    mat_slate, pstats = pack_v10_native_candidates(slate, packed_dir, workers=workers)
    mat_slate.write_parquet(pack_dir / "mat_slate.parquet")
    q_sub = qdf.filter(pl.col("qid").is_in(mat_slate["qid"].unique().to_list())).sort("qid")
    q_sub.write_parquet(pack_dir / "queries.parquet")

    spec_dst = pack_dir / "spectra"
    if spec_dst.is_symlink() or spec_dst.exists():
        spec_dst.unlink()
    spec_dst.symlink_to(check_unsealed(spec_src).resolve())

    (pack_dir / "build.json").write_text(
        json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(q_store_dir).resolve())})
    )
    lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
    )
    lib_rows.select(
        "qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")
    ).write_parquet(pack_dir / "table.parquet")
    meta = {
        "panel": name,
        "rows": int(mat_slate.height),
        "queries": int(q_sub.height),
        "wall_s": round(time.monotonic() - t0, 2),
        "pack_stats": pstats,
    }
    (pack_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep {name}] {json.dumps(meta)}", flush=True)
    return meta


def cmd_prep(out_dir: Path, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}

    # 1. W1 K=96 stepped queries
    st_w1 = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    q_w1 = pl.read_parquet(
        check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"),
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64))
    step_w1 = _stepped_qids(q_w1, st_w1)
    e2e_w1 = pl.read_parquet(check_unsealed(V11_CACHE / "e2ev2_w1_k96.parquet")).filter(pl.col("qid").is_in(step_w1))
    w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
    stats["w1_stepped"] = _prep_panel(
        "w1_stepped",
        e2e_w1,
        w1_panel.slots,
        q_w1.filter(pl.col("qid").is_in(step_w1)),
        DATA / "tmp/iso_unified_20261124/w1-packed/spectra",
        DATA / "corpus/spectra_store",
        out_dir / "w1_pack",
        workers,
    )
    del w1_panel
    gc.collect()

    # 2. NP500 stepped queries
    st_np = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    q_np = pl.read_parquet(
        check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64))
    step_np = _stepped_qids(q_np, st_np)
    e2e_np = pl.read_parquet(check_unsealed(V11_CACHE / "e2ev2_np500.parquet")).filter(pl.col("qid").is_in(step_np))
    np_panel = load_np500_panel(DATA, include_archived_plugins=False)
    # Also pull SMILES from scored_slate for any FormulaHead-rescued rows
    np_sl = pl.read_parquet(
        check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet"),
        columns=["qid", "ik14", "smiles", "formula"],
    ).with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
    np_smiles = pl.concat(
        [
            np_sl,
            np_panel.slots.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("smiles").cast(pl.String),
                pl.col("formula").cast(pl.String),
            ),
        ],
        how="vertical_relaxed",
    ).unique(["qid", "ik14"], keep="first")
    stats["np500_stepped"] = _prep_panel(
        "np500_stepped",
        e2e_np,
        np_smiles,
        q_np.filter(pl.col("qid").is_in(step_np)),
        DATA / "tmp/verifier_20261122/np500/table/spectra",
        DATA / "bench/np-series/input-v1/input/spectra_store",
        out_dir / "np500_pack",
        workers,
    )
    del np_panel
    gc.collect()

    (out_dir / "prep_summary.json").write_text(json.dumps(stats, indent=2) + "\n")


def cmd_score(out_dir: Path, workers: int, tta_mode: str = "fast_v2_step_e3_nan") -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb_sha = receipt.file_digest(E2E_BB_CKPT)["sha256"]
    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=True,
        w_e2e=1.0,
        w_tc=0.0,
        w_tcv2=0.0,
        w_fwd40=0.0,
        w_fwd45=0.0,
        e2e_tta_mode=tta_mode,
        e2e_max_candidates=64,
        max_scans=16,
    )
    ortho_ckpts = OrthogonalPhysicsCheckpoints(
        e2e_ckpt=E2E_V2_CKPT,
        e2e_backbone_ckpt=E2E_BB_CKPT,
        e2e_backbone_sha=bb_sha,
        explicit_engines=frozenset({"e2e"}),
    )

    stats: dict[str, dict] = {}
    for name, pack_sub, q_store_dir, out_name in (
        ("np500_stepped", out_dir / "np500_pack", DATA / "bench/np-series/input-v1/input/spectra_store", "e2ev2_step_np500.parquet"),
        ("w1_stepped", out_dir / "w1_pack", DATA / "corpus/spectra_store", "e2ev2_step_w1_k96.parquet"),
    ):
        out_p = out_dir / out_name
        if out_p.is_file():
            stats[name] = {"skipped": True, "path": str(out_p)}
            continue
        tp = time.monotonic()
        mat_slate = pl.read_parquet(pack_sub / "mat_slate.parquet")
        q_sub = pl.read_parquet(pack_sub / "queries.parquet")
        # Resume from completed chunk-0 if present (bit-identical merge_chunked_e2e_scores!)
        resumed = False
        if name == "w1_stepped":
            resume_dirs = sorted(out_dir.glob("v105-ortho-*"))
            for rdir in resume_dirs:
                c0_p = rdir / "e2e_raw_c0.parquet"
                c1_sl_p = rdir / "e2e_slate_c1.parquet"
                fp_dir = rdir / "fp_sidecar"
                if c0_p.is_file() and c1_sl_p.is_file() and (fp_dir / "manifest.json").is_file():
                    from casmi.isoformer.kaggle_serve import configure_fp16
                    from casmi.isoformer.serve import score_packed
                    from casmi.v8_unify.serve_engines import merge_chunked_e2e_scores

                    c1_raw_p = rdir / "e2e_raw_c1.parquet"
                    fp_sha_r = receipt.file_digest(fp_dir / "manifest.json")["sha256"]
                    torch.set_float32_matmul_precision("highest")
                    if device.type == "cuda":
                        configure_fp16()
                    c1_max_w = int(pl.read_parquet(c1_sl_p).group_by("qid").len()["len"].max())
                    rep_c1 = score_packed(
                        E2E_V2_CKPT,
                        pack_sub,
                        c1_raw_p,
                        slate=c1_sl_p,
                        backbone=E2E_BB_CKPT,
                        backbone_sha=bb_sha,
                        allow_tuned_backbone=True,
                        p_max_eval=256,
                        max_candidates=c1_max_w,
                        max_units=1,
                        workers=workers,
                        compile_iso=False,
                        graph_backbone=False,
                        fp_sidecar=fp_dir,
                        fp_sidecar_sha=fp_sha_r,
                        also_norag=False,
                        tta_mode=tta_mode,
                    )
                    eraw = merge_chunked_e2e_scores(
                        [
                            pl.read_parquet(c0_p).with_columns(pl.col("qid").cast(pl.Int64)),
                            pl.read_parquet(c1_raw_p).with_columns(pl.col("qid").cast(pl.Int64)),
                        ],
                        score_col="score",
                        absent_col="p_absent",
                    )
                    al = mat_slate.select(
                        pl.col("qid").cast(pl.Int64),
                        pl.col("ik14").cast(pl.String),
                        pl.format("R{}", pl.col("row")).alias("__rik"),
                    ).join(
                        eraw.select(
                            pl.col("qid").cast(pl.Int64),
                            pl.col("ik14").cast(pl.String).alias("__rik"),
                            pl.col("score").cast(pl.Float64).alias("e2e_v2_score"),
                            pl.col("p_absent").cast(pl.Float64).alias("e2e_v2_p_absent"),
                        ),
                        on=["qid", "__rik"],
                        how="left",
                        maintain_order="left",
                    )
                    al.select("qid", "ik14", "e2e_v2_score", "e2e_v2_p_absent").write_parquet(out_p)
                    n_nan = int(al["e2e_v2_score"].is_nan().sum() + al["e2e_v2_score"].is_null().sum())
                    stats[name] = {
                        "wall_s": round(time.monotonic() - tp, 2),
                        "rows": int(al.height),
                        "nan_score": n_nan,
                        "resumed_from_c0": True,
                        "vram_gib": round(float(rep_c1.get("reserved_bytes", 0)) / (1024**3), 3),
                    }
                    print(f"[score {name} RESUMED c1] wall={stats[name]['wall_s']}s rows={al.height} nan={n_nan}", flush=True)
                    resumed = True
                    break
        if resumed:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        scores_d, tel = score_v10_native_orthogonal_physics(
            ortho_cfg=ortho_cfg,
            ortho_ckpts=ortho_ckpts,
            mat_dir=pack_sub,
            packed_dir=pack_sub / "packed",
            spectra_dir=pack_sub / "spectra",
            mat_slate=mat_slate,
            q_sub=q_sub,
            device=device,
            workers=workers,
            query_store_dir=check_unsealed(q_store_dir),
            lib_opts=None,
            force_fp16=True,
        )
        pl.DataFrame(
            {
                "qid": mat_slate["qid"].cast(pl.Int64),
                "ik14": mat_slate["ik14"].cast(pl.String),
                "e2e_v2_score": np.asarray(scores_d["phys_e2e_tta"], dtype=np.float64),
                "e2e_v2_p_absent": np.asarray(scores_d["e2e_p_absent"], dtype=np.float64),
            }
        ).write_parquet(out_p)
        stats[name] = {
            "wall_s": round(time.monotonic() - tp, 2),
            "rows": int(mat_slate.height),
            "nan_score": int(np.isnan(scores_d["phys_e2e_tta"]).sum()),
            "tel": tel,
        }
        print(f"[score {name}] wall={stats[name]['wall_s']}s rows={mat_slate.height} nan={stats[name]['nan_score']}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. SwapGuard right + perm stepped queries (reusing exact proven `_score_e2ev2_subset` on np500/table & table_perm!)
    from scripts.physics.eval_e2ev2_stepped_gate import (
        _load_compiled_scoring_bundle,
        _score_e2ev2_subset,
    )

    st_np = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    np_fp = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/np500")
    need_sg = [
        (split, tname, out_name)
        for split, tname, out_name in (
            ("right", "table", "e2ev2_step_sg_right.parquet"),
            ("perm", "table_perm", "e2ev2_step_sg_perm.parquet"),
        )
        if not (out_dir / out_name).is_file()
    ]
    if need_sg:
        prev_cwd = os.getcwd()
        os.chdir(MAIN_ROOT)
        try:
            model_sg, mcfg_sg, bb_sg, _ = _load_compiled_scoring_bundle(
                E2E_V2_CKPT, device, backbone_ckpt=E2E_BB_CKPT
            )
            for split, tname, out_name in need_sg:
                out_p = out_dir / out_name
                tp = time.monotonic()
                tdir = check_unsealed(DATA / f"tmp/verifier_20261122/np500/{tname}")
                qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
                step_q = _stepped_qids(qdf, st_np)
                tab = (
                    pl.read_parquet(tdir / "table.parquet", columns=["qid", "ik14", "formula", "row", "ok"])
                    .with_columns(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64))
                    .filter(pl.col("ok"))
                    .unique(["qid", "ik14"], keep="first")
                )
                sg_keys = (
                    pl.read_parquet(
                        check_unsealed(V11_CACHE / f"su3m_sg/swapguard/np500_{tname}_k64.parquet"),
                        columns=["qid", "ik14"],
                    )
                    .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
                    .filter(pl.col("qid").is_in(step_q))
                    .join(tab.select("qid", "ik14", "formula", "row"), on=["qid", "ik14"], how="inner")
                )
                scored_sg = _score_e2ev2_subset(
                    f"sg_{split}",
                    model_sg,
                    mcfg_sg,
                    bb_sg,
                    tdir,
                    np_fp,
                    qdf.filter(pl.col("qid").is_in(step_q)),
                    sg_keys,
                    device,
                    cands=64,
                )
                # Exact `fast_v2_step_e3_nan` = 0.25 * (s_step_e0 + s_step_e1 + s_step_e2 + s_step_nan)
                out_df = scored_sg.select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("ik14").cast(pl.String),
                    (
                        0.25
                        * (
                            pl.col("s_step_e0").cast(pl.Float64)
                            + pl.col("s_step_e1").cast(pl.Float64)
                            + pl.col("s_step_e2").cast(pl.Float64)
                            + pl.col("s_step_nan").cast(pl.Float64)
                        )
                    ).alias("phys_e2e_tta"),
                )
                out_df.write_parquet(out_p)
                stats[f"sg_{split}"] = {
                    "wall_s": round(time.monotonic() - tp, 2),
                    "rows": int(out_df.height),
                    "nan": int(out_df["phys_e2e_tta"].is_nan().sum() + out_df["phys_e2e_tta"].is_null().sum()),
                }
                print(f"[score sg_{split}] {json.dumps(stats[f'sg_{split}'])}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            os.chdir(prev_cwd)

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    stats["tta_mode"] = tta_mode
    (out_dir / "score_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[score] ALL DONE in {stats['total_wall_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prep", "score"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=max(1, min(8, compile_cache.grant())))
    ap.add_argument("--tta-mode", type=str, default="fast_v2_step_e3_nan")
    args = ap.parse_args()
    with Scope() as scope:
        if args.cmd == "prep":
            cmd_prep(args.out_dir, args.workers)
        else:
            cmd_score(args.out_dir, args.workers, tta_mode=args.tta_mode)
        print(f"[{args.cmd}] usage={json.dumps(scope.report())}", flush=True)


if __name__ == "__main__":
    main()
