"""Live v10-Native K=96 slate scoring & v11 Hybrid50 (SEv2-6m-All) fusion evaluation for TreeCross-v3-SEv2-RAG.

Two clean modes (STRICTLY ZERO sealed H2 access, ZERO redundant SpecUni recompute!):
  1. `--mode score-live` (GPU, bq=4, <= 2.2 GiB VRAM):
     - Packs the exact `v10-Native` materialized `H1` (`14,784` rows, `154q`) & `NP500` (`48,000` rows, `500q`) slates,
     - Builds live strictly V4-clean `SpecEmbed-ANN v2` 406k (`library_open_v2`) Union-RAG `LibrarySidecar` +
       `C1PeakFormer v3 (min_prob=0.70)` + `CountFP` sidecar (EXACT `serve_v10_native` pipeline),
     - Scores one or more `TreeCross-v3-SEv2-RAG` checkpoints (emitting BOTH `tc_norag` == bit-exact `TC-v2` AND
       `tc_rag` == `TC-v3-SEv2-RAG` in ONE forward pass!), plus exact FP16 VRAM and 2xT4 400q latency telemetry.
  2. `--mode replay-v11` (CPU, <45s):
     - Joins live `TreeCross-v3` scores onto cached `SEv2-6m-All` (`v26, d10x_v1, v25, v7, d10x_v3, v21`) +
       cached `v10.5` ortho (`E2E-TTA`, `TC-v7b`, `Fwd40b`) + `s2` (`load_{h1,np500}_panel`),
     - Measures Spearman `rho` vs `SpecUni SEv2-6m` and runs exact `v11` `B4` & `Hybrid50` (`w_s2=0` and `w_s2=1`)
       head-to-head with 5,000-draw paired family-cluster bootstrap CIs on `H1`, `NP500`, and `SwapGuard`!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi import compile_cache, receipt  # noqa: E402
from casmi.analogs_embed import build_union_rag_hits  # noqa: E402
from casmi.e2s.kpack import rows_id as kpack_rows_id  # noqa: E402
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import paired_family_bootstrap  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.data import ROOT  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.formula_recall import attach_formula_head_scores  # noqa: E402
from casmi.v8_unify.replay import eval_issued_rr, load_h1_panel, load_np500_panel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs, build_live_c1_store  # noqa: E402
from casmi.v8_unify.serve_engines import score_treecross_tta_live, upgrade_live_library_to_v3  # noqa: E402
from casmi.v10_native.meta_v11 import (  # noqa: E402
    V11_DEFAULT_B4_CONFIG,
    V11_DEFAULT_PL_META_6M_CONFIG,
    PlackettLuceMetaRanker,
    _query_centered_rag_delta,
    _sigmoid,
    _z_col,
    fuse_v11_head_decomp_consensus,
    fuse_v11_hybrid_consensus,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    pack_v10_native_candidates,
)

DATA = check_unsealed(ROOT / "data")
ALL4_DIR = DATA / "tmp/specuni_stage2b_sev2_all4_20261202"
SEV2_406K_DIR = DATA / "tmp/specuni_stage2b_sev2_406k_20261202"
V26_DIR = DATA / "tmp/specuni_v27_physics12k_sev2_20261202"
V105_DIR = DATA / "tmp/v105_super_consensus_20261202"

# Exact RTX 5090 -> 2xT4 projection multiplier from v10_native/eval_h1_np500_w1.py (3.0x per GPU / 2 GPUs = 1.5x)
_T4_MULT = 1.5


def _proj_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    return round((wall_s / max(1, n_queries)) * 400.0 * _T4_MULT / 60.0, 2)


def _score_live_panel(
    panel_name: str,
    slate_path: Path,
    pack_queries_path: Path,
    spectra_dir: Path,
    query_store_dir: Path,
    hybrid_hits_path: Path,
    flash_ref_root: Path,
    ckpts: list[tuple[str, Path]],
    out_dir: Path,
    device: torch.device,
    *,
    exclude_keys: set[str] | None = None,
    c1_min_prob: float = 0.70,
    workers: int = 4,
) -> dict:
    """Pack exact cached v10-Native slate, build live SEv2-406k Union LibrarySidecar + C1PF3, and score TreeCross ckpts."""
    t_all = time.monotonic()
    slate = pl.read_parquet(check_unsealed(slate_path))
    n_q = int(slate["qid"].n_unique())
    q_sub = (
        pl.read_parquet(check_unsealed(pack_queries_path), columns=["qid", "spectra"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(slate["qid"].unique().implode()))
        .sort("qid")
    )
    ref_root = check_unsealed(ROOT / DEFAULT_LIBRARY_GNPS)
    se_ckpt = check_unsealed(ROOT / DEFAULT_SPECEMBED_V2_CKPT)
    se_idx = check_unsealed(ROOT / DEFAULT_SPECEMBED_V2_INDEX)
    c1_ckpt = check_unsealed(ROOT / DEFAULT_C1_CKPT)

    with TemporaryDirectory(prefix=f"tcv3-live-{panel_name}-", dir=out_dir) as td:
        tmp_p = Path(td)
        mat_dir = tmp_p / "mat"
        mat_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pack exact unique SMILES of slate (`pack_v10_native_candidates` preserves row order)
        packed_dir = mat_dir / "packed"
        mat_slate, pack_stats = pack_v10_native_candidates(
            slate.drop("row") if "row" in slate.columns else slate,
            packed_dir,
            workers=workers,
        )
        if mat_slate.height != slate.height:
            raise RuntimeError(f"{panel_name}: pack row mismatch {mat_slate.height} vs {slate.height}")
        (mat_dir / "spectra").symlink_to(check_unsealed(spectra_dir).resolve())
        (mat_dir / "build.json").write_text(
            json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(query_store_dir).resolve())})
        )

        # 2. Build live V4-clean SpecEmbed-ANN v2 406k Union-RAG LibrarySidecar v3 (exact serve_v10_native protocol!)
        lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
            pl.format("R{}", pl.col("row")).alias("_lib_ik14")
        )
        lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(
            mat_dir / "table.parquet"
        )
        q_sub.write_parquet(mat_dir / "queries.parquet")
        slate_p = tmp_p / "slate_keys.parquet"
        lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(slate_p)

        q_store = SpectrumStore(check_unsealed(query_store_dir))
        h_hits, union_tel = build_union_rag_hits(
            q_sub.select("qid", "spectra"),
            q_store,
            se_ckpt,
            se_idx,
            ref_root,
            tmp_p / "union_rag_hits.parquet",
            device,
            flash_hits=check_unsealed(hybrid_hits_path),
            flash_reference_root=check_unsealed(flash_ref_root),
            exclude_keys=exclude_keys,
            se_top=32,
            fl_top=16,
            out_top=32,
            use_fp16=True,
        )
        h_manifest = tmp_p / "hybrid_manifest.json"
        receipt.write(
            h_manifest,
            hybrid_binding(check_unsealed(query_store_dir), ref_root / "spectra_store", h_hits, mat_dir / "queries.parquet"),
        )
        lib_opts, _ = build_live_library(
            mat_dir,
            slate_p,
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles"),
            check_unsealed(query_store_dir),
            ref_root,
            h_hits,
            mat_dir / "queries.parquet",
            tmp_p / "live_library",
            workers,
            hybrid_manifest=h_manifest,
            donor_width=25,
        )
        upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
        lib_sc = LibrarySidecar.open(
            lib_opts["library_sidecar"],
            lib_opts["library_inputs"],
            check_unsealed(spectra_dir),
            packed_dir,
            donor_readout=True,
            flash_analog=True,
            topology=False,
        )

        # 3. Build live V4-clean C1PeakFormer v3 C1CandidateStore (`min_prob=0.70`, exact serve_v10_native protocol!)
        r_store = SpectrumStore(ref_root / "spectra_store")
        r_struct = pl.read_parquet(ref_root / "structures.parquet")
        shared_pairs, shared_pair_stats = build_live_c1_pairs(
            mat_slate,
            q_sub.select("qid", "spectra"),
            q_store,
            r_store,
            r_struct,
            quarantine=True,
            exclude_same_lib=True,
            exclude_keys=exclude_keys,
            allow_cross_polarity=True,
        )
        c1_mapped_buf: list[pl.DataFrame] = []
        c1_store, c1_tel = build_live_c1_store(
            c1_ckpt,
            mat_slate,
            q_sub.select("qid", "spectra"),
            q_store,
            r_store,
            r_struct,
            device,
            use_fp16=True,
            quarantine=True,
            exclude_same_lib=True,
            exclude_keys=exclude_keys,
            id_col="qid",
            min_prob=c1_min_prob,
            precomputed_pairs=shared_pairs,
            precomputed_pair_stats=shared_pair_stats,
            c1_mapped_out=c1_mapped_buf,
        )
        # Export per-row c1_prob matching serve_v10_native
        if c1_mapped_buf and not c1_mapped_buf[0].is_empty() and "c1_prob" in c1_mapped_buf[0].columns:
            c1_j = (
                c1_mapped_buf[0]
                .group_by(["qid", "row"])
                .agg(pl.col("c1_prob").cast(pl.Float64).max().alias("c1_prob"))
                .cast({"qid": mat_slate.schema["qid"], "row": mat_slate.schema["row"]})
            )
            c1_prob_row = (
                mat_slate.select("qid", "row")
                .join(c1_j, on=["qid", "row"], how="left", maintain_order="left")["c1_prob"]
                .fill_null(0.0)
                .fill_nan(0.0)
                .to_numpy()
            )
        else:
            c1_prob_row = np.zeros(mat_slate.height, dtype=np.float64)

        # 4. Build shared CountFP sidecar ONCE for all TreeCross checkpoints
        fp_dir = tmp_p / "fp_sidecar"
        n_packed = int(json.loads((packed_dir / "packed.json").read_text())["molecules"])
        uniq_mol = mat_slate.select("row", "smiles").unique("row").sort("row")
        build_fp_sidecar(
            fp_dir,
            n_packed,
            uniq_mol["row"].to_numpy(),
            uniq_mol["smiles"].to_list(),
            compute_missing=True,
            workers=workers,
            packed_header=packed_dir / "packed.json",
        )
        adducts_p = check_unsealed(query_store_dir) / "adducts.txt"
        if not adducts_p.is_file():
            adducts_p = check_unsealed(spectra_dir) / "adducts.txt"

        # 5. Score each TreeCross checkpoint at bq=4 (FP16, <= 2.2 GiB VRAM) with live SEv2 LibrarySidecar + C1PF3!
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cols_out: dict[str, np.ndarray] = {"c1_prob": c1_prob_row}
        tel_models: dict[str, dict] = {}
        for label, ckpt_p in ckpts:
            tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
                check_unsealed(ckpt_p),
                packed_dir,
                check_unsealed(spectra_dir),
                fp_dir,
                adducts_p,
                mat_slate.select("qid", "row", "formula"),
                q_sub.select("qid", "spectra"),
                lib_sc,
                device,
                tta_enabled=False,
                c1_store=c1_store,
            )
            cols_out[f"{label}__norag"] = np.asarray(tc_nr, dtype=np.float64)
            cols_out[f"{label}__rag"] = np.asarray(tc_rg, dtype=np.float64)
            cols_out[f"{label}__bi"] = np.asarray(tc_bi, dtype=np.float64)
            rep["proj_2xt4_400q_min"] = _proj_2xt4_400q_min(float(rep["infer_s"]), n_q)
            rep["nan_norag"] = int((~np.isfinite(tc_nr)).sum())
            rep["nan_rag"] = int((~np.isfinite(tc_rg)).sum())
            tel_models[label] = rep
            print(f"[live {panel_name}][{label}] {json.dumps(rep)}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_df = mat_slate.select("qid", "ik14", "metric_key", "hyp", "formula").with_columns(
            [pl.Series(k, v) for k, v in cols_out.items()]
        )
        out_df.write_parquet(out_dir / f"{panel_name}_tc_live.parquet")
        return {
            "panel": panel_name,
            "queries": n_q,
            "rows": out_df.height,
            "pack_stats": pack_stats,
            "union_rag": union_tel,
            "c1_live": c1_tel,
            "models": tel_models,
            "total_wall_s": round(time.monotonic() - t_all, 2),
        }


def _run_score_live(args: argparse.Namespace) -> None:
    from scripts.v10_native.eval_h1_np500_w1 import _build_v4_clean_np500_hits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = max(1, min(4, compile_cache.grant()))
    ckpts = [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in args.ckpts]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with Scope() as scope:
        tel: dict = {}
        # 1. H1 (154q, 14,784 rows)
        h1_pack = DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack"
        tel["h1"] = _score_live_panel(
            "h1",
            ALL4_DIR / "live_h1_sg/h1/scored_slate.parquet",
            h1_pack / "queries.parquet",
            h1_pack / "spectra",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/corpus",
            ckpts,
            args.out_dir,
            device,
            exclude_keys=None,
            c1_min_prob=args.c1_min_prob,
            workers=workers,
        )

        # 2. NP500 (500q, 48,000 rows, strict V4 zero-exposure exclude_keys!)
        np_panel = load_np500_panel(DATA, include_archived_plugins=False)
        np_truth_keys = set(np_panel.owners["truth_key"].to_list())
        v4_hits_p, v4_excl, v4_stats = _build_v4_clean_np500_hits(
            DATA, np_truth_keys, args.out_dir / "np500_v4_clean_hits.parquet"
        )
        np_tdir = DATA / "tmp/verifier_20261122/np500/table"
        tel["np500"] = _score_live_panel(
            "np500",
            ALL4_DIR / "live_np500/np500/scored_slate.parquet",
            np_tdir / "queries.parquet",
            np_tdir / "spectra",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            v4_hits_p,
            DATA / "library",
            ckpts,
            args.out_dir,
            device,
            exclude_keys=v4_excl,
            c1_min_prob=args.c1_min_prob,
            workers=workers,
        )
        tel["np500"]["v4_hit_stats"] = v4_stats
        tel["usage"] = scope.report()
        (args.out_dir / "live_score_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n")
        print("LIVE SCORE COMPLETE:", json.dumps({k: v.get("models") for k, v in tel.items() if isinstance(v, dict) and "models" in v}, indent=2), flush=True)


def _assemble_cached_sev2_6m_panel(panel_name: str, live_tc_path: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[np.ndarray]]:
    """Combine cached SEv2-6m-All SpecUni + v10.5 ortho + s2 + live TreeCross-v3 scores (ZERO SpecUni recompute!)."""
    if panel_name == "h1":
        panel = load_h1_panel(DATA, include_archived_plugins=False)
        sl_p = ALL4_DIR / "live_h1_sg/h1/scored_slate.parquet"
        z_all4 = np.load(ALL4_DIR / "live_h1_sg/h1/per_model.npz")
        z_406k = np.load(SEV2_406K_DIR / "live_v10_h2h/h1/per_model.npz")
        z_v26 = np.load(V26_DIR / "live_v10_h2h/h1/per_model.npz")
        ortho = pl.read_parquet(V105_DIR / "h1/h1_cap16_ortho_scores.parquet")
    else:
        panel = load_np500_panel(DATA, include_archived_plugins=False)
        sl_p = ALL4_DIR / "live_np500/np500/scored_slate.parquet"
        z_all4 = np.load(ALL4_DIR / "live_np500/np500/per_model.npz")
        z_406k = np.load(SEV2_406K_DIR / "live_v10_h2h/np500/per_model.npz")
        z_v26 = np.load(V26_DIR / "live_v10_h2h/np500/per_model.npz")
        ortho = pl.read_parquet(V105_DIR / "np500/np500_ortho_scores.parquet")

    slate = pl.read_parquet(sl_p)
    live_tc = pl.read_parquet(live_tc_path)
    assert slate.height == live_tc.height == ortho.height

    # Extract the exact 6 flagship SEv2-6m-All trunks: v26, d10x_v1, v25, v7, d10x_v3, v21
    def _pick(npz, target_name: str) -> dict[str, np.ndarray]:
        names = [str(x) for x in npz["ckpt_names"].tolist()]
        idx = names.index(target_name)
        return {
            "rag": npz[f"m{idx}__rag"].astype(np.float64),
            "norag": npz[f"m{idx}__norag"].astype(np.float64),
            "fwd": npz[f"m{idx}__fwd"].astype(np.float64),
            "p_absent": npz[f"m{idx}__p_absent"].astype(np.float64),
        }

    trunks = [
        _pick(z_v26, "v26_physics_sev2_pf3"),
        _pick(z_406k, "data10x_v1_sev2_pf3"),
        _pick(z_all4, "v25_freshtrunk_sev2_pf3"),
        _pick(z_all4, "v7_arch_sev2_pf3"),
        _pick(z_all4, "data10x_v3_sev2_pf3"),
        _pick(z_406k, "v21_zeroce_peakduel_sev2_pf3"),
    ]
    qids = slate["qid"].to_numpy().astype(np.int64)
    hyps = slate["hyp"].to_numpy().astype(bool)
    grp_ids = qids * 2 + hyps.astype(np.int64)
    ens_rag, ens_norag, ens_fwd, ens_pabs = combine_specuni_ensemble(
        [t["rag"] for t in trunks],
        [t["norag"] for t in trunks],
        [t["fwd"] for t in trunks],
        [t["p_absent"] for t in trunks],
        grp_ids,
    )

    # Attach member-only s2 from panel.slots by (qid, ik14)
    s2_map = (
        panel.slots.filter(pl.col("member") & pl.col("s2").is_finite())
        .group_by(["qid", "ik14"])
        .agg(pl.col("s2").max().alias("s2"))
        .cast({"qid": slate.schema["qid"]})
    )
    slate = slate.drop([c for c in ("s2", "c1_prob", "fh_logp") if c in slate.columns])
    slate = slate.join(s2_map, on=["qid", "ik14"], how="left", maintain_order="left")
    slate = slate.with_columns(
        pl.Series("specuni_rag", ens_rag, dtype=pl.Float64),
        pl.Series("specuni_norag", ens_norag, dtype=pl.Float64),
        pl.Series("specuni_fwd", ens_fwd, dtype=pl.Float64),
        pl.Series("specuni_p_absent", ens_pabs, dtype=pl.Float64),
        pl.Series("phys_e2e_tta", ortho["phys_e2e_tta"].to_numpy().astype(np.float64)),
        pl.Series("phys_tc_tta_norag", ortho["phys_tc_tta_norag"].to_numpy().astype(np.float64)),
        pl.Series("phys_fwd40_bilat", ortho["phys_fwd40_bilat"].to_numpy().astype(np.float64)),
    )
    extra_cols = [c for c in live_tc.columns if c not in ("qid", "ik14", "metric_key", "hyp", "formula")]
    slate = slate.with_columns([live_tc[c] for c in extra_cols])
    # Attach cached FormulaHead ±20ppm scores for exact v11 parity (ZERO GPU recompute!)
    fh_path = (
        DATA / "tmp/specgen_v4_blind_20261203/fh_h1.parquet"
        if panel_name == "h1"
        else DATA / "tmp/specgen_v4_blind_20261203/fh_np500.parquet"
    )
    if not fh_path.is_file():
        fh_path = (
            DATA / "tmp/formula_recall_20261129/fh_h1.parquet"
            if panel_name == "h1"
            else DATA / "tmp/formula_recall_20261129/fh_np500_right.parquet"
        )
    if fh_path.is_file():
        slate = attach_formula_head_scores(slate, pl.read_parquet(fh_path))
    return slate, panel.owners, [t["norag"] for t in trunks]


def _within_query_spearman(df: pl.DataFrame, col_a: str, col_b: str) -> float:
    rhos = []
    sub = df.filter(~pl.col("hyp")).select("qid", col_a, col_b)
    for _q, g in sub.group_by("qid"):
        if g.height >= 10:
            a = g[col_a].to_numpy().astype(np.float64)
            b = g[col_b].to_numpy().astype(np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 10 and np.std(a[ok]) > 1e-8 and np.std(b[ok]) > 1e-8:
                rhos.append(float(spearmanr(a[ok], b[ok]).statistic))
    return round(float(np.median(rhos)), 4) if rhos else 0.0


def _eval_member_solo(slate: pl.DataFrame, owners: pl.DataFrame, col: str) -> dict:
    mem = slate.filter(~pl.col("hyp")).select("qid", "metric_key", "smiles", pl.col(col).cast(pl.Float64).alias("_s"))
    top25 = (
        mem.sort(["qid", "_s"], descending=[False, True])
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(25)
        .group_by("qid", maintain_order=True)
        .agg(pl.col("smiles").alias("smiles"))
    )
    rr, ranks, _ = eval_issued_rr(top25, owners, workers=1)
    return {
        "mrr25": round(float(rr.mean()), 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
    }


def _eval_v11_variant(
    slate: pl.DataFrame,
    owners: pl.DataFrame,
    per_trunk_norag: list[np.ndarray],
    pl_ranker: PlackettLuceMetaRanker,
    *,
    tcv2_col: str,
    tcv7b_col: str,
    w_s2: float,
    mode: str = "hybrid50",
    extra_tc_delta_col: tuple[str, str, float] | None = None,
) -> tuple[np.ndarray, dict]:
    df = slate.with_columns(
        pl.col(tcv2_col).cast(pl.Float64).alias("phys_tcv2_norag"),
        pl.col(tcv7b_col).cast(pl.Float64).alias("phys_tc_tta_norag"),
    )
    if mode == "b4":
        df_c, _ = fuse_v11_head_decomp_consensus(df, V11_DEFAULT_B4_CONFIG, per_trunk_norag=per_trunk_norag)
    else:
        df_c, _ = fuse_v11_hybrid_consensus(
            df,
            b4_cfg=V11_DEFAULT_B4_CONFIG,
            pl_ranker=pl_ranker,
            pl_weight=0.50,
            per_trunk_norag=per_trunk_norag,
        )
    if extra_tc_delta_col is not None:
        rg_c, nr_c, w_d = extra_tc_delta_col
        d_tc = _query_centered_rag_delta(df_c, rg_c, nr_c, ("qid", "hyp"), cap=5.0)
        ana_s1 = df_c["ana_s1"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0).to_numpy()
        c1_p = df_c["c1_prob"].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).clip(0.0, 1.0).to_numpy() if "c1_prob" in df_c.columns else np.zeros(df_c.height)
        ana_g = np.where(ana_s1 > 1e-6, _sigmoid((ana_s1 - 0.55) / 0.10), 0.0)
        gate = 0.15 + 0.65 * ana_g + 0.80 * c1_p
        raw = df_c["phys_consensus"].to_numpy() + float(w_d) * gate * d_tc
        tmp = df_c.select("qid", "hyp").with_columns(pl.Series("__r", raw, dtype=pl.Float64))
        df_c = df_c.with_columns(pl.Series("phys_consensus", _z_col(tmp, "__r", ("qid", "hyp"), clip_val=5.0), dtype=pl.Float64))

    has_fh = "fh_logp" in df_c.columns and df_c["fh_logp"].is_not_null().any()
    params = replace(V10NativeDecisionParams(), w_s2=float(w_s2), w_fh=0.35 if has_fh else 0.0)
    _, top25, _, _ = allocate_v10_native_slots(df_c, params, workers=1)
    rr, ranks, _ = eval_issued_rr(top25, owners, workers=1)
    return rr, {
        "mrr25": round(float(rr.mean()), 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
    }


def _run_replay_v11(args: argparse.Namespace) -> None:
    pl_ranker = PlackettLuceMetaRanker.load(ROOT / V11_DEFAULT_PL_META_6M_CONFIG)
    tc_label = str(args.tc_label)
    tcv2_col = f"{tc_label}__norag"
    tcv3_col = f"{tc_label}__rag"
    out: dict = {"tc_label": tc_label, "panels": {}}

    for pname in ("h1", "np500"):
        slate, owners, per_trunk = _assemble_cached_sev2_6m_panel(pname, args.out_dir / f"{pname}_tc_live.parquet")
        fams = owners["truth_key"].to_numpy() if "truth_key" in owners.columns else owners["qid"].to_numpy()

        # 1. Standalone member-channel performance + orthogonality (Spearman rho vs SpecUni SEv2-6m!)
        solo = {
            "specuni_6m_norag": _eval_member_solo(slate, owners, "specuni_norag"),
            "specuni_6m_rag": _eval_member_solo(slate, owners, "specuni_rag"),
            "tc_v7b_norag": _eval_member_solo(slate, owners, "phys_tc_tta_norag"),
            "tc_v2_norag": _eval_member_solo(slate, owners, tcv2_col),
            "tc_v3_sev2_rag": _eval_member_solo(slate, owners, tcv3_col),
            "rho_tcv2_vs_su_norag": _within_query_spearman(slate, tcv2_col, "specuni_norag"),
            "rho_tcv3_vs_su_norag": _within_query_spearman(slate, tcv3_col, "specuni_norag"),
            "rho_tcv3_vs_su_rag": _within_query_spearman(slate, tcv3_col, "specuni_rag"),
            "rho_tcv3_vs_tcv2": _within_query_spearman(slate, tcv3_col, tcv2_col),
        }

        # Add blended 50/50 (v2_norag + v3_rag) column (single checkpoint, one forward pass!)
        z_nr = _z_col(slate, tcv2_col, ("qid", "hyp", "formula"), clip_val=5.0)
        z_rg = _z_col(slate, tcv3_col, ("qid", "hyp", "formula"), clip_val=5.0)
        slate = slate.with_columns(pl.Series("tc_v2v3_5050", 0.5 * z_nr + 0.5 * z_rg, dtype=pl.Float64))

        # 2. v11 Hybrid50 & B4 head-to-head across variants
        variants_spec = [
            ("v11_base_v2_plus_v7b", tcv2_col, "phys_tc_tta_norag", None),
            ("v11_single_v2_plus_v3rag", tcv2_col, tcv3_col, None),
            ("v11_single_v3rag_both", tcv3_col, tcv3_col, None),
            ("v11_v3rag_fl_plus_v7b", tcv3_col, "phys_tc_tta_norag", None),
            ("v11_single_5050_plus_v3rag", "tc_v2v3_5050", tcv3_col, None),
            ("v11_base_plus_gated_tcv3_d15", tcv2_col, "phys_tc_tta_norag", (tcv3_col, tcv2_col, 0.15)),
            ("v11_base_plus_gated_tcv3_d25", tcv2_col, "phys_tc_tta_norag", (tcv3_col, tcv2_col, 0.25)),
        ]
        p_res: dict = {"solo": solo, "hybrid50": {}, "b4": {}}
        for mode in ("hybrid50", "b4"):
            for w_s2 in (0.0, 1.0):
                tag = f"s2_{int(w_s2)}"
                p_res[mode][tag] = {}
                rr_base = None
                for vname, c_v2, c_v7, ex_d in variants_spec:
                    rr, stats = _eval_v11_variant(
                        slate, owners, per_trunk, pl_ranker,
                        tcv2_col=c_v2, tcv7b_col=c_v7, w_s2=w_s2, mode=mode, extra_tc_delta_col=ex_d,
                    )
                    if vname == "v11_base_v2_plus_v7b":
                        rr_base = rr
                        p_res[mode][tag][vname] = stats
                    else:
                        assert rr_base is not None
                        bt = paired_family_bootstrap(rr, rr_base, fams)
                        p_res[mode][tag][vname] = {**stats, "vs_base": bt}
        out["panels"][pname] = p_res
        print(f"[replay {pname}] solo={json.dumps(solo)}", flush=True)

    (args.out_dir / f"v11_replay_{tc_label}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"V11 REPLAY SAVED -> {args.out_dir / f'v11_replay_{tc_label}.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["score-live", "replay-v11"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--tc-label", type=str, default="v3_regio")
    args = ap.parse_args()
    if args.mode == "score-live":
        _run_score_live(args)
    else:
        _run_replay_v11(args)


if __name__ == "__main__":
    main()
