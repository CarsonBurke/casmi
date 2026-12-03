"""Build & score the full-coverage W1 K=96 (64/16/16) v11-Unify slate (eliminating lists_s3's
10% C1 / 10.5% C2 / 48.8% C3 / 99.7% written missingness) + E2E-v2-10xData-ZeroCE (incl. e2e_p_absent)
on W1 K=96, H1, and NP500!

ZERO sealed H2 access (`check_unsealed` on every path), ZERO NIST, ZERO `pc_sids`,
strict V4 zero-exposure (`v4_leak_check == 0`, fixed precursor-gated `quarantine=True`, `c1_min_prob=0.80`).

Subcommands (clean CPU/GPU separation — never hold GPU during CPU packing!):
  1. `prep`       (CPU `cpujob`): select W1 K=96 (64/16/16) slate, RDKit-fill written formulas,
                  pack candidate graphs + fp_sidecar + V4-clean Flash hits + mapped C1 scores.
  2. `union_ann`  (GPU ~30s): run SpecEmbed-ANN v2 + Flash RRF -> V4-clean `w1_union_hits.parquet` (`v4_leak_check==0`).
  3. `pack_lib`   (CPU `cpujob`): build persistent `iso-rag-sidecar-v3` (`live_library`) once for all 3 GPU jobs.
  4. `su7m`       (GPU): `make-fast-serve` chunk-outer multi-model scoring for ALL 7 SpecUni trunks (`SEv2-6m + v28`).
  5. `e2ev2`      (GPU): `E2E-v2-10xData-ZeroCE` (`phys_e2e_tta` + `e2e_p_absent`) on W1 K=96, H1, NP500.
  6. `tcv3_fwd`   (GPU): `TreeCross-v3-SEv2-RAG` (`tc_norag` + `tc_rag`) + `Forward-v5` + `Forward-v4.5` on W1 K=96.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import compile_cache, receipt  # noqa: E402
from casmi.analogs_embed import build_union_rag_hits  # noqa: E402
from casmi.e2s.kpack import rows_id as kpack_rows_id  # noqa: E402
from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import score_specuni_panel_multi  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_engines import (  # noqa: E402
    score_forward_tta_live,
    score_forward_v5_tta_live,
    score_treecross_tta_live,
    upgrade_live_library_to_v3,
)
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint  # noqa: E402
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_ORTHO_PACKAGE_V7,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    pack_v10_native_candidates,
    score_v10_native_orthogonal_physics,
    select_v10_native_slate,
)
from scripts.v10_native.eval_h1_np500_w1 import (  # noqa: E402
    _build_v4_clean_np500_hits,
    _load_v4_blocked_keys,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
DEFAULT_PACK_DIR = DATA / "tmp/v11_unify_20261203/w1_k96_pack"
DEFAULT_CACHE_DIR = DATA / "tmp/v11_unify_20261203/caches"

SPECUNI_7M_CKPTS: tuple[tuple[str, Path], ...] = (
    ("v26_physics_sev2_pf3", MAIN_ROOT / "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v1_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt"),
    ("v25_freshtrunk_sev2_pf3", MAIN_ROOT / "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt"),
    ("v7_arch_sev2_pf3", MAIN_ROOT / "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v3_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt"),
    ("v21_zeroce_peakduel_sev2_pf3", MAIN_ROOT / "runs/specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt"),
    ("v28_scratch_v26_sev2_pf3", MAIN_ROOT / "runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt"),
)
E2E_V2_CKPT = MAIN_ROOT / "runs/isoformer/e2e_v2_10x_zeroce/best.pt"
TCV3_CKPT = MAIN_ROOT / "runs/treecross/v3_sev2_rag/ema_best.pt"
FWD5_CKPT = MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_best.pt"
FWD45_CKPT = MAIN_ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"


def _w1_exclude_keys() -> set[str]:
    v4_blocked = _load_v4_blocked_keys(DATA)
    w1_own = load_w1_held_panel(DATA, include_archived_plugins=False).owners
    w1_truth = set(w1_own["truth_key"].drop_nulls().to_list())
    return v4_blocked | w1_truth


def cmd_prep(pack_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    pack_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prep] Building W1 K=96 (64/16/16) packed slate into {pack_dir} (workers={workers})...", flush=True)

    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    q_all = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    valid_qids = set(w1.owners["qid"].to_list())
    q_sub = q_all.filter(pl.col("qid").is_in(list(valid_qids))).sort("qid")

    # Select exact K=96 (64 members / 16 edits / 16 written) covering 100% C1, 98.5% C2, 84.3% C3!
    slate, _ = select_v10_native_slate(
        w1.slots, k=96, k_member=64, k_edit=16, k_written=16, workers=workers, keep_s2=True
    )
    # Fill real RDKit molecular formulas for written hypotheses (Red-Team Bug #5!)
    slate = _fill_missing_formulas_by_smiles(slate)
    # Drop any rows still lacking formula or smiles
    slate = slate.filter(
        pl.col("smiles").is_not_null()
        & (pl.col("smiles").str.len_chars() > 0)
        & pl.col("formula").is_not_null()
        & (pl.col("formula").str.len_chars() > 0)
    )
    print(
        f"  slate selected: rows={slate.height}, qids={slate['qid'].n_unique()}, "
        f"mem={(slate['member'] & ~slate['written']).sum()}, "
        f"edit={(~slate['member'] & ~slate['written']).sum()}, "
        f"written={slate['written'].sum()}",
        flush=True,
    )

    packed_dir = pack_dir / "packed"
    mat_slate, pack_stats = pack_v10_native_candidates(slate, packed_dir, workers=workers)
    mat_slate.write_parquet(pack_dir / "mat_slate.parquet")
    q_sub.write_parquet(pack_dir / "queries.parquet")

    spec_src = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/spectra").resolve()
    spec_dst = pack_dir / "spectra"
    if spec_dst.is_symlink() or spec_dst.exists():
        spec_dst.unlink()
    spec_dst.symlink_to(spec_src)

    q_store_dir = check_unsealed(DATA / "corpus/spectra_store").resolve()
    (pack_dir / "build.json").write_text(
        json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(q_store_dir)})
    )

    lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
    )
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(
        pack_dir / "table.parquet"
    )
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(pack_dir / "slate_keys.parquet")
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles").write_parquet(pack_dir / "proposals.parquet")

    # Build FP sidecar once for E2E-v2 and TreeCross-v3
    fp_dir = pack_dir / "fp_sidecar"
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

    # Build strictly V4-clean W1 Flash hits (exclude v4_blocked | w1_truth_keys!)
    exclude_keys = _w1_exclude_keys()
    excl_series = pl.Series(sorted(exclude_keys), dtype=pl.String).implode()
    lib_store = SpectrumStore(check_unsealed(DATA / "library/spectra_store"))
    lib_struct = pl.read_parquet(check_unsealed(DATA / "library/structures.parquet"), columns=["mol_id", "key"])
    donors = pl.read_parquet(check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/donors.parquet")).rename(
        {"bag_id": "qid"}
    ).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(list(valid_qids)))
    mol_ids = lib_store.mol_id[donors["lib_row"].to_numpy()]
    enriched = donors.with_columns(pl.Series("mol_id", mol_ids, dtype=pl.Int64)).join(
        lib_struct.select(pl.col("mol_id").cast(pl.Int64), pl.col("key").alias("lib_key")),
        on="mol_id",
        how="left",
    )
    clean_flash = (
        enriched.filter(
            ~pl.col("key").is_in(excl_series)
            & ~pl.col("lib_key").is_in(excl_series)
            & pl.col("sim").is_finite()
            & (pl.col("sim") > 0.0)
        )
        .sort(["qid", "sim", "lib_row"], descending=[False, True, False])
        .unique(["qid", "mol_id"], keep="first", maintain_order=True)
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("mol_id").cast(pl.Int64),
            pl.col("lib_row").cast(pl.Int64),
            pl.col("sim").cast(pl.Float64),
        )
    )
    n_leak = (
        clean_flash.join(lib_struct.select(pl.col("mol_id").cast(pl.Int64), "key"), on="mol_id", how="left")
        .filter(pl.col("key").is_in(excl_series))
        .height
    )
    if n_leak > 0:
        raise RuntimeError(f"V4 embargo violation in W1 flash hits: {n_leak}")
    clean_flash.write_parquet(pack_dir / "w1_flash_hits.parquet")

    # Map precomputed V4-clean W1 C1PeakFormer v3 scores onto mat_slate packed `row`s (c1_min_prob=0.80)
    c1_raw = pl.read_parquet(check_unsealed(DATA / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet"))
    key_col = "key" if "key" in c1_raw.columns else "ik14"
    c1_base = c1_raw.drop("row") if "row" in c1_raw.columns else c1_raw
    c1_mapped = c1_base.with_columns(pl.col("bag_id").cast(pl.Int64).alias("qid")).join(
        mat_slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String).alias(key_col),
            pl.col("row").cast(pl.Int64),
        ).unique(["qid", "row"]),
        on=["qid", key_col],
        how="inner",
    )
    c1_mapped.write_parquet(pack_dir / "w1_c1_mapped.parquet")

    meta = {
        "wall_s": round(time.monotonic() - t0, 2),
        "rows": int(mat_slate.height),
        "queries": int(q_sub.height),
        "packed_molecules": n_packed,
        "flash_hits": int(clean_flash.height),
        "flash_v4_leak_check": n_leak,
        "c1_mapped_rows": int(c1_mapped.height),
        "c1_active_080": int(c1_mapped.filter(pl.col("c1_prob") >= 0.80)["qid"].n_unique()) if "c1_prob" in c1_mapped.columns else 0,
        "pack_stats": pack_stats,
    }
    (pack_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep] Done: {json.dumps(meta)}", flush=True)


def cmd_union_ann(pack_dir: Path) -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_sub = pl.read_parquet(pack_dir / "queries.parquet")
    q_store = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    se_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
    se_idx = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX)
    exclude_keys = _w1_exclude_keys()

    h_hits, union_tel = build_union_rag_hits(
        q_sub.select("qid", "spectra"),
        q_store,
        se_ckpt,
        se_idx,
        ref_root,
        pack_dir / "w1_union_hits.parquet",
        device,
        flash_hits=pack_dir / "w1_flash_hits.parquet",
        flash_reference_root=check_unsealed(DATA / "library"),
        exclude_keys=exclude_keys,
        se_top=32,
        fl_top=16,
        out_top=32,
        use_fp16=True,
    )
    if int(union_tel.get("v4_leak_check", 0)) != 0:
        raise RuntimeError(f"V4 leak check failed on W1 union hits: {union_tel}")
    h_manifest = pack_dir / "hybrid_manifest.json"
    receipt.write(
        h_manifest,
        hybrid_binding(check_unsealed(DATA / "corpus/spectra_store"), ref_root / "spectra_store", h_hits, pack_dir / "queries.parquet"),
    )
    union_tel["wall_s_total"] = round(time.monotonic() - t0, 2)
    (pack_dir / "union_ann_meta.json").write_text(json.dumps(union_tel, indent=2) + "\n")
    print(f"[union_ann] Done: {json.dumps(union_tel)}", flush=True)


def cmd_pack_lib(pack_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    lib_opts, lib_rep = build_live_library(
        pack_dir,
        pack_dir / "slate_keys.parquet",
        pl.read_parquet(pack_dir / "proposals.parquet"),
        check_unsealed(DATA / "corpus/spectra_store"),
        ref_root,
        pack_dir / "w1_union_hits.parquet",
        pack_dir / "queries.parquet",
        pack_dir / "live_library",
        workers,
        hybrid_manifest=pack_dir / "hybrid_manifest.json",
        donor_width=25,
        quarantine=True,
    )
    upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
    meta = {
        "wall_s": round(time.monotonic() - t0, 2),
        "library_sidecar": str(lib_opts["library_sidecar"]),
        "library_inputs": str(lib_opts["library_inputs"]),
        "lib_rep": lib_rep,
    }
    (pack_dir / "pack_lib_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[pack_lib] Done in {meta['wall_s']}s: sidecar={meta['library_sidecar']}", flush=True)


def _open_w1_lib(pack_dir: Path) -> tuple[LibrarySidecar, dict]:
    meta = json.loads((pack_dir / "pack_lib_meta.json").read_text())
    lib_sc = LibrarySidecar.open(
        Path(meta["library_sidecar"]),
        Path(meta["library_inputs"]),
        pack_dir / "spectra",
        pack_dir / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )
    return lib_sc, meta


def _open_w1_c1_store(pack_dir: Path, min_prob: float = 0.80) -> C1CandidateStore | None:
    p = pack_dir / "w1_c1_mapped.parquet"
    if not p.is_file():
        return None
    df = pl.read_parquet(p)
    if df.is_empty():
        return None
    return C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=min_prob)


def cmd_su7m(pack_dir: Path, cache_dir: Path, c1_min_prob: float = 0.80) -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)
        torch.cuda.reset_peak_memory_stats(device)

    mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet")
    q_sub = pl.read_parquet(pack_dir / "queries.parquet")
    lib_sc, _ = _open_w1_lib(pack_dir)
    c1_store = _open_w1_c1_store(pack_dir, min_prob=c1_min_prob)
    cdf = mat_slate.select("qid", "ik14", "row", "formula")

    # Group 7 models by denoise_mode for chunk-outer multi-model make-fast-serve execution!
    by_mode: dict[str, list[tuple[str, Path, object]]] = defaultdict(list)
    for name, ckpt in SPECUNI_7M_CKPTS:
        model, _ = load_specuni_checkpoint(check_unsealed(ckpt), device)
        dmode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
        by_mode[dmode].append((name, ckpt, model))

    out_dir = cache_dir / "su7m_w1_k96"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {}
    ckpt_names: list[str] = []
    model_stats: list[dict] = []

    for dmode, group in by_mode.items():
        tg = time.monotonic()
        models = [g[2] for g in group]
        c1_list = [c1_store if getattr(m.cfg, "use_c1_readout", False) else None for m in models]
        dfs = score_specuni_panel_multi(
            models,
            q_sub.select("qid", "spectra"),
            cdf,
            pack_dir / "spectra",
            pack_dir / "packed",
            device,
            id_col="qid",
            batch_queries=2,
            chunk_k=32,
            s_max=12,
            library_sidecar=lib_sc,
            c1_stores=c1_list,
            use_tta=False,
            denoise_mode=dmode,
        )
        gw = round(time.monotonic() - tg, 2)
        for (name, ckpt, _), df_m in zip(group, dfs, strict=True):
            df_u = df_m.unique(["qid", "row"], keep="first")
            al = mat_slate.select("qid", "row").join(df_u, on=["qid", "row"], how="left", maintain_order="left")
            idx = len(ckpt_names)
            ckpt_names.append(name)
            rag_col = "specuni_rag" if "specuni_rag" in al.columns else "specuni_score"
            norag_col = "specuni_norag" if "specuni_norag" in al.columns else "specuni_score"
            fwd_col = "specuni_fwd" if "specuni_fwd" in al.columns else "specuni_ll_fwd"
            for dst_f, src_c in (
                ("rag", rag_col),
                ("norag", norag_col),
                ("fwd", fwd_col),
                ("p_absent", "specuni_p_absent"),
            ):
                npz_payload[f"m{idx}__{dst_f}"] = al[src_c].cast(pl.Float64).fill_null(np.nan).to_numpy()
            model_stats.append({"name": name, "ckpt": str(ckpt), "denoise_mode": dmode, "group_wall_s": gw})
        for _, _, m in group:
            del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    npz_payload["ckpt_names"] = np.asarray(ckpt_names, dtype=object)
    np.savez_compressed(out_dir / "per_model.npz", **npz_payload)
    mat_slate.select("qid", "ik14", "row", "member", "written", "formula").write_parquet(out_dir / "cands_keys.parquet")
    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    summary = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram,
        "rows": int(mat_slate.height),
        "queries": int(q_sub.height),
        "c1_min_prob": c1_min_prob,
        "models": model_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[su7m] Done: {json.dumps(summary)}", flush=True)


def cmd_e2ev2(pack_dir: Path, cache_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=True,
        w_e2e=0.30,
        w_tc=0.0,
        w_tcv2=0.0,
        w_fwd40=0.0,
        w_fwd45=0.0,
        e2e_tta_mode="fast_v1",
        e2e_max_candidates=96,
        e2e_anchor=16,
        max_scans=16,
    )
    ortho_ckpts = replace(
        OrthogonalPhysicsCheckpoints.from_package_v7(check_unsealed(MAIN_ROOT / DEFAULT_ORTHO_PACKAGE_V7)),
        e2e_ckpt=check_unsealed(E2E_V2_CKPT),
    )
    stats: dict[str, dict] = {}

    # 1. H1 & NP500 (adds BOTH phys_e2e_tta AND e2e_p_absent on exact live K=96 slates! ~4.5m total)
    for panel_name, slate_p, q_p, spec_dir, q_store_dir, flash_hits_p, flash_ref_root in [
        (
            "h1",
            cache_dir / "su6m_h1/h1/scored_slate.parquet",
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/spectra",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/hybrid/hits.parquet",
            DATA / "library",
        ),
        (
            "np500",
            cache_dir / "su6m_np500/np500/scored_slate.parquet",
            DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
            DATA / "tmp/verifier_20261122/np500/table/spectra",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            None,
            DATA / "library",
        ),
    ]:
        out_p = cache_dir / f"e2ev2_{panel_name}.parquet"
        if out_p.is_file():
            stats[panel_name] = {"skipped": True}
            continue
        tp = time.monotonic()
        slate = pl.read_parquet(check_unsealed(slate_p))
        q_sub = pl.read_parquet(check_unsealed(q_p), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        q_sub = q_sub.filter(pl.col("qid").is_in(slate["qid"].unique().implode())).sort("qid")
        ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
        se_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
        se_idx = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX)
        q_store = SpectrumStore(check_unsealed(q_store_dir))

        with TemporaryDirectory(prefix=f"v11u-e2e-{panel_name}-", dir=cache_dir) as td:
            tmp_p = Path(td)
            mat_dir = tmp_p / "mat"
            mat_dir.mkdir(parents=True, exist_ok=True)
            packed_dir = mat_dir / "packed"
            mat_slate, _ = pack_v10_native_candidates(
                slate.drop("row") if "row" in slate.columns else slate, packed_dir, workers=workers
            )
            (mat_dir / "spectra").symlink_to(check_unsealed(spec_dir).resolve())
            (mat_dir / "build.json").write_text(
                json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(q_store_dir).resolve())})
            )
            lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
                pl.format("R{}", pl.col("row")).alias("_lib_ik14")
            )
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(
                mat_dir / "table.parquet"
            )
            q_sub.write_parquet(mat_dir / "queries.parquet")
            slate_keys_p = tmp_p / "slate_keys.parquet"
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(slate_keys_p)

            if panel_name == "np500":
                np_own = load_np500_panel(DATA, include_archived_plugins=False).owners
                fh_p, excl_k, _ = _build_v4_clean_np500_hits(
                    DATA, set(np_own["truth_key"].to_list()), tmp_p / "np500_v4_hits.parquet"
                )
            else:
                h1_own = load_h1_panel(DATA, include_archived_plugins=False).owners
                excl_k = _load_v4_blocked_keys(DATA) | set(h1_own["truth_key"].to_list())
                fh_p = check_unsealed(flash_hits_p)

            h_hits, _ = build_union_rag_hits(
                q_sub.select("qid", "spectra"),
                q_store,
                se_ckpt,
                se_idx,
                ref_root,
                tmp_p / "union_hits.parquet",
                device,
                flash_hits=fh_p,
                flash_reference_root=check_unsealed(flash_ref_root),
                exclude_keys=excl_k,
                se_top=32,
                fl_top=16,
                out_top=32,
                use_fp16=True,
            )
            h_man = tmp_p / "hybrid_manifest.json"
            receipt.write(
                h_man,
                hybrid_binding(check_unsealed(q_store_dir), ref_root / "spectra_store", h_hits, mat_dir / "queries.parquet"),
            )
            lib_opts, _ = build_live_library(
                mat_dir,
                slate_keys_p,
                lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles"),
                check_unsealed(q_store_dir),
                ref_root,
                h_hits,
                mat_dir / "queries.parquet",
                tmp_p / "live_library",
                workers,
                hybrid_manifest=h_man,
                donor_width=25,
                quarantine=True,
            )
            v3_sha, topo_sha = upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
            lib_opts["library_sha"] = v3_sha
            lib_opts["library_topology_sha"] = topo_sha
            scores_d, tel = score_v10_native_orthogonal_physics(
                ortho_cfg=ortho_cfg,
                ortho_ckpts=ortho_ckpts,
                mat_dir=mat_dir,
                packed_dir=packed_dir,
                spectra_dir=check_unsealed(spec_dir),
                mat_slate=mat_slate,
                q_sub=q_sub,
                device=device,
                workers=workers,
                query_store_dir=check_unsealed(q_store_dir),
                lib_opts=lib_opts,
                force_fp16=True,
            )
            mat_slate.select("qid", "ik14").with_columns(
                pl.Series("e2e_v2_score", np.asarray(scores_d["phys_e2e_tta"], dtype=np.float64)),
                pl.Series("e2e_v2_p_absent", np.asarray(scores_d["e2e_p_absent"], dtype=np.float64)),
            ).write_parquet(out_p)
            stats[panel_name] = {
                "wall_s": round(time.monotonic() - tp, 2),
                "rows": int(mat_slate.height),
                "nan_score": int(np.isnan(scores_d["phys_e2e_tta"]).sum()),
                "nan_pabs": int(np.isnan(scores_d["e2e_p_absent"]).sum()),
                "tel": tel,
            }
            print(f"[e2ev2 {panel_name}] wall={stats[panel_name]['wall_s']}s rows={mat_slate.height} nan={stats[panel_name]['nan_score']}/{stats[panel_name]['nan_pabs']}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. W1 K=96 (using persistent shared pack_dir + live_library!)
    w1_out = cache_dir / "e2ev2_w1_k96.parquet"
    if not w1_out.is_file():
        tp = time.monotonic()
        mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet")
        q_sub = pl.read_parquet(pack_dir / "queries.parquet")
        lib_meta = json.loads((pack_dir / "pack_lib_meta.json").read_text())
        sc_dir = Path(lib_meta["library_sidecar"])
        lib_opts = {
            "library_sidecar": sc_dir,
            "library_inputs": Path(lib_meta["library_inputs"]),
            "library_sha": receipt.file_digest(sc_dir / "manifest.json")["sha256"],
            "library_topology_sha": receipt.file_digest(sc_dir / "topology" / "manifest.json")["sha256"],
        }
        scores_d, tel = score_v10_native_orthogonal_physics(
            ortho_cfg=ortho_cfg,
            ortho_ckpts=ortho_ckpts,
            mat_dir=pack_dir,
            packed_dir=pack_dir / "packed",
            spectra_dir=pack_dir / "spectra",
            mat_slate=mat_slate,
            q_sub=q_sub,
            device=device,
            workers=workers,
            query_store_dir=check_unsealed(DATA / "corpus/spectra_store"),
            lib_opts=lib_opts,
            force_fp16=True,
        )
        mat_slate.select("qid", "ik14").with_columns(
            pl.Series("e2e_v2_score", np.asarray(scores_d["phys_e2e_tta"], dtype=np.float64)),
            pl.Series("e2e_v2_p_absent", np.asarray(scores_d["e2e_p_absent"], dtype=np.float64)),
        ).write_parquet(w1_out)
        stats["w1_k96"] = {
            "wall_s": round(time.monotonic() - tp, 2),
            "rows": int(mat_slate.height),
            "nan_score": int(np.isnan(scores_d["phys_e2e_tta"]).sum()),
            "nan_pabs": int(np.isnan(scores_d["e2e_p_absent"]).sum()),
            "tel": tel,
        }
        print(f"[e2ev2 w1_k96] wall={stats['w1_k96']['wall_s']}s rows={mat_slate.height}", flush=True)

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    (cache_dir / "e2ev2_telemetry.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[e2ev2] ALL DONE in {stats['total_wall_s']}s", flush=True)


def cmd_tcv3_fwd(pack_dir: Path, cache_dir: Path, workers: int, c1_min_prob: float = 0.80) -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet")
    q_sub = pl.read_parquet(pack_dir / "queries.parquet")
    q_store = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    q_to_sp = {int(q): [int(x) for x in sp] for q, sp in q_sub.select("qid", "spectra").iter_rows()}
    amp_dt = torch.float16 if device.type == "cuda" else None
    stats: dict[str, dict] = {}

    # 1. TreeCross-v3-SEv2-RAG on W1 K=96
    tc_out = cache_dir / "tcv3_w1_k96.parquet"
    if not tc_out.is_file():
        tp = time.monotonic()
        lib_sc, _ = _open_w1_lib(pack_dir)
        c1_store = _open_w1_c1_store(pack_dir, min_prob=c1_min_prob)
        c1_df = pl.read_parquet(pack_dir / "w1_c1_mapped.parquet")
        if not c1_df.is_empty() and "c1_prob" in c1_df.columns:
            c1_j = c1_df.group_by(["qid", "row"]).agg(pl.col("c1_prob").cast(pl.Float64).max())
            c1_prob_row = (
                mat_slate.select("qid", "row")
                .join(c1_j, on=["qid", "row"], how="left", maintain_order="left")["c1_prob"]
                .fill_null(0.0)
                .fill_nan(0.0)
                .to_numpy()
            )
        else:
            c1_prob_row = np.zeros(mat_slate.height, dtype=np.float64)
        adducts_p = check_unsealed(DATA / "corpus/spectra_store/adducts.txt")
        tc_nr, tc_rg, _, rep = score_treecross_tta_live(
            check_unsealed(TCV3_CKPT),
            pack_dir / "packed",
            pack_dir / "spectra",
            pack_dir / "fp_sidecar",
            adducts_p,
            mat_slate.select("qid", "row", "formula"),
            q_sub.select("qid", "spectra"),
            lib_sc,
            device,
            tta_enabled=False,
            c1_store=c1_store,
        )
        mat_slate.select("qid", "ik14").with_columns(
            pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
            pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
            pl.Series("c1_prob", c1_prob_row),
        ).write_parquet(tc_out)
        stats["tcv3"] = {"wall_s": round(time.monotonic() - tp, 2), "rows": int(mat_slate.height), "rep": rep}
        print(f"[tcv3 w1_k96] wall={stats['tcv3']['wall_s']}s", flush=True)
        del lib_sc, c1_store
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Forward-v5-10xData-ZeroCE on W1 K=96
    f5_out = cache_dir / "fwd5_w1_k96.parquet"
    if not f5_out.is_file():
        tp = time.monotonic()
        f5_tta, f5_st, _, rep5 = score_forward_v5_tta_live(
            check_unsealed(FWD5_CKPT),
            mat_slate.select("qid", "smiles"),
            q_to_sp,
            q_store,
            device,
            amp_dt,
            workers,
            with_ppm_tta=True,
            pair_budget=512000,
        )
        mat_slate.select("qid", "ik14").with_columns(
            pl.Series("fwd5_bilat", np.asarray(f5_tta, dtype=np.float64)),
            pl.Series("fwd5_ll", np.asarray(f5_st, dtype=np.float64)),
        ).write_parquet(f5_out)
        stats["fwd5"] = {"wall_s": round(time.monotonic() - tp, 2), "rows": int(mat_slate.height), "rep": rep5}
        print(f"[fwd5 w1_k96] wall={stats['fwd5']['wall_s']}s", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Forward-v4.5 on W1 K=96
    f45_out = cache_dir / "fwd45_w1_k96.parquet"
    if not f45_out.is_file():
        tp = time.monotonic()
        f45_tta, f45_st, _, rep45 = score_forward_tta_live(
            check_unsealed(FWD45_CKPT),
            mat_slate.select("qid", "smiles"),
            q_to_sp,
            q_store,
            device,
            amp_dt,
            workers,
            with_bilat=False,
            pair_budget=512000,
        )
        mat_slate.select("qid", "ik14").with_columns(
            pl.Series("fwd45_tta_ll", np.asarray(f45_tta, dtype=np.float64)),
            pl.Series("fwd45_stock_ll", np.asarray(f45_st, dtype=np.float64)),
            pl.Series("fwd45_ll", np.asarray(f45_tta, dtype=np.float64)),
        ).write_parquet(f45_out)
        stats["fwd45"] = {"wall_s": round(time.monotonic() - tp, 2), "rows": int(mat_slate.height), "rep": rep45}
        print(f"[fwd45 w1_k96] wall={stats['fwd45']['wall_s']}s", flush=True)

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    (cache_dir / "tcv3_fwd_w1_k96_telemetry.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[tcv3_fwd] ALL DONE in {stats['total_wall_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prep", "union_ann", "pack_lib", "su7m", "e2ev2", "tcv3_fwd"))
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(8, compile_cache.grant())))
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    args = ap.parse_args()

    with Scope() as scope:
        if args.cmd == "prep":
            cmd_prep(args.pack_dir, args.workers)
        elif args.cmd == "union_ann":
            cmd_union_ann(args.pack_dir)
        elif args.cmd == "pack_lib":
            cmd_pack_lib(args.pack_dir, args.workers)
        elif args.cmd == "su7m":
            cmd_su7m(args.pack_dir, args.cache_dir, c1_min_prob=args.c1_min_prob)
        elif args.cmd == "e2ev2":
            cmd_e2ev2(args.pack_dir, args.cache_dir, args.workers)
        elif args.cmd == "tcv3_fwd":
            cmd_tcv3_fwd(args.pack_dir, args.cache_dir, args.workers, c1_min_prob=args.c1_min_prob)
        print(f"[{args.cmd}] usage={json.dumps(scope.report())}", flush=True)


if __name__ == "__main__":
    main()
