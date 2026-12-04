"""Score fresh v12 engines (`SpecUni v29-CleanScratch` + `Forward-v5 Anchored Latent-CE`) onto the
`v11/v12` panel caches (`W1 K=96`, `H1`, `NP500`, `SwapGuard`) with structured reliability observables.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed` on every path),
  - ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`v4_leak_check == 0`, `quarantine=True`),
  - Clean CPU/GPU separation: CPU packing runs under `cpujob`, GPU scoring runs under `mlq` + `gpuscope`.

Subcommands:
  1. `prep_w1`            (CPU): build W1 K=96 packed slate (no fp_sidecar needed) + V4-clean Flash hits + C1 map.
  2. `union_ann_w1`       (GPU): run SpecEmbed-ANN v2 + Flash RRF -> V4-clean `w1_union_hits.parquet`.
  3. `pack_lib_w1`        (CPU): build persistent `iso-rag-sidecar-v3` (`live_library`) for W1 K=96.
  4. `v29_w1`             (GPU): score `SpecUni v29-CleanScratch` on W1 K=96 (`c1_min_prob=0.80`).
  5. `fwd5_lce_and_v29_sg`(GPU): score `Forward-v5 Anchored Latent-CE` (`with_latent_ce=True`, incl.
                                  `fwd5_unmatched` / `fwd5_explained`) on H1, NP500, SwapGuard, W1 K=96,
                                  AND score `SpecUni v29-CleanScratch` on SwapGuard (`table` + `table_perm`).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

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
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import score_specuni_panel_multi  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_engines import (  # noqa: E402
    score_forward_v5_tta_live,
    upgrade_live_library_to_v3,
)
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint  # noqa: E402
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    pack_v10_native_candidates,
    score_v10_native_specuni,
    select_v10_native_slate,
)
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE_DIR = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
DEFAULT_OUT_DIR = DATA / "tmp/v12_engines_20261203"

V29_NAME = "v29_clean_scratch_sev2_pf3"
V29_CKPT = MAIN_ROOT / "runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt"
FWD5_CKPT = MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_best.pt"


def _w1_exclude_keys() -> set[str]:
    v4_blocked = _load_v4_blocked_keys(DATA)
    w1_own = load_w1_held_panel(DATA, include_archived_plugins=False).owners
    w1_truth = set(w1_own["truth_key"].drop_nulls().to_list())
    return v4_blocked | w1_truth


def cmd_prep_w1(out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    pack_dir = out_dir / "w1_k96_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prep_w1] Building W1 K=96 packed slate into {pack_dir} (workers={workers})...", flush=True)

    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    q_all = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    valid_qids = set(w1.owners["qid"].to_list())
    q_sub = q_all.filter(pl.col("qid").is_in(list(valid_qids))).sort("qid")

    slate, _ = select_v10_native_slate(
        w1.slots, k=96, k_member=64, k_edit=16, k_written=16, workers=workers, keep_s2=True
    )
    slate = _fill_missing_formulas_by_smiles(slate)
    slate = slate.filter(
        pl.col("smiles").is_not_null()
        & (pl.col("smiles").str.len_chars() > 0)
        & pl.col("formula").is_not_null()
        & (pl.col("formula").str.len_chars() > 0)
    )

    # Verify exact parity with su7m_w1_k96/cands_keys.parquet
    ref_keys = pl.read_parquet(check_unsealed(V11_CACHE_DIR / "su7m_w1_k96/cands_keys.parquet")).select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    cur_keys = slate.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
    if not cur_keys.equals(ref_keys):
        ov = cur_keys.join(ref_keys, on=["qid", "ik14"], how="inner").height
        print(
            f"  [WARN] W1 K=96 order/row diff vs su7m: cur={cur_keys.height}, ref={ref_keys.height}, overlap={ov}",
            flush=True,
        )
    else:
        print(f"  [OK] W1 K=96 exact 100% row-identical match with su7m_w1_k96 ({cur_keys.height} rows)", flush=True)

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

    # Strictly V4-clean W1 Flash hits
    exclude_keys = _w1_exclude_keys()
    excl_series = pl.Series(sorted(exclude_keys), dtype=pl.String).implode()
    lib_store = SpectrumStore(check_unsealed(DATA / "library/spectra_store"))
    lib_struct = pl.read_parquet(check_unsealed(DATA / "library/structures.parquet"), columns=["mol_id", "key"])
    donors = (
        pl.read_parquet(check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/donors.parquet"))
        .rename({"bag_id": "qid"})
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(list(valid_qids)))
    )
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

    # Map precomputed V4-clean W1 C1PeakFormer v3 scores onto mat_slate packed rows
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
        "flash_hits": int(clean_flash.height),
        "flash_v4_leak_check": n_leak,
        "c1_mapped_rows": int(c1_mapped.height),
        "pack_stats": pack_stats,
    }
    (pack_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep_w1] Done: {json.dumps(meta)}", flush=True)


def cmd_union_ann_w1(out_dir: Path) -> None:
    t0 = time.monotonic()
    pack_dir = out_dir / "w1_k96_pack"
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
    print(f"[union_ann_w1] Done: {json.dumps(union_tel)}", flush=True)


def cmd_pack_lib_w1(out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    pack_dir = out_dir / "w1_k96_pack"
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
    print(f"[pack_lib_w1] Done in {meta['wall_s']}s: sidecar={meta['library_sidecar']}", flush=True)


def cmd_v29_w1(out_dir: Path, c1_min_prob: float = 0.80) -> None:
    t0 = time.monotonic()
    pack_dir = out_dir / "w1_k96_pack"
    v29_out = out_dir / "su1m_v29/w1_k96"
    v29_out.mkdir(parents=True, exist_ok=True)
    if (v29_out / "per_model.npz").is_file() and (v29_out / "cands_keys.parquet").is_file():
        print(f"[v29_w1] Already exists at {v29_out}, skipping.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)
        torch.cuda.reset_peak_memory_stats(device)

    mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet")
    q_sub = pl.read_parquet(pack_dir / "queries.parquet")
    lib_meta = json.loads((pack_dir / "pack_lib_meta.json").read_text())
    lib_sc = LibrarySidecar.open(
        Path(lib_meta["library_sidecar"]),
        Path(lib_meta["library_inputs"]),
        pack_dir / "spectra",
        pack_dir / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )
    c1_df = pl.read_parquet(pack_dir / "w1_c1_mapped.parquet")
    c1_store = C1CandidateStore.from_dataframe(c1_df, id_col="qid", min_prob=c1_min_prob) if not c1_df.is_empty() else None

    model, _ = load_specuni_checkpoint(check_unsealed(V29_CKPT), device)
    dmode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
    c1_list = [c1_store if getattr(model.cfg, "use_c1_readout", False) else None]

    dfs = score_specuni_panel_multi(
        [model],
        q_sub.select("qid", "spectra"),
        mat_slate.select("qid", "ik14", "row", "formula"),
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
    df_m = dfs[0].unique(["qid", "row"], keep="first")
    al = mat_slate.select("qid", "row").join(df_m, on=["qid", "row"], how="left", maintain_order="left")
    rag_col = "specuni_rag" if "specuni_rag" in al.columns else "specuni_score"
    norag_col = "specuni_norag" if "specuni_norag" in al.columns else "specuni_score"
    fwd_col = "specuni_fwd" if "specuni_fwd" in al.columns else "specuni_ll_fwd"

    npz_payload: dict[str, np.ndarray] = {"ckpt_names": np.asarray([V29_NAME], dtype=object)}
    nan_counts: dict[str, int] = {}
    for dst_f, src_c in (
        ("rag", rag_col),
        ("norag", norag_col),
        ("fwd", fwd_col),
        ("p_absent", "specuni_p_absent"),
    ):
        arr = al[src_c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        npz_payload[f"m0__{dst_f}"] = arr
        nan_counts[dst_f] = int(np.isnan(arr).sum())

    np.savez_compressed(v29_out / "per_model.npz", **npz_payload)
    mat_slate.select("qid", "ik14", "row", "member", "written", "formula").write_parquet(v29_out / "cands_keys.parquet")
    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    summary = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram,
        "rows": int(mat_slate.height),
        "queries": int(q_sub.height),
        "c1_min_prob": c1_min_prob,
        "denoise_mode": dmode,
        "ckpt": str(V29_CKPT),
        "nan_counts": nan_counts,
    }
    (v29_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[v29_w1] Done: {json.dumps(summary)}", flush=True)
    del model, lib_sc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _score_fwd5_lce_panel(
    name: str,
    cands_df: pl.DataFrame,
    q_to_sp: dict[int, list[int]],
    q_store: SpectrumStore,
    out_path: Path,
    device: torch.device,
    amp_dt: torch.dtype | None,
    workers: int,
) -> dict:
    if out_path.is_file():
        return {"skipped": True, "path": str(out_path)}
    tp = time.monotonic()
    lce_sc, stock_sc, unm_sc, rep = score_forward_v5_tta_live(
        check_unsealed(FWD5_CKPT),
        cands_df.select("qid", "smiles"),
        q_to_sp,
        q_store,
        device,
        amp_dt,
        workers,
        with_ppm_tta=False,
        with_latent_ce=True,
        pair_budget=512_000,
    )
    unm_arr = np.asarray(unm_sc, dtype=np.float64)
    expl_arr = np.where(np.isfinite(unm_arr), np.clip(1.0 - unm_arr, 0.0, 1.0), np.nan)
    pl.DataFrame(
        {
            "qid": cands_df["qid"].cast(pl.Int64),
            "ik14": cands_df["ik14"].cast(pl.String),
            "fwd5_lce_bilat": np.asarray(lce_sc, dtype=np.float64),
            "fwd5_stock_bilat": np.asarray(stock_sc, dtype=np.float64),
            "fwd5_unmatched": unm_arr,
            "fwd5_explained": expl_arr,
        }
    ).write_parquet(out_path)
    out = {
        "panel": name,
        "wall_s": round(time.monotonic() - tp, 2),
        "rows": int(cands_df.height),
        "nan_lce": int(np.isnan(lce_sc).sum()),
        "nan_unm": int(np.isnan(unm_arr).sum()),
        "mean_explained": round(float(np.nanmean(expl_arr)), 4),
        "rep": rep,
    }
    print(f"[fwd5_lce {name}] {json.dumps(out)}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def cmd_fwd5_lce_and_v29_sg(out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        configure_fp16()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.float16 if device.type == "cuda" else None
    stats: dict[str, dict] = {}

    # 1. H1 Forward-v5 Anchored Latent-CE
    h1_slate = pl.read_parquet(check_unsealed(V11_CACHE_DIR / "su6m_h1/h1/scored_slate.parquet")).select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles"
    )
    h1_q = pl.read_parquet(
        check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64))
    h1_store = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
    h1_q2sp = {int(q): [int(s) for s in sp] for q, sp in h1_q.select("qid", "spectra").iter_rows()}
    stats["fwd5_lce_h1"] = _score_fwd5_lce_panel(
        "h1", h1_slate, h1_q2sp, h1_store, out_dir / "fwd5_lce_h1.parquet", device, amp_dt, workers
    )

    # 2. NP500 Forward-v5 Anchored Latent-CE
    np_slate = pl.read_parquet(check_unsealed(V11_CACHE_DIR / "su6m_np500/np500/scored_slate.parquet")).select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles"
    )
    np_q = pl.read_parquet(
        check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64))
    np_store = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    np_q2sp = {int(q): [int(s) for s in sp] for q, sp in np_q.select("qid", "spectra").iter_rows()}
    stats["fwd5_lce_np500"] = _score_fwd5_lce_panel(
        "np500", np_slate, np_q2sp, np_store, out_dir / "fwd5_lce_np500.parquet", device, amp_dt, workers
    )

    # 3. SwapGuard (right + perm) Forward-v5 Anchored Latent-CE
    sg_rows_sm = (
        pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/rows.parquet"), columns=["qid", "ik14", "smiles"])
        .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        .unique(["qid", "ik14"])
    )
    for split, pq_name, out_name in (
        ("table", "np500_table_k64.parquet", "fwd5_lce_sg_right.parquet"),
        ("table_perm", "np500_table_perm_k64.parquet", "fwd5_lce_sg_perm.parquet"),
    ):
        sg_keys = pl.read_parquet(check_unsealed(V11_CACHE_DIR / "su3m_sg/swapguard" / pq_name)).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        sg_df = sg_keys.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        if sg_df["smiles"].null_count() > 0:
            raise RuntimeError(f"Missing SMILES on SwapGuard {split}: {sg_df['smiles'].null_count()}")
        sg_q = pl.read_parquet(
            check_unsealed(DATA / f"tmp/verifier_20261122/np500/{split}/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        sg_q2sp = {int(q): [int(s) for s in sp] for q, sp in sg_q.select("qid", "spectra").iter_rows()}
        stats[f"fwd5_lce_sg_{split}"] = _score_fwd5_lce_panel(
            f"sg_{split}", sg_df, sg_q2sp, np_store, out_dir / out_name, device, amp_dt, workers
        )

    # 4. W1 K=96 Forward-v5 Anchored Latent-CE (uses exact su7m_w1_k96 keys + w1.slots SMILES)
    w1_k96_keys = pl.read_parquet(check_unsealed(V11_CACHE_DIR / "su7m_w1_k96/cands_keys.parquet")).select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
    w1_sm = (
        w1_panel.slots.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles")
        .unique(["qid", "ik14"])
    )
    w1_df = w1_k96_keys.join(w1_sm, on=["qid", "ik14"], how="left", maintain_order="left")
    if w1_df["smiles"].null_count() > 0:
        raise RuntimeError(f"Missing SMILES on W1 K=96: {w1_df['smiles'].null_count()}")
    w1_q = pl.read_parquet(
        check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"),
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64))
    w1_store = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    w1_q2sp = {int(q): [int(s) for s in sp] for q, sp in w1_q.select("qid", "spectra").iter_rows()}
    del w1_panel
    gc.collect()
    stats["fwd5_lce_w1_k96"] = _score_fwd5_lce_panel(
        "w1_k96", w1_df, w1_q2sp, w1_store, out_dir / "fwd5_lce_w1_k96.parquet", device, amp_dt, workers
    )

    # 5. SpecUni v29-CleanScratch on SwapGuard (`table` + `table_perm`, exact same 24,787 rows as su3m_sg)
    sg_out = out_dir / "su1m_v29/swapguard"
    sg_out.mkdir(parents=True, exist_ok=True)
    if not ((sg_out / "per_model_table.npz").is_file() and (sg_out / "per_model_table_perm.npz").is_file()):
        if device.type == "cuda":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.use_deterministic_algorithms(False)
        arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
        sg_tel: dict = {}
        for split in ("table", "table_perm"):
            ts = time.monotonic()
            tdir = arch / split
            qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
            jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
            sub = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
            )
            pm_out: dict[str, dict[str, np.ndarray]] = {}
            _, su_norag, _, _, tel = score_v10_native_specuni(
                [check_unsealed(V29_CKPT)],
                tdir / "packed",
                tdir / "spectra",
                sub.select("qid", "ik14", "row", *(["formula"] if "formula" in sub.columns else [])),
                qdf,
                None,
                device,
                id_col="qid",
                chunk_k=32,
                batch_queries=2,
                s_max=12,
                use_tta=False,
                per_model_out=pm_out,
            )
            # Save per_model npz with canonical V29_NAME
            m_key = next(iter(pm_out.keys()))
            m_dict = pm_out[m_key]
            payload: dict[str, np.ndarray] = {"ckpt_names": np.asarray([V29_NAME], dtype=object)}
            for fld in ("rag", "norag", "fwd", "p_absent"):
                if fld in m_dict:
                    payload[f"m0__{fld}"] = np.asarray(m_dict[fld], dtype=np.float64)
            np.savez_compressed(sg_out / f"per_model_{split}.npz", **payload)
            df_sc = sub.select("qid", "ik14", "row", "is_true").with_columns(pl.Series("specuni_norag", su_norag))
            df_sc.write_parquet(sg_out / f"np500_{split}_k64.parquet")
            sg_tel[split] = {
                "wall_s": round(time.monotonic() - ts, 2),
                "rows": int(df_sc.height),
                "nan_norag": int(np.isnan(su_norag).sum()),
                "tel": tel,
            }
            print(f"[v29_sg {split}] {json.dumps(sg_tel[split])}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        stats["v29_swapguard"] = sg_tel
    else:
        stats["v29_swapguard"] = {"skipped": True}

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    (out_dir / "fwd5_lce_and_v29_sg_telemetry.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[fwd5_lce_and_v29_sg] ALL DONE in {stats['total_wall_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "cmd",
        choices=("prep_w1", "union_ann_w1", "pack_lib_w1", "v29_w1", "fwd5_lce_and_v29_sg"),
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(8, compile_cache.grant())))
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    args = ap.parse_args()

    with Scope() as scope:
        if args.cmd == "prep_w1":
            cmd_prep_w1(args.out_dir, args.workers)
        elif args.cmd == "union_ann_w1":
            cmd_union_ann_w1(args.out_dir)
        elif args.cmd == "pack_lib_w1":
            cmd_pack_lib_w1(args.out_dir, args.workers)
        elif args.cmd == "v29_w1":
            cmd_v29_w1(args.out_dir, c1_min_prob=args.c1_min_prob)
        elif args.cmd == "fwd5_lce_and_v29_sg":
            cmd_fwd5_lce_and_v29_sg(args.out_dir, args.workers)
        print(f"[{args.cmd}] usage={json.dumps(scope.report())}", flush=True)


if __name__ == "__main__":
    main()
