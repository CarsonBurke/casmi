"""Build V4-clean `SpecEmbed-ANN v3` Union RAG packs & score live `SpecUni 6m + TreeCross-v3` (`force_fp16=True`).

Strictly unsealed panels ONLY (ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`, `quarantine=True`):
  - `h1`:     `154q` (`14,784` rows, exact `V11_CACHE/su6m_h1` slate, `0%-CE` Orbitrap)
  - `np500`:  `500q` (`48,000` rows, exact `V11_CACHE/su6m_np500` slate, QTOF)
  - `w1_sub`: `385q` (`W1 EnvNP 250q` ∪ `W1 C1 175q`, exact `W1 K=96` slate matching `V11_CACHE/su7m_w1_k96`)
  - `sg_rag`: `500q` (`24,787` rows, `NP500` `table_perm` `K=64`, BOTH `SEv3` and `SEv2` permuted Union RAG donors)

Clean CPU/GPU separation (never hold GPU during CPU packing):
  1. `prep`      (CPU `cpujob`): pack slates + `fp_sidecar` + V4-clean Flash hits + W1 mapped C1.
  2. `union_ann` (GPU ~40s):     `build_union_rag_hits` (`SpecEmbed-ANN v3`, plus `SEv2` for `sg_perm`) + live `C1PeakFormer v3` on `h1`/`np500`.
  3. `pack_lib`  (CPU `cpujob`): build persistent `iso-rag-sidecar-v3` (`donor_width=25, quarantine=True`).
  4. `score`     (GPU `mlq` + `gpuscope --vram 6`, `force_fp16=True`): score `SpecUni 6m` (`SEV2_5M_V28_NAMES`) + `TreeCross-v3` + check `norag` parity vs `V11_CACHE`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs, build_live_c1_store  # noqa: E402
from casmi.v8_unify.serve_engines import (  # noqa: E402
    score_treecross_tta_live,
    upgrade_live_library_to_v3,
)
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    DEFAULT_SPECEMBED_V3_CKPT,
    DEFAULT_SPECEMBED_V3_INDEX,
    pack_v10_native_candidates,
    score_v10_native_specuni,
    select_v10_native_slate,
)
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
DEFAULT_WORK_DIR = DATA / "tmp/v13_sev3_fullstack_20261204"

# Exact 6 SpecUni models used by v13_hyb_ep1 (`SEV2_5M_V28_NAMES`)
SPECUNI_6M_CKPTS: tuple[tuple[str, Path], ...] = (
    ("v26_physics_sev2_pf3", MAIN_ROOT / "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v1_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt"),
    ("v25_freshtrunk_sev2_pf3", MAIN_ROOT / "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt"),
    ("v7_arch_sev2_pf3", MAIN_ROOT / "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v3_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt"),
    ("v28_scratch_v26_sev2_pf3", MAIN_ROOT / "runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt"),
)
TCV3_CKPT = MAIN_ROOT / "runs/treecross/v3_sev2_rag/ema_best.pt"


def _exclude_keys_for_panel(panel: str) -> set[str]:
    v4 = _load_v4_blocked_keys(DATA)
    if panel == "h1":
        ow = load_h1_panel(DATA, include_archived_plugins=False).owners
    elif panel in ("np500", "sg_perm_sev3", "sg_perm_sev2"):
        ow = load_np500_panel(DATA, include_archived_plugins=False).owners
    elif panel == "w1_sub":
        ow = load_w1_held_panel(DATA, include_archived_plugins=False).owners
    else:
        raise ValueError(f"Unknown panel: {panel}")
    return v4 | set(ow["truth_key"].drop_nulls().to_list())


def _prep_packed_dir(
    pdir: Path,
    slate: pl.DataFrame,
    q_sub: pl.DataFrame,
    spectra_dir: Path,
    query_store_dir: Path,
    workers: int,
    *,
    fp_src_dir: Path | None = None,
    use_existing_packed: Path | None = None,
) -> dict:
    t0 = time.monotonic()
    pdir.mkdir(parents=True, exist_ok=True)
    packed_dir = pdir / "packed"

    if use_existing_packed is not None:
        if packed_dir.is_symlink() or packed_dir.exists():
            packed_dir.unlink()
        packed_dir.symlink_to(check_unsealed(use_existing_packed).resolve())
        mat_slate = slate.with_columns(pl.col("qid").cast(pl.Int64), pl.col("row").cast(pl.Int64))
        pack_stats: dict = {"reused_packed": str(use_existing_packed)}
    else:
        sl_in = slate.drop("row") if "row" in slate.columns else slate
        mat_slate, pack_stats = pack_v10_native_candidates(sl_in, packed_dir, workers=workers)

    mat_slate.write_parquet(pdir / "mat_slate.parquet")
    q_sub.select("qid", "spectra").sort("qid").write_parquet(pdir / "queries.parquet")

    spec_dst = pdir / "spectra"
    if spec_dst.is_symlink() or spec_dst.exists():
        spec_dst.unlink()
    spec_dst.symlink_to(check_unsealed(spectra_dir).resolve())

    (pdir / "build.json").write_text(
        json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(query_store_dir).resolve())})
    )
    lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
    )
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(
        pdir / "table.parquet"
    )
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(pdir / "slate_keys.parquet")
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles").write_parquet(pdir / "proposals.parquet")

    fp_dir = pdir / "fp_sidecar"
    if fp_src_dir is not None:
        if fp_dir.is_symlink() or fp_dir.exists():
            fp_dir.unlink()
        fp_dir.symlink_to(check_unsealed(fp_src_dir).resolve())
    else:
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
    return {
        "rows": int(mat_slate.height),
        "queries": int(q_sub["qid"].n_unique()),
        "pack_stats": pack_stats,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def cmd_prep(work_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    packs_root = work_dir / "packs"
    packs_root.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}

    # 1. H1 (154q, 14,784 rows — exact V11_CACHE/su6m_h1 slate)
    if (packs_root / "h1/mat_slate.parquet").is_file() and (packs_root / "h1/fp_sidecar").exists():
        print("[prep 1/4] H1 already packed, skipping.", flush=True)
        meta["h1"] = {"skipped": True}
    else:
        print("[prep 1/4] H1 (154q)...", flush=True)
        h1_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet"))
        h1_qdf = (
            pl.read_parquet(
                check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
                columns=["qid", "spectra"],
            )
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(h1_slate["qid"].unique().implode()))
            .sort("qid")
        )
        meta["h1"] = _prep_packed_dir(
            packs_root / "h1",
            h1_slate,
            h1_qdf,
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/spectra",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            workers,
        )

    # 2. NP500 (500q, 48,000 rows — exact V11_CACHE/su6m_np500 slate)
    if (packs_root / "np500/mat_slate.parquet").is_file() and (packs_root / "np500/fp_sidecar").exists():
        print("[prep 2/4] NP500 already packed, skipping.", flush=True)
        meta["np500"] = {"skipped": True}
    else:
        print("[prep 2/4] NP500 (500q)...", flush=True)
        np_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet"))
        np_qdf = (
            pl.read_parquet(
                check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
                columns=["qid", "spectra"],
            )
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(np_slate["qid"].unique().implode()))
            .sort("qid")
        )
        meta["np500"] = _prep_packed_dir(
            packs_root / "np500",
            np_slate,
            np_qdf,
            DATA / "tmp/verifier_20261122/np500/table/spectra",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            workers,
        )

    # 3. W1 EnvNP (250q) ∪ W1 C1 (175q) = 385q exact W1 K=96 slate
    w1_pdir = packs_root / "w1_sub"
    if (w1_pdir / "c1_mapped.parquet").is_file() and (w1_pdir / "flash_hits.parquet").is_file():
        print("[prep 3/4] W1 EnvNP+C1 already packed, skipping.", flush=True)
        meta["w1_sub"] = {"skipped": True}
    else:
        print("[prep 3/4] W1 EnvNP + W1 C1 (385q, exact K=96)...", flush=True)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1_sub_qids = sorted(
            w1.owners.filter((pl.col("pool") == "np") | (pl.col("cls") == "C1"))["qid"].cast(pl.Int64).to_list()
        )
        w1_qdf = (
            pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(w1_sub_qids))
            .sort("qid")
        )
        w1_slate, _ = select_v10_native_slate(
            w1.slots.filter(pl.col("qid").cast(pl.Int64).is_in(w1_sub_qids)),
            k=96,
            k_member=64,
            k_edit=16,
            k_written=16,
            workers=workers,
            keep_s2=True,
        )
        w1_slate = _fill_missing_formulas_by_smiles(w1_slate).filter(
            pl.col("smiles").is_not_null()
            & (pl.col("smiles").str.len_chars() > 0)
            & pl.col("formula").is_not_null()
            & (pl.col("formula").str.len_chars() > 0)
        )
        ref_w1 = (
            pl.read_parquet(check_unsealed(V11_CACHE / "su7m_w1_k96/cands_keys.parquet"))
            .filter(pl.col("qid").cast(pl.Int64).is_in(w1_sub_qids))
        )
        if w1_slate.height != ref_w1.height:
            raise RuntimeError(f"W1 sub K=96 row mismatch: built={w1_slate.height} vs V11_CACHE={ref_w1.height}")

        meta["w1_sub"] = _prep_packed_dir(
            w1_pdir,
            w1_slate,
            w1_qdf,
            DATA / "tmp/iso_unified_20261124/w1-packed/spectra",
            DATA / "corpus/spectra_store",
            workers,
        )
        w1_excl = _exclude_keys_for_panel("w1_sub")
        excl_series = pl.Series(sorted(w1_excl), dtype=pl.String).implode()
        lib_store = SpectrumStore(check_unsealed(DATA / "library/spectra_store"))
        lib_struct = pl.read_parquet(check_unsealed(DATA / "library/structures.parquet"), columns=["mol_id", "key"])
        donors = (
            pl.read_parquet(check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/donors.parquet"))
            .rename({"bag_id": "qid"})
            .with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(w1_sub_qids))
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
        clean_flash.write_parquet(w1_pdir / "flash_hits.parquet")

        w1_mat = pl.read_parquet(w1_pdir / "mat_slate.parquet")
        c1_raw = pl.read_parquet(check_unsealed(DATA / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet"))
        key_col = "key" if "key" in c1_raw.columns else "ik14"
        c1_base = c1_raw.drop("row") if "row" in c1_raw.columns else c1_raw
        c1_mapped = c1_base.with_columns(pl.col("bag_id").cast(pl.Int64).alias("qid")).join(
            w1_mat.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String).alias(key_col),
                pl.col("row").cast(pl.Int64),
            ).unique(["qid", "row"]),
            on=["qid", key_col],
            how="inner",
        )
        c1_mapped.write_parquet(w1_pdir / "c1_mapped.parquet")
        meta["w1_sub"]["flash_hits"] = int(clean_flash.height)
        meta["w1_sub"]["flash_v4_leak_check"] = n_leak
        meta["w1_sub"]["c1_mapped_rows"] = int(c1_mapped.height)

    # 4. NP500 RAG-SwapGuard `table_perm` (`500q`, `24,787` rows `K=64` db candidates, reusing packed + fp_sidecar!)
    print("[prep 4/4] NP500 RAG-SwapGuard table_perm (500q K=64)...", flush=True)
    arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
    tdir_p = arch / "table_perm"
    qp = pl.read_parquet(tdir_p / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    tdf_p = pl.read_parquet(tdir_p / "table.parquet").filter(pl.col("pool") == "db").with_columns(pl.col("qid").cast(pl.Int64))
    prop_p = pl.read_parquet(tdir_p / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    sc_col = "score" if "score" in prop_p.columns else [c for c in prop_p.columns if c not in ("qid", "ik14", "row", "key")][0]
    jcols = [c for c in ("qid", "row", "ik14") if c in tdf_p.columns and c in prop_p.columns]
    sg_sub_raw = (
        tdf_p.join(prop_p.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
        .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
        .filter(pl.col("_prk") <= 64)
        .drop("_prop", "_prk")
    )
    sg_ik14s = sg_sub_raw["ik14"].cast(pl.String).unique().implode()
    db_smi = (
        pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
        .select(pl.col("ik14").cast(pl.String), pl.col("smiles").cast(pl.String))
        .filter(pl.col("ik14").is_in(sg_ik14s))
        .unique("ik14", keep="first")
        .collect()
    )
    sg_sub = sg_sub_raw.join(db_smi, on="ik14", how="left")
    if int(sg_sub["smiles"].is_null().sum()) > 0:
        raise RuntimeError(f"Missing smiles in sg_sub: {int(sg_sub['smiles'].is_null().sum())}")
    # Build permuted Flash hits mapped by exact spectrum permutation (table -> table_perm)
    qr = pl.read_parquet(arch / "table/queries.parquet").with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    sp_to_src_qid = {tuple(s): int(q) for q, s in qr.select("qid", "spectra").iter_rows()}
    perm_map = pl.DataFrame(
        {
            "src_qid": [sp_to_src_qid[tuple(s)] for s in qp["spectra"].to_list()],
            "perm_qid": qp["qid"].to_list(),
        },
        schema={"src_qid": pl.Int64, "perm_qid": pl.Int64},
    )
    np_v4_flash = pl.read_parquet(check_unsealed(V11_CACHE / "np500_v4_clean_hits.parquet"))
    perm_flash = (
        np_v4_flash.rename({"qid": "src_qid"})
        .join(perm_map, on="src_qid", how="inner")
        .select(pl.col("perm_qid").alias("qid"), "mol_id", "lib_row", "sim")
    )

    for sg_tag in ("sg_perm_sev3", "sg_perm_sev2"):
        sg_pdir = packs_root / sg_tag
        meta[sg_tag] = _prep_packed_dir(
            sg_pdir,
            sg_sub,
            qp,
            tdir_p / "spectra",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            workers,
            fp_src_dir=DATA / "tmp/gemini_20261125/fp_sidecars/np500",
            use_existing_packed=tdir_p / "packed",
        )
        perm_flash.write_parquet(sg_pdir / "flash_hits.parquet")

    meta["total_wall_s"] = round(time.monotonic() - t0, 2)
    (packs_root / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep] ALL DONE in {meta['total_wall_s']}s", flush=True)


def cmd_union_ann(work_dir: Path, c1_min_prob: float = 0.80) -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packs_root = work_dir / "packs"
    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    se3_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V3_CKPT)
    se3_idx = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V3_INDEX)
    se2_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
    se2_idx = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX)
    c1_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_C1_CKPT)

    specs = [
        (
            "h1",
            se3_ckpt,
            se3_idx,
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/corpus",
            True,
        ),
        (
            "np500",
            se3_ckpt,
            se3_idx,
            DATA / "bench/np-series/input-v1/input/spectra_store",
            V11_CACHE / "np500_v4_clean_hits.parquet",
            DATA / "library",
            True,
        ),
        (
            "w1_sub",
            se3_ckpt,
            se3_idx,
            DATA / "corpus/spectra_store",
            packs_root / "w1_sub/flash_hits.parquet",
            DATA / "library",
            False,
        ),
        (
            "sg_perm_sev3",
            se3_ckpt,
            se3_idx,
            DATA / "bench/np-series/input-v1/input/spectra_store",
            packs_root / "sg_perm_sev3/flash_hits.parquet",
            DATA / "library",
            False,
        ),
        (
            "sg_perm_sev2",
            se2_ckpt,
            se2_idx,
            DATA / "bench/np-series/input-v1/input/spectra_store",
            packs_root / "sg_perm_sev2/flash_hits.parquet",
            DATA / "library",
            False,
        ),
    ]

    r_store = SpectrumStore(ref_root / "spectra_store")
    r_struct = pl.read_parquet(ref_root / "structures.parquet")
    out_tel: dict[str, dict] = {}

    for pname, ckpt, idx_dir, q_store_dir, flash_p, flash_ref, build_c1 in specs:
        pdir = packs_root / pname
        q_sub = pl.read_parquet(pdir / "queries.parquet")
        q_store = SpectrumStore(check_unsealed(q_store_dir))
        excl = _exclude_keys_for_panel(pname)

        h_hits, u_tel = build_union_rag_hits(
            q_sub.select("qid", "spectra"),
            q_store,
            ckpt,
            idx_dir,
            ref_root,
            pdir / "union_hits.parquet",
            device,
            flash_hits=check_unsealed(flash_p),
            flash_reference_root=check_unsealed(flash_ref),
            exclude_keys=excl,
            se_top=32,
            fl_top=16,
            out_top=32,
            use_fp16=True,
        )
        if int(u_tel.get("v4_leak_check", 0)) != 0:
            raise RuntimeError(f"V4 leak check failed on {pname}: {u_tel}")
        receipt.write(
            pdir / "hybrid_manifest.json",
            hybrid_binding(check_unsealed(q_store_dir), ref_root / "spectra_store", h_hits, pdir / "queries.parquet"),
        )
        ptel: dict = {"union_rag": u_tel}

        if build_c1:
            mat_slate = pl.read_parquet(pdir / "mat_slate.parquet")
            shared_pairs, shared_pair_stats = build_live_c1_pairs(
                mat_slate,
                q_sub.select("qid", "spectra"),
                q_store,
                r_store,
                r_struct,
                quarantine=True,
                exclude_same_lib=True,
                exclude_keys=excl,
                allow_cross_polarity=True,
            )
            c1_buf: list[pl.DataFrame] = []
            _, c1_tel = build_live_c1_store(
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
                exclude_keys=excl,
                id_col="qid",
                min_prob=c1_min_prob,
                precomputed_pairs=shared_pairs,
                precomputed_pair_stats=shared_pair_stats,
                c1_mapped_out=c1_buf,
            )
            if c1_buf and not c1_buf[0].is_empty():
                c1_buf[0].write_parquet(pdir / "c1_mapped.parquet")
            else:
                pl.DataFrame(schema={"qid": pl.Int64, "row": pl.Int64, "c1_prob": pl.Float64}).write_parquet(
                    pdir / "c1_mapped.parquet"
                )
            ptel["c1_live"] = c1_tel
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_tel[pname] = ptel
        print(f"[union_ann {pname}] {json.dumps(ptel)}", flush=True)

    out_tel["total_wall_s"] = round(time.monotonic() - t0, 2)
    (packs_root / "union_ann_meta.json").write_text(json.dumps(out_tel, indent=2) + "\n")
    print(f"[union_ann] ALL DONE in {out_tel['total_wall_s']}s", flush=True)


def cmd_pack_lib(work_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    packs_root = work_dir / "packs"
    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    store_by_panel = {
        "h1": DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        "np500": DATA / "bench/np-series/input-v1/input/spectra_store",
        "w1_sub": DATA / "corpus/spectra_store",
        "sg_perm_sev3": DATA / "bench/np-series/input-v1/input/spectra_store",
        "sg_perm_sev2": DATA / "bench/np-series/input-v1/input/spectra_store",
    }
    out_meta: dict[str, dict] = {}
    for pname, q_store_dir in store_by_panel.items():
        tp = time.monotonic()
        pdir = packs_root / pname
        lib_opts, lib_rep = build_live_library(
            pdir,
            pdir / "slate_keys.parquet",
            pl.read_parquet(pdir / "proposals.parquet"),
            check_unsealed(q_store_dir),
            ref_root,
            pdir / "union_hits.parquet",
            pdir / "queries.parquet",
            pdir / "live_library",
            workers,
            hybrid_manifest=pdir / "hybrid_manifest.json",
            donor_width=25,
            quarantine=True,
        )
        upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
        pmeta = {
            "wall_s": round(time.monotonic() - tp, 2),
            "library_sidecar": str(lib_opts["library_sidecar"]),
            "library_inputs": str(lib_opts["library_inputs"]),
            "lib_rep": lib_rep,
        }
        (pdir / "pack_lib_meta.json").write_text(json.dumps(pmeta, indent=2) + "\n")
        out_meta[pname] = pmeta
        print(f"[pack_lib {pname}] wall={pmeta['wall_s']}s vetoed={lib_rep.get('vetoed_rows', 0)}", flush=True)

    out_meta["total_wall_s"] = round(time.monotonic() - t0, 2)
    (packs_root / "pack_lib_meta_all.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    print(f"[pack_lib] ALL DONE in {out_meta['total_wall_s']}s", flush=True)


def _open_panel_lib(pdir: Path) -> LibrarySidecar:
    meta = json.loads((pdir / "pack_lib_meta.json").read_text())
    return LibrarySidecar.open(
        Path(meta["library_sidecar"]),
        Path(meta["library_inputs"]),
        pdir / "spectra",
        pdir / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )


def _open_panel_c1(pdir: Path, min_prob: float = 0.80) -> C1CandidateStore | None:
    p = pdir / "c1_mapped.parquet"
    if not p.is_file():
        return None
    df = pl.read_parquet(p)
    if df.is_empty():
        return None
    return C1CandidateStore.from_dataframe(df, id_col="qid", min_prob=min_prob)


def _score_one_panel(
    pname: str,
    pdir: Path,
    out_dir: Path,
    adducts_p: Path,
    device: torch.device,
    *,
    c1_min_prob: float = 0.80,
) -> dict:
    t_panel = time.monotonic()
    mat_slate = pl.read_parquet(pdir / "mat_slate.parquet")
    q_sub = pl.read_parquet(pdir / "queries.parquet")
    lib_sc = _open_panel_lib(pdir)
    c1_store = _open_panel_c1(pdir, min_prob=c1_min_prob)
    res: dict = {"panel": pname, "rows": int(mat_slate.height), "queries": int(q_sub.height)}

    # 1. SpecUni 6m (production T4-safe `score_v10_native_specuni`: max_frags_per_unit=120k, shared_chunk_multi_model=True, force_fp16=True)
    su_dir = out_dir / f"su6m_{pname}"
    su_npz_p = su_dir / "per_model.npz"
    if not su_npz_p.is_file():
        t_su = time.monotonic()
        if device.type == "cuda":
            import casmi.device as precision

            configure_fp16()
            precision.amp_dtype = lambda _device=None: torch.float16
            precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.use_deterministic_algorithms(False)
            torch.cuda.reset_peak_memory_stats(device)

        cdf = mat_slate.select("qid", "ik14", "row", "formula")
        ckpt_paths = [check_unsealed(p) for _, p in SPECUNI_6M_CKPTS]
        pm_out: dict[str, dict[str, np.ndarray]] = {}
        _, _, _, _, su_rep = score_v10_native_specuni(
            ckpt_paths,
            pdir / "packed",
            pdir / "spectra",
            cdf,
            q_sub.select("qid", "spectra"),
            lib_sc,
            device,
            c1_store=c1_store,
            id_col="qid",
            chunk_k=32,
            batch_queries=2,
            s_max=12,
            use_tta=False,
            max_frags_per_unit=120_000,
            per_model_out=pm_out,
            shared_chunk_multi_model=True,
        )
        su_dir.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, np.ndarray] = {}
        ckpt_names: list[str] = []
        total_nans = 0
        for idx, (name, ckpt_p) in enumerate(SPECUNI_6M_CKPTS):
            ckpt_names.append(name)
            d_m = pm_out[str(check_unsealed(ckpt_p))]
            for fld in ("rag", "norag", "fwd", "p_absent"):
                arr = np.asarray(d_m[fld], dtype=np.float64)
                total_nans += int((~np.isfinite(arr)).sum())
                npz_payload[f"m{idx}__{fld}"] = arr
        if total_nans > 0:
            raise RuntimeError(f"Non-finite SpecUni 6m outputs on {pname}: total_nans={total_nans}")
        npz_payload["ckpt_names"] = np.asarray(ckpt_names, dtype=object)
        np.savez_compressed(su_npz_p, **npz_payload)
        key_cols = [c for c in ("qid", "ik14", "row", "member", "written", "formula") if c in mat_slate.columns]
        mat_slate.select(key_cols).write_parquet(su_dir / "cands_keys.parquet")
        peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        peak_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        su_tel = {
            "wall_s": round(time.monotonic() - t_su, 2),
            "peak_vram_alloc_gib": peak_alloc,
            "peak_vram_reserved_gib": peak_res,
            "serve_peak_vram_gib": su_rep.get("peak_vram_gib"),
            "nan_count": total_nans,
            "models": su_rep.get("models", []),
        }
        (su_dir / "summary.json").write_text(json.dumps(su_tel, indent=2) + "\n")
        res["specuni_6m"] = su_tel
        print(f"[SpecUni 6m {pname}] wall={su_tel['wall_s']}s alloc={peak_alloc}GiB res={peak_res}GiB nans={total_nans}", flush=True)
    else:
        res["specuni_6m"] = {"skipped": True, **json.loads((su_dir / "summary.json").read_text())}

    # 2. TreeCross-v3 (live FP16, tta_enabled=False, same lib_sc + c1_store)
    tc_p = out_dir / f"tcv3_{pname}.parquet"
    if not tc_p.is_file():
        t_tc = time.monotonic()
        tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
            check_unsealed(TCV3_CKPT),
            pdir / "packed",
            pdir / "spectra",
            pdir / "fp_sidecar",
            check_unsealed(adducts_p),
            mat_slate.select("qid", "row", "formula"),
            q_sub.select("qid", "spectra"),
            lib_sc,
            device,
            tta_enabled=False,
            c1_store=c1_store,
        )
        nan_nr = int((~np.isfinite(tc_nr)).sum())
        nan_rg = int((~np.isfinite(tc_rg)).sum())
        if nan_nr or nan_rg:
            raise RuntimeError(f"Non-finite TreeCross-v3 scores on {pname}: norag={nan_nr} rag={nan_rg}")
        mat_slate.select("qid", "ik14").with_columns(
            pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
            pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
            pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
        ).write_parquet(tc_p)
        res["tcv3"] = {"wall_s": round(time.monotonic() - t_tc, 2), "nan_norag": nan_nr, "nan_rag": nan_rg, "rep": rep}
        print(f"[TreeCross-v3 {pname}] wall={res['tcv3']['wall_s']}s vram={rep['peak_vram_gib']}GiB nans={nan_nr}/{nan_rg}", flush=True)
    else:
        res["tcv3"] = {"skipped": True, "path": str(tc_p)}

    del lib_sc, c1_store
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    res["panel_wall_s"] = round(time.monotonic() - t_panel, 2)
    return res


def cmd_score(work_dir: Path, panels: list[str], c1_min_prob: float = 0.80) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packs_root = work_dir / "packs"
    out_dir = work_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    adducts_map = {
        "h1": DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store/adducts.txt",
        "np500": DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt",
        "w1_sub": DATA / "corpus/spectra_store/adducts.txt",
        "sg_perm_sev3": DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt",
        "sg_perm_sev2": DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt",
    }
    expand: list[str] = []
    for p in panels:
        if p == "sg_rag":
            expand.extend(["sg_perm_sev3", "sg_perm_sev2"])
        else:
            expand.append(p)

    stats: dict[str, object] = {"panels": {}, "device": str(device), "c1_min_prob": float(c1_min_prob)}
    for pname in expand:
        pdir = packs_root / pname
        stats["panels"][pname] = _score_one_panel(
            pname, pdir, out_dir, adducts_map[pname], device, c1_min_prob=c1_min_prob
        )

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    tag = "_".join(panels)
    tel_p = out_dir / f"score_telemetry_{tag}.json"
    tel_p.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[score {tag}] ALL DONE in {stats['total_wall_s']}s -> {tel_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prep", "union_ann", "pack_lib", "score"))
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(8, compile_cache.grant())))
    ap.add_argument("--panels", type=str, default="h1,w1_sub")
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    args = ap.parse_args()

    with Scope() as scope:
        if args.cmd == "prep":
            cmd_prep(args.work_dir, args.workers)
        elif args.cmd == "union_ann":
            cmd_union_ann(args.work_dir, c1_min_prob=args.c1_min_prob)
        elif args.cmd == "pack_lib":
            cmd_pack_lib(args.work_dir, args.workers)
        elif args.cmd == "score":
            plist = [x.strip() for x in args.panels.split(",") if x.strip()]
            cmd_score(args.work_dir, plist, c1_min_prob=args.c1_min_prob)
        print(f"[{args.cmd}] usage={json.dumps(scope.report())}", flush=True)


if __name__ == "__main__":
    main()
