"""Prepare and score apples-to-apples `h1_sev2` (`v4_blocked | h1_truth`) and `NP500` RAG-SwapGuard (`sg_perm_{sev3,sev2}`).

ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`, `quarantine=True`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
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
from casmi.v8_unify.replay import load_h1_panel  # noqa: E402
from casmi.v8_unify.serve_engines import score_treecross_tta_live, upgrade_live_library_to_v3  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    pack_v10_native_candidates,
    score_v10_native_specuni,
)
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
DEFAULT_WORK_DIR = DATA / "tmp/v13_sev3_fullstack_20261204"

SPECUNI_6M_CKPTS: tuple[tuple[str, Path], ...] = (
    ("v26_physics_sev2_pf3", MAIN_ROOT / "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v1_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt"),
    ("v25_freshtrunk_sev2_pf3", MAIN_ROOT / "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt"),
    ("v7_arch_sev2_pf3", MAIN_ROOT / "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt"),
    ("data10x_v3_sev2_pf3", MAIN_ROOT / "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt"),
    ("v28_scratch_v26_sev2_pf3", MAIN_ROOT / "runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt"),
)
TCV3_CKPT = MAIN_ROOT / "runs/treecross/v3_sev2_rag/ema_best.pt"


def _symlink_replace(dst: Path, src: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    dst.symlink_to(src.resolve())


def cmd_prep(work_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    packs = work_dir / "packs"

    # 1. h1_sev2: reuse exact h1 packed slate, spectra, fp_sidecar, queries, c1_mapped!
    h1_src = packs / "h1"
    h1_v2 = packs / "h1_sev2"
    h1_v2.mkdir(parents=True, exist_ok=True)
    for fn in ("packed", "spectra", "fp_sidecar", "mat_slate.parquet", "queries.parquet", "table.parquet", "slate_keys.parquet", "proposals.parquet", "c1_mapped.parquet", "build.json"):
        _symlink_replace(h1_v2 / fn, h1_src / fn)

    # 2. Fresh-pack sg_perm K=64 (24,787 rows) ONCE into sg_perm_base so kpack_rows_id matches pack_live_library!
    arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
    tdir_p = arch / "table_perm"
    qp = pl.read_parquet(tdir_p / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    tdf_p = pl.read_parquet(tdir_p / "table.parquet").filter(pl.col("pool") == "db").with_columns(pl.col("qid").cast(pl.Int64))
    prop_p = pl.read_parquet(tdir_p / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    sc_col = "score" if "score" in prop_p.columns else [c for c in prop_p.columns if c not in ("qid", "ik14", "row", "key")][0]
    jcols = [c for c in ("qid", "row", "ik14") if c in tdf_p.columns and c in prop_p.columns]
    sg_raw = (
        tdf_p.join(prop_p.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
        .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
        .filter(pl.col("_prk") <= 64)
        .drop("_prop", "_prk", "row")
    )
    sg_ik14s = sg_raw["ik14"].cast(pl.String).unique().implode()
    db_smi = (
        pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
        .select(pl.col("ik14").cast(pl.String), pl.col("smiles").cast(pl.String))
        .filter(pl.col("ik14").is_in(sg_ik14s))
        .unique("ik14", keep="first")
        .collect()
    )
    sg_sub = sg_raw.join(db_smi, on="ik14", how="left")
    if int(sg_sub["smiles"].is_null().sum()) > 0:
        raise RuntimeError(f"Missing smiles in sg_sub: {int(sg_sub['smiles'].is_null().sum())}")

    sg_base = packs / "sg_perm_base"
    shutil.rmtree(sg_base, ignore_errors=True)
    sg_base.mkdir(parents=True, exist_ok=True)
    packed_dir = sg_base / "packed"
    mat_slate, _ = pack_v10_native_candidates(sg_sub, packed_dir, workers=workers)
    mat_slate.write_parquet(sg_base / "mat_slate.parquet")
    qp.select("qid", "spectra").write_parquet(sg_base / "queries.parquet")
    _symlink_replace(sg_base / "spectra", tdir_p / "spectra")
    (sg_base / "build.json").write_text(
        json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store").resolve())})
    )
    lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
    )
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(sg_base / "table.parquet")
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(sg_base / "slate_keys.parquet")
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles").write_parquet(sg_base / "proposals.parquet")

    n_packed = int(json.loads((packed_dir / "packed.json").read_text())["molecules"])
    uniq_mol = mat_slate.select("row", "smiles").unique("row").sort("row")
    build_fp_sidecar(
        sg_base / "fp_sidecar",
        n_packed,
        uniq_mol["row"].to_numpy(),
        uniq_mol["smiles"].to_list(),
        compute_missing=True,
        workers=workers,
        packed_header=packed_dir / "packed.json",
    )

    # Link freshly-packed base into sg_perm_sev3 & sg_perm_sev2 (preserving existing union_hits.parquet + hybrid_manifest.json!)
    for tag in ("sg_perm_sev3", "sg_perm_sev2"):
        pdir = packs / tag
        pdir.mkdir(parents=True, exist_ok=True)
        for fn in ("packed", "spectra", "fp_sidecar", "mat_slate.parquet", "queries.parquet", "table.parquet", "slate_keys.parquet", "proposals.parquet", "build.json"):
            _symlink_replace(pdir / fn, sg_base / fn)

    print(f"[prep_extra] Done in {time.monotonic() - t0:.2f}s (sg rows={mat_slate.height})", flush=True)


def cmd_build_h1v2_and_pack_libs(work_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    packs = work_dir / "packs"
    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    device = torch.device("cpu")  # 154q SEv2 encode on CPU takes ~3s -> zero GPU wait!

    # 1. Build h1_sev2 union_hits.parquet under EXACT same exclude_keys = v4_blocked | h1_truth
    h1_v2 = packs / "h1_sev2"
    v4 = _load_v4_blocked_keys(DATA)
    h1_own = load_h1_panel(DATA, include_archived_plugins=False).owners
    excl_h1 = v4 | set(h1_own["truth_key"].drop_nulls().to_list())
    q_sub = pl.read_parquet(h1_v2 / "queries.parquet")
    q_store_dir = check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
    q_store = SpectrumStore(q_store_dir)
    h_hits, u_tel = build_union_rag_hits(
        q_sub.select("qid", "spectra"),
        q_store,
        check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT),
        check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX),
        ref_root,
        h1_v2 / "union_hits.parquet",
        device,
        flash_hits=check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet"),
        flash_reference_root=check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/corpus"),
        exclude_keys=excl_h1,
        se_top=32,
        fl_top=16,
        out_top=32,
        use_fp16=False,
    )
    if int(u_tel.get("v4_leak_check", 0)) != 0:
        raise RuntimeError(f"h1_sev2 V4 leak: {u_tel}")
    receipt.write(
        h1_v2 / "hybrid_manifest.json",
        hybrid_binding(q_store_dir, ref_root / "spectra_store", h_hits, h1_v2 / "queries.parquet"),
    )
    print(f"[h1_sev2 union_rag] {json.dumps(u_tel)}", flush=True)

    # 2. Pack iso-rag-sidecar-v3 for h1_sev2, sg_perm_sev3, sg_perm_sev2
    store_map = {
        "h1_sev2": q_store_dir,
        "sg_perm_sev3": check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"),
        "sg_perm_sev2": check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"),
    }
    for pname, st_dir in store_map.items():
        pdir = packs / pname
        if (pdir / "pack_lib_meta.json").is_file() and (pdir / "live_library").is_dir():
            print(f"[pack_lib {pname}] already packed, skipping.", flush=True)
            continue
        tp = time.monotonic()
        # Ensure identical measured spectrum bags in table_perm share identical physical donor slots
        if pname.startswith("sg_perm_"):
            q_df = pl.read_parquet(pdir / "queries.parquet").sort("qid")
            hits_df = pl.read_parquet(pdir / "union_hits.parquet")
            first_q_by_sp: dict[tuple[int, ...], int] = {}
            canon_rows: list[tuple[int, int]] = []
            for q_v, sp_v in q_df.select("qid", "spectra").iter_rows():
                key_sp = tuple(int(x) for x in sp_v)
                rep_q = first_q_by_sp.setdefault(key_sp, int(q_v))
                canon_rows.append((int(q_v), rep_q))
            cmap = pl.DataFrame(canon_rows, schema={"qid": pl.Int64, "rep_qid": pl.Int64}, orient="row")
            hits_canon = (
                cmap.join(hits_df.rename({"qid": "rep_qid"}), on="rep_qid", how="inner")
                .select("qid", "mol_id", "lib_row", "sim")
            )
            hits_canon.write_parquet(pdir / "union_hits.parquet")
            receipt.write(
                pdir / "hybrid_manifest.json",
                hybrid_binding(st_dir, ref_root / "spectra_store", pdir / "union_hits.parquet", pdir / "queries.parquet"),
            )
        shutil.rmtree(pdir / "live_library", ignore_errors=True)
        lib_opts, lib_rep = build_live_library(
            pdir,
            pdir / "slate_keys.parquet",
            pl.read_parquet(pdir / "proposals.parquet"),
            st_dir,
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
        print(f"[pack_lib {pname}] wall={pmeta['wall_s']}s vetoed={lib_rep.get('vetoed_rows', 0)}", flush=True)

    print(f"[build_h1v2_and_pack_libs] ALL DONE in {time.monotonic() - t0:.2f}s", flush=True)


def cmd_score(work_dir: Path, c1_min_prob: float = 0.80) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packs = work_dir / "packs"
    out_dir = work_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    adducts_map = {
        "h1_sev2": DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store/adducts.txt",
        "sg_perm_sev3": DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt",
        "sg_perm_sev2": DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt",
    }
    stats: dict[str, object] = {"panels": {}, "device": str(device)}
    for pname in ("h1_sev2", "sg_perm_sev3", "sg_perm_sev2"):
        pdir = packs / pname
        tp = time.monotonic()
        mat_slate = pl.read_parquet(pdir / "mat_slate.parquet")
        q_sub = pl.read_parquet(pdir / "queries.parquet")
        meta = json.loads((pdir / "pack_lib_meta.json").read_text())
        lib_sc = LibrarySidecar.open(
            Path(meta["library_sidecar"]),
            Path(meta["library_inputs"]),
            pdir / "spectra",
            pdir / "packed",
            donor_readout=True,
            flash_analog=True,
            topology=False,
        )
        c1_p = pdir / "c1_mapped.parquet"
        c1_store = None
        if c1_p.is_file():
            cdf_c1 = pl.read_parquet(c1_p)
            if not cdf_c1.is_empty():
                c1_store = C1CandidateStore.from_dataframe(cdf_c1, id_col="qid", min_prob=c1_min_prob)

        pres: dict = {"rows": int(mat_slate.height), "queries": int(q_sub.height)}

        # SpecUni 6m (production T4-safe `score_v10_native_specuni`: max_frags_per_unit=120k, shared_chunk_multi_model=True)
        su_dir = out_dir / f"su6m_{pname}"
        if not (su_dir / "per_model.npz").is_file():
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
                raise RuntimeError(f"Non-finite SpecUni 6m outputs on {pname}: {total_nans}")
            npz_payload["ckpt_names"] = np.asarray(ckpt_names, dtype=object)
            np.savez_compressed(su_dir / "per_model.npz", **npz_payload)
            key_cols = [c for c in ("qid", "ik14", "row", "formula") if c in mat_slate.columns]
            mat_slate.select(key_cols).write_parquet(su_dir / "cands_keys.parquet")
            peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
            peak_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
            su_tel = {
                "wall_s": round(time.monotonic() - t_su, 2),
                "peak_vram_alloc_gib": peak_alloc,
                "peak_vram_reserved_gib": peak_res,
                "serve_peak_vram_gib": su_rep.get("peak_vram_gib"),
                "nan_count": total_nans,
            }
            (su_dir / "summary.json").write_text(json.dumps(su_tel, indent=2) + "\n")
            pres["specuni_6m"] = su_tel
            print(f"[SpecUni 6m {pname}] wall={su_tel['wall_s']}s alloc={peak_alloc}GiB res={peak_res}GiB", flush=True)

        # TreeCross-v3
        tc_p = out_dir / f"tcv3_{pname}.parquet"
        if not tc_p.is_file():
            t_tc = time.monotonic()
            tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
                check_unsealed(TCV3_CKPT), pdir / "packed", pdir / "spectra", pdir / "fp_sidecar",
                check_unsealed(adducts_map[pname]), mat_slate.select("qid", "row", "formula"),
                q_sub.select("qid", "spectra"), lib_sc, device, tta_enabled=False, c1_store=c1_store,
            )
            nan_nr = int((~np.isfinite(tc_nr)).sum())
            nan_rg = int((~np.isfinite(tc_rg)).sum())
            if nan_nr or nan_rg:
                raise RuntimeError(f"Non-finite TC-v3 on {pname}: {nan_nr}/{nan_rg}")
            mat_slate.select("qid", "ik14").with_columns(
                pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
                pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
                pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
            ).write_parquet(tc_p)
            pres["tcv3"] = {"wall_s": round(time.monotonic() - t_tc, 2), "rep": rep}
            print(f"[TreeCross-v3 {pname}] wall={pres['tcv3']['wall_s']}s vram={rep['peak_vram_gib']}GiB", flush=True)

        del lib_sc, c1_store
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        pres["panel_wall_s"] = round(time.monotonic() - tp, 2)
        stats["panels"][pname] = pres

    stats["total_wall_s"] = round(time.monotonic() - t0, 2)
    (out_dir / "score_telemetry_h1v2_sgrag.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[score_extra] ALL DONE in {stats['total_wall_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prep", "build_libs", "score"))
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(8, compile_cache.grant())))
    args = ap.parse_args()
    with Scope() as scope:
        if args.cmd == "prep":
            cmd_prep(args.work_dir, args.workers)
        elif args.cmd == "build_libs":
            cmd_build_h1v2_and_pack_libs(args.work_dir, args.workers)
        elif args.cmd == "score":
            cmd_score(args.work_dir)
        print(f"[{args.cmd}] usage={json.dumps(scope.report())}", flush=True)


if __name__ == "__main__":
    main()
