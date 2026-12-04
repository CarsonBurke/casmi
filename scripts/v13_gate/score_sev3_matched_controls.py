"""Score matched-binary T4-safe controls for `NP500` (`SEv3` under production `score_v10_native_specuni`) and `W1 EnvNP+C1` (`w1_sub_sev2`).

Eliminates the `FastBagPacker` heavy-bag `edge_overflow` / chunking confound between un-split `score_specuni_panel_multi`
and production T4-safe `score_v10_native_specuni(..., batch_queries=2, max_frags_per_unit=120_000)`:
  - `np500` (`SEv3`, 500q, 48,000 rows): re-scores `SpecUni 6m` with production `score_v10_native_specuni`
    matching `V11_CACHE/su6m_np500` (`batch_queries=2, max_frags_per_unit=120_000`, `<= 3.3 GiB` VRAM).
  - `w1_sub_sev2` (`SEv2`, 385q, 36,960 rows): builds exact matched `SEv2` `live_library` reusing `packs/w1_sub`
    (`v4_blocked | w1_truth`, `v4_leak_check == 0`, `quarantine=True`) and scores `SpecUni 6m` + `TreeCross-v3`
    with the identical binary as `w1_sub` (`SEv3`).

ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`.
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
from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_engines import score_treecross_tta_live, upgrade_live_library_to_v3  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    score_v10_native_specuni,
)
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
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


def _prep_w1_sub_sev2(work_dir: Path, device: torch.device, workers: int) -> dict:
    t0 = time.monotonic()
    packs = work_dir / "packs"
    src = packs / "w1_sub"
    dst = packs / "w1_sub_sev2"
    dst.mkdir(parents=True, exist_ok=True)
    for fn in (
        "packed",
        "spectra",
        "fp_sidecar",
        "mat_slate.parquet",
        "queries.parquet",
        "table.parquet",
        "slate_keys.parquet",
        "proposals.parquet",
        "c1_mapped.parquet",
        "flash_hits.parquet",
        "build.json",
    ):
        _symlink_replace(dst / fn, src / fn)

    ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
    q_store_dir = check_unsealed(DATA / "corpus/spectra_store")
    v4 = _load_v4_blocked_keys(DATA)
    w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
    excl = v4 | set(w1_panel.owners["truth_key"].drop_nulls().to_list())
    del w1_panel
    gc.collect()

    q_store = SpectrumStore(q_store_dir)
    q_df = pl.read_parquet(dst / "queries.parquet")

    h_hits, ann_meta = build_union_rag_hits(
        q_df.select("qid", "spectra"),
        q_store,
        check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT),
        check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX),
        ref_root,
        dst / "union_hits.parquet",
        device,
        flash_hits=dst / "flash_hits.parquet",
        flash_reference_root=check_unsealed(DATA / "library"),
        exclude_keys=excl,
        se_top=32,
        fl_top=16,
        out_top=32,
        use_fp16=(device.type == "cuda"),
    )
    del q_store, q_df, excl, v4
    gc.collect()
    if int(ann_meta.get("v4_leak_check", -1)) != 0:
        raise RuntimeError(f"v4_leak_check != 0 on w1_sub_sev2: {ann_meta}")

    receipt.write(
        dst / "hybrid_manifest.json",
        hybrid_binding(q_store_dir, ref_root / "spectra_store", h_hits, dst / "queries.parquet"),
    )
    shutil.rmtree(dst / "live_library", ignore_errors=True)
    lib_opts, lib_rep = build_live_library(
        dst,
        dst / "slate_keys.parquet",
        pl.read_parquet(dst / "proposals.parquet"),
        q_store_dir,
        ref_root,
        dst / "union_hits.parquet",
        dst / "queries.parquet",
        dst / "live_library",
        workers,
        hybrid_manifest=dst / "hybrid_manifest.json",
        donor_width=25,
        quarantine=True,
    )
    upgrade_live_library_to_v3(lib_opts["library_sidecar"], lib_opts["library_inputs"], workers)
    pmeta = {
        "wall_s": round(time.monotonic() - t0, 2),
        "library_sidecar": str(lib_opts["library_sidecar"]),
        "library_inputs": str(lib_opts["library_inputs"]),
        "lib_rep": lib_rep,
        "ann_meta": ann_meta,
    }
    (dst / "pack_lib_meta.json").write_text(json.dumps(pmeta, indent=2) + "\n")
    return pmeta


def _score_specuni_panel_t4(
    pdir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    c1_min_prob: float = 0.8,
) -> dict:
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

    if device.type == "cuda":
        import casmi.device as precision

        configure_fp16()
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.monotonic()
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
    wall_s = time.monotonic() - t0
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0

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
        raise RuntimeError(f"Non-finite SpecUni 6m outputs on {out_dir.name}: {total_nans}")
    npz_payload["ckpt_names"] = np.asarray(ckpt_names, dtype=object)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "per_model.npz", **npz_payload)
    key_cols = [c for c in ("qid", "ik14", "row", "formula") if c in mat_slate.columns]
    mat_slate.select(key_cols).write_parquet(out_dir / "cands_keys.parquet")
    summary = {
        "wall_s": round(wall_s, 2),
        "peak_vram_alloc_gib": round(peak_alloc, 3),
        "peak_vram_reserved_gib": round(peak_res, 3),
        "serve_peak_vram_gib": su_rep.get("peak_vram_gib"),
        "nan_count": total_nans,
        "rows": int(mat_slate.height),
        "queries": int(q_sub["qid"].n_unique()),
        "max_frags_per_unit": 120_000,
        "batch_queries": 2,
        "models": su_rep.get("models", []),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("prep", "score"), required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=min(4, max(1, compile_cache.grant())))
    args = ap.parse_args()

    t0 = time.monotonic()
    packs = args.work_dir / "packs"
    scores = args.work_dir / "scores"
    scores.mkdir(parents=True, exist_ok=True)

    with Scope() as scope:
        if args.mode == "prep":
            print("[prep] Prepping w1_sub_sev2 (SEv2 Union RAG + iso-rag-sidecar-v3 on CPU)...", flush=True)
            w1_prep = _prep_w1_sub_sev2(args.work_dir, torch.device("cpu"), workers=args.workers)
            print(
                f"  [w1_sub_sev2 prep] wall={w1_prep['wall_s']}s v4_leak={w1_prep['ann_meta']['v4_leak_check']} "
                f"vetoed={w1_prep['lib_rep'].get('vetoed_rows', 0)}",
                flush=True,
            )
            return

        device = torch.device(args.device)
        if device.type == "cuda":
            torch.zeros(1, device=device)

        print("[1/2] Re-scoring np500 (SEv3) SpecUni 6m with production T4-safe score_v10_native_specuni...", flush=True)
        np_su = _score_specuni_panel_t4(packs / "np500", scores / "su6m_np500", device)
        print(
            f"  [np500 SEv3 T4-safe] wall={np_su['wall_s']}s alloc={np_su['peak_vram_alloc_gib']}GiB "
            f"serve_vram={np_su['serve_peak_vram_gib']}GiB nans={np_su['nan_count']}",
            flush=True,
        )

        print("[2/2] Scoring w1_sub_sev2 (SEv2) SpecUni 6m + TreeCross-v3...", flush=True)
        w1_su = _score_specuni_panel_t4(packs / "w1_sub_sev2", scores / "su6m_w1_sub_sev2", device)
        print(
            f"  [w1_sub_sev2 SpecUni 6m] wall={w1_su['wall_s']}s alloc={w1_su['peak_vram_alloc_gib']}GiB "
            f"serve_vram={w1_su['serve_peak_vram_gib']}GiB nans={w1_su['nan_count']}",
            flush=True,
        )

        # TreeCross-v3 on w1_sub_sev2
        t_tc = time.monotonic()
        pdir_w1 = packs / "w1_sub_sev2"
        mat_w1 = pl.read_parquet(pdir_w1 / "mat_slate.parquet")
        q_w1 = pl.read_parquet(pdir_w1 / "queries.parquet")
        meta_w1 = json.loads((pdir_w1 / "pack_lib_meta.json").read_text())
        lib_w1 = LibrarySidecar.open(
            Path(meta_w1["library_sidecar"]),
            Path(meta_w1["library_inputs"]),
            pdir_w1 / "spectra",
            pdir_w1 / "packed",
            donor_readout=True,
            flash_analog=True,
            topology=False,
        )
        c1_p = pdir_w1 / "c1_mapped.parquet"
        c1_w1 = C1CandidateStore.from_dataframe(pl.read_parquet(c1_p), id_col="qid", min_prob=0.8) if c1_p.is_file() and pl.read_parquet(c1_p).height > 0 else None
        tc_nr, tc_rg, tc_bi, tc_rep = score_treecross_tta_live(
            check_unsealed(TCV3_CKPT),
            pdir_w1 / "packed",
            pdir_w1 / "spectra",
            pdir_w1 / "fp_sidecar",
            check_unsealed(DATA / "corpus/spectra_store/adducts.txt"),
            mat_w1.select("qid", "row", "formula"),
            q_w1.select("qid", "spectra"),
            lib_w1,
            device,
            tta_enabled=False,
            c1_store=c1_w1,
        )
        if int((~np.isfinite(tc_nr)).sum() + (~np.isfinite(tc_rg)).sum()) > 0:
            raise RuntimeError("Non-finite TreeCross-v3 outputs on w1_sub_sev2")
        mat_w1.select("qid", "ik14").with_columns(
            pl.Series("tc_v3_norag", tc_nr.astype(np.float64)),
            pl.Series("tc_v3_rag", tc_rg.astype(np.float64)),
            pl.Series("tc_v3_bi", tc_bi.astype(np.float64)),
        ).write_parquet(scores / "tcv3_w1_sub_sev2.parquet")
        w1_tc = {"wall_s": round(time.monotonic() - t_tc, 2), "rep": tc_rep}
        print(f"  [w1_sub_sev2 TC-v3] wall={w1_tc['wall_s']}s vram={tc_rep.get('peak_vram_gib')}GiB", flush=True)

        tel = {
            "total_wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "np500_sev3_t4_specuni_6m": np_su,
            "w1_sub_sev2_specuni_6m": w1_su,
            "w1_sub_sev2_tcv3": w1_tc,
        }
        out_p = scores / "score_telemetry_matched_controls.json"
        out_p.write_text(json.dumps(tel, indent=2) + "\n")
        print(f"\nWrote {out_p} in {tel['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
