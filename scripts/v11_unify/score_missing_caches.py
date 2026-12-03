"""Score ONLY the genuinely missing v11-Unify GPU caches on unsealed W1, H1, NP500, and SwapGuard.

ZERO sealed H2 access (every path guarded by `check_unsealed`), ZERO NIST, ZERO `pc_sids`,
strict V4 zero-exposure (`v4_leak_check == 0`, fixed precursor-gated `quarantine=True`, `c1_min_prob=0.80`).

Caches produced under `--out-dir` (idempotent: skips existing non-empty parquets):
  1. `fh_{w1,h1,np500}.parquet`: Batched `FormulaHead ±20ppm` (2.93M `data/e2s/isomers` index).
  2. `tcv3_{w1,h1,np500,sg_right,sg_perm}.parquet`: Single-pass `TreeCross-v3-SEv2-RAG` (`Arm B`)
     emitting BOTH bit-exact `tc_norag` (== `TC-v2`) AND `tc_rag` (== `FormulaDonorDiffRefiner`).
  3. `fwd45_{h1,np500}.parquet`: Live FP16 `Forward-v4.5` (`[M+Na]+` coverage; `W1` & `SG` reused from disk).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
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
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.formula_recall import load_formula_index, score_formula_head_blind  # noqa: E402
from casmi.v8_unify.replay import load_np500_panel  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import build_live_c1_pairs, build_live_c1_store  # noqa: E402
from casmi.v8_unify.serve_engines import (  # noqa: E402
    score_forward_tta_live,
    score_treecross_tta_live,
    upgrade_live_library_to_v3,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_GNPS,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    pack_v10_native_candidates,
)
from scripts.v10_native.eval_h1_np500_w1 import (  # noqa: E402
    _build_v4_clean_np500_hits,
    _map_w1_c1_to_packed_rows,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
ALL4_DIR = DATA / "tmp/specuni_stage2b_sev2_all4_20261202"
WRITER_V5_CKPT = DATA / "tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt"
FORMULA_INDEX_DIR = DATA / "e2s/isomers"
TCV3_CKPT = MAIN_ROOT / "runs/treecross/v3_sev2_rag/ema_best.pt"
FWD45_CKPT = MAIN_ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"


def _score_formula_head_all(out_dir: Path, device: torch.device) -> dict:
    import casmi.device as precision
    from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired
    from casmi.aligned.serve import query_rows
    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab

    targets = [
        ("w1", DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet", DATA / "corpus/spectra_store"),
        (
            "h1",
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        ),
        (
            "np500",
            DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
            DATA / "bench/np-series/input-v1/input/spectra_store",
        ),
    ]
    todo = [t for t in targets if not (out_dir / f"fh_{t[0]}.parquet").is_file()]
    if not todo:
        return {"skipped": True}

    t0 = time.monotonic()
    orig_amp = precision.amp_dtype
    orig_inf = precision.inference_autocast_dtype
    stats: dict[str, dict] = {}
    try:
        if device.type == "cuda":
            precision.amp_dtype = lambda _d=None: torch.float16
            precision.inference_autocast_dtype = lambda _d=None, fp32=False: None if fp32 else torch.float16
            torch.cuda.reset_peak_memory_stats(device)
        state = torch.load(check_unsealed(WRITER_V5_CKPT), map_location="cpu", weights_only=False)
        w_cfg = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        model = Writer(w_cfg, vocab).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        del state
        fidx = load_formula_index(check_unsealed(FORMULA_INDEX_DIR))
        cap = PEAKS_LOSSLESS if w_cfg.lossless else PEAKS

        for name, q_path, store_dir in todo:
            tp = time.monotonic()
            qstore = SpectrumStore(check_unsealed(store_dir))
            q_ord = pl.read_parquet(check_unsealed(q_path), columns=["qid", "spectra"]).with_columns(
                pl.col("qid").cast(pl.Int64)
            ).sort("qid")
            q_rows, own_map = query_rows(q_ord, qstore)
            acquired = Acquired.of(qstore, q_rows, vocab, peaks=cap)
            valid_qids = [int(q) for q in q_ord["qid"].to_list() if len(own_map.get(int(q), ())) > 0]
            valid_sp = [own_map[q] for q in valid_qids]
            fh_df = score_formula_head_blind(
                model,
                acquired,
                fidx,
                np.asarray(valid_qids, dtype=np.int64),
                valid_sp,
                tol_ppm=20.0,
                tol_min_da=0.005,
                max_cands=512,
                top_k=10,
                batch_size=32,
                cand_chunk=256,
                device=device,
            )
            fh_df.write_parquet(out_dir / f"fh_{name}.parquet")
            stats[name] = {
                "queries": len(valid_qids),
                "covered": int(fh_df["qid"].n_unique()),
                "rows": int(fh_df.height),
                "wall_s": round(time.monotonic() - tp, 2),
            }
            print(f"[FH {name}] {json.dumps(stats[name])}", flush=True)
            del acquired, qstore
        peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        del model
    finally:
        precision.amp_dtype = orig_amp
        precision.inference_autocast_dtype = orig_inf
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"total_s": round(time.monotonic() - t0, 2), "peak_vram_gib": peak_vram, "panels": stats}


def _score_live_tcv3_and_fwd45(
    panel_name: str,
    slate_path: Path,
    pack_queries_path: Path,
    spectra_dir: Path,
    query_store_dir: Path,
    hybrid_hits_path: Path,
    flash_ref_root: Path,
    out_dir: Path,
    device: torch.device,
    *,
    exclude_keys: set[str] | None = None,
    c1_min_prob: float = 0.80,
    workers: int = 4,
) -> dict:
    tc_out = out_dir / f"tcv3_{panel_name}.parquet"
    f45_out = out_dir / f"fwd45_{panel_name}.parquet"
    if tc_out.is_file() and f45_out.is_file():
        return {"skipped": True}

    t_all = time.monotonic()
    slate = pl.read_parquet(check_unsealed(slate_path))
    q_sub = (
        pl.read_parquet(check_unsealed(pack_queries_path), columns=["qid", "spectra"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(slate["qid"].unique().implode()))
        .sort("qid")
    )
    q_store = SpectrumStore(check_unsealed(query_store_dir))
    tel: dict = {"panel": panel_name, "rows": int(slate.height), "queries": int(slate["qid"].n_unique())}

    # 1. Forward-v4.5 (needs only SMILES + raw spectra_store, zero packing!)
    if not f45_out.is_file():
        q_to_sp = {int(q): [int(s) for s in sp] for q, sp in q_sub.select("qid", "spectra").iter_rows()}
        tta45, st45, _, f45_rep = score_forward_tta_live(
            check_unsealed(FWD45_CKPT),
            slate.select("qid", "ik14", "smiles"),
            q_to_sp,
            q_store,
            device,
            torch.float16 if device.type == "cuda" else None,
            workers,
            with_bilat=False,
        )
        pl.DataFrame(
            {
                "qid": slate["qid"].cast(pl.Int64),
                "ik14": slate["ik14"].cast(pl.String),
                "fwd45_tta_ll": np.asarray(tta45, dtype=np.float64),
                "fwd45_stock_ll": np.asarray(st45, dtype=np.float64),
                "fwd45_ll": np.asarray(tta45, dtype=np.float64),
            }
        ).write_parquet(f45_out)
        tel["fwd45"] = {**f45_rep, "nan_count": int((~np.isfinite(tta45)).sum())}
        print(f"[FWD45 {panel_name}] {json.dumps(tel['fwd45'])}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. TreeCross-v3-SEv2-RAG (single pass emitting tc_norag == TC-v2 AND tc_rag == Arm B)
    if not tc_out.is_file():
        ref_root = check_unsealed(MAIN_ROOT / DEFAULT_LIBRARY_GNPS)
        se_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
        se_idx = check_unsealed(MAIN_ROOT / DEFAULT_SPECEMBED_V2_INDEX)
        c1_ckpt = check_unsealed(MAIN_ROOT / DEFAULT_C1_CKPT)
        with TemporaryDirectory(prefix=f"v11u-tc-{panel_name}-", dir=out_dir) as td:
            tmp_p = Path(td)
            mat_dir = tmp_p / "mat"
            mat_dir.mkdir(parents=True, exist_ok=True)
            packed_dir = mat_dir / "packed"
            mat_slate, _ = pack_v10_native_candidates(
                slate.drop("row") if "row" in slate.columns else slate,
                packed_dir,
                workers=workers,
            )
            (mat_dir / "spectra").symlink_to(check_unsealed(spectra_dir).resolve())
            (mat_dir / "build.json").write_text(
                json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(check_unsealed(query_store_dir).resolve())})
            )
            lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
                pl.format("R{}", pl.col("row")).alias("_lib_ik14")
            )
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")).write_parquet(
                mat_dir / "table.parquet"
            )
            q_sub.write_parquet(mat_dir / "queries.parquet")
            slate_p = tmp_p / "slate_keys.parquet"
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(slate_p)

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
            lib_opts, lib_rep = build_live_library(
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
                quarantine=True,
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

            tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
                check_unsealed(TCV3_CKPT),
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
            mat_slate.select("qid", "ik14").with_columns(
                pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
                pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
                pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
                pl.Series("c1_prob", c1_prob_row),
            ).write_parquet(tc_out)
            tel["tcv3"] = {
                **rep,
                "union_rag": union_tel,
                "lib_quarantine_vetoed": int(lib_rep.get("vetoed_rows", 0)),
                "c1_quarantine_vetoed": int(c1_tel.get("n_quarantined", 0)),
                "c1_active": int(c1_tel.get("n_active_c1", 0)),
                "nan_norag": int((~np.isfinite(tc_nr)).sum()),
                "nan_rag": int((~np.isfinite(tc_rg)).sum()),
            }
            print(f"[TCv3 {panel_name}] {json.dumps(tel['tcv3'])}", flush=True)
            del lib_sc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    tel["total_s"] = round(time.monotonic() - t_all, 2)
    return tel


def _score_w1_tcv3(out_dir: Path, device: torch.device, *, c1_min_prob: float = 0.80, workers: int = 4) -> dict:
    tc_out = out_dir / "tcv3_w1.parquet"
    if tc_out.is_file():
        return {"skipped": True}
    t0 = time.monotonic()
    w1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
    w1_sidecar = check_unsealed(DATA / "tmp/specuni_stage2b_sev2_406k_20261202/sidecars/w1")
    w1_c1_path = check_unsealed(DATA / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet")

    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_lib = LibrarySidecar.open(
        w1_sidecar,
        w1_in,
        w1_pk / "spectra",
        w1_pk / "packed",
        donor_readout=True,
        flash_analog=True,
        topology=False,
    )
    w1_c1_raw = pl.read_parquet(w1_c1_path)
    w1_c1_mapped = _map_w1_c1_to_packed_rows(w1_c1_raw, w1_c)
    w1_c1 = C1CandidateStore.from_dataframe(w1_c1_mapped, id_col="bag_id", min_prob=c1_min_prob) if not w1_c1_mapped.is_empty() else None

    # Per-row c1_prob for W1
    if not w1_c1_mapped.is_empty() and "c1_prob" in w1_c1_mapped.columns:
        c1_j = (
            w1_c1_mapped.group_by(["bag_id", "row"])
            .agg(pl.col("c1_prob").cast(pl.Float64).max().alias("c1_prob"))
            .cast({"bag_id": w1_c.schema["bag_id"], "row": w1_c.schema["row"]})
        )
        c1_prob_row = (
            w1_c.select("bag_id", "row")
            .join(c1_j, on=["bag_id", "row"], how="left", maintain_order="left")["c1_prob"]
            .fill_null(0.0)
            .fill_nan(0.0)
            .to_numpy()
        )
    else:
        c1_prob_row = np.zeros(w1_c.height, dtype=np.float64)

    # Reuse prebuilt CountFP sidecar for w1-packed (zero RDKit recompute)
    fp_dir = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/w1")
    adducts_p = check_unsealed(DATA / "corpus/spectra_store/adducts.txt")
    tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
        check_unsealed(TCV3_CKPT),
        w1_pk / "packed",
        w1_pk / "spectra",
        fp_dir,
        adducts_p,
        w1_c.select(pl.col("bag_id").alias("qid"), "row", "formula"),
        w1_b.select(pl.col("bag_id").alias("qid"), "spectra"),
        w1_lib,
        device,
        tta_enabled=False,
        c1_store=w1_c1,
    )
    w1_c.select(pl.col("qid").cast(pl.Int64), "ik14").with_columns(
        pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
        pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
        pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
        pl.Series("c1_prob", c1_prob_row),
    ).write_parquet(tc_out)
    del w1_lib
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out = {
        **rep,
        "rows": int(w1_c.height),
        "wall_s": round(time.monotonic() - t0, 2),
        "nan_norag": int((~np.isfinite(tc_nr)).sum()),
        "nan_rag": int((~np.isfinite(tc_rg)).sum()),
    }
    print(f"[TCv3 w1] {json.dumps(out)}", flush=True)
    return out


def _score_sg_tcv3(out_dir: Path, device: torch.device, *, workers: int = 4) -> dict:
    arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
    out_tel: dict = {}
    for split, out_name in (("table", "tcv3_sg_right.parquet"), ("table_perm", "tcv3_sg_perm.parquet")):
        out_p = out_dir / out_name
        if out_p.is_file():
            out_tel[split] = {"skipped": True}
            continue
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
        fp_dir = check_unsealed(DATA / "tmp/gemini_20261125/fp_sidecars/np500")
        adducts_p = check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt")
        tc_nr, tc_rg, tc_bi, rep = score_treecross_tta_live(
            check_unsealed(TCV3_CKPT),
            tdir / "packed",
            tdir / "spectra",
            fp_dir,
            adducts_p,
            sub.select("qid", "row", "formula"),
            qdf.select("qid", "spectra"),
            None,
            device,
            tta_enabled=False,
            c1_store=None,
        )
        sub.select("qid", "ik14").with_columns(
            pl.Series("tc_v3_norag", np.asarray(tc_nr, dtype=np.float64)),
            pl.Series("tc_v3_rag", np.asarray(tc_rg, dtype=np.float64)),
            pl.Series("tc_v3_bi", np.asarray(tc_bi, dtype=np.float64)),
        ).write_parquet(out_p)
        out_tel[split] = {**rep, "rows": int(sub.height), "nan_norag": int((~np.isfinite(tc_nr)).sum())}
        print(f"[TCv3 sg_{split}] {json.dumps(out_tel[split])}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_tel


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = max(1, min(args.workers, compile_cache.grant()))
    t0 = time.monotonic()

    with Scope() as scope:
        tel: dict = {"c1_min_prob": float(args.c1_min_prob), "device": str(device)}
        tel["formula_head"] = _score_formula_head_all(args.out_dir, device)

        h1_pack = DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack"
        tel["h1"] = _score_live_tcv3_and_fwd45(
            "h1",
            ALL4_DIR / "live_h1_sg/h1/scored_slate.parquet",
            h1_pack / "queries.parquet",
            h1_pack / "spectra",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/corpus",
            args.out_dir,
            device,
            exclude_keys=None,
            c1_min_prob=args.c1_min_prob,
            workers=workers,
        )

        np_panel = load_np500_panel(DATA, include_archived_plugins=False)
        np_truth_keys = set(np_panel.owners["truth_key"].to_list())
        v4_hits_p, v4_excl, v4_stats = _build_v4_clean_np500_hits(
            DATA, np_truth_keys, args.out_dir / "np500_v4_clean_hits.parquet"
        )
        np_tdir = DATA / "tmp/verifier_20261122/np500/table"
        tel["np500"] = _score_live_tcv3_and_fwd45(
            "np500",
            ALL4_DIR / "live_np500/np500/scored_slate.parquet",
            np_tdir / "queries.parquet",
            np_tdir / "spectra",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            v4_hits_p,
            DATA / "library",
            args.out_dir,
            device,
            exclude_keys=v4_excl,
            c1_min_prob=args.c1_min_prob,
            workers=workers,
        )
        tel["np500"]["v4_hit_stats"] = v4_stats

        tel["sg"] = _score_sg_tcv3(args.out_dir, device, workers=workers)
        tel["w1"] = _score_w1_tcv3(args.out_dir, device, c1_min_prob=args.c1_min_prob, workers=workers)
        tel["wall_s"] = round(time.monotonic() - t0, 2)
        tel["usage"] = scope.report()
        (args.out_dir / "missing_caches_telemetry.json").write_text(json.dumps(tel, indent=2) + "\n")
        print("DONE missing caches in", tel["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
