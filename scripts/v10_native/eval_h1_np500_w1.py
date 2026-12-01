"""Live FP16 evaluation of `v10-Native` (Zero-LGBM, 100%-Coverage Stage-2 Engine).

Evaluates `src/casmi/v10_native/serve.py` directly on:
  1. **H1 (154q, zero-exposure)**: Full live FP16 `SpecUni` ensemble (including
     `SpecUni-C1-Unified v3` + live Flash v3 `LibrarySidecar` + live V4-clean
     `C1NeuralMatcher v3`) over 100.0% of the channel-balanced top-64 unique `metric_key`
     union (DB shortlist + guided edits + C3 writer hypotheses), comparing directly against
     `v9.1`'s live FP16 H1 MRR@25 (`0.56073`).
  2. **NP500 (500q, zero-exposure)**: Full live FP16 `SpecUni` ensemble over 100.0% of the
     channel-balanced top-64 unique `metric_key` union on NP500-right (`load_np500_panel`).
  3. **SwapGuard (NP500-table vs NP500-table_perm, 500q)**: Strict pure-physics FP16
     SwapGuard gate (`perm <= 0.100, median_rho <= 0.250`) on the exact `SpecUni` ensemble.

Strict compliance: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `s2`/`e0`/`Fwd`,
strict V4 zero-exposure, NEVER touches sealed `H2`.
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
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_SPECUNI_CKPTS,
    V10NativeConfig,
    V10NativeDecisionParams,
    score_v10_native_specuni,
    serve_v10_native,
)


def _project_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    """Project Kaggle 2xT4 400q Stage-2 FP16 wall time from RTX 5090 timing.

    Uses the standard empirical RTX 5090 -> 2xT4 scaling factor (3.0x per GPU / 2 GPUs = 1.5x;
    conservatively reported at 3.0x single-GPU equivalent / 2xT4 = 1.5x, plus 3.0x conservative).
    """
    if n_queries <= 0:
        return 0.0
    sec_per_q_5090 = wall_s / float(n_queries)
    return round(sec_per_q_5090 * 400.0 * 3.0 / 60.0, 2)


def _eval_h1(
    data_root: Path,
    ckpt_paths: list[Path],
    c1_ckpt: Path | None,
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    workers: int,
) -> dict:
    h1_out = out_dir / "h1"
    h1_out.mkdir(parents=True, exist_ok=True)
    panel = load_h1_panel(data_root, include_archived_plugins=False)
    pack_dir = check_unsealed(data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    pack_queries = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    summary = serve_v10_native(
        slots=panel.slots,
        pack_queries=pack_queries,
        spectra_dir=pack_dir / "spectra",
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=h1_out,
        config=cfg,
        workers=workers,
        query_store_dir=data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        reference_root=data_root / "tmp/lead/h1e2e/run/tree/data/corpus",
        hybrid_hits=data_root / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
        hybrid_queries=pack_dir / "queries.parquet",
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=data_root / "tmp/lead/h1e2e/run/tree/data/corpus",
        force_fp16=True,
    )
    top25 = pl.read_parquet(h1_out / "top25.parquet")
    rr, ranks, _ = eval_issued_rr(top25, panel.owners, workers=workers)
    mrr25 = float(rr.mean())
    top1 = float((ranks == 1).mean())
    top5 = float(((ranks >= 1) & (ranks <= 5)).mean())
    top25_rec = float((ranks >= 1).mean())
    su_wall = float(summary["specuni"]["wall_s"])
    res = {
        "panel": "h1_154q",
        "queries": int(panel.owners.height),
        "mrr25": round(mrr25, 5),
        "v91_live_fp16_ref": 0.56073,
        "delta_vs_v91": round(mrr25 - 0.56073, 5),
        "top1": round(top1, 5),
        "top5": round(top5, 5),
        "recall25": round(top25_rec, 5),
        "coverage": summary["specuni"]["coverage"],
        "rows_scored": summary["specuni"]["rows_scored"],
        "rows_total": summary["specuni"]["rows_total"],
        "written_rows_scored": summary["decision"]["written_rows"],
        "dup_metric_key_qids": summary["decision"]["dup_metric_key_qids"],
        "peak_vram_gib": summary["specuni"]["peak_vram_gib"],
        "specuni_wall_s": su_wall,
        "total_wall_s": summary["wall_s"],
        "proj_2xt4_400q_min": _project_2xt4_400q_min(su_wall, int(panel.owners.height)),
        "decision_diag": summary["decision"],
    }
    print(f"[H1] {json.dumps(res)}", flush=True)
    return res


def _eval_np500(
    data_root: Path,
    ckpt_paths: list[Path],
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
    workers: int,
) -> dict:
    np_out = out_dir / "np500"
    np_out.mkdir(parents=True, exist_ok=True)
    panel = load_np500_panel(data_root, include_archived_plugins=False)
    np_tdir = check_unsealed(data_root / "tmp/verifier_20261122/np500/table")
    pack_queries = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    summary = serve_v10_native(
        slots=panel.slots,
        pack_queries=pack_queries,
        spectra_dir=np_tdir / "spectra",
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=np_out,
        config=cfg,
        workers=workers,
        force_fp16=True,
    )
    top25 = pl.read_parquet(np_out / "top25.parquet")
    rr, ranks, _ = eval_issued_rr(top25, panel.owners, workers=workers)
    mrr25 = float(rr.mean())
    top1 = float((ranks == 1).mean())
    top5 = float(((ranks >= 1) & (ranks <= 5)).mean())
    top25_rec = float((ranks >= 1).mean())
    su_wall = float(summary["specuni"]["wall_s"])
    res = {
        "panel": "np500_500q",
        "queries": int(panel.owners.height),
        "mrr25": round(mrr25, 5),
        "v91_offline_ref": 0.83070,
        "delta_vs_v91": round(mrr25 - 0.83070, 5),
        "top1": round(top1, 5),
        "top5": round(top5, 5),
        "recall25": round(top25_rec, 5),
        "coverage": summary["specuni"]["coverage"],
        "rows_scored": summary["specuni"]["rows_scored"],
        "rows_total": summary["specuni"]["rows_total"],
        "written_rows_scored": summary["decision"]["written_rows"],
        "dup_metric_key_qids": summary["decision"]["dup_metric_key_qids"],
        "peak_vram_gib": summary["specuni"]["peak_vram_gib"],
        "specuni_wall_s": su_wall,
        "total_wall_s": summary["wall_s"],
        "proj_2xt4_400q_min": _project_2xt4_400q_min(su_wall, int(panel.owners.height)),
        "decision_diag": summary["decision"],
    }
    print(f"[NP500] {json.dumps(res)}", flush=True)
    return res


def _eval_swapguard(
    data_root: Path,
    ckpt_paths: list[Path],
    out_dir: Path,
    device: torch.device,
    cfg: V10NativeConfig,
) -> dict:
    sg_out = out_dir / "swapguard"
    sg_out.mkdir(parents=True, exist_ok=True)
    arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    scored: dict[str, pl.DataFrame] = {}
    peak_vram = 0.0
    total_wall = 0.0
    for name in ("table", "table_perm"):
        tdir = arch / name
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
        _, su_norag, _, _, tel = score_v10_native_specuni(
            ckpt_paths,
            tdir / "packed",
            tdir / "spectra",
            sub.select("qid", "ik14", "row", *(["formula"] if "formula" in sub.columns else [])),
            qdf,
            None,
            device,
            id_col="qid",
            chunk_k=cfg.chunk_k,
            batch_queries=4,
            s_max=cfg.s_max,
            use_tta=cfg.use_tta,
        )
        peak_vram = max(peak_vram, float(tel["peak_vram_gib"]))
        total_wall += float(tel["wall_s"])
        df_sc = sub.select("qid", "ik14", "row", "is_true").with_columns(pl.Series("specuni_norag", su_norag))
        df_sc.write_parquet(sg_out / f"np500_{name}_k64.parquet")
        scored[name] = df_sc

    rt = scored["table"]
    pm = scored["table_perm"]
    rp = rt.select("qid", "ik14", "is_true", pl.col("specuni_norag").alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", "specuni_norag", 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", "specuni_norag", 500)
    res = {
        "panel": "swapguard_np500_k64",
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
        "peak_vram_gib": round(peak_vram, 3),
        "wall_s": round(total_wall, 2),
    }
    print(f"[SwapGuard] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--runs-root", type=Path, default=None, help="Root containing runs/ (defaults to data_root/../runs)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", type=str, default="h1,swapguard,np500", help="Comma-separated: h1,swapguard,np500")
    ap.add_argument("--specuni-ckpt", action="append", default=None, help="Override SpecUni checkpoint list")
    ap.add_argument("--c1-ckpt", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--k-member", type=int, default=48)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument("--chunk-k", type=int, default=32)
    ap.add_argument("--batch-queries", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    runs_base = (
        args.runs_root.resolve()
        if args.runs_root is not None
        else args.data_root.resolve().parent
    )
    if args.specuni_ckpt:
        ckpt_paths = [
            Path(part.strip())
            for item in args.specuni_ckpt
            for part in str(item).split(",")
            if part.strip()
        ]
    else:
        ckpt_paths = [runs_base / rel for rel in DEFAULT_SPECUNI_CKPTS]

    default_c1 = runs_base / "runs/c1_matcher/v3/best.pt"
    c1_candidate = args.c1_ckpt if args.c1_ckpt is not None else default_c1
    c1_ckpt = c1_candidate if c1_candidate.is_file() else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = V10NativeConfig(
        top_k=args.top_k,
        k_member=args.k_member,
        k_written=args.k_written,
        k_edit=args.k_edit,
        chunk_k=args.chunk_k,
        batch_queries=args.batch_queries,
        decision=V10NativeDecisionParams(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    panels = [p.strip().lower() for p in args.panels.split(",") if p.strip()]

    t0 = time.monotonic()
    results: dict = {
        "format": "casmi-v10-native-eval-v1",
        "device": str(device),
        "ckpts": [str(p) for p in ckpt_paths],
        "c1_ckpt": str(c1_ckpt) if c1_ckpt else None,
        "config": cfg.to_dict(),
        "panels": {},
    }
    with usage.Scope() as scope:
        for panel_name in panels:
            if panel_name == "h1":
                results["panels"]["h1"] = _eval_h1(args.data_root, ckpt_paths, c1_ckpt, args.out, device, cfg, workers)
            elif panel_name == "np500":
                results["panels"]["np500"] = _eval_np500(args.data_root, ckpt_paths, args.out, device, cfg, workers)
            elif panel_name == "swapguard":
                results["panels"]["swapguard"] = _eval_swapguard(args.data_root, ckpt_paths, args.out, device, cfg)
            else:
                raise ValueError(f"unknown panel {panel_name!r}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    results["wall_s"] = round(time.monotonic() - t0, 2)
    results["usage"] = scope.report()
    (args.out / "eval_summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
