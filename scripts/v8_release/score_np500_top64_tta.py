"""Score Forward-TTA v1_fast (v4.0 + bilat_log + v4.5), Forward-v5-v2, and TreeCross-TTA on NP500-right top-64 union.

Exercises our exact production `casmi.v8_unify.serve_engines` live FP16/BF16 scorers on all 42,583
NP500-right top-64 union rows (`release` U `s2`), reusing the read-only prepared pack in
`readers/np500-right/shelf/`. Writes clean `(qid, ik14)` plugin parquets into `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import polars as pl
import torch

from casmi import compile_cache, receipt, usage
from casmi.isoformer.library_data import LibrarySidecar
from casmi.spectra import SpectrumStore
from casmi.v8_unify.replay import load_np500_panel
from casmi.v8_unify.serve_engines import (
    score_forward_tta_live,
    score_forward_v5_live,
    score_treecross_tta_live,
    select_top64_union,
)

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
REPO = Path("/home/marvin/Documents/repositories/casmi")
PREP = DATA / "tmp/kaggle_v8_composition_20261128/readers/np500-right/shelf"
BUNDLE = DATA / "tmp/kaggle_v8_20261128/h1/input/package-v7"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA / "tmp/v8_release_20261129/np500_top64_tta")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force-fp16", action="store_true", help="Score in T4-SM75 FP16 autocast")
    args = ap.parse_args()

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("score_np500_top64_tta.py must run through mlq and gpuscope")

    if args.force_fp16:
        import casmi.device as precision
        import casmi.forward.cascade as fwd_cascade

        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        fwd_cascade._can_flex_cascade = lambda _dev: False
        if hasattr(fwd_cascade, "_can_flex_dag"):
            fwd_cascade._can_flex_dag = lambda _dev: False

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    workers = compile_cache.pool_size(args.workers)
    device = torch.device("cuda")
    amp_dtype = torch.float16 if args.force_fp16 else torch.bfloat16
    eng_cfg = json.loads((BUNDLE / "engines.json").read_text())["engines"]
    pack = PREP / "pack"
    library = PREP / "library"
    prep_meta = json.loads((PREP / "prepared.json").read_text())
    query_store_path = Path(prep_meta["inputs"]["query_store"])

    with usage.Scope() as scope:
        panel = load_np500_panel(DATA, include_archived_plugins=False)
        wanted = select_top64_union(panel.slots, k=args.k)
        table = pl.read_parquet(pack / "table.parquet", columns=["qid", "ik14", "formula", "row", "ok"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        drawings = pl.read_parquet(PREP / "drawings.parquet", columns=["row", "smiles"])
        cands = (
            table.filter(pl.col("ok"))
            .join(wanted, on=["qid", "ik14"], how="semi")
            .join(drawings, on="row", how="left", validate="m:1")
            .sort("qid", "ik14")
        )
        queries = (
            pl.read_parquet(pack / "queries.parquet")
            .with_columns(pl.col("qid").cast(pl.Int64))
            .join(cands.select("qid").unique(), on="qid", how="semi")
            .sort("qid")
        )
        q_to_spectra = {int(q): [int(x) for x in sp] for q, sp in queries.select("qid", "spectra").iter_rows()}
        qstore = SpectrumStore(query_store_path)
        print(f"NP500-right top-{args.k} union: {cands.height} rows across {queries.height}q (fp16={args.force_fp16})", flush=True)

        reports = {}

        # 1. Forward-v4.0 + Forward-TTA v1_fast + zero-FLOP bilat_log unmatched_sum
        p40 = args.out / "forward_v4_0_tta.parquet"
        if not p40.is_file():
            tta40, st40, unm40, rep40 = score_forward_tta_live(
                BUNDLE / eng_cfg["forward"]["bundle_relpath"],
                cands.select("qid", "ik14", "smiles"),
                q_to_spectra,
                qstore,
                device,
                amp_dtype,
                workers,
                with_bilat=True,
            )
            cands.select("qid", "ik14").with_columns(
                fwd40_tta_ll=pl.Series(tta40),
                fwd40_stock_ll=pl.Series(st40),
                fwd40_unm_sum=pl.Series(unm40),
            ).write_parquet(p40)
            reports["forward_v4_0_tta"] = rep40
            print(f"[fwd40_tta] {rep40}", flush=True)

        # 2. Forward-v4.5 + Forward-TTA v1_fast
        p45 = args.out / "forward_v4_5_tta.parquet"
        f45_ckpt = REPO / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
        if not p45.is_file() and f45_ckpt.is_file():
            tta45, st45, _, rep45 = score_forward_tta_live(
                f45_ckpt,
                cands.select("qid", "ik14", "smiles"),
                q_to_spectra,
                qstore,
                device,
                amp_dtype,
                workers,
                with_bilat=False,
            )
            cands.select("qid", "ik14").with_columns(
                fwd45_tta_ll=pl.Series(tta45),
                fwd45_stock_ll=pl.Series(st45),
            ).write_parquet(p45)
            reports["forward_v4_5_tta"] = rep45
            print(f"[fwd45_tta] {rep45}", flush=True)

        # 3. Forward-v5-Physics v3 (bilateral_ll, learned 3-point CE=NaN quadrature)
        p5 = args.out / "forward_v5.parquet"
        f5_ckpt = REPO / "runs/forward/v5-physics-v3/ema_fixed.pt"
        if not p5.is_file() and f5_ckpt.is_file():
            ll5, rep5 = score_forward_v5_live(
                f5_ckpt,
                cands.select("qid", "ik14", "smiles"),
                q_to_spectra,
                qstore,
                device,
                amp_dtype,
                workers,
            )
            cands.select("qid", "ik14").with_columns(fwd5_ll=pl.Series(ll5)).write_parquet(p5)
            reports["forward_v5"] = rep5
            print(f"[fwd5_v3] {rep5}", flush=True)

        # 4. TreeCross-TTA (shared-mol 3-view + full-bag RAG)
        ptc = args.out / "treecross_tta.parquet"
        if not ptc.is_file():
            sidecar = LibrarySidecar.open(
                library / "sidecar",
                library / "input",
                pack / "spectra",
                pack / "packed",
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
            tc_norag, tc_rag, tc_bi, rep_tc = score_treecross_tta_live(
                BUNDLE / eng_cfg["treecross"]["bundle_relpath"],
                pack / "packed",
                pack / "spectra",
                PREP / "fp",
                query_store_path / "adducts.txt",
                cands.select("qid", "ik14", "formula", "row"),
                queries,
                sidecar,
                device,
                tta_enabled=True,
            )
            cands.select("qid", "ik14").with_columns(
                tc_rag=pl.Series(tc_rag),
                tc_norag=pl.Series(tc_norag),
                tc_bi=pl.Series(tc_bi),
            ).write_parquet(ptc)
            del sidecar
            reports["treecross_tta"] = rep_tc
            print(f"[tc_tta] {rep_tc}", flush=True)

        summary = {
            "rows": cands.height,
            "queries": queries.height,
            "force_fp16": bool(args.force_fp16),
            "wall_s": round(time.monotonic() - t0, 2),
            "reports": reports,
            "usage": scope.report(),
        }
        receipt.write(args.out / "manifest.json", summary)
        print("NP500 TOP64 TTA DONE:", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
