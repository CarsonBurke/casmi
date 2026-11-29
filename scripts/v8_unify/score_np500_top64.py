"""Score E2E v10.2, TreeCross-v7b, and Forward-v4.0 on the exact top-64 listed rows of NP500-right.

Reuses the already-prepared read-only pack in ``readers/np500-right/shelf/`` (zero re-packing,
zero fingerprint recomputation). Writes clean plugin parquets keyed on ``(qid, ik14)`` into
``--out`` (e2e_v10_2.parquet, treecross_rag.parquet, forward_v4_0.parquet).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import polars as pl
import torch

from casmi import compile_cache, receipt, usage
from casmi.v8_unify.replay import V7A_REL, load_np500_panel

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
PREP = DATA / "tmp/kaggle_v8_composition_20261128/readers/np500-right/shelf"
BUNDLE = DATA / "tmp/kaggle_v8_20261128/h1/input/package-v7"
LIVE_SCORER = BUNDLE / "kaggle/writer/v7_stage2_infer.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _select_top64_slate(k: int = 64) -> pl.DataFrame:
    """Union of top-k by v7-fix release AND top-k by pre-writer s2 on listed NP500-right rows."""
    panel = load_np500_panel(DATA, include_archived_plugins=False)
    listed = panel.slots.filter(~pl.col("written")).with_columns(
        pl.col("release").cast(pl.Float64).fill_nan(None),
        pl.col("s2").cast(pl.Float64).fill_nan(None),
    )
    by_rel = listed.sort(["qid", "release"], descending=[False, True], nulls_last=True).group_by("qid").head(k).select("qid", "ik14")
    by_s2 = listed.sort(["qid", "s2"], descending=[False, True], nulls_last=True).group_by("qid").head(k).select("qid", "ik14")
    return pl.concat([by_rel, by_s2]).unique(["qid", "ik14"]).sort("qid", "ik14")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA / "tmp/v8_unify_20261129/np500_top64")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("score_np500_top64.py must run through mlq and gpuscope")

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    workers = compile_cache.pool_size(args.workers)
    device = torch.device("cuda")
    eng_cfg = json.loads((BUNDLE / "engines.json").read_text())["engines"]
    pack = PREP / "pack"
    library = PREP / "library"
    prep_meta = json.loads((PREP / "prepared.json").read_text())
    query_store_path = Path(prep_meta["inputs"]["query_store"])

    with usage.Scope() as scope:
        # 1. Select exact top-K listed rows intersected with prepared pack's scorable table
        wanted = _select_top64_slate(args.k)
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
        nom_path = args.out / "nominated_top64.parquet"
        cands.select("qid", "ik14").write_parquet(nom_path)
        max_w = int(cands.group_by("qid").len()["len"].max())
        print(f"Selected {cands.height} scorable NP500-right top-{args.k} rows (max_width={max_w}) across {cands['qid'].n_unique()}q", flush=True)

        # 2. Score Forward-v4.0 on exact top-K rows (fast, ~90s, ~4 GiB VRAM)
        stage2 = _load_module(LIVE_SCORER, "v7_stage2_infer_live")
        fwd_out = args.out / "forward_v4_0.parquet"
        if not fwd_out.exists():
            from casmi.spectra import SpectrumStore

            t_fwd = time.monotonic()
            queries = pl.read_parquet(pack / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            q_to_spectra = {int(q): list(sp) for q, sp in queries.select("qid", "spectra").iter_rows()}
            qstore = SpectrumStore(query_store_path)
            ll, expl, rep_fwd = stage2._score_forward_live(
                BUNDLE / eng_cfg["forward"]["bundle_relpath"],
                cands.select("qid", "ik14", "smiles"),
                q_to_spectra,
                qstore,
                device,
                torch.bfloat16,
                workers,
            )
            cands.select("qid", "ik14").with_columns(
                fwd40_ll=pl.Series(np.asarray(ll, dtype=np.float64)),
                fwd40_expl=pl.Series(np.asarray(expl, dtype=np.float64)),
            ).write_parquet(fwd_out)
            torch.cuda.empty_cache()
            print(f"Forward-v4.0 done in {time.monotonic()-t_fwd:.1f}s ({rep_fwd}) -> {fwd_out}", flush=True)

        # 3. Score TreeCross-v7b on exact top-K rows (reusing prepared pack + fp + library sidecar!)
        tc_out = args.out / "treecross_rag.parquet"
        if not tc_out.exists():
            from casmi.isoformer.library_data import LibrarySidecar

            t_tc = time.monotonic()
            queries = (
                pl.read_parquet(pack / "queries.parquet")
                .with_columns(pl.col("qid").cast(pl.Int64))
                .join(cands.select("qid").unique(), on="qid", how="semi")
                .sort("qid")
            )
            sidecar = LibrarySidecar.open(
                library / "sidecar",
                library / "input",
                pack / "spectra",
                pack / "packed",
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
            tc_norag, tc_rag, tc_bi, rep_tc = stage2._score_treecross_live(
                BUNDLE / eng_cfg["treecross"]["bundle_relpath"],
                pack / "packed",
                pack / "spectra",
                PREP / "fp",
                query_store_path / "adducts.txt",
                cands.select("qid", "ik14", "formula", "row"),
                queries,
                sidecar,
                device,
            )
            cands.select("qid", "ik14").with_columns(
                tc_rag=pl.Series(np.asarray(tc_rag, dtype=np.float64)),
                tc_norag=pl.Series(np.asarray(tc_norag, dtype=np.float64)),
                tc_bi=pl.Series(np.asarray(tc_bi, dtype=np.float64)),
            ).write_parquet(tc_out)
            del sidecar
            torch.cuda.empty_cache()
            print(f"TreeCross-v7b done in {time.monotonic()-t_tc:.1f}s ({rep_tc}) -> {tc_out}", flush=True)

        # 4. Score E2E v10.2 on full prepared shelf (only if pack includes kinetic edges.npz)
        e2e_out = args.out / "e2e_v10_2.parquet"
        if not e2e_out.exists() and (pack / "edges.npz").is_file():
            from casmi.isoformer.serve import score_packed

            t_e2e = time.monotonic()
            e2e_raw = args.out / "e2e_joint.parquet"
            shelf_width = int(prep_meta["max_width"])
            score_packed(
                BUNDLE / eng_cfg["e2e"]["bundle_relpath"],
                pack,
                e2e_raw,
                slate=PREP / "nominated.parquet",
                backbone=BUNDLE / eng_cfg["e2e_backbone"]["bundle_relpath"],
                backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                allow_tuned_backbone=True,
                p_max_eval=256,
                max_candidates=shelf_width,
                max_units=1,
                workers=workers,
                compile_iso=False,
                graph_backbone=False,
                fp_sidecar=PREP / "fp",
                fp_sidecar_sha=receipt.file_digest(PREP / "fp/manifest.json")["sha256"],
                also_norag=True,
                library_sidecar=library / "sidecar",
                library_inputs=library / "input",
                library_sha=receipt.file_digest(library / "sidecar/manifest.json")["sha256"],
                library_topology_sha=receipt.file_digest(library / "sidecar/topology/manifest.json")["sha256"],
            )
            raw = pl.read_parquet(e2e_raw)
            absent = "p_absent_norag" if "p_absent_norag" in raw.columns else "p_absent"
            raw.select(
                pl.col("qid").cast(pl.Int64),
                "ik14",
                pl.col("score").cast(pl.Float64).alias("e2e_score"),
                pl.col("score_norag").cast(pl.Float64).alias("e2e_norag"),
                pl.col(absent).cast(pl.Float64).alias("e2e_p_absent"),
            ).write_parquet(e2e_out)
            e2e_raw.unlink(missing_ok=True)
            torch.cuda.empty_cache()
            print(f"E2E v10.2 done in {time.monotonic()-t_e2e:.1f}s -> {e2e_out}", flush=True)

        summary = {
            "rows": cands.height,
            "queries": int(cands["qid"].n_unique()),
            "max_width": max_w,
            "wall_s": time.monotonic() - t0,
            "usage": scope.report(),
        }
        receipt.write(args.out / "manifest.json", summary)
        print("ALL DONE:", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
