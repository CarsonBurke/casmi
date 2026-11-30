"""ONE-SHOT zero-shot sealed H2 milestone evaluation for v8-release.

Requires explicit ``--lead-go`` authorization. Executes ONE single live FP16 pass over
``data/tmp/h2_zeroshot_eval_20261127/`` (zero-exposure CE-masked H2 split: 407 queries /
406 readable across H2-EnvedaExt, H2-ExtZeroCE, H2-MultiplexHeavy) and evaluates:
  - Exact literal shipped ``v7-fix`` (c2 + A' + F0 + slot_fill)
  - ``e0_all3_fast_lean`` (4-engine lean TTA: Fwd v4.0+bilat + Fwd v4.5 + E2E fast_v1 + TC-TTA)
  - ``e2_all3_prod_v5v3_fam`` (5-engine: + Forward-v5-Physics-v3 in fwd_family + E2E prod_v1)

Zero tuning, zero per-query error inspection, zero iteration.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

H2_EVAL_DIR = Path("/home/marvin/Documents/repositories/casmi/data/tmp/h2_zeroshot_eval_20261127")
H2_FROZEN_DIR = Path("/home/marvin/Documents/repositories/casmi/data/splits/h2_frozen_20261127")
V7FIX_BUNDLE = Path("/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-writer-c2-slotfill-safe")
PACKAGE_V7 = Path("/home/marvin/Documents/repositories/casmi/data/tmp/kaggle_c3_live_20261126/package-v7")
FWD45_CKPT = Path("/home/marvin/Documents/repositories/casmi/runs/forward/v45-hybrid-dag/ema_fixed.pt")
FWD5_CKPT = Path("/home/marvin/Documents/repositories/casmi/runs/forward/v5-physics-v3/ema_fixed.pt")
ABL_ROOT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/ablations")
OUT_DEFAULT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/h2_milestone")

POLICY = {
    "policy": "slot_fill",
    "weight": 2.0,
    "top": 500,
    "draws": 512,
    "insert": 50,
    "bias": -0.5,
}


def _require_lead_go(flag: bool) -> None:
    if not flag:
        raise SystemExit("Refusing to touch sealed H2 without explicit --lead-go flag.")


def cmd_v7fix_slots(out_dir: Path, workers: int) -> None:
    """Run exact literal shipped v7-fix (c2 + A' + F0 + slot_fill) on H2 shortlist_k128."""
    # Prepend pinned v7-fix writer runtime source (exact Kaggle contract)
    sys.path.insert(0, str(V7FIX_BUNDLE / "src"))
    from casmi import receipt, usage
    from casmi.aligned import serve
    from casmi.spectra import SpectrumStore
    from casmi.submit import top_answers

    v7_dir = out_dir / "v7fix"
    v7_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    sl = pl.read_parquet(H2_EVAL_DIR / "shortlist_k128.parquet")
    # Stage-2 score is v7-fix's ranked.parquet `score` column
    frame = sl.select(
        pl.col("qid").cast(pl.Int64),
        "ik14",
        "smiles",
        "formula",
        pl.col("stage2_score").cast(pl.Float64).alias("score"),
        pl.col("in_pubchem").cast(pl.Boolean),
        pl.col("in_coconut").cast(pl.Boolean),
        pl.col("in_lotus").cast(pl.Boolean),
        pl.col("generated").cast(pl.Boolean),
    )
    ranked_path = v7_dir / "ranked.parquet"
    frame.write_parquet(ranked_path)

    roster = pl.read_parquet(H2_EVAL_DIR / "iso_pack/queries.parquet").select(
        pl.col("qid").cast(pl.Int64),
        pl.col("spectra").cast(pl.List(pl.Int64)),
    )
    store = SpectrumStore(H2_EVAL_DIR / "test_store/spectra_store")
    fill = serve.SlotFill(V7FIX_BUNDLE / "aprime", V7FIX_BUNDLE / "slot_fill.json", V7FIX_BUNDLE / "f0/f0.pt")
    work = v7_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        answers, report = serve.served_answers(
            frame,
            roster,
            store,
            V7FIX_BUNDLE / "run",
            POLICY["policy"],
            POLICY["weight"],
            POLICY["top"],
            POLICY["draws"],
            POLICY["insert"],
            POLICY["bias"],
            work,
            workers,
            fill=fill,
        )
        answers.write_parquet(v7_dir / "v7fix_answers.parquet")
        top_answers(answers, "score", workers).write_parquet(v7_dir / "v7fix_top25.parquet")
        slot_src = work / "slot_fill.parquet"
        if not slot_src.is_file():
            raise FileNotFoundError(f"Expected {slot_src} from served_answers")
        pl.read_parquet(slot_src).write_parquet(v7_dir / "slot_fill.parquet")

    meta = {
        "format": "casmi-v8-release-h2-v7fix-v1",
        "queries": roster.height,
        "ranked_rows": frame.height,
        "slot_rows": pl.scan_parquet(v7_dir / "slot_fill.parquet").select(pl.len()).collect().item(),
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_available() else 0.0,
        "usage": scope.report(),
        "report": report,
    }
    receipt.write(v7_dir / "v7fix_receipt.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


def cmd_score_e2e_tc(out_dir: Path, workers: int) -> None:
    """Run live FP16 E2E-TTA (fast_v1 & prod_v1) + TreeCross-TTA on H2 iso_pack (51,498 rows, max_w=128)."""
    import casmi.device as precision
    from casmi import receipt, usage
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.isoformer.library_data import LibrarySidecar
    from casmi.isoformer.serve import score_packed
    from casmi.v8_unify.serve_engines import score_treecross_tta_live

    precision.amp_dtype = lambda _device=None: torch.float16
    configure_fp16()

    live_dir = out_dir / "live_scores"
    live_dir.mkdir(parents=True, exist_ok=True)
    eng_cfg = json.loads((PACKAGE_V7 / "engines.json").read_text())["engines"]
    lib_opts = json.loads((H2_EVAL_DIR / "live_library_opts.json").read_text())
    lib_opts = {
        "library_sidecar": Path(lib_opts["library_sidecar"]),
        "library_inputs": Path(lib_opts["library_inputs"]),
        "library_sha": str(lib_opts["library_sha"]),
        "library_topology_sha": str(lib_opts["library_topology_sha"]),
    }
    fp_dir = H2_EVAL_DIR / "shared_fp_sidecar"
    fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]
    mat_dir = H2_EVAL_DIR / "iso_pack"

    ls3 = pl.read_parquet(lib_opts["library_inputs"] / "lists_s3.parquet", columns=["qid", "ik14", "rank"]).sort(
        ["qid", "rank"]
    )
    raw_qid_dtype = pl.read_parquet_schema(mat_dir / "table.parquet")["qid"]
    slate_path = live_dir / "_e2e_slate_h2.parquet"
    ls3.select(pl.col("qid").cast(raw_qid_dtype), "ik14").write_parquet(slate_path)
    max_w = int(ls3.group_by("qid").len()["len"].max())

    tel: dict = {"queries": int(ls3["qid"].n_unique()), "rows": ls3.height, "max_width": max_w, "engines": {}}
    t0 = time.monotonic()
    with usage.Scope() as scope:
        for mode, fname in (("fast_v1", "e2e_tta_fast.parquet"), ("prod_v1", "e2e_tta_prod.parquet")):
            dst = live_dir / fname
            if dst.is_file():
                tel["engines"][f"e2e_{mode}"] = {"reused": True, "rows": pl.read_parquet(dst).height}
                print(f"  [H2 LIVE e2e_{mode}] reused", flush=True)
                continue
            raw_p = live_dir / f"_raw_e2e_{mode}.parquet"
            torch.cuda.reset_peak_memory_stats()
            rep = score_packed(
                PACKAGE_V7 / eng_cfg["e2e"]["bundle_relpath"],
                mat_dir,
                raw_p,
                slate=slate_path,
                backbone=PACKAGE_V7 / eng_cfg["e2e_backbone"]["bundle_relpath"],
                backbone_sha=eng_cfg["e2e_backbone"]["sha256"],
                allow_tuned_backbone=True,
                p_max_eval=256,
                max_candidates=max_w,
                max_units=1,
                workers=workers,
                compile_iso=False,
                graph_backbone=False,
                fp_sidecar=fp_dir,
                fp_sidecar_sha=fp_sha,
                also_norag=False,
                tta_mode=mode,
                **lib_opts,
            )
            eraw = pl.read_parquet(raw_p).with_columns(pl.col("qid").cast(pl.Int64))
            ecols = ["qid", "ik14", pl.col("score").cast(pl.Float64).alias("e2e_score")]
            if "p_absent" in eraw.columns:
                ecols.append(pl.col("p_absent").cast(pl.Float64).alias("e2e_p_absent"))
            eraw.select(ecols).write_parquet(dst)
            raw_p.unlink(missing_ok=True)
            tel["engines"][f"e2e_{mode}"] = {
                "wall_s": round(float(rep["wall_s"]), 2),
                "peak_vram_gib": round(float(rep["reserved_bytes"]) / 2**30, 3),
                "rows_scored": eraw.height,
                "nans": int(eraw["score"].is_nan().sum() + eraw["score"].is_null().sum()),
            }
            print(f"  [H2 LIVE e2e_{mode}] {tel['engines'][f'e2e_{mode}']}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        # TreeCross-TTA
        tc_dst = live_dir / "treecross_tta.parquet"
        if tc_dst.is_file():
            tel["engines"]["treecross_tta"] = {"reused": True, "rows": pl.read_parquet(tc_dst).height}
        else:
            tbl = pl.read_parquet(mat_dir / "table.parquet", columns=["qid", "ik14", "row", "formula", "ok"]).filter("ok").with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            mat_cands = tbl.sort("qid", "ik14")
            q_df = pl.read_parquet(mat_dir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            lib_obj = LibrarySidecar.open(
                lib_opts["library_sidecar"],
                lib_opts["library_inputs"],
                mat_dir / "spectra",
                mat_dir / "packed",
                donor_readout=True,
                flash_analog=True,
                topology=False,
            )
            tc_rag, tc_norag, tc_bi, rep_tc = score_treecross_tta_live(
                PACKAGE_V7 / eng_cfg["treecross"]["bundle_relpath"],
                mat_dir / "packed",
                mat_dir / "spectra",
                fp_dir,
                H2_EVAL_DIR / "test_store/spectra_store/adducts.txt",
                mat_cands,
                q_df,
                lib_obj,
                torch.device("cuda"),
                tta_enabled=True,
            )
            mat_cands.select("qid", "ik14").with_columns(
                tc_rag=pl.Series(tc_rag),
                tc_norag=pl.Series(tc_norag),
                tc_bi=pl.Series(tc_bi),
            ).write_parquet(tc_dst)
            tel["engines"]["treecross_tta"] = rep_tc
            print(f"  [H2 LIVE treecross_tta] {rep_tc}", flush=True)
            del lib_obj
            gc.collect()
            torch.cuda.empty_cache()

    slate_path.unlink(missing_ok=True)
    tel["total_wall_s"] = round(time.monotonic() - t0, 2)
    tel["usage"] = scope.report()
    receipt.write(live_dir / "e2e_tc_telemetry.json", tel)
    print(json.dumps(tel, indent=2), flush=True)


def cmd_score_fwd(out_dir: Path, workers: int, *, all_shortlist: bool = False, only: str | None = None) -> None:
    """Run live FP16 Forward-v4.0 TTA + bilat_log, Forward-v4.5 TTA, Forward-v5-v3 on H2."""
    import casmi.device as precision
    import casmi.forward.cascade as fwd_cascade
    from casmi import receipt, usage
    from casmi.spectra import SpectrumStore
    from casmi.v8_unify.serve_engines import (
        score_forward_tta_live,
        score_forward_v5_live,
        select_top64_union,
    )

    precision.amp_dtype = lambda _device=None: torch.float16
    fwd_cascade._can_flex_cascade = lambda *_a, **_kw: False
    fwd_cascade._can_flex_dag = lambda *_a, **_kw: False

    v7_dir = out_dir / "v7fix"
    live_dir = out_dir / "live_scores"
    live_dir.mkdir(parents=True, exist_ok=True)

    if all_shortlist or not (v7_dir / "slot_fill.parquet").is_file():
        slate_cands = (
            pl.read_parquet(H2_EVAL_DIR / "shortlist_k128.parquet", columns=["qid", "ik14", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"], maintain_order=True)
            .sort("qid", "ik14")
        )
    else:
        slots = pl.read_parquet(v7_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        ranked = pl.read_parquet(v7_dir / "ranked.parquet", columns=["qid", "ik14", "score"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        slots = slots.join(
            ranked.rename({"score": "s2"}), on=["qid", "ik14"], how="left", validate="m:1"
        )
        slate_cands = select_top64_union(slots, k=64)
    q_df = pl.read_parquet(H2_EVAL_DIR / "iso_pack/queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    q_to_spectra = {int(r["qid"]): [int(s) for s in r["spectra"]] for r in q_df.iter_rows(named=True)}
    spectra_store = SpectrumStore(H2_EVAL_DIR / "test_store/spectra_store")
    eng_cfg = json.loads((PACKAGE_V7 / "engines.json").read_text())["engines"]
    fwd40_ckpt = PACKAGE_V7 / eng_cfg["forward"]["bundle_relpath"]

    tel: dict = {
        "queries": int(slate_cands["qid"].n_unique()),
        "union_rows": slate_cands.height,
        "rows_per_query": round(slate_cands.height / max(slate_cands["qid"].n_unique(), 1), 2),
        "engines": {},
    }
    t0 = time.monotonic()
    dev = torch.device("cuda")
    want = {only} if only else {"v40", "v45", "v5"}
    with usage.Scope() as scope:
        if "v40" in want:
            p40 = live_dir / "forward_v4_0_tta.parquet"
            if p40.is_file():
                tel["engines"]["forward_v4_0_tta"] = {"reused": True, "rows": pl.read_parquet(p40).height}
            else:
                tta40, stk40, unm40, rep40 = score_forward_tta_live(
                    fwd40_ckpt, slate_cands, q_to_spectra, spectra_store, dev, torch.float16, workers, with_bilat=True
                )
                assert unm40 is not None
                slate_cands.select("qid", "ik14").with_columns(
                    fwd40_tta_ll=pl.Series(tta40),
                    fwd40_stock_ll=pl.Series(stk40),
                    fwd40_ll=pl.Series(tta40),
                    fwd40_unm_sum=pl.Series(unm40),
                ).write_parquet(p40)
                tel["engines"]["forward_v4_0_tta"] = rep40
                print(f"  [H2 LIVE forward_v4_0_tta] {rep40}", flush=True)

        if "v45" in want:
            p45 = live_dir / "forward_v4_5_tta.parquet"
            if p45.is_file():
                tel["engines"]["forward_v4_5_tta"] = {"reused": True, "rows": pl.read_parquet(p45).height}
            else:
                tta45, stk45, _, rep45 = score_forward_tta_live(
                    FWD45_CKPT, slate_cands, q_to_spectra, spectra_store, dev, torch.float16, workers, with_bilat=False
                )
                slate_cands.select("qid", "ik14").with_columns(
                    fwd45_tta_ll=pl.Series(tta45),
                    fwd45_stock_ll=pl.Series(stk45),
                    fwd45_ll=pl.Series(tta45),
                ).write_parquet(p45)
                tel["engines"]["forward_v4_5_tta"] = rep45
                print(f"  [H2 LIVE forward_v4_5_tta] {rep45}", flush=True)

        if "v5" in want:
            p5 = live_dir / "forward_v5.parquet"
            if p5.is_file():
                tel["engines"]["forward_v5"] = {"reused": True, "rows": pl.read_parquet(p5).height}
            else:
                ll5, rep5 = score_forward_v5_live(
                    FWD5_CKPT, slate_cands, q_to_spectra, spectra_store, dev, torch.float16, workers
                )
                slate_cands.select("qid", "ik14").with_columns(fwd5_ll=pl.Series(ll5)).write_parquet(p5)
                tel["engines"]["forward_v5"] = rep5
                print(f"  [H2 LIVE forward_v5] {rep5}", flush=True)

    tel["total_wall_s"] = round(time.monotonic() - t0, 2)
    tel["usage"] = scope.report()
    tel_name = f"fwd_{only}_telemetry.json" if only else "fwd_telemetry.json"
    receipt.write(live_dir / tel_name, tel)
    print(json.dumps(tel, indent=2), flush=True)


def _paired_family_bootstrap(
    qdf: pl.DataFrame, arm_col: str, base_col: str, n_boot: int = 10_000, seed: int = 20261129
) -> dict:
    a = qdf[arm_col].to_numpy().astype(np.float64)
    b = qdf[base_col].to_numpy().astype(np.float64)
    d = a - b
    fams = qdf["family"].to_numpy()
    _, inv = np.unique(fams, return_inverse=True)
    n_f = int(inv.max()) + 1
    fam_sum = np.bincount(inv, weights=d, minlength=n_f)
    fam_cnt = np.bincount(inv, minlength=n_f).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    boots = fam_sum[idx].sum(axis=1) / fam_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "queries": int(len(a)),
        "families": n_f,
        "base": round(float(b.mean()), 5),
        "arm": round(float(a.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0 or hi < 0),
        "rescues": int((d > 1e-12).sum()),
        "harms": int((d < -1e-12).sum()),
        "head_gained": int(((a >= 1.0 - 1e-12) & (b < 1.0 - 1e-12)).sum()),
        "head_lost": int(((b >= 1.0 - 1e-12) & (a < 1.0 - 1e-12)).sum()),
    }


def cmd_eval_once(out_dir: Path, workers: int) -> None:
    """ONE-SHOT zero-shot evaluation of exact v7-fix vs e0_all3_fast_lean vs e2_all3_prod_v5v3_fam on H2."""
    from casmi import receipt
    from casmi.absent import slotfill
    from casmi.metric import metric_key
    from casmi.submit import top_answers
    from casmi.v8_unify.decision import load_bundle, score_bundle
    from casmi.v8_unify.plugins import EnginePlugin
    from casmi.v8_unify.replay import _attach_served_formula_and_s2

    v7_dir = out_dir / "v7fix"
    live_dir = out_dir / "live_scores"
    ev_dir = out_dir / "eval"
    ev_dir.mkdir(parents=True, exist_ok=True)

    # Prepare base slots exactly like serve_v8_on_v7fix.prepare_v7fix_slots (bypassing sealed guard with lead GO)
    slots_raw = pl.read_parquet(v7_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    ranked = pl.read_parquet(v7_dir / "ranked.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    served_formulas = (
        ranked.with_columns(pl.col("score").cast(pl.Float64).fill_nan(None).alias("__s_sort"))
        .group_by("qid")
        .agg(pl.col("formula").sort_by("__s_sort", "ik14", descending=[True, False], nulls_last=True).first())
    )
    listed_meta = (
        ranked.select("qid", "ik14", "formula", pl.col("score").cast(pl.Float64).alias("s2"))
        .join(slots_raw.filter(~pl.col("written")).select("qid", "ik14"), on=["qid", "ik14"], how="semi")
    )
    slots_base = _attach_served_formula_and_s2(slots_raw, listed_meta, served_formulas).with_columns(
        in_library=pl.lit(False)
    )
    sf_weights = slotfill.Weights.load(V7FIX_BUNDLE / "slot_fill.json")

    # 1. Exact literal v7-fix top25
    v7_top25_path = v7_dir / "v7fix_top25.parquet"

    # 2. Score e0_all3_fast_lean and e2_all3_prod_v5v3_fam from the single live FP16 pass
    common_fwd = [
        EnginePlugin(
            "live_fwd40",
            (live_dir / "forward_v4_0_tta.parquet",),
            {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_ll": "fwd40_ll", "fwd40_unm_sum": "fwd40_unm_sum"},
        ),
        EnginePlugin(
            "live_fwd45",
            (live_dir / "forward_v4_5_tta.parquet",),
            {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
        ),
        EnginePlugin(
            "live_tc",
            (live_dir / "treecross_tta.parquet",),
            {"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
        ),
    ]
    arm_configs = {
        "e0_all3_fast_lean": (
            ABL_ROOT / "e0_all3_fast_lean/model_bundle.json",
            common_fwd
            + [
                EnginePlugin(
                    "live_e2e_fast",
                    (live_dir / "e2e_tta_fast.parquet",),
                    {"e2e_score": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                )
            ],
        ),
        "e2_all3_prod_v5v3_fam": (
            ABL_ROOT / "e2_all3_prod_v5v3_fam/model_bundle.json",
            common_fwd
            + [
                EnginePlugin("live_fwd5", (live_dir / "forward_v5.parquet",), {"fwd5_ll": "fwd5_ll"}),
                EnginePlugin(
                    "live_e2e_prod",
                    (live_dir / "e2e_tta_prod.parquet",),
                    {"e2e_score": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                ),
            ],
        ),
    }

    # Restrict live plugin attachments to exact top-64 union (100% production serve_v8_on_v7fix parity!)
    from casmi.v8_unify.serve_engines import select_top64_union
    top64_keys = select_top64_union(slots_base, k=64).select("qid", "ik14")
    arm_top25: dict[str, Path] = {"v7fix": v7_top25_path}
    arm_diags: dict[str, dict] = {}
    for arm_name, (bundle_p, plugs) in arm_configs.items():
        t_d = time.monotonic()
        bundle = load_bundle(bundle_p)
        enriched = slots_base.clone()
        for p in plugs:
            df_p = pl.read_parquet(p.paths[0]).with_columns(pl.col("qid").cast(pl.Int64))
            df_p = df_p.join(top64_keys, on=["qid", "ik14"], how="semi")
            sel = ["qid", "ik14"] + [pl.col(src).cast(pl.Float64).alias(dst) for src, dst in p.column_map.items() if src in df_p.columns]
            df_p = df_p.select(sel)
            drop_cols = [c for c in df_p.columns if c not in ("qid", "ik14") and c in enriched.columns]
            if drop_cols:
                enriched = enriched.drop(drop_cols)
            enriched = enriched.join(df_p, on=["qid", "ik14"], how="left", validate="m:1")
        scores, diag = score_bundle(enriched, bundle, sf_weights, arm="arm2")
        n_nan = int(np.isnan(scores).sum() + np.isinf(scores).sum())
        if n_nan != 0:
            raise RuntimeError(f"{arm_name} produced {n_nan} non-finite scores on H2!")
        ans = enriched.select("qid", "ik14", "smiles").with_columns(score=pl.Series(scores, dtype=pl.Float64))
        t25 = top_answers(ans, "score", workers)
        p_t25 = ev_dir / f"{arm_name}_top25.parquet"
        t25.write_parquet(p_t25)
        arm_top25[arm_name] = p_t25
        arm_diags[arm_name] = {"decision_s": round(time.monotonic() - t_d, 2), "nan_scores": n_nan, "diag": diag}

    # Evaluate exact competition distinct metric_key MRR@25 on ALL 407 H2 queries (406 readable + 1 unreadable at RR=0)
    q_all = pl.read_parquet(H2_EVAL_DIR / "queries.parquet", columns=["qid", "key", "stratum", "family"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    mk_cache: dict[str, str | None] = {}

    def rr_per_query(t25_p: Path) -> tuple[pl.DataFrame, int]:
        t25 = pl.read_parquet(t25_p).with_columns(pl.col("qid").cast(pl.Int64)).explode("smiles")
        t25 = t25.with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
        for s in t25["smiles"].unique().to_list():
            if s is not None and s not in mk_cache:
                mk_cache[s] = metric_key(s)
        t25 = t25.with_columns(mk=pl.col("smiles").replace_strict(mk_cache, default=None))
        dup = int(t25.group_by("qid").agg((pl.col("mk").n_unique() < pl.len()).alias("d"))["d"].sum())
        j = t25.join(q_all.select("qid", "key"), on="qid", how="left")
        rr = (
            j.with_columns(hit=(pl.col("mk") == pl.col("key")))
            .group_by("qid")
            .agg(
                pl.when(pl.col("hit").any())
                .then(1.0 / pl.col("rank").filter(pl.col("hit")).min())
                .otherwise(0.0)
                .alias("rr")
            )
        )
        return rr, dup

    qdf = q_all.clone()
    dup_counts: dict[str, int] = {}
    for arm_name, p_t25 in arm_top25.items():
        rr, dup = rr_per_query(p_t25)
        dup_counts[arm_name] = dup
        qdf = qdf.join(rr.rename({"rr": f"rr_{arm_name}"}), on="qid", how="left").with_columns(
            pl.col(f"rr_{arm_name}").fill_null(0.0)
        )

    readable_qids = set(pl.read_parquet(H2_EVAL_DIR / "iso_pack/queries.parquet")["qid"].to_list())
    qdf_read = qdf.filter(pl.col("qid").is_in(sorted(readable_qids)))

    results: dict = {
        "format": "casmi-v8-release-h2-oneshot-milestone-v1",
        "policy": "ONE-SHOT zero-shot sealed H2 milestone read; zero tuning / zero error inspection / zero iteration",
        "dup_metric_keys": dup_counts,
        "arm_diags": arm_diags,
        "comparisons": {},
    }
    for arm_name in ("e0_all3_fast_lean", "e2_all3_prod_v5v3_fam"):
        comp = {
            "all_407": _paired_family_bootstrap(qdf, f"rr_{arm_name}", "rr_v7fix"),
            "readable_406": _paired_family_bootstrap(qdf_read, f"rr_{arm_name}", "rr_v7fix"),
            "by_stratum": {},
        }
        for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy"):
            sub = qdf.filter(pl.col("stratum") == st)
            comp["by_stratum"][st] = _paired_family_bootstrap(sub, f"rr_{arm_name}", "rr_v7fix")
        results["comparisons"][f"{arm_name}_vs_v7fix"] = comp

    results["comparisons"]["e2_vs_e0"] = {
        "all_407": _paired_family_bootstrap(qdf, "rr_e2_all3_prod_v5v3_fam", "rr_e0_all3_fast_lean"),
        "by_stratum": {
            st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_e2_all3_prod_v5v3_fam", "rr_e0_all3_fast_lean")
            for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
        },
    }

    receipt.write(ev_dir / "h2_milestone_report.json", results)
    print(json.dumps(results, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("v7fix-slots", "score-e2e-tc", "score-fwd", "eval-once"))
    ap.add_argument("--lead-go", action="store_true", help="Required explicit lead GO token for sealed H2")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--all-shortlist", action="store_true")
    ap.add_argument("--only", choices=("v40", "v45", "v5"), default=None)
    args = ap.parse_args()
    _require_lead_go(args.lead_go)
    if args.cmd == "v7fix-slots":
        cmd_v7fix_slots(args.out, args.workers)
    elif args.cmd == "score-e2e-tc":
        cmd_score_e2e_tc(args.out, args.workers)
    elif args.cmd == "score-fwd":
        cmd_score_fwd(args.out, args.workers, all_shortlist=args.all_shortlist, only=args.only)
    elif args.cmd == "eval-once":
        cmd_eval_once(args.out, args.workers)


if __name__ == "__main__":
    main()
