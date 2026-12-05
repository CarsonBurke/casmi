"""Decoupled 4-Phase High-Utilization Arm C Live Eval (`v14-specworld-clean-issuer`).

Eliminates GPU-lease idling during CPU Modular NP assembly & RDKit rendering:
  1. `--phase gpu_gen` (SHORT GPU job, ~3-5 min total across ALL 4 panels):
     - Loads each GPU model ONCE across `w1_c3np (97q)`, `z_np (204q)`, `h1 (154q)`, `np500_100q (100q)`:
       `SpecEmbed-v2` -> `IsoRefine v2` -> `SpecGen v4` -> `SpecEmbed-v3` dual-bank (`library_open_v2` +
       `404.6k V4+H2-clean DistillStore` polarity-matched `-0.04`) -> **`GraphCompletionDecoder v3`**
       (`runs/specworld/gc_real_distill_v3/best.pt`, `sample_graph_completion_gpu_only`, ZERO RDKit on GPU!).
     - Writes compact raw artifacts to `<out-dir>/raw_gen/` and releases GPU IMMEDIATELY.
  2. `--phase cpu_finalize` (`cpujob --mem 12G --threads 6`, 0 GPU):
     - Runs `Modular NP v2` on CPU (`filter_outputs_by_exclude=False`, strict donor masking),
     - Runs `finalize_graph_completion_cpu` (parallel `forkserver` RDKit render + Morgan2-2048 + `metric_key` dedupe),
     - Unions 3-way + `GC v3` into `<out-dir>/p2_union_<panel>.parquet` + writes gated Stage-A top-40 DB/incumbent
       tables `<out-dir>/stagea_top40_<panel>.parquet` for `SpecUni v29 norag`.
  3. `--phase gpu_score` (SHORT GPU job, ~2-3 min total across ALL 4 panels):
     - Scores BOTH `stagea_top40_<panel>.parquet` AND `p2_union_<panel>.parquet` with **100% RAG-free pairwise
       pure physics**: `SpecUni v29 norag` + `Fwd5-LCE` + `Fwd6b-LCE` + `Fwd4.5` (plus `z_np` DB decoys!).
     - Writes `<out-dir>/p2_scored_<panel>.parquet` & `<out-dir>/stagea_su29_<panel>.parquet` and releases GPU IMMEDIATELY.
  4. `--phase cpu_eval` (`cpujob --mem 10G --threads 4`, 0 GPU):
     - Evaluates ALL 4 panels (`W1 C3/np DB-only & Full`, `z_np DB-decoys & Empty-DB`, `H1 154q`, `NP500 100q`)
       with `Top25DisplacementPolicy` (Calibrated Bayes-Posterior Slot Merge) and paired 5,000-draw family bootstrap CIs,
       writing `<out-dir>/arm_c_live_report.json`.

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, `force_fp16=True`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library_open_v2").exists() else _REPO_ROOT.parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import casmi.device as precision  # noqa: E402
import casmi.forward.cascade as fwd_cascade  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint  # noqa: E402
from casmi.generate.donor_retriever import DonorEmbeddingBank, load_donor_retriever  # noqa: E402
from casmi.generate.modular_np import ModularNPIndex  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.gc_serve import (  # noqa: E402
    GraphCompletionServeConfig,
    finalize_graph_completion_cpu,
    retrieve_specembed_cross_donors_live,
    sample_graph_completion_gpu_only,
)
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import load_bundle, score_bundle  # noqa: E402
from casmi.v8_unify.displacement import (  # noqa: E402
    SRC_GC_V2,
    SRC_PASS2_C3,
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
    compute_clean_c3_gate_features,
    predict_clean_c3_gate,
)
from casmi.v8_unify.pass2_clean import (  # noqa: E402
    anchor_pass2_pure_physics,
    score_pass2_pure_physics_live,
    score_specuni_norag_smiles_live,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
    resolve_metric_keys,
)
from casmi.v10_native.specgen_serve import (  # noqa: E402
    BlindFormulaPlanConfig,
    IsoRefineServeConfig,
    ModularNPServeConfig,
    SpecGenServeConfig,
    assemble_modular_np_v2_blind,
    build_specgen_acquired_from_store,
    can_reuse_specgen_acquired,
    decode_isorefine_v2_blind,
    decode_specgen_v4_blind,
    extract_isorefine_pass1_seeds,
    load_isorefine_v2_bundle,
    load_specgen_v4_bundle,
    plan_blind_formula_targets,
    union_pass2_written_candidates,
)
from casmi.writer.specgen_v4 import SpecEmbedDonorStore  # noqa: E402
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import _v8_e0_plugins  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)

MAIN = _DATA_ROOT
C1_OPEN2_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"
FWD5_CKPT = MAIN / "runs/forward/v5_10x_zeroce/ema_best.pt"
FWD6B_CKPT = MAIN / "runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt"
FWD45_CKPT = MAIN / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
SPECUNI_V29_CKPT = MAIN / "runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt"
SPECUNI_TRUNK_CKPT = MAIN / "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt"
SPECEMBED_V2_CKPT = MAIN / "runs/analogs/specembed_ann_v2/best.pt"
SPECEMBED_V3_CKPT = MAIN / "runs/analogs/specembed_ann_v3/best.pt"
SPECEMBED_V3_CACHE = DATA / "cache/specembed_ann_v3_library_open_v2"
DISTILL_SE3_CACHE = DATA / "cache/specembed_ann_v3_distill_coconut_lotus_v4h2clean"
LIB_OPEN_STRUCTS = DATA / "library_open_v2/structures.parquet"
DB_STRUCTURES = DATA / "db/structures.parquet"
SPECGEN_V4_CKPT = MAIN / "runs/specgen/v4_analog_maxrl/best.pt"
SPECGEN_V4_DONOR_STORE = DATA / "cache/specgen_v4_donor_store_v4clean"
ISOREFINE_V2_CKPT = MAIN / "runs/isorefine/v2_cotrain_ls0/best.pt"
MODULAR_NP_CKPT = MAIN / "runs/modular_np/donor_retriever_v1/best.pt"
MODULAR_NP_BANK_V4CLEAN = DATA / "tmp/modular_np_v2_20261204/donor_bank_v4clean"
MODULAR_NP_BANK_MASKED = DATA / "tmp/modular_np_v2_20261204/donor_bank_masked"
GC_V3_CKPT = MAIN / "runs/specworld/gc_real_distill_v3/best.pt"
FH_ZNP_PARQUET = DATA / "tmp/modular_np_v2_20261204/fh_blind_454q.parquet"
ZNP_RECORDS_JSON = DATA / "tmp/isorefine_v2_20261204/eval/prep/znp_records.json"

STAGE_B_COLS = [
    "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
    "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
    "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
    "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
    "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
]


def _setup_fp16() -> None:
    configure_fp16()
    precision.amp_dtype = lambda _device=None: torch.float16
    precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    fwd_cascade._can_flex_cascade = lambda _dev: False
    if hasattr(fwd_cascade, "_can_flex_dag"):
        fwd_cascade._can_flex_dag = lambda _dev: False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(False)


def _fh_top2_dict(fh_df: pl.DataFrame) -> dict[int, list[tuple[str, float]]]:
    out: dict[int, list[tuple[str, float]]] = {}
    if fh_df.is_empty():
        return out
    for qv, fv, pr in fh_df.sort(["qid", "fh_rank"]).select("qid", "formula", "fh_prob").iter_rows():
        qi = int(qv)
        lst = out.setdefault(qi, [])
        if len(lst) < 2 and fv and all(f != fv for f, _ in lst):
            lst.append((str(fv), float(pr)))
    return out


def _attach_fh_gap_col(df: pl.DataFrame, fh_df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty() or fh_df.is_empty():
        return df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("fh_gap"))
    fh = fh_df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
        pl.col("fh_logp").cast(pl.Float64).fill_nan(None),
    )
    top_fh = fh.group_by("qid").agg(pl.col("fh_logp").max().alias("__fh_top"))
    fh_g = (
        fh.join(top_fh, on="qid", how="left")
        .with_columns((pl.col("fh_logp") - pl.col("__fh_top")).clip(-4.0, 0.0).fill_null(-4.0).alias("fh_gap"))
        .group_by(["qid", "formula"])
        .agg(pl.col("fh_gap").max())
    )
    base = df.drop("fh_gap") if "fh_gap" in df.columns else df
    return (
        base.with_columns(pl.col("qid").cast(pl.Int64))
        .join(fh_g, on=["qid", "formula"], how="left", maintain_order="left")
        .with_columns(pl.col("fh_gap").fill_null(-2.0).cast(pl.Float64))
    )


def _load_panel_context(
    panel_name: str,
    v13_bundle: Any,
    sf_w: slotfill.Weights,
    pol_base: Top25DisplacementConfig,
    v4_blocked: set[str],
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Load panel metadata, gated qids, seeds, FH predictions, and SpectrumStore cleanly on CPU."""
    ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")

    def _prep_v13(df_sl: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, dict, pl.DataFrame]:
        sc, diag = score_bundle(df_sl, v13_bundle, sf_w, arm="arm2")
        mod, sc1b, _, _ = v13_bundle.arm1_within_formula.apply_to_slots(
            df_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
        )
        u_m = mod["__u_member"].fill_null(0.0).to_numpy() if "__u_member" in mod.columns else sc1b
        is_m = (df_sl["member"].fill_null(False) & ~df_sl["written"].fill_null(False)).to_numpy()
        db_df = df_sl.filter(pl.Series(is_m))
        db_anc, _ = anchor_pass2_pure_physics(db_df, db_df.head(0)) if not db_df.is_empty() else (db_df, db_df)
        return sc, u_m, diag, db_anc

    def _seeds_from_db(db_anc: pl.DataFrame) -> tuple[dict[int, list[str]], dict[int, set[str]], dict[str, str]]:
        km_l = resolve_metric_keys(db_anc["smiles"].unique().to_list() if not db_anc.is_empty() else [], {}, workers=workers)
        seeds: dict[int, list[str]] = {}
        excl: dict[int, set[str]] = {}
        if not db_anc.is_empty():
            for qv, sm in (
                db_anc.sort(["qid", "p2_phys_score"], descending=[False, True], nulls_last=True)
                .select("qid", "smiles")
                .iter_rows()
            ):
                qi = int(qv)
                if sm:
                    if len(seeds.setdefault(qi, [])) < 4 and sm not in seeds[qi]:
                        seeds[qi].append(sm)
                    mk = km_l.get(sm, "")
                    if mk:
                        excl.setdefault(qi, set()).add(mk)
        return seeds, excl, km_l

    if panel_name == "w1_c3np":
        w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        if any(c in w1_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            w1_p.slots = w1_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in w1_p.slots.columns])
        own = w1_p.owners.filter((pl.col("cls") == "C3") & (pl.col("pool") == "np")).sort("qid")
        q97 = own["qid"].to_list()
        w1_sl = _attach_extra_upgraded(
            w1_p.slots.filter(pl.col("qid").is_in(q97)),
            e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet",
            tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
            iso_path=ev_ep1 / "w1_isodiff.parquet",
        )
        s97_full = _mask_scores_to_union64(w1_sl, STAGE_B_COLS)
        s97_db = s97_full.filter(pl.col("member") & ~pl.col("written"))
        c1_df = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "w1_open2_xpol_v4_c1_scores.parquet")).filter(pl.col("bag_id").is_in(q97))
        fh_df = pl.read_parquet(check_unsealed(V11_CACHE / "fh_w1.parquet")).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(q97))
        qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(q97))
        qst = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        sc_db, um_db, diag_db, db_anc = _prep_v13(s97_db)
        sc_full, um_full, diag_full, _ = _prep_v13(s97_full)
        qdb = compute_clean_c3_gate_features(s97_db, sc_db, c1_df=c1_df, u_member_scores=um_db)
        gated_all, _, gtel_all = predict_clean_c3_gate(qdb, pol_base, all_qids=q97, max_frac_override=1.0)
        gated_40, _, gtel_40 = predict_clean_c3_gate(qdb, pol_base, all_qids=q97, max_frac_override=0.40)
        seeds, excl_mk, km = _seeds_from_db(db_anc)
        excl_global = v4_blocked | set(own["truth_key"].drop_nulls().to_list())
        return {
            "name": "w1_c3np",
            "owners": own,
            "slots_db": s97_db, "sc_db": sc_db, "um_db": um_db, "diag_db": diag_db,
            "slots_full": s97_full, "sc_full": sc_full, "um_full": um_full, "diag_full": diag_full,
            "c1_df": c1_df, "fh_df": fh_df, "qdf": qdf, "qst": qst,
            "db_anc": db_anc, "gated_qids": gated_all, "gated_full_qids": gated_40,
            "gate_tel": gtel_all, "gate_tel_full": gtel_40,
            "empty_db_qids": {int(q) for q in q97 if int(q) not in excl_mk},
            "seeds": seeds, "excl_mk": excl_mk, "km": km,
            "global_exclude_keys": excl_global, "per_qid_exclude_keys": None,
            "modular_v4_clean": True,
        }

    if panel_name == "z_np":
        znp_recs = json.loads(check_unsealed(ZNP_RECORDS_JSON).read_text())
        q204 = [int(r["qid"]) for r in znp_recs]
        fh_df = pl.read_parquet(check_unsealed(FH_ZNP_PARQUET)).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(q204))
        qdf = pl.DataFrame(
            {
                "qid": pl.Series(q204, dtype=pl.Int64),
                "spectra": [[int(s) for s in r["raw_spectra"]] for r in znp_recs],
            }
        )
        qst = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        own = pl.DataFrame(
            {
                "qid": pl.Series(q204, dtype=pl.Int64),
                "truth_key": [str(r["truth_key"]) for r in znp_recs],
                "family": [str(r["truth_key"])[:14] for r in znp_recs],
                "is_heavy_500": [bool(r.get("is_heavy_500", False)) for r in znp_recs],
            }
        )
        all_seed_sm = sorted({s for r in znp_recs for s in r.get("seed_smiles", [])[:16] if s})
        km = resolve_metric_keys(all_seed_sm, {}, workers=workers)
        seeds: dict[int, list[str]] = {}
        excl_mk: dict[int, set[str]] = {}
        per_q_excl: dict[int, set[str]] = {}
        z_db_rows: list[dict[str, Any]] = []
        fh_top1 = {q: v[0][0] for q, v in _fh_top2_dict(fh_df).items() if v}
        for r in znp_recs:
            qi = int(r["qid"])
            tk = str(r["truth_key"])
            per_q_excl[qi] = {tk, str(r.get("ik14", tk))[:14]}
            sm_list = [s for s in r.get("seed_smiles", [])[:16] if s and km.get(s, "") != tk]
            seeds[qi] = sm_list[:4]
            excl_mk[qi] = {km[s] for s in sm_list if s in km}
            for sm in sm_list:
                mk = km.get(sm, "")
                if mk:
                    z_db_rows.append(
                        {
                            "qid": qi, "ik14": mk[:14], "metric_key": mk, "smiles": sm,
                            "formula": fh_top1.get(qi, str(r.get("formula", ""))),
                            "member": True, "written": False, "generated": False,
                            "s2": 0.0, "e2e_p_absent": 0.85, "p2_phys_score": 0.0,
                        }
                    )
        z_db_slots = pl.DataFrame(z_db_rows) if z_db_rows else pl.DataFrame(
            schema={"qid": pl.Int64, "ik14": pl.String, "metric_key": pl.String, "smiles": pl.String, "formula": pl.String, "member": pl.Boolean, "written": pl.Boolean, "generated": pl.Boolean, "s2": pl.Float64, "e2e_p_absent": pl.Float64, "p2_phys_score": pl.Float64}
        )
        return {
            "name": "z_np",
            "owners": own,
            "z_db_slots": z_db_slots,
            "c1_df": None, "fh_df": fh_df, "qdf": qdf, "qst": qst,
            "db_anc": z_db_slots, "gated_qids": q204, "gate_tel": {"n_total": len(q204), "n_gated": len(q204)},
            "empty_db_qids": set(q204) - set(z_db_slots["qid"].unique().to_list()),
            "seeds": seeds, "excl_mk": excl_mk, "km": km,
            "global_exclude_keys": None, "per_qid_exclude_keys": per_q_excl,
            "modular_v4_clean": False,
        }

    if panel_name == "h1":
        h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        if any(c in h1_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            h1_p.slots = h1_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in h1_p.slots.columns])
        h1_sl = _attach_extra_upgraded(
            h1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
            e2ev2_step_path=None,
            tcv3_path=V11_CACHE / "tcv3_h1.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
            iso_path=ev_ep1 / "h1_isodiff.parquet",
        )
        h1_u64 = _mask_scores_to_union64(h1_sl, STAGE_B_COLS)
        c1_df = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "h1_open2_v4_c1_scores.parquet"))
        fh_df = pl.read_parquet(check_unsealed(V11_CACHE / "fh_h1.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        qst = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        sc, um, diag, db_anc = _prep_v13(h1_u64)
        qdb = compute_clean_c3_gate_features(h1_u64, sc, c1_df=c1_df, u_member_scores=um)
        gated, _, gtel = predict_clean_c3_gate(qdb, pol_base, all_qids=h1_p.owners["qid"].to_list(), max_frac_override=0.40)
        seeds, excl_mk, km = _seeds_from_db(db_anc)
        excl_global = v4_blocked | set(h1_p.owners["truth_key"].drop_nulls().to_list())
        return {
            "name": "h1",
            "owners": h1_p.owners,
            "slots_full": h1_u64, "sc_full": sc, "um_full": um, "diag_full": diag,
            "c1_df": c1_df, "fh_df": fh_df, "qdf": qdf, "qst": qst,
            "db_anc": db_anc, "gated_qids": gated, "gate_tel": gtel,
            "empty_db_qids": {int(q) for q in h1_p.owners["qid"].to_list() if int(q) not in excl_mk},
            "seeds": seeds, "excl_mk": excl_mk, "km": km,
            "global_exclude_keys": excl_global, "per_qid_exclude_keys": None,
            "modular_v4_clean": True,
        }

    if panel_name == "np500_100q":
        np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        if any(c in np_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            np_p.slots = np_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in np_p.slots.columns])
        np_own_all = np_p.owners.sort("qid")
        q100 = np_own_all["qid"].to_list()[::5][:100]
        np_own = np_own_all.filter(pl.col("qid").is_in(q100)).sort("qid")
        np_sl = _attach_extra_upgraded(
            np_p.slots.filter(pl.col("qid").is_in(q100)),
            e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet",
            tcv3_path=V11_CACHE / "tcv3_np500.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
            iso_path=ev_ep1 / "np500_isodiff.parquet",
        )
        np_u64 = _mask_scores_to_union64(np_sl, STAGE_B_COLS)
        c1_df = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "np500_open2_v4_c1_scores.parquet")).filter(pl.col("bag_id").is_in(q100))
        fh_df = pl.read_parquet(check_unsealed(V11_CACHE / "fh_np500.parquet")).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(q100))
        qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(q100))
        qst = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        sc, um, diag, db_anc = _prep_v13(np_u64)
        qdb = compute_clean_c3_gate_features(np_u64, sc, c1_df=c1_df, u_member_scores=um)
        gated, _, gtel = predict_clean_c3_gate(qdb, pol_base, all_qids=q100, max_frac_override=0.40)
        seeds, excl_mk, km = _seeds_from_db(db_anc)
        excl_global = v4_blocked | set(np_own["truth_key"].drop_nulls().to_list())
        return {
            "name": "np500_100q",
            "owners": np_own,
            "slots_full": np_u64, "sc_full": sc, "um_full": um, "diag_full": diag,
            "c1_df": c1_df, "fh_df": fh_df, "qdf": qdf, "qst": qst,
            "db_anc": db_anc, "gated_qids": gated, "gate_tel": gtel,
            "empty_db_qids": {int(q) for q in q100 if int(q) not in excl_mk},
            "seeds": seeds, "excl_mk": excl_mk, "km": km,
            "global_exclude_keys": excl_global, "per_qid_exclude_keys": None,
            "modular_v4_clean": True,
        }

    raise ValueError(f"Unknown panel: {panel_name}")


def _phase_gpu_gen(
    ctxs: list[dict[str, Any]],
    raw_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Phase 1 (PURE GPU): Load each neural generator ONCE across all 4 panels; ZERO CPU Modular NP or RDKit render!"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tel: dict[str, Any] = {"panels": {}, "engines": {}}

    # Pre-plan targets & SpecEmbed-v2 query embeddings across all panels
    t_se2 = time.monotonic()
    se2_model, _ = load_specembed_checkpoint(check_unsealed(SPECEMBED_V2_CKPT), device)
    q_emb_by_panel: dict[str, dict[int, np.ndarray]] = {}
    targets_by_panel: dict[str, list[Any]] = {}
    for ctx in ctxs:
        pn = ctx["name"]
        gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
        z_q_t, z_qids, _ = encode_query_bags_specembed(se2_model, gated_pq, ctx["qst"], device, use_fp16=True)
        z_q_np = z_q_t.float().cpu().numpy()
        q_emb_by_panel[pn] = {int(q): z_q_np[i] for i, q in enumerate(z_qids.tolist())}
        targs, pstats = plan_blind_formula_targets(ctx["gated_qids"], ctx["fh_df"], cfg=BlindFormulaPlanConfig(split_mode="iso"))
        targets_by_panel[pn] = targs
        tel["panels"][pn] = {"n_gated": len(ctx["gated_qids"]), "plan": pstats}
    del se2_model
    gc.collect()
    torch.cuda.empty_cache()
    tel["engines"]["specembed_v2_wall_s"] = round(time.monotonic() - t_se2, 2)
    print(f"  [gpu_gen] SpecEmbed-v2 encoded all {len(ctxs)} panels in {tel['engines']['specembed_v2_wall_s']}s", flush=True)

    # 1. IsoRefine v2 (loaded ONCE across all panels; skips instantly if already cached!)
    t_ir = time.monotonic()
    shared_donor_store = SpecEmbedDonorStore(check_unsealed(SPECGEN_V4_DONOR_STORE))
    shared_trunk = None
    acq_cache: dict[str, tuple[Any, Any, Any]] = {}
    need_ir = [ctx for ctx in ctxs if not (raw_dir / f"ir_{ctx['name']}.parquet").is_file()]
    if need_ir:
        ir_model, shared_trunk, _ = load_isorefine_v2_bundle(
            MAIN, device, ckpt_path=check_unsealed(ISOREFINE_V2_CKPT), specuni_ckpt_path=check_unsealed(SPECUNI_TRUNK_CKPT)
        )
        for ctx in need_ir:
            pn = ctx["name"]
            gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
            raw_scans = [np.asarray(sp, dtype=np.int64)[: int(ir_model.config.spectra)] for sp in gated_pq["spectra"].to_list()]
            acq, mapped = build_specgen_acquired_from_store(ctx["qst"], raw_scans, ir_model.vocab, peaks=int(ir_model.config.peaks))
            spec_by_q = {int(q): mapped[i] for i, q in enumerate(gated_pq["qid"].to_list())}
            acq_cache[pn] = (acq, spec_by_q, type("_Sig", (), {"config": ir_model.config, "vocab": ir_model.vocab})())
            valid_t = [t for t in targets_by_panel[pn] if len(spec_by_q.get(t.qid, ())) > 0]
            if valid_t:
                seed_smis, seed_comps, seed_excl = extract_isorefine_pass1_seeds(
                    ctx["db_anc"],
                    valid_t,
                    donor_store=shared_donor_store,
                    vocab=ir_model.vocab,
                    q_emb_by_qid=q_emb_by_panel[pn],
                    exclude_keys=ctx["global_exclude_keys"],
                    k_seeds=4,
                    score_col="p2_phys_score",
                    key_map=ctx["km"],
                )
                ir_df, ir_st = decode_isorefine_v2_blind(
                    ir_model,
                    shared_trunk,
                    acq,
                    valid_t,
                    spec_by_q,
                    seed_smis,
                    seed_excl,
                    seed_compat_per_target=seed_comps,
                    cfg=IsoRefineServeConfig(k_seeds=4, force_fp16=True),
                    exclude_keys=None,  # Donor masking strictly enforced at seed extraction!
                    source_tag="isorefine_v2",
                    key_map=ctx["km"],
                )
            else:
                ir_df, ir_st = pl.DataFrame(), {"rows": 0}
            ir_df.write_parquet(raw_dir / f"ir_{pn}.parquet")
            tel["panels"][pn]["isorefine_v2"] = ir_st
            print(f"    [IsoRefine v2 {pn}] rows={ir_df.height}", flush=True)
        del ir_model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("    [IsoRefine v2] reusing cached ir_*.parquet for all panels", flush=True)
    tel["engines"]["isorefine_v2_wall_s"] = round(time.monotonic() - t_ir, 2)

    # 2. SpecGen v4 (loaded ONCE across all panels, reusing shared_trunk + acquired!)
    t_sg = time.monotonic()
    need_sg = [ctx for ctx in ctxs if not (raw_dir / f"sg_{ctx['name']}.parquet").is_file()]
    if need_sg:
        sg_model, shared_trunk, shared_donor_store, _ = load_specgen_v4_bundle(
            MAIN,
            device,
            ckpt_path=check_unsealed(SPECGEN_V4_CKPT),
            donor_store_path=check_unsealed(SPECGEN_V4_DONOR_STORE),
            specuni_ckpt_path=check_unsealed(SPECUNI_TRUNK_CKPT),
            preloaded_trunk=shared_trunk,
            preloaded_donor_store=shared_donor_store,
        )
        for ctx in need_sg:
            pn = ctx["name"]
            if pn in acq_cache and can_reuse_specgen_acquired(acq_cache[pn][2], sg_model):
                acq_sg, spec_sg = acq_cache[pn][0], acq_cache[pn][1]
            else:
                gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
                raw_scans = [np.asarray(sp, dtype=np.int64)[: int(sg_model.config.spectra)] for sp in gated_pq["spectra"].to_list()]
                acq_sg, mapped_sg = build_specgen_acquired_from_store(ctx["qst"], raw_scans, sg_model.vocab, peaks=int(sg_model.config.peaks))
                spec_sg = {int(q): mapped_sg[i] for i, q in enumerate(gated_pq["qid"].to_list())}
            valid_t = [t for t in targets_by_panel[pn] if len(spec_sg.get(t.qid, ())) > 0]
            if valid_t:
                per_q_tk = (
                    dict(ctx["owners"].select("qid", "truth_key").iter_rows())
                    if ctx["per_qid_exclude_keys"] is not None
                    else None
                )
                sg_df, sg_st = decode_specgen_v4_blind(
                    sg_model,
                    shared_trunk,
                    acq_sg,
                    shared_donor_store,
                    valid_t,
                    spec_sg,
                    q_emb_by_panel[pn],
                    cfg=SpecGenServeConfig(force_fp16=True),
                    exclude_keys=ctx["global_exclude_keys"],
                    per_qid_exclude_key=per_q_tk,
                    source_tag="specgen_v4",
                )
            else:
                sg_df, sg_st = pl.DataFrame(), {"rows": 0}
            sg_df.write_parquet(raw_dir / f"sg_{pn}.parquet")
            tel["panels"][pn]["specgen_v4"] = sg_st
            print(f"    [SpecGen v4 {pn}] rows={sg_df.height}", flush=True)
        del sg_model
    else:
        print("    [SpecGen v4] reusing cached sg_*.parquet for all panels", flush=True)
    del shared_trunk, shared_donor_store, acq_cache
    gc.collect()
    torch.cuda.empty_cache()
    tel["engines"]["specgen_v4_wall_s"] = round(time.monotonic() - t_sg, 2)

    # 3. SpecEmbed-v3 dual-bank (`library_open_v2 + 404.6k DistillStore` polarity-matched -0.04) + GC v3 GPU sampling!
    t_gc = time.monotonic()
    for ctx in ctxs:
        pn = ctx["name"]
        if (raw_dir / f"gc_raw_{pn}.pkl").is_file():
            print(f"    [GC v3 GPU {pn}] reusing cached gc_raw_{pn}.pkl", flush=True)
            continue
        gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
        per_q_ex = {
            q: (ctx["excl_mk"].get(q, set()) | (ctx["per_qid_exclude_keys"].get(q, set()) if ctx["per_qid_exclude_keys"] else set()))
            for q in ctx["gated_qids"]
        }
        cross_donors = retrieve_specembed_cross_donors_live(
            gated_pq, ctx["qst"],
            check_unsealed(SPECEMBED_V3_CKPT),
            check_unsealed(SPECEMBED_V3_CACHE),
            check_unsealed(LIB_OPEN_STRUCTS),
            device,
            distill_cache_dir=check_unsealed(DISTILL_SE3_CACHE),
            distill_cos_penalty=0.04,
            exclude_keys_global=ctx["global_exclude_keys"],
            exclude_keys_by_qid=per_q_ex,
            top_k=8,
            use_fp16=True,
            return_scores=True,
        )
        raw_gc, gc_gpu_tel = sample_graph_completion_gpu_only(
            gc_ckpt=check_unsealed(GC_V3_CKPT),
            gated_qids=ctx["gated_qids"],
            queries_df=gated_pq,
            query_store=ctx["qst"],
            fh_top2_by_qid=_fh_top2_dict(ctx["fh_df"]),
            seed_smiles_by_qid=ctx["seeds"],
            device=device,
            empty_db_qids=ctx["empty_db_qids"],
            cross_donors_by_qid=cross_donors,
            cfg=GraphCompletionServeConfig(k_per_query=24, k_empty_db=32, max_donors=12, draws_per_donor=8, draws_empty=16),
            force_fp16=True,
        )
        with open(raw_dir / f"gc_raw_{pn}.pkl", "wb") as f:
            pickle.dump(raw_gc, f, protocol=pickle.HIGHEST_PROTOCOL)
        tel["panels"][pn]["gc_v3_gpu"] = gc_gpu_tel
        print(f"    [GC v3 GPU {pn}] draws={gc_gpu_tel['total_draws']} uniq_graphs={gc_gpu_tel['unique_graphs']} "
              f"wall={gc_gpu_tel['wall_s']}s vram={gc_gpu_tel['peak_vram_gib']}G n_nan={gc_gpu_tel['n_nan']}", flush=True)
    tel["engines"]["gc_v3_gpu_wall_s"] = round(time.monotonic() - t_gc, 2)
    tel["total_gpu_gen_wall_s"] = round(time.monotonic() - t0, 2)
    (raw_dir / "gpu_gen_tel.json").write_text(json.dumps(tel, indent=2) + "\n")
    return tel


def _phase_cpu_finalize(
    ctxs: list[dict[str, Any]],
    raw_dir: Path,
    out_dir: Path,
    *,
    workers: int = 6,
) -> dict[str, Any]:
    """Phase 2 (PURE CPU via cpujob, 0 GPU): Modular NP v2 assembly + parallel RDKit GC v3 render + 4-way union!"""
    t0 = time.monotonic()
    cpu_dev = torch.device("cpu")
    ret_model = load_donor_retriever(check_unsealed(MODULAR_NP_CKPT), device=cpu_dev, use_ema=True)
    tel: dict[str, Any] = {"panels": {}}

    for ctx in ctxs:
        pn = ctx["name"]
        t_p = time.monotonic()
        km = dict(ctx["km"])
        gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
        q_to_sp = {int(q): [int(s) for s in sp] for q, sp in gated_pq.select("qid", "spectra").iter_rows()}

        # 1. Modular NP v2 strictly on CPU (0 GPU lease!)
        bank_dir = MODULAR_NP_BANK_V4CLEAN if ctx["modular_v4_clean"] else MODULAR_NP_BANK_MASKED
        dbank = DonorEmbeddingBank.load(check_unsealed(bank_dir))
        midx = ModularNPIndex.load_default(
            DATA,
            include_hydro_parts=False,
            v4_clean=bool(ctx["modular_v4_clean"]),
            global_exclude_keys=ctx["global_exclude_keys"],
            allow_degraded=True,
            donor_store_dir=check_unsealed(SPECGEN_V4_DONOR_STORE),
            library_structures_path=check_unsealed(LIB_OPEN_STRUCTS),
            db_structures_path=check_unsealed(DB_STRUCTURES),
            donor_bank_dir=check_unsealed(bank_dir),
        )
        mn_df, mn_st = assemble_modular_np_v2_blind(
            ret_model, dbank, midx,
            ctx["gated_qids"], q_to_sp, ctx["qst"], ctx["fh_df"], cpu_dev,
            cfg=ModularNPServeConfig(max_candidates=16, force_fp16=False),
            exclude_keys=ctx["global_exclude_keys"],
            per_qid_exclude_keys=ctx["per_qid_exclude_keys"],
            filter_outputs_by_exclude=False,  # Strict donor masking; never drop valid novel outputs!
            workers=workers,
            source_tag="modular_np_v2",
            key_map=km,
        )
        del dbank, midx
        gc.collect()

        ir_df = pl.read_parquet(raw_dir / f"ir_{pn}.parquet")
        sg_df = pl.read_parquet(raw_dir / f"sg_{pn}.parquet")
        w3_parts = [d for d in (ir_df, sg_df, mn_df) if not d.is_empty()]
        if w3_parts:
            p2_3way, u3_st = union_pass2_written_candidates(
                w3_parts,
                max_per_qid=48,
                seed_exclude_by_qid=ctx["excl_mk"],
                exclude_keys=None,  # Strict donor masking already applied; keep valid novel outputs!
                key_map=km,
                workers=workers,
            )
            p2_3way = p2_3way.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("metric_key").cast(pl.String),
                pl.col("smiles").cast(pl.String),
                pl.col("formula").cast(pl.String),
                pl.lit(SRC_PASS2_C3, dtype=pl.String).alias("source"),
            )
        else:
            p2_3way = pl.DataFrame(schema={"qid": pl.Int64, "ik14": pl.String, "metric_key": pl.String, "smiles": pl.String, "formula": pl.String, "source": pl.String})
            u3_st = {"rows": 0}

        # 2. Finalize GC v3 raw graphs strictly on CPU (`forkserver` parallel RDKit!)
        with open(raw_dir / f"gc_raw_{pn}.pkl", "rb") as f:
            raw_gc = pickle.load(f)
        gc_df, km, gc_cpu_st = finalize_graph_completion_cpu(
            raw_gc, exclude_mks_by_qid=ctx["excl_mk"], key_map=km, workers=workers
        )
        gc_clean = gc_df.select("qid", "ik14", "metric_key", "smiles", "formula", "source") if not gc_df.is_empty() else p2_3way.head(0)

        # 3. 4-way canonical union with provenance flags
        mk_3w = {(int(q), str(m)) for q, m in p2_3way.select("qid", "metric_key").iter_rows()}
        mk_gc = {(int(q), str(m)) for q, m in gc_clean.select("qid", "metric_key").iter_rows()}
        comb = (
            pl.concat([p2_3way, gc_clean], how="vertical_relaxed")
            .unique(["qid", "metric_key"], keep="first", maintain_order=True)
            .sort(["qid", "metric_key"])
        )
        if not comb.is_empty():
            ql = comb["qid"].to_list()
            ml = comb["metric_key"].to_list()
            comb = comb.with_columns(
                in_3way=pl.Series([(int(q), str(m)) in mk_3w for q, m in zip(ql, ml, strict=True)], dtype=pl.Boolean),
                in_gc_v2=pl.Series([(int(q), str(m)) in mk_gc for q, m in zip(ql, ml, strict=True)], dtype=pl.Boolean),
            ).with_columns(
                source=pl.when(pl.col("in_gc_v2") & ~pl.col("in_3way")).then(pl.lit(SRC_GC_V2)).otherwise(pl.col("source"))
            )
        comb = _attach_fh_gap_col(comb, ctx["fh_df"])
        comb.write_parquet(out_dir / f"p2_union_{pn}.parquet")

        # 4. Also materialize Stage-A top-40 rows per gated query for exact matched `SpecUni v29 norag` scoring!
        if pn == "z_np":
            sa_top40 = ctx["z_db_slots"].select("qid", "ik14", "smiles", "formula").unique(["qid", "ik14"])
        else:
            sl_ref = ctx["slots_full"]
            sc_ref = ctx["sc_full"]
            sa_top40 = (
                sl_ref.with_columns(pl.col("qid").cast(pl.Int64), pl.Series("__sc", sc_ref))
                .filter(pl.col("qid").is_in(ctx["gated_qids"]) & pl.col("smiles").is_not_null())
                .sort(["qid", "__sc"], descending=[False, True], nulls_last=True)
                .group_by("qid", maintain_order=True)
                .head(40)
                .select("qid", "ik14", "smiles", "formula")
                .unique(["qid", "ik14"])
            )
            if pn == "w1_c3np":
                # Also ensure DB-only top-40 members are covered
                sa_db40 = (
                    ctx["slots_db"].with_columns(pl.col("qid").cast(pl.Int64), pl.Series("__sc", ctx["sc_db"]))
                    .filter(pl.col("qid").is_in(ctx["gated_qids"]) & pl.col("smiles").is_not_null())
                    .sort(["qid", "__sc"], descending=[False, True], nulls_last=True)
                    .group_by("qid", maintain_order=True)
                    .head(40)
                    .select("qid", "ik14", "smiles", "formula")
                )
                sa_top40 = pl.concat([sa_top40, sa_db40], how="vertical_relaxed").unique(["qid", "ik14"])
        sa_top40.write_parquet(out_dir / f"stagea_top40_{pn}.parquet")

        # Quick blind reach check!
        tk_map = dict(ctx["owners"].select("qid", "truth_key").iter_rows())
        r_3w = sum(1 for q, tk in tk_map.items() if not comb.is_empty() and comb.filter((pl.col("qid") == q) & pl.col("in_3way") & (pl.col("metric_key") == tk)).height > 0)
        r_gc = sum(1 for q, tk in tk_map.items() if not comb.is_empty() and comb.filter((pl.col("qid") == q) & pl.col("in_gc_v2") & (pl.col("metric_key") == tk)).height > 0)
        r_4w = sum(1 for q, tk in tk_map.items() if not comb.is_empty() and comb.filter((pl.col("qid") == q) & (pl.col("metric_key") == tk)).height > 0)
        tel["panels"][pn] = {
            "modular_np_v2": mn_st,
            "union_3way": u3_st,
            "gc_v3_cpu": gc_cpu_st,
            "n_3way": p2_3way.height,
            "n_gc_v3": gc_clean.height,
            "n_union": comb.height,
            "blind_reach": {"3way": r_3w, "gc_v3": r_gc, "4way": r_4w, "n": len(tk_map)},
            "wall_s": round(time.monotonic() - t_p, 2),
        }
        print(f"  [cpu_finalize {pn}] rows: 3w={p2_3way.height} gc3={gc_clean.height} union={comb.height} | "
              f"reach: 3w={r_3w} gc3={r_gc} 4w={r_4w}/{len(tk_map)} ({tel['panels'][pn]['wall_s']}s)", flush=True)

    tel["total_cpu_finalize_wall_s"] = round(time.monotonic() - t0, 2)
    (raw_dir / "cpu_finalize_tel.json").write_text(json.dumps(tel, indent=2) + "\n")
    return tel


def _phase_gpu_score(
    ctxs: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Phase 3 (PURE GPU): Score Stage-A top-40 (`SpecUni v29 norag`) + Pass-2 4-way union (`SpecUni v29 norag + Fwd5/6b/4.5`)."""
    t0 = time.monotonic()
    tel: dict[str, Any] = {"panels": {}}
    for ctx in ctxs:
        pn = ctx["name"]
        t_p = time.monotonic()
        gated_pq = ctx["qdf"].filter(pl.col("qid").is_in(ctx["gated_qids"])).sort("qid")
        q_to_sp = {int(q): [int(s) for s in sp] for q, sp in gated_pq.select("qid", "spectra").iter_rows()}

        # 1. Stage-A top-40 `SpecUni v29 norag` (and full physics for `z_np` DB decoys!)
        sa_df = pl.read_parquet(out_dir / f"stagea_top40_{pn}.parquet")
        if pn == "z_np":
            z_db_sc, z_db_tel = score_pass2_pure_physics_live(
                p2_cands=ctx["z_db_slots"],
                q_to_spectra=q_to_sp,
                spectra_store=ctx["qst"],
                fwd5_ckpt=FWD5_CKPT,
                fwd6_ckpt=FWD6B_CKPT,
                fwd45_ckpt=FWD45_CKPT,
                specuni_ckpt=SPECUNI_V29_CKPT,
                device=device,
                force_fp16=True,
                workers=workers,
            )
            z_db_sc.write_parquet(out_dir / "z_np_db_seed_scored.parquet")
            sa_tel = z_db_tel
        else:
            su_nr, su_fw, sa_tel = score_specuni_norag_smiles_live(
                check_unsealed(SPECUNI_V29_CKPT),
                sa_df,
                q_to_sp,
                ctx["qst"],
                device,
                force_fp16=True,
            )
            sa_df.select("qid", "ik14").with_columns(
                su29_norag=pl.Series(su_nr, dtype=pl.Float64),
                su29_fwd=pl.Series(su_fw, dtype=pl.Float64),
            ).write_parquet(out_dir / f"stagea_su29_{pn}.parquet")

        # 2. Pass-2 4-way union (`SpecUni v29 norag + Fwd5-LCE + Fwd6b-LCE + Fwd4.5`)
        p2_u = pl.read_parquet(out_dir / f"p2_union_{pn}.parquet")
        p2_sc, p2_tel = score_pass2_pure_physics_live(
            p2_cands=p2_u,
            q_to_spectra=q_to_sp,
            spectra_store=ctx["qst"],
            fwd5_ckpt=FWD5_CKPT,
            fwd6_ckpt=FWD6B_CKPT,
            fwd45_ckpt=FWD45_CKPT,
            specuni_ckpt=SPECUNI_V29_CKPT,
            device=device,
            force_fp16=True,
            workers=workers,
        )
        p2_sc.write_parquet(out_dir / f"p2_scored_{pn}.parquet")
        tel["panels"][pn] = {
            "stagea_su29": sa_tel,
            "p2_physics": p2_tel,
            "wall_s": round(time.monotonic() - t_p, 2),
        }
        print(f"  [gpu_score {pn}] rows={p2_sc.height} wall={tel['panels'][pn]['wall_s']}s "
              f"vram={p2_tel.get('peak_vram_gib')}G", flush=True)
    tel["total_gpu_score_wall_s"] = round(time.monotonic() - t0, 2)
    (out_dir / "raw_gen/gpu_score_tel.json").write_text(json.dumps(tel, indent=2) + "\n")
    return tel


def _eval_panel_with_policy(
    *,
    slots: pl.DataFrame,
    base_sc: np.ndarray,
    u_mem_sc: np.ndarray,
    base_diag: dict,
    owners: pl.DataFrame,
    c1_df: pl.DataFrame | None,
    p2_scored: pl.DataFrame,
    policy: Top25DisplacementConfig,
    km: dict[str, str],
    workers: int,
    subset_mode: str = "4way",
    gated_qids_filter: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, dict[str, str]]:
    if subset_mode == "base":
        p2_use = p2_scored.head(0)
    elif subset_mode == "3way":
        p2_use = p2_scored.filter(pl.col("in_3way"))
    elif subset_mode == "gcv3":
        p2_use = p2_scored.filter(pl.col("in_gc_v2"))
    else:
        p2_use = p2_scored
    if gated_qids_filter is not None and not p2_use.is_empty():
        p2_use = p2_use.filter(pl.col("qid").is_in(sorted(gated_qids_filter)))

    if not p2_use.is_empty():
        slots_anc, p2_anc = anchor_pass2_pure_physics(slots, p2_use)
        phys_all = slots_anc["p2_phys_score"].to_numpy() if not slots_anc.is_empty() else np.zeros(0, dtype=np.float64)
    else:
        p2_anc = p2_use
        if not slots.is_empty() and any(c in slots.columns for c in ("su29_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll")):
            slots_anc, _ = anchor_pass2_pure_physics(slots, slots.head(0))
            phys_all = slots_anc["p2_phys_score"].to_numpy()
        else:
            phys_all = np.full(slots.height, np.nan, dtype=np.float64)

    out_sl, out_sc, km, audit = apply_top25_displacement_policy(
        slots, base_sc, policy,
        c1_df=c1_df, pass2_cands=p2_anc, phys_scores=phys_all,
        u_member_scores=u_mem_sc, key_map=km, base_diag=base_diag, workers=workers,
    )
    issued, km = issue_top25_from_scores(out_sl, out_sc, k=25, key_map=km, workers=workers)
    rr, rks, km = eval_issued_rr(issued, owners, key_map=km, workers=workers)
    return rr, rks, audit, km


def _phase_cpu_eval(
    ctxs: list[dict[str, Any]],
    pol_base: Top25DisplacementConfig,
    out_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Phase 4 (PURE CPU): Full paired evaluation with 5,000-draw family bootstrap CIs & displacement telemetry!"""
    report: dict[str, Any] = {"policy": pol_base.to_dict(), "panels": {}}
    raw_dir = out_dir / "raw_gen"
    for fn in ("gpu_gen_tel.json", "cpu_finalize_tel.json", "gpu_score_tel.json"):
        p = raw_dir / fn
        if p.is_file():
            report[fn.replace(".json", "")] = json.loads(p.read_text())

    for ctx in ctxs:
        pn = ctx["name"]
        km = dict(ctx["km"])
        p2_sc = pl.read_parquet(out_dir / f"p2_scored_{pn}.parquet")
        own = ctx["owners"]
        tk_map = dict(own.select("qid", "truth_key").iter_rows())
        r_3w = sum(1 for q, tk in tk_map.items() if p2_sc.filter((pl.col("qid") == q) & pl.col("in_3way") & (pl.col("metric_key") == tk)).height > 0)
        r_gc = sum(1 for q, tk in tk_map.items() if p2_sc.filter((pl.col("qid") == q) & pl.col("in_gc_v2") & (pl.col("metric_key") == tk)).height > 0)
        r_4w = sum(1 for q, tk in tk_map.items() if p2_sc.filter((pl.col("qid") == q) & (pl.col("metric_key") == tk)).height > 0)

        if pn == "w1_c3np":
            su_sa = pl.read_parquet(out_dir / f"stagea_su29_{pn}.parquet").unique(["qid", "ik14"])
            s97_db = ctx["slots_db"].with_columns(pl.col("qid").cast(pl.Int64)).join(su_sa, on=["qid", "ik14"], how="left", maintain_order="left")
            s97_full = ctx["slots_full"].with_columns(pl.col("qid").cast(pl.Int64)).join(su_sa, on=["qid", "ik14"], how="left", maintain_order="left")
            res_w1: dict[str, Any] = {
                "gate_all": ctx["gate_tel"], "gate_40": ctx["gate_tel_full"],
                "blind_reach": {"3way": r_3w, "gc_v3": r_gc, "4way_union": r_4w, "n": len(tk_map)},
                "db_only": {}, "full": {},
            }
            rr_db: dict[str, np.ndarray] = {}
            for mode in ("base", "3way", "gcv3", "4way"):
                rr, rks, aud, km = _eval_panel_with_policy(
                    slots=s97_db, base_sc=ctx["sc_db"], u_mem_sc=ctx["um_db"], base_diag=ctx["diag_db"],
                    owners=own, c1_df=ctx["c1_df"], p2_scored=p2_sc, policy=pol_base, km=km, workers=workers, subset_mode=mode,
                )
                rr_db[mode] = rr
                res_w1["db_only"][mode] = {
                    "mrr25": round(float(rr.mean()), 5),
                    "top1": int((rks == 1).sum()),
                    "top5": int(((rks >= 1) & (rks <= 5)).sum()),
                    "top25": int((rks >= 1).sum()),
                    "audit": aud,
                }
            fams = own["family"].to_numpy()
            res_w1["db_only"]["4way_vs_base_boot"] = paired_family_bootstrap(rr_db["base"], rr_db["4way"], fams, draws=5000)
            res_w1["db_only"]["4way_vs_3way_boot"] = paired_family_bootstrap(rr_db["3way"], rr_db["4way"], fams, draws=5000)

            rr_f_b, rks_f_b, aud_f_b, km = _eval_panel_with_policy(
                slots=s97_full, base_sc=ctx["sc_full"], u_mem_sc=ctx["um_full"], base_diag=ctx["diag_full"],
                owners=own, c1_df=ctx["c1_df"], p2_scored=p2_sc,
                policy=replace(pol_base, c1_enabled=False, pass2_enabled=False), km=km, workers=workers, subset_mode="base",
            )
            rr_f_4, rks_f_4, aud_f_4, km = _eval_panel_with_policy(
                slots=s97_full, base_sc=ctx["sc_full"], u_mem_sc=ctx["um_full"], base_diag=ctx["diag_full"],
                owners=own, c1_df=ctx["c1_df"], p2_scored=p2_sc,
                policy=pol_base, km=km, workers=workers, subset_mode="4way",
                gated_qids_filter=set(ctx["gated_full_qids"]),
            )
            res_w1["full"] = {
                "base_mrr25": round(float(rr_f_b.mean()), 5),
                "v14_4way_mrr25": round(float(rr_f_4.mean()), 5),
                "boot_vs_base": paired_family_bootstrap(rr_f_b, rr_f_4, fams, draws=5000),
                "audit_base": aud_f_b, "audit_v14_4way": aud_f_4,
            }
            report["panels"]["w1_c3np"] = res_w1
            print(f"  [W1 C3/np 97q] reach 3w={r_3w} gc3={r_gc} 4w={r_4w}/97 | "
                  f"DB-only MRR 3w={res_w1['db_only']['3way']['mrr25']:.5f} gc3={res_w1['db_only']['gcv3']['mrr25']:.5f} "
                  f"4w={res_w1['db_only']['4way']['mrr25']:.5f} (T1={res_w1['db_only']['4way']['top1']}, T5={res_w1['db_only']['4way']['top5']}, T25={res_w1['db_only']['4way']['top25']}) | "
                  f"Full {rr_f_b.mean():.5f} -> {rr_f_4.mean():.5f} (d={rr_f_4.mean()-rr_f_b.mean():+.5f})", flush=True)

        elif pn == "z_np":
            z_db_sc = pl.read_parquet(out_dir / "z_np_db_seed_scored.parquet")
            z_db_anc, _ = anchor_pass2_pure_physics(z_db_sc, z_db_sc.head(0)) if not z_db_sc.is_empty() else (z_db_sc, z_db_sc)
            z_base_sc = z_db_anc["p2_phys_score"].fill_null(-5.0).to_numpy() if not z_db_anc.is_empty() else np.zeros(0, dtype=np.float64)
            z_empty_sl = z_db_sc.head(0)
            hv_z = own["is_heavy_500"].to_numpy()
            r_4w_hv = sum(1 for q, tk in tk_map.items() if own.filter(pl.col("qid") == q)["is_heavy_500"][0] and p2_sc.filter((pl.col("qid") == q) & (pl.col("metric_key") == tk)).height > 0)
            res_z: dict[str, Any] = {
                "blind_reach": {"3way": r_3w, "gc_v3": r_gc, "4way_union": r_4w, "4way_heavy": r_4w_hv, "n": len(tk_map), "n_heavy": int(hv_z.sum())},
                "with_db_decoys": {}, "empty_db": {},
            }
            rr_z_db: dict[str, np.ndarray] = {}
            rr_z_em: dict[str, np.ndarray] = {}
            for mode in ("base", "3way", "gcv3", "4way"):
                rr, rks, aud, km = _eval_panel_with_policy(
                    slots=z_db_sc, base_sc=z_base_sc, u_mem_sc=z_base_sc, base_diag={"pi_p50": 0.21},
                    owners=own, c1_df=None, p2_scored=p2_sc, policy=pol_base, km=km, workers=workers, subset_mode=mode,
                )
                rr_z_db[mode] = rr
                res_z["with_db_decoys"][mode] = {
                    "mrr25": round(float(rr.mean()), 5),
                    "heavy_mrr25": round(float(rr[hv_z].mean()), 5),
                    "top1": int((rks == 1).sum()), "top5": int(((rks >= 1) & (rks <= 5)).sum()),
                    "top25": int((rks >= 1).sum()), "heavy_top25": int((rks[hv_z] >= 1).sum()),
                    "audit": aud,
                }
                rr_e, rks_e, aud_e, km = _eval_panel_with_policy(
                    slots=z_empty_sl, base_sc=np.zeros(0), u_mem_sc=np.zeros(0), base_diag={"pi_p50": 1.0},
                    owners=own, c1_df=None, p2_scored=p2_sc, policy=pol_base, km=km, workers=workers, subset_mode=mode,
                )
                rr_z_em[mode] = rr_e
                res_z["empty_db"][mode] = {
                    "mrr25": round(float(rr_e.mean()), 5),
                    "heavy_mrr25": round(float(rr_e[hv_z].mean()), 5),
                    "top1": int((rks_e == 1).sum()), "top5": int(((rks_e >= 1) & (rks_e <= 5)).sum()),
                    "top25": int((rks_e >= 1).sum()), "heavy_top25": int((rks_e[hv_z] >= 1).sum()),
                    "audit": aud_e,
                }
            fams_z = own["family"].to_numpy()
            res_z["with_db_decoys"]["4way_vs_3way_boot"] = paired_family_bootstrap(rr_z_db["3way"], rr_z_db["4way"], fams_z, draws=5000)
            res_z["empty_db"]["4way_vs_3way_boot"] = paired_family_bootstrap(rr_z_em["3way"], rr_z_em["4way"], fams_z, draws=5000)
            report["panels"]["z_np"] = res_z
            print(f"  [z_np 204q] reach 3w={r_3w} gc3={r_gc} 4w={r_4w} (heavy={r_4w_hv}/96) | "
                  f"DB-decoys MRR 3w={res_z['with_db_decoys']['3way']['mrr25']:.5f} -> 4w={res_z['with_db_decoys']['4way']['mrr25']:.5f} (T1={res_z['with_db_decoys']['4way']['top1']}) | "
                  f"Empty-DB MRR 3w={res_z['empty_db']['3way']['mrr25']:.5f} -> 4w={res_z['empty_db']['4way']['mrr25']:.5f} "
                  f"(T1={res_z['empty_db']['4way']['top1']}, heavy@25={res_z['empty_db']['4way']['heavy_top25']}/96)", flush=True)

        else:
            # H1 (154q) or NP500 (100q)
            su_sa = pl.read_parquet(out_dir / f"stagea_su29_{pn}.parquet").unique(["qid", "ik14"])
            sl_u = ctx["slots_full"].with_columns(pl.col("qid").cast(pl.Int64)).join(su_sa, on=["qid", "ik14"], how="left", maintain_order="left")
            rr_b, rks_b, aud_b, km = _eval_panel_with_policy(
                slots=sl_u, base_sc=ctx["sc_full"], u_mem_sc=ctx["um_full"], base_diag=ctx["diag_full"],
                owners=own, c1_df=ctx["c1_df"], p2_scored=p2_sc,
                policy=replace(pol_base, c1_enabled=False, pass2_enabled=False), km=km, workers=workers, subset_mode="base",
            )
            rr_4, rks_4, aud_4, km = _eval_panel_with_policy(
                slots=sl_u, base_sc=ctx["sc_full"], u_mem_sc=ctx["um_full"], base_diag=ctx["diag_full"],
                owners=own, c1_df=ctx["c1_df"], p2_scored=p2_sc,
                policy=pol_base, km=km, workers=workers, subset_mode="4way",
            )
            boot = paired_family_bootstrap(rr_b, rr_4, own["family"].to_numpy(), draws=5000)
            report["panels"][pn] = {
                "gate": ctx["gate_tel"],
                "base_mrr25": round(float(rr_b.mean()), 5),
                "v14_4way_mrr25": round(float(rr_4.mean()), 5),
                "boot_vs_base": boot,
                "audit_base": aud_b, "audit_v14_4way": aud_4,
            }
            print(f"  [{pn} {own.height}q] base={rr_b.mean():.5f} -> v14_4way={rr_4.mean():.5f} "
                  f"(d={rr_4.mean()-rr_b.mean():+.5f}, R:H={boot['rescues']}:{boot['harms']}, "
                  f"p2_r1_theft={aud_4['pass2_displacements']['rank1_entered']}/{own.height}, "
                  f"p2_q_in={aud_4['pass2_displacements']['queries_entered']}, "
                  f"wriRet1={aud_4['old_writer_retention']['top1']:.4f})", flush=True)

    rep_p = out_dir / "arm_c_live_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {rep_p}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=["gpu_gen", "cpu_finalize", "gpu_score", "cpu_eval"])
    ap.add_argument("--panels", type=str, default="w1_c3np,z_np,h1,np500_100q")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cal-json", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_c/arm_c_calibrators.json")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_c")
    args = ap.parse_args()

    want_panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw_gen"

    cal_d = json.loads(check_unsealed(args.cal_json).read_text())
    pol_base = replace(
        Top25DisplacementConfig.from_dict(cal_d["displacement_config"]),
        c1_enabled=True,
        c1_rank1_thresh=0.85,
        c1_rank1_min_phys_z=0.0,
        c1_slot2_thresh=0.65,
        c1_slot2_min_phys_z=0.0,
        pass2_enabled=True,
    )
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v13_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"))
    v4_blocked = _load_v4_blocked_keys(DATA)

    with Scope() as scope:
        t0 = time.monotonic()
        ctxs = [
            _load_panel_context(pn, v13_bundle, sf_w, pol_base, v4_blocked, workers=args.workers)
            for pn in want_panels
        ]
        if args.phase == "gpu_gen":
            _setup_fp16()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _phase_gpu_gen(ctxs, raw_dir, device)
        elif args.phase == "cpu_finalize":
            _phase_cpu_finalize(ctxs, raw_dir, args.out_dir, workers=args.workers)
        elif args.phase == "gpu_score":
            _setup_fp16()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _phase_gpu_score(ctxs, args.out_dir, device, workers=args.workers)
        elif args.phase == "cpu_eval":
            _phase_cpu_eval(ctxs, pol_base, args.out_dir, workers=args.workers)
        print(f"Phase `{args.phase}` complete in {time.monotonic() - t0:.2f}s | usage={scope.report()}", flush=True)


if __name__ == "__main__":
    main()
