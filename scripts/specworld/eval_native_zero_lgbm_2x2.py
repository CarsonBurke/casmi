"""Step 4 — Equal-Budget 2x2 Offer x Issuer Matrix + SwapGuard + Mixture Sensitivity Stress Test.

Compares:
  - Cell (1, 1): Legacy w1/s2 Offers      x Legacy v13-v8contract Issuer (configs/v13_v8contract_cleanlib_bundle.json)
  - Cell (1, 2): Legacy w1/s2 Offers      x Native Zero-LightGBM OpenSupportKeyPosterior
  - Cell (2, 1): Native SpecWorld Offers  x Legacy v13-v8contract Issuer
  - Cell (2, 2): Native SpecWorld Offers  x Native Zero-LightGBM OpenSupportKeyPosterior (100% Zero-LightGBM!)

Strictly 5-fold family-grouped OOF CV on W1; strictly zero-shot on H1 (154q), NP500 (500q),
live DB-absent W1 C3/np (97q), SwapGuard (500q right/perm), and Mixture Stress (DB-present / DB-omitted / DB-absent).
ZERO sealed H2, ZERO NIST, ZERO third-party weights, ZERO pc_sids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))
if str(_DATA_ROOT) not in sys.path:
    sys.path.append(str(_DATA_ROOT))

from casmi import usage  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.native_arm import (  # noqa: E402
    DEFAULT_PHYSICS_ENGINES,
    FORBIDDEN_LEGACY_COLS,
    JudgeRegistry,
    OpenSupportKeyPosterior,
    ProposalTape,
    average_posteriors,
    batch_analog_tanimoto_u64,
    build_native_feature_matrices,
    db_anchored_zscore_per_query,
    score_pure_physics_swapguard,
)
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    compute_board_w1_weights,
    load_w1_protocol_meta,
)
from casmi.v8_unify.decision import (  # noqa: E402
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    evaluate_swapguard,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    _load_np500_strata,
    _v8_e0_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _forensic_slice_scores,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    SEV2_6M_V29_SWAP_NAMES,
    V29_NAME,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)

DATA = _DATA_ROOT / "data"
C1V4_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"
S1U_DIR = DATA / "tmp/zero_lgbm_v10_20261201/s1u_v5_v8_export"
WORK_DIR = DATA / "tmp/specworld_native_zero_lgbm_20261205"
SE3_DIR = WORK_DIR / "se3_analogs"
ORACLE_DIR = WORK_DIR / "oracle_audit"
V13_CHAMPION_BUNDLE = _DATA_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"


def _combine_specuni_per_query_norag(
    keys_df: pl.DataFrame,
    pm: dict[str, dict[str, np.ndarray]],
    wanted_names: tuple[str, ...],
    *,
    db_keys: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Strictly per-query DB-anchored z-scored average of SpecUni NoRAG and Fwd heads (ZERO cohort-SD drift!)."""
    qids = keys_df["qid"].to_numpy().astype(np.int64)
    n = keys_df.height
    if db_keys is not None:
        db_flag = (
            keys_df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .join(
                db_keys.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)).unique().with_columns(pl.lit(True).alias("__is_db")),
                on=["qid", "ik14"],
                how="left",
                maintain_order="left",
            )["__is_db"]
            .fill_null(False)
            .to_numpy()
            .astype(np.bool_)
        )
    else:
        db_flag = np.ones(n, dtype=np.bool_)
    nr_num = np.zeros(n, dtype=np.float64)
    nr_den = np.zeros(n, dtype=np.float64)
    fw_num = np.zeros(n, dtype=np.float64)
    fw_den = np.zeros(n, dtype=np.float64)
    used = [nm for nm in wanted_names if nm in pm]
    for nm in used:
        w = 1.5 if nm == V29_NAME else 1.0
        z_nr, f_nr = db_anchored_zscore_per_query(pm[nm]["norag"], qids, db_flag, sd_floor=0.25)
        nr_num += np.where(f_nr, w * z_nr, 0.0)
        nr_den += np.where(f_nr, w, 0.0)
        if "fwd" in pm[nm]:
            z_fw, f_fw = db_anchored_zscore_per_query(pm[nm]["fwd"], qids, db_flag, sd_floor=0.25)
            fw_num += np.where(f_fw, w * z_fw, 0.0)
            fw_den += np.where(f_fw, w, 0.0)
    su_nr = np.where(nr_den > 0, nr_num / np.maximum(nr_den, 1e-8), np.nan)
    su_fw = np.where(fw_den > 0, fw_num / np.maximum(fw_den, 1e-8), np.nan)
    return (
        keys_df.select("qid", "ik14")
        .with_columns(
            pl.Series("specuni_norag", su_nr, dtype=pl.Float64),
            pl.Series("specuni_fwd", su_fw, dtype=pl.Float64),
        )
        .group_by(["qid", "ik14"])
        .agg(pl.col("specuni_norag").max(), pl.col("specuni_fwd").max())
    )


def _attach_clean_db_priors(df: pl.DataFrame, db_prior_df: pl.DataFrame) -> pl.DataFrame:
    """Attach strictly clean public chemical-prior attributes (`CLEAN_DB_PRIOR_COLS`, ZERO `pc_sids`)."""
    drop_c = [c for c in db_prior_df.columns if c != "ik14" and c in df.columns]
    base = df.drop(drop_c) if drop_c else df
    joined = base.join(db_prior_df, on="ik14", how="left", maintain_order="left")
    # Zero out DB catalog prior columns on strictly non-DB (written/edit-only) rows while keeping np_likeness if any
    is_db = pl.col("is_db").fill_null(False)
    return joined.with_columns(
        pl.when(is_db).then(pl.col("in_coconut").fill_null(False)).otherwise(False).alias("in_coconut"),
        pl.when(is_db).then(pl.col("in_lotus").fill_null(False)).otherwise(False).alias("in_lotus"),
        pl.when(is_db).then(pl.col("pc_literature").fill_null(0.0)).otherwise(0.0).alias("pc_literature"),
        pl.when(is_db).then(pl.col("pc_synonyms").fill_null(0.0)).otherwise(0.0).alias("pc_synonyms"),
        pl.when(is_db).then(pl.col("pc_patents").fill_null(0.0)).otherwise(0.0).alias("pc_patents"),
        pl.when(is_db).then(pl.col("in_hmdb").fill_null(False)).otherwise(False).alias("in_hmdb"),
        pl.when(is_db).then(pl.col("in_chebi").fill_null(False)).otherwise(False).alias("in_chebi"),
        pl.when(is_db).then(pl.col("in_lipidmaps").fill_null(False)).otherwise(False).alias("in_lipidmaps"),
        pl.when(is_db).then(pl.col("in_npatlas").fill_null(False)).otherwise(False).alias("in_npatlas"),
    )


def _attach_se3_analog_tanimoto(
    df: pl.DataFrame,
    se3_npz_path: Path,
    mc: FingerprintCache,
    fp_cache_dict: dict[str, np.ndarray],
) -> pl.DataFrame:
    """Compute strictly V4+H2-clean SpecEmbed-ANN v3 analog-Tanimoto features via Numba popcount."""
    se = np.load(check_unsealed(se3_npz_path))
    se_qids = se["qids"].astype(np.int64)
    q_to_se = {int(q): i for i, q in enumerate(se_qids.tolist())}
    lib_fps = se["lib_fps"]
    lib_cos = se["lib_cos"]
    lib_n = se["lib_n"].astype(np.int32)
    uni_fps = se["uni_fps"]
    uni_cos = se["uni_cos"]
    uni_n = se["uni_n"].astype(np.int32)

    smis = df["smiles"].to_list()
    missing_smis = sorted({s for s in smis if s and s not in fp_cache_dict})
    if missing_smis:
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", missing_smis, dtype=pl.String))
        if found.height > 0:
            f_rows = found["row"].to_numpy().astype(np.int64)
            f_smis = found["smiles"].to_list()
            packed = pack_morgan(idx_arr, off_arr, f_rows)
            for s, fp in zip(f_smis, packed, strict=True):
                fp_cache_dict[s] = fp
        still_missing = [s for s in missing_smis if s not in fp_cache_dict]
        if still_missing:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import rdFingerprintGenerator

            RDLogger.DisableLog("rdApp.*")
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            for s in still_missing:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    fp_cache_dict[s] = np.zeros(32, dtype=np.uint64)
                else:
                    bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
                    fp_cache_dict[s] = np.packbits(bits, bitorder="little").view(np.uint64)

    n = df.height
    qids = df["qid"].to_numpy().astype(np.int64)
    ana_lib_max = np.zeros(n, dtype=np.float32)
    ana_lib_cw = np.zeros(n, dtype=np.float32)
    ana_uni_max = np.zeros(n, dtype=np.float32)

    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
    end = np.r_[beg[1:], n]
    zero_fp = np.zeros(32, dtype=np.uint64)
    for b, e in zip(beg, end, strict=True):
        q = int(q_ord[b])
        si = q_to_se.get(q)
        if si is None:
            continue
        idx = order[b:e]
        cfps = np.stack([fp_cache_dict.get(smis[i] or "", zero_fp) for i in idx.tolist()], axis=0)
        if int(lib_n[si]) > 0:
            lm, lcw, _ = batch_analog_tanimoto_u64(cfps, lib_fps[si], lib_cos[si], int(lib_n[si]))
            ana_lib_max[idx] = lm
            ana_lib_cw[idx] = lcw
        if int(uni_n[si]) > 0:
            um, _, _ = batch_analog_tanimoto_u64(cfps, uni_fps[si], uni_cos[si], int(uni_n[si]))
            ana_uni_max[idx] = um

    drop_c = [c for c in ("ana_lib_max", "ana_lib_cos_tan", "ana_uni_max") if c in df.columns]
    base = df.drop(drop_c) if drop_c else df
    return base.with_columns(
        pl.Series("ana_lib_max", ana_lib_max, dtype=pl.Float32),
        pl.Series("ana_lib_cos_tan", ana_lib_cw, dtype=pl.Float32),
        pl.Series("ana_uni_max", ana_uni_max, dtype=pl.Float32),
    )


def _select_legacy_k96_mask(
    slots: pl.DataFrame,
    *,
    k_mem: int = 64,
    k_edit: int = 16,
    k_wri: int = 16,
) -> np.ndarray:
    """Boolean mask selecting exact legacy K=96 (64/16/16 by `release`) rows from `slots`."""
    idx_df = slots.with_row_index("__rid").select(
        "__rid",
        pl.col("qid").cast(pl.Int64),
        "ik14",
        pl.col("member").fill_null(False).alias("member"),
        pl.col("generated").fill_null(False).alias("generated"),
        pl.col("written").fill_null(False).alias("written"),
        pl.col("release").cast(pl.Float64).fill_nan(None).alias("__rk"),
    ).sort(["qid", "__rk", "ik14"], descending=[False, True, False], nulls_last=True)

    keep = np.zeros(slots.height, dtype=np.bool_)
    for _, grp in idx_df.group_by("qid", maintain_order=True):
        m_cnt = e_cnt = w_cnt = 0
        for rid, is_m, is_g, is_w in grp.select("__rid", "member", "generated", "written").iter_rows():
            if is_m and m_cnt < k_mem:
                keep[int(rid)] = True
                m_cnt += 1
            elif (not is_m) and is_g and e_cnt < k_edit:
                keep[int(rid)] = True
                e_cnt += 1
            elif is_w and w_cnt < k_wri:
                keep[int(rid)] = True
                w_cnt += 1
    return keep


def _select_legacy_union_slate_mask(
    slots: pl.DataFrame,
    *,
    k_mem: int = 64,
    k_edit: int = 16,
    k_wri: int = 16,
    k_union: int = 64,
) -> np.ndarray:
    """Boolean mask selecting exact Union(Legacy K=96 (64/16/16), Top-64 release, Top-64 s2) rows from `slots`.

    Ensures Cell (1,1) and Cell (1,2) operate on IDENTICAL legacy candidate support (no artificial 16-edit handicap!).
    """
    keep = _select_legacy_k96_mask(slots, k_mem=k_mem, k_edit=k_edit, k_wri=k_wri)
    for col in ("release", "s2"):
        if col not in slots.columns:
            continue
        top_rids = (
            slots.with_row_index("__rid")
            .select("__rid", pl.col("qid").cast(pl.Int64), "ik14", pl.col(col).cast(pl.Float64).fill_nan(None).alias("__r"))
            .sort(["qid", "__r", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(k_union)["__rid"]
            .to_numpy()
        )
        keep[top_rids] = True
    return keep


def _select_native_offers_from_pool(
    slots: pl.DataFrame,
    native_db_df: pl.DataFrame,
    c1_df: pl.DataFrame,
    key_map: dict[str, str],
    *,
    k_db: int = 80,
    k_nondb: int = 64,
    c1_thr: float = 0.35,
    include_unscored_native_only: str = "missing_formula_only",
    c3_truth_mask_pairs: set[tuple[int, str]] | None = None,
) -> pl.DataFrame:
    """Build equal-budget Native SpecWorld Offers strictly upstream of `s2`/`release`/`f0` and Stage-B judges.

    Combines:
      1. Native Zero-LightGBM DB retrieval (`native_db_df` top-`k_db` per query by `FormulaHead + Prior + SpecEmbed-v3 + S1U-v5`),
      2. Independent `C1BagGraphMatcher v4` exact-match offers (`c1_prob >= c1_thr`, guaranteed admission!),
      3. Non-DB hypotheses (`~member`) ordered strictly by Stage-1 / writer-native signals (`s1u_v5`, `q`, `fh_logp`,
         `sampled`/`w_rank` — ZERO `s2`/`release`/`f0`, ZERO Stage-B judge peeking!).
    """
    smis = slots["smiles"].to_list()
    iks = slots["ik14"].to_list()
    mkeys = [key_map.get(s or "", "") or str(ik or "")[:14] for s, ik in zip(smis, iks, strict=True)]
    sl_mk = slots.with_columns(pl.Series("metric_key", mkeys, dtype=pl.String))

    if c3_truth_mask_pairs:
        keep_ndb = [
            (int(q), str(mk or "")) not in c3_truth_mask_pairs
            for q, mk in native_db_df.select("qid", "metric_key").iter_rows()
        ]
        native_db_df = native_db_df.filter(pl.Series(keep_ndb))

    nat_top = native_db_df.group_by("qid", maintain_order=True).head(k_db).select(
        pl.col("qid").cast(pl.Int64), "metric_key", "ik14", "smiles", "formula"
    )
    qcol = "bag_id" if "bag_id" in c1_df.columns else "qid"
    kcol = "key" if "key" in c1_df.columns else "ik14"
    c1_keys = (
        c1_df.filter(pl.col("c1_prob") >= c1_thr)
        .select(pl.col(qcol).cast(pl.Int64).alias("qid"), pl.col(kcol).cast(pl.String).str.slice(0, 14).alias("metric_key"))
        .unique(["qid", "metric_key"])
    )
    nat_db_keys = (
        pl.concat([nat_top.select("qid", "metric_key"), c1_keys], how="vertical")
        .unique(["qid", "metric_key"])
        .with_columns(pl.lit(True).alias("__in_nat_db"))
    )

    sl_db = sl_mk.filter(pl.col("member").fill_null(False)).join(nat_db_keys, on=["qid", "metric_key"], how="inner")
    sl_db_present = sl_db.select("qid", "metric_key").unique().with_columns(pl.lit(True).alias("__has_sl"))
    new_db = nat_top.join(sl_db_present, on=["qid", "metric_key"], how="left").filter(pl.col("__has_sl").is_null()).drop("__has_sl")

    if include_unscored_native_only == "none":
        new_db = new_db.head(0)
    elif include_unscored_native_only == "missing_formula_only" and new_db.height > 0:
        # Only append unscored native-only DB candidates when they bring a FormulaHead-rescued formula
        # that legacy Stage-A missed completely (e.g. NP500 >10ppm rescues), avoiding NULL-physics decoy noise.
        sl_forms = sl_db.select("qid", "formula").unique().with_columns(pl.lit(True).alias("__has_f"))
        new_db = new_db.join(sl_forms, on=["qid", "formula"], how="left").filter(pl.col("__has_f").is_null()).drop("__has_f")

    if new_db.height > 0:
        new_db_aligned = new_db.with_columns(
            pl.lit(True).alias("member"),
            pl.lit(False).alias("generated"),
            pl.lit(False).alias("written"),
        )
        exprs = []
        for c, dt in sl_db.schema.items():
            if c == "__in_nat_db":
                continue
            if c in new_db_aligned.columns:
                exprs.append(pl.col(c).cast(dt))
            else:
                exprs.append(pl.lit(None, dtype=dt).alias(c))
        new_db_full = new_db_aligned.select(exprs)
        db_part = pl.concat([sl_db.drop("__in_nat_db"), new_db_full], how="vertical")
    else:
        db_part = sl_db.drop("__in_nat_db")

    # Non-DB offers: ordered strictly by Stage-1 / writer-native signals (`s1u_v5`, `q`, `fh_logp`, `w_rank`)
    # — ZERO `s2`/`release`/`f0` AND ZERO Stage-B judge peeking!
    sl_nd = sl_mk.filter(~pl.col("member").fill_null(False))
    if sl_nd.height > 0:
        n_nd = sl_nd.height
        q_nd = sl_nd["qid"].to_numpy().astype(np.int64)
        ones = np.ones(n_nd, dtype=np.bool_)
        num = np.zeros(n_nd, dtype=np.float64)
        den = np.zeros(n_nd, dtype=np.float64)
        for col, w in (
            ("s1u_v5", 0.35),
            ("q", 0.40),
            ("fh_logp", 0.25),
        ):
            if col not in sl_nd.columns:
                continue
            vals = sl_nd[col].cast(pl.Float64).to_numpy()
            z, fin = db_anchored_zscore_per_query(vals, q_nd, ones, sd_floor=0.25, missing_fill=0.0)
            num += np.where(fin, w * z, 0.0)
            den += np.where(fin, w, 0.0)
        if "w_rank" in sl_nd.columns:
            wr = sl_nd["w_rank"].cast(pl.Float64).to_numpy()
            wr_s = np.where(np.isfinite(wr), -np.log1p(np.maximum(wr, 0.0)), np.nan)
            z_w, f_w = db_anchored_zscore_per_query(wr_s, q_nd, ones, sd_floor=0.25, missing_fill=0.0)
            num += np.where(f_w, 0.15 * z_w, 0.0)
            den += np.where(f_w, 0.15, 0.0)
        nd_sc = np.where(den > 1e-8, num / np.maximum(den, 1e-8), -5.0)
        nd_part = (
            sl_nd.with_columns(pl.Series("__nd_ord", nd_sc, dtype=pl.Float64))
            .sort(["qid", "__nd_ord", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(k_nondb)
            .drop("__nd_ord")
        )
        return pl.concat([db_part, nd_part], how="vertical")
    return db_part


def _prepare_native_tape_from_slots(
    slots_sub: pl.DataFrame,
    fh_df: pl.DataFrame,
    c1_df: pl.DataFrame,
    s1u_df: pl.DataFrame,
    su_df: pl.DataFrame,
    se3_npz_path: Path,
    db_prior_df: pl.DataFrame,
    mc: FingerprintCache,
    fp_cache_dict: dict[str, np.ndarray],
    key_map: dict[str, str],
    *,
    lib_keys: set[str] | None = None,
    workers: int = 4,
) -> tuple[ProposalTape, dict[str, str]]:
    """Convert any candidate table into a 100% Zero-LightGBM `ProposalTape` with all native features attached."""
    is_m_expr = pl.col("member").fill_null(False).cast(pl.Boolean)
    is_g_expr = pl.col("generated").fill_null(False).cast(pl.Boolean)
    is_w_expr = pl.col("written").fill_null(False).cast(pl.Boolean)
    is_h_expr = (
        pl.col("hyp").fill_null(False).cast(pl.Boolean)
        if "hyp" in slots_sub.columns
        else (~is_m_expr & ~is_g_expr & ~is_w_expr)
    )
    df = slots_sub.with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        is_m_expr.alias("is_db"),
        is_g_expr.alias("is_edit"),
        is_w_expr.alias("is_written"),
        is_h_expr.alias("is_hyp"),
    )

    # Attach per-query SpecUni v29+6m NoRAG & Fwd
    for c in ("specuni_norag", "specuni_fwd"):
        if c in df.columns:
            df = df.drop(c)
    df = df.join(su_df, on=["qid", "ik14"], how="left", maintain_order="left")

    # Attach Stage1-Unified v5 (pure neural ColBERT, SwapGuard PASS)
    if "s1u_v5" in df.columns:
        df = df.drop("s1u_v5")
    df = df.join(
        s1u_df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("s1u_v5").cast(pl.Float64))
        .unique(["qid", "ik14"], keep="first"),
        on=["qid", "ik14"],
        how="left",
        maintain_order="left",
    )

    # Attach FormulaHead (±20 ppm) on (qid, formula)
    for c in ("fh_logp", "fh_prob", "abs_ppm", "fh_rank"):
        if c in df.columns:
            df = df.drop(c)
    fh_clean = (
        fh_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("formula").cast(pl.String),
            pl.col("fh_logp").cast(pl.Float64),
            pl.col("fh_prob").cast(pl.Float64),
            pl.col("abs_ppm").cast(pl.Float64),
            pl.col("fh_rank").cast(pl.Int32),
        )
        .sort(["qid", "formula", "fh_logp"], descending=[False, False, True], nulls_last=True)
        .unique(["qid", "formula"], keep="first")
    )
    df = df.join(fh_clean, on=["qid", "formula"], how="left", maintain_order="left")

    # Rename fwd6 columns cleanly if attached as fwd6_lce_bilat / fwd6_explained
    if "fwd6_lce_bilat" not in df.columns and "fwd6_bilat" in df.columns:
        df = df.rename({"fwd6_bilat": "fwd6_lce_bilat"})

    # Strip EVERY forbidden legacy LightGBM/s2/Arm1/Arm2/pc_sids column BEFORE ProposalTape deduplication
    keep_cols = [c for c in df.columns if c not in FORBIDDEN_LEGACY_COLS]
    df = df.select(keep_cols)

    # Deduplicate onto canonical (qid, metric_key) BEFORE attaching C1 v4, DB priors, and SpecEmbed-v3 analog-Tanimoto
    tape = ProposalTape.from_raw_offers(df, key_map, workers=workers)
    key_map = tape.key_map
    rows = tape.rows

    # Attach independent C1BagGraphMatcher v4 by (qid, metric_key)
    qcol = "bag_id" if "bag_id" in c1_df.columns else "qid"
    kcol = "key" if "key" in c1_df.columns else "ik14"
    c1_clean = (
        c1_df.select(
            pl.col(qcol).cast(pl.Int64).alias("qid"),
            pl.col(kcol).cast(pl.String).str.slice(0, 14).alias("metric_key"),
            pl.col("c1_prob").cast(pl.Float64),
            pl.col("c1_logit").cast(pl.Float64),
        )
        .group_by(["qid", "metric_key"])
        .agg(pl.col("c1_prob").max(), pl.col("c1_logit").max())
    )
    for c in ("c1_prob", "c1_logit"):
        if c in rows.columns:
            rows = rows.drop(c)
    rows = rows.join(c1_clean, on=["qid", "metric_key"], how="left", maintain_order="left").with_columns(
        pl.col("c1_prob").fill_null(0.0),
        pl.col("c1_logit").fill_null(-10.0),
        (pl.col("c1_prob").fill_null(0.0) >= 0.35).alias("is_c1"),
    )

    # Attach clean library_open_v2 membership (`in_library`) strictly from clean V4+H2-clean library_open_v2
    if lib_keys is not None:
        in_lib_arr = [mk in lib_keys for mk in rows["metric_key"].to_list()]
        rows = rows.with_columns(pl.Series("in_library", in_lib_arr, dtype=pl.Boolean))
    elif "in_library" not in rows.columns:
        rows = rows.with_columns(pl.lit(False).alias("in_library"))

    # Attach clean DB priors (ZERO pc_sids) + SpecEmbed-ANN v3 analog-Tanimoto
    rows = _attach_clean_db_priors(rows, db_prior_df)
    rows = _attach_se3_analog_tanimoto(rows, se3_npz_path, mc, fp_cache_dict)

    return ProposalTape(rows=rows, key_map=key_map), key_map


def _written_at_1_rate(issued: pl.DataFrame, tape_rows: pl.DataFrame) -> float:
    if issued.height == 0:
        return 0.0
    # Map (qid, smiles) -> is_written & ~is_db
    w_only = set(
        tape_rows.filter(pl.col("is_written").fill_null(False) & ~pl.col("is_db").fill_null(False))
        .select(pl.col("qid").cast(pl.Int64), "smiles")
        .iter_rows()
    )
    hits = 0
    for q, sml in issued.select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows():
        if sml and (int(q), sml[0]) in w_only:
            hits += 1
    return round(hits / issued.height, 5)


def _hyp_at_1_rate_tape(issued: pl.DataFrame, tape_rows: pl.DataFrame) -> float:
    if issued.height == 0:
        return 0.0
    nd_only = set(
        tape_rows.filter((pl.col("is_written").fill_null(False) | pl.col("is_edit").fill_null(False)) & ~pl.col("is_db").fill_null(False))
        .select(pl.col("qid").cast(pl.Int64), "smiles")
        .iter_rows()
    )
    hits = 0
    for q, sml in issued.select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows():
        if sml and (int(q), sml[0]) in nd_only:
            hits += 1
    return round(hits / issued.height, 5)


def _attach_fwd_lce_both(slots: pl.DataFrame, fwd5_p: Path, fwd6_p: Path) -> pl.DataFrame:
    out = slots
    for path, pfx in ((fwd5_p, "fwd5"), (fwd6_p, "fwd6")):
        if not path.is_file():
            continue
        f = pl.read_parquet(check_unsealed(path)).with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        b_col = f"{pfx}_lce_bilat"
        e_col = f"{pfx}_explained"
        ren = {}
        if "fwd5_lce_bilat" in f.columns:
            ren["fwd5_lce_bilat"] = b_col
        if "fwd5_explained" in f.columns:
            ren["fwd5_explained"] = e_col
        f = f.rename(ren).select("qid", "ik14", b_col, e_col).unique(["qid", "ik14"], keep="first")
        drop_c = [c for c in (b_col, e_col) if c in out.columns]
        if drop_c:
            out = out.drop(drop_c)
        out = out.join(f, on=["qid", "ik14"], how="left", maintain_order="left")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=WORK_DIR / "eval_2x2")
    ap.add_argument("--export-model", type=Path, default=_WT_ROOT / "configs/specworld_native_zero_lgbm_v1.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with usage.Scope() as scope:
        # 1) Load W1, H1, NP500 panels + Native DB offers first, then semi-join ONLY needed ik14 rows from 91M-row structures.parquet!
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )

        w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (w1_p, h1_p, np_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        np_strata = _load_np500_strata(np_p.owners)

        # Load upgraded 2-pass Zero-LightGBM Native DB Offers
        nat_db_w1 = pl.read_parquet(check_unsealed(ORACLE_DIR / "w1_native_s1u_db_offers.parquet"))
        nat_db_h1 = pl.read_parquet(check_unsealed(ORACLE_DIR / "h1_native_s1u_db_offers.parquet"))
        nat_db_np = pl.read_parquet(check_unsealed(ORACLE_DIR / "np500_native_s1u_db_offers.parquet"))

        needed_ik14 = pl.concat(
            [
                w1_p.slots.select("ik14"),
                h1_p.slots.select("ik14"),
                np_p.slots.select("ik14"),
                nat_db_w1.select("ik14"),
                nat_db_h1.select("ik14"),
                nat_db_np.select("ik14"),
            ],
            how="vertical",
        ).unique("ik14")
        st_df = (
            pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
            .select("ik14", "in_coconut", "in_lotus", "np_likeness", "pc_literature", "pc_synonyms", "pc_patents")
            .join(needed_ik14.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        cur_df = (
            pl.scan_parquet(check_unsealed(DATA / "db/curated_flags.parquet"))
            .select("ik14", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas")
            .join(needed_ik14.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        db_prior_df = st_df.join(cur_df, on="ik14", how="left", maintain_order="left")
        del st_df, cur_df, needed_ik14

        ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_sl = _attach_extra_upgraded(
            w1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet",
            tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
            iso_path=ev_ep1 / "w1_isodiff.parquet",
        )
        w1_sl = _attach_fwd_lce_both(w1_sl, V12_CACHE / "fwd5_lce_w1_k96.parquet", FWD6B_DIR / "fwd6_lce_w1_k96.parquet")

        h1_sl = _attach_extra_upgraded(
            h1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
            e2ev2_step_path=None,
            tcv3_path=V11_CACHE / "tcv3_h1.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
            iso_path=ev_ep1 / "h1_isodiff.parquet",
        )
        h1_sl = _attach_fwd_lce_both(h1_sl, V12_CACHE / "fwd5_lce_h1.parquet", FWD6B_DIR / "fwd6_lce_h1.parquet")

        np_sl = _attach_extra_upgraded(
            np_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet",
            tcv3_path=V11_CACHE / "tcv3_np500.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
            iso_path=ev_ep1 / "np500_isodiff.parquet",
        )
        np_sl = _attach_fwd_lce_both(np_sl, V12_CACHE / "fwd5_lce_np500.parquet", FWD6B_DIR / "fwd6_lce_np500.parquet")

        # Load per-query DB-anchored SpecUni v29+6m NoRAG & Fwd (ZERO cohort-SD drift, ZERO non-DB anchor leakage!)
        su_w1_k, su_w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        su_h1_k, su_h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        su_np_k, su_np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1_df = _combine_specuni_per_query_norag(
            su_w1_k, su_w1_pm, SEV2_6M_V29_SWAP_NAMES, db_keys=w1_sl.filter(pl.col("member").fill_null(False))
        )
        su_h1_df = _combine_specuni_per_query_norag(
            su_h1_k, su_h1_pm, SEV2_6M_V29_SWAP_NAMES, db_keys=h1_sl.filter(pl.col("member").fill_null(False))
        )
        su_np_df = _combine_specuni_per_query_norag(
            su_np_k, su_np_pm, SEV2_6M_V29_SWAP_NAMES, db_keys=np_sl.filter(pl.col("member").fill_null(False))
        )
        del su_w1_k, su_w1_pm, su_h1_k, su_h1_pm, su_np_k, su_np_pm

        # Load FormulaHead, C1BagGraphMatcher v4, Stage1-Unified v5
        fh_w1 = pl.read_parquet(check_unsealed(V11_CACHE / "fh_w1.parquet"))
        fh_h1 = pl.read_parquet(check_unsealed(V11_CACHE / "fh_h1.parquet"))
        fh_np = pl.read_parquet(check_unsealed(V11_CACHE / "fh_np500.parquet"))
        c1_w1 = pl.read_parquet(check_unsealed(C1V4_DIR / "w1_open2_xpol_v4_c1_scores.parquet"))
        c1_h1 = pl.read_parquet(check_unsealed(C1V4_DIR / "h1_open2_v4_c1_scores.parquet"))
        c1_np = pl.read_parquet(check_unsealed(C1V4_DIR / "np500_open2_v4_c1_scores.parquet"))
        s1u_w1 = pl.read_parquet(check_unsealed(S1U_DIR / "w1.parquet"))
        s1u_h1 = pl.read_parquet(check_unsealed(S1U_DIR / "h1.parquet"))
        s1u_np = pl.read_parquet(check_unsealed(S1U_DIR / "np500.parquet"))

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_p.owners, w1_p.slots, lib_keys, km, args.workers)
        w1_folds = make_family_folds(w1_p.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_p.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        w1_fams = w1_p.owners["family"].to_numpy()
        h1_fams = h1_p.owners["family"].to_numpy()
        np_fams = np_p.owners["family"].to_numpy()
        w1_board_w = compute_board_w1_weights(w1_p.owners, proto, cfg=bcfg)
        w1_is_c3 = (w1_p.owners["cls"].to_numpy() == "C3")

        def _w1_slices(rr: np.ndarray) -> dict[str, float]:
            sl = _detailed_w1_slices(rr, w1_p.owners)
            fsc = _forensic_slice_scores(rr, f_masks)
            is_d = w1_p.owners["is_disjoint"].fill_null(False).to_numpy().astype(bool)
            return {
                "all": sl["all"],
                "disj": round(float(rr[is_d].mean()), 5),
                "envnp": sl["envnp"],
                "envnp_db": sl["envnp_db"],
                "C1": sl["C1"],
                "C1_disj": fsc["c1_disjoint"],
                "C2": sl["C2"],
                "C2_disj": fsc["c2_disjoint"],
                "C3": sl["C3"],
                "C3_np": sl["C3_np"],
                "C3_lib": fsc["c3_top_mem_in_lib"],
                "bw": sl["bw"],
            }

        # =====================================================================
        # CELL (1, 1): Legacy w1/s2 Offers x Legacy v13-v8contract Issuer
        # =====================================================================
        v13_bundle = load_bundle(check_unsealed(V13_CHAMPION_BUNDLE))
        u64_cols = list(v13_bundle.pure_physics.engine_cols)
        # Exact v13-v8contract champion scores on Legacy Offers (Union64 live slate)
        w1_sl_u64 = _mask_scores_to_union64(w1_sl, u64_cols)
        h1_sl_u64 = _mask_scores_to_union64(h1_sl, u64_cols)
        np_sl_u64 = _mask_scores_to_union64(np_sl, u64_cols)
        sc_w1_c11, _ = score_bundle(w1_sl_u64, v13_bundle, sf_w, arm="arm2")
        sc_h1_c11, _ = score_bundle(h1_sl_u64, v13_bundle, sf_w, arm="arm2")
        sc_np_c11, _ = score_bundle(np_sl_u64, v13_bundle, sf_w, arm="arm2")
        del w1_sl_u64, h1_sl_u64, np_sl_u64

        top_w1_c11, km = issue_top25_from_scores(w1_sl, sc_w1_c11, km, workers=args.workers)
        top_h1_c11, km = issue_top25_from_scores(h1_sl, sc_h1_c11, km, workers=args.workers)
        top_np_c11, km = issue_top25_from_scores(np_sl, sc_np_c11, km, workers=args.workers)
        rr_w1_c11, _, km = eval_issued_rr(top_w1_c11, w1_p.owners, km, workers=args.workers)
        rr_h1_c11, _, km = eval_issued_rr(top_h1_c11, h1_p.owners, km, workers=args.workers)
        rr_np_c11, _, km = eval_issued_rr(top_np_c11, np_p.owners, km, workers=args.workers)
        bmg_c11 = compute_bmg_scalar(
            w1_rr=rr_w1_c11, w1_owners=w1_p.owners, h1_rr=rr_h1_c11, np500_rr=rr_np_c11, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        print(
            f"[Cell 1,1 Legacy x v13-v8contract] BMG={bmg_c11:.5f} W1={rr_w1_c11.mean():.5f} H1={rr_h1_c11.mean():.5f} NP500={rr_np_c11.mean():.5f}",
            flush=True,
        )

        # Build IDENTICAL Legacy Offer subsets (Union(K=96, Top-64 release, Top-64 s2)) for Cell (1,1) & Cell (1,2)
        mc = FingerprintCache(DATA / "cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        fp_cache_dict: dict[str, np.ndarray] = {}

        leg_w1_sub = w1_sl.filter(pl.Series(_select_legacy_union_slate_mask(w1_sl)))
        leg_h1_sub = h1_sl.filter(pl.Series(_select_legacy_union_slate_mask(h1_sl)))
        leg_np_sub = np_sl.filter(pl.Series(_select_legacy_union_slate_mask(np_sl)))

        # Evaluate Legacy v13-v8contract on BOTH matched Legacy Union64 (exact Cell 1,2 support) AND true Legacy K=96!
        sc_w1_c11_u64m, _ = score_bundle(leg_w1_sub, v13_bundle, sf_w, arm="arm2")
        sc_h1_c11_u64m, _ = score_bundle(leg_h1_sub, v13_bundle, sf_w, arm="arm2")
        sc_np_c11_u64m, _ = score_bundle(leg_np_sub, v13_bundle, sf_w, arm="arm2")
        top_w1_c11_u64m, km = issue_top25_from_scores(leg_w1_sub, sc_w1_c11_u64m, km, workers=args.workers)
        top_h1_c11_u64m, km = issue_top25_from_scores(leg_h1_sub, sc_h1_c11_u64m, km, workers=args.workers)
        top_np_c11_u64m, km = issue_top25_from_scores(leg_np_sub, sc_np_c11_u64m, km, workers=args.workers)
        rr_w1_c11_u64m, _, km = eval_issued_rr(top_w1_c11_u64m, w1_p.owners, km, workers=args.workers)
        rr_h1_c11_u64m, _, km = eval_issued_rr(top_h1_c11_u64m, h1_p.owners, km, workers=args.workers)
        rr_np_c11_u64m, _, km = eval_issued_rr(top_np_c11_u64m, np_p.owners, km, workers=args.workers)
        bmg_c11_u64m = compute_bmg_scalar(
            w1_rr=rr_w1_c11_u64m, w1_owners=w1_p.owners, h1_rr=rr_h1_c11_u64m, np500_rr=rr_np_c11_u64m, protocol_meta=proto, cfg=bcfg
        )["bmg"]

        leg_w1_k96 = w1_sl.filter(pl.Series(_select_legacy_k96_mask(w1_sl)))
        leg_h1_k96 = h1_sl.filter(pl.Series(_select_legacy_k96_mask(h1_sl)))
        leg_np_k96 = np_sl.filter(pl.Series(_select_legacy_k96_mask(np_sl)))
        sc_w1_c11_k96, _ = score_bundle(leg_w1_k96, v13_bundle, sf_w, arm="arm2")
        sc_h1_c11_k96, _ = score_bundle(leg_h1_k96, v13_bundle, sf_w, arm="arm2")
        sc_np_c11_k96, _ = score_bundle(leg_np_k96, v13_bundle, sf_w, arm="arm2")
        top_w1_c11_k96, km = issue_top25_from_scores(leg_w1_k96, sc_w1_c11_k96, km, workers=args.workers)
        top_h1_c11_k96, km = issue_top25_from_scores(leg_h1_k96, sc_h1_c11_k96, km, workers=args.workers)
        top_np_c11_k96, km = issue_top25_from_scores(leg_np_k96, sc_np_c11_k96, km, workers=args.workers)
        rr_w1_c11_k96, _, km = eval_issued_rr(top_w1_c11_k96, w1_p.owners, km, workers=args.workers)
        rr_h1_c11_k96, _, km = eval_issued_rr(top_h1_c11_k96, h1_p.owners, km, workers=args.workers)
        rr_np_c11_k96, _, km = eval_issued_rr(top_np_c11_k96, np_p.owners, km, workers=args.workers)
        bmg_c11_k96 = compute_bmg_scalar(
            w1_rr=rr_w1_c11_k96, w1_owners=w1_p.owners, h1_rr=rr_h1_c11_k96, np500_rr=rr_np_c11_k96, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        del leg_w1_k96, leg_h1_k96, leg_np_k96

        # Prepare 100% Zero-LightGBM ProposalTapes for Row 1 (Legacy Union Offers)
        tape_w1_leg, km = _prepare_native_tape_from_slots(
            leg_w1_sub, fh_w1, c1_w1, s1u_w1, su_w1_df, SE3_DIR / "w1_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )
        tape_h1_leg, km = _prepare_native_tape_from_slots(
            leg_h1_sub, fh_h1, c1_h1, s1u_h1, su_h1_df, SE3_DIR / "h1_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )
        tape_np_leg, km = _prepare_native_tape_from_slots(
            leg_np_sub, fh_np, c1_np, s1u_np, su_np_df, SE3_DIR / "np500_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )

        # Build Row 2 (2-Pass Native S1U-v5 DB + C1 v4 + Stage-1-only Non-DB Offers, ZERO s2/release/f0, ZERO Stage-B peeking!)
        def _enrich_for_stage1_nondb(sl: pl.DataFrame, s1u: pl.DataFrame, fh: pl.DataFrame) -> pl.DataFrame:
            out = sl
            for c in ("s1u_v5", "fh_logp"):
                if c in out.columns:
                    out = out.drop(c)
            s1c = s1u.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("s1u_v5").cast(pl.Float64)).unique(["qid", "ik14"], keep="first")
            out = out.join(s1c, on=["qid", "ik14"], how="left", maintain_order="left")
            fhc = fh.select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String), pl.col("fh_logp").cast(pl.Float64)).unique(["qid", "formula"], keep="first")
            return out.join(fhc, on=["qid", "formula"], how="left", maintain_order="left")

        w1_c3_truth_pairs = {
            (int(q), str(tk or "")[:14])
            for q, tk, cl in w1_p.owners.select("qid", "truth_key", "cls").iter_rows()
            if str(cl) == "C3" and tk
        }
        nat_w1_sub = _select_native_offers_from_pool(
            _enrich_for_stage1_nondb(w1_sl, s1u_w1, fh_w1),
            nat_db_w1,
            c1_w1,
            km,
            k_db=80,
            k_nondb=48,
            c3_truth_mask_pairs=w1_c3_truth_pairs,
        )
        nat_h1_sub = _select_native_offers_from_pool(_enrich_for_stage1_nondb(h1_sl, s1u_h1, fh_h1), nat_db_h1, c1_h1, km, k_db=80, k_nondb=48)
        nat_np_sub = _select_native_offers_from_pool(_enrich_for_stage1_nondb(np_sl, s1u_np, fh_np), nat_db_np, c1_np, km, k_db=80, k_nondb=48)

        # =====================================================================
        # CELL (2, 1): Native SpecWorld Offers x Legacy v13-v8contract Issuer
        # =====================================================================
        sc_w1_c21, _ = score_bundle(nat_w1_sub, v13_bundle, sf_w, arm="arm2")
        sc_h1_c21, _ = score_bundle(nat_h1_sub, v13_bundle, sf_w, arm="arm2")
        sc_np_c21, _ = score_bundle(nat_np_sub, v13_bundle, sf_w, arm="arm2")
        top_w1_c21, km = issue_top25_from_scores(nat_w1_sub, sc_w1_c21, km, workers=args.workers)
        top_h1_c21, km = issue_top25_from_scores(nat_h1_sub, sc_h1_c21, km, workers=args.workers)
        top_np_c21, km = issue_top25_from_scores(nat_np_sub, sc_np_c21, km, workers=args.workers)
        rr_w1_c21, _, km = eval_issued_rr(top_w1_c21, w1_p.owners, km, workers=args.workers)
        rr_h1_c21, _, km = eval_issued_rr(top_h1_c21, h1_p.owners, km, workers=args.workers)
        rr_np_c21, _, km = eval_issued_rr(top_np_c21, np_p.owners, km, workers=args.workers)
        bmg_c21 = compute_bmg_scalar(
            w1_rr=rr_w1_c21, w1_owners=w1_p.owners, h1_rr=rr_h1_c21, np500_rr=rr_np_c21, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        print(
            f"[Cell 2,1 Native Offers x v13-v8contract] BMG={bmg_c21:.5f} W1={rr_w1_c21.mean():.5f} H1={rr_h1_c21.mean():.5f} NP500={rr_np_c21.mean():.5f}",
            flush=True,
        )

        # Prepare 100% Zero-LightGBM ProposalTapes for Row 2 (Native SpecWorld Offers)
        tape_w1_nat, km = _prepare_native_tape_from_slots(
            nat_w1_sub, fh_w1, c1_w1, s1u_w1, su_w1_df, SE3_DIR / "w1_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )
        tape_h1_nat, km = _prepare_native_tape_from_slots(
            nat_h1_sub, fh_h1, c1_h1, s1u_h1, su_h1_df, SE3_DIR / "h1_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )
        tape_np_nat, km = _prepare_native_tape_from_slots(
            nat_np_sub, fh_np, c1_np, s1u_np, su_np_df, SE3_DIR / "np500_se3_analogs.npz", db_prior_df, mc, fp_cache_dict, km, lib_keys=lib_keys, workers=args.workers
        )

        # Helper to fit strictly 5-fold family-grouped OOF OpenSupportKeyPosterior on a W1 ProposalTape
        def _fit_oof_and_eval(
            tag: str,
            t_w1: ProposalTape,
            t_h1: ProposalTape,
            t_np: ProposalTape,
        ) -> tuple[
            OpenSupportKeyPosterior,
            list[OpenSupportKeyPosterior],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            pl.DataFrame,
            pl.DataFrame,
            pl.DataFrame,
            dict,
        ]:
            # Truth mask on W1 canonical metric_key rows
            q_truth = {int(q): str(tk or "")[:14] for q, tk in w1_p.owners.select("qid", "truth_key").iter_rows()}
            w1_tmask = np.array(
                [bool(mk and mk == q_truth.get(int(q), "")) for q, mk in t_w1.rows.select("qid", "metric_key").iter_rows()],
                dtype=np.bool_,
            )
            row_f = np.array([q_to_fold.get(int(q), -1) for q in t_w1.rows["qid"].to_list()], dtype=np.int32)
            o_qids = w1_p.owners["qid"].to_numpy().astype(np.int64)

            fold_models: list[OpenSupportKeyPosterior] = []
            oof_issued_parts: list[pl.DataFrame] = []
            oof_qstates_parts: list[pl.DataFrame] = []
            oof_u_db = np.zeros(t_w1.rows.height, dtype=np.float64)
            oof_u_nd = np.zeros(t_w1.rows.height, dtype=np.float64)
            oof_kp = np.zeros(t_w1.rows.height, dtype=np.float64)
            reg = JudgeRegistry(DEFAULT_PHYSICS_ENGINES)

            for f in range(5):
                tr_row = row_f != f
                va_row = row_f == f
                tr_own = w1_folds != f
                m_f = OpenSupportKeyPosterior.fit(
                    t_w1.rows.filter(pl.Series(tr_row)),
                    w1_tmask[tr_row],
                    o_qids[tr_own],
                    w1_is_c3[tr_own],
                    w1_board_w[tr_own],
                    registry=reg,
                    enforce_no_lightgbm=False,  # comparison harness imported v8_unify.replay for Cell (1,1)
                )
                fold_models.append(m_f)
                va_rows = t_w1.rows.filter(pl.Series(va_row))
                va_tape = ProposalTape(rows=va_rows, key_map=t_w1.key_map)
                iss_f, qs_f, kp_f = m_f.issue_top25(va_tape, registry=reg, k=25, enforce_no_lightgbm=False)
                oof_issued_parts.append(iss_f)
                oof_qstates_parts.append(qs_f)
                oof_kp[va_row] = kp_f
                fm_va = build_native_feature_matrices(va_rows, reg, c1_gate_thr=m_f.c1_gate_thr)
                oof_u_db[va_row] = (
                    np.column_stack([fm_va[c] for c in m_f.db_feature_names]) @ np.asarray(m_f.w_db, dtype=np.float64)
                )
                oof_u_nd[va_row] = (
                    np.column_stack([fm_va[c] for c in m_f.nondb_feature_names]) @ np.asarray(m_f.w_nondb, dtype=np.float64)
                )

            avg_model = average_posteriors(fold_models)
            oof_issued_w1 = pl.concat(oof_issued_parts, how="vertical").sort("qid")
            oof_qs_w1 = pl.concat(oof_qstates_parts, how="vertical").sort("qid")

            iss_h1, qs_h1, kp_h1 = avg_model.issue_top25(t_h1, registry=reg, k=25, enforce_no_lightgbm=False)
            iss_np, qs_np, kp_np = avg_model.issue_top25(t_np, registry=reg, k=25, enforce_no_lightgbm=False)

            rr_w1, _, _ = eval_issued_rr(oof_issued_w1, w1_p.owners, km, workers=args.workers)
            rr_h1, _, _ = eval_issued_rr(iss_h1, h1_p.owners, km, workers=args.workers)
            rr_np, _, _ = eval_issued_rr(iss_np, np_p.owners, km, workers=args.workers)
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_p.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )["bmg"]

            # 3-Oracle Decomposition on the EXACT SAME ProposalTape (strictly OOF on W1, zero-shot on H1 & NP500):
            #   (a) Offer Recall Ceiling (add missing truth),
            #   (b) Perfect Within-Channel Order (truth ranked #1 inside its channel, keeping actual cross-channel mass),
            #   (c) Perfect DB-vs-NonDB Conflict Resolution (oracle channel selection, keeping actual within-channel order).
            def _oracle_decomp(
                tape: ProposalTape,
                owners: pl.DataFrame,
                u_db_v: np.ndarray,
                u_nd_v: np.ndarray,
                kp_v: np.ndarray,
                rr_act: np.ndarray,
                is_c3_arr: np.ndarray,
            ) -> dict[str, float]:
                qt = {int(q): str(tk or "")[:14] for q, tk in owners.select("qid", "truth_key").iter_rows()}
                qc3 = {int(q): bool(c) for q, c in zip(owners["qid"].to_list(), is_c3_arr.tolist(), strict=True)}
                rows = tape.rows
                q_arr = rows["qid"].to_numpy().astype(np.int64)
                mk_list = rows["metric_key"].to_list()
                is_db_v = rows["is_db"].fill_null(False).to_numpy().astype(np.bool_)
                is_t = np.array([bool(mk and mk == qt.get(int(q), "")) for q, mk in zip(q_arr.tolist(), mk_list, strict=True)], dtype=np.bool_)
                # (a) Offer recall ceiling
                hit_q = set(q_arr[is_t].tolist())
                offer_rec = np.array([1.0 if int(q) in hit_q else 0.0 for q in owners["qid"].to_list()], dtype=np.float64)
                # (c) Oracle channel resolution (keep actual u_db on DB-present, u_nd on C3)
                sc_c = np.where(
                    np.array([qc3.get(int(q), False) for q in q_arr.tolist()], dtype=np.bool_),
                    np.where(~is_db_v, u_nd_v, -1e9),
                    np.where(is_db_v, u_db_v, -1e9),
                )
                # (b) Oracle within-channel ordering (if truth is in a channel, give it that channel's total mass!)
                sc_b = kp_v.copy()
                order_q = np.argsort(q_arr, kind="mergesort")
                qo = q_arr[order_q]
                beg_q = np.flatnonzero(np.r_[True, np.diff(qo) != 0])
                end_q = np.r_[beg_q[1:], len(qo)]
                for b, e in zip(beg_q, end_q, strict=True):
                    idx = order_q[b:e]
                    for ch_m in (is_db_v[idx], ~is_db_v[idx]):
                        sub_i = idx[ch_m]
                        if len(sub_i) == 0:
                            continue
                        t_sub = sub_i[is_t[sub_i]]
                        if len(t_sub) > 0:
                            # Give truth the top key probability within its channel (exact perfect within-channel order!)
                            sc_b[t_sub[0]] = float(np.max(kp_v[sub_i])) + 1e-9

                def _rr_from_vec(vec: np.ndarray) -> np.ndarray:
                    sd = rows.select("qid", "metric_key", "smiles").with_columns(pl.Series("__s", vec)).sort(["qid", "__s", "metric_key"], descending=[False, True, False])
                    q_o, s_o = [], []
                    for (q,), g in sd.group_by("qid", maintain_order=True):
                        q_o.append(int(q))
                        s_o.append(g["smiles"].to_list()[:25])
                    rr_o, _, _ = eval_issued_rr(pl.DataFrame({"qid": q_o, "smiles": s_o}), owners, km, workers=args.workers)
                    return rr_o

                rr_c = _rr_from_vec(sc_c)
                rr_b = _rr_from_vec(sc_b)
                return {
                    "actual_mrr": round(float(rr_act.mean()), 5),
                    "oracle_c_channel_conflict_mrr": round(float(rr_c.mean()), 5),
                    "gap_channel_conflict": round(float(rr_c.mean() - rr_act.mean()), 5),
                    "oracle_b_within_channel_mrr": round(float(rr_b.mean()), 5),
                    "gap_within_channel": round(float(rr_b.mean() - rr_act.mean()), 5),
                    "oracle_a_offer_recall_ceiling": round(float(offer_rec.mean()), 5),
                    "gap_offer_missing": round(float(1.0 - offer_rec.mean()), 5),
                }

            fm_h1 = build_native_feature_matrices(t_h1.rows, reg, c1_gate_thr=avg_model.c1_gate_thr)
            u_db_h1 = np.column_stack([fm_h1[c] for c in avg_model.db_feature_names]) @ np.asarray(avg_model.w_db)
            u_nd_h1 = np.column_stack([fm_h1[c] for c in avg_model.nondb_feature_names]) @ np.asarray(avg_model.w_nondb)
            fm_np = build_native_feature_matrices(t_np.rows, reg, c1_gate_thr=avg_model.c1_gate_thr)
            u_db_np = np.column_stack([fm_np[c] for c in avg_model.db_feature_names]) @ np.asarray(avg_model.w_db)
            u_nd_np = np.column_stack([fm_np[c] for c in avg_model.nondb_feature_names]) @ np.asarray(avg_model.w_nondb)

            oracle_decomp = {
                "w1_all": _oracle_decomp(t_w1, w1_p.owners, oof_u_db, oof_u_nd, oof_kp, rr_w1, w1_is_c3),
                "h1": _oracle_decomp(t_h1, h1_p.owners, u_db_h1, u_nd_h1, kp_h1, rr_h1, np.zeros(h1_p.owners.height, dtype=bool)),
                "np500": _oracle_decomp(t_np, np_p.owners, u_db_np, u_nd_np, kp_np, rr_np, np.zeros(np_p.owners.height, dtype=bool)),
            }

            stats = {
                "bmg": round(float(bmg), 5),
                "w1": _w1_slices(rr_w1),
                "h1": round(float(rr_h1.mean()), 5),
                "np500": _np500_strata_mrr(rr_np, np_strata),
                "oracle_3way_decomposition": oracle_decomp,
                "diagnostics": {
                    "w1_wri_at_1": _written_at_1_rate(oof_issued_w1, t_w1.rows),
                    "w1_hyp_at_1": _hyp_at_1_rate_tape(oof_issued_w1, t_w1.rows),
                    "h1_wri_at_1": _written_at_1_rate(iss_h1, t_h1.rows),
                    "h1_hyp_at_1": _hyp_at_1_rate_tape(iss_h1, t_h1.rows),
                    "np500_wri_at_1": _written_at_1_rate(iss_np, t_np.rows),
                    "np500_hyp_at_1": _hyp_at_1_rate_tape(iss_np, t_np.rows),
                    "w1_p_in_db_mean": round(float(oof_qs_w1["p_in_db"].mean()), 4),
                    "w1_p_absent_mean": round(float(oof_qs_w1["p_absent"].mean()), 4),
                    "h1_p_in_db_mean": round(float(qs_h1["p_in_db"].mean()), 4),
                    "h1_p_absent_mean": round(float(qs_h1["p_absent"].mean()), 4),
                    "np500_p_in_db_mean": round(float(qs_np["p_in_db"].mean()), 4),
                    "np500_p_absent_mean": round(float(qs_np["p_absent"].mean()), 4),
                    "tau_db": round(float(avg_model.tau_db), 4),
                    "tau_nondb": round(float(avg_model.tau_nondb), 4),
                    "rho_cov_edit": round(float(avg_model.rho_cov_edit), 4),
                    "rho_cov_written_only": round(float(avg_model.rho_cov_written_only), 4),
                },
            }
            print(
                f"[{tag}] BMG={bmg:.5f} W1={rr_w1.mean():.5f} (C1={stats['w1']['C1']:.5f} C2={stats['w1']['C2']:.5f} C3={stats['w1']['C3']:.5f} C3_np={stats['w1']['C3_np']:.5f} C3_lib={stats['w1']['C3_lib']:.5f} EnvNP_DB={stats['w1']['envnp_db']:.5f}) H1={rr_h1.mean():.5f} NP500={rr_np.mean():.5f}",
                flush=True,
            )
            return avg_model, fold_models, rr_w1, rr_h1, rr_np, oof_qs_w1, qs_h1, qs_np, stats

        # =====================================================================
        # CELL (1, 2): Legacy w1/s2 Offers x Native Zero-LightGBM Posterior
        # =====================================================================
        model_c12, folds_c12, rr_w1_c12, rr_h1_c12, rr_np_c12, qs_w1_c12, qs_h1_c12, qs_np_c12, stats_c12 = _fit_oof_and_eval(
            "Cell 1,2 Legacy Offers x Native Zero-LGBM", tape_w1_leg, tape_h1_leg, tape_np_leg
        )

        # =====================================================================
        # CELL (2, 2): Native SpecWorld Offers x Native Zero-LightGBM Posterior
        # =====================================================================
        model_c22, folds_c22, rr_w1_c22, rr_h1_c22, rr_np_c22, qs_w1_c22, qs_h1_c22, qs_np_c22, stats_c22 = _fit_oof_and_eval(
            "Cell 2,2 Native Offers x Native Zero-LGBM", tape_w1_nat, tape_h1_nat, tape_np_nat
        )
        model_c22.save(args.export_model)
        tape_h1_nat.rows.write_parquet(args.out_dir / "h1_native_offers.parquet")

        # =====================================================================
        # PAIRED FAMILY-CLUSTER BOOTSTRAPS (Cell 1,2 & Cell 2,2 vs Cell 1,1)
        # =====================================================================
        def _boot_vs(rr_new_w1, rr_new_h1, rr_new_np, rr_ref_w1, rr_ref_h1, rr_ref_np) -> dict:
            out = {}
            out["w1_all"] = paired_family_bootstrap(rr_ref_w1, rr_new_w1, w1_fams, draws=args.n_boot, seed=42)
            out["w1_c1"] = paired_family_bootstrap(
                rr_ref_w1[w1_p.owners["cls"].to_numpy() == "C1"],
                rr_new_w1[w1_p.owners["cls"].to_numpy() == "C1"],
                w1_fams[w1_p.owners["cls"].to_numpy() == "C1"],
                draws=args.n_boot,
                seed=42,
            )
            out["w1_c2"] = paired_family_bootstrap(
                rr_ref_w1[w1_p.owners["cls"].to_numpy() == "C2"],
                rr_new_w1[w1_p.owners["cls"].to_numpy() == "C2"],
                w1_fams[w1_p.owners["cls"].to_numpy() == "C2"],
                draws=args.n_boot,
                seed=42,
            )
            out["w1_envnp"] = paired_family_bootstrap(
                rr_ref_w1[w1_p.owners["pool"].to_numpy() == "np"],
                rr_new_w1[w1_p.owners["pool"].to_numpy() == "np"],
                w1_fams[w1_p.owners["pool"].to_numpy() == "np"],
                draws=args.n_boot,
                seed=42,
            )
            out["h1"] = paired_family_bootstrap(rr_ref_h1, rr_new_h1, h1_fams, draws=args.n_boot, seed=42)
            out["np500"] = paired_family_bootstrap(rr_ref_np, rr_new_np, np_fams, draws=args.n_boot, seed=42)
            return out

        boot_c12_vs_c11 = _boot_vs(rr_w1_c12, rr_h1_c12, rr_np_c12, rr_w1_c11, rr_h1_c11, rr_np_c11)
        boot_c22_vs_c11 = _boot_vs(rr_w1_c22, rr_h1_c22, rr_np_c22, rr_w1_c11, rr_h1_c11, rr_np_c11)

        # =====================================================================
        # SWAPGUARD AUDIT (500q right vs perm, Pure Physics + Chemical Prior Ablation!)
        # =====================================================================
        sg_right, sg_perm, sg_queries = load_swapguard_tables(DATA)

        def _attach_sg_engines(df_sg: pl.DataFrame, split: str) -> pl.DataFrame:
            out = df_sg.with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.lit(True).alias("is_db"))
            su_sg = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, split, include_v29=True)
            for c in ("specuni_norag", "specuni_fwd"):
                if c in out.columns:
                    out = out.drop(c)
            out = out.join(su_sg.select("qid", "ik14", "specuni_norag", "specuni_fwd").unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
            for p_path, col_src, col_dst in (
                (V12_CACHE / f"fwd5_lce_sg_{split}.parquet", "fwd5_lce_bilat", "fwd5_lce_bilat"),
                (V12_CACHE / f"fwd5_lce_sg_{split}.parquet", "fwd5_explained", "fwd5_explained"),
                (FWD6B_DIR / f"fwd6_lce_sg_{split}.parquet", "fwd5_lce_bilat", "fwd6_lce_bilat"),
                (FWD6B_DIR / f"fwd6_lce_sg_{split}.parquet", "fwd5_explained", "fwd6_explained"),
                (DEFAULT_STEPPED_DIR / f"e2ev2_step_sg_{split}.parquet", "phys_e2e_tta", "e2e_v2_score"),
                (V11_CACHE / f"tcv3_sg_{split}.parquet", "tc_v3_norag", "tc_v3_norag"),
                (S1U_DIR / f"sg_{split}.parquet", "s1u_v5", "s1u_v5"),
            ):
                if p_path.is_file():
                    e_df = pl.read_parquet(check_unsealed(p_path)).select(
                        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col(col_src).cast(pl.Float64).alias(col_dst)
                    ).unique(["qid", "ik14"], keep="first")
                    if col_dst in out.columns:
                        out = out.drop(col_dst)
                    out = out.join(e_df, on=["qid", "ik14"], how="left", maintain_order="left")
            return out

        sg_r_en = _attach_sg_engines(sg_right, "right")
        sg_p_en = _attach_sg_engines(sg_perm, "perm")
        reg = JudgeRegistry(DEFAULT_PHYSICS_ENGINES)
        reg_norag = JudgeRegistry([e for e in DEFAULT_PHYSICS_ENGINES if e.rag_free])
        sg_r_nr, sg_p_nr = score_pure_physics_swapguard(sg_r_en, sg_p_en, reg_norag)
        sg_norag_res = evaluate_swapguard(sg_right, sg_perm, sg_queries, sg_r_nr, sg_p_nr)
        sg_r_sc, sg_p_sc = score_pure_physics_swapguard(sg_r_en, sg_p_en, reg)
        sg_phys_res = evaluate_swapguard(sg_right, sg_perm, sg_queries, sg_r_sc, sg_p_sc)

        # Learned physics-only weights from model_c22 on SwapGuard
        phys_w_map = {
            nm: w
            for nm, w in zip(model_c22.db_feature_names, model_c22.w_db, strict=True)
            if nm
            in {
                "phys_consensus",
                "phys_wf_z",
                "phys_wf_su_nr",
                "phys_wf_fwd",
                "phys_wf_e2e",
                "phys_min3",
                "phys_neg_std",
                "z_su_nr",
                "z_su_fwd",
                "z_fwd5",
                "z_fwd6b",
                "z_fwd45",
                "z_fwd40_bilat",
                "z_e2e_v2",
                "z_e2e_v10",
                "z_tc3_nr",
                "z_tc_v7b",
                "z_s1u_v5",
                "fwd_expl_mean",
            }
        }
        sg_r_lw, sg_p_lw = score_pure_physics_swapguard(sg_r_en, sg_p_en, reg, w_db_phys=phys_w_map)
        sg_learned_res = evaluate_swapguard(sg_right, sg_perm, sg_queries, sg_r_lw, sg_p_lw)

        # Explicit Chemical Prior Ablation on SwapGuard (attach clean DB priors to sg_right/sg_perm, zero in_library/C1)
        sg_iks = pl.concat([sg_right.select("ik14"), sg_perm.select("ik14")], how="vertical").unique("ik14")
        sg_st = (
            pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
            .select("ik14", "in_coconut", "in_lotus", "np_likeness", "pc_literature", "pc_synonyms", "pc_patents")
            .join(sg_iks.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        sg_cur = (
            pl.scan_parquet(check_unsealed(DATA / "db/curated_flags.parquet"))
            .select("ik14", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas")
            .join(sg_iks.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        sg_prior_df = sg_st.join(sg_cur, on="ik14", how="left", maintain_order="left")
        sg_r_pr = _attach_clean_db_priors(sg_r_en, sg_prior_df)
        sg_p_pr = _attach_clean_db_priors(sg_p_en, sg_prior_df)
        keep_sg_r = [c for c in sg_r_pr.columns if c not in FORBIDDEN_LEGACY_COLS]
        keep_sg_p = [c for c in sg_p_pr.columns if c not in FORBIDDEN_LEGACY_COLS]
        fm_sgr = build_native_feature_matrices(sg_r_pr.select(keep_sg_r), reg, c1_gate_thr=model_c22.c1_gate_thr)
        fm_sgp = build_native_feature_matrices(sg_p_pr.select(keep_sg_p), reg, c1_gate_thr=model_c22.c1_gate_thr)
        prior_and_phys_cols = set(phys_w_map.keys()) | {
            "in_np_db_gated",
            "in_np_db",
            "np_likeness_fill",
            "log_pc_lit",
            "log_pc_syn",
            "log_pc_pat",
            "n_curated_dbs",
            "prior_wf_z",
            "low_prior_x_phys",
        }
        w_sg_pr = np.array([w if nm in prior_and_phys_cols else 0.0 for nm, w in zip(model_c22.db_feature_names, model_c22.w_db, strict=True)])
        sg_r_wp = np.column_stack([fm_sgr[c] for c in model_c22.db_feature_names]) @ w_sg_pr
        sg_p_wp = np.column_stack([fm_sgp[c] for c in model_c22.db_feature_names]) @ w_sg_pr
        sg_with_prior_res = evaluate_swapguard(sg_right, sg_perm, sg_queries, sg_r_wp, sg_p_wp)

        print(f"[SwapGuard PurePhys NoRAG] {sg_norag_res}", flush=True)
        print(f"[SwapGuard Full Neural Judge] {sg_phys_res}", flush=True)
        print(f"[SwapGuard Learned Phys Weights] {sg_learned_res}", flush=True)
        print(f"[SwapGuard Ablation: Learned Phys + Clean Prior] {sg_with_prior_res}", flush=True)

        # =====================================================================
        # MIXTURE SENSITIVITY STRESS TEST (DB-Present vs DB-Omitted vs DB-Absent)
        # =====================================================================
        def _omitted_stress(name: str, tape: ProposalTape, owners: pl.DataFrame, model: OpenSupportKeyPosterior) -> dict:
            q_tk = {int(q): str(tk or "")[:14] for q, tk in owners.select("qid", "truth_key").iter_rows()}
            keep_mask = [
                not (bool(is_db) and mk == q_tk.get(int(q), ""))
                for q, mk, is_db in tape.rows.select("qid", "metric_key", "is_db").iter_rows()
            ]
            t_omi = ProposalTape(rows=tape.rows.filter(pl.Series(keep_mask)), key_map=tape.key_map)
            iss_orig, qs_orig, _ = model.issue_top25(tape, registry=reg, k=25, enforce_no_lightgbm=False)
            iss_omi, qs_omi, _ = model.issue_top25(t_omi, registry=reg, k=25, enforce_no_lightgbm=False)
            return {
                "panel": name,
                "p_omitted_present": round(float(qs_orig["p_omitted"].mean()), 5),
                "p_omitted_deleted": round(float(qs_omi["p_omitted"].mean()), 5),
                "delta_p_omitted": round(float(qs_omi["p_omitted"].mean() - qs_orig["p_omitted"].mean()), 5),
                "p_in_db_present": round(float(qs_orig["p_in_db"].mean()), 5),
                "p_in_db_deleted": round(float(qs_omi["p_in_db"].mean()), 5),
                "wri_at_1_present": _written_at_1_rate(iss_orig, tape.rows),
                "wri_at_1_deleted": _written_at_1_rate(iss_omi, t_omi.rows),
            }

        # Strict per-held-fold OOF helper for W1 C3/np (97q) writer stress + exact 3-failure-mode breakdown!
        c3np_qids = set(w1_p.owners.filter((pl.col("pool") == "np") & (pl.col("cls") == "C3"))["qid"].cast(pl.Int64).to_list())
        c3np_owners = w1_p.owners.filter(pl.col("qid").cast(pl.Int64).is_in(list(c3np_qids)))
        c3np_qt = {int(q): str(tk or "")[:14] for q, tk in c3np_owners.select("qid", "truth_key").iter_rows()}

        def _eval_c3np_oof_stress(
            tape_sub_rows: pl.DataFrame,
            fold_mdls: list[OpenSupportKeyPosterior],
            *,
            strip_c2_on_nondb: bool = False,
        ) -> dict:
            rows = tape_sub_rows
            if strip_c2_on_nondb:
                # Exact blind Pass-2 / GC v3 written regime: strip c2 q/pmi/prior/sampled/w_rank on non-DB offers
                # so written offers are judged strictly by common-scale pure physics + FormulaHead + SpecEmbed-v3!
                is_nd_e = ~pl.col("is_db").fill_null(False)
                exprs = []
                for c in ("q", "pmi", "prior", "sampled", "w_rank", "writer_score"):
                    if c in rows.columns:
                        exprs.append(pl.when(is_nd_e).then(None).otherwise(pl.col(c)).alias(c))
                if exprs:
                    rows = rows.with_columns(exprs)
            rf = np.array([q_to_fold.get(int(q), -1) for q in rows["qid"].to_list()], dtype=np.int32)
            iss_parts, qs_parts, nd_only_parts = [], [], []
            for f in range(5):
                vm = rf == f
                if not vm.any():
                    continue
                sub_f = rows.filter(pl.Series(vm))
                iss_f, qs_f, _ = fold_mdls[f].issue_top25(ProposalTape(rows=sub_f, key_map=km), registry=reg, k=25, enforce_no_lightgbm=False)
                iss_parts.append(iss_f)
                qs_parts.append(qs_f)
                # Within-nonDB-only ordering for failure mode (b) vs (c)
                fm_f = build_native_feature_matrices(sub_f, reg, c1_gate_thr=fold_mdls[f].c1_gate_thr)
                nd_m = fm_f["is_nondb"]
                if nd_m.any():
                    sub_nd = sub_f.filter(pl.Series(nd_m))
                    u_nd_f = np.column_stack([fm_f[c][nd_m] for c in fold_mdls[f].nondb_feature_names]) @ np.asarray(fold_mdls[f].w_nondb)
                    s_nd = sub_nd.select("qid", "metric_key", "smiles").with_columns(pl.Series("__u", u_nd_f)).sort(["qid", "__u", "metric_key"], descending=[False, True, False])
                    qo, so = [], []
                    for (q,), g in s_nd.group_by("qid", maintain_order=True):
                        qo.append(int(q))
                        so.append(g["smiles"].to_list()[:25])
                    nd_only_parts.append(pl.DataFrame({"qid": qo, "smiles": so}))

            iss_all = pl.concat(iss_parts, how="vertical").sort("qid")
            qs_all = pl.concat(qs_parts, how="vertical").sort("qid")
            rr_full, rk_full, _ = eval_issued_rr(iss_all, c3np_owners, km, workers=args.workers)
            if nd_only_parts:
                iss_nd = pl.concat(nd_only_parts, how="vertical").sort("qid")
                rr_nd, rk_nd, _ = eval_issued_rr(iss_nd, c3np_owners, km, workers=args.workers)
            else:
                rr_nd = np.zeros(c3np_owners.height, dtype=np.float64)
                rk_nd = np.zeros(c3np_owners.height, dtype=np.int64)

            # Exact 3-failure-mode accounting over the 97 queries:
            offered_q = set(
                rows.filter(~pl.col("is_db").fill_null(False))
                .select("qid", "metric_key")
                .filter(pl.struct(["qid", "metric_key"]).map_elements(lambda r: r["metric_key"] == c3np_qt.get(int(r["qid"]), ""), return_dtype=pl.Boolean))["qid"]
                .to_list()
            )
            n_q = int(c3np_owners.height)
            n_offered = len(offered_q)
            n_beat_writers_top1 = int(np.sum(rk_nd == 1))
            n_beat_db_top1 = int(np.sum(rk_full == 1))
            n_lost_to_other_writer = int(n_offered - n_beat_writers_top1)
            n_lost_to_db = int(np.sum((rk_nd == 1) & (rk_full != 1)))
            return {
                "n": n_q,
                "oof_strict_per_fold": True,
                "mode_a_truth_offered": n_offered,
                "mode_b_truth_beat_other_writers_top1": n_beat_writers_top1,
                "mode_b_within_writer_mrr": round(float(rr_nd.mean()), 5),
                "mode_b_lost_to_other_writer": n_lost_to_other_writer,
                "mode_c_truth_beat_db_top1": n_beat_db_top1,
                "mode_c_lost_to_db_after_beating_writers": n_lost_to_db,
                "full_issued_mrr": round(float(rr_full.mean()), 5),
                "hyp_at_1": _hyp_at_1_rate_tape(iss_all, rows),
                "p_absent_mean": round(float(qs_all["p_absent"].mean()), 4),
            }

        # Stress 2A: Matched Legacy DB + Written-only rows on W1 C3/np (97q) (strictly held-fold OOF on IDENTICAL slate!)
        c3np_leg_dbw = leg_w1_sub.filter(
            pl.col("qid").cast(pl.Int64).is_in(list(c3np_qids)) & (pl.col("member").fill_null(False) | pl.col("written").fill_null(False))
        ).with_columns(
            pl.when(pl.col("written").fill_null(False) & ~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("f0")).alias("f0"),
            pl.when(pl.col("written").fill_null(False) & ~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("s2")).alias("s2"),
            pl.when(pl.col("written").fill_null(False) & ~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("a")).alias("a"),
            pl.when(pl.col("written").fill_null(False) & ~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("q")).alias("q"),
            pl.when(pl.col("written").fill_null(False) & ~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("pmi")).alias("pmi"),
        )
        sc_c3np_leg_dbw, _ = score_bundle(c3np_leg_dbw, v13_bundle, sf_w, arm="arm2")
        top_c3np_leg_dbw, km = issue_top25_from_scores(c3np_leg_dbw, sc_c3np_leg_dbw, km, workers=args.workers)
        rr_c3np_leg_dbw, _, km = eval_issued_rr(top_c3np_leg_dbw, c3np_owners, km, workers=args.workers)
        t_c3np_dbw_rows = tape_w1_leg.rows.filter(
            pl.col("qid").cast(pl.Int64).is_in(list(c3np_qids))
            & (pl.col("is_db").fill_null(False) | (pl.col("is_written").fill_null(False) & ~pl.col("is_db").fill_null(False)))
        )
        nat_c3np_dbw_oof = _eval_c3np_oof_stress(t_c3np_dbw_rows, folds_c12, strip_c2_on_nondb=True)
        nat_c3np_dbw_oof["legacy_v13_v8contract_mrr"] = round(float(rr_c3np_leg_dbw.mean()), 5)
        nat_c3np_dbw_oof["delta_vs_legacy"] = round(float(nat_c3np_dbw_oof["full_issued_mrr"] - rr_c3np_leg_dbw.mean()), 5)

        # Stress 2B: Matched c2-Stripped Non-DB Stress Test on W1 C3/np (97q) (IDENTICAL leg_w1_sub slate for BOTH arms!)
        # Strips f0/s2/a/q/pmi/prior/sampled/w_rank on non-DB offers to isolate common-scale pure-physics survival
        # without c2 scores (NOTE: simulated on archived 87/97-recall non-DB slate, NOT live 42/97 GC v3 writes!).
        c3np_leg_pass2 = leg_w1_sub.filter(pl.col("qid").cast(pl.Int64).is_in(list(c3np_qids))).with_columns(
            pl.when(~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("f0")).alias("f0"),
            pl.when(~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("s2")).alias("s2"),
            pl.when(~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("a")).alias("a"),
            pl.when(~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("q")).alias("q"),
            pl.when(~pl.col("member").fill_null(False)).then(None).otherwise(pl.col("pmi")).alias("pmi"),
            pl.when(~pl.col("member").fill_null(False)).then(True).otherwise(False).alias("written"),
            pl.lit(False).alias("generated"),
        )
        sc_c3np_leg_p2, _ = score_bundle(c3np_leg_pass2, v13_bundle, sf_w, arm="arm2")
        top_c3np_leg_p2, km = issue_top25_from_scores(c3np_leg_pass2, sc_c3np_leg_p2, km, workers=args.workers)
        rr_c3np_leg_p2, _, km = eval_issued_rr(top_c3np_leg_p2, c3np_owners, km, workers=args.workers)

        t_c3np_p2_rows = tape_w1_leg.rows.filter(pl.col("qid").cast(pl.Int64).is_in(list(c3np_qids))).with_columns(
            pl.when(~pl.col("is_db").fill_null(False)).then(True).otherwise(False).alias("is_written"),
            pl.lit(False).alias("is_edit"),
            pl.lit(False).alias("is_hyp"),
        )
        nat_c3np_p2_oof = _eval_c3np_oof_stress(t_c3np_p2_rows, folds_c12, strip_c2_on_nondb=True)
        nat_c3np_p2_oof["legacy_v13_v8contract_mrr"] = round(float(rr_c3np_leg_p2.mean()), 5)
        nat_c3np_p2_oof["delta_vs_legacy"] = round(float(nat_c3np_p2_oof["full_issued_mrr"] - rr_c3np_leg_p2.mean()), 5)
        nat_c3np_p2_oof["note"] = "Simulated c2-stripped non-DB stress on matched archived W1 C3/np slate (NOT live 42/97 GC v3 writes)"

        mixture_stress = {
            "h1_omitted": _omitted_stress("H1", tape_h1_nat, h1_p.owners, model_c22),
            "np500_omitted": _omitted_stress("NP500", tape_np_nat, np_p.owners, model_c22),
            "w1_c3np_legacy_written_only_97q_oof": nat_c3np_dbw_oof,
            "w1_c3np_c2stripped_nondb_97q_oof": nat_c3np_p2_oof,
        }
        print("[Mixture Stress]", json.dumps(mixture_stress, indent=2), flush=True)

        # Assemble final comprehensive report
        report = {
            "matrix_2x2": {
                "cell_11_legacy_offers_x_v13_v8contract_full_union64": {
                    "bmg": round(float(bmg_c11), 5),
                    "w1": _w1_slices(rr_w1_c11),
                    "h1": round(float(rr_h1_c11.mean()), 5),
                    "np500": _np500_strata_mrr(rr_np_c11, np_strata),
                },
                "cell_11_legacy_offers_x_v13_v8contract_matched_union64": {
                    "bmg": round(float(bmg_c11_u64m), 5),
                    "w1": _w1_slices(rr_w1_c11_u64m),
                    "h1": round(float(rr_h1_c11_u64m.mean()), 5),
                    "np500": _np500_strata_mrr(rr_np_c11_u64m, np_strata),
                },
                "cell_11_legacy_offers_x_v13_v8contract_true_k96": {
                    "bmg": round(float(bmg_c11_k96), 5),
                    "w1": _w1_slices(rr_w1_c11_k96),
                    "h1": round(float(rr_h1_c11_k96.mean()), 5),
                    "np500": _np500_strata_mrr(rr_np_c11_k96, np_strata),
                },
                "cell_12_legacy_offers_x_native_zero_lgbm": stats_c12,
                "cell_21_native_2pass_offers_x_v13_v8contract": {
                    "bmg": round(float(bmg_c21), 5),
                    "w1": _w1_slices(rr_w1_c21),
                    "h1": round(float(rr_h1_c21.mean()), 5),
                    "np500": _np500_strata_mrr(rr_np_c21, np_strata),
                },
                "cell_22_native_2pass_offers_x_native_zero_lgbm": stats_c22,
            },
            "paired_bootstraps": {
                "cell_12_vs_cell_11_full_union64": boot_c12_vs_c11,
                "cell_22_vs_cell_11_full_union64": boot_c22_vs_c11,
            },
            "swapguard": {
                "pure_physics_norag": sg_norag_res,
                "full_neural_judge": sg_phys_res,
                "learned_physics_weights": sg_learned_res,
                "ablation_learned_phys_plus_clean_prior": sg_with_prior_res,
                "e2e_v2_step_sg_coverage_note": "e2ev2_step_sg covers top-candidate subset (~16.6% of sg rows); fwd5/6+specuni+tcv3+fwd45+fwd40+e2e_v10 cover 100%",
                "c1_v4_cited_w1_perm_fp": "0 / 2,736 (0.000%) [cited: docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md]",
                "c1_v4_cited_np500_perm_fp": "0 / 500 (0.000%) [cited: docs/experiments/2026-12-04_c1-matcher_bag-graph-v4.md]",
            },
            "mixture_stress": mixture_stress,
            "learned_weights_c22": {
                "w_db": dict(zip(model_c22.db_feature_names, [round(x, 4) for x in model_c22.w_db], strict=True)),
                "w_nondb": dict(zip(model_c22.nondb_feature_names, [round(x, 4) for x in model_c22.w_nondb], strict=True)),
                "w_bridge": dict(zip(model_c22.bridge_feature_names, [round(x, 4) for x in model_c22.w_bridge], strict=True)),
                "w_absent": dict(zip(model_c22.absent_feature_names, [round(x, 4) for x in model_c22.w_absent], strict=True)),
                "b_absent": round(model_c22.b_absent, 4),
                "b_absent_empty": round(model_c22.b_absent_empty, 4),
                "tau_db": round(model_c22.tau_db, 4),
                "tau_nondb": round(model_c22.tau_nondb, 4),
                "rho_cov_edit": round(model_c22.rho_cov_edit, 4),
                "rho_cov_written_only": round(model_c22.rho_cov_written_only, 4),
            },
            "meta": {
                "wall_s": round(time.monotonic() - t0, 2),
                "peak_anon_gb": round(float(scope.anon_peak) / (1024**3), 3) if getattr(scope, "anon_peak", None) else None,
            },
        }

    out_p = args.out_dir / "eval_2x2_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"SAVED: {out_p} (wall={report['meta']['wall_s']}s, anon={report['meta']['peak_anon_gb']}GB)", flush=True)


if __name__ == "__main__":
    main()
