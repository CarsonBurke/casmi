"""`v11` Batched `FormulaHead ±20ppm` In-Slate Scoring + Live Stage-A DB Window Rescue.

Strictly zero-leak, zero-`pc_sids`, 0.0 ULP 2-shard-invariant parent-side preprocessing:
  1. Scores every readable query strictly blind with `analog_v5_24k` `FormulaHead`
     (`package-v7/engines/writer_v5/best_bf16.pt` + `2.93M package-v7/formula/index`,
     `±20 ppm`, `batch_size=32`, `cand_chunk=256`, `< 1.8 GiB` FP16 VRAM, `~2.6s / 400q`).
  2. Live `±20ppm` Stage-A DB Window Rescue (`top_k=3, min_prob=0.05`):
     - Identifies `(qid, formula)` targets from `FormulaHead` that are absent from Stage-A's
       `±10ppm` DB member pool.
     - Fetches ONLY matching DB structures from `db_structures_path` (gracefully skipped when
       absent; zero `pc_sids` columns ever read), optionally scores them with Stage-A's
       `inverse.pt` (`inv_v3_frag`), and appends up to `max_rescue_per_query` distinct
       `metric_key` DB members per rescued query while keeping every query `<= max_total_k`
       (`112` -> stays within `<= 2` E2E-TTA anchored chunks) and leaving untouched queries
       0.0 ULP bit-identical.
     - Rescued `>10ppm` rows keep `q = null`, `pmi = null`, `f0 = null`, `s2 = null` so
       `allocate_v10_native_slots` automatically applies conservative `z_q_null = -1.5`
       (false-positive guard) while granting their full `FormulaHead ±20ppm` `fh_gap` and
       live `v11` physics consensus.
  3. Attaches `(fh_logp, fh_prob, fh_rank)` onto the entire slate by `(qid, formula)` for
     orthogonal `w_f0=0.45, w_fh=0.35, w_fh_hm=0.20` fusion.
"""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features
from casmi.v8_unify.formula_recall import (
    attach_formula_head_scores,
    load_formula_index,
    score_formula_head_blind,
    select_window_rescue_formulas,
)
from casmi.v8_unify.replay import resolve_metric_keys


@dataclass(frozen=True)
class FormulaHeadV11Config:
    """Configuration for `v11` batched `FormulaHead ±20ppm` scoring & live DB window rescue."""

    enabled: bool = False
    tol_ppm: float = 20.0
    tol_min_da: float = 0.005
    max_cands: int = 512
    top_k: int = 10
    batch_size: int = 32
    cand_chunk: int = 256
    enable_db_rescue: bool = True
    rescue_top_k: int = 3
    rescue_min_prob: float = 0.05
    max_rescue_per_query: int = 24
    max_total_k_after_rescue: int = 112
    per_formula_buffer: int = 32

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_FORMULA_HEAD_V11_CONFIG = FormulaHeadV11Config(enabled=True)


def _calc_formula_chunk(smiles_list: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi)) if smi else None
        out.append(CalcMolFormula(mol) if mol is not None else "")
    return out


def _fill_missing_formulas_by_smiles(slate: pl.DataFrame, *, workers: int = 1) -> pl.DataFrame:
    """Populate null/empty `formula` entries on `slate` via RDKit once per unique SMILES."""
    if slate.is_empty():
        if "formula" in slate.columns:
            return slate.with_columns(pl.col("formula").cast(pl.String))
        return slate.with_columns(pl.lit("", dtype=pl.String).alias("formula"))

    if "formula" not in slate.columns:
        work = slate.with_columns(pl.lit(None, dtype=pl.String).alias("formula"))
    else:
        work = slate.with_columns(
            pl.when(pl.col("formula").is_not_null() & (pl.col("formula").cast(pl.String).str.len_bytes() > 0))
            .then(pl.col("formula").cast(pl.String))
            .otherwise(None)
            .alias("formula")
        )
    missing = work.filter(pl.col("formula").is_null()).select("smiles").unique()
    if missing.is_empty():
        return work
    sm_list = missing["smiles"].to_list()
    if workers > 1 and len(sm_list) >= 512:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        from casmi import compile_cache

        eff_w = max(1, min(int(workers), compile_cache.pool_size(int(workers))))
        step = max(128, -(-len(sm_list) // (4 * eff_w)))
        parts = [sm_list[i : i + step] for i in range(0, len(sm_list), step)]
        with ProcessPoolExecutor(eff_w, mp_context=mp.get_context("forkserver")) as ex:
            f_list = [f for part in ex.map(_calc_formula_chunk, parts) for f in part]
    else:
        f_list = _calc_formula_chunk(sm_list)
    fmap = pl.DataFrame(
        {"smiles": pl.Series(sm_list, dtype=pl.String), "__calc_f": pl.Series(f_list, dtype=pl.String)}
    )
    return (
        work.join(fmap, on="smiles", how="left", maintain_order="left")
        .with_columns(pl.coalesce(["formula", "__calc_f"]).fill_null("").alias("formula"))
        .drop("__calc_f")
    )


def _select_balanced_rescue_rows(
    resc_df: pl.DataFrame,
    base_counts: dict[int, int],
    *,
    max_rescue_per_query: int,
    max_total_k: int,
) -> pl.DataFrame:
    """Interleave rescued DB rows across rescued formulas per query up to per-query budget."""
    if resc_df.is_empty():
        return resc_df
    # Rank within each (qid, formula) by score DESC, then interleave across fh_rank ASC
    ranked = (
        resc_df.sort(
            ["qid", "fh_rank", "__resc_score", "ik14"],
            descending=[False, False, True, False],
            nulls_last=True,
        )
        .with_columns(pl.int_range(1, pl.len() + 1).over(["qid", "formula"]).alias("__f_rk"))
        .sort(
            ["qid", "__f_rk", "fh_rank", "__resc_score", "ik14"],
            descending=[False, False, False, True, False],
            nulls_last=True,
        )
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("__q_rk"))
    )
    cap_qids: list[int] = []
    cap_vals: list[int] = []
    for q in ranked["qid"].unique().to_list():
        qi = int(q)
        bk = base_counts.get(qi, 0)
        if max_total_k > 0:
            rem = max(0, int(max_total_k) - bk)
            cap = min(int(max_rescue_per_query), rem)
        else:
            cap = int(max_rescue_per_query)
        cap_qids.append(qi)
        cap_vals.append(cap)
    caps_df = pl.DataFrame(
        {
            "qid": pl.Series(cap_qids, dtype=ranked.schema["qid"]),
            "__q_cap": pl.Series(cap_vals, dtype=pl.Int64),
        }
    )
    return (
        ranked.join(caps_df, on="qid", how="inner", maintain_order="left")
        .filter(pl.col("__q_rk") <= pl.col("__q_cap"))
        .drop("__f_rk", "__q_rk", "__q_cap")
    )


def _upgrade_colliding_tilde_keys(
    work_slate: pl.DataFrame,
    resc_buf: pl.DataFrame,
    km: dict[str, str],
    *,
    qid_dt: pl.DataType | None = None,
    workers: int = 4,
) -> pl.DataFrame:
    """Upgrade any certified-singleton `~` surrogate `metric_key` in `work_slate` that shares a
    `(qid, skeleton)` with `resc_buf` to its exact 14-char `metric_key` before anti-join."""
    if "metric_key" not in work_slate.columns or resc_buf.is_empty():
        return work_slate
    qdt = qid_dt if qid_dt is not None else work_slate.schema["qid"]
    surr_existing = work_slate.filter(
        pl.col("metric_key").cast(pl.String).str.starts_with("~")
        & pl.col("qid").cast(qdt).is_in(resc_buf["qid"].cast(qdt).unique().implode())
    )
    if surr_existing.is_empty():
        return work_slate
    from casmi.chem import keys_sharing

    shared = keys_sharing(
        surr_existing["smiles"].to_list(),
        resc_buf["smiles"].to_list(),
        workers=workers,
        groups=surr_existing["qid"].cast(qdt).to_numpy(),
        target_groups=resc_buf["qid"].cast(qdt).to_numpy(),
    )
    upgraded: dict[str, str] = {}
    for sm, raw_k in zip(surr_existing["smiles"].to_list(), shared.tolist(), strict=True):
        k_str = raw_k.decode("ascii") if isinstance(raw_k, (bytes, bytearray)) else str(raw_k)
        if k_str:
            upgraded[sm] = k_str
            km[sm] = k_str
    if not upgraded:
        return work_slate
    return work_slate.with_columns(
        pl.when(pl.col("smiles").is_in(pl.Series(list(upgraded.keys()), dtype=pl.String).implode()))
        .then(pl.col("smiles").replace_strict(upgraded, default=pl.col("metric_key")))
        .otherwise(pl.col("metric_key"))
        .alias("metric_key")
    )


def build_rescued_slate_from_fh(
    *,
    pre_slate: pl.DataFrame,
    slots_df: pl.DataFrame,
    fh_df: pl.DataFrame,
    db_structures_path: Path | None,
    queries_df: pl.DataFrame | None = None,
    query_store=None,
    inverse_ckpt: Path | None = None,
    device: torch.device | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
    cfg: FormulaHeadV11Config = DEFAULT_FORMULA_HEAD_V11_CONFIG,
    force_fp16: bool = True,
) -> tuple[pl.DataFrame, dict[str, str], dict]:
    """Attach `fh_df` onto `pre_slate` and optionally append `±20ppm` DB window rescues.

    Purely per-query and deterministic: splitting queries into 2 shards produces bit-exact
    0.0 ULP identical rows and scores. Never reads `pc_sids`.
    """
    assert_no_forbidden_features(pre_slate.columns, context="v11-fh-rescue-slate")
    km = dict(key_map or {})
    work_slate = _fill_missing_formulas_by_smiles(pre_slate)
    if not work_slate.is_empty() and "metric_key" not in work_slate.columns:
        km = resolve_metric_keys(work_slate["smiles"].unique().to_list(), km, workers=workers)
        work_slate = work_slate.with_columns(pl.col("smiles").replace_strict(km, default="").alias("metric_key"))

    tel: dict[str, object] = {
        "fh_rows": int(fh_df.height),
        "fh_queries": int(fh_df["qid"].n_unique()) if not fh_df.is_empty() else 0,
        "db_rescue_enabled": bool(cfg.enable_db_rescue),
        "db_rescue_skipped": None,
        "rescued_formulas": 0,
        "rescued_queries": 0,
        "rescued_db_pool_rows": 0,
        "rescued_rows_added": 0,
        "inverse_scored": False,
        "inverse_s": 0.0,
    }

    if work_slate.is_empty() or fh_df.is_empty():
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    if not cfg.enable_db_rescue:
        tel["db_rescue_skipped"] = "disabled"
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    if db_structures_path is None or not Path(db_structures_path).is_file():
        tel["db_rescue_skipped"] = "db_structures_absent"
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    # Identify (qid, formula) targets absent from Stage-A's existing DB member pool
    if "formula" in slots_df.columns:
        if "member" in slots_df.columns:
            existing_src = slots_df.filter(pl.col("member").fill_null(False))
        elif "hyp" in slots_df.columns:
            existing_src = slots_df.filter(~pl.col("hyp").fill_null(False))
        else:
            existing_src = slots_df
        existing_qf = (
            existing_src.filter(pl.col("formula").is_not_null() & (pl.col("formula").cast(pl.String).str.len_bytes() > 0))
            .select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String))
            .unique()
        )
    else:
        existing_qf = (
            work_slate.filter(~pl.col("hyp"))
            .select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String))
            .unique()
        )

    active_qids = work_slate["qid"].cast(pl.Int64).unique()
    fh_active = fh_df.filter(pl.col("qid").cast(pl.Int64).is_in(active_qids.implode()))
    resc_qf = select_window_rescue_formulas(
        fh_active,
        existing_qf,
        top_k=int(cfg.rescue_top_k),
        min_prob=float(cfg.rescue_min_prob),
    )
    tel["rescued_formulas"] = int(resc_qf.height)
    if resc_qf.is_empty():
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    # Fetch ONLY DB structures matching rescued formulas (strictly ZERO pc_sids!)
    uniq_f = sorted(resc_qf["formula"].unique().to_list())
    db_lf = pl.scan_parquet(check_unsealed(db_structures_path))
    db_names = set(db_lf.collect_schema().names())
    sel_db = ["ik14", "smiles", "formula"]
    for opt in ("in_coconut", "in_lotus"):
        if opt in db_names:
            sel_db.append(opt)
    db_sub = (
        db_lf.filter(pl.col("formula").is_in(uniq_f))
        .select(sel_db)
        .filter(pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_bytes() > 0))
        .collect(engine="streaming")
        .sort(["ik14", "smiles"])
        .unique("ik14", keep="first", maintain_order=True)
    )
    if "in_coconut" not in db_sub.columns:
        db_sub = db_sub.with_columns(pl.lit(False).alias("in_coconut"))
    if "in_lotus" not in db_sub.columns:
        db_sub = db_sub.with_columns(pl.lit(False).alias("in_lotus"))

    qid_dt = work_slate.schema["qid"]
    existing_q_ik = work_slate.select(pl.col("qid").cast(qid_dt), pl.col("ik14").cast(pl.String)).unique()
    resc_pool = (
        resc_qf.select(pl.col("qid").cast(qid_dt), "formula", "fh_rank", "fh_prob", "fh_logp")
        .join(db_sub, on="formula", how="inner")
        .join(existing_q_ik, on=["qid", "ik14"], how="anti")
        .sort(["qid", "ik14"])
    )
    tel["rescued_db_pool_rows"] = int(resc_pool.height)
    if resc_pool.is_empty():
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    # Rank rescued candidates with Stage-A inverse.pt (inv_v3_frag) when available, else deterministic NP/formula fallback
    if (
        inverse_ckpt is not None
        and Path(inverse_ckpt).is_file()
        and queries_df is not None
        and query_store is not None
    ):
        import casmi.device as precision
        import casmi.inverse.score as inv_score_mod

        t_inv = time.monotonic()
        inv_dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Filter queries strictly to rescued qids with >= 1 readable known-adduct scan so 0-scan / unreadable
        # hidden-set queries NEVER explode to null/NaN inside `casmi.inverse.score.joint_inputs`!
        resc_qids_set = {int(q) for q in resc_pool["qid"].unique().to_list()}
        n_store_scans = len(query_store.adduct_id)
        adduct_ok = np.asarray(query_store.adduct_id) >= 0
        q_raw = queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").filter(
            pl.col("qid").is_in(sorted(resc_qids_set))
        )
        clean_qids: list[int] = []
        clean_sp: list[list[int]] = []
        for q_val, sp_list in q_raw.iter_rows():
            valid_s = [
                int(s)
                for s in (sp_list or [])
                if 0 <= int(s) < n_store_scans and bool(adduct_ok[int(s)])
            ]
            if valid_s:
                clean_qids.append(int(q_val))
                clean_sp.append(valid_s)
        q_cast = pl.DataFrame(
            {
                "qid": pl.Series(clean_qids, dtype=qid_dt),
                "spectra": pl.Series(clean_sp, dtype=pl.List(pl.Int64)),
            }
        )
        score_rows = resc_pool.filter(pl.col("qid").is_in(clean_qids)) if clean_qids else resc_pool.head(0)

        if not score_rows.is_empty():
            orig_amp = precision.amp_dtype
            orig_inf = precision.inference_autocast_dtype
            orig_inv_amp = inv_score_mod.amp_dtype
            try:
                if force_fp16 and inv_dev.type == "cuda":
                    fp16_fn = lambda _d=None: torch.float16  # noqa: E731
                    precision.amp_dtype = fp16_fn
                    precision.inference_autocast_dtype = lambda _d=None, fp32=False: None if fp32 else torch.float16
                    inv_score_mod.amp_dtype = fp16_fn
                inv_model, inv_cfg = inv_score_mod.load_inverse(
                    check_unsealed(inverse_ckpt), inv_dev, unseen_lib="unknown"
                )
                try:
                    inv_df = inv_score_mod.score_candidates(
                        inv_model,
                        inv_cfg,
                        score_rows.select("qid", "ik14", "smiles", "formula"),
                        q_cast,
                        query_store,
                        inv_dev,
                        workers=workers,
                    )
                finally:
                    del inv_model
                    gc.collect()
                    if inv_dev.type == "cuda":
                        torch.cuda.empty_cache()
            finally:
                precision.amp_dtype = orig_amp
                precision.inference_autocast_dtype = orig_inf
                inv_score_mod.amp_dtype = orig_inv_amp
            # Prefer full fragment cross-attention `joint_max` (emitted by `score_joint`), falling back cleanly
            score_col = next(
                (c for c in ("joint_max", "inv_joint_max", "joint_mean", "inv_max") if c in inv_df.columns),
                [c for c in inv_df.columns if c not in ("qid", "ik14")][0],
            )
            resc_pool = resc_pool.join(
                inv_df.select("qid", "ik14", pl.col(score_col).cast(pl.Float64).alias("__resc_score")),
                on=["qid", "ik14"],
                how="left",
                validate="1:1",
            ).with_columns(pl.col("__resc_score").fill_null(-1e9).fill_nan(-1e9))
            tel["inverse_scored"] = True
            tel["inverse_score_col"] = score_col
            tel["inverse_s"] = round(time.monotonic() - t_inv, 2)
        else:
            resc_pool = resc_pool.with_columns(
                (
                    pl.col("in_coconut").fill_null(False).cast(pl.Float64)
                    + pl.col("in_lotus").fill_null(False).cast(pl.Float64)
                ).alias("__resc_score")
            )
    else:
        resc_pool = resc_pool.with_columns(
            (
                pl.col("in_coconut").fill_null(False).cast(pl.Float64)
                + pl.col("in_lotus").fill_null(False).cast(pl.Float64)
            ).alias("__resc_score")
        )

    # Pre-buffer top per_formula_buffer rows per (qid, formula) before RDKit metric_key resolution
    buf_n = max(int(cfg.per_formula_buffer), int(cfg.max_rescue_per_query) + 8)
    resc_buf = (
        resc_pool.sort(["qid", "formula", "__resc_score", "ik14"], descending=[False, False, True, False], nulls_last=True)
        .group_by(["qid", "formula"], maintain_order=True)
        .head(buf_n)
    )
    work_slate = _upgrade_colliding_tilde_keys(work_slate, resc_buf, km, qid_dt=qid_dt, workers=workers)

    # Never treat certified-singleton "~" surrogate keys in `km` (from other queries!) as resolved
    # when resolving `resc_buf` SMILES, otherwise cross-query SMILES S (~) vs tautomer S_taut (14-char)
    # would fail to deduplicate on the rescued query.
    km_real = {k: v for k, v in km.items() if isinstance(v, str) and not v.startswith("~")}
    resc_uniq_sm = resc_buf["smiles"].unique().to_list()
    km_real = resolve_metric_keys(resc_uniq_sm, km_real, workers=workers)
    upgraded_from_resc: dict[str, str] = {}
    for sm in resc_uniq_sm:
        rk = km_real.get(sm)
        if rk:
            if km.get(sm, "").startswith("~"):
                upgraded_from_resc[sm] = rk
            km[sm] = rk
    if upgraded_from_resc and "metric_key" in work_slate.columns:
        work_slate = work_slate.with_columns(
            pl.when(pl.col("smiles").is_in(pl.Series(list(upgraded_from_resc.keys()), dtype=pl.String).implode()))
            .then(pl.col("smiles").replace_strict(upgraded_from_resc, default=pl.col("metric_key")))
            .otherwise(pl.col("metric_key"))
            .alias("metric_key")
        )
    existing_q_mk = (
        work_slate.select(pl.col("qid").cast(qid_dt), pl.col("metric_key").cast(pl.String)).unique()
        if "metric_key" in work_slate.columns
        else pl.DataFrame({"qid": pl.Series([], dtype=qid_dt), "metric_key": pl.Series([], dtype=pl.String)})
    )
    resc_dedup = (
        resc_buf.with_columns(pl.col("smiles").replace_strict(km_real, default="").alias("metric_key"))
        .filter(pl.col("metric_key") != "")
        .join(existing_q_mk, on=["qid", "metric_key"], how="anti")
        .sort(["qid", "fh_rank", "__resc_score", "ik14"], descending=[False, False, True, False], nulls_last=True)
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
    )

    base_counts = {
        int(q): int(cnt) for q, cnt in work_slate.group_by("qid").agg(pl.len().alias("_n")).iter_rows()
    }
    resc_chosen = _select_balanced_rescue_rows(
        resc_dedup,
        base_counts,
        max_rescue_per_query=int(cfg.max_rescue_per_query),
        max_total_k=int(cfg.max_total_k_after_rescue),
    )
    if resc_chosen.is_empty():
        return attach_formula_head_scores(work_slate, fh_df), km, tel

    # Construct rescued member rows matching work_slate's schema (q/pmi/f0/s2/release/a are NULL ->
    # allocate_v10_native_slots applies conservative z_q_null=-1.5, f0_gap=0.0, z_s2=0.0, full fh_gap!)
    n_add = resc_chosen.height
    row_dict: dict[str, pl.Series] = {}
    base_schema = work_slate.schema
    for col, dt in base_schema.items():
        if col == "qid":
            row_dict[col] = resc_chosen["qid"].cast(dt)
        elif col in ("ik14", "smiles", "formula", "metric_key"):
            row_dict[col] = resc_chosen[col].cast(dt)
        elif col == "member":
            row_dict[col] = pl.Series(col, [True] * n_add, dtype=pl.Boolean)
        elif col in ("hyp", "written", "generated"):
            row_dict[col] = pl.Series(col, [False] * n_add, dtype=pl.Boolean)
        else:
            row_dict[col] = pl.Series(col, [None] * n_add, dtype=dt)
    resc_formatted = pl.DataFrame(row_dict)

    merged = (
        pl.concat([work_slate, resc_formatted], how="vertical_relaxed")
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .sort(["qid", "ik14", "metric_key"])
    )
    tel["rescued_queries"] = int(resc_chosen["qid"].n_unique())
    tel["rescued_rows_added"] = int(merged.height - work_slate.height)
    return attach_formula_head_scores(merged, fh_df), km, tel


def _select_fh_query_rows(
    pre_slate: pl.DataFrame,
    pack_queries: pl.DataFrame,
    *,
    include_no_slate_queries: bool = False,
) -> pl.DataFrame:
    """Select the `(qid, spectra)` rows for `FormulaHead ±20ppm` prediction.

    When `include_no_slate_queries=False` (legacy default without SpecGen), predicts only for
    queries present in `pre_slate`. When `include_no_slate_queries=True` (SpecGen v4 enabled),
    predicts for ALL readable queries in `pack_queries` (including readable queries with zero
    Stage-A candidates) so `plan_blind_formula_targets` can plan blind formulas for empty-DB queries.
    """
    if pack_queries.is_empty():
        return pl.DataFrame(schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    pq = pack_queries.select(pl.col("qid").cast(pl.Int64), "spectra").unique("qid", keep="first")
    if include_no_slate_queries:
        active_qids_set = sorted(int(q) for q in pre_slate["qid"].unique().to_list()) if not pre_slate.is_empty() else []
        readable_mask = pl.col("spectra").list.len() > 0
        if active_qids_set:
            pq = pq.filter(readable_mask | pl.col("qid").is_in(active_qids_set))
        else:
            pq = pq.filter(readable_mask)
        return pq.sort("qid")
    active_qids_set = sorted(int(q) for q in pre_slate["qid"].unique().to_list()) if not pre_slate.is_empty() else []
    if not active_qids_set:
        return pq.head(0)
    return pq.filter(pl.col("qid").is_in(active_qids_set)).sort("qid")


def run_v11_formula_head_and_rescue(
    *,
    pre_slate: pl.DataFrame,
    slots_df: pl.DataFrame,
    pack_queries: pl.DataFrame,
    query_store_dir: Path,
    writer_v5_ckpt: Path,
    formula_index_dir: Path,
    device: torch.device,
    db_structures_path: Path | None = None,
    inverse_ckpt: Path | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
    cfg: FormulaHeadV11Config = DEFAULT_FORMULA_HEAD_V11_CONFIG,
    force_fp16: bool = True,
    include_no_slate_queries: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], dict]:
    """Run batched `FormulaHead ±20ppm` blind scoring + live Stage-A DB rescue ONCE in parent."""
    import casmi.device as precision
    from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired
    from casmi.aligned.serve import query_rows
    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    qstore = SpectrumStore(check_unsealed(query_store_dir))
    ckpt_p = check_unsealed(writer_v5_ckpt)
    fidx_p = check_unsealed(formula_index_dir)

    orig_amp = precision.amp_dtype
    orig_inf = precision.inference_autocast_dtype
    fh_peak_vram_gib = 0.0
    t_fh = time.monotonic()
    try:
        if device.type == "cuda":
            if force_fp16:
                precision.amp_dtype = lambda _d=None: torch.float16
                precision.inference_autocast_dtype = lambda _d=None, fp32=False: None if fp32 else torch.float16
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)
        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        w_cfg = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        model = Writer(w_cfg, vocab).to(device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        del state

        fidx = load_formula_index(fidx_p)
        q_ord = _select_fh_query_rows(
            pre_slate,
            pack_queries,
            include_no_slate_queries=bool(include_no_slate_queries),
        )
        if q_ord.is_empty():
            fh_df = pl.DataFrame(
                schema={
                    "qid": pl.Int64,
                    "formula": pl.String,
                    "fh_logp": pl.Float64,
                    "fh_prob": pl.Float64,
                    "fh_rank": pl.Int32,
                    "m0": pl.Float64,
                    "abs_ppm": pl.Float64,
                    "n_window_formulas": pl.Int32,
                }
            )
        else:
            q_rows, own_map = query_rows(q_ord, qstore)
            valid_qids = [int(q) for q in q_ord["qid"].to_list() if len(own_map.get(int(q), ())) > 0]
            if not valid_qids:
                fh_df = pl.DataFrame(
                    schema={
                        "qid": pl.Int64,
                        "formula": pl.String,
                        "fh_logp": pl.Float64,
                        "fh_prob": pl.Float64,
                        "fh_rank": pl.Int32,
                        "m0": pl.Float64,
                        "abs_ppm": pl.Float64,
                        "n_window_formulas": pl.Int32,
                    }
                )
            else:
                cap = PEAKS_LOSSLESS if w_cfg.lossless else PEAKS
                acquired = Acquired.of(qstore, q_rows, vocab, peaks=cap)
                # Universal CE sentinel hygiene: CE <= 0.0 means unknown / absent CE -> NaN
                s_ce_clean = np.where(acquired.s_ce > 0.0, acquired.s_ce, np.nan).astype(np.float32)
                acquired = replace(acquired, s_ce=s_ce_clean)
                valid_sp = [own_map[q] for q in valid_qids]
                fh_df = score_formula_head_blind(
                    model,
                    acquired,
                    fidx,
                    np.asarray(valid_qids, dtype=np.int64),
                    valid_sp,
                    tol_ppm=float(cfg.tol_ppm),
                    tol_min_da=float(cfg.tol_min_da),
                    max_cands=int(cfg.max_cands),
                    top_k=int(cfg.top_k),
                    batch_size=int(cfg.batch_size),
                    cand_chunk=int(cfg.cand_chunk),
                    device=device,
                )
                del acquired
        if device.type == "cuda":
            fh_peak_vram_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        precision.amp_dtype = orig_amp
        precision.inference_autocast_dtype = orig_inf
    fh_s = round(time.monotonic() - t_fh, 2)

    aug_slate, km_out, rescue_tel = build_rescued_slate_from_fh(
        pre_slate=pre_slate,
        slots_df=slots_df,
        fh_df=fh_df,
        db_structures_path=db_structures_path,
        queries_df=pack_queries,
        query_store=qstore,
        inverse_ckpt=inverse_ckpt,
        device=device,
        key_map=key_map,
        workers=workers,
        cfg=cfg,
        force_fp16=force_fp16,
    )
    tel = {
        **rescue_tel,
        "include_no_slate_queries": bool(include_no_slate_queries),
        "fh_predicted_queries": int(fh_df["qid"].n_unique()) if not fh_df.is_empty() else 0,
        "formula_head_s": fh_s,
        "peak_vram_gib": fh_peak_vram_gib,
        "wall_s": round(time.monotonic() - t0, 2),
        "config": cfg.to_dict(),
    }
    return aug_slate, fh_df, km_out, tel
