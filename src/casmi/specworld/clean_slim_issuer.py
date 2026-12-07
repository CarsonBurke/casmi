"""Clean Slim-Stack Open-Support Issuer v1 (Pillar 2 for 0.60+ Flagship Release).

Production-grade, 100% CPU, regularized, low-DOF Two-Head Open-Support Exact-Key Issuer
that replaces legacy `s2` + `Arm1` + `Arm2` + `slot_fill` + all 6 dead Stage-B engines
(`Fwd5`, `Fwd4.5`, `TC-v3`, `TC-v7b`, `SpecUni v29`, `e2e_p_absent`), saving
`72.5 min / 2,000q` on `2xT4`.

Architecture:
  1. Pure-Physics Slim Head (`u_phys`):
     - LightGBM LambdaRank trained strictly on Slim `D_full` ONLY (`Forward-v6b` +
       `E2E-v10.2` + `E2E-v2` + pure spectrum-conditioned FormulaHead + plug-in physics
       slot for `SpecMaster-Physics v1`), with `z`/`pct`/`gap`/`fgap`/`fpct`/`fmean`/
       `fmax_gap` computed purely from physics (`0.0 ULP` invariant to priors & legacy ranks).
     - Strictly SwapGuard-clean (`perm <= 0.098`, `med_rho <= 0.150`).
  2. Clean Full Slim Head (`u_full`):
     - LightGBM LambdaRank trained strictly on Slim `7_ALL_CLEAN`:
       `D_full + A1 (clean non-pc_sids, non-in_library prior) + B (big-endian SpecEmbed-v3
       + atomic verified C1 v4) + C (c2 + s1u_v5) + F (route)`.
     - Asserts ZERO `pc_sids`, ZERO `in_library`, ZERO legacy `s2`, ZERO scrapped engines.
  3. Scan-Count-Invariant Flat-Top Deadband `fit_gate`:
     - Low-DOF regularized logistic model over 15 query-level absolute spectral-fit sensors
       (`qmax_5`, `qmean_5`, `has_sens_5` from `fwd6_explained`, `fwd6_lce`, `e2e_v10`,
       `e2e_v2`, `s1u_v5`), trained strictly on W1 with coherent-swap negatives.
     - Smooth flat-top deadband: `fg_eff == 1.0` for `fit_gate >= 0.40`, `fg_eff == 0.0`
       for `fit_gate <= 0.15`.
     - Algebraic gating: `score_db = u_phys + fg_eff * (u_full - u_phys)`, reducing
       ALGEBRAICALLY (`0.0 ULP`) to pure-physics `u_phys` when `fg_eff == 0.0` and to full
       `u_full` when `fg_eff == 1.0`.
  4. Calibrated Open-Support Exact-Key Issuance (`issue_top25`):
     - Dedicated Clean Stage-A Non-DB Ranker (`u_nondb_sa`) + prevalence-calibrated low-DOF
       query-level DB-vs-NonDB arbiter (`p_sa_nondb`, `pi_p50 ~ 0.19-0.21`) + physics-margin
       Rank-1 protection.
     - DB-only uncertainty/absence gate (`p_absent_db`) + pure-physics Pass-2 scorer + hard
       boolean `p2_eligible` mask for Pass-2 writers (`GC v4` + `IsoRefine`).
     - Atomic single-record verified `C1BagGraphMatcher v4` (`0.85/0.65`, `>=2` peaks, `0` FP).
     - Canonical `metric_key` deduplication BEFORE Top-25 capping.
     - Clean plug-in interface (`attach_extra_physics_parquets`, `PLUGIN_SPECMASTER_PHYSICS`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.specworld.specmaster_issuer import (
    ABS_FIT_SENSOR_NAMES,
    BANNED_LEGACY_AND_LEAK_COLUMNS,
    FULL_STAGEB_EXTRA_ENGINES,
    SCRAPPED_SLIM_ENGINE_COLUMNS,
    SLIM_STAGEB_ENGINES,
    _compute_rel_transforms,
    _db_anchored_centered_tta,
    _group_bounds,
    _safe_bool,
    _safe_f64,
    assert_clean_feature_names,
)

# ---------------------------------------------------------------------------
# Plug-in Spec for SpecMaster-Physics v1 (`33153`) & External Physics Engines
# ---------------------------------------------------------------------------

PLUGIN_SPECMASTER_PHYSICS: tuple[tuple[str, str, float], ...] = (
    ("sm_phys_score", "sm_phys_score", 0.35),
    ("sm_phys_fwd", "sm_phys_fwd", 0.20),
    ("sm_phys_inv", "sm_phys_inv", 0.25),
    ("su30_norag", "su30_norag", 0.20),
    ("su30_fwd", "su30_fwd", 0.10),
)

_KEY_COLS: frozenset[str] = frozenset({"qid", "metric_key", "key", "ik14", "smiles", "formula"})

# Strict allowlist for external pure-physics plug-in columns (zero metadata/prior/leak columns!)
ALLOWED_EXTRA_PHYSICS_EXACT: frozenset[str] = frozenset(
    {
        "sm_phys_score",
        "sm_phys_fwd",
        "sm_phys_inv",
        "su30_norag",
        "su30_fwd",
        "sdelta_score",
        "e2e_v10_eq_score",
        "e2e_v2_eq_score",
    }
)
ALLOWED_EXTRA_PHYSICS_PREFIXES: tuple[str, ...] = (
    "sm_phys_",
    "su30_",
    "su31_",
    "su32_",
    "su3435_",
    "su35p1_",
    "su35_",
    "su34_",
    "su33_",
    "su34_",
    "fwd6v2_",
    "isodiff_v3_",
    "specuni_",
    "specmaster_phys_",
    "phys_plug_",
    "extra_phys_",
)
_FORBIDDEN_PLUGIN_SUBSTRINGS: tuple[str, ...] = (
    "ana_lib",
    "ana_uni",
    "n_routes",
    "route",
    "is_true",
    "pc_sids",
    "in_library",
    "prior",
    "truth",
    "label",
    "base_score",
    "u_member",
    "c1_",
    "c2_",
    "s2",
    "rank",
)


def is_allowed_extra_physics_col(col: str, *, slim_engines: bool = True) -> bool:
    """Strict case-insensitive allowlist check for pure-physics plug-in columns."""
    col_l = col.lower()
    if col_l in _KEY_COLS or col_l in BANNED_LEGACY_AND_LEAK_COLUMNS:
        return False
    if any(sub in col_l for sub in _FORBIDDEN_PLUGIN_SUBSTRINGS):
        return False
    if slim_engines and any(col_l.startswith(s) for s in SCRAPPED_SLIM_ENGINE_COLUMNS):
        return False
    return (col_l in ALLOWED_EXTRA_PHYSICS_EXACT) or any(col_l.startswith(p) for p in ALLOWED_EXTRA_PHYSICS_PREFIXES)


def _align_feature_matrix(
    x: np.ndarray,
    present_names: Sequence[str],
    expected_names: Sequence[str],
    *,
    context: str,
) -> np.ndarray:
    """Align feature matrix `x` strictly by persisted feature name order; fail closed on missing columns."""
    if tuple(present_names) == tuple(expected_names):
        return x
    name_to_idx = {nm: i for i, nm in enumerate(present_names)}
    missing = [nm for nm in expected_names if nm not in name_to_idx]
    if missing:
        raise ValueError(f"[{context}] Missing required persisted feature column(s): {missing[:10]}")
    cols = [name_to_idx[nm] for nm in expected_names]
    return x[:, cols]


_FWD6V2_SUB_MAP: tuple[tuple[str, str], ...] = (
    ("fwd6v2_lce_bilat", "fwd6_lce_bilat"),
    ("fwd6v2_explained", "fwd6_explained"),
)
_FWD6V2_SUB_SRCS: frozenset[str] = frozenset(src for src, _ in _FWD6V2_SUB_MAP)

_E2E_EQ_MAP: tuple[tuple[str, str], ...] = (
    ("e2e_v10_eq_score", "e2e_score"),
    ("e2e_v2_eq_score", "e2e_v2_score"),
)
_E2E_EQ_SRCS: frozenset[str] = frozenset(src for src, _ in _E2E_EQ_MAP)
_VALID_E2E_EQ_MODES: frozenset[str] = frozenset({"none", "coalesce", "coalesce_anchored", "coalesce_sawri", "substitute"})


def _stagea_pass2_exprs(out: pl.DataFrame) -> tuple[pl.Expr, pl.Expr]:
    """Return `(is_stagea_expr, is_p2_expr)` with explicit Stage-A precedence over Pass-2 flags."""
    p2_cols = [c for c in ("is_pass2_c3", "is_gc_v3", "is_pass2") if c in out.columns]
    if p2_cols:
        raw_p2_expr = pl.any_horizontal([pl.col(c).cast(pl.Boolean).fill_null(False) for c in p2_cols])
        sa_cols = [c for c in ("is_db", "is_stagea") if c in out.columns]
        if sa_cols:
            explicit_sa_expr = pl.any_horizontal([pl.col(c).cast(pl.Boolean).fill_null(False) for c in sa_cols])
            is_p2_expr = raw_p2_expr & (~explicit_sa_expr)
        else:
            is_p2_expr = raw_p2_expr
    else:
        is_p2_expr = pl.lit(False)
    return ~is_p2_expr, is_p2_expr


def _apply_fwd6v2_substitution(out: pl.DataFrame, *, context: str) -> pl.DataFrame:
    """Fail-closed substitution of `fwd6v2_*` into `fwd6_*` on Stage-A (`~is_pass2`) rows;
    only Pass-2 rows may fall back to legacy `fwd6_*` via coalesce."""
    is_stagea_expr, is_p2_expr = _stagea_pass2_exprs(out)

    sub_exprs: list[pl.Expr] = []
    for src_col, dst_col in _FWD6V2_SUB_MAP:
        if src_col not in out.columns:
            raise ValueError(f"[{context}] FAIL-CLOSED: substitute_fwd6v2=True requires {src_col}!")
        n_bad_stagea = int(
            out.filter(is_stagea_expr)
            .select((pl.col(src_col).is_null() | (~pl.col(src_col).cast(pl.Float64).is_finite())).sum())
            .item()
        )
        if n_bad_stagea > 0:
            raise ValueError(
                f"[{context}] FAIL-CLOSED: substitute_fwd6v2=True found "
                f"{n_bad_stagea} Stage-A (~is_pass2) rows with null/non-finite {src_col}!"
            )
        if dst_col in out.columns:
            sub_exprs.append(
                pl.when(is_p2_expr)
                .then(pl.coalesce(pl.col(src_col).cast(pl.Float64), pl.col(dst_col).cast(pl.Float64)))
                .otherwise(pl.col(src_col).cast(pl.Float64))
                .alias(dst_col)
            )
        else:
            sub_exprs.append(pl.col(src_col).cast(pl.Float64).alias(dst_col))
    return out.with_columns(sub_exprs)


_REGISTERED_SG_PERM_SHA256 = "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071"
_REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256 = "d7fbd3b0c0a54d4a28544521497b4613e450e2b2119e687e6255fd8775574b99"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_E2E_EQ_VERIFIED_PANELS: tuple[str, ...] = ("w1", "h1", "np500", "sg_right", "sg_perm")
_E2E_EQ_SCORE_COLS: frozenset[str] = frozenset({"e2e_v10_eq_score", "e2e_v2_eq_score"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_set_sha256_file(queries_pq: Path) -> str:
    qdf = pl.read_parquet(queries_pq, columns=["qid", "spectra"]).sort("qid")
    h = hashlib.sha256()
    for q, sp in qdf.select("qid", "spectra").iter_rows():
        joined = ",".join(str(int(s)) for s in (sp or ()))
        h.update(f"{int(q)}:{joined}\n".encode())
    return h.hexdigest()


def verify_e2e_eq_provenance(
    e2e_eq_dir: Path,
    panels: tuple[str, ...] = _E2E_EQ_VERIFIED_PANELS,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of `e2e_eq_dir` parquets against `provenance.json`."""
    prov_path = e2e_eq_dir / "provenance.json"
    if not prov_path.is_file():
        prov_path = e2e_eq_dir.parent / "provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(f"[e2e_eq] FAIL-CLOSED: missing provenance.json in {e2e_eq_dir}!")
    prov = json.loads(prov_path.read_text())
    donor_sha = prov.get("sg_perm_donor_sha256")
    if not isinstance(donor_sha, str) or not _SHA256_HEX_RE.fullmatch(donor_sha) or donor_sha != _REGISTERED_SG_PERM_SHA256:
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: sg_perm_donor_sha256 mismatch/invalid "
            f"({donor_sha!r} != {_REGISTERED_SG_PERM_SHA256})!"
        )
    ms = prov.get("max_scans_per_bag")
    if ms is None or isinstance(ms, bool) or not isinstance(ms, int) or ms != 16:
        raise ValueError(
            f"[e2e_eq] FAIL-CLOSED: {prov_path} invalid max_scans_per_bag={ms!r} (must be exact 16)!"
        )
    scan_sha = prov.get("sg_perm_packed_scan_set_sha256")
    if not isinstance(scan_sha, str) or not _SHA256_HEX_RE.fullmatch(scan_sha):
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: {prov_path} missing/invalid 64-hex sg_perm_packed_scan_set_sha256={scan_sha!r}!"
        )
    if scan_sha != _REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256:
        raise RuntimeError(
            f"[e2e_eq] FAIL-CLOSED: sg_perm_packed_scan_set_sha256 mismatch vs registered cap-16 digest "
            f"({scan_sha} != {_REGISTERED_SG_PERM_CAPPED16_SCAN_SHA256})!"
        )
    live_sg_perm_q = e2e_eq_dir.parent / "packs/sg_perm/queries.parquet"
    if live_sg_perm_q.is_file():
        live_scan_sha = _scan_set_sha256_file(live_sg_perm_q)
        if scan_sha != live_scan_sha:
            raise RuntimeError(
                f"[e2e_eq] FAIL-CLOSED: sg_perm_packed_scan_set_sha256 mismatch vs live {live_sg_perm_q} "
                f"({scan_sha} != {live_scan_sha})!"
            )
    slate_hashes = prov.get("per_slate_sha256") or {}
    verified_paths: dict[str, Path] = {}
    for panel in panels:
        pq = e2e_eq_dir / f"{panel}.parquet"
        if not pq.is_file():
            raise RuntimeError(f"[e2e_eq] FAIL-CLOSED: missing required parquet {pq}!")
        exp_h = slate_hashes.get(panel)
        live_h = _sha256_file(pq)
        if not isinstance(exp_h, str) or not _SHA256_HEX_RE.fullmatch(exp_h) or live_h != exp_h:
            raise RuntimeError(
                f"[e2e_eq] FAIL-CLOSED: {pq} SHA-256 mismatch (live={live_h} != provenance={exp_h!r})!"
            )
        verified_paths[panel] = pq.resolve()
    prov["_verified_paths"] = verified_paths
    return prov


def verify_e2e_eq_parquet_paths(
    extra_physics_parquets: Sequence[Path | str] | None,
    *,
    require_e2e_eq: bool = False,
) -> None:
    """Fail-closed provenance check for any parquet in `extra_physics_parquets` carrying `e2e_*_eq_score`."""
    verified_dirs: dict[Path, set[Path]] = {}
    found_verified_e2e = False
    for p_raw in extra_physics_parquets or ():
        p = Path(p_raw).resolve()
        if not p.is_file():
            continue
        cols = set(pl.read_parquet_schema(p).keys())
        if cols & _E2E_EQ_SCORE_COLS:
            parent = p.parent
            if parent not in verified_dirs:
                prov = verify_e2e_eq_provenance(parent)
                verified_dirs[parent] = set(prov["_verified_paths"].values())
            if p not in verified_dirs[parent]:
                raise RuntimeError(
                    f"[e2e_eq] FAIL-CLOSED: unverified parquet {p} carries {sorted(cols & _E2E_EQ_SCORE_COLS)}!"
                )
            found_verified_e2e = True
    if require_e2e_eq and not found_verified_e2e:
        raise ValueError(
            "[e2e_eq] FAIL-CLOSED: e2e_eq_mode requires at least one provenance-verified e2e_eq parquet in extra_physics_parquets!"
        )


def _apply_e2e_eq(
    out: pl.DataFrame,
    *,
    mode: str,
    context: str,
    allow_partial_stagea: bool = False,
    max_null_frac: float = 0.10,
) -> pl.DataFrame:
    """Fail-closed application of equal-evidence `e2e_v10_eq_score` & `e2e_v2_eq_score` on Stage-A.

    - `mode == "coalesce"`: fills ONLY missing (`null` or non-finite) `e2e_score` / `e2e_v2_score`,
      leaving all existing finite scores untouched.
    - `mode == "substitute"`: replaces `e2e_score` and `e2e_v2_score` on Stage-A (`~is_pass2`)
      rows and clears Stage-A `e2e_tta_score` / `e2e_tta_stock` so DB + SA_edit + SA_wri share
      100% symmetric no-RAG E2E-v10.2 & E2E-v2 physics.
    """
    if mode not in _VALID_E2E_EQ_MODES:
        raise ValueError(f"[{context}] Invalid e2e_eq_mode={mode!r}; expected one of {sorted(_VALID_E2E_EQ_MODES)}")
    if mode == "none":
        return out
    is_stagea_expr, is_p2_expr = _stagea_pass2_exprs(out)

    is_wri_cols = [c for c in ("is_wri_stagea", "is_wri_sa") if c in out.columns]
    raw_wri_expr = (
        pl.any_horizontal([pl.col(c).cast(pl.Boolean).fill_null(False) for c in is_wri_cols])
        if is_wri_cols
        else pl.lit(False)
    )
    is_db_expr = pl.col("is_db").cast(pl.Boolean).fill_null(False) if "is_db" in out.columns else pl.lit(True)
    is_edit_cols = [c for c in ("is_edit_sa", "is_edit_stagea") if c in out.columns]
    is_edit_expr = (
        pl.any_horizontal([pl.col(c).cast(pl.Boolean).fill_null(False) for c in is_edit_cols])
        if is_edit_cols
        else pl.lit(False)
    )
    raw_p2_cols = [c for c in ("is_pass2_c3", "is_gc_v3", "is_pass2") if c in out.columns]
    raw_p2_expr = (
        pl.any_horizontal([pl.col(c).cast(pl.Boolean).fill_null(False) for c in raw_p2_cols])
        if raw_p2_cols
        else pl.lit(False)
    )
    # Strict route precedence: DB, SA_edit, and ANY raw Pass-2 flag NEVER receive coalesce_sawri fill!
    is_wri_expr = raw_wri_expr & (~is_db_expr) & (~is_edit_expr) & (~raw_p2_expr)
    mk_col = "metric_key" if "metric_key" in out.columns else ("ik14" if "ik14" in out.columns else None)

    exprs: list[pl.Expr] = []
    shift_joins: list[tuple[str, pl.DataFrame]] = []
    n_stagea_total = int(out.filter(is_stagea_expr).height)
    for src_col, dst_col in _E2E_EQ_MAP:
        if src_col not in out.columns:
            raise ValueError(f"[{context}] FAIL-CLOSED: e2e_eq_mode={mode!r} requires {src_col}!")
        n_bad_stagea = int(
            out.filter(is_stagea_expr)
            .select((pl.col(src_col).is_null() | (~pl.col(src_col).cast(pl.Float64).is_finite())).sum())
            .item()
        )
        if n_bad_stagea > 0:
            if not allow_partial_stagea:
                raise ValueError(
                    f"[{context}] FAIL-CLOSED: e2e_eq_mode={mode!r} found "
                    f"{n_bad_stagea} Stage-A (~is_pass2) rows with null/non-finite {src_col}!"
                )
            bad_frac = float(n_bad_stagea) / float(max(1, n_stagea_total))
            if n_stagea_total > 0 and (n_bad_stagea >= n_stagea_total or bad_frac > float(max_null_frac)):
                raise ValueError(
                    f"[{context}] FAIL-CLOSED: e2e_eq_mode={mode!r} (allow_partial_stagea=True) found "
                    f"{n_bad_stagea}/{n_stagea_total} ({bad_frac:.1%}) Stage-A rows with null/non-finite {src_col} "
                    f"(limit <= {float(max_null_frac):.1%})!"
                )
        src_f = pl.col(src_col).cast(pl.Float64)
        src_fin = src_f.is_not_null() & src_f.is_finite()
        if dst_col in out.columns:
            dst_f = pl.col(dst_col).cast(pl.Float64)
            dst_fin = dst_f.is_not_null() & dst_f.is_finite()
            if mode in ("coalesce_anchored", "coalesce_sawri"):
                # Deduplicate DB anchors by canonical `(qid, metric_key)` BEFORE computing median shift
                # so duplicating or reordering any DB row has exact 0.0 ULP effect on filled scores!
                anch_df = out.filter(is_db_expr & dst_fin & src_fin)
                sh_col = f"__e2e_shift_{dst_col}"
                if anch_df.height > 0:
                    if mk_col is not None:
                        anch_dedup = (
                            anch_df.select(
                                pl.col("qid").cast(pl.Int64),
                                pl.col(mk_col).cast(pl.String).fill_null("").alias("__mk"),
                                dst_f.alias("__dst"),
                                src_f.alias("__src"),
                            )
                            .sort(["qid", "__mk", "__dst", "__src"], descending=[False, False, True, True])
                            .unique(["qid", "__mk"], keep="first")
                        )
                    else:
                        anch_dedup = anch_df.select(
                            pl.col("qid").cast(pl.Int64),
                            dst_f.alias("__dst"),
                            src_f.alias("__src"),
                        )
                    sh_df = anch_dedup.group_by("qid").agg(
                        (pl.col("__dst") - pl.col("__src")).median().alias(sh_col)
                    )
                else:
                    sh_df = pl.DataFrame(schema={"qid": pl.Int64, sh_col: pl.Float64})
                shift_joins.append((sh_col, sh_df))
                src_aligned = src_f + pl.col(sh_col).fill_null(0.0)
                if mode == "coalesce_sawri":
                    exprs.append(
                        pl.when(is_wri_expr & (~dst_fin) & src_fin).then(src_aligned).otherwise(dst_f).alias(dst_col)
                    )
                else:
                    exprs.append(
                        pl.when(dst_fin).then(dst_f).when(src_fin).then(src_aligned).otherwise(dst_f).alias(dst_col)
                    )
            elif mode == "coalesce":
                exprs.append(pl.when(dst_fin).then(dst_f).when(src_fin).then(src_f).otherwise(dst_f).alias(dst_col))
            else:
                exprs.append(
                    pl.when(is_p2_expr)
                    .then(pl.when(src_fin).then(src_f).otherwise(dst_f))
                    .otherwise(pl.when(src_fin).then(src_f).otherwise(dst_f))
                    .alias(dst_col)
                )
        else:
            if mode == "coalesce_sawri":
                # Strictly SA_wri-only when legacy column is absent (never populate DB or SA_edit rows!)
                exprs.append(
                    pl.when(is_wri_expr & src_fin).then(src_f).otherwise(pl.lit(None, dtype=pl.Float64)).alias(dst_col)
                )
            else:
                exprs.append(pl.when(src_fin).then(src_f).otherwise(pl.lit(None, dtype=pl.Float64)).alias(dst_col))

    if mode == "substitute":
        for tta_col in ("e2e_tta_score", "e2e_tta_stock"):
            if tta_col in out.columns:
                exprs.append(
                    pl.when(is_stagea_expr)
                    .then(pl.lit(None, dtype=pl.Float64))
                    .otherwise(pl.col(tta_col).cast(pl.Float64))
                    .alias(tta_col)
                )
    work = out
    tmp_cols: list[str] = []
    for sh_col, sh_df in shift_joins:
        if sh_col in work.columns:
            work = work.drop(sh_col)
        work = work.join(sh_df, on="qid", how="left", maintain_order="left")
        tmp_cols.append(sh_col)
    work = work.with_columns(exprs)
    if tmp_cols:
        work = work.drop(tmp_cols)
    return work


def attach_extra_physics_parquets(
    df: pl.DataFrame,
    extra_physics_parquets: Sequence[Path | str] | None = None,
    *,
    slim_engines: bool = True,
    allowed_cols: Sequence[str] | None = None,
    substitute_fwd6v2: bool = False,
    e2e_eq_mode: str = "none",
) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """Join optional external physics score parquet(s) (e.g. SpecMaster-Physics v1 / SpecUni v31 export).

    Joins on `["qid", "ik14"]` when both frames have `ik14` (avoiding dropped tautomer
    scores when external physics exports are keyed by `ik14`), falling back to
    `["qid", "metric_key"]` only if `ik14` is absent.
    Uses a strict allowlist of pure-physics column names/prefixes and forbids overwriting
    built-in non-plugin columns. When `allowed_cols` is provided (e.g. from a trained model's
    `cfg.extra_physics_cols`), only columns in `allowed_cols` are attached.
    When `substitute_fwd6v2=True`, `fwd6v2_lce_bilat` and `fwd6v2_explained` (when present)
    replace legacy `fwd6_lce_bilat` and `fwd6_explained` via coalesce (preserving Pass-2 rows
    where `fwd6v2_*` is null) instead of duplicating them as extra columns.
    Returns `(enriched_df, attached_physics_col_names)`.
    """
    if e2e_eq_mode not in _VALID_E2E_EQ_MODES:
        raise ValueError(
            f"[attach_extra_physics_parquets] Invalid e2e_eq_mode={e2e_eq_mode!r}; expected {sorted(_VALID_E2E_EQ_MODES)}"
        )
    need_e2e_eq = e2e_eq_mode != "none"
    if not extra_physics_parquets:
        if substitute_fwd6v2 or need_e2e_eq:
            raise ValueError(
                "[attach_extra_physics_parquets] FAIL-CLOSED: substitute_fwd6v2/e2e_eq_mode requires extra_physics_parquets!"
            )
        return df, ()

    allowed_set = set(allowed_cols) if allowed_cols is not None else None
    out = df
    attached: list[str] = []
    loaded_any = False
    for p_raw in extra_physics_parquets:
        p = Path(p_raw)
        if not p.is_file():
            if substitute_fwd6v2 or need_e2e_eq:
                raise ValueError(
                    f"[attach_extra_physics_parquets] FAIL-CLOSED: missing required physics parquet {p}!"
                )
            continue
        ext = pl.read_parquet(p)
        if ext.height == 0 or "qid" not in ext.columns:
            continue
        join_key = "ik14" if ("ik14" in ext.columns and "ik14" in out.columns) else "metric_key"
        if join_key not in ext.columns or join_key not in out.columns:
            continue
        num_cols = [
            c
            for c in ext.columns
            if ext.schema[c].is_numeric()
            and is_allowed_extra_physics_col(c, slim_engines=slim_engines)
            and (
                allowed_set is None
                or c in allowed_set
                or (substitute_fwd6v2 and c in _FWD6V2_SUB_SRCS)
                or (need_e2e_eq and c in _E2E_EQ_SRCS)
            )
        ]
        if not num_cols:
            continue
        loaded_any = True
        assert_clean_feature_names(num_cols, slim_engines=slim_engines, context="extra_physics_plugin")
        ext_clean = (
            ext.select([pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String)] + [pl.col(c).cast(pl.Float64) for c in num_cols])
            .unique(["qid", join_key], keep="first")
        )
        drop_old = [c for c in num_cols if c in out.columns and is_allowed_extra_physics_col(c, slim_engines=slim_engines)]
        if drop_old:
            out = out.drop(drop_old)
        out = out.join(ext_clean, on=["qid", join_key], how="left", maintain_order="left")
        for c in num_cols:
            if c not in attached:
                attached.append(c)

    if substitute_fwd6v2:
        if not loaded_any:
            raise ValueError(
                "[attach_extra_physics_parquets] FAIL-CLOSED: substitute_fwd6v2=True loaded no extra_physics_parquets!"
            )
        out = _apply_fwd6v2_substitution(out, context="attach_extra_physics_parquets")
        drop_sub = [c for c in _FWD6V2_SUB_SRCS if allowed_set is None or c not in allowed_set]
        if drop_sub:
            out = out.drop(drop_sub)
            attached = [c for c in attached if c not in drop_sub]
    if need_e2e_eq:
        if not loaded_any:
            raise ValueError(
                f"[attach_extra_physics_parquets] FAIL-CLOSED: e2e_eq_mode={e2e_eq_mode!r} loaded no extra_physics_parquets!"
            )
        out = _apply_e2e_eq(out, mode=e2e_eq_mode, context="attach_extra_physics_parquets")
        drop_e2e = [c for c in _E2E_EQ_SRCS if c in out.columns and (allowed_set is None or c not in allowed_set)]
        if drop_e2e:
            out = out.drop(drop_e2e)
            attached = [c for c in attached if c not in drop_e2e]
    return out, tuple(attached)


# ---------------------------------------------------------------------------
# Flat-Top Deadband & Regularized Logistic Regression Helpers
# ---------------------------------------------------------------------------


def flat_top_deadband(fit_gate: np.ndarray, *, lo: float = 0.15, hi: float = 0.40) -> np.ndarray:
    """Smooth cubic flat-top deadband: exact 0.0 for <= lo, exact 1.0 for >= hi."""
    fg = np.asarray(fit_gate, dtype=np.float64)
    u = np.clip((fg - float(lo)) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _cap_below_monotonic(lp: np.ndarray, ceiling: float) -> np.ndarray:
    """Shift log-scores down monotonically so max(lp) <= ceiling without flattening spread into ties."""
    if len(lp) == 0:
        return lp
    mx = float(np.max(lp))
    shift = max(0.0, mx - float(ceiling))
    return lp - shift if shift > 0.0 else lp


def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
    mx = float(np.max(x))
    ex = np.exp(np.clip(x - mx, -40.0, 0.0))
    return (x - mx) - math.log(max(float(ex.sum()), 1e-12))


def _dedup_by_key_max(vals: np.ndarray, keys: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Aggregate row scores by canonical `metric_key` (`max` per key) in deterministic sorted key order."""
    by_key: dict[str, float] = {}
    for v, k in zip(vals.tolist(), keys, strict=True):
        fv = float(v)
        prev = by_key.get(k)
        if prev is None or fv > prev:
            by_key[k] = fv
    ukeys = sorted(by_key.keys())
    return ukeys, np.array([by_key[k] for k in ukeys], dtype=np.float64)


def _dedup_log_softmax_1d(scores: np.ndarray, keys: Sequence[str], temp: float) -> np.ndarray:
    """Compute log-softmax strictly over deduplicated canonical `metric_key`s (`max` per key)
    in canonical-key-sorted order before mapping back to rows, so duplicate rows and input
    row ordering have exact 0.0 ULP effect (no floating-point summation-order drift)."""
    t = max(float(temp), 0.1)
    if len(scores) <= 1:
        return _log_softmax_1d(scores / t)
    ukeys, uvals = _dedup_by_key_max(scores, keys)
    ulp = _log_softmax_1d(uvals / t)
    key_to_lp = dict(zip(ukeys, ulp.tolist(), strict=True))
    return np.array([key_to_lp[k] for k in keys], dtype=np.float64)


@dataclass
class RegularizedLogisticModel:
    """Low-DOF L2-regularized logistic regression (pure NumPy/SciPy, JSON-serializable)."""

    feature_names: tuple[str, ...]
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    bias: float

    def predict_logit(self, x: np.ndarray) -> np.ndarray:
        xn = np.clip((np.asarray(x, dtype=np.float64) - self.mu) / self.sd, -6.0, 6.0)
        return xn @ self.coef + float(self.bias)

    def predict_proba(self, x: np.ndarray, *, logit_shift: float = 0.0) -> np.ndarray:
        return _sigmoid(self.predict_logit(x) + float(logit_shift))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "coef": self.coef.tolist(),
            "bias": float(self.bias),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RegularizedLogisticModel:
        return cls(
            feature_names=tuple(str(c) for c in d["feature_names"]),
            mu=np.asarray(d["mu"], dtype=np.float64),
            sd=np.asarray(d["sd"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            bias=float(d["bias"]),
        )


@dataclass
class FitGateV2Model:
    """Regime- and adduct-invariant same-candidate spectral-fit gate (v2).

    Evaluates zero-prior-bias orthogonal spectral sensors (`s1u_v5`, `fwd6_expl`,
    `e2e_v10`, `e2e_v2`, plus any plugged-in `--extra-physics-dir` sensors) on the
    SAME candidate `i`, renormalizing weights over finite sensors (ZERO missingness
    penalty, ZERO `ana_lib` prior-leak, 100% slate-size invariant).

    All sensor quantiles `(q50, q95 - q50)` and flat-top deadband thresholds
    `(deadband_lo, deadband_hi)` are fitted strictly on W1 training folds' DB rows.
    """

    sensor_names: tuple[str, ...]
    sensor_weights: tuple[float, ...]
    sensor_floors: tuple[float, ...]
    q50: tuple[float, ...]
    scale: tuple[float, ...]
    deadband_lo: float
    deadband_hi: float

    @classmethod
    def fit_on_w1(
        cls,
        feats: CleanSlimFeatures,
        row_db_tr_mask: np.ndarray,
        q_tr_mask: np.ndarray,
        *,
        row_decoy_tr_mask: np.ndarray | None = None,
        q_lo: float = 0.015,
        q_hi: float = 0.060,
        ctrl_q_lo: float = 0.90,
        ctrl_q_hi: float = 0.99,
        ctrl_shift: float = 1.35,
        ctrl_min_width: float = 0.25,
        ctrl_n_sim: int = 4000,
        seed: int = 20261205,
    ) -> FitGateV2Model:
        # Strictly candidate-local, 0.0 ULP slate-independent spectral-fit sensors ONLY!
        # Wires the 4 candidate-local base sensors plus any attached candidate-local forward
        # log-likelihood (`*_ll_fwd`, strictly per-(spectrum, candidate) and 0.0 ULP independent
        # of rivals and `cap120k` chunking). NEVER wires rival-coupled heads (`*_score`,
        # `*_s_duel`, `*_r_cross`, `sdelta_*`) into FitGateV2Model (all remain active in
        # `u_phys`, `u_full`, `u_nondb_sa`, and `sa_arbiter`).
        base_specs: list[tuple[str, float, float]] = [
            ("s1u_v5", 0.45, -3.0),
            ("e2e_v2", 0.35, -1.5),
            ("fwd6_expl", 0.12, -1.5),
            ("e2e_v10", 0.08, -1.5),
        ]
        base_names = {s[0] for s in base_specs}
        for col in feats.fit_sensor_raws:
            if col not in base_names and col.endswith("_ll_fwd"):
                base_specs.append((col, 0.25, -1.5))

        names: list[str] = []
        weights: list[float] = []
        floors: list[float] = []
        q50s: list[float] = []
        scales: list[float] = []
        n_rows = len(feats.qids)
        num_shift = np.zeros(n_rows, dtype=np.float64)
        den_shift = np.zeros(n_rows, dtype=np.float64)
        for sname, sw, sfl in base_specs:
            arr = feats.fit_sensor_raws.get(sname)
            if arr is None:
                continue
            fin_tr = row_db_tr_mask & np.isfinite(arr)
            if int(fin_tr.sum()) < 20:
                continue
            vals = arr[fin_tr]
            m50 = float(np.quantile(vals, 0.50))
            m95 = float(np.quantile(vals, 0.95))
            sc = max(m95 - m50, 1e-3)
            names.append(sname)
            weights.append(float(sw))
            floors.append(float(sfl))
            q50s.append(m50)
            scales.append(sc)
            # Joint whole-row shifted-spectrum score (preserves 100% of cross-sensor
            # correlations so duplicating/correlating sensors cannot artificially shrink variance!).
            fin_all = np.isfinite(arr)
            z_sh = np.where(fin_all, np.clip((arr - m50) / sc - float(ctrl_shift), float(sfl), 2.5), 0.0)
            num_shift += np.where(fin_all, float(sw) * z_sh, 0.0)
            den_shift += np.where(fin_all, float(sw), 0.0)

        tmp = cls(
            sensor_names=tuple(names),
            sensor_weights=tuple(weights),
            sensor_floors=tuple(floors),
            q50=tuple(q50s),
            scale=tuple(scales),
            deadband_lo=-0.30,
            deadband_hi=0.10,
        )
        if int(q_tr_mask.sum()) == 0:
            raise ValueError("FitGateV2Model.fit_on_w1 requires at least 1 training query in q_tr_mask.")

        j_row_shift = np.where(den_shift >= 0.45, num_shift / np.maximum(den_shift, 1e-8), np.nan)
        dec_mask = row_decoy_tr_mask if row_decoy_tr_mask is not None else row_db_tr_mask
        dec_pool = j_row_shift[dec_mask & np.isfinite(j_row_shift)]

        if len(dec_pool) >= 20 and ctrl_n_sim > 0:
            # Adaptive W1-OOF deadband calibrated via joint whole-row resampling of non-truth
            # W1 training-fold DB decoy rows: preserves cross-sensor correlations exactly while
            # adapting automatically to stronger orthogonal physics sensor suites.
            db_sizes = [
                int(feats.is_db[feats.q_order[b:e]].sum())
                for b, e in zip(feats.q_beg[q_tr_mask], feats.q_end[q_tr_mask], strict=True)
            ]
            med_k = max(int(np.median(db_sizes)) if db_sizes else 35, 25)
            rng = np.random.default_rng(int(seed))
            j_ctrl = np.max(dec_pool[rng.integers(0, len(dec_pool), size=(int(ctrl_n_sim), med_k))], axis=1)
            lo = float(np.quantile(j_ctrl, float(ctrl_q_lo)))
            hi = float(max(np.quantile(j_ctrl, float(ctrl_q_hi)), lo + float(ctrl_min_width)))
        else:
            j_all = tmp.predict_j_max(feats)
            j_tr = j_all[q_tr_mask]
            lo = float(np.quantile(j_tr, float(q_lo)))
            hi = float(np.quantile(j_tr, float(q_hi)))
            if hi <= lo + 1e-4:
                hi = lo + 0.10
        tmp.deadband_lo = lo
        tmp.deadband_hi = hi
        return tmp

    def predict_j_max(self, feats: CleanSlimFeatures) -> np.ndarray:
        n = len(feats.qids)
        nq = len(feats.unique_qids)
        if nq == 0 or n == 0 or not self.sensor_names:
            return np.zeros(nq, dtype=np.float64)

        # Weighted average over finite zero-prior sensors on the SAME candidate
        # (renormalized over finite sensors -> ZERO missingness penalty, ZERO ana_lib prior-leak!)
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)
        for sname, sw, sfl, m50, sc in zip(
            self.sensor_names, self.sensor_weights, self.sensor_floors, self.q50, self.scale, strict=True
        ):
            arr = feats.fit_sensor_raws.get(sname)
            if arr is None:
                continue
            fin = np.isfinite(arr)
            z = np.where(fin, np.clip((arr - m50) / sc, sfl, 2.5), 0.0)
            num += np.where(fin, sw * z, 0.0)
            den += np.where(fin, sw, 0.0)
        # Require multi-sensor / primary-sensor coverage (`den >= 0.45`) so Pass-2 rows
        # scored ONLY by `fwd6_expl` (missing `s1u_v5`/`e2e_v2`) cannot hijack `j_max`
        # with 100% weight on a single sensor (zero `is_db` / catalogue-flag dependency!).
        j_row = np.where(den >= 0.45, num / np.maximum(den, 1e-8), -2.0)

        # Evaluate spectral fit strictly over DB-anchored rows (`feats.is_db | feats.is_edit_sa`)
        # so spectrum-conditioned de novo writers (`SA_wri` e.g. `sg_wri_perm`, and `Pass-2`)
        # can NEVER hijack the DB prior/C1 fit gate!
        db_anchored = feats.is_db | (feats.is_edit_sa & (~feats.is_wri_sa))
        out = np.full(nq, -2.0, dtype=np.float64)
        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            idx = feats.q_order[b:e]
            anc_idx = idx[db_anchored[idx]]
            if len(anc_idx) > 0:
                out[qi] = float(np.max(j_row[anc_idx]))
        return out

    def predict_fg_eff(self, feats: CleanSlimFeatures) -> tuple[np.ndarray, np.ndarray]:
        j_max = self.predict_j_max(feats)
        fg_eff = flat_top_deadband(j_max, lo=self.deadband_lo, hi=self.deadband_hi)
        return j_max, fg_eff

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_names": list(self.sensor_names),
            "sensor_weights": list(self.sensor_weights),
            "sensor_floors": list(self.sensor_floors),
            "q50": list(self.q50),
            "scale": list(self.scale),
            "deadband_lo": float(self.deadband_lo),
            "deadband_hi": float(self.deadband_hi),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FitGateV2Model:
        return cls(
            sensor_names=tuple(str(s) for s in d["sensor_names"]),
            sensor_weights=tuple(float(v) for v in d["sensor_weights"]),
            sensor_floors=tuple(float(v) for v in d["sensor_floors"]),
            q50=tuple(float(v) for v in d["q50"]),
            scale=tuple(float(v) for v in d["scale"]),
            deadband_lo=float(d["deadband_lo"]),
            deadband_hi=float(d["deadband_hi"]),
        )


def fit_regularized_logistic(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1e-2,
) -> RegularizedLogisticModel:
    """Fit L2-regularized binary logistic regression via L-BFGS-B."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if sample_weight is None:
        wf = np.ones(len(yf), dtype=np.float64)
    else:
        wf = np.asarray(sample_weight, dtype=np.float64)
    wf = wf / max(float(wf.mean()), 1e-12)

    mu = np.mean(xf, axis=0)
    sd = np.maximum(np.std(xf, axis=0), 1e-3)
    xn = np.clip((xf - mu) / sd, -6.0, 6.0)
    d = xn.shape[1]

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = xn @ w + b
        # Numerically stable binary cross-entropy
        loss_vec = np.logaddexp(0.0, z) - yf * z
        loss = float(np.mean(wf * loss_vec)) + 0.5 * float(l2) * float(np.dot(w, w))
        p = _sigmoid(z)
        err = wf * (p - yf) / float(len(yf))
        gw = xn.T @ err + float(l2) * w
        gb = float(np.sum(err))
        return loss, np.concatenate([gw, [gb]])

    init = np.zeros(d + 1, dtype=np.float64)
    pos_rate = float(np.clip(np.average(yf, weights=wf), 1e-4, 1.0 - 1e-4))
    init[d] = math.log(pos_rate / (1.0 - pos_rate))
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    params = res.x
    return RegularizedLogisticModel(
        feature_names=tuple(feature_names),
        mu=mu,
        sd=sd,
        coef=params[:d].copy(),
        bias=float(params[d]),
    )


# ---------------------------------------------------------------------------
# Extracted Feature Bundle (Flat Row-Aligned Arrays + Query Index)
# ---------------------------------------------------------------------------


@dataclass
class CleanSlimFeatures:
    """Strictly leak-free flat feature bundle extracted from a canonical mixed slate."""

    qids: np.ndarray  # (N_rows,) int64
    unique_qids: np.ndarray  # (N_q,) int64
    q_order: np.ndarray  # (N_rows,) int64
    q_beg: np.ndarray  # (N_q,) int64
    q_end: np.ndarray  # (N_q,) int64
    x_phys: np.ndarray  # (N_rows, D_phys) float32 — STRICTLY D_full ONLY!
    x_full: np.ndarray  # (N_rows, D_full_all) float32 — D_full + A1 + B + C + F
    x_nondb_sa: np.ndarray  # (N_rows, D_nd) float32 — D_full + B + C + F (Stage-A non-DB)
    q_fit_feats: np.ndarray  # (N_q, 15) float64 — scan-count-invariant absolute-fit sensors
    is_db: np.ndarray  # (N_rows,) bool
    is_stagea: np.ndarray  # (N_rows,) bool
    is_wri_sa: np.ndarray  # (N_rows,) bool
    is_edit_sa: np.ndarray  # (N_rows,) bool
    is_pass2: np.ndarray  # (N_rows,) bool
    is_gc: np.ndarray  # (N_rows,) bool
    has_core_phys: np.ndarray  # (N_rows,) bool
    c1_verified_hi: np.ndarray  # (N_rows,) bool
    c1_verified_t2: np.ndarray  # (N_rows,) bool
    c1_prob_raw: np.ndarray  # (N_rows,) float64
    phys_consensus: np.ndarray  # (N_rows,) float64
    raw_fwd6_lce: np.ndarray  # (N_rows,) float64
    raw_fwd6_expl: np.ndarray  # (N_rows,) float64
    raw_e2e10: np.ndarray  # (N_rows,) float64
    raw_e2e2: np.ndarray  # (N_rows,) float64
    raw_s1u: np.ndarray  # (N_rows,) float64
    raw_c2_q: np.ndarray  # (N_rows,) float64
    raw_c2_pmi: np.ndarray  # (N_rows,) float64
    raw_ana_lib: np.ndarray  # (N_rows,) float64
    fit_sensor_raws: dict[str, np.ndarray]  # row-aligned zero-prior spectral sensors for FitGateV2Model
    fh_logp_rel: np.ndarray  # (N_rows,) float64
    clean_prior_alg: np.ndarray  # (N_rows,) float64
    p2_route_bonus: np.ndarray  # (N_rows,) float64
    metric_keys: list[str]
    smiles: list[str]
    phys_feat_names: tuple[str, ...]
    full_feat_names: tuple[str, ...]
    nondb_feat_names: tuple[str, ...]
    fit_feat_names: tuple[str, ...]
    extra_physics_cols: tuple[str, ...] = ()
    c1_n_matched: np.ndarray | None = None  # (N_rows,) float64
    c1_marg_logit: np.ndarray | None = None  # (N_rows,) float64 (NaN if absent)
    c1_max_pair_logit: np.ndarray | None = None  # (N_rows,) float64 (NaN if absent)
    c1_match_frac: np.ndarray | None = None  # (N_rows,) float64
    c1_compat_pol: np.ndarray | None = None  # (N_rows,) float64
    c1_compat_add: np.ndarray | None = None  # (N_rows,) float64
    c1_compat_ce: np.ndarray | None = None  # (N_rows,) float64
    n_scans: np.ndarray | None = None  # (N_rows,) float64
    isodiff_delta: np.ndarray | None = None  # (N_rows,) float64 (NaN when gate <= 0 or absent)
    isodiff_gate: np.ndarray | None = None  # (N_rows,) float64 (0.0 when absent/unscored)
    isodiff_score: np.ndarray | None = None  # (N_rows,) float64 (NaN when gate <= 0 or absent)


ISODIFF_FINALIST_COLS: tuple[str, ...] = ("isodiff_v3_delta", "isodiff_v3_gate", "isodiff_v3_score")
ISODIFF_VERIFIED_PANELS: tuple[str, ...] = ("w1", "h1", "np500", "sg_right", "sg_perm")


def verify_isodiff_provenance(
    isodiff_dir: Path,
    panels: tuple[str, ...] = ISODIFF_VERIFIED_PANELS,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of `isodiff_dir` sidecars and checkpoint against `provenance.json`."""
    prov_path = isodiff_dir / "provenance.json"
    if not prov_path.is_file():
        prov_path = isodiff_dir.parent / "provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(f"[isodiff] FAIL-CLOSED: missing provenance.json in {isodiff_dir}!")
    prov = json.loads(prov_path.read_text())
    if prov.get("swapguard_passed") is not True:
        raise RuntimeError(
            f"[isodiff] FAIL-CLOSED: {prov_path} requires swapguard_passed=True (got {prov.get('swapguard_passed')!r})!"
        )
    ckpt_sha = prov.get("checkpoint_sha256")
    if not isinstance(ckpt_sha, str) or not _SHA256_HEX_RE.fullmatch(ckpt_sha):
        raise RuntimeError(
            f"[isodiff] FAIL-CLOSED: {prov_path} missing/invalid 64-hex checkpoint_sha256={ckpt_sha!r}!"
        )
    ckpt_raw = prov.get("checkpoint_path")
    if not isinstance(ckpt_raw, str) or not ckpt_raw:
        raise RuntimeError(f"[isodiff] FAIL-CLOSED: {prov_path} missing required checkpoint_path!")
    ckpt_p = Path(ckpt_raw)
    if not ckpt_p.is_file():
        raise RuntimeError(f"[isodiff] FAIL-CLOSED: checkpoint_path is missing or unreadable: {ckpt_p}!")
    live_ckpt_sha = _sha256_file(ckpt_p)
    if live_ckpt_sha != ckpt_sha:
        raise RuntimeError(
            f"[isodiff] FAIL-CLOSED: checkpoint SHA-256 mismatch for {ckpt_p} "
            f"(live={live_ckpt_sha} != provenance={ckpt_sha})!"
        )
    slate_hashes = prov.get("per_slate_sha256") or {}
    verified_paths: dict[str, Path] = {}
    for panel in panels:
        pq = isodiff_dir / f"{panel}.parquet"
        if not pq.is_file():
            raise RuntimeError(f"[isodiff] FAIL-CLOSED: missing required parquet {pq}!")
        exp_h = slate_hashes.get(panel)
        live_h = _sha256_file(pq)
        if not isinstance(exp_h, str) or not _SHA256_HEX_RE.fullmatch(exp_h) or live_h != exp_h:
            raise RuntimeError(
                f"[isodiff] FAIL-CLOSED: {pq} SHA-256 mismatch (live={live_h} != provenance={exp_h!r})!"
            )
        verified_paths[panel] = pq.resolve()
    prov["_verified_paths"] = verified_paths
    return prov


def attach_isodiff_parquets(
    df: pl.DataFrame,
    isodiff_parquets: Sequence[Path | str] | None = None,
    *,
    verify_provenance: bool = False,
    min_roster_overlap: float = 0.90,
) -> pl.DataFrame:
    """Left-join Top-K IsoDiff-v3 finalist columns (`isodiff_v3_delta/gate/score`) strictly for exact-key posterior use.

    Never duplicates rows and never adds columns to 96-row base LGBM `extra_physics_cols`.
    Enforces optional provenance SHA-256 verification and fail-closed finalist-roster alignment.
    """
    if not isodiff_parquets:
        return df
    verified_dirs: dict[Path, set[Path]] = {}
    out = df.drop([c for c in ISODIFF_FINALIST_COLS if c in df.columns])
    for raw_p in isodiff_parquets:
        p = Path(raw_p).resolve()
        if not p.is_file():
            if verify_provenance:
                raise FileNotFoundError(f"[isodiff] FAIL-CLOSED: missing isodiff parquet {p}")
            continue
        if verify_provenance:
            parent = p.parent
            if parent not in verified_dirs:
                prov = verify_isodiff_provenance(parent)
                verified_dirs[parent] = set(prov["_verified_paths"].values())
            if p not in verified_dirs[parent]:
                raise RuntimeError(f"[isodiff] FAIL-CLOSED: unverified isodiff parquet {p}!")
        idf = pl.read_parquet(p)
        if "qid" not in idf.columns and "bag_id" in idf.columns:
            idf = idf.rename({"bag_id": "qid"})
        if "qid" not in idf.columns:
            continue
        present = [c for c in ISODIFF_FINALIST_COLS if c in idf.columns]
        if not present:
            continue
        if "metric_key" in idf.columns and "metric_key" in out.columns:
            jkey = "metric_key"
        elif "ik14" in idf.columns and "ik14" in out.columns:
            jkey = "ik14"
        else:
            continue
        # Only aggregate finite scored rows (`isodiff_v3_gate > 0`) when gate is present so
        # unscored 0.0 rows never shadow a scored duplicate of the same `(qid, jkey)`.
        work = idf.select(
            [pl.col("qid").cast(pl.Int64), pl.col(jkey).cast(pl.String)] + [pl.col(c).cast(pl.Float64) for c in present]
        )
        if "isodiff_v3_gate" in present:
            bad_gate = work.filter(
                pl.col("isodiff_v3_gate").is_not_null()
                & ((~pl.col("isodiff_v3_gate").is_finite()) | (pl.col("isodiff_v3_gate") < 0.0) | (pl.col("isodiff_v3_gate") > 1.0 + 1e-6))
            )
            if bad_gate.height > 0:
                raise ValueError(f"[isodiff] FAIL-CLOSED: invalid/non-finite isodiff_v3_gate in {p} ({bad_gate.height} rows)!")
            work = work.filter(pl.col("isodiff_v3_gate").is_finite() & (pl.col("isodiff_v3_gate") > 0.0))
        if work.height == 0:
            if verify_provenance:
                raise ValueError(
                    f"[isodiff] FAIL-CLOSED: zero active scored rows (all-zero isodiff_v3_gate) in {p}!"
                )
            continue
        if "isodiff_v3_delta" in present:
            bad_delta = work.filter(~pl.col("isodiff_v3_delta").is_finite())
            if bad_delta.height > 0:
                raise ValueError(f"[isodiff] FAIL-CLOSED: non-finite isodiff_v3_delta on scored rows in {p}!")
        agg_df = work.group_by(["qid", jkey]).agg([pl.col(c).max().alias(c) for c in present])
        if out.height > 0 and min_roster_overlap > 0.0:
            if "is_db" in out.columns or "is_stagea" in out.columns:
                m_fin_roster = (
                    (pl.col("is_db").cast(pl.Boolean).fill_null(False) if "is_db" in out.columns else pl.lit(False))
                    | (pl.col("is_stagea").cast(pl.Boolean).fill_null(False) if "is_stagea" in out.columns else pl.lit(False))
                )
                roster_src = out.filter(m_fin_roster)
            else:
                roster_src = out
            df_qids = roster_src.select(pl.col("qid").cast(pl.Int64)).unique()
            scored_in_q = agg_df.join(df_qids, on="qid", how="inner")
            if scored_in_q.height == 0:
                raise ValueError(
                    f"[isodiff] FAIL-CLOSED: zero overlapping qids between {p} and target finalist roster!"
                )
            df_roster = roster_src.select(pl.col("qid").cast(pl.Int64), pl.col(jkey).cast(pl.String)).unique()
            matched_rows = scored_in_q.join(df_roster, on=["qid", jkey], how="inner")
            matched_n = matched_rows.height
            matched_qids = matched_rows.select("qid").unique().height
            overlap = float(matched_n) / float(scored_in_q.height)
            qid_cov = float(matched_qids) / float(max(df_qids.height, 1))
            # Mixed Stage-A slates must match >= min_roster_overlap (default 90%) on BOTH row overlap
            # and target-query coverage; DB-only subsets (e.g. `sg_r_db`) naturally omit non-DB rows.
            has_nondb_rows = (
                bool((~roster_src["is_db"].cast(pl.Boolean).fill_null(True)).any())
                if "is_db" in roster_src.columns
                else True
            )
            eff_min_overlap = float(min_roster_overlap) if has_nondb_rows else min(float(min_roster_overlap), 0.50)
            if overlap < eff_min_overlap or qid_cov < eff_min_overlap:
                raise ValueError(
                    f"[isodiff] FAIL-CLOSED: finalist-roster mismatch for {p}: "
                    f"row_overlap={matched_n}/{scored_in_q.height} ({overlap:.1%}), "
                    f"qid_coverage={matched_qids}/{df_qids.height} ({qid_cov:.1%}) "
                    f"(min required {eff_min_overlap:.1%})!"
                )
        out = out.drop([c for c in present if c in out.columns]).join(
            agg_df,
            on=["qid", jkey],
            how="left",
            maintain_order="left",
        )
    return out


FIT_GATE_FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"qmax_{s}" for s in ABS_FIT_SENSOR_NAMES]
    + [f"qmean_{s}" for s in ABS_FIT_SENSOR_NAMES]
    + [f"has_{s}" for s in ABS_FIT_SENSOR_NAMES]
)


def extract_clean_slim_features(
    df: pl.DataFrame,
    *,
    slim_engines: bool = True,
    extra_physics_cols: Sequence[str] = (),
    c1_gate_thr: float = 0.65,
    c1_hi_thr: float = 0.85,
    c1_min_peaks: int = 2,
    c1_in_u_full: bool = True,
) -> CleanSlimFeatures:
    """Extract strictly leak-free Slim features from a canonical mixed slate.

    Invariants:
      - `x_phys` reads ONLY surviving Slim physics engines (`Fwd6b`, `E2E-v10.2`, `E2E-v2`
        + optional plug-in physics) + pure spectrum-conditioned FormulaHead.
        It is `0.0 ULP` invariant to any prior (`A1`), `c2`, `s1u_v5`, `B`, `F`, or legacy
        rank (`s2`, `base_score`, `u_member`, `release`).
      - `x_full` reads ONLY `D_full + A1 (clean non-pc_sids, non-in_library) + B (SE3 + C1 v4)
        + C (c2 + s1u_v5) + F (route)`.
      - Strictly asserts ZERO `pc_sids`, ZERO `in_library`, ZERO legacy `s2`, ZERO scrapped engines.
    """
    # Ignore inline optional plug-in columns (`su30_norag`, `su30_fwd`) unless explicitly enabled
    # in `extra_physics_cols` so untrained inline columns have exact 0.0 ULP effect!
    extra_set = set(extra_physics_cols)
    drop_inline_opt = [c for c in ("su30_norag", "su30_fwd") if c in df.columns and c not in extra_set]
    if drop_inline_opt:
        df = df.drop(drop_inline_opt)

    n = df.height
    qids = df["qid"].cast(pl.Int64).to_numpy()
    is_db = _safe_bool(df, "is_db", True) if "is_db" in df.columns else _safe_bool(df, "member", True)
    is_stagea = _safe_bool(df, "is_stagea", True)
    is_wri_sa = _safe_bool(df, "is_wri_stagea", False)
    is_edit_sa = _safe_bool(df, "is_edit_stagea", False)
    is_p2_c3 = _safe_bool(df, "is_pass2_c3", False)
    is_gc = _safe_bool(df, "is_gc_v3", False)
    is_pass2 = is_p2_c3 | is_gc | (~is_stagea)
    is_multi_route = _safe_bool(df, "is_multi_route", False)

    q_order, q_beg, q_end = _group_bounds(qids)
    uq = qids[q_order[q_beg]] if len(q_beg) > 0 else np.zeros(0, dtype=np.int64)

    if "formula" in df.columns:
        f_list = df["formula"].cast(pl.String).fill_null("").to_list()
        qf_str = np.asarray([f"{int(q)}|{f}" for q, f in zip(qids.tolist(), f_list, strict=True)], dtype=object)
        _, qf_id = np.unique(qf_str, return_inverse=True)
    else:
        qf_id = qids.copy()
    qf_order, qf_beg, qf_end = _group_bounds(qf_id)

    mk_col = "metric_key" if "metric_key" in df.columns else ("key" if "key" in df.columns else "ik14")
    mkeys = df[mk_col].cast(pl.String).fill_null("").to_list()
    smis = (
        df["smiles"].cast(pl.String).fill_null(df[mk_col].cast(pl.String)).to_list()
        if "smiles" in df.columns
        else list(mkeys)
    )

    # -----------------------------------------------------------------------
    # 1. Pure-Physics Feature Matrix `x_phys` (`D_full` + shift-invariant `s1u_v5` ONLY!)
    #    Uses ONLY continuous relative transforms over unique canonical keys (0.0 ULP invariant
    #    to catalogue/route flags, priors, duplicate rows, and legacy ranks; NO missingness masks `__m`).
    engines: list[tuple[str, str, str | None, str | None, float]] = list(SLIM_STAGEB_ENGINES)
    if not slim_engines:
        engines.extend(FULL_STAGEB_EXTRA_ENGINES)

    seen_eng_cols = {c[1] for c in engines}
    plugin_spec_by_col = {pcol: (pname, pweight) for pname, pcol, pweight in PLUGIN_SPECMASTER_PHYSICS}
    for col in extra_physics_cols:
        if not is_allowed_extra_physics_col(col, slim_engines=slim_engines):
            raise ValueError(f"[extract_clean_slim_features] Disallowed extra_physics_col: {col!r}")
        if col not in seen_eng_cols:
            if col in plugin_spec_by_col:
                pname, pweight = plugin_spec_by_col[col]
                engines.append((pname, col, None, None, pweight))
            else:
                engines.append((f"plug_{col}", col, None, None, 0.25))
            seen_eng_cols.add(col)

    # Deduplicate canonical `metric_key`s BEFORE computing query-relative feature transforms so
    # exact duplicates or tautomer copies (winning OR non-winning) have 0.0 ULP effect on mean/std/pct!
    # Tie-break structurally over EVERY active pure-physics input column (including all engine base/TTA/stock
    # columns like `e2e_tta_score`, `s1u_v5`, FormulaHead, and all `extra_physics_cols`) + SMILES
    # (zero catalogue/prior dependency -> x_phys stays 0.0 ULP prior-invariant).
    _rk_seen: set[str] = set()
    _rk_col_names: list[str] = []
    for _, base_c, tta_c, stock_c, _ in engines:
        for cname in (base_c, tta_c, stock_c):
            if cname and cname in df.columns and cname not in _rk_seen:
                _rk_seen.add(cname)
                _rk_col_names.append(cname)
    for cname in ("s1u_v5", "s1u_v5_tta", "fh_logp", "fh_prob", "fh_gap", "fh_rank", *sorted(extra_physics_cols)):
        if cname in df.columns and cname not in _rk_seen:
            _rk_seen.add(cname)
            _rk_col_names.append(cname)
    _rk_cols = [np.nan_to_num(_safe_f64(df, c, -1e9), nan=-1e9) for c in _rk_col_names]
    _rk_formulas = df["formula"].cast(pl.String).fill_null("").to_list() if "formula" in df.columns else [""] * n
    # Remaining aux/prior/C1/C2/route columns + any other clean columns in `df` (used ONLY for
    # `anchor_db`/`anchor_nd_sa` tie-breaking AFTER `(all_physics_cols..., formula, smiles)` so
    # `anchor_all`/`x_phys` remains 0.0 ULP invariant to catalogue/prior columns while
    # `anchor_db`/`anchor_nd_sa` is mathematically complete over every clean column in `df`!).
    _aux_tie_names = (
        "ana_lib_max",
        "ana_lib_cos_tan",
        "ana_uni_max",
        "c1_prob",
        "c1_max_n_matched",
        "c1_verified",
        "n_routes",
        "guided_flag",
        "abs_ppm",
        "pc_literature",
        "pc_synonyms",
        "pc_patents",
        "pc_n_cids",
        "coconut_organisms",
        "lotus_organisms",
        "in_coconut",
        "in_lotus",
        "in_hmdb",
        "in_chebi",
        "in_lipidmaps",
        "in_npatlas",
        "np_likeness",
        "q",
        "pmi",
        "prior",
        "in_3way",
        "in_gc_v3",
        "in_gc_v2",
        "is_multi_route",
    )
    _aux_seen = set(_rk_seen) | set(_KEY_COLS) | set(BANNED_LEGACY_AND_LEAK_COLUMNS) | set(ISODIFF_FINALIST_COLS)
    _rk_aux_cols: list[np.ndarray] = []
    for cname in _aux_tie_names:
        if cname in df.columns and cname not in _aux_seen:
            _aux_seen.add(cname)
            if df.schema[cname] == pl.Boolean:
                _rk_aux_cols.append(_safe_bool(df, cname, False).astype(np.float64))
            else:
                _rk_aux_cols.append(np.nan_to_num(_safe_f64(df, cname, -1e9), nan=-1e9))
    _rk_extra_meta: list[list[tuple[int, str]]] = []
    for cname in sorted(df.columns):
        cl = cname.lower()
        if cname in _aux_seen or cl in BANNED_LEGACY_AND_LEAK_COLUMNS:
            continue
        if slim_engines and any(cl.startswith(s) for s in SCRAPPED_SLIM_ENGINE_COLUMNS):
            continue
        dt = df.schema[cname]
        if dt.is_numeric():
            _rk_aux_cols.append(np.nan_to_num(_safe_f64(df, cname, -1e9), nan=-1e9))
        elif dt == pl.Boolean:
            _rk_aux_cols.append(_safe_bool(df, cname, False).astype(np.float64))
        elif dt in (pl.String, pl.Utf8, pl.Categorical) or isinstance(dt, pl.Enum):
            try:
                vals_s = df[cname].cast(pl.String).fill_null("").to_list()
            except pl.exceptions.InvalidOperationError:
                continue
            _rk_extra_meta.append([(1 if v else 0, v) for v in vals_s])

    def _canonical_rep_mask(subset: np.ndarray | None, *, include_aux: bool = False) -> np.ndarray:
        rep = np.zeros(n, dtype=np.bool_)
        for b, e in zip(q_beg, q_end, strict=True):
            idx = q_order[b:e]
            sub_idx = idx[subset[idx]] if subset is not None else idx
            best_by_key: dict[str, tuple[tuple[Any, ...], int]] = {}
            for r in sub_idx:
                ri = int(r)
                mk = mkeys[ri]
                f_s = _rk_formulas[ri]
                base_rk = tuple(float(arr[ri]) for arr in _rk_cols) + (1 if f_s else 0, f_s, smis[ri])
                if include_aux and (_rk_aux_cols or _rk_extra_meta):
                    rk = (
                        base_rk
                        + tuple(float(arr[ri]) for arr in _rk_aux_cols)
                        + tuple(meta[ri] for meta in _rk_extra_meta)
                    )
                else:
                    rk = base_rk
                prev = best_by_key.get(mk)
                if prev is None or rk > prev[0]:
                    best_by_key[mk] = (rk, ri)
            for _, ri in best_by_key.values():
                rep[ri] = True
        return rep

    # Anchor pure-physics `x_phys` strictly over unique canonical keys across ALL rows in each query
    # (0.0 ULP invariant to catalogue flags, priors, and duplicate rows!).
    # Anchor DB-specific aux/prior features (`x_full`) on unique canonical Stage-A DB rows.
    anchor_all = _canonical_rep_mask(None, include_aux=False)
    anchor_fit = _canonical_rep_mask(is_db | (is_edit_sa & (~is_wri_sa)), include_aux=False)
    anchor_db = _canonical_rep_mask(is_db & is_stagea, include_aux=True)
    anchor_nd_sa = _canonical_rep_mask((~is_db) & is_stagea, include_aux=True)

    phys_cols: list[np.ndarray] = []
    phys_names: list[str] = []
    phys_aux_cols: list[np.ndarray] = []
    phys_aux_names: list[str] = []
    w_num = np.zeros(n, dtype=np.float64)
    w_den = np.zeros(n, dtype=np.float64)
    core_z_list: list[np.ndarray] = []
    core_m_list: list[np.ndarray] = []
    raw_by_eng: dict[str, np.ndarray] = {}
    raw_fit_by_eng: dict[str, np.ndarray] = {}

    # Raw-unit query/formula gaps (matches d2_s2_dissection `7_ALL_CLEAN` exact recipe!)
    raw_gap_cols: list[np.ndarray] = []
    raw_gap_names: list[str] = []

    def _add_raw_gaps(name: str, vals: np.ndarray) -> None:
        rg = np.full(n, -5.0, dtype=np.float64)
        rfg = np.full(n, -5.0, dtype=np.float64)
        rfmg = np.full(n, -5.0, dtype=np.float64)
        q_mx = np.full(n, np.nan, dtype=np.float64)
        fin = np.isfinite(vals)
        for b, e in zip(q_beg, q_end, strict=True):
            idx = q_order[b:e]
            f = fin[idx]
            if not f.any():
                continue
            anc = f & anchor_db[idx]
            use = anc if anc.any() else f
            mx = float(np.max(vals[idx[use]]))
            q_mx[idx] = mx
            rg[idx] = np.where(f, np.clip(vals[idx] - mx, -20.0, 2.0), -5.0)
        for b, e in zip(qf_beg, qf_end, strict=True):
            idx = qf_order[b:e]
            f = fin[idx]
            if not f.any():
                continue
            anc = f & anchor_db[idx]
            use = anc if anc.any() else f
            fmx = float(np.max(vals[idx[use]]))
            rfg[idx] = np.where(f, np.clip(vals[idx] - fmx, -20.0, 2.0), -5.0)
            if np.isfinite(q_mx[idx[0]]):
                rfmg[idx] = float(np.clip(fmx - q_mx[idx[0]], -20.0, 2.0))
        raw_gap_cols.extend([rg, rfg, rfmg])
        raw_gap_names.extend([f"{name}__rgap", f"{name}__rfgap", f"{name}__rfmax_gap"])

    for eng_name, base_c, tta_c, stock_c, weight in engines:
        raw = _db_anchored_centered_tta(df, q_order, q_beg, q_end, anchor_all, base_c, tta_c, stock_c)
        raw_by_eng[eng_name] = raw
        raw_fit_by_eng[eng_name] = (
            _db_anchored_centered_tta(df, q_order, q_beg, q_end, anchor_fit, base_c, tta_c, stock_c)
            if tta_c is not None
            else raw
        )
        rel = _compute_rel_transforms(raw, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_all)
        _add_raw_gaps(eng_name, raw)
        # Keep fwd6_expl & missingness masks out of u_phys (strict SwapGuard hygiene), in x_full
        if eng_name in ("fwd6_expl", "fwd5_expl"):
            for tk in ("z", "m", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
                phys_aux_cols.append(rel[tk])
                phys_aux_names.append(f"{eng_name}__{tk}")
        else:
            for tk in ("z", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
                phys_cols.append(rel[tk])
                phys_names.append(f"{eng_name}__{tk}")
            phys_aux_cols.append(rel["m"])
            phys_aux_names.append(f"{eng_name}__m")
        if weight > 0.0:
            fin_b = rel["m"] > 0.5
            w_num += np.where(fin_b, weight * rel["z"], 0.0)
            w_den += np.where(fin_b, weight, 0.0)
            if eng_name not in ("fwd6_expl", "fwd5_expl"):
                core_z_list.append(rel["z"])
                core_m_list.append(rel["m"])

    has_core_phys = w_den >= 0.15
    phys_consensus = np.where(w_den > 1e-8, w_num / np.maximum(w_den, 1e-8), -2.5)

    if core_z_list:
        cmat = np.stack(core_z_list, axis=1)
        mmat = np.stack(core_m_list, axis=1)
        cnt = mmat.sum(axis=1)
        n_fin_frac = cnt / max(float(len(core_z_list)), 1.0)
        c_mean = np.where(mmat > 0.5, cmat, 0.0).sum(axis=1) / np.maximum(cnt, 1.0)
        c_var = np.where(mmat > 0.5, (cmat - c_mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt, 1.0)
        phys_neg_std = np.where(cnt >= 2.0, -np.sqrt(np.maximum(c_var, 0.0)), 0.0)
        phys_min_z = np.where(cnt >= 1.0, np.where(mmat > 0.5, cmat, 1e9).min(axis=1), -2.5)
    else:
        n_fin_frac = np.zeros(n, dtype=np.float64)
        phys_neg_std = np.zeros(n, dtype=np.float64)
        phys_min_z = phys_consensus.copy()

    cons_rel = _compute_rel_transforms(
        np.where(w_den > 1e-8, phys_consensus, np.nan),
        q_order,
        q_beg,
        q_end,
        qf_order,
        qf_beg,
        qf_end,
        anchor_all,
    )
    phys_cols.extend(
        [
            phys_consensus,
            phys_min_z,
            phys_neg_std,
            cons_rel["pct"],
            cons_rel["gap"],
            cons_rel["fgap"],
            cons_rel["fpct"],
            cons_rel["fmean"],
            cons_rel["fmax_gap"],
        ]
    )
    phys_names.extend(
        [
            "phys_consensus",
            "phys_min_z",
            "phys_neg_std",
            "phys_cons__pct",
            "phys_cons__gap",
            "phys_cons__fgap",
            "phys_cons__fpct",
            "phys_cons__fmean",
            "phys_cons__fmax_gap",
        ]
    )
    phys_aux_cols.extend([n_fin_frac, has_core_phys.astype(np.float64)])
    phys_aux_names.extend(["n_fin_phys_frac", "has_core_phys"])

    # Pure spectrum-conditioned FormulaHead (strictly spectrum-dependent for SwapGuard hygiene!)
    fh_lp_raw = _safe_f64(df, "fh_logp", np.nan)
    fh_gap_col = _safe_f64(df, "fh_gap", np.nan)
    fh_prob = np.clip(_safe_f64(df, "fh_prob", 0.0), 0.0, 1.0)
    fh_rank = np.clip(_safe_f64(df, "fh_rank", 20.0), 1.0, 50.0)
    fh_rank_inv = 1.0 / fh_rank
    abs_ppm_pen = -np.clip(_safe_f64(df, "abs_ppm", 5.0), 0.0, 25.0) / 10.0

    fh_logp_rel = np.full(n, -2.0, dtype=np.float64)
    for b, e in zip(q_beg, q_end, strict=True):
        idx = q_order[b:e]
        seg = fh_lp_raw[idx]
        f = np.isfinite(seg)
        if f.any():
            mx = float(np.max(seg[f]))
            fh_logp_rel[idx] = np.where(f, np.clip(seg - mx, -8.0, 0.0), -4.0)
        elif np.isfinite(fh_gap_col[idx]).any():
            fh_logp_rel[idx] = np.where(np.isfinite(fh_gap_col[idx]), np.clip(fh_gap_col[idx], -8.0, 0.0), -2.0)

    # DB-anchored slate geometry counts (computed strictly over DB rows so non-DB writers never pollute DB features!)
    formula_isomers_log = np.zeros(n, dtype=np.float64)
    formula_share = np.zeros(n, dtype=np.float64)
    n_formulas_log = np.zeros(n, dtype=np.float64)
    q_len_arr = np.ones(n, dtype=np.float64)
    for b, e in zip(q_beg, q_end, strict=True):
        idx = q_order[b:e]
        db_sub = idx[anchor_db[idx]] if anchor_db[idx].any() else idx
        q_len_arr[idx] = float(len(db_sub))
        n_formulas_log[idx] = math.log1p(float(len(np.unique(qf_id[db_sub]))))
    for b, e in zip(qf_beg, qf_end, strict=True):
        idx = qf_order[b:e]
        db_cnt = float(anchor_db[idx].sum())
        cnt_f = db_cnt if db_cnt > 0.0 else float(len(idx))
        formula_isomers_log[idx] = math.log1p(cnt_f)
        formula_share[idx] = np.clip(cnt_f / np.maximum(q_len_arr[idx], 1.0), 0.0, 1.0)

    # Raw absolute-fit sensors (used ONLY in `q_fit_feats` for `fit_gate`, NOT in `x_phys`/`x_full` to avoid H1 magnitude shift!)
    raw_f6_expl = _safe_f64(df, "fwd6_explained", np.nan)
    raw_f6_lce = raw_by_eng["fwd6_lce"]
    raw_e2e10 = raw_by_eng["e2e_v10"]
    raw_e2e2 = raw_by_eng["e2e_v2"]

    phys_cols.extend([fh_logp_rel, fh_prob, fh_rank_inv])
    phys_names.extend(["fh_logp_rel", "fh_prob", "fh_rank_inv"])

    # -----------------------------------------------------------------------
    # 2. Spectrum-Conditioned Aux (`B [SE3 + C1v4] + s1u_v5 + F [route]`)
    # -----------------------------------------------------------------------
    ana_lib_max = np.clip(_safe_f64(df, "ana_lib_max", 0.0), 0.0, 1.0)
    ana_lib_cw = np.clip(_safe_f64(df, "ana_lib_cos_tan", 0.0), 0.0, 1.0)
    ana_uni_max = np.clip(_safe_f64(df, "ana_uni_max", 0.0), 0.0, 1.0)

    # Atomic verified C1BagGraphMatcher v4/v5 + physics-consistency interaction
    c1_prob_raw = np.clip(_safe_f64(df, "c1_prob", 0.0), 0.0, 1.0)
    c1_nm = _safe_f64(df, "c1_max_n_matched", 0.0)
    if "c1_verified" in df.columns:
        c1_ver = _safe_bool(df, "c1_verified", False) & (c1_nm >= float(c1_min_peaks)) & is_db
    else:
        c1_ver = (c1_nm >= float(c1_min_peaks)) & is_db
    c1_active = c1_ver & (c1_prob_raw >= float(c1_gate_thr))
    c1_prob_gated = np.where(c1_active, c1_prob_raw, 0.0)
    p_clip = np.clip(c1_prob_raw, 1e-4, 1.0 - 1e-4)
    thr_logit = math.log(max(c1_gate_thr, 1e-4) / max(1.0 - c1_gate_thr, 1e-4))
    c1_log_odds = np.where(c1_active, np.log(p_clip / (1.0 - p_clip)) - thr_logit, 0.0)
    c1_verified_hi = c1_ver & (c1_prob_raw >= float(c1_hi_thr))
    c1_verified_t2 = c1_ver & (c1_prob_raw >= float(c1_gate_thr)) & (~c1_verified_hi)
    c1_high_conf = np.where(c1_verified_hi, c1_log_odds, 0.0)
    c1_has_2p = c1_ver.astype(np.float64)
    c1_marg_logit_arr = _safe_f64(df, "c1_marg_logit", np.nan)
    c1_max_pair_logit_arr = _safe_f64(df, "c1_max_pair_logit", np.nan)
    c1_match_frac_arr = np.clip(_safe_f64(df, "c1_match_frac", 0.0), 0.0, 1.0)
    c1_compat_pol_arr = np.clip(_safe_f64(df, "c1_compat_pol_match_frac", 0.0), 0.0, 1.0)
    c1_compat_add_arr = np.clip(_safe_f64(df, "c1_compat_add_match_frac", 0.0), 0.0, 1.0)
    c1_compat_ce_arr = np.clip(_safe_f64(df, "c1_compat_ce_match_frac", 0.0), 0.0, 1.0)
    n_scans_arr = np.clip(_safe_f64(df, "n_scans", 1.0), 1.0, 100.0)
    # Top-K IsoDiff-v3 finalist sidecar arrays (strictly excluded from 96-row base LGBM x_phys/x_full/x_nondb_sa!).
    # Only rows with finite `isodiff_v3_gate > 0` and finite `isodiff_v3_delta` are treated as scored.
    iso_gate_raw = _safe_f64(df, "isodiff_v3_gate", 0.0)
    iso_delta_raw = _safe_f64(df, "isodiff_v3_delta", np.nan)
    iso_score_raw = _safe_f64(df, "isodiff_v3_score", np.nan)
    iso_scored_mask = np.isfinite(iso_gate_raw) & (iso_gate_raw > 0.0) & np.isfinite(iso_delta_raw)
    isodiff_gate_arr = np.where(iso_scored_mask, np.clip(iso_gate_raw, 0.0, 1.0), 0.0)
    isodiff_delta_arr = np.where(iso_scored_mask, iso_delta_raw, np.nan)
    isodiff_score_arr = np.where(iso_scored_mask & np.isfinite(iso_score_raw), iso_score_raw, np.nan)

    ana_phys_syn = np.clip(ana_lib_max - 0.40, 0.0, 0.60) * np.clip(phys_consensus, -2.0, 4.0)

    raw_s1u = _safe_f64(df, "s1u_v5", np.nan)
    abs_s1u = np.where(np.isfinite(raw_s1u), np.clip((raw_s1u - 14.0) / 3.0, -4.0, 4.0), 0.0)
    s1u_rel = _compute_rel_transforms(raw_s1u, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_all, sd_floor=0.50)

    # Add shift-invariant s1u_v5 relative transforms (NO raw magnitude, NO missingness mask) into x_phys
    # so pure-spectrum u_phys_v2 captures inverse-model physics (lifts H1 & NP500 while staying SwapGuard-clean!)
    for tk in ("z", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
        phys_cols.append(s1u_rel[tk])
        phys_names.append(f"s1u_v5__{tk}")

    spec_aux_cols: list[np.ndarray] = [
        ana_lib_max,
        ana_lib_cw,
        ana_uni_max,
        ana_phys_syn,
        abs_s1u,
    ]
    spec_aux_names: list[str] = [
        "ana_lib_max",
        "ana_lib_cos_tan",
        "ana_uni_max",
        "ana_phys_syn",
        "s1u_v5_scaled",
    ]
    if c1_in_u_full:
        spec_aux_cols.extend([c1_prob_gated, c1_log_odds, c1_high_conf, c1_has_2p])
        spec_aux_names.extend(["c1_prob_gated", "c1_log_odds_gated", "c1_high_conf", "c1_has_2peaks"])
    rel_aux_pairs: list[tuple[str, np.ndarray]] = [
        ("ana_lib_max", ana_lib_max),
        ("ana_lib_cos_tan", ana_lib_cw),
        ("ana_uni_max", ana_uni_max),
    ]
    if c1_in_u_full:
        rel_aux_pairs.append(("c1_prob_gated", c1_prob_gated))
    for cname, arr in rel_aux_pairs:
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_db, sd_floor=0.05)
        for tk in ("z", "pct", "gap", "fgap"):
            spec_aux_cols.append(r[tk])
            spec_aux_names.append(f"{cname}__{tk}")
    # When exact-key-masked `sdelta_score` is present, expose a gated-C1-discounted interaction
    # strictly in `x_full` ONLY (NEVER in `x_phys`, NEVER in `x_nondb_sa`).
    full_only_cols: list[np.ndarray] = []
    full_only_names: list[str] = []
    if c1_in_u_full and "plug_sdelta_score__z" in phys_names:
        sd_z = phys_cols[phys_names.index("plug_sdelta_score__z")]
        full_only_cols.append(sd_z * (1.0 - c1_prob_gated))
        full_only_names.append("sdelta_x_no_c1")
    # Note: s1u_v5 relative transforms (z/pct/gap/fgap/fpct/fmean/fmax_gap) are already in phys_cols;
    # keep s1u_v5__m in spec_aux_cols ONLY (never in x_phys).
    spec_aux_cols.append(s1u_rel["m"])
    spec_aux_names.append("s1u_v5__m")

    n_routes_log = np.log1p(np.clip(_safe_f64(df, "n_routes", 0.0), 0.0, 100.0))
    f_guided = np.clip(_safe_f64(df, "guided_flag", 0.0), 0.0, 1.0)
    spec_aux_cols.extend(
        [
            is_db.astype(np.float64),
            is_stagea.astype(np.float64),
            is_wri_sa.astype(np.float64),
            is_edit_sa.astype(np.float64),
            is_p2_c3.astype(np.float64),
            is_gc.astype(np.float64),
            is_multi_route.astype(np.float64),
            n_routes_log,
            f_guided,
            abs_ppm_pen,
            formula_isomers_log,
            formula_share,
            n_formulas_log,
        ]
    )
    spec_aux_names.extend(
        [
            "f_is_db",
            "f_is_stagea",
            "f_is_wri_stagea",
            "f_is_edit_stagea",
            "f_is_pass2_c3",
            "f_is_gc_v3",
            "f_is_multi_route",
            "log_n_routes",
            "f_guided",
            "abs_ppm_pen",
            "formula_isomers_log",
            "formula_share",
            "n_formulas_log",
        ]
    )

    # -----------------------------------------------------------------------
    # 3. Clean Non-pc_sids, Non-in_library Prior & c2 (`A1 + C`)
    # -----------------------------------------------------------------------
    log_pc_lit = np.log1p(np.clip(_safe_f64(df, "pc_literature", 0.0), 0.0, 1e7))
    log_pc_syn = np.log1p(np.clip(_safe_f64(df, "pc_synonyms", 0.0), 0.0, 1e7))
    log_pc_pat = np.log1p(np.clip(_safe_f64(df, "pc_patents", 0.0), 0.0, 1e7))
    log_pc_ncids = np.log1p(np.clip(_safe_f64(df, "pc_n_cids", 0.0), 0.0, 1e7))
    log_coc_org = np.log1p(np.clip(_safe_f64(df, "coconut_organisms", 0.0), 0.0, 1e6))
    log_lot_org = np.log1p(np.clip(_safe_f64(df, "lotus_organisms", 0.0), 0.0, 1e6))
    f_in_coc = _safe_bool(df, "in_coconut", False).astype(np.float64)
    f_in_lot = _safe_bool(df, "in_lotus", False).astype(np.float64)
    f_in_np_db = np.maximum(f_in_coc, f_in_lot)
    n_curated_dbs = (
        _safe_bool(df, "in_hmdb", False).astype(np.float64)
        + _safe_bool(df, "in_chebi", False).astype(np.float64)
        + _safe_bool(df, "in_lipidmaps", False).astype(np.float64)
        + _safe_bool(df, "in_npatlas", False).astype(np.float64)
    )
    f_np_like = np.clip(_safe_f64(df, "np_likeness", 0.0), -5.0, 5.0)
    clean_prior_alg = (
        0.35 * log_pc_syn
        + 0.25 * log_pc_ncids
        + 0.20 * log_pc_lit
        + 0.15 * log_pc_pat
        + 0.80 * f_in_np_db
        + 0.30 * n_curated_dbs
        + 0.25 * log_coc_org
        + 0.25 * log_lot_org
    )

    formula_np = np.zeros(n, dtype=np.float64)
    formula_lit = np.zeros(n, dtype=np.float64)
    raw_pc_lit = np.clip(_safe_f64(df, "pc_literature", 0.0), 0.0, 1e7)
    for b, e in zip(qf_beg, qf_end, strict=True):
        idx = qf_order[b:e]
        db_sub = idx[anchor_db[idx]] if anchor_db[idx].any() else idx
        formula_np[idx] = math.log1p(float(f_in_np_db[db_sub].sum()))
        formula_lit[idx] = math.log1p(float(raw_pc_lit[db_sub].sum()))

    prior_cols: list[np.ndarray] = [
        log_pc_lit,
        log_pc_syn,
        log_pc_pat,
        log_pc_ncids,
        log_coc_org,
        log_lot_org,
        f_in_coc,
        f_in_lot,
        f_in_np_db,
        n_curated_dbs,
        f_np_like,
        clean_prior_alg,
        formula_np,
        formula_lit,
    ]
    prior_names: list[str] = [
        "log_pc_lit",
        "log_pc_syn",
        "log_pc_pat",
        "log_pc_n_cids",
        "log_coc_org",
        "log_lot_org",
        "f_in_coconut",
        "f_in_lotus",
        "f_in_np_db",
        "n_curated_dbs",
        "f_np_likeness",
        "clean_prior_alg",
        "formula_np",
        "formula_lit",
    ]
    for cname, arr in (
        ("clean_prior_alg", clean_prior_alg),
        ("log_pc_syn", log_pc_syn),
        ("log_pc_n_cids", log_pc_ncids),
        ("log_pc_lit", log_pc_lit),
    ):
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_db, sd_floor=0.25)
        _add_raw_gaps(cname, arr)
        for tk in ("z", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
            prior_cols.append(r[tk])
            prior_names.append(f"{cname}__{tk}")

    _add_raw_gaps("s1u_v5", raw_s1u)
    c2_q_raw = _safe_f64(df, "q", np.nan)
    c2_pri_raw = _safe_f64(df, "prior", np.nan)
    c2_pmi_raw = _safe_f64(df, "pmi", np.nan)
    _miss_pmi = (~np.isfinite(c2_pmi_raw)) & np.isfinite(c2_q_raw) & np.isfinite(c2_pri_raw)
    if _miss_pmi.any():
        c2_pmi_raw = np.where(_miss_pmi, c2_q_raw - c2_pri_raw, c2_pmi_raw)
    c2_cols: list[np.ndarray] = []
    c2_names: list[str] = []
    for cname, arr, scale in (
        ("c2_q", c2_q_raw, 15.0),
        ("c2_pmi", c2_pmi_raw, 10.0),
        ("c2_prior", c2_pri_raw, 15.0),
    ):
        scaled = np.where(np.isfinite(arr), np.clip(arr / scale, -5.0, 5.0), 0.0)
        c2_cols.append(scaled)
        c2_names.append(f"{cname}_scaled")
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_db, sd_floor=0.50)
        _add_raw_gaps(cname, arr)
        for tk in ("z", "m", "pct", "gap", "fgap", "fpct", "fmean"):
            c2_cols.append(r[tk])
            c2_names.append(f"{cname}__{tk}")

    # Stage-A Non-DB anchored relative transforms (for dedicated Stage-A Non-DB ranker)
    nd_rel_cols: list[np.ndarray] = []
    nd_rel_names: list[str] = []
    for cname, arr, sdf in (
        ("nd_fwd6_lce", raw_f6_lce, 0.25),
        ("nd_fwd6_expl", raw_f6_expl, 0.05),
        ("nd_e2e10", raw_e2e10, 0.25),
        ("nd_e2e2", raw_e2e2, 0.25),
        ("nd_s1u", raw_s1u, 0.50),
        ("nd_c2_q", c2_q_raw, 0.50),
        ("nd_c2_pmi", c2_pmi_raw, 0.50),
        ("nd_c2_prior", c2_pri_raw, 0.50),
        ("nd_ana_lib", ana_lib_max, 0.05),
    ):
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_nd_sa, sd_floor=sdf)
        for tk in ("z", "pct", "gap", "fgap"):
            nd_rel_cols.append(r[tk])
            nd_rel_names.append(f"{cname}__{tk}")

    # -----------------------------------------------------------------------
    # 4. Assemble Matrices & Enforce Zero-Leak Guards
    # -----------------------------------------------------------------------
    # Expose prior-free raw-unit gaps vs DB (physics engines + s1u_v5 + c2, ZERO A1 priors!)
    # to `x_nondb_sa` so `u_nondb_sa` sees exact raw-unit head-to-head margins on both SA_edit and SA_wri.
    _prior_rg_prefixes = ("clean_prior_alg__", "log_pc_")
    rg_nondb_idx = [i for i, nm in enumerate(raw_gap_names) if not nm.startswith(_prior_rg_prefixes)]
    rg_nondb_names = [raw_gap_names[i] for i in rg_nondb_idx]
    full_names = phys_names + phys_aux_names + spec_aux_names + prior_names + c2_names + raw_gap_names + full_only_names
    nondb_names = phys_names + phys_aux_names + spec_aux_names + c2_names + nd_rel_names + rg_nondb_names
    assert_clean_feature_names(phys_names, slim_engines=slim_engines, context="clean_slim_x_phys")
    assert_clean_feature_names(full_names, slim_engines=slim_engines, context="clean_slim_x_full")
    assert_clean_feature_names(nondb_names, slim_engines=slim_engines, context="clean_slim_x_nondb")

    if n > 0:
        x_phys = np.column_stack(phys_cols).astype(np.float32)
        x_paux = np.column_stack(phys_aux_cols).astype(np.float32)
        x_saux = np.column_stack(spec_aux_cols).astype(np.float32)
        x_pri = np.column_stack(prior_cols).astype(np.float32)
        x_c2 = np.column_stack(c2_cols).astype(np.float32)
        x_rg = np.column_stack(raw_gap_cols).astype(np.float32)
        x_nd_rel = np.column_stack(nd_rel_cols).astype(np.float32)
        full_parts = [x_phys, x_paux, x_saux, x_pri, x_c2, x_rg]
        if full_only_cols:
            full_parts.append(np.column_stack(full_only_cols).astype(np.float32))
        x_full = np.concatenate(full_parts, axis=1)
        x_rg_nd = x_rg[:, rg_nondb_idx] if rg_nondb_idx else np.zeros((n, 0), dtype=np.float32)
        x_nondb_sa = np.concatenate([x_phys, x_paux, x_saux, x_c2, x_nd_rel, x_rg_nd], axis=1)
        for mat in (x_phys, x_full, x_nondb_sa):
            np.nan_to_num(mat, copy=False, nan=0.0, posinf=6.0, neginf=-6.0)
    else:
        x_phys = np.zeros((0, len(phys_names)), dtype=np.float32)
        x_full = np.zeros((0, len(full_names)), dtype=np.float32)
        x_nondb_sa = np.zeros((0, len(nondb_names)), dtype=np.float32)

    # -----------------------------------------------------------------------
    # 5. Query-Level Absolute Spectral-Fit Sensors + Candidate-Level Fit Sensor Map
    #    (automatically wires `--extra-physics-dir` columns into `fit_gate`!)
    # -----------------------------------------------------------------------
    raw_f6_expl_fit = raw_fit_by_eng.get("fwd6_expl", raw_f6_expl)
    raw_f6_lce_fit = raw_fit_by_eng.get("fwd6_lce", raw_f6_lce)
    raw_e2e10_fit = raw_fit_by_eng.get("e2e_v10", raw_e2e10)
    raw_e2e2_fit = raw_fit_by_eng.get("e2e_v2", raw_e2e2)
    fit_sensor_raws: dict[str, np.ndarray] = {
        "s1u_v5": raw_s1u,
        "fwd6_expl": raw_f6_expl_fit,
        "e2e_v10": raw_e2e10_fit,
        "e2e_v2": raw_e2e2_fit,
    }
    base_eng_names = {"fwd6_lce", "fwd6_expl", "e2e_v10", "e2e_v2", "su30_norag", "su30_fwd"}
    for eng_name, _, _, _, _ in engines:
        if eng_name not in raw_fit_by_eng:
            continue
        if (eng_name not in base_eng_names) or (
            eng_name in ("su30_norag", "su30_fwd") and np.isfinite(raw_fit_by_eng[eng_name]).any()
        ):
            fit_sensor_raws[eng_name] = raw_fit_by_eng[eng_name]

    abs_f6_expl_fit = np.where(np.isfinite(raw_f6_expl_fit), np.clip(raw_f6_expl_fit, 0.0, 1.0), 0.0)
    abs_f6_lce_fit = np.where(np.isfinite(raw_f6_lce_fit), np.clip(np.arcsinh(raw_f6_lce_fit / 5.0), -4.0, 4.0), 0.0)
    abs_e2e10_fit = np.where(np.isfinite(raw_e2e10_fit), np.clip(np.arcsinh(raw_e2e10_fit / 4.0), -4.0, 4.0), 0.0)
    abs_e2e2_fit = np.where(np.isfinite(raw_e2e2_fit), np.clip(np.arcsinh(raw_e2e2_fit / 4.0), -4.0, 4.0), 0.0)
    abs_vals = (
        np.column_stack([abs_f6_expl_fit, abs_f6_lce_fit, abs_e2e10_fit, abs_e2e2_fit, abs_s1u])
        if n > 0
        else np.zeros((0, 5))
    )
    abs_msks = (
        np.column_stack(
            [
                np.isfinite(raw_f6_expl_fit),
                np.isfinite(raw_f6_lce_fit),
                np.isfinite(raw_e2e10_fit),
                np.isfinite(raw_e2e2_fit),
                np.isfinite(raw_s1u),
            ]
        ).astype(np.float64)
        if n > 0
        else np.zeros((0, 5))
    )
    nq = len(q_beg)
    q_fit_feats = np.zeros((nq, 15), dtype=np.float64)
    for qi, (b, e) in enumerate(zip(q_beg, q_end, strict=True)):
        idx = q_order[b:e]
        db_m = anchor_db[idx]
        use = idx[db_m] if db_m.any() else idx[anchor_all[idx]]
        av = abs_vals[use]
        am = abs_msks[use] > 0.5
        for si in range(5):
            m_s = am[:, si]
            if m_s.any():
                vals_s = av[m_s, si]
                q_fit_feats[qi, si] = float(np.max(vals_s))
                q_fit_feats[qi, 5 + si] = float(np.mean(vals_s))
                q_fit_feats[qi, 10 + si] = 1.0

    # Pass-2 clean route consensus bonus (when multiple independent writers propose same key)
    in_3way = _safe_bool(df, "in_3way", False).astype(np.float64)
    in_gc_v3 = _safe_bool(df, "in_gc_v3", False).astype(np.float64)
    in_gc_v2 = _safe_bool(df, "in_gc_v2", False).astype(np.float64)
    p2_route_bonus = 1.00 * (in_3way * np.maximum(in_gc_v3, in_gc_v2)) + 0.15 * is_multi_route.astype(np.float64)

    return CleanSlimFeatures(
        qids=qids,
        unique_qids=uq,
        q_order=q_order,
        q_beg=q_beg,
        q_end=q_end,
        x_phys=x_phys,
        x_full=x_full,
        x_nondb_sa=x_nondb_sa,
        q_fit_feats=q_fit_feats,
        is_db=is_db,
        is_stagea=is_stagea,
        is_wri_sa=is_wri_sa,
        is_edit_sa=is_edit_sa,
        is_pass2=is_pass2,
        is_gc=is_gc,
        has_core_phys=has_core_phys,
        c1_verified_hi=c1_verified_hi,
        c1_verified_t2=c1_verified_t2,
        c1_prob_raw=c1_prob_raw,
        phys_consensus=phys_consensus,
        raw_fwd6_lce=raw_f6_lce,
        raw_fwd6_expl=raw_f6_expl,
        raw_e2e10=raw_e2e10,
        raw_e2e2=raw_e2e2,
        raw_s1u=raw_s1u,
        raw_c2_q=c2_q_raw,
        raw_c2_pmi=c2_pmi_raw,
        raw_ana_lib=ana_lib_max,
        fit_sensor_raws=fit_sensor_raws,
        fh_logp_rel=fh_logp_rel,
        clean_prior_alg=clean_prior_alg,
        p2_route_bonus=p2_route_bonus,
        metric_keys=mkeys,
        smiles=smis,
        phys_feat_names=tuple(phys_names),
        full_feat_names=tuple(full_names),
        nondb_feat_names=tuple(nondb_names),
        fit_feat_names=FIT_GATE_FEATURE_NAMES,
        extra_physics_cols=tuple(extra_physics_cols),
        c1_n_matched=c1_nm,
        c1_marg_logit=c1_marg_logit_arr,
        c1_max_pair_logit=c1_max_pair_logit_arr,
        c1_match_frac=c1_match_frac_arr,
        c1_compat_pol=c1_compat_pol_arr,
        c1_compat_add=c1_compat_add_arr,
        c1_compat_ce=c1_compat_ce_arr,
        n_scans=n_scans_arr,
        isodiff_delta=isodiff_delta_arr,
        isodiff_gate=isodiff_gate_arr,
        isodiff_score=isodiff_score_arr,
    )


# ---------------------------------------------------------------------------
# Query-Level Feature Builders for Stage-A Arbiter & DB-Only Absence Gate
# ---------------------------------------------------------------------------

DB_ABSENT_FEATURE_NAMES: tuple[str, ...] = (
    "db_u_full_margin",
    "db_u_full_ent",
    "db_u_phys_margin",
    "db_max_fwd6_expl",
    "db_max_ana_lib",
    "db_max_c1_prob",
    "db_has_c1_hi",
    "log_n_db",
)

SA_ARBITER_FEATURE_NAMES: tuple[str, ...] = (
    "joint_h1_minus_m1",
    "jdiff_edit",
    "jdiff_wri",
    "delta_u_phys",
    "delta_u_phys_ndtop",
    "delta_u_phys_top2",
    "db_u_phys_margin",
    "db_u_phys_ent",
    "nd_u_nd_margin",
    "db_has_c1_hi",
    "nd_max_e2e10_diff",
    "nd_max_e2e2_diff",
    "nd_max_fwd6_lce_diff",
    "nd_max_fwd6_expl_diff",
    "nd_max_extra_phys_diff",
)


def _safe_max(arr: np.ndarray, default: float = -4.0) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.max(fin)) if len(fin) > 0 else float(default)


def _eng_head_to_head_diff(
    arr: np.ndarray,
    db_idx: np.ndarray,
    nd_idx: np.ndarray,
    *,
    scale: float = 1.0,
    use_arcsinh: bool = False,
) -> float:
    """Scale-normalized pure-physics head-to-head margin `max_nd(arr) - max_db(arr)`."""
    dm = _safe_max(arr[db_idx], np.nan)
    nm = _safe_max(arr[nd_idx], np.nan)
    if not (np.isfinite(dm) and np.isfinite(nm)):
        return 0.0
    if use_arcsinh:
        return float(np.clip(np.arcsinh(nm / scale) - np.arcsinh(dm / scale), -4.0, 4.0))
    return float(np.clip((nm - dm) / scale, -4.0, 4.0))


def _sa_nd_top_key_phys_margin(
    feats: CleanSlimFeatures,
    db_idx: np.ndarray,
    nd_idx: np.ndarray,
    u_phys: np.ndarray,
    u_nondb_sa: np.ndarray,
    *,
    require_s1u: bool = True,
) -> tuple[bool, float]:
    """Row-order & duplicate-row invariant `(nd_top_has_core_phys, dp_top)` from the SINGLE winning `SA_nd` row.

    Selects the single winning `SA_nd` row via the exact final issuance tie-break
    `(-u_nondb_sa, metric_key, -is_phys_elig, -u_phys, smiles)` and evaluates `is_phys_elig`
    (`has_core_phys & isfinite(raw_s1u)` when `require_s1u=True`, else `has_core_phys`)
    strictly on that winning row (NEVER mixing `u_nondb_sa`, `u_phys`, and `has_core_phys` across
    different tautomer/duplicate rows of the same `metric_key`).
    """
    if len(nd_idx) == 0 or len(db_idx) == 0:
        return False, -4.0
    db_up_max = float(np.max(u_phys[db_idx]))
    best_ri = -1
    best_key: tuple[float, str, int, float, str] | None = None
    for r in nd_idx:
        ri = int(r)
        is_phys_elig = bool(feats.has_core_phys[ri]) and (
            bool(np.isfinite(feats.raw_s1u[ri])) if require_s1u else True
        )
        rk = (
            -float(u_nondb_sa[ri]),
            feats.metric_keys[ri],
            -int(is_phys_elig),
            -float(u_phys[ri]),
            feats.smiles[ri],
        )
        if best_key is None or rk < best_key:
            best_key = rk
            best_ri = ri
    top_hcp = bool(feats.has_core_phys[best_ri]) and (
        bool(np.isfinite(feats.raw_s1u[best_ri])) if require_s1u else True
    )
    top_pv = float(u_phys[best_ri])
    return top_hcp, float(np.clip(top_pv - db_up_max, -5.0, 5.0))


def _cap_nd_challengers_by_key(
    lp_nd: np.ndarray,
    nd_keys: Sequence[str],
    db_tail_floor: float,
    k_cap: int,
) -> np.ndarray:
    """Keep the top-`k_cap` unique canonical `SA_nd` keys at their scores and push the rest below `db_tail_floor`."""
    if k_cap <= 0 or len(lp_nd) <= k_cap:
        return lp_nd
    ukeys, uvals = _dedup_by_key_max(lp_nd, nd_keys)
    if len(ukeys) <= k_cap:
        return lp_nd
    top_keys = {
        ukeys[j]
        for j in sorted(range(len(ukeys)), key=lambda j: (-float(uvals[j]), ukeys[j]))[:k_cap]
    }
    keep_ch = np.array([mk in top_keys for mk in nd_keys], dtype=np.bool_)
    return np.where(keep_ch, lp_nd, np.minimum(lp_nd, db_tail_floor))


def _top1_margin_ent(scores: np.ndarray) -> tuple[float, float, float]:
    if len(scores) == 0:
        return -4.0, 0.0, 1.0
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 1:
        return float(s[0]), 3.0, 0.0
    part = np.sort(s)
    m1 = float(part[-1])
    m2 = float(part[-2])
    margin = float(np.clip(m1 - m2, 0.0, 8.0))
    ex = np.exp(np.clip(s - m1, -30.0, 0.0))
    p = ex / max(float(ex.sum()), 1e-12)
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    ent_norm = ent / max(math.log(float(len(s))), 1e-6)
    return m1, margin, float(np.clip(ent_norm, 0.0, 1.2))


def build_query_arbiter_features(
    feats: CleanSlimFeatures,
    u_phys: np.ndarray,
    u_full: np.ndarray,
    u_nondb_sa: np.ndarray,
    *,
    require_s1u: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-query `(x_db_absent, x_sa_arbiter)` matrices strictly aligned to `feats.unique_qids`.

    All `DB` and `SA_nd` distributions are aggregated by canonical `metric_key` (`max` per key)
    before computing margins, entropies, or top-1 physics differences so exact duplicates and
    row permutations have 0.0 ULP effect. `x_sa_arbiter` is strictly pure-physics + `jdiff`
    (ZERO catalogue priors, ZERO prior-contaminated `db_u_full_ent`, ZERO absolute `fit_gate`).
    """
    nq = len(feats.unique_qids)
    x_db_abs = np.zeros((nq, len(DB_ABSENT_FEATURE_NAMES)), dtype=np.float64)
    x_sa_arb = np.zeros((nq, len(SA_ARBITER_FEATURE_NAMES)), dtype=np.float64)
    extra_phys_arrs = [
        arr
        for nm, arr in feats.fit_sensor_raws.items()
        if nm not in ("s1u_v5", "fwd6_expl", "e2e_v10", "e2e_v2")
    ]

    for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
        idx = feats.q_order[b:e]
        db_idx = idx[feats.is_db[idx]]
        nd_idx = idx[(~feats.is_db[idx]) & feats.is_stagea[idx]]

        if len(db_idx) > 0:
            db_keys = [feats.metric_keys[int(r)] for r in db_idx]
            u_db_keys, uf_db_uniq = _dedup_by_key_max(u_full[db_idx], db_keys)
            _, up_db_uniq = _dedup_by_key_max(u_phys[db_idx], db_keys)
            _, und_db_uniq = _dedup_by_key_max(u_nondb_sa[db_idx], db_keys)
            _, db_marg, db_ent = _top1_margin_ent(uf_db_uniq)
            db_up1, db_pmarg, db_pent = _top1_margin_ent(up_db_uniq)
            db_up2 = db_up1 - db_pmarg
            db_j1 = float(np.max(und_db_uniq))
            db_f6e = _safe_max(feats.raw_fwd6_expl[db_idx], 0.0)
            db_ana = _safe_max(feats.raw_ana_lib[db_idx], 0.0)
            db_c1 = float(np.max(np.where(feats.c1_verified_hi[db_idx] | feats.c1_verified_t2[db_idx], feats.c1_prob_raw[db_idx], 0.0)))
            db_c1_hi = 1.0 if feats.c1_verified_hi[db_idx].any() else 0.0
            log_ndb = math.log1p(float(len(u_db_keys)))
        else:
            db_marg, db_ent = 0.0, 1.0
            db_up1, db_up2, db_pmarg, db_pent = -4.0, -4.0, 0.0, 1.0
            db_j1 = -4.0
            db_f6e, db_ana, db_c1, db_c1_hi = 0.0, 0.0, 0.0, 0.0
            log_ndb = 0.0

        x_db_abs[qi] = np.array(
            [
                db_marg,
                db_ent,
                db_pmarg,
                np.clip(db_f6e, 0.0, 1.0),
                np.clip(db_ana, 0.0, 1.0),
                np.clip(db_c1, 0.0, 1.0),
                db_c1_hi,
                log_ndb,
            ],
            dtype=np.float64,
        )

        if len(nd_idx) > 0:
            nd_keys = [feats.metric_keys[int(r)] for r in nd_idx]
            _, und_nd_uniq = _dedup_by_key_max(u_nondb_sa[nd_idx], nd_keys)
            _, up_nd_uniq = _dedup_by_key_max(u_phys[nd_idx], nd_keys)
            nd_m1, nd_marg, _ = _top1_margin_ent(und_nd_uniq)
            nd_up1, _, _ = _top1_margin_ent(up_nd_uniq)
            jd = float(np.clip(nd_m1 - db_j1, -8.0, 8.0))
            nd_top_hcp, dp_top = _sa_nd_top_key_phys_margin(
                feats, db_idx, nd_idx, u_phys, u_nondb_sa, require_s1u=require_s1u
            )
            hcp_f = 1.0 if nd_top_hcp else 0.0
            d_up_ndtop = dp_top if nd_top_hcp else 0.0

            d_e10 = _eng_head_to_head_diff(feats.raw_e2e10, db_idx, nd_idx, scale=4.0, use_arcsinh=True) if len(db_idx) > 0 else 0.0
            d_e2 = _eng_head_to_head_diff(feats.raw_e2e2, db_idx, nd_idx, scale=4.0, use_arcsinh=True) if len(db_idx) > 0 else 0.0
            d_f6 = _eng_head_to_head_diff(feats.raw_fwd6_lce, db_idx, nd_idx, scale=5.0, use_arcsinh=True) if len(db_idx) > 0 else 0.0
            d_f6e = _eng_head_to_head_diff(feats.raw_fwd6_expl, db_idx, nd_idx, scale=0.25, use_arcsinh=False) if len(db_idx) > 0 else 0.0
            d_ex = (
                float(np.mean([_eng_head_to_head_diff(a, db_idx, nd_idx, scale=1.0, use_arcsinh=False) for a in extra_phys_arrs]))
                if (extra_phys_arrs and len(db_idx) > 0)
                else 0.0
            )
            x_sa_arb[qi] = np.array(
                [
                    jd,
                    jd * hcp_f,
                    jd * (1.0 - hcp_f),
                    float(np.clip(nd_up1 - db_up1, -5.0, 5.0)),
                    d_up_ndtop,
                    float(np.clip(nd_up1 - db_up2, -5.0, 5.0)),
                    db_pmarg,
                    db_pent,
                    nd_marg,
                    db_c1_hi,
                    d_e10,
                    d_e2,
                    d_f6,
                    d_f6e,
                    d_ex,
                ],
                dtype=np.float64,
            )
        else:
            x_sa_arb[qi] = np.array(
                [-6.0, 0.0, -6.0, -4.0, 0.0, -4.0, db_pmarg, db_pent, 0.0, db_c1_hi, -2.0, -2.0, -2.0, -2.0, -2.0],
                dtype=np.float64,
            )

    return x_db_abs, x_sa_arb


# ---------------------------------------------------------------------------
# Configuration & Fold Bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CleanSlimIssuerConfig:
    slim_engines: bool = True
    extra_physics_cols: tuple[str, ...] = ()
    substitute_fwd6v2: bool = False
    e2e_eq_mode: str = "none"
    c1_in_u_full: bool = True
    # Flat-top deadband for fit_gate (v2.1 W1-OOF shifted-spectrum control calibration)
    fg_lo: float = 0.15
    fg_hi: float = 0.40
    fg_q_lo: float = 0.022
    fg_q_hi: float = 0.070
    fg_ctrl_q_lo: float = 0.90
    fg_ctrl_q_hi: float = 0.99
    fg_ctrl_shift: float = 1.35
    fg_ctrl_min_width: float = 0.25
    # Atomic physics-verified C1BagGraphMatcher v4/v5
    c1_hi_thr: float = 0.85
    c1_t2_thr: float = 0.65
    c1_min_peaks: int = 2
    c1_t2_boost: float = 0.35
    c1_hi_phys_veto_gap: float = 1.25
    c1_veto_revert_gap: float = 2.25
    c1_phys_confirm_thr: float = 0.65
    c1_phys_confirm_gap: float = 0.30
    # Stage-A DB vs Non-DB open-support calibration (v2.3 Pure-Physics Arbiter, nested inner fold)
    sa_temp_db: float = 0.70
    sa_temp_nd: float = 0.75
    sa_logit_shift: float = -0.80
    sa_r1_pi_floor: float = 0.35
    sa_r1_jdiff_thr: float = 1.45
    sa_r1_dp_floor: float = -0.15
    sa_r1_wri_jdiff_floor: float = 1.20
    sa_phys_elig_require_s1u: bool = True
    sa_r1_jdiff_boost: float = 0.35
    sa_r2_protect_jdiff: float = 0.85
    sa_low_ch_cap: int = 4
    # Pass-2 open-support calibration (hard p2_eligible mask + Rank-1 protection)
    p2_open_thr: float = 0.22
    p2_phys_margin_thr: float = -0.25
    p2_temp: float = 0.50
    p2_r1_open_thr: float = 0.35
    p2_r1_margin_thr: float = -0.15
    p2_max_pi: float = 0.95
    p2_min_pi: float = 0.22

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CleanSlimIssuerConfig:
        raw = dict(d)
        if "extra_physics_cols" in raw and isinstance(raw["extra_physics_cols"], list):
            raw["extra_physics_cols"] = tuple(str(c) for c in raw["extra_physics_cols"])
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CleanSlimFoldModel:
    """Single fold of the Two-Head Clean Slim-Stack Open-Support Issuer."""

    fold: int
    u_phys_booster: lgb.Booster
    u_full_booster: lgb.Booster
    u_nondb_sa_booster: lgb.Booster
    fit_gate_model: Any  # lgb.Booster or RegularizedLogisticModel with predict_proba / predict
    db_absent_model: Any
    sa_arbiter_model: Any
    sa_logit_shift: float
    sa_temp_db: float
    sa_temp_nd: float
    phys_feat_names: tuple[str, ...]
    full_feat_names: tuple[str, ...]
    nondb_feat_names: tuple[str, ...]


# ---------------------------------------------------------------------------
# Training Helpers (100% CPU, Strict Family-Grouped OOF + Nested `(f+1)%5`)
# ---------------------------------------------------------------------------


def _build_lgb_rank_dataset(
    x: np.ndarray,
    y: np.ndarray,
    qids: np.ndarray,
    weights: np.ndarray,
    feature_names: Sequence[str],
) -> lgb.Dataset:
    ord_i = np.argsort(qids, kind="mergesort")
    xo = x[ord_i]
    yo = y[ord_i]
    qo = qids[ord_i]
    wo = weights[ord_i]
    _, idx, cnts = np.unique(qo, return_index=True, return_counts=True)
    keep = np.zeros(len(yo), dtype=np.bool_)
    g_sizes: list[int] = []
    g_weights: list[float] = []
    for st, cnt in zip(idx, cnts, strict=True):
        if yo[st : st + cnt].sum() > 0:
            keep[st : st + cnt] = True
            g_sizes.append(int(cnt))
            g_weights.append(float(wo[st]))
    return lgb.Dataset(
        xo[keep],
        label=yo[keep],
        group=g_sizes,
        weight=np.repeat(g_weights, g_sizes),
        feature_name=list(feature_names),
        free_raw_data=True,
    )


def _train_lgb_lambdarank(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    q_tr: np.ndarray,
    w_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    q_va: np.ndarray,
    w_va: np.ndarray,
    feature_names: Sequence[str],
    *,
    num_leaves: int,
    min_child_samples: int,
    colsample_bytree: float,
    num_boost_round: int,
    min_boost_round: int = 120,
    learning_rate: float = 0.05,
    reg_alpha: float = 1.0,
    reg_lambda: float = 5.0,
    workers: int,
    seed: int,
) -> tuple[lgb.Booster, int]:
    """Train LambdaRank with smooth NDCG@25 nested inner-fold early stopping."""
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [25],
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": colsample_bytree,
        "reg_alpha": reg_alpha,
        "reg_lambda": reg_lambda,
        "n_jobs": workers,
        "verbose": -1,
        "seed": seed,
    }
    ds_tr = _build_lgb_rank_dataset(x_tr, y_tr, q_tr, w_tr, feature_names)
    ds_va = _build_lgb_rank_dataset(x_va, y_va, q_va, w_va, feature_names)
    bst = lgb.train(
        params,
        ds_tr,
        num_boost_round=num_boost_round,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(stopping_rounds=55, verbose=False)],
    )
    best_iter = int(max(bst.best_iteration or num_boost_round, min_boost_round))
    return bst, best_iter


def _add_max_sensor_col(q_fit: np.ndarray) -> np.ndarray:
    """Zero `qmean_5` (cols 5..9) so `fit_gate` reads strictly slate-size-invariant `qmax_5 + has_5`."""
    out = q_fit.copy()
    out[:, 5:10] = 0.0
    return out


def _train_fit_gate_on_w1(
    q_fit_tr: np.ndarray,
    *,
    workers: int = 4,
    seed: int = 20261205,
) -> RegularizedLogisticModel:
    """Train slate-size-invariant joint 5-sensor `fit_gate` strictly on W1 + coherent-swap negatives."""
    _ = workers
    rng = np.random.default_rng(seed)
    n_pos = len(q_fit_tr)
    n_neg = n_pos * 3
    pos = _add_max_sensor_col(q_fit_tr)
    neg_raw = np.zeros((n_neg, 15), dtype=np.float64)
    src = q_fit_tr[rng.integers(0, n_pos, size=n_neg)]
    u = rng.random(n_neg)

    u_b = u**1.3
    neg_raw[:, 0] = np.clip(src[:, 0] * (0.04 + 0.38 * (1.0 - u_b)), 0.0, 0.42)  # fwd6_expl
    neg_raw[:, 1] = -1.10 - 2.3 * u_b  # fwd6_lce
    neg_raw[:, 2] = -0.70 - 2.3 * u_b  # e2e_v10
    neg_raw[:, 3] = -0.95 - 2.3 * u_b  # e2e_v2
    neg_raw[:, 4] = -0.65 - 2.3 * u_b  # s1u_v5
    neg_raw[:, 10:15] = src[:, 10:15]
    drop_e2e2 = rng.random(n_neg) < 0.70
    neg_raw[drop_e2e2, 3] = 0.0
    neg_raw[drop_e2e2, 13] = 0.0
    neg = _add_max_sensor_col(neg_raw)

    x_all = np.vstack([pos, neg])
    y_all = np.concatenate([np.ones(n_pos, dtype=np.float64), np.zeros(n_neg, dtype=np.float64)])
    w_all = np.concatenate([np.ones(n_pos, dtype=np.float64), np.full(n_neg, 1.3, dtype=np.float64)])
    mdl = fit_regularized_logistic(x_all, y_all, FIT_GATE_FEATURE_NAMES, sample_weight=w_all, l2=0.02)
    mdl.coef[5:10] = 0.0
    return mdl


def _compute_sg_phys_anchors(
    feats: CleanSlimFeatures,
    extra_physics_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute SwapGuard-clean pure-spectrum anchor `(sg_phys_cons, sg_phys_c1_safe, has_anchor)`."""
    n = len(feats.qids)
    pnames = list(feats.phys_feat_names)
    i_e10 = pnames.index("e2e_v10__z") if "e2e_v10__z" in pnames else -1
    i_f6 = pnames.index("fwd6_lce__z") if "fwd6_lce__z" in pnames else -1
    i_e2 = pnames.index("e2e_v2__z") if "e2e_v2__z" in pnames else -1
    i_s1u = pnames.index("s1u_v5__z") if "s1u_v5__z" in pnames else -1
    if n > 0 and i_e10 >= 0 and i_f6 >= 0 and i_e2 >= 0 and i_s1u >= 0:
        sg_phys_base = (
            0.385 * feats.x_phys[:, i_e10].astype(np.float64)
            + 0.210 * feats.x_phys[:, i_f6].astype(np.float64)
            + 0.300 * feats.x_phys[:, i_s1u].astype(np.float64)
            + 0.105 * feats.x_phys[:, i_e2].astype(np.float64)
        )
        trained_extra_z = {
            f"{col}__z" if col in {p[1] for p in PLUGIN_SPECMASTER_PHYSICS} else f"plug_{col}__z"
            for col in extra_physics_cols
        }
        extra_z_cols = [
            feats.x_phys[:, i].astype(np.float64)
            for i, nm in enumerate(pnames)
            if nm in trained_extra_z
        ]
        # Exact-key-safe physics consensus (excludes leave-exact-key-out analog `sdelta_score`
        # so C1 exact matches are never falsely vetoed by `c1_hi_phys_veto_gap`).
        extra_z_c1_safe = [
            feats.x_phys[:, i].astype(np.float64)
            for i, nm in enumerate(pnames)
            if nm in trained_extra_z and nm != "plug_sdelta_score__z"
        ]
        sg_phys_cons = 0.75 * sg_phys_base + 0.25 * np.mean(extra_z_cols, axis=0) if extra_z_cols else sg_phys_base
        sg_phys_c1_safe = (
            0.75 * sg_phys_base + 0.25 * np.mean(extra_z_c1_safe, axis=0) if extra_z_c1_safe else sg_phys_base
        )
        return sg_phys_cons, sg_phys_c1_safe, True
    if n > 0 and i_e10 >= 0 and i_f6 >= 0 and i_e2 >= 0:
        sg_phys_cons = (
            0.60 * feats.x_phys[:, i_e10].astype(np.float64)
            + 0.30 * feats.x_phys[:, i_f6].astype(np.float64)
            + 0.10 * feats.x_phys[:, i_e2].astype(np.float64)
        )
        return sg_phys_cons, sg_phys_cons, True
    return feats.phys_consensus, feats.phys_consensus, False


def _calibrate_sa_interleave_inner(
    feats: CleanSlimFeatures,
    inner_q_mask: np.ndarray,
    u_phys_inner: np.ndarray,
    u_db_inner: np.ndarray,
    u_nd_inner: np.ndarray,
    sa_logits_inner: np.ndarray,
    q_to_truth: Mapping[int, str],
    q_to_cls: Mapping[int, str],
    q_to_pool: Mapping[int, str],
    cfg: CleanSlimIssuerConfig,
) -> tuple[float, float, float]:
    """Low-DOF nested inner-fold calibration of `(sa_logit_shift, sa_temp_db, sa_temp_nd)`.

    Evaluates the exact v2.3 pure-physics-gated smooth Bayes interleaving rule strictly on
    the nested W1 inner fold (`(val_fold + 1) % 5`), maximizing weighted MRR@25 (protecting
    `W1_EnvNP_DB` & `C1/C2` against non-DB Rank-1 theft while capturing `W1 C3`).
    """
    inner_qis = np.flatnonzero(inner_q_mask)
    if len(inner_qis) == 0:
        return -0.90, 0.70, 0.75

    q_records: list[tuple[np.ndarray, np.ndarray, list[str], list[str], str, float, float, float, bool, float, bool]] = []
    for qi in inner_qis:
        qid = int(feats.unique_qids[qi])
        tk = q_to_truth.get(qid, "")
        if not tk:
            continue
        b, e = int(feats.q_beg[qi]), int(feats.q_end[qi])
        idx = feats.q_order[b:e]
        db_idx = idx[feats.is_db[idx]]
        nd_idx = idx[(~feats.is_db[idx]) & feats.is_stagea[idx]]
        if len(db_idx) == 0 or len(nd_idx) == 0:
            continue
        cls = q_to_cls.get(qid, "C2")
        pool = q_to_pool.get(qid, "lib")
        # Emphasize EnvNP_DB & C1/C2 protection while scoring C3 accurately
        w_q = 3.0 if (pool == "np" and cls in ("C1", "C2")) else (1.8 if cls in ("C1", "C2") else 1.0)
        s_nd_q = u_nd_inner[nd_idx].astype(np.float64)
        jdiff_q = float(np.max(s_nd_q) - np.max(u_nd_inner[db_idx]))
        nd_top_hcp, dp_top = _sa_nd_top_key_phys_margin(
            feats, db_idx, nd_idx, u_phys_inner, u_nd_inner, require_s1u=cfg.sa_phys_elig_require_s1u
        )
        has_c1_hi = bool(feats.c1_verified_hi[db_idx].any())
        q_records.append(
            (
                u_db_inner[db_idx].astype(np.float64),
                s_nd_q,
                [feats.metric_keys[int(r)] for r in db_idx],
                [feats.metric_keys[int(r)] for r in nd_idx],
                tk,
                float(sa_logits_inner[qi]),
                w_q,
                jdiff_q,
                nd_top_hcp,
                dp_top,
                has_c1_hi,
            )
        )

    if not q_records:
        return -0.90, 0.70, 0.75

    best_obj = -1e9
    best_params = (-0.90, 0.70, 0.75)

    for shift in (-1.30, -1.10, -0.90, -0.75, -0.60):
        for t_db in (0.60, 0.70, 0.80):
            for t_nd in (0.65, 0.75, 0.85):
                num = 0.0
                den = 0.0
                for s_db, s_nd, mk_db, mk_nd, tk, logit_q, w_q, jdiff_q, nd_top_hcp, dp_top, has_c1_hi in q_records:
                    pi = float(np.clip(_sigmoid(np.array([logit_q + shift]))[0], 1e-4, 0.995))
                    if has_c1_hi:
                        pi = min(pi, 0.01)
                    lp_db = math.log(1.0 - pi) + _dedup_log_softmax_1d(s_db, mk_db, t_db)
                    best_db_lp = float(np.max(lp_db))
                    lp_nd_bayes = math.log(pi) + _dedup_log_softmax_1d(s_nd, mk_nd, t_nd)
                    phys_r1_ok = (dp_top >= cfg.sa_r1_dp_floor) if nd_top_hcp else (jdiff_q >= cfg.sa_r1_wri_jdiff_floor)
                    can_take_r1 = (not has_c1_hi) and (pi >= cfg.sa_r1_pi_floor) and phys_r1_ok
                    lp_cand = lp_nd_bayes + (cfg.sa_r1_jdiff_boost * max(0.0, jdiff_q) if can_take_r1 else 0.0)
                    if can_take_r1 and float(np.max(lp_cand)) > best_db_lp:
                        lp_nd = lp_cand
                    elif jdiff_q < cfg.sa_r2_protect_jdiff or has_c1_hi:
                        lp_nd = _cap_below_monotonic(lp_nd_bayes, best_db_lp - 2.00)
                        lp_nd = _cap_nd_challengers_by_key(lp_nd, mk_nd, float(np.min(lp_db)) - 1.0, int(cfg.sa_low_ch_cap))
                    else:
                        lp_nd = _cap_below_monotonic(lp_nd_bayes, best_db_lp - 1e-3)
                        lp_nd = _cap_nd_challengers_by_key(lp_nd, mk_nd, float(np.min(lp_db)) - 1.0, 4)

                    all_sc = np.concatenate([lp_db, lp_nd])
                    all_mk = mk_db + mk_nd
                    ord_k = np.argsort(-all_sc, kind="stable")
                    seen: set[str] = set()
                    rk = 0
                    rr = 0.0
                    for j in ord_k.tolist():
                        mk = all_mk[j]
                        if mk in seen:
                            continue
                        seen.add(mk)
                        rk += 1
                        if mk == tk:
                            rr = 1.0 / float(rk)
                            break
                        if rk >= 25:
                            break
                    num += w_q * rr
                    den += w_q
                obj = num / max(den, 1e-12)
                if obj > best_obj:
                    best_obj = obj
                    best_params = (float(shift), float(t_db), float(t_nd))

    return best_params


def train_clean_slim_fold(
    feats: CleanSlimFeatures,
    w1_owners: pl.DataFrame,
    fold_ids: np.ndarray,
    val_fold: int,
    cfg: CleanSlimIssuerConfig,
    *,
    workers: int = 4,
    seed: int = 20261205,
) -> tuple[CleanSlimFoldModel, dict[str, Any]]:
    """Train one fold of the Two-Head Clean Slim-Stack Issuer using nested `(val_fold+1)%5` calibration."""
    inner_fold = (val_fold + 1) % 5
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), fold_ids.tolist(), strict=True))
    q_to_truth = dict(zip(w1_owners["qid"].to_list(), w1_owners["truth_key"].to_list(), strict=True))
    q_to_cls = dict(zip(w1_owners["qid"].to_list(), w1_owners["cls"].to_list(), strict=True))
    q_to_pool = dict(zip(w1_owners["qid"].to_list(), w1_owners["pool"].to_list(), strict=True))

    row_folds = np.array([q_to_fold.get(int(q), -1) for q in feats.qids], dtype=np.int32)
    row_y = np.array(
        [1 if q_to_truth.get(int(q), "") == mk else 0 for q, mk in zip(feats.qids.tolist(), feats.metric_keys, strict=True)],
        dtype=np.int32,
    )
    row_w = np.array([2.5 if q_to_pool.get(int(q)) == "np" else 1.0 for q in feats.qids], dtype=np.float64)
    row_is_db_q = np.array([q_to_cls.get(int(q)) in ("C1", "C2") for q in feats.qids], dtype=np.bool_)

    # 1. Nested inner-fold training (3 folds train -> inner_fold early-stop & arbiter calibration)
    m_tr_in = (row_folds != val_fold) & (row_folds != inner_fold) & (row_folds >= 0)
    m_va_in = row_folds == inner_fold
    m_tr_all = (row_folds != val_fold) & (row_folds >= 0)

    db_tr_in = m_tr_in & feats.is_db & row_is_db_q
    db_va_in = m_va_in & feats.is_db & row_is_db_q
    # Train `u_joint_sa` on ALL Stage-A rows (`DB + wri_sa + edit_sa`) across ALL W1 queries
    # using prior-free `x_nondb_sa` (D_full + B + C + F, ZERO A1 prior!) -> gives BOTH strong
    # non-DB ranking AND prior-free scale-matched cross-channel margin `joint_h1_minus_m1`!
    nd_tr_in = m_tr_in & feats.is_stagea
    nd_va_in = m_va_in & feats.is_stagea

    bst_phys_in, it_phys = _train_lgb_lambdarank(
        feats.x_phys[db_tr_in],
        row_y[db_tr_in],
        feats.qids[db_tr_in],
        row_w[db_tr_in],
        feats.x_phys[db_va_in],
        row_y[db_va_in],
        feats.qids[db_va_in],
        row_w[db_va_in],
        feats.phys_feat_names,
        num_leaves=11,
        min_child_samples=80,
        colsample_bytree=0.80,
        num_boost_round=120,
        min_boost_round=80,
        workers=workers,
        seed=seed + val_fold * 10 + 1,
    )
    bst_full_in, it_full = _train_lgb_lambdarank(
        feats.x_full[db_tr_in],
        row_y[db_tr_in],
        feats.qids[db_tr_in],
        row_w[db_tr_in],
        feats.x_full[db_va_in],
        row_y[db_va_in],
        feats.qids[db_va_in],
        row_w[db_va_in],
        feats.full_feat_names,
        num_leaves=15,
        min_child_samples=60,
        colsample_bytree=0.65,
        num_boost_round=300,
        min_boost_round=270,
        learning_rate=0.04,
        reg_alpha=1.5,
        reg_lambda=8.0,
        workers=workers,
        seed=seed + val_fold * 10 + 2,
    )
    bst_nd_in, it_nd = _train_lgb_lambdarank(
        feats.x_nondb_sa[nd_tr_in],
        row_y[nd_tr_in],
        feats.qids[nd_tr_in],
        row_w[nd_tr_in],
        feats.x_nondb_sa[nd_va_in],
        row_y[nd_va_in],
        feats.qids[nd_va_in],
        row_w[nd_va_in],
        feats.nondb_feat_names,
        num_leaves=31,
        min_child_samples=35,
        colsample_bytree=0.75,
        num_boost_round=260,
        min_boost_round=200,
        workers=workers,
        seed=seed + val_fold * 10 + 3,
    )

    # 1b. Build 2-way inner OOF arbiter features across ALL 4 training folds (4x data, zero in-sample overfit!)
    tr_folds = [f for f in range(5) if f != val_fold]
    half_a = set(tr_folds[:2])
    half_b = set(tr_folds[2:])
    u_phys_oof = np.zeros(len(feats.qids), dtype=np.float64)
    u_full_oof = np.zeros(len(feats.qids), dtype=np.float64)
    u_nd_oof = np.zeros(len(feats.qids), dtype=np.float64)

    def _fit_fixed(
        x: np.ndarray,
        mask: np.ndarray,
        fnames: Sequence[str],
        num_leaves: int,
        min_child: int,
        colsample: float,
        n_rounds: int,
        s: int,
        *,
        lr: float = 0.05,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
    ) -> lgb.Booster:
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "learning_rate": lr,
            "num_leaves": num_leaves,
            "min_child_samples": min_child,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": colsample,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "n_jobs": workers,
            "verbose": -1,
            "seed": s,
        }
        ds = _build_lgb_rank_dataset(x[mask], row_y[mask], feats.qids[mask], row_w[mask], fnames)
        return lgb.train(params, ds, num_boost_round=n_rounds)

    for hi, (tr_set, va_set) in enumerate(((half_a, half_b), (half_b, half_a))):
        m_htr = np.isin(row_folds, list(tr_set))
        m_hva = np.isin(row_folds, list(va_set))
        bp = _fit_fixed(feats.x_phys, m_htr & feats.is_db & row_is_db_q, feats.phys_feat_names, 11, 80, 0.80, it_phys, seed + val_fold * 20 + hi * 3 + 1, reg_lambda=10.0)
        bf = _fit_fixed(feats.x_full, m_htr & feats.is_db & row_is_db_q, feats.full_feat_names, 15, 60, 0.65, it_full, seed + val_fold * 20 + hi * 3 + 2, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
        bn = _fit_fixed(feats.x_nondb_sa, m_htr & feats.is_stagea, feats.nondb_feat_names, 31, 35, 0.75, it_nd, seed + val_fold * 20 + hi * 3 + 3)
        u_phys_oof[m_hva] = bp.predict(feats.x_phys[m_hva])
        u_full_oof[m_hva] = bf.predict(feats.x_full[m_hva])
        u_nd_oof[m_hva] = bn.predict(feats.x_nondb_sa[m_hva])

    sg_phys_cons, _, has_sg_anchor = _compute_sg_phys_anchors(feats, cfg.extra_physics_cols)
    u_phys_oof_anc = (0.15 * u_phys_oof + 0.85 * sg_phys_cons) if has_sg_anchor else u_phys_oof
    x_db_abs_all, x_sa_arb_all = build_query_arbiter_features(
        feats, u_phys_oof_anc, u_full_oof, u_nd_oof, require_s1u=cfg.sa_phys_elig_require_s1u
    )
    q_folds = np.array([q_to_fold.get(int(q), -1) for q in feats.unique_qids], dtype=np.int32)
    q_is_c3 = np.array([1.0 if q_to_cls.get(int(q)) == "C3" else 0.0 for q in feats.unique_qids], dtype=np.float64)
    q_w = np.array([2.0 if q_to_pool.get(int(q)) == "np" else 1.0 for q in feats.unique_qids], dtype=np.float64)

    q_in_m = q_folds == inner_fold
    q_tr_in_m = (q_folds != val_fold) & (q_folds != inner_fold) & (q_folds >= 0)
    q_tr_m = (q_folds != val_fold) & (q_folds >= 0)

    db_absent_model = fit_regularized_logistic(
        x_db_abs_all[q_tr_m],
        q_is_c3[q_tr_m],
        DB_ABSENT_FEATURE_NAMES,
        sample_weight=q_w[q_tr_m],
        l2=0.10,
    )
    # Strictly nested OOF calibration: ZERO `inner_fold` rows or labels ever enter any base booster,
    # early-stopping callback, or `sa_arbiter_cal`!
    # 1) Populate 2-way OOF predictions strictly within the 3 inner-train folds (`tr_in_folds`) using fixed
    #    boost rounds (NO early stopping on `inner_fold`) for fitting `sa_arbiter_cal`.
    # 2) Score `inner_fold` (`m_va_in`) with fixed-round 3-fold boosters trained strictly on `m_tr_in` (NO `eval_set`).
    # 3) If the small-sample guard triggers, fall back cleanly to neutral defaults `(0.0, 1.0, 1.0)` without touching `inner_fold`.
    tr_in_folds = [f for f in tr_folds if f != inner_fold]
    if int(q_tr_in_m.sum()) >= 5 and int(q_in_m.sum()) > 0 and len(tr_in_folds) >= 2:
        cal_it_phys, cal_it_full, cal_it_nd = 100, 270, 220
        u_phys_cal = np.zeros(len(feats.qids), dtype=np.float64)
        u_full_cal = np.zeros(len(feats.qids), dtype=np.float64)
        u_nd_cal = np.zeros(len(feats.qids), dtype=np.float64)
        in_a = {tr_in_folds[0]}
        in_b = set(tr_in_folds[1:])
        for ci, (tr_set, va_set) in enumerate(((in_a, in_b), (in_b, in_a))):
            m_ctr = np.isin(row_folds, list(tr_set))
            m_cva = np.isin(row_folds, list(va_set))
            bpc = _fit_fixed(feats.x_phys, m_ctr & feats.is_db & row_is_db_q, feats.phys_feat_names, 11, 80, 0.80, cal_it_phys, seed + val_fold * 30 + ci * 3 + 1, reg_lambda=10.0)
            bfc = _fit_fixed(feats.x_full, m_ctr & feats.is_db & row_is_db_q, feats.full_feat_names, 15, 60, 0.65, cal_it_full, seed + val_fold * 30 + ci * 3 + 2, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
            bnc = _fit_fixed(feats.x_nondb_sa, m_ctr & feats.is_stagea, feats.nondb_feat_names, 31, 35, 0.75, cal_it_nd, seed + val_fold * 30 + ci * 3 + 3)
            u_phys_cal[m_cva] = bpc.predict(feats.x_phys[m_cva])
            u_full_cal[m_cva] = bfc.predict(feats.x_full[m_cva])
            u_nd_cal[m_cva] = bnc.predict(feats.x_nondb_sa[m_cva])
        bp_cal_in = _fit_fixed(feats.x_phys, db_tr_in, feats.phys_feat_names, 11, 80, 0.80, cal_it_phys, seed + val_fold * 30 + 7, reg_lambda=10.0)
        bf_cal_in = _fit_fixed(feats.x_full, db_tr_in, feats.full_feat_names, 15, 60, 0.65, cal_it_full, seed + val_fold * 30 + 8, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
        bn_cal_in = _fit_fixed(feats.x_nondb_sa, nd_tr_in, feats.nondb_feat_names, 31, 35, 0.75, cal_it_nd, seed + val_fold * 30 + 9)
        u_phys_cal[m_va_in] = bp_cal_in.predict(feats.x_phys[m_va_in])
        u_full_cal[m_va_in] = bf_cal_in.predict(feats.x_full[m_va_in])
        u_nd_cal[m_va_in] = bn_cal_in.predict(feats.x_nondb_sa[m_va_in])

        u_phys_cal_anc = (0.15 * u_phys_cal + 0.85 * sg_phys_cons) if has_sg_anchor else u_phys_cal
        _, x_sa_arb_cal = build_query_arbiter_features(
            feats, u_phys_cal_anc, u_full_cal, u_nd_cal, require_s1u=cfg.sa_phys_elig_require_s1u
        )
        sa_arbiter_cal = fit_regularized_logistic(
            x_sa_arb_cal[q_tr_in_m],
            q_is_c3[q_tr_in_m],
            SA_ARBITER_FEATURE_NAMES,
            sample_weight=q_w[q_tr_in_m],
            l2=0.10,
        )
        sa_logits_in = sa_arbiter_cal.predict_logit(x_sa_arb_cal)
        sa_shift, t_db, t_nd = _calibrate_sa_interleave_inner(
            feats,
            q_in_m,
            u_phys_cal_anc,
            u_full_cal,
            u_nd_cal,
            sa_logits_in,
            q_to_truth,
            q_to_cls,
            q_to_pool,
            cfg,
        )
    else:
        sa_shift, t_db, t_nd = 0.0, 1.0, 1.0
    # Refit production 15-feature Pure-Physics + jdiff Stage-A arbiter on all 4 non-outer folds
    sa_arbiter_model = fit_regularized_logistic(
        x_sa_arb_all[q_tr_m],
        q_is_c3[q_tr_m],
        SA_ARBITER_FEATURE_NAMES,
        sample_weight=q_w[q_tr_m],
        l2=0.10,
    )

    # 2. Refit all 3 LightGBM rankers on all 4 training folds using nested `best_iter`
    db_tr_all = m_tr_all & feats.is_db & row_is_db_q
    nd_tr_all = m_tr_all & feats.is_stagea

    bst_phys = _fit_fixed(feats.x_phys, db_tr_all, feats.phys_feat_names, 11, 80, 0.80, it_phys, seed + val_fold * 10 + 4, reg_lambda=10.0)
    bst_full = _fit_fixed(feats.x_full, db_tr_all, feats.full_feat_names, 15, 60, 0.65, it_full, seed + val_fold * 10 + 5, lr=0.04, reg_alpha=1.5, reg_lambda=8.0)
    bst_nd = _fit_fixed(feats.x_nondb_sa, nd_tr_all, feats.nondb_feat_names, 31, 35, 0.75, it_nd, seed + val_fold * 10 + 6)

    # Fit regime- and adduct-invariant same-candidate `FitGateV2Model` strictly on W1 training folds
    fit_gate_model = FitGateV2Model.fit_on_w1(
        feats,
        m_tr_all & feats.is_db,
        q_tr_m,
        row_decoy_tr_mask=m_tr_all & feats.is_db & (row_y == 0),
        q_lo=cfg.fg_q_lo,
        q_hi=cfg.fg_q_hi,
        ctrl_q_lo=cfg.fg_ctrl_q_lo,
        ctrl_q_hi=cfg.fg_ctrl_q_hi,
        ctrl_shift=cfg.fg_ctrl_shift,
        ctrl_min_width=cfg.fg_ctrl_min_width,
        seed=seed + val_fold,
    )

    fold_model = CleanSlimFoldModel(
        fold=val_fold,
        u_phys_booster=bst_phys,
        u_full_booster=bst_full,
        u_nondb_sa_booster=bst_nd,
        fit_gate_model=fit_gate_model,
        db_absent_model=db_absent_model,
        sa_arbiter_model=sa_arbiter_model,
        sa_logit_shift=sa_shift,
        sa_temp_db=t_db,
        sa_temp_nd=t_nd,
        phys_feat_names=feats.phys_feat_names,
        full_feat_names=feats.full_feat_names,
        nondb_feat_names=feats.nondb_feat_names,
    )
    log = {
        "fold": val_fold,
        "it_phys": it_phys,
        "it_full": it_full,
        "it_nondb_sa": it_nd,
        "sa_logit_shift": round(sa_shift, 4),
        "sa_temp_db": round(t_db, 4),
        "sa_temp_nd": round(t_nd, 4),
    }
    return fold_model, log


# ---------------------------------------------------------------------------
# Ensemble Issuer & Exact-Key Open-Support Issuance (`issue_top25`)
# ---------------------------------------------------------------------------


class CleanSlimStackIssuer:
    """Production Two-Head Clean Slim-Stack Open-Support Issuer (1..5 fold ensemble)."""

    def __init__(self, cfg: CleanSlimIssuerConfig, folds: Sequence[CleanSlimFoldModel]) -> None:
        if not folds:
            raise ValueError("CleanSlimStackIssuer requires at least one fold model.")
        self.cfg = cfg
        self.folds = list(folds)

    def predict_components(
        self,
        feats: CleanSlimFeatures,
    ) -> dict[str, np.ndarray]:
        """Compute ensemble-averaged `u_phys`, `u_full`, `u_nondb_sa`, `fit_gate`, `fg_eff`,
        `score_db`, `p_absent_db`, and `p_sa_nondb`."""
        if tuple(feats.extra_physics_cols) != tuple(self.cfg.extra_physics_cols):
            raise ValueError(
                f"[CleanSlimStackIssuer.predict_components] extra_physics_cols mismatch: "
                f"feats has {feats.extra_physics_cols!r}, trained model expects {self.cfg.extra_physics_cols!r}."
            )
        n = len(feats.qids)
        nq = len(feats.unique_qids)
        inv_m = 1.0 / float(len(self.folds))

        u_phys = np.zeros(n, dtype=np.float64)
        u_full = np.zeros(n, dtype=np.float64)
        u_nd = np.zeros(n, dtype=np.float64)
        fg_raw = np.zeros(nq, dtype=np.float64)
        p_abs_db = np.zeros(nq, dtype=np.float64)
        p_sa_nd = np.zeros(nq, dtype=np.float64)
        t_db_acc = 0.0
        t_nd_acc = 0.0

        # Compute SwapGuard-clean pure-spectrum anchor strictly from e2e_v10, fwd6_lce, s1u_v5, e2e_v2
        # (+ any plugged-in extra physics __z when present)
        sg_phys_cons, sg_phys_c1_safe, has_sg_anchor = _compute_sg_phys_anchors(feats, self.cfg.extra_physics_cols)

        q_fit_use = _add_max_sensor_col(feats.q_fit_feats) if nq > 0 else feats.q_fit_feats
        fg_eff_v2 = np.zeros(nq, dtype=np.float64)
        all_v2_fg = all(isinstance(fm.fit_gate_model, FitGateV2Model) for fm in self.folds)

        for fm in self.folds:
            if n > 0:
                xp_use = _align_feature_matrix(
                    feats.x_phys, feats.phys_feat_names, fm.phys_feat_names, context=f"fold{fm.fold}.u_phys"
                )
                xf_use = _align_feature_matrix(
                    feats.x_full, feats.full_feat_names, fm.full_feat_names, context=f"fold{fm.fold}.u_full"
                )
                xn_use = _align_feature_matrix(
                    feats.x_nondb_sa, feats.nondb_feat_names, fm.nondb_feat_names, context=f"fold{fm.fold}.u_nondb_sa"
                )
                up_f = fm.u_phys_booster.predict(xp_use)
                uf_f = fm.u_full_booster.predict(xf_use)
                un_f = fm.u_nondb_sa_booster.predict(xn_use)
            else:
                up_f = np.zeros(0, dtype=np.float64)
                uf_f = np.zeros(0, dtype=np.float64)
                un_f = np.zeros(0, dtype=np.float64)
            u_phys += up_f * inv_m
            u_full += uf_f * inv_m
            u_nd += un_f * inv_m
            if nq > 0:
                if isinstance(fm.fit_gate_model, FitGateV2Model):
                    j_f, fge_f = fm.fit_gate_model.predict_fg_eff(feats)
                    fg_raw += j_f * inv_m
                    fg_eff_v2 += fge_f * inv_m
                elif hasattr(fm.fit_gate_model, "predict_proba"):
                    fg_f = fm.fit_gate_model.predict_proba(q_fit_use)
                    fg_raw += fg_f * inv_m
                else:
                    fg_f = np.asarray(fm.fit_gate_model.predict(q_fit_use), dtype=np.float64)
                    fg_raw += fg_f * inv_m
                up_f_anc = (0.15 * up_f + 0.85 * sg_phys_cons) if has_sg_anchor else up_f
                x_da, x_sa = build_query_arbiter_features(
                    feats, up_f_anc, uf_f, un_f, require_s1u=self.cfg.sa_phys_elig_require_s1u
                )
                p_abs_db += fm.db_absent_model.predict_proba(x_da) * inv_m
                if hasattr(fm.sa_arbiter_model, "predict_proba"):
                    x_sa_use = _align_feature_matrix(
                        x_sa, SA_ARBITER_FEATURE_NAMES, fm.sa_arbiter_model.feature_names, context=f"fold{fm.fold}.sa_arbiter"
                    )
                    p_sa_f = fm.sa_arbiter_model.predict_proba(x_sa_use, logit_shift=fm.sa_logit_shift)
                else:
                    sa_raw = np.asarray(fm.sa_arbiter_model.predict(x_sa.astype(np.float32), raw_score=True), dtype=np.float64)
                    p_sa_f = _sigmoid(sa_raw + float(fm.sa_logit_shift))
                p_sa_nd += p_sa_f * inv_m
            t_db_acc += fm.sa_temp_db * inv_m
            t_nd_acc += fm.sa_temp_nd * inv_m

        if all_v2_fg and nq > 0:
            mean_lo = float(np.mean([fm.fit_gate_model.deadband_lo for fm in self.folds]))
            mean_hi = float(np.mean([fm.fit_gate_model.deadband_hi for fm in self.folds]))
            fg_eff = flat_top_deadband(fg_raw, lo=mean_lo, hi=mean_hi)
        else:
            fg_eff = flat_top_deadband(fg_raw, lo=self.cfg.fg_lo, hi=self.cfg.fg_hi)

        # Broadcast query-level `fg_eff` and query-conditioned `prior_trust` to rows.
        # On flat-prior / physics-contradicting OOD slates (where the physics winner has low
        # prior rank and prior winner has poor physics), `prior_trust` smoothly shifts weight
        # toward pure-spectrum `u_phys`; when `fg_eff == 0.0`, `score_db == u_phys` (0.0 ULP!).
        u_phys_anchored = (0.15 * u_phys + 0.85 * sg_phys_cons) if has_sg_anchor else u_phys
        # Strictly 0.0 ULP SpecDelta-free physics consensus (0% of any booster reading `sdelta_score`!)
        # used ONLY for C1 confirmation/veto so leave-exact-key-out analog masking has 0.0 ULP effect.
        u_phys_c1_safe = sg_phys_c1_safe if has_sg_anchor else u_phys
        fg_row = np.zeros(n, dtype=np.float64)
        pt_q_arr = np.ones(nq, dtype=np.float64)
        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            idx = feats.q_order[b:e]
            db_idx = idx[feats.is_db[idx]]
            pt_q = 1.0
            if len(db_idx) >= 4:
                # Aggregate duplicate DB rows by canonical `metric_key` (`max` per key) so
                # `prior_trust` is 100% row-order invariant even under tied duplicate keys!
                by_key: dict[str, tuple[float, float, float]] = {}
                for r in db_idx:
                    ri = int(r)
                    mk = feats.metric_keys[ri]
                    pv = float(u_phys_anchored[ri])
                    fv = float(u_full[ri])
                    prv = float(feats.clean_prior_alg[ri])
                    prev = by_key.get(mk)
                    if prev is None:
                        by_key[mk] = (pv, fv, prv)
                    else:
                        by_key[mk] = (max(prev[0], pv), max(prev[1], fv), max(prev[2], prv))
                if len(by_key) >= 4:
                    db_keys = sorted(by_key.keys())
                    p_db = np.array([by_key[k][0] for k in db_keys], dtype=np.float64)
                    f_db = np.array([by_key[k][1] for k in db_keys], dtype=np.float64)
                    pr_db = np.array([by_key[k][2] for k in db_keys], dtype=np.float64)
                    p_top_i = min(range(len(db_keys)), key=lambda j: (-float(p_db[j]), db_keys[j]))
                    f_top_i = min(range(len(db_keys)), key=lambda j: (-float(f_db[j]), db_keys[j]))
                    # Only damp u_full toward u_phys when both heads actually disagree at Rank 1!
                    if db_keys[p_top_i] != db_keys[f_top_i]:
                        pw_pr_pct = float(np.mean(pr_db <= pr_db[p_top_i]))
                        pr_top_i = min(range(len(db_keys)), key=lambda j: (-float(pr_db[j]), db_keys[j]))
                        p_gap = float(p_db[pr_top_i] - p_db[p_top_i])
                        # Strict conflict guard: fires ONLY when physics winner is in bottom 30% of prior
                        # AND prior winner trails physics by > 0.95 sigma (lifts OOD H1 while preserving W1_EnvNP_DB & NP500!)
                        if pw_pr_pct < 0.30 and p_gap < -0.95:
                            conf_sev = float(np.clip((0.30 - pw_pr_pct) / 0.22, 0.0, 1.0) * np.clip((-0.95 - p_gap) / 1.25, 0.0, 1.0))
                            pt_q = 1.0 - 0.70 * conf_sev
            pt_q_arr[qi] = pt_q
            fg_row[idx] = fg_eff[qi] * pt_q
        score_db = np.where(
            fg_row == 0.0,
            u_phys_anchored,
            np.where(fg_row == 1.0, u_full, u_phys_anchored + fg_row * (u_full - u_phys_anchored)),
        )

        return {
            "u_phys": u_phys_anchored,
            "u_phys_c1_safe": u_phys_c1_safe,
            "u_full": u_full,
            "u_nondb_sa": u_nd,
            "fit_gate": fg_raw,
            "fg_eff": fg_eff,
            "prior_trust": pt_q_arr,
            "fg_row": fg_row,
            "score_db": score_db,
            "p_absent_db": p_abs_db,
            "p_sa_nondb": p_sa_nd,
            "sa_temp_db": np.array([t_db_acc], dtype=np.float64),
            "sa_temp_nd": np.array([t_nd_acc], dtype=np.float64),
        }

    def issue_top25(
        self,
        df: pl.DataFrame,
        *,
        k: int = 25,
        physics_only: bool = False,
        extra_physics_parquets: Sequence[Path | str] | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        """Open-Support Exact-Key Top-25 Issuance.

        Enforces:
          1. Algebraic flat-top deadband `fit_gate`: when `fg_eff == 0.0`, DB scoring
             reduces identically to pure-physics `u_phys` (`0.0 ULP`) and non-DB intrusion
             is gated off -> strict Terminal Mixed-Roster & DB-Roster SwapGuard PASS.
          2. Atomic verified `C1BagGraphMatcher v4` (`>= 0.85`, `>= 2` peaks, `0` FP).
          3. Hard boolean `p2_eligible` mask for Pass-2 writers (`GC v4` + `IsoRefine`).
          4. Prevalence-calibrated DB-vs-NonDB Bayesian interleaving with physics-margin
             Rank-1 protection (`0` R1 theft on H1, `<= 1` on NP500).
          5. Canonical `metric_key` dedupe BEFORE capping at Top-`k`.
        """
        # Only attach/use the exact `extra_physics_cols` persisted in this trained bundle
        # so untrained plug-in columns (even predeclared slots like `su30_norag`) can NEVER
        # alter `u_phys`, `fit_gate`, or issued scores!
        need_e2e_eq = self.cfg.e2e_eq_mode != "none"
        if extra_physics_parquets and (self.cfg.extra_physics_cols or self.cfg.substitute_fwd6v2 or need_e2e_eq):
            df_use, _ = attach_extra_physics_parquets(
                df,
                extra_physics_parquets=extra_physics_parquets,
                slim_engines=self.cfg.slim_engines,
                allowed_cols=self.cfg.extra_physics_cols,
                substitute_fwd6v2=self.cfg.substitute_fwd6v2,
                e2e_eq_mode=self.cfg.e2e_eq_mode,
            )
        else:
            df_use = df
            if self.cfg.substitute_fwd6v2:
                df_use = _apply_fwd6v2_substitution(df_use, context="issue_top25")
            if need_e2e_eq:
                df_use = _apply_e2e_eq(df_use, mode=self.cfg.e2e_eq_mode, context="issue_top25")
        feats = extract_clean_slim_features(
            df_use,
            slim_engines=self.cfg.slim_engines,
            extra_physics_cols=self.cfg.extra_physics_cols,
            c1_gate_thr=self.cfg.c1_t2_thr,
            c1_hi_thr=self.cfg.c1_hi_thr,
            c1_min_peaks=self.cfg.c1_min_peaks,
        )
        comp = self.predict_components(feats)
        return self.issue_top25_from_components(feats, comp, k=k, physics_only=physics_only)

    def issue_top25_from_components(
        self,
        feats: CleanSlimFeatures,
        comp: Mapping[str, np.ndarray],
        *,
        k: int = 25,
        physics_only: bool = False,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        """Issue Top-`k` exact keys from precomputed `CleanSlimFeatures` and component arrays."""
        n = len(feats.qids)
        nq = len(feats.unique_qids)
        row_scores = np.full(n, -1e9, dtype=np.float64)

        u_phys = comp["u_phys"]
        u_phys_c1 = comp.get("u_phys_c1_safe", u_phys)
        score_db = u_phys if physics_only else comp["score_db"]
        u_nd_sa = comp["u_nondb_sa"]
        fg_raw = comp["fit_gate"]
        fg_eff = comp["fg_eff"]
        p_abs_db = comp["p_absent_db"]
        p_sa_nd = comp["p_sa_nondb"]
        t_db = float(comp["sa_temp_db"][0]) if "sa_temp_db" in comp else self.cfg.sa_temp_db
        t_nd = float(comp["sa_temp_nd"][0]) if "sa_temp_nd" in comp else self.cfg.sa_temp_nd

        out_qids: list[int] = []
        out_ranks: list[int] = []
        out_mkeys: list[str] = []
        out_smis: list[str] = []
        out_scores: list[float] = []
        out_is_db: list[bool] = []
        out_is_p2: list[bool] = []
        out_c1_prom: list[bool] = []

        qs_rows: list[dict[str, Any]] = []
        c1_promoted_queries = 0
        c1_boosted_r1_queries = 0
        p2_eligible_queries = 0
        p2_entered_top25 = 0
        sa_nd_r1_queries = 0
        p2_r1_queries = 0

        def _score_query_slate(
            s_db_in: np.ndarray | None,
            *,
            nv: int,
            idx: np.ndarray,
            is_db_q: np.ndarray,
            is_nd_sa_q: np.ndarray,
            p2_elig: np.ndarray,
            has_db: bool,
            has_nd_sa: bool,
            has_c1_hi: bool,
            fge_q: float,
            pi_sa_q: float,
            p_ab_q: float,
            s_p2_q: np.ndarray,
            p2_fwd6_margin: np.ndarray,
        ) -> tuple[np.ndarray, bool, bool]:
            lk_out = np.full(nv, -1e6, dtype=np.float64)
            best_db_lp = -1e6
            sa_r1 = False
            p2_r1 = False
            if has_db and s_db_in is not None:
                db_keys_q = [feats.metric_keys[int(r)] for r in idx[is_db_q]]
                if has_nd_sa:
                    pi_eff = float(np.clip(fge_q * pi_sa_q, 1e-4, 0.995))
                    if has_c1_hi:
                        pi_eff = min(pi_eff, 0.01)
                    lp_db = math.log(1.0 - pi_eff) + _dedup_log_softmax_1d(s_db_in, db_keys_q, t_db)
                    lk_out[is_db_q] = lp_db
                    best_db_lp = float(np.max(lp_db))

                    nd_rows = idx[is_nd_sa_q]
                    nd_keys_q = [feats.metric_keys[int(r)] for r in nd_rows]
                    s_nd_q = u_nd_sa[nd_rows].astype(np.float64)
                    snd_max = float(np.max(s_nd_q))
                    jdiff_q = float(snd_max - np.max(u_nd_sa[idx[is_db_q]]))
                    lp_nd_bayes = math.log(pi_eff) + _dedup_log_softmax_1d(s_nd_q, nd_keys_q, t_nd)

                    nd_top_hcp, dp_top = _sa_nd_top_key_phys_margin(
                        feats,
                        idx[is_db_q],
                        nd_rows,
                        u_phys,
                        u_nd_sa,
                        require_s1u=self.cfg.sa_phys_elig_require_s1u,
                    )
                    phys_r1_ok = (
                        (dp_top >= self.cfg.sa_r1_dp_floor)
                        if nd_top_hcp
                        else (jdiff_q >= self.cfg.sa_r1_wri_jdiff_floor)
                    )
                    can_take_r1 = (not has_c1_hi) and (pi_eff >= self.cfg.sa_r1_pi_floor) and phys_r1_ok
                    lp_cand = lp_nd_bayes + (
                        self.cfg.sa_r1_jdiff_boost * max(0.0, jdiff_q) if can_take_r1 else 0.0
                    )
                    if can_take_r1 and float(np.max(lp_cand)) > best_db_lp:
                        lp_nd = lp_cand
                    elif jdiff_q < self.cfg.sa_r2_protect_jdiff or has_c1_hi:
                        lp_nd = _cap_below_monotonic(lp_nd_bayes, best_db_lp - 2.00)
                        lp_nd = _cap_nd_challengers_by_key(
                            lp_nd, nd_keys_q, float(np.min(lp_db)) - 1.0, int(self.cfg.sa_low_ch_cap)
                        )
                    else:
                        lp_nd = _cap_below_monotonic(lp_nd_bayes, best_db_lp - 1e-3)
                        lp_nd = _cap_nd_challengers_by_key(lp_nd, nd_keys_q, float(np.min(lp_db)) - 1.0, 4)
                    lk_out[is_nd_sa_q] = lp_nd
                    if float(np.max(lp_nd)) > best_db_lp:
                        sa_r1 = True
                else:
                    lp_db = _dedup_log_softmax_1d(s_db_in, db_keys_q, t_db)
                    lk_out[is_db_q] = lp_db
                    best_db_lp = float(np.max(lp_db))
            elif has_nd_sa:
                s_nd_q = u_nd_sa[idx[is_nd_sa_q]].astype(np.float64)
                lk_out[is_nd_sa_q] = _log_softmax_1d(s_nd_q / max(t_nd, 0.1))

            if p2_elig.any():
                s_p2_e = s_p2_q[p2_elig]
                if not has_db:
                    if has_nd_sa:
                        pi_p2_empty = 0.25
                        lk_out[is_nd_sa_q] = lk_out[is_nd_sa_q] + math.log(1.0 - pi_p2_empty)
                        lk_out[p2_elig] = math.log(pi_p2_empty) + _log_softmax_1d(s_p2_e / max(self.cfg.p2_temp, 0.1))
                    else:
                        lk_out[p2_elig] = _log_softmax_1d(s_p2_e / max(self.cfg.p2_temp, 0.1))
                else:
                    max_p2_m = float(np.max(p2_fwd6_margin[p2_elig]))
                    if has_nd_sa:
                        # When Stage-A non-DB is already present on a DB query (`fge_q > 0`),
                        # Pass-2 (weaker fwd6-only physics) enters below DB Rank-1 only when
                        # BOTH DB absence and fwd6 lead are strongly elevated; otherwise it stays
                        # cleanly in the tail below DB so it never displaces DB or Stage-A ranks.
                        if p_ab_q >= 0.72 and max_p2_m >= 0.60:
                            pi_p2 = float(
                                np.clip(
                                    0.15 * p_ab_q * _sigmoid(1.5 * (max_p2_m - 0.60)),
                                    0.002,
                                    0.15,
                                )
                            )
                            lp_p2 = _cap_below_monotonic(
                                math.log(pi_p2) + _log_softmax_1d(s_p2_e / max(self.cfg.p2_temp, 0.1)),
                                best_db_lp - 1e-3,
                            )
                        else:
                            min_db = float(np.min(lk_out[is_db_q]))
                            min_sa = float(np.min(lk_out[is_nd_sa_q]))
                            tail_ceil = min(min_db, min_sa) - 1e-3
                            lp_p2 = _cap_below_monotonic(
                                _log_softmax_1d(s_p2_e / max(self.cfg.p2_temp, 0.1)),
                                tail_ceil,
                            )
                        lk_out[p2_elig] = lp_p2
                    else:
                        pi_p2 = float(
                            np.clip(
                                0.90 * _sigmoid(1.8 * (p_ab_q - 0.28) + 1.8 * (max_p2_m + 0.30)),
                                self.cfg.p2_min_pi,
                                self.cfg.p2_max_pi,
                            )
                        )
                        lp_p2 = math.log(pi_p2) + _log_softmax_1d(s_p2_e / max(self.cfg.p2_temp, 0.1))
                        lk_out[is_db_q] = lk_out[is_db_q] + math.log(1.0 - pi_p2)
                        best_db_lp = float(np.max(lk_out[is_db_q]))
                        allow_p2_r1 = (
                            (not has_c1_hi)
                            and (p_ab_q >= self.cfg.p2_r1_open_thr)
                            and (max_p2_m >= self.cfg.p2_r1_margin_thr)
                        )
                        if not allow_p2_r1:
                            lp_p2 = _cap_below_monotonic(lp_p2, best_db_lp - 1e-3)
                        lk_out[p2_elig] = lp_p2
                        if float(np.max(lp_p2)) > best_db_lp:
                            p2_r1 = True
            return lk_out, sa_r1, p2_r1

        for qi, (b, e) in enumerate(zip(feats.q_beg, feats.q_end, strict=True)):
            qid = int(feats.unique_qids[qi])
            idx = feats.q_order[b:e]
            nv = len(idx)
            if nv == 0:
                continue

            is_db_q = feats.is_db[idx]
            is_sa_q = feats.is_stagea[idx]
            is_nd_sa_q = (~is_db_q) & is_sa_q
            is_p2_q = feats.is_pass2[idx]
            hcp_q = feats.has_core_phys[idx]
            u_phys_c1_q = u_phys_c1[idx]
            if bool(is_db_q.any()):
                best_db_c1_phys_q = float(np.max(u_phys_c1_q[is_db_q]))
                phys_gap_q = np.where(is_db_q, np.maximum(0.0, best_db_c1_phys_q - u_phys_c1_q), 99.0)
            else:
                phys_gap_q = np.full(nv, 99.0, dtype=np.float64)
            c1_hi_ok = (
                feats.c1_verified_hi[idx]
                & (feats.c1_prob_raw[idx] >= self.cfg.c1_hi_thr)
                & (phys_gap_q <= self.cfg.c1_hi_phys_veto_gap)
            )
            c1_med_ok = (
                (feats.c1_verified_hi[idx] | feats.c1_verified_t2[idx])
                & (feats.c1_prob_raw[idx] >= self.cfg.c1_phys_confirm_thr)
                & (phys_gap_q <= self.cfg.c1_phys_confirm_gap)
            )
            c1_hi_q = c1_hi_ok | c1_med_ok
            c1_t2_q = feats.c1_verified_t2[idx] & (~c1_hi_q) & (phys_gap_q <= self.cfg.c1_hi_phys_veto_gap)
            c1_vetoed_q = (feats.c1_verified_hi[idx] | feats.c1_verified_t2[idx]) & (
                phys_gap_q > self.cfg.c1_veto_revert_gap
            )

            fg_q = float(fg_raw[qi])
            fge_q = float(fg_eff[qi])
            p_ab_q = float(np.clip(p_abs_db[qi], 1e-4, 0.995))
            pi_sa_q = float(np.clip(p_sa_nd[qi], 1e-4, 0.995))
            has_db = bool(is_db_q.any())
            has_nd_sa = bool(is_nd_sa_q.any())
            has_c1_hi = bool(c1_hi_q.any()) and (not physics_only) and (fge_q > 0.0)

            # Pure-physics Pass-2 score (apples-to-apples fwd6_lce + fwd6_expl + fh_logp + ana_lib + route)
            p2_fwd6_margin = np.full(nv, -4.0, dtype=np.float64)
            s_p2_q = np.full(nv, -1e6, dtype=np.float64)
            if is_p2_q.any():
                p2_lce = feats.raw_fwd6_lce[idx]
                p2_expl = feats.raw_fwd6_expl[idx]
                p2_fh = feats.fh_logp_rel[idx]
                p2_ana = feats.raw_ana_lib[idx]
                p2_rb = feats.p2_route_bonus[idx]

                # Bag-size-invariant lower-bounded standardization across Pass-2 rows
                p2_fin = is_p2_q & np.isfinite(p2_lce)
                if p2_fin.any():
                    mu_l = float(np.mean(p2_lce[p2_fin]))
                    sd_l = max(float(np.std(p2_lce[p2_fin])), 1.00)
                    z_lce = np.where(np.isfinite(p2_lce), np.clip((p2_lce - mu_l) / sd_l, -4.5, 4.5), -3.5)
                else:
                    z_lce = np.full(nv, -3.5, dtype=np.float64)
                e_fin = is_p2_q & np.isfinite(p2_expl)
                if e_fin.any():
                    mu_e = float(np.mean(p2_expl[e_fin]))
                    sd_e = max(float(np.std(p2_expl[e_fin])), 0.10)
                    z_expl = np.where(np.isfinite(p2_expl), np.clip((p2_expl - mu_e) / sd_e, -4.0, 4.0), 0.0)
                else:
                    z_expl = np.zeros(nv, dtype=np.float64)
                a_fin = is_p2_q & np.isfinite(p2_ana) & (p2_ana > 0.0)
                if a_fin.any():
                    mu_a = float(np.mean(p2_ana[a_fin]))
                    sd_a = max(float(np.std(p2_ana[a_fin])), 0.12)
                    z_ana = np.where(np.isfinite(p2_ana), np.clip((p2_ana - mu_a) / sd_a, -3.0, 4.0), 0.0)
                else:
                    z_ana = np.zeros(nv, dtype=np.float64)
                s_p2_q = z_lce + 0.55 * z_expl + 0.45 * p2_fh + 1.15 * z_ana + p2_rb

                # Apples-to-apples fwd6_lce margin vs best DB row (deduped by canonical metric_key!)
                if has_db:
                    db_rows_q = idx[is_db_q]
                    db_lce = feats.raw_fwd6_lce[db_rows_q]
                    fin_m = np.isfinite(db_lce)
                    if fin_m.any():
                        _, db_lce_uniq = _dedup_by_key_max(
                            db_lce[fin_m],
                            [feats.metric_keys[int(r)] for r in db_rows_q[fin_m]],
                        )
                        db_max_lce = float(np.max(db_lce_uniq))
                        db_sd_lce = max(float(np.std(db_lce_uniq)), 1.50)
                        p2_fwd6_margin = np.where(
                            np.isfinite(p2_lce),
                            np.clip((p2_lce - db_max_lce) / db_sd_lce, -6.0, 6.0),
                            -4.0,
                        )
                else:
                    p2_fwd6_margin = np.where(np.isfinite(p2_lce), 1.0, -4.0)

            # Hard boolean `p2_eligible` mask
            if has_db:
                p2_elig = (
                    is_p2_q
                    & hcp_q
                    & (not has_c1_hi)
                    & ((p_ab_q >= self.cfg.p2_open_thr) | (p2_fwd6_margin >= self.cfg.p2_phys_margin_thr))
                )
            else:
                # Empty-DB slate (e.g. z_np_Empty): all Pass-2 rows with core physics are eligible
                p2_elig = is_p2_q & hcp_q
            if bool(p2_elig.any()):
                p2_eligible_queries += 1

            # Assemble final scores `lk` on this query's canonical mixed slate
            lk = np.full(nv, -1e6, dtype=np.float64)
            lk_pre_t2: np.ndarray | None = None
            db_tiebreak_q = u_phys[idx].astype(np.float64).copy()

            if physics_only or (has_db and fge_q == 0.0):
                # Pure-physics / SwapGuard-killed path: strictly `u_phys` on DB (0.0 ULP algebraic
                # reduction, ZERO priors, ZERO C1, ZERO missingness shortcuts!), and eligible Pass-2
                # rows enter below Rank-1 unless huge fwd6 lead.
                if has_db:
                    lk[is_db_q] = u_phys[idx[is_db_q]]
                    if (not physics_only) and p2_elig.any():
                        db_p_max = float(np.max(lk[is_db_q]))
                        p2_sc = db_p_max + p2_fwd6_margin[p2_elig]
                        lk[p2_elig] = np.where(p2_fwd6_margin[p2_elig] > 1.25, p2_sc, np.minimum(p2_sc, db_p_max - 1e-3))
                else:
                    # Empty-DB slate: score Stage-A non-DB candidates if present, plus eligible Pass-2
                    if has_nd_sa:
                        lk[is_nd_sa_q] = u_phys[idx[is_nd_sa_q]]
                    if p2_elig.any():
                        lk[p2_elig] = s_p2_q[p2_elig]
            else:
                # Calibrated Open-Support Bayesian Interleaving (shared helper guarantees 100% identical
                # Stage-A + Pass-2 dependence on `best_db_lp` for both post-boost and counterfactual arms)
                s_db_q: np.ndarray | None = None
                s_db_pre_t2: np.ndarray | None = None
                t2_applied = False
                if has_db:
                    s_db_q = score_db[idx[is_db_q]].astype(np.float64).copy()
                    # Physics veto: when a verified C1 candidate is strongly contradicted by
                    # SpecDelta-free `u_phys_c1_safe` (`phys_gap > c1_hi_phys_veto_gap`), revert
                    # its DB score cleanly to `u_phys` so a vetoed candidate can never ride C1
                    # features in `u_full` to Rank 1 while bypassing `perm_c1_fp`.
                    if c1_vetoed_q[is_db_q].any():
                        s_db_q = np.where(c1_vetoed_q[is_db_q], u_phys[idx[is_db_q]], s_db_q)
                    s_db_pre_t2 = s_db_q.copy()
                    t2_applied = bool(c1_t2_q[is_db_q].any())
                    if t2_applied:
                        s_db_q = s_db_q + self.cfg.c1_t2_boost * c1_t2_q[is_db_q].astype(np.float64)
                    db_tiebreak_q[is_db_q] = s_db_q

                slate_kw = {
                    "nv": nv,
                    "idx": idx,
                    "is_db_q": is_db_q,
                    "is_nd_sa_q": is_nd_sa_q,
                    "p2_elig": p2_elig,
                    "has_db": has_db,
                    "has_nd_sa": has_nd_sa,
                    "has_c1_hi": has_c1_hi,
                    "fge_q": fge_q,
                    "pi_sa_q": pi_sa_q,
                    "p_ab_q": p_ab_q,
                    "s_p2_q": s_p2_q,
                    "p2_fwd6_margin": p2_fwd6_margin,
                }
                lk, sa_r1_f, p2_r1_f = _score_query_slate(s_db_q, **slate_kw)
                if sa_r1_f:
                    sa_nd_r1_queries += 1
                if p2_r1_f:
                    p2_r1_queries += 1
                if (not has_c1_hi) and t2_applied and self.cfg.c1_t2_boost > 0.0 and s_db_pre_t2 is not None:
                    lk_pre_t2, _, _ = _score_query_slate(s_db_pre_t2, **slate_kw)

            # Atomic physics-verified C1 promotion (`0` SwapGuard FP!)
            c1_r1_affected = False
            if has_c1_hi:
                max_lk = float(np.max(lk))
                lk = np.where(c1_hi_q, max_lk + 10.0 + feats.c1_prob_raw[idx] - 0.15 * phys_gap_q, lk)
                c1_promoted_queries += 1
                c1_r1_affected = True

            row_scores[idx] = lk

            # Canonical `metric_key` dedupe BEFORE capping at Top-`k`, with deterministic
            # `(-score, metric_key)` ordering identical to `_eval_scores_mrr_at_25`, plus
            # deterministic within-key tie-breaking by `(-pre_broadcast_score, -u_phys, smiles)`
            # so weaker tautomers NEVER steal the emitted SMILES under row reversal!
            order = sorted(
                range(nv),
                key=lambda j: (
                    -float(lk[j]),
                    feats.metric_keys[int(idx[j])],
                    -float(db_tiebreak_q[j])
                    if bool(is_db_q[j])
                    else (-float(u_nd_sa[int(idx[j])]) if bool(is_nd_sa_q[j]) else -float(s_p2_q[j])),
                    -float(u_phys[int(idx[j])]),
                    feats.smiles[int(idx[j])],
                ),
            )
            if (not c1_r1_affected) and (lk_pre_t2 is not None):
                # Compare full-slate Rank-1 (DB + Stage-A non-DB + Pass-2) with vs without Tier-2 C1 boost
                # using the exact `(-score, metric_key)` tie-breaker (catches direct AND indirect flips!).
                pre_best_j = min(range(nv), key=lambda j: (-float(lk_pre_t2[j]), feats.metric_keys[int(idx[j])]))
                if feats.metric_keys[int(idx[order[0]])] != feats.metric_keys[int(idx[pre_best_j])]:
                    c1_r1_affected = True
            if c1_r1_affected:
                c1_boosted_r1_queries += 1
            seen_keys: set[str] = set()
            rank = 0
            for j in order:
                if lk[j] <= -5e5:
                    continue
                r = int(idx[j])
                mk = feats.metric_keys[r]
                if mk and mk in seen_keys:
                    continue
                if mk:
                    seen_keys.add(mk)
                rank += 1
                out_qids.append(qid)
                out_ranks.append(rank)
                out_mkeys.append(mk)
                out_smis.append(feats.smiles[r])
                out_scores.append(float(lk[j]))
                out_is_db.append(bool(is_db_q[j]))
                out_is_p2.append(bool(is_p2_q[j]))
                out_c1_prom.append(bool(c1_hi_q[j]))
                if bool(is_p2_q[j]):
                    p2_entered_top25 += 1
                if rank >= k:
                    break

            qs_rows.append(
                {
                    "qid": qid,
                    "fit_gate": fg_q,
                    "fg_eff": fge_q,
                    "p_absent_db": p_ab_q,
                    "p_sa_nondb": pi_sa_q,
                    "has_c1_hi": has_c1_hi,
                    "n_p2_eligible": int(p2_elig.sum()),
                }
            )

        issued_df = pl.DataFrame(
            {
                "qid": pl.Series(out_qids, dtype=pl.Int64),
                "rank": pl.Series(out_ranks, dtype=pl.Int32),
                "metric_key": pl.Series(out_mkeys, dtype=pl.String),
                "smiles": pl.Series(out_smis, dtype=pl.String),
                "score": pl.Series(out_scores, dtype=pl.Float64),
                "is_db": pl.Series(out_is_db, dtype=pl.Boolean),
                "is_pass2": pl.Series(out_is_p2, dtype=pl.Boolean),
                "c1_promoted": pl.Series(out_c1_prom, dtype=pl.Boolean),
            }
        )
        qs_df = pl.DataFrame(qs_rows) if qs_rows else pl.DataFrame(schema={"qid": pl.Int64})
        audit = {
            "n_queries": nq,
            "c1_promoted_queries": c1_promoted_queries,
            "c1_boosted_r1_queries": c1_boosted_r1_queries,
            "p2_eligible_queries": p2_eligible_queries,
            "p2_entered_top25_rows": p2_entered_top25,
            "sa_nondb_r1_queries": sa_nd_r1_queries,
            "p2_r1_queries": p2_r1_queries,
            "mean_fit_gate": round(float(qs_df["fit_gate"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_fg_eff": round(float(qs_df["fg_eff"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_p_absent_db": round(float(qs_df["p_absent_db"].mean()), 5) if qs_df.height > 0 else 0.0,
            "pi_sa_p50": round(float(qs_df["p_sa_nondb"].median()), 5) if qs_df.height > 0 else 0.0,
        }
        return issued_df, qs_df, row_scores, audit

    # -----------------------------------------------------------------------
    # Serialization (Directory with JSON metadata + LightGBM text boosters)
    # -----------------------------------------------------------------------

    def save(self, out_dir: Path | str) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        fold_metas: list[dict[str, Any]] = []
        for fm in self.folds:
            f = fm.fold
            fm.u_phys_booster.save_model(str(d / f"fold{f}_u_phys.txt"))
            fm.u_full_booster.save_model(str(d / f"fold{f}_u_full.txt"))
            fm.u_nondb_sa_booster.save_model(str(d / f"fold{f}_u_nondb_sa.txt"))
            if isinstance(fm.fit_gate_model, FitGateV2Model):
                fg_meta: dict[str, Any] = {"type": "fit_gate_v2", "data": fm.fit_gate_model.to_dict()}
            elif isinstance(fm.fit_gate_model, lgb.Booster):
                fm.fit_gate_model.save_model(str(d / f"fold{f}_fit_gate.txt"))
                fg_meta = {"type": "lgb", "file": f"fold{f}_fit_gate.txt"}
            else:
                fg_meta = {"type": "logistic", "data": fm.fit_gate_model.to_dict()}
            if isinstance(fm.sa_arbiter_model, lgb.Booster):
                fm.sa_arbiter_model.save_model(str(d / f"fold{f}_sa_arbiter.txt"))
                sa_meta: dict[str, Any] = {"type": "lgb", "file": f"fold{f}_sa_arbiter.txt"}
            else:
                sa_meta = {"type": "logistic", "data": fm.sa_arbiter_model.to_dict()}
            fold_metas.append(
                {
                    "fold": f,
                    "fit_gate_model": fg_meta,
                    "db_absent_model": fm.db_absent_model.to_dict(),
                    "sa_arbiter_model": sa_meta,
                    "sa_logit_shift": fm.sa_logit_shift,
                    "sa_temp_db": fm.sa_temp_db,
                    "sa_temp_nd": fm.sa_temp_nd,
                    "phys_feat_names": list(fm.phys_feat_names),
                    "full_feat_names": list(fm.full_feat_names),
                    "nondb_feat_names": list(fm.nondb_feat_names),
                }
            )
        meta = {"cfg": self.cfg.to_dict(), "folds": fold_metas}
        (d / "issuer_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, model_dir: Path | str) -> CleanSlimStackIssuer:
        d = Path(model_dir)
        meta = json.loads((d / "issuer_meta.json").read_text())
        cfg = CleanSlimIssuerConfig.from_dict(meta["cfg"])
        folds: list[CleanSlimFoldModel] = []
        for fm in meta["folds"]:
            f = int(fm["fold"])
            fg_info = fm["fit_gate_model"]
            if isinstance(fg_info, dict) and fg_info.get("type") == "fit_gate_v2":
                fg_m: Any = FitGateV2Model.from_dict(fg_info["data"])
            elif isinstance(fg_info, dict) and fg_info.get("type") == "lgb":
                fg_m = lgb.Booster(model_file=str(d / str(fg_info["file"])))
            elif isinstance(fg_info, dict) and fg_info.get("type") == "logistic":
                fg_m = RegularizedLogisticModel.from_dict(fg_info["data"])
            else:
                fg_m = RegularizedLogisticModel.from_dict(fg_info)
            sa_info = fm["sa_arbiter_model"]
            if isinstance(sa_info, dict) and sa_info.get("type") == "lgb":
                sa_m: Any = lgb.Booster(model_file=str(d / str(sa_info["file"])))
            elif isinstance(sa_info, dict) and sa_info.get("type") == "logistic":
                sa_m = RegularizedLogisticModel.from_dict(sa_info["data"])
            else:
                sa_m = RegularizedLogisticModel.from_dict(sa_info)
            folds.append(
                CleanSlimFoldModel(
                    fold=f,
                    u_phys_booster=lgb.Booster(model_file=str(d / f"fold{f}_u_phys.txt")),
                    u_full_booster=lgb.Booster(model_file=str(d / f"fold{f}_u_full.txt")),
                    u_nondb_sa_booster=lgb.Booster(model_file=str(d / f"fold{f}_u_nondb_sa.txt")),
                    fit_gate_model=fg_m,
                    db_absent_model=RegularizedLogisticModel.from_dict(fm["db_absent_model"]),
                    sa_arbiter_model=sa_m,
                    sa_logit_shift=float(fm["sa_logit_shift"]),
                    sa_temp_db=float(fm["sa_temp_db"]),
                    sa_temp_nd=float(fm["sa_temp_nd"]),
                    phys_feat_names=tuple(fm["phys_feat_names"]),
                    full_feat_names=tuple(fm["full_feat_names"]),
                    nondb_feat_names=tuple(fm["nondb_feat_names"]),
                )
            )
        return cls(cfg, folds)
