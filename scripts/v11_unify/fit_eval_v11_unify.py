"""Fit & evaluate `v11-Unify` (Modern v11 Physics Engines + C3-Safe Full-`slot_fill` `Arm1 + Arm2CrossChannelInterleave`).

Strict compliance:
  - ZERO sealed H2 access (every path guarded by `check_unsealed`),
  - ZERO NIST, ZERO `pc_sids`, ZERO DB popularity priors (`assert_no_forbidden_features`),
  - Low-DOF (`~25–35` params), L2-regularized, monotone-constrained fit strictly via
    5-fold family-grouped OOF CV on `W1 ALL` (`2,736q`: `C1+C2+C3`),
  - Zero-fit evaluation on `H1` (`154q`, `0%-CE` Orbitrap), `NP500` (`500q` overall +
    `[M+Na]+` `n=174`, `has_negative=True` `n=136`, `ce_present=False` `n=320`, `ce_present=True` `n=180`),
    and `SwapGuard` (`NP500-perm`: `perm <= 0.100, med_rho <= 0.250`),
  - Exact 5,000-draw paired family-cluster bootstraps vs deployed `v8-release` (`0.526` LB) AND `v7-fix` (`0.518` LB).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    SWAPGUARD_PERM_CAP,
    SWAPGUARD_RHO_CAP,
    EnginePlugin,
    UnifiedPanel,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from casmi.v10_native.serve import combine_specuni_ensemble  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V8_E0_DIR = check_unsealed(DATA / "tmp/v8_release_20261129/ablations/e0_all3_fast_lean")

SEV2_6M_NAMES: tuple[str, ...] = (
    "v26_physics_sev2_pf3",
    "data10x_v1_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
    "v7_arch_sev2_pf3",
    "data10x_v3_sev2_pf3",
    "v21_zeroce_peakduel_sev2_pf3",
)
SEV2_5M_V28_NAMES: tuple[str, ...] = (
    "v26_physics_sev2_pf3",
    "data10x_v1_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
    "v7_arch_sev2_pf3",
    "data10x_v3_sev2_pf3",
    "v28_scratch_v26_sev2_pf3",
)
SEV2_7M_NAMES: tuple[str, ...] = (
    "v26_physics_sev2_pf3",
    "data10x_v1_sev2_pf3",
    "v25_freshtrunk_sev2_pf3",
    "v7_arch_sev2_pf3",
    "data10x_v3_sev2_pf3",
    "v21_zeroce_peakduel_sev2_pf3",
    "v28_scratch_v26_sev2_pf3",
)


@dataclass(frozen=True)
class ArmSpec:
    name: str
    desc: str
    specuni_tag: str  # "6m", "5m_v28", or "7m"
    engine_cols: tuple[str, ...]
    formula_local_cols: tuple[str, ...]
    w_su_inv_ortho: float
    cross_formula_member: bool
    fit_hyp_fh: bool
    include_fh_hm_gap: bool
    use_e2e_p_absent: bool = False
    l2_arm1: float = 0.05
    l2_phys: float = 0.35
    min_weight_share: float = 0.08
    fixed_phys_weights: tuple[float, ...] | None = None
    align_partial_coverage: bool = True
    arm2_feature_names: tuple[str, ...] | None = None
    c3_absence_damping: float = 1.0
    top_k_sd: int | None = 25
    use_post_slotfill_h1_rel: bool = False
    additive_phys: bool = False
    score_written_hyp_phys: bool = False
    member_gap_col: str = "s"
    fit_arm1_disjoint: bool = False
    extra_plugin_cols: tuple[str, ...] = ()


def _load_per_model_npz(path: Path) -> dict[str, dict[str, np.ndarray]]:
    npz = np.load(check_unsealed(path), allow_pickle=True)
    names = [str(x) for x in npz["ckpt_names"].tolist()]
    out: dict[str, dict[str, np.ndarray]] = {}
    for idx, nm in enumerate(names):
        d: dict[str, np.ndarray] = {}
        for fld in ("rag", "norag", "fwd", "p_absent"):
            for k in (f"m{idx}__{fld}", f"m{idx}_{fld}"):
                if k in npz:
                    d[fld] = np.asarray(npz[k], dtype=np.float64)
                    break
        out[nm] = d
    return out


def _combine_specuni_from_per_model(
    per_model: dict[str, dict[str, np.ndarray]],
    wanted_names: tuple[str, ...],
    group_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    missing = [nm for nm in wanted_names if nm not in per_model]
    if missing:
        raise KeyError(f"Missing SpecUni models in per_model cache: {missing}")
    per_rag = [per_model[nm]["rag"] for nm in wanted_names]
    per_norag = [per_model[nm]["norag"] for nm in wanted_names]
    per_fwd = [per_model[nm]["fwd"] for nm in wanted_names]
    per_pabs = [per_model[nm]["p_absent"] for nm in wanted_names]
    out_rag, out_norag, out_fwd, out_pabs = combine_specuni_ensemble(
        per_rag,
        per_norag,
        per_fwd,
        per_pabs,
        group_ids,
        mode="global_sd",
        rag_delta_cap=None,
        rag_delta_floor=None,
    )
    return {
        "rag": out_rag,
        "norag": out_norag,
        "fwd": out_fwd,
        "p_absent": out_pabs,
    }


def _load_specuni_panel_df(
    cache_dir: Path,
    panel: str,
    wanted_names: tuple[str, ...],
    *,
    v28_dir: Path | None = None,
) -> pl.DataFrame:
    """Assemble `(qid, ik14, specuni_rag, specuni_norag, specuni_fwd, specuni_p_absent)` for panel."""
    if panel == "w1":
        k96_dir = cache_dir / "su7m_w1_k96"
        if (k96_dir / "per_model.npz").is_file() and (k96_dir / "cands_keys.parquet").is_file():
            keys_df = pl.read_parquet(check_unsealed(k96_dir / "cands_keys.parquet")).with_columns(
                pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
            )
            pm = _load_per_model_npz(k96_dir / "per_model.npz")
            comb = _combine_specuni_from_per_model(pm, wanted_names, keys_df["qid"].to_numpy())
            return (
                keys_df.select("qid", "ik14")
                .with_columns(
                    pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
                    pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
                    pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
                    pl.Series("specuni_p_absent", comb["p_absent"], dtype=pl.Float64),
                )
                .group_by(["qid", "ik14"])
                .agg(
                    pl.col("specuni_rag").max(),
                    pl.col("specuni_norag").max(),
                    pl.col("specuni_fwd").max(),
                    pl.col("specuni_p_absent").mean(),
                )
            )
        base_dir = check_unsealed(cache_dir / "su6m_w1/w1")
        keys_df = pl.read_parquet(base_dir / "cands_keys.parquet")
        lists = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet"),
            columns=["bag_id", "qid", "ik14", "row"],
        )
        if lists.height != keys_df.height:
            raise ValueError(f"W1 lists_s3 height {lists.height} != cands_keys {keys_df.height}")
        pm = _load_per_model_npz(base_dir / "per_model.npz")
        if v28_dir is not None:
            for cand_p in (v28_dir / "w1/per_model.npz", cache_dir / "su1m_v28_w1/w1/per_model.npz"):
                if cand_p.is_file():
                    pm.update(_load_per_model_npz(cand_p))
                    break
        gids = lists["bag_id"].to_numpy()
        comb = _combine_specuni_from_per_model(pm, wanted_names, gids)
        return (
            lists.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .with_columns(
                pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
                pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
                pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
                pl.Series("specuni_p_absent", comb["p_absent"], dtype=pl.Float64),
            )
            .group_by(["qid", "ik14"])
            .agg(
                pl.col("specuni_rag").max(),
                pl.col("specuni_norag").max(),
                pl.col("specuni_fwd").max(),
                pl.col("specuni_p_absent").mean(),
            )
        )

    sub_name = "h1" if panel == "h1" else "np500"
    base_dir = check_unsealed(cache_dir / f"su6m_{sub_name}/{sub_name}")
    slate = pl.read_parquet(base_dir / "scored_slate.parquet", columns=["qid", "ik14"]).with_columns(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    pm = _load_per_model_npz(base_dir / "per_model.npz")
    if v28_dir is not None and (v28_dir / f"{sub_name}/per_model.npz").is_file():
        v28_slate = pl.read_parquet(v28_dir / f"{sub_name}/scored_slate.parquet", columns=["qid", "ik14"]).with_columns(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        v28_pm = _load_per_model_npz(v28_dir / f"{sub_name}/per_model.npz")
        if v28_slate.equals(slate):
            pm.update(v28_pm)
        else:
            # Align by (qid, ik14) if row order differs
            for nm, d in v28_pm.items():
                tmp = v28_slate.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in d.items()])
                al = slate.join(tmp, on=["qid", "ik14"], how="left", maintain_order="left")
                pm[nm] = {f: al[f].fill_null(np.nan).to_numpy() for f in d}
    comb = _combine_specuni_from_per_model(pm, wanted_names, slate["qid"].to_numpy())
    return (
        slate.with_columns(
            pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
            pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
            pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
            pl.Series("specuni_p_absent", comb["p_absent"], dtype=pl.Float64),
        )
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("specuni_rag").max(),
            pl.col("specuni_norag").max(),
            pl.col("specuni_fwd").max(),
            pl.col("specuni_p_absent").mean(),
        )
    )


def _load_swapguard_specuni(
    cache_dir: Path,
    split: str,
    *,
    specuni_tag: str = "6m",
    v28_dir: Path | None = None,
) -> pl.DataFrame:
    """Load pure-physics SwapGuard SpecUni (`specuni_norag` [+ `specuni_fwd` if saved])."""
    sg_dir = check_unsealed(cache_dir / "su3m_sg/swapguard")
    pq_name = "np500_table_k64.parquet" if split == "right" else "np500_table_perm_k64.parquet"
    pm_name = "per_model_table.npz" if split == "right" else "per_model_table_perm.npz"
    df = pl.read_parquet(sg_dir / pq_name).with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
    pm_p = sg_dir / pm_name
    if not pm_p.is_file():
        return df.select("qid", "ik14", pl.col("specuni_norag").cast(pl.Float64))
    pm = _load_per_model_npz(pm_p)
    wanted: tuple[str, ...] = ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3")
    if specuni_tag in ("5m_v28", "7m") and v28_dir is not None and (v28_dir / f"swapguard/{pm_name}").is_file():
        v28_df = pl.read_parquet(v28_dir / f"swapguard/{pq_name}", columns=["qid", "ik14"]).with_columns(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        v28_pm = _load_per_model_npz(v28_dir / f"swapguard/{pm_name}")
        if v28_df.equals(df.select("qid", "ik14")):
            pm.update(v28_pm)
        else:
            for nm, d in v28_pm.items():
                tmp = v28_df.with_columns([pl.Series(f, arr, dtype=pl.Float64) for f, arr in d.items()])
                al = df.select("qid", "ik14").join(tmp, on=["qid", "ik14"], how="left", maintain_order="left")
                pm[nm] = {f: al[f].fill_null(np.nan).to_numpy() for f in d}
        if specuni_tag == "7m":
            wanted = (
                "v26_physics_sev2_pf3",
                "data10x_v1_sev2_pf3",
                "v21_zeroce_peakduel_sev2_pf3",
                "v28_scratch_v26_sev2_pf3",
            )
        else:
            wanted = ("v26_physics_sev2_pf3", "data10x_v1_sev2_pf3", "v28_scratch_v26_sev2_pf3")
    comb = _combine_specuni_from_per_model(pm, wanted, df["qid"].to_numpy())
    return df.select("qid", "ik14").with_columns(
        pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
        pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
    )


def _v8_e0_plugins(panel: str) -> list[EnginePlugin]:
    """Exact plugin list reproducing deployed `v8-release` (`e0_all3_fast_lean`, 0.526 LB)."""
    if panel == "h1":
        return [
            EnginePlugin(
                "fwd40_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/h1-k128.parquet",),
                {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/h1-k128.parquet",),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_tta",
                (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/h1-k128.parquet",),
                {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
            EnginePlugin(
                "tc_tta",
                (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/h1-k128.parquet",),
                {"tc_tta_rag": "tc_tta_rag", "tc_tta_stock": "tc_tta_stock"},
                replace_existing=True,
            ),
        ]
    if panel == "np500":
        return [
            EnginePlugin(
                "np500_top64_fwd40",
                (DATA / "tmp/v8_unify_20261129/np500_top64/forward_v4_0.parquet",),
                {"forward_v3_ll": "fwd40_ll", "unmatched_sum": "fwd40_unm_sum"},
            ),
            EnginePlugin(
                "np500_top64_tc",
                (DATA / "tmp/v8_unify_20261129/np500_top64/treecross_rag.parquet",),
                {"treecross_rag": "tc_rag", "tc_rag_score": "tc_rag", "tc_score": "tc_rag"},
            ),
            EnginePlugin(
                "fwd40_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/np500-k128.parquet",),
                {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-k128.parquet",),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_tta",
                (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-k128.parquet",),
                {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
            EnginePlugin(
                "tc_tta",
                (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/np500-k128.parquet",),
                {"tc_tta_rag": "tc_tta_rag", "tc_tta_stock": "tc_tta_stock"},
                replace_existing=True,
            ),
        ]
    raise ValueError(panel)


def _v11_plugins(cache_dir: Path, panel: str) -> list[EnginePlugin]:
    """Attach v11 engines (`TC-v3`, `Forward-v5`, `Forward-v4.5`, `E2E-v2`) onto panel (prefers W1 K=96 + E2E-v2 caches)."""
    fwd5_v8 = DATA / f"tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/{panel}.parquet"
    if panel == "w1":
        tc_cands = tuple(p for p in (cache_dir / "tcv3_w1_k96.parquet", cache_dir / "tcv3_w1.parquet") if p.is_file())
        f5_cands = tuple(p for p in (cache_dir / "fwd5_w1_k96.parquet", fwd5_v8) if p.is_file())
        f45_cands = tuple(
            p
            for p in (
                cache_dir / "fwd45_w1_k96.parquet",
                DATA / "tmp/v8_release_20261129/export/forward_tta/v45/w1.parquet",
                DATA / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/w1.parquet",
            )
            if p.is_file()
        )
        e2e_cands = tuple(
            p
            for p in (
                cache_dir / "e2ev2_w1_k96.parquet",
                DATA / "tmp/e2e_tta_20261129/export/e2e_tta/w1.parquet",
            )
            if p.is_file()
        )
        return [
            EnginePlugin(
                "tcv3",
                tc_cands,
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag", "c1_prob": "c1_prob"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd5",
                f5_cands,
                {"fwd5_bilat": "fwd5_bilat", "fwd5_ll": "fwd5_ll", "fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45",
                f45_cands,
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll", "forward_v3_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2",
                e2e_cands,
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent", "score_fast": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
    if panel == "h1":
        e2e_cands = tuple(
            p
            for p in (
                cache_dir / "e2ev2_h1.parquet",
                DATA / "tmp/e2e_tta_20261129/export/e2e_tta/h1-k128.parquet",
            )
            if p.is_file()
        )
        return [
            EnginePlugin(
                "tcv3",
                (cache_dir / "tcv3_h1.parquet",),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag", "c1_prob": "c1_prob"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd5",
                (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/live_fp16/h1_fwd5.parquet", fwd5_v8),
                {"fwd5_tta": "fwd5_bilat", "fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45",
                (
                    cache_dir / "fwd45_h1.parquet",
                    DATA / "tmp/v8_release_20261129/export/forward_tta/v45/h1-k128.parquet",
                ),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2",
                e2e_cands,
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent", "score_fast": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
    if panel == "np500":
        e2e_cands = tuple(
            p
            for p in (
                cache_dir / "e2ev2_np500.parquet",
                DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-k128.parquet",
            )
            if p.is_file()
        )
        return [
            EnginePlugin(
                "tcv3",
                (cache_dir / "tcv3_np500.parquet",),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag", "c1_prob": "c1_prob"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd5",
                (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/live_fp16/np500_fwd5.parquet", fwd5_v8),
                {"fwd5_tta": "fwd5_bilat", "fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45",
                (
                    cache_dir / "fwd45_np500.parquet",
                    DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-k128.parquet",
                ),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2",
                e2e_cands,
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent", "score_fast": "e2e_score", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
    raise ValueError(panel)


def _attach_fh_and_specuni(
    slots: pl.DataFrame,
    fh_path: Path,
    su_df: pl.DataFrame,
) -> pl.DataFrame:
    fh = (
        pl.read_parquet(check_unsealed(fh_path))
        .select(pl.col("qid").cast(pl.Int64), "formula", pl.col("fh_logp").cast(pl.Float64), pl.col("fh_prob").cast(pl.Float64))
        .unique(["qid", "formula"])
    )
    out = slots
    drop_cols = [c for c in ("fh_logp", "fh_prob", "specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent") if c in out.columns]
    if drop_cols:
        out = out.drop(drop_cols)
    out = out.join(fh, on=["qid", "formula"], how="left", maintain_order="left")
    out = out.join(su_df, on=["qid", "ik14"], how="left", validate="m:1", maintain_order="left")
    return out


def _build_truth_mask(slots: pl.DataFrame, owners: pl.DataFrame, key_map: dict[str, str], workers: int) -> tuple[np.ndarray, dict[str, str]]:
    """Fast exact truth mask via `casmi.chem.keys_sharing` (avoids RDKit on 1M+ non-matching tail rows)."""
    from casmi.chem import keys_sharing
    from scripts.specworld.formula_picker_panels import W1_LEDGER

    drawings = pl.read_parquet(check_unsealed(DATA / W1_LEDGER), columns=["qid", "truth_key", "truth_smiles"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    owners_t = owners.select("qid", "truth_key").join(drawings, on=["qid", "truth_key"], how="left")
    keys = keys_sharing(
        slots["smiles"],
        owners_t["truth_smiles"],
        workers,
        groups=slots["qid"],
        target_groups=owners_t["qid"],
    )
    mk = pl.Series(np.char.decode(keys, "ascii"))
    joined = slots.select("qid").with_columns(__mk=mk).join(
        owners.select("qid", "truth_key"), on="qid", how="left", maintain_order="left"
    )
    return (joined["__mk"] == joined["truth_key"]).fill_null(False).to_numpy().astype(bool), key_map


def _load_np500_strata(owners: pl.DataFrame) -> dict[str, np.ndarray]:
    """Compute exact boolean masks for NP500 strata (`has_na`, `has_negative`, `ce_present`)."""
    qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    adducts = st.meta["adduct"].to_list()
    modes = st.meta["mode"].to_list()
    ce_arr = st.ce
    q_to_flags: dict[int, tuple[bool, bool, bool]] = {}
    for qid, sps in qdf.select("qid", "spectra").iter_rows():
        has_na = any("Na" in str(adducts[s]) for s in sps)
        has_neg = any(str(modes[s]).lower().startswith("neg") for s in sps)
        ce_pres = any(np.isfinite(ce_arr[s]).any() and (np.nan_to_num(ce_arr[s], nan=0.0) > 0).any() for s in sps)
        q_to_flags[int(qid)] = (has_na, has_neg, ce_pres)
    qids = owners["qid"].to_list()
    na_m = np.array([q_to_flags[int(q)][0] for q in qids], dtype=bool)
    neg_m = np.array([q_to_flags[int(q)][1] for q in qids], dtype=bool)
    ce_m = np.array([q_to_flags[int(q)][2] for q in qids], dtype=bool)
    return {
        "has_na": na_m,
        "has_negative": neg_m,
        "ce_absent": ~ce_m,
        "ce_present": ce_m,
    }


def _eval_swapguard(
    phys_model: PurePhysicsModel,
    sg_right: pl.DataFrame,
    sg_perm: pl.DataFrame,
) -> dict:
    """Evaluate exact NP500-table SwapGuard (right MRR, perm MRR <= 0.100, median_rho <= 0.250)."""
    sc_r = phys_model.score(sg_right, group=("qid",))
    sc_p = phys_model.score(sg_perm, group=("qid",))

    def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
        sub = df.select("qid", "ik14", "is_true").with_columns(pl.Series("__sc", sc).fill_nan(None))
        ranked = (
            sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("rk").min().alias("rk"))
        )
        n_q = int(df["qid"].n_unique())
        return float((1.0 / ranked["rk"].to_numpy()).sum() / max(1, n_q))

    right_mrr = _mrr(sg_right, sc_r)
    perm_mrr = _mrr(sg_perm, sc_p)

    # Per-query Spearman correlation between right and perm scores across shared (qid, ik14)
    j = (
        sg_right.select("qid", "ik14")
        .with_columns(pl.Series("sr", sc_r))
        .join(sg_perm.select("qid", "ik14").with_columns(pl.Series("sp", sc_p)), on=["qid", "ik14"], how="inner")
    )
    rhos: list[float] = []
    for _, grp in j.group_by("qid"):
        a = grp["sr"].to_numpy()
        b = grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    gate_pass = bool(perm_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP)
    return {
        "right_mrr": round(right_mrr, 5),
        "perm_mrr": round(perm_mrr, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": gate_pass,
    }


def _c3_hyp_diagnostics(slots: pl.DataFrame, scores: np.ndarray, owners: pl.DataFrame, q_pi: pl.DataFrame) -> dict:
    """Measure C3 hypothesis health: hyp@1(C3), hyp@5(C3), and pi quantiles."""
    c3_qids = set(owners.filter(pl.col("cls") == "C3")["qid"].to_list())
    sub = (
        slots.select("qid", "ik14", "hyp")
        .with_columns(pl.Series("__sc", np.asarray(scores, dtype=np.float64)).fill_nan(None))
        .filter(pl.col("qid").is_in(list(c3_qids)))
        .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(5)
        .group_by("qid")
        .agg(
            hyp1=pl.col("hyp").first(),
            hyp5=pl.col("hyp").any(),
        )
    )
    pi_vals = q_pi["pi"].to_numpy()
    return {
        "c3_queries": int(sub.height),
        "hyp_at_1_c3": round(float(sub["hyp1"].mean()), 4),
        "hyp_at_5_c3": round(float(sub["hyp5"].mean()), 4),
        "pi_p10": round(float(np.quantile(pi_vals, 0.10)), 4),
        "pi_p50": round(float(np.quantile(pi_vals, 0.50)), 4),
        "pi_p90": round(float(np.quantile(pi_vals, 0.90)), 4),
        "pi_mean": round(float(np.mean(pi_vals)), 4),
    }


def _fit_one_bundle(
    train_slots: pl.DataFrame,
    train_truth: np.ndarray,
    train_owners: pl.DataFrame,
    sf_weights: slotfill.Weights,
    spec: ArmSpec,
) -> UnifiedBundle:
    """Fit PurePhysics -> Arm1 -> Arm2 strictly on training rows."""
    if spec.fixed_phys_weights is not None:
        phys = PurePhysicsModel(
            engine_cols=spec.engine_cols,
            weights=spec.fixed_phys_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=spec.w_su_inv_ortho,
            formula_local_cols=spec.formula_local_cols,
            align_partial_coverage=spec.align_partial_coverage,
        )
    else:
        disj_qids = set(train_owners.filter("is_disjoint")["qid"].to_list())
        disj_mask = train_slots["qid"].is_in(list(disj_qids)).to_numpy() & (~train_slots["written"]).to_numpy()
        disj_df = train_slots.filter(pl.Series(disj_mask))
        disj_t = train_truth[disj_mask]
        phys = PurePhysicsModel.fit(
            disj_df,
            disj_t,
            engine_cols=spec.engine_cols,
            group=("qid", "formula"),
            alpha_bilat=1.0,
            l2=spec.l2_phys,
            min_weight_share=spec.min_weight_share,
            w_su_inv_ortho=spec.w_su_inv_ortho,
            formula_local_cols=spec.formula_local_cols,
        )
    if spec.fit_arm1_disjoint and "is_disjoint" in train_owners.columns:
        a1_owners = train_owners.filter("is_disjoint")
        a1_qids = set(a1_owners["qid"].to_list())
        a1_m = train_slots["qid"].is_in(list(a1_qids)).to_numpy()
        a1_slots = train_slots.filter(pl.Series(a1_m))
        a1_truth = train_truth[a1_m]
    else:
        a1_owners = train_owners
        a1_slots = train_slots
        a1_truth = train_truth
    arm1 = Arm1WithinFormulaModel.fit(
        a1_slots,
        a1_truth,
        a1_owners,
        physics_model=phys,
        slotfill_weights=sf_weights,
        extra_plugin_cols=spec.extra_plugin_cols,
        l2=spec.l2_arm1,
        use_class_weights=True,
        fit_hyp_upgrade=True,
        cross_formula_member=spec.cross_formula_member,
        fit_hyp_fh=spec.fit_hyp_fh,
        null_safe_f0=True,
        additive_phys=spec.additive_phys,
        score_written_hyp_phys=spec.score_written_hyp_phys,
    )
    mod, sc1b, hyp_m, _ = arm1.apply_to_slots(
        train_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    mod_a2 = mod if spec.use_e2e_p_absent else (mod.drop("e2e_p_absent") if "e2e_p_absent" in mod.columns else mod)
    arm2 = Arm2CrossChannelInterleave.fit(
        mod_a2,
        sc1b,
        hyp_m,
        train_truth,
        train_owners,
        include_fh_hm_gap=spec.include_fh_hm_gap,
        use_post_slotfill_h1_rel=spec.use_post_slotfill_h1_rel,
        pi_feature_names=spec.arm2_feature_names,
        c3_absence_damping=spec.c3_absence_damping,
        top_k_sd=spec.top_k_sd,
        member_gap_col=spec.member_gap_col,
    )
    return UnifiedBundle(
        version=f"v11-unify-{spec.name}",
        pure_physics=phys,
        arm1_within_formula=arm1,
        arm2_cross_channel=arm2,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
    )


def _score_with_bundle(
    slots: pl.DataFrame,
    bundle: UnifiedBundle,
    sf_weights: slotfill.Weights,
    *,
    use_e2e_p_absent: bool,
) -> tuple[np.ndarray, pl.DataFrame, dict]:
    mod, sc1b, hyp_m, diag = bundle.arm1_within_formula.apply_to_slots(
        slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True
    )
    mod_a2 = mod if use_e2e_p_absent else (mod.drop("e2e_p_absent") if "e2e_p_absent" in mod.columns else mod)
    sc2, q_pi = bundle.arm2_cross_channel.score(mod_a2, sc1b, hyp_m)
    return sc2, q_pi, {**diag, "pi_p50": float(q_pi["pi"].quantile(0.50))}


def _evaluate_arm(
    spec: ArmSpec,
    w1_panel: UnifiedPanel,
    w1_truth: np.ndarray,
    w1_folds: np.ndarray,
    h1_panel: UnifiedPanel,
    np_panel: UnifiedPanel,
    np_strata: dict[str, np.ndarray],
    sg_right: pl.DataFrame,
    sg_perm: pl.DataFrame,
    sf_weights: slotfill.Weights,
    baselines: dict[str, dict[str, np.ndarray]],
    key_map: dict[str, str],
    workers: int,
) -> tuple[dict, UnifiedBundle, dict[str, str]]:
    t0 = time.monotonic()
    w1_slots = w1_panel.slots
    w1_owners = w1_panel.owners
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    row_folds = np.array([q_to_fold[int(q)] for q in w1_slots["qid"].to_list()], dtype=np.int32)

    oof_scores = np.full(w1_slots.height, np.nan, dtype=np.float64)
    oof_pi_parts: list[pl.DataFrame] = []
    fold_params: list[dict] = []

    for f in range(5):
        tr_m = row_folds != f
        va_m = row_folds == f
        tr_q = w1_owners.filter(pl.Series(w1_folds != f))
        tr_slots = w1_slots.filter(pl.Series(tr_m))
        va_slots = w1_slots.filter(pl.Series(va_m))
        bundle_f = _fit_one_bundle(tr_slots, w1_truth[tr_m], tr_q, sf_weights, spec)
        sc_va, q_pi_va, _ = _score_with_bundle(va_slots, bundle_f, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
        oof_scores[va_m] = sc_va
        oof_pi_parts.append(q_pi_va)
        fold_params.append({
            "fold": f,
            "phys_w": [round(x, 4) for x in bundle_f.pure_physics.weights],
            "w_phys": round(bundle_f.arm1_within_formula.w_phys, 4),
            "w_phys_q": round(bundle_f.arm1_within_formula.w_phys_q, 4),
            "w_f0_m": round(bundle_f.arm1_within_formula.w_f0_m, 4),
            "w_fh_m": round(bundle_f.arm1_within_formula.w_fh_m, 4),
            "w_c2_lo": round(bundle_f.arm1_within_formula.w_c2_lo, 4),
            "w_c2_hi": round(bundle_f.arm1_within_formula.w_c2_hi, 4),
            "hyp_fh": round(bundle_f.arm1_within_formula.hyp_fh_weight, 4),
            "pi_bias": round(bundle_f.arm2_cross_channel.pi_bias, 4),
        })

    oof_pi = pl.concat(oof_pi_parts).sort("qid")
    w1_issued, key_map = issue_top25_from_scores(w1_slots, oof_scores, key_map, workers=workers)
    w1_rr, _, key_map = eval_issued_rr(w1_issued, w1_owners, key_map, workers=workers)
    c3_diag = _c3_hyp_diagnostics(w1_slots, oof_scores, w1_owners, oof_pi)

    # Full-W1 fit for zero-shot H1, NP500, SwapGuard & production bundle export
    full_bundle = _fit_one_bundle(w1_slots, w1_truth, w1_owners, sf_weights, spec)
    h1_sc, h1_pi, h1_diag = _score_with_bundle(h1_panel.slots, full_bundle, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
    h1_iss, key_map = issue_top25_from_scores(h1_panel.slots, h1_sc, key_map, workers=workers)
    h1_rr, _, key_map = eval_issued_rr(h1_iss, h1_panel.owners, key_map, workers=workers)

    np_sc, np_pi, np_diag = _score_with_bundle(np_panel.slots, full_bundle, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
    np_iss, key_map = issue_top25_from_scores(np_panel.slots, np_sc, key_map, workers=workers)
    np_rr, _, key_map = eval_issued_rr(np_iss, np_panel.owners, key_map, workers=workers)

    sg_res = _eval_swapguard(full_bundle.pure_physics, sg_right, sg_perm)

    # Paired 5,000-draw family-cluster bootstraps vs deployed v8-release (0.526 LB) & v7-fix (0.518 LB)
    w1_fam = w1_owners["family"].to_numpy()
    h1_fam = h1_panel.owners["family"].to_numpy()
    np_fam = np_panel.owners["family"].to_numpy()

    def _boot_slices(base_rr: np.ndarray, arm_rr: np.ndarray, fam: np.ndarray, owners_df: pl.DataFrame) -> dict:
        out: dict[str, dict] = {
            "all": paired_family_bootstrap(base_rr, arm_rr, fam, draws=5000, seed=0),
        }
        if "cls" in owners_df.columns:
            cls_arr = owners_df["cls"].to_numpy()
            for c in ("C1", "C2", "C3"):
                m = cls_arr == c
                if m.any():
                    out[c] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=1)
        if "is_disjoint" in owners_df.columns:
            m = owners_df["is_disjoint"].to_numpy().astype(bool)
            out["disjoint"] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=2)
        if "pool" in owners_df.columns:
            m = (owners_df["pool"] == "np").to_numpy()
            if m.any():
                out["envnp"] = paired_family_bootstrap(base_rr[m], arm_rr[m], fam[m], draws=5000, seed=3)
        if "weight" in owners_df.columns:
            bw = owners_df["weight"].to_numpy().astype(np.float64)
            out["board_weighted"] = paired_family_bootstrap(base_rr, arm_rr, fam, weights=bw, draws=5000, seed=4)
        return out

    np_strata_vs_v8 = {
        k: paired_family_bootstrap(baselines["np500"]["v8"][m], np_rr[m], np_fam[m], draws=5000, seed=10)
        for k, m in np_strata.items()
    }
    np_strata_vs_v7 = {
        k: paired_family_bootstrap(baselines["np500"]["v7"][m], np_rr[m], np_fam[m], draws=5000, seed=11)
        for k, m in np_strata.items()
    }

    report = {
        "arm": spec.name,
        "desc": spec.desc,
        "specuni_tag": spec.specuni_tag,
        "cross_formula_member": spec.cross_formula_member,
        "use_e2e_p_absent": spec.use_e2e_p_absent,
        "wall_s": round(time.monotonic() - t0, 2),
        "w1_oof_vs_v8": _boot_slices(baselines["w1"]["v8"], w1_rr, w1_fam, w1_owners),
        "w1_oof_vs_v7": _boot_slices(baselines["w1"]["v7"], w1_rr, w1_fam, w1_owners),
        "w1_c3_diag": c3_diag,
        "h1_vs_v8": paired_family_bootstrap(baselines["h1"]["v8"], h1_rr, h1_fam, draws=5000, seed=20),
        "h1_vs_v7": paired_family_bootstrap(baselines["h1"]["v7"], h1_rr, h1_fam, draws=5000, seed=21),
        "h1_diag": {**h1_diag, "pi_p50": round(float(h1_pi["pi"].quantile(0.50)), 4)},
        "np500_vs_v8": paired_family_bootstrap(baselines["np500"]["v8"], np_rr, np_fam, draws=5000, seed=30),
        "np500_vs_v7": paired_family_bootstrap(baselines["np500"]["v7"], np_rr, np_fam, draws=5000, seed=31),
        "np500_strata_vs_v8": np_strata_vs_v8,
        "np500_strata_vs_v7": np_strata_vs_v7,
        "np500_diag": {**np_diag, "pi_p50": round(float(np_pi["pi"].quantile(0.50)), 4)},
        "swapguard": sg_res,
        "fold_param_stability": fold_params,
        "full_bundle": {
            "version": full_bundle.version,
            "pure_physics": full_bundle.pure_physics.to_dict(),
            "arm1_within_formula": full_bundle.arm1_within_formula.to_dict(),
            "arm2_cross_channel": full_bundle.arm2_cross_channel.to_dict(),
            "slot_fill_weights": full_bundle.slot_fill_weights_rel,
        },
    }
    return report, full_bundle, key_map


def _fmt_boot(d: dict) -> str:
    lo, hi = d["ci95"]
    sig = "*" if lo > 0 else ("-" if hi < 0 else "")
    return f"{d['arm']:.5f} ({d['delta']:+.5f}{sig} [{lo:+.5f},{hi:+.5f}])"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/fit_eval")
    ap.add_argument("--export-bundle", type=Path, default=None, help="Optional path to export winning bundle JSON")
    ap.add_argument("--export-arm", type=str, default=None, help="Arm name to export when --export-bundle is set")
    ap.add_argument("--arms", type=str, default=None, help="Optional comma-separated subset of arm names to run")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))

    t_all = time.monotonic()
    with Scope() as scope:
        print("[1/5] Loading exact v8-release (0.526 LB) & v7-fix (0.518 LB) baselines...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_v8_panel = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_panel = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        # Deployed e0_all3_fast_lean dropped w5_q and fwd44_ll (lean 4-engine bundle)
        for _p in (h1_v8_panel, np_v8_panel):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)

        key_map: dict[str, str] = {}
        # Exact W1 v7-fix and v8-release paired RR from archived e0_all3_fast_lean
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        w1_v8_aligned = w1_base.owners.select("qid").join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")
        w1_rr_v7 = w1_v8_aligned["control_rr"].to_numpy().astype(np.float64)
        w1_rr_v8 = w1_v8_aligned["candidate_rr"].to_numpy().astype(np.float64)

        # Exact H1 & NP500 v7-fix and v8-release paired RR
        h1_rr_v7, _, key_map = eval_issued_rr(h1_v8_panel.base_issued, h1_v8_panel.owners, key_map, workers=args.workers)
        h1_sc_v8, _ = score_bundle(h1_v8_panel.slots, v8_bundle, sf_weights, arm="arm2")
        h1_iss_v8, key_map = issue_top25_from_scores(h1_v8_panel.slots, h1_sc_v8, key_map, workers=args.workers)
        h1_rr_v8, _, key_map = eval_issued_rr(h1_iss_v8, h1_v8_panel.owners, key_map, workers=args.workers)

        np_rr_v7, _, key_map = eval_issued_rr(np_v8_panel.base_issued, np_v8_panel.owners, key_map, workers=args.workers)
        np_sc_v8, _ = score_bundle(np_v8_panel.slots, v8_bundle, sf_weights, arm="arm2")
        np_iss_v8, key_map = issue_top25_from_scores(np_v8_panel.slots, np_sc_v8, key_map, workers=args.workers)
        np_rr_v8, _, key_map = eval_issued_rr(np_iss_v8, np_v8_panel.owners, key_map, workers=args.workers)

        np_strata = _load_np500_strata(np_v8_panel.owners)
        print(
            f"  Verified baselines: W1 v7={w1_rr_v7.mean():.5f} v8={w1_rr_v8.mean():.5f} | "
            f"H1 v7={h1_rr_v7.mean():.5f} v8={h1_rr_v8.mean():.5f} | "
            f"NP500 v7={np_rr_v7.mean():.5f} v8={np_rr_v8.mean():.5f} "
            f"([M+Na]+ v7={np_rr_v7[np_strata['has_na']].mean():.5f} v8={np_rr_v8[np_strata['has_na']].mean():.5f})",
            flush=True,
        )
        del h1_v8_panel, np_v8_panel
        gc.collect()

        baselines = {
            "w1": {"v7": w1_rr_v7, "v8": w1_rr_v8},
            "h1": {"v7": h1_rr_v7, "v8": h1_rr_v8},
            "np500": {"v7": np_rr_v7, "v8": np_rr_v8},
        }

        print("[2/5] Loading v11-Unify panels (TC-v3, Forward-v5, Forward-v4.5, FormulaHead, E2E-TTA)...", flush=True)
        w1_slots_v11, _ = apply_plugins(w1_base.slots, _v11_plugins(args.cache_dir, "w1"))
        w1_base.slots = w1_slots_v11
        w1_truth, key_map = _build_truth_mask(w1_base.slots, w1_base.owners, key_map, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        h1_v11 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        np_v11 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_e2e_r_p = e2e_sg_r if e2e_sg_r.is_file() else (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table-k64.parquet")
        sg_e2e_p_p = e2e_sg_p if e2e_sg_p.is_file() else (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table_perm-k64.parquet")
        sg_right_base, sg_perm_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (sg_e2e_r_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (sg_e2e_p_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        # Attach formula onto SwapGuard tables for formula-local tc_v3_norag
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_right_base = sg_right_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_perm_base = sg_perm_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left")

        v28_dir = args.cache_dir / "su1m_v28"
        has_w1_k96 = (args.cache_dir / "su7m_w1_k96/per_model.npz").is_file()
        has_v28_w1 = has_w1_k96 or (v28_dir / "w1/per_model.npz").is_file() or (args.cache_dir / "su1m_v28_w1/w1/per_model.npz").is_file()
        has_v28 = (
            (v28_dir / "h1/per_model.npz").is_file()
            and (v28_dir / "np500/per_model.npz").is_file()
            and has_v28_w1
        )
        print(f"  W1 K=96 cache active: {has_w1_k96} | v28-ScratchHead1 available across W1/H1/NP500/SG: {has_v28}", flush=True)

        # Build SpecUni ensemble DataFrames per tag
        su_cache: dict[str, dict[str, pl.DataFrame]] = {}
        tags_to_build: list[tuple[str, tuple[str, ...]]] = [("6m", SEV2_6M_NAMES)]
        if has_v28:
            tags_to_build.append(("5m_v28", SEV2_5M_V28_NAMES))
            tags_to_build.append(("7m", SEV2_7M_NAMES))
        for tag, names in tags_to_build:
            use_v28 = tag in ("5m_v28", "7m")
            su_cache[tag] = {
                "w1": _load_specuni_panel_df(args.cache_dir, "w1", names, v28_dir=v28_dir if use_v28 else None),
                "h1": _load_specuni_panel_df(args.cache_dir, "h1", names, v28_dir=v28_dir if use_v28 else None),
                "np500": _load_specuni_panel_df(args.cache_dir, "np500", names, v28_dir=v28_dir if use_v28 else None),
                "sg_r": _load_swapguard_specuni(args.cache_dir, "right", specuni_tag=tag, v28_dir=v28_dir if use_v28 else None),
                "sg_p": _load_swapguard_specuni(args.cache_dir, "perm", specuni_tag=tag, v28_dir=v28_dir if use_v28 else None),
            }

        # SwapGuard-PASS physics consensuses (align_partial_coverage=True):
        #  - Lean: 0.40 SpecUni + 0.15 TC-v3 + 0.45 Fwd-v11 + 0.08 su_inv_ortho
        #  - +E2E-v2: 0.25 SpecUni + 0.25 E2E-v2 + 0.10 TC-v3 + 0.40 Fwd-v11 + 0.05 su_inv_ortho
        lean_engines = ("specuni_eff", "tc_v3_rag_eff", "fwd_v11_family")
        lean_weights = (0.40, 0.15, 0.45)
        e2e_engines = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family")
        e2e_weights = (0.25, 0.25, 0.10, 0.40)

        # Principled domain-invariant Arm2 absence feature sets:
        #  - v11_pure_wf: ZERO-domain-shift physics+slotfill features (NO inc_rank_adv / s2_hm_gap H1 shift!)
        #  - v11_hyb_wf:  Hybrid Stage-A + v11 physics including pq_m1_level (C3vH1=0.743, C3vNP=0.807) & su_m1_level
        #  - v11_pure_cf / v11_hyb_cf: same using u_m1_margin_z for cross-formula member model
        #  - + e2e variants adding ZeroCE-native E2E-v2 e2e_p_absent_c
        v11_pure_wf = (
            "pm_hm_gap",
            "h1_m_level",
            "pq_m1_level",
            "su_m1_level",
            "pq_m1_margin_z",
            "s2_m1_margin_z",
            "c1_m1_prob",
        )
        v11_hyb_wf = (
            "inc_rank_adv",
            "s2_hm_gap",
            "pm_hm_gap",
            "h1_m_level",
            "pq_m1_level",
            "su_m1_level",
            "pq_m1_margin_z",
            "c1_m1_prob",
        )
        v11_pure_cf = (
            "pm_hm_gap",
            "h1_m_level",
            "pq_m1_level",
            "su_m1_level",
            "u_m1_margin_z",
            "pq_m1_margin_z",
            "c1_m1_prob",
        )
        v11_hyb_cf = (
            "inc_rank_adv",
            "s2_hm_gap",
            "pm_hm_gap",
            "h1_m_level",
            "pq_m1_level",
            "su_m1_level",
            "u_m1_margin_z",
            "c1_m1_prob",
        )
        # Drops broken Stage-A `inc_rank_adv` (ungated c2) while keeping `s2_hm_gap` + `pm_hm_gap` + `h1_m_level`!
        v11_nodrift_wf = (
            "s2_hm_gap",
            "pm_hm_gap",
            "h1_m_level",
            "pq_m1_margin_z",
            "s2_m1_margin_z",
            "c1_m1_prob",
        )
        v11_nodrift_cf = (
            "s2_hm_gap",
            "pm_hm_gap",
            "h1_m_level",
            "u_m1_margin_z",
            "pq_m1_margin_z",
            "c1_m1_prob",
        )
        su_primary = "5m_v28" if has_v28 else "6m"
        arms: list[ArmSpec] = [
            # --- GROUP A: Full v11-Unify (+ E2E-v2-10xData-ZeroCE, 5m+v28, c1_prob>=0.80) ---
            ArmSpec(
                name="wf_e2ev2_v28_hyb_d10",
                desc="v11-Unify Full WF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=1.00",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_wf,
                c3_absence_damping=1.00,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="wf_e2ev2_v28_hyb_d80",
                desc="v11-Unify Full WF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_wf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="wf_e2ev2_v28_nodrift_d80",
                desc="v11-Unify Full WF (5m+v28 + E2E-v2) + No-Drift Arm2 (s2_hm_gap+pm_hm_gap, NO inc_rank_adv), d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_nodrift_wf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="wf_e2ev2_v28_pure_d80",
                desc="v11-Unify Full WF (5m+v28 + E2E-v2) + Zero-Shift Pure Arm2 (pm_hm_gap+h1_m_level), d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_pure_wf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="wf_e2ev2_v28_hyb_d90",
                desc="v11-Unify Full WF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=0.90",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_wf,
                c3_absence_damping=0.90,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_v28_hyb_d10",
                desc="v11-Unify Full CF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=1.00",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_cf,
                c3_absence_damping=1.00,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_v28_hyb_d90",
                desc="v11-Unify Full CF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=0.90",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_cf,
                c3_absence_damping=0.90,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_7m_hyb_d10",
                desc="v11-Unify Full CF (SEv2-7m + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=1.00",
                specuni_tag="7m",
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_cf,
                c3_absence_damping=1.00,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_v28_hyb_d80",
                desc="v11-Unify Full CF (5m+v28 + E2E-v2 + C1>=0.80) + Hybrid Arm2, d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_cf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_v28_nodrift_d80",
                desc="v11-Unify Full CF (5m+v28 + E2E-v2 + C1>=0.80) + No-Drift Arm2 (s2_hm_gap+pm_hm_gap), d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_nodrift_cf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_e2ev2_v28_pure_d80",
                desc="v11-Unify Full CF (5m+v28 + E2E-v2 + C1>=0.80) + Zero-Shift Pure Arm2, d=0.80",
                specuni_tag=su_primary,
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_pure_cf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
            # --- GROUP B: Ensemble Size (6m vs 5m+v28 vs 7m) & Lean (No E2E-v2) Anchors ---
            ArmSpec(
                name="wf_e2ev2_6m_hyb_d80",
                desc="v11-Unify Full WF (SEv2-6m + E2E-v2 + C1>=0.80) + Hybrid Arm2, d=0.80",
                specuni_tag="6m",
                engine_cols=e2e_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.05,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=e2e_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_wf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="wf_lean_v28_hyb_d80",
                desc="v11-Unify Lean WF (5m+v28, NO E2E-v2 + C1>=0.80) + Hybrid Arm2, d=0.80",
                specuni_tag=su_primary,
                engine_cols=lean_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.08,
                cross_formula_member=False,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=lean_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_wf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="s",
                extra_plugin_cols=("c1_prob",),
            ),
            ArmSpec(
                name="cf_lean_v28_hyb_d80",
                desc="v11-Unify Lean CF (5m+v28, NO E2E-v2 + C1>=0.80) + Hybrid Arm2, d=0.80",
                specuni_tag=su_primary,
                engine_cols=lean_engines,
                formula_local_cols=(),
                w_su_inv_ortho=0.08,
                cross_formula_member=True,
                fit_hyp_fh=True,
                include_fh_hm_gap=False,
                use_e2e_p_absent=False,
                fixed_phys_weights=lean_weights,
                align_partial_coverage=True,
                arm2_feature_names=v11_hyb_cf,
                c3_absence_damping=0.80,
                top_k_sd=25,
                use_post_slotfill_h1_rel=True,
                additive_phys=True,
                score_written_hyp_phys=True,
                member_gap_col="__u_member",
                extra_plugin_cols=("c1_prob",),
            ),
        ]
        if has_v28:
            arms.extend([
                ArmSpec(
                    name="wf_e2ev2_7m_hyb_d80",
                    desc="v11-Unify Full WF (SEv2-7m + E2E-v2 + C1>=0.80) + Hybrid Arm2, d=0.80",
                    specuni_tag="7m",
                    engine_cols=e2e_engines,
                    formula_local_cols=(),
                    w_su_inv_ortho=0.05,
                    cross_formula_member=False,
                    fit_hyp_fh=True,
                    include_fh_hm_gap=False,
                    use_e2e_p_absent=False,
                    fixed_phys_weights=e2e_weights,
                    align_partial_coverage=True,
                    arm2_feature_names=v11_hyb_wf,
                    c3_absence_damping=0.80,
                    top_k_sd=25,
                    use_post_slotfill_h1_rel=True,
                    additive_phys=True,
                    score_written_hyp_phys=True,
                    member_gap_col="s",
                    extra_plugin_cols=("c1_prob",),
                ),
                ArmSpec(
                    name="cf_e2ev2_7m_nodrift_d80",
                    desc="v11-Unify Full CF (SEv2-7m + E2E-v2 + C1>=0.80) + No-Drift Arm2, d=0.80",
                    specuni_tag="7m",
                    engine_cols=e2e_engines,
                    formula_local_cols=(),
                    w_su_inv_ortho=0.05,
                    cross_formula_member=True,
                    fit_hyp_fh=True,
                    include_fh_hm_gap=False,
                    use_e2e_p_absent=False,
                    fixed_phys_weights=e2e_weights,
                    align_partial_coverage=True,
                    arm2_feature_names=v11_nodrift_cf,
                    c3_absence_damping=0.80,
                    top_k_sd=25,
                    use_post_slotfill_h1_rel=True,
                    additive_phys=True,
                    score_written_hyp_phys=True,
                    member_gap_col="__u_member",
                    extra_plugin_cols=("c1_prob",),
                ),
            ])
        if args.arms:
            wanted_arms = {a.strip() for a in args.arms.split(",") if a.strip()}
            arms = [a for a in arms if a.name in wanted_arms]
            if not arms:
                raise ValueError(f"No matching arms for --arms={args.arms!r}")

        print(f"[3/5] Running 5-fold W1 OOF CV + Zero-Shot Multi-Channel Gate across {len(arms)} arms...", flush=True)
        all_reports: dict[str, dict] = {}
        all_bundles: dict[str, UnifiedBundle] = {}

        for spec in arms:
            su = su_cache[spec.specuni_tag]
            w1_base.slots = _attach_fh_and_specuni(w1_base.slots, args.cache_dir / "fh_w1.parquet", su["w1"])
            h1_v11.slots = _attach_fh_and_specuni(h1_v11.slots, args.cache_dir / "fh_h1.parquet", su["h1"])
            np_v11.slots = _attach_fh_and_specuni(np_v11.slots, args.cache_dir / "fh_np500.parquet", su["np500"])
            sg_r = sg_right_base.join(su["sg_r"], on=["qid", "ik14"], how="left", maintain_order="left")
            sg_p = sg_perm_base.join(su["sg_p"], on=["qid", "ik14"], how="left", maintain_order="left")

            rep, bundle, key_map = _evaluate_arm(
                spec,
                w1_base,
                w1_truth,
                w1_folds,
                h1_v11,
                np_v11,
                np_strata,
                sg_r,
                sg_p,
                sf_weights,
                baselines,
                key_map,
                args.workers,
            )
            all_reports[spec.name] = rep
            all_bundles[spec.name] = bundle
            save_artifact(args.out_dir / f"bundle_{spec.name}.json", rep["full_bundle"])
            w1m = rep["w1_oof_vs_v8"]
            sg = rep["swapguard"]
            c3d = rep["w1_c3_diag"]
            print(
                f"  [{spec.name}] W1={_fmt_boot(w1m['all'])} | C1={w1m['C1']['arm']:.5f} C2={w1m['C2']['arm']:.5f} "
                f"C3={w1m['C3']['arm']:.5f} (hyp@1={c3d['hyp_at_1_c3']:.3f} pi50={c3d['pi_p50']:.3f}) "
                f"EnvNP={w1m['envnp']['arm']:.5f} BW={w1m['board_weighted']['arm']:.5f} | "
                f"H1={_fmt_boot(rep['h1_vs_v8'])} | NP500={_fmt_boot(rep['np500_vs_v8'])} "
                f"[M+Na]+={rep['np500_strata_vs_v8']['has_na']['arm']:.5f} | "
                f"SG={sg['right_mrr']:.5f}/{sg['perm_mrr']:.5f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'}",
                flush=True,
            )

        summary = {
            "wall_s": round(time.monotonic() - t_all, 2),
            "usage": scope.report(),
            "has_v28": has_v28,
            "baselines": {
                "w1_v7": round(float(w1_rr_v7.mean()), 5),
                "w1_v8": round(float(w1_rr_v8.mean()), 5),
                "h1_v7": round(float(h1_rr_v7.mean()), 5),
                "h1_v8": round(float(h1_rr_v8.mean()), 5),
                "np500_v7": round(float(np_rr_v7.mean()), 5),
                "np500_v8": round(float(np_rr_v8.mean()), 5),
                "np500_na_v7": round(float(np_rr_v7[np_strata["has_na"]].mean()), 5),
                "np500_na_v8": round(float(np_rr_v8[np_strata["has_na"]].mean()), 5),
                "np500_neg_v8": round(float(np_rr_v8[np_strata["has_negative"]].mean()), 5),
                "np500_ce0_v8": round(float(np_rr_v8[np_strata["ce_absent"]].mean()), 5),
                "np500_ce1_v8": round(float(np_rr_v8[np_strata["ce_present"]].mean()), 5),
            },
            "arms": all_reports,
        }
        out_json = args.out_dir / "v11_unify_gate_report.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        if args.export_bundle is not None:
            exp_name = args.export_arm or next(iter(all_reports))
            if exp_name not in all_reports:
                raise KeyError(f"--export-arm {exp_name!r} not in evaluated arms: {list(all_reports)}")
            save_artifact(args.export_bundle, all_reports[exp_name]["full_bundle"])
            print(f"[5/5] Exported winning bundle ({exp_name}) to {args.export_bundle}", flush=True)
        print(f"[5/5] Saved full multi-channel gate report to {out_json} in {summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
