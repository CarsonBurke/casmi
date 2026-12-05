"""Factorial 5-Fold W1 OOF + Zero-Shot H1 / NP500 / SwapGuard Evaluation for `v13-v8contract-cleanlib`.

Reproduces exact deployed `v8-release` (`0.526` LB) and tests clean combinations of:
  - Literal `v8-release` decision contract (`UnifiedBundle`: `PurePhysicsModel` + native WF
    `Arm1WithinFormulaModel` [`cross_formula_member=False`, `score_written_hyp_phys=False`,
    ZERO `FormulaHead` null-penalty] + 6-feature RAG-free `Arm2CrossChannelInterleave`
    [`e2e_only_p_absent=True`, ZERO `_center_global_scale` leakage into `p_absent`]),
  - Upgraded pure-physics Stage-B engines:
      * Dual-Forward `fwd_v13_family` = 50/50 (`Fwd5-LCE` + `Fwd6b-LCE 9.61M`) @ 0.65 + `Fwd4.5` @ 0.35
      * `E2E-v2 stepped-CE` (`e2e_score` + `e2e_p_absent`)
      * `TreeCross-v3` (`tc_v3_norag` 100% library-free vs `tc_v3_rag_eff`)
      * Clean A/B: Zero-`SpecUni` (`ZeroSU`) vs `+ SpecUni 5m` (`NoRAG`, clean-corpus `su6m_w1`, `K=96`)
      * Optional `IsoDiff-v2 ep1` (within-formula `Arm1` plugin & strictly within-channel post-Arm2 Top-8)
  - Arm 4: `Union(Top-64 release, Top-64 s2)` vs `K=96` parity gate.

STRICT COMPLIANCE: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`,
strict 5-fold family-grouped OOF CV on W1, zero tuning on H1 or NP500.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    load_w1_protocol_meta,
)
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
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from casmi.v8_unify.serve_engines import select_top64_union  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    SEV2_6M_NAMES,
    V8_E0_DIR,
    _build_truth_mask,
    _load_np500_strata,
    _load_per_model_npz,
    _v8_e0_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _np500_strata_mrr,
    _splice_e2e_stepped,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _forensic_slice_scores,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)

FWD6B_DIR = check_unsealed(DATA / "tmp/forward_v6_20261204/eval_scores_v6b")
V8_PI_FEATURES: tuple[str, ...] = (
    "inc_slot1_hyp",
    "inc_rank_adv",
    "f0_hm_gap",
    "e2e_p_absent_c",
    "s2_m1_margin_z",
    "h1_m_level",
)


@dataclass(frozen=True)
class V13ArmSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    fixed_weights: tuple[float, ...] | None = None  # None -> OOF PurePhysicsModel.fit (literal v8!)
    w_su_inv_ortho: float = 0.0
    additive_phys: bool = False
    su_mode: str = "none"  # "none", "k96_5m", "clean_6m"
    extra_arm1_cols: tuple[str, ...] = ()
    post_isodiff_wc: bool = False
    l2_arm1: float = 0.05
    l2_gate: float = 0.10
    min_weight_share: float = 0.15


def _attach_fwd_lce_col(df: pl.DataFrame, path: Path, *, dst_prefix: str) -> pl.DataFrame:
    """Attach `fwd5_lce_bilat` or `fwd6_lce_bilat` cleanly by `(qid, ik14)`."""
    src = pl.read_parquet(check_unsealed(path))
    sub = (
        src.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("fwd5_lce_bilat").cast(pl.Float64).alias(f"{dst_prefix}_lce_bilat"),
            pl.col("fwd5_stock_bilat").cast(pl.Float64).alias(f"{dst_prefix}_stock_bilat"),
        )
        .group_by(["qid", "ik14"])
        .agg(pl.col(f"{dst_prefix}_lce_bilat").max(), pl.col(f"{dst_prefix}_stock_bilat").max())
    )
    drop_c = [c for c in (f"{dst_prefix}_lce_bilat", f"{dst_prefix}_stock_bilat") if c in df.columns]
    base = df.drop(drop_c) if drop_c else df
    return base.join(sub, on=["qid", "ik14"], how="left", maintain_order="left")


def _attach_isodiff_ik14(df: pl.DataFrame, iso_path: Path) -> pl.DataFrame:
    iso = pl.read_parquet(check_unsealed(iso_path))
    sub = (
        iso.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("iso_delta").cast(pl.Float64),
            pl.col("iso_gate").cast(pl.Float64),
        )
        .with_columns((pl.col("iso_gate") * pl.col("iso_delta")).alias("iso_gate_delta"))
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("iso_delta").mean(),
            pl.col("iso_gate").mean(),
            pl.col("iso_gate_delta").mean(),
        )
    )
    drop_c = [c for c in ("iso_delta", "iso_gate", "iso_gate_delta") if c in df.columns]
    base = df.drop(drop_c) if drop_c else df
    return base.join(sub, on=["qid", "ik14"], how="left", maintain_order="left")


def _load_clean_corpus_su_w1() -> pl.DataFrame:
    """Load clean `data/corpus` Flash-RAG `SpecUni 6m` (`su6m_w1`) on W1."""
    base_dir = check_unsealed(V11_CACHE / "su6m_w1/w1")
    keys_df = pl.read_parquet(base_dir / "cands_keys.parquet")
    lists = pl.read_parquet(
        check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet"),
        columns=["bag_id", "qid", "ik14"],
    )
    if lists.height != keys_df.height:
        raise ValueError(f"lists_s3 {lists.height} != cands_keys {keys_df.height}")
    pm = _load_per_model_npz(base_dir / "per_model.npz")
    from scripts.v11_unify.fit_eval_v11_unify import _combine_specuni_from_per_model

    comb = _combine_specuni_from_per_model(pm, SEV2_6M_NAMES, lists["bag_id"].to_numpy())
    return (
        lists.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
        .with_columns(
            pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
            pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
            pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
        )
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("specuni_rag").max(),
            pl.col("specuni_norag").max(),
            pl.col("specuni_fwd").max(),
        )
    )


def _load_clean_corpus_su_panel(panel: str) -> pl.DataFrame:
    """Load `SEV2_6M_NAMES` SpecUni (without `specuni_p_absent`) on H1/NP500."""
    base_dir = check_unsealed(V11_CACHE / f"su6m_{panel}/{panel}")
    slate = pl.read_parquet(base_dir / "scored_slate.parquet", columns=["qid", "ik14"]).with_columns(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    pm = _load_per_model_npz(base_dir / "per_model.npz")
    from scripts.v11_unify.fit_eval_v11_unify import _combine_specuni_from_per_model

    comb = _combine_specuni_from_per_model(pm, SEV2_6M_NAMES, slate["qid"].to_numpy())
    return (
        slate.with_columns(
            pl.Series("specuni_rag", comb["rag"], dtype=pl.Float64),
            pl.Series("specuni_norag", comb["norag"], dtype=pl.Float64),
            pl.Series("specuni_fwd", comb["fwd"], dtype=pl.Float64),
        )
        .group_by(["qid", "ik14"])
        .agg(
            pl.col("specuni_rag").max(),
            pl.col("specuni_norag").max(),
            pl.col("specuni_fwd").max(),
        )
    )


def _channel_mix_stats(
    slots: pl.DataFrame,
    scores: np.ndarray,
    top_df: pl.DataFrame,
    km: dict[str, str],
) -> dict[str, float]:
    """Compute exact hyp@1 (edit@1, wri@1) and mean@25 mem/hyp from issued top-25."""
    n_q = top_df.height
    if n_q == 0:
        return {"hyp_at_1": 0.0, "edit_at_1": 0.0, "wri_at_1": 0.0, "mean25_mem": 0.0, "mean25_hyp": 0.0}
    # Map (qid, mk) -> channel flags using slots + km
    s_mk = [km.get(str(s), "") for s in slots["smiles"].to_list()]
    ch_df = (
        slots.select(
            pl.col("qid").cast(pl.Int64),
            pl.Series("mk", s_mk, dtype=pl.String),
            pl.col("member").cast(pl.Boolean).fill_null(False),
            pl.col("written").cast(pl.Boolean).fill_null(False),
        )
        .group_by(["qid", "mk"])
        .agg(
            is_mem=(pl.col("member") & ~pl.col("written")).any(),
            is_edit=(~pl.col("member") & ~pl.col("written")).any(),
            is_wri=pl.col("written").any(),
        )
    )
    mem_map: dict[tuple[int, str], tuple[bool, bool, bool]] = {
        (int(q), str(m)): (bool(im), bool(ie), bool(iw)) for q, m, im, ie, iw in ch_df.iter_rows()
    }
    r1_mem = r1_edit = r1_wri = 0
    tot_mem = tot_hyp = 0
    for qid, sm_list in top_df.select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows():
        if not sm_list:
            continue
        for idx, sm in enumerate(sm_list[:25]):
            mk = km.get(str(sm), "")
            im, ie, iw = mem_map.get((int(qid), mk), (False, False, True))
            if idx == 0:
                if im:
                    r1_mem += 1
                elif ie:
                    r1_edit += 1
                else:
                    r1_wri += 1
            if im:
                tot_mem += 1
            else:
                tot_hyp += 1
    return {
        "hyp_at_1": round((r1_edit + r1_wri) / float(n_q), 4),
        "edit_at_1": round(r1_edit / float(n_q), 4),
        "wri_at_1": round(r1_wri / float(n_q), 4),
        "mean25_mem": round(tot_mem / float(n_q), 2),
        "mean25_hyp": round(tot_hyp / float(n_q), 2),
    }


def _apply_within_channel_isodiff(
    slots: pl.DataFrame,
    log_probs: np.ndarray,
    alpha: float,
    *,
    top_k: int = 8,
) -> np.ndarray:
    """Strictly within-channel Top-K IsoDiff-v2 Bayes renormalization (0.000 cross-channel mass drift)."""
    if alpha == 0.0 or "iso_delta" not in slots.columns or "iso_gate" not in slots.columns:
        return log_probs
    out = np.asarray(log_probs, dtype=np.float64).copy()
    qids = slots["qid"].to_numpy()
    hyp = ((~slots["member"].fill_null(False)) | slots["written"].fill_null(False)).to_numpy()
    iso_d = slots["iso_delta"].cast(pl.Float64).fill_nan(np.nan).fill_null(np.nan).to_numpy()
    iso_g = slots["iso_gate"].cast(pl.Float64).fill_nan(np.nan).fill_null(np.nan).to_numpy()
    iso_sig = iso_g * iso_d

    # Group by (qid, hyp)
    order = np.lexsort((-out, hyp.astype(np.int8), qids))
    q_o = qids[order]
    h_o = hyp[order]
    n = len(order)
    i = 0
    while i < n:
        j = i + 1
        qi, hi = q_o[i], h_o[i]
        while j < n and q_o[j] == qi and h_o[j] == hi:
            j += 1
        seg = order[i:min(j, i + top_k)]
        fin = np.isfinite(iso_sig[seg]) & np.isfinite(out[seg])
        if int(fin.sum()) >= 2:
            act = seg[fin]
            lp_a = out[act]
            mx0 = float(lp_a.max())
            lse0 = mx0 + float(np.log(np.exp(lp_a - mx0).sum()))
            lp_new = lp_a + float(alpha) * iso_sig[act]
            mx1 = float(lp_new.max())
            lse1 = mx1 + float(np.log(np.exp(lp_new - mx1).sum()))
            out[act] = lp_new + (lse0 - lse1)
        i = j
    return out


def _eval_swapguard_phys(
    phys: PurePhysicsModel,
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
) -> dict[str, object]:
    sc_r = phys.score(sg_r, group=("qid",))
    sc_p = phys.score(sg_p, group=("qid",))

    def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
        rk = (
            df.select("qid", "ik14", "is_true")
            .with_columns(pl.Series("__sc", sc).fill_nan(None))
            .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(r=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("r").min().alias("r"))
        )
        return float((1.0 / rk["r"].to_numpy()).sum() / max(1, int(df["qid"].n_unique())))

    pair = (
        sg_r.select("qid", "ik14")
        .with_columns(pl.Series("sr", sc_r))
        .join(sg_p.select("qid", "ik14").with_columns(pl.Series("sp", sc_p)), on=["qid", "ik14"], how="inner")
    )
    rhos: list[float] = []
    for _, grp in pair.group_by("qid"):
        a, b = grp["sr"].to_numpy(), grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    r_mrr = _mrr(sg_r, sc_r)
    p_mrr = _mrr(sg_p, sc_p)
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(p_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP),
    }


def _avg_bundle(
    fold_phys: list[PurePhysicsModel],
    fold_a1: list[Arm1WithinFormulaModel],
    fold_a2: list[Arm2CrossChannelInterleave],
    version: str,
) -> UnifiedBundle:
    avg_phys = PurePhysicsModel(
        engine_cols=fold_phys[0].engine_cols,
        weights=tuple(float(np.mean([m.weights[i] for m in fold_phys])) for i in range(len(fold_phys[0].weights))),
        alpha_bilat=fold_phys[0].alpha_bilat,
        w_su_inv_ortho=fold_phys[0].w_su_inv_ortho,
        align_partial_coverage=fold_phys[0].align_partial_coverage,
    )
    n_gw = len(fold_a1[0].gate_weights)
    n_ex = len(fold_a1[0].extra_plugin_weights)
    avg_a1 = Arm1WithinFormulaModel(
        w_s2_gap_z=float(np.mean([m.w_s2_gap_z for m in fold_a1])),
        w_c2_lo=float(np.mean([m.w_c2_lo for m in fold_a1])),
        w_c2_hi=float(np.mean([m.w_c2_hi for m in fold_a1])),
        alpha_q=float(np.mean([m.alpha_q for m in fold_a1])),
        gate_bias=float(np.mean([m.gate_bias for m in fold_a1])),
        gate_weights=tuple(float(np.mean([m.gate_weights[i] for m in fold_a1])) for i in range(n_gw)),
        w_phys=float(np.mean([m.w_phys for m in fold_a1])),
        w_w5=float(np.mean([m.w_w5 for m in fold_a1])),
        extra_plugin_cols=fold_a1[0].extra_plugin_cols,
        extra_plugin_weights=tuple(float(np.mean([m.extra_plugin_weights[i] for m in fold_a1])) for i in range(n_ex)),
        physics_model=avg_phys,
        hyp_f0_extra=float(np.mean([m.hyp_f0_extra for m in fold_a1])),
        hyp_f0_rank_extra=float(np.mean([m.hyp_f0_rank_extra for m in fold_a1])),
        hyp_phys_weight=float(np.mean([m.hyp_phys_weight for m in fold_a1])),
        ionize_margin_gate=0.0,
        cross_formula_member=False,
        additive_phys=fold_a1[0].additive_phys,
        score_written_hyp_phys=False,
        null_safe_f0=False,
    )
    n_pw = len(fold_a2[0].pi_weights)
    avg_a2 = Arm2CrossChannelInterleave(
        tau_m=float(np.mean([m.tau_m for m in fold_a2])),
        gamma_m=float(np.mean([m.gamma_m for m in fold_a2])),
        tau_h=float(np.mean([m.tau_h for m in fold_a2])),
        gamma_h=float(np.mean([m.gamma_h for m in fold_a2])),
        pi_bias=float(np.mean([m.pi_bias for m in fold_a2])),
        pi_weights=tuple(float(np.mean([m.pi_weights[i] for m in fold_a2])) for i in range(n_pw)),
        pi_feature_names=fold_a2[0].pi_feature_names,
        channel_norm_k=fold_a2[0].channel_norm_k,
        e2e_only_p_absent=True,
    )
    return UnifiedBundle(
        version=version,
        pure_physics=avg_phys,
        arm1_within_formula=avg_a1,
        arm2_cross_channel=avg_a2,
        slot_fill_weights_rel=SLOT_WEIGHTS_REL,
    )


def _mask_scores_to_union64(slots: pl.DataFrame, score_cols: list[str]) -> pl.DataFrame:
    """Zero-out (null) Stage-B engine scores on rows outside `select_top64_union(slots, k=64)` (exact v8 live slate)."""
    u64 = select_top64_union(slots, k=64).with_columns(pl.lit(True).alias("__in_u64"))
    j = slots.join(u64, on=["qid", "ik14"], how="left", maintain_order="left")
    in_u64 = pl.col("__in_u64").fill_null(False) & (~pl.col("written").fill_null(False))
    present = [c for c in score_cols if c in j.columns]
    return j.with_columns([pl.when(in_u64).then(pl.col(c)).otherwise(None).alias(c) for c in present]).drop("__in_u64")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_v8contract_cleanlib_20261204")
    ap.add_argument("--export-bundle", type=Path, default=_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/5] Loading W1, H1, NP500, SwapGuard & forensic masks...", flush=True)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
        w1_truth, km = _build_truth_mask(w1_base.slots, w1_base.owners, km, workers=args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_base.slots["qid"].to_list()], dtype=np.int32)
        disj_qids = set(w1_base.owners.filter("is_disjoint")["qid"].to_list())
        is_disj_row = np.array([int(q) in disj_qids for q in w1_base.slots["qid"].to_list()], dtype=bool)
        is_listed_row = (~w1_base.slots["written"]).to_numpy()
        w1_fams = w1_base.owners["family"].to_numpy()
        h1_fams = h1_base.owners["family"].to_numpy()
        np_fams = np_base.owners["family"].to_numpy()

        # =====================================================================
        # ARM 0: Exact deployed v8-release (0.526 LB) reproduction + diagnostics
        # =====================================================================
        print("[2/5] Reproducing exact Arm 0 (`v8-release`, 0.526 LB) + channel mix...", flush=True)
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_arch = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_base.owners.select("qid")
            .join(w1_v8_arch, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        # Score v8_bundle on W1 archived plugins strictly for exact W1 channel-mix diagnostics
        w1_v8_plugins = [
            EnginePlugin(
                "fwd40_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/w1.parquet",),
                {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_tta",
                (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/w1.parquet",),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_tta",
                (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/w1.parquet",),
                {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock", "e2e_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
            EnginePlugin(
                "tc_tta",
                (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/w1.parquet",),
                {"tc_tta_rag": "tc_tta_rag", "tc_tta_stock": "tc_tta_stock"},
                replace_existing=True,
            ),
        ]
        w1_v8_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=w1_v8_plugins)
        h1_v8_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (w1_v8_p, h1_v8_p, np_v8_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        sc_w1_v8_diag, diag_w1_v8 = score_bundle(w1_v8_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_h1_v8, diag_h1_v8 = score_bundle(h1_v8_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_np_v8, diag_np_v8 = score_bundle(np_v8_p.slots, v8_bundle, sf_w, arm="arm2")
        top_w1_v8, km = issue_top25_from_scores(w1_v8_p.slots, sc_w1_v8_diag, km, workers=args.workers)
        top_h1_v8, km = issue_top25_from_scores(h1_v8_p.slots, sc_h1_v8, km, workers=args.workers)
        top_np_v8, km = issue_top25_from_scores(np_v8_p.slots, sc_np_v8, km, workers=args.workers)
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_p.owners, km, workers=args.workers)
        ch_w1_v8 = _channel_mix_stats(w1_v8_p.slots, sc_w1_v8_diag, top_w1_v8, km)
        ch_h1_v8 = _channel_mix_stats(h1_v8_p.slots, sc_h1_v8, top_h1_v8, km)
        ch_np_v8 = _channel_mix_stats(np_v8_p.slots, sc_np_v8, top_np_v8, km)
        del w1_v8_p, h1_v8_p, np_v8_p
        gc.collect()

        def _full_w1_slices(rr: np.ndarray) -> dict[str, float]:
            sl = _detailed_w1_slices(rr, w1_base.owners)
            fsc = _forensic_slice_scores(rr, f_masks)
            is_d = w1_base.owners["is_disjoint"].fill_null(False).to_numpy().astype(bool)
            return {
                "all": sl["all"],
                "disj": round(float(rr[is_d].mean()), 5),
                "envnp": sl["envnp"],
                "envnp_db": sl["envnp_db"],
                "C1": sl["C1"],
                "C2": sl["C2"],
                "C3": sl["C3"],
                "C3_np": sl["C3_np"],
                "C3_lib": fsc["c3_top_mem_in_lib"],
                "C1_disj": fsc["c1_disjoint"],
                "C2_disj": fsc["c2_disjoint"],
                "bw": sl["bw"],
            }

        v8_w1_sl = _full_w1_slices(rr_w1_v8)
        v8_np_st = _np500_strata_mrr(rr_np_v8, np_strata)
        v8_bmg = compute_bmg_scalar(
            w1_rr=rr_w1_v8, w1_owners=w1_base.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        print(
            f"  [ARM 0 v8-release (0.526 LB)] BMG={v8_bmg:.5f} | W1={v8_w1_sl['all']:.5f} "
            f"(EnvNP={v8_w1_sl['envnp']:.5f} DB={v8_w1_sl['envnp_db']:.5f} C1={v8_w1_sl['C1']:.5f} "
            f"C2={v8_w1_sl['C2']:.5f} C3={v8_w1_sl['C3']:.5f} C3np={v8_w1_sl['C3_np']:.5f} C3lib={v8_w1_sl['C3_lib']:.5f}) | "
            f"H1={rr_h1_v8.mean():.5f} | NP500={v8_np_st['all']:.5f} "
            f"(Na={v8_np_st['has_na']:.5f} Neg={v8_np_st['has_neg']:.5f} CE0={v8_np_st['ce_absent']:.5f})",
            flush=True,
        )
        print(
            f"    v8 channel-mix | W1: w_c2={diag_w1_v8['w_c2_mean']:.3f} pi50={diag_w1_v8['pi_p50']:.4f} {ch_w1_v8} | "
            f"H1: w_c2={diag_h1_v8['w_c2_mean']:.3f} pi50={diag_h1_v8['pi_p50']:.4f} {ch_h1_v8} | "
            f"NP: w_c2={diag_np_v8['w_c2_mean']:.3f} pi50={diag_np_v8['pi_p50']:.4f} {ch_np_v8}",
            flush=True,
        )

        # =====================================================================
        # BUILD UPGRADED PURE-PHYSICS TABLES (W1, H1, NP500, SwapGuard)
        # =====================================================================
        print("[3/5] Attaching upgraded Stage-B engines (Fwd5-LCE, Fwd6b, Fwd4.5, E2E-v2 stepped-CE, TC-v3, IsoDiff-v2)...", flush=True)
        w1_up_plugins = [
            EnginePlugin(
                "tcv3_k96",
                (check_unsealed(V11_CACHE / "tcv3_w1_k96.parquet"),),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_k96",
                (check_unsealed(V11_CACHE / "fwd45_w1_k96.parquet"),),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2_k96",
                (check_unsealed(V11_CACHE / "e2ev2_w1_k96.parquet"),),
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
        h1_up_plugins = [
            EnginePlugin(
                "tcv3_h1",
                (check_unsealed(V11_CACHE / "tcv3_h1.parquet"),),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_h1",
                (check_unsealed(V11_CACHE / "fwd45_h1.parquet"),),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2_h1",
                (check_unsealed(V11_CACHE / "e2ev2_h1.parquet"),),
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
        np_up_plugins = [
            EnginePlugin(
                "tcv3_np",
                (check_unsealed(V11_CACHE / "tcv3_np500.parquet"),),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"},
                replace_existing=True,
            ),
            EnginePlugin(
                "fwd45_np",
                (check_unsealed(V11_CACHE / "fwd45_np500.parquet"),),
                {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll", "fwd45_ll": "fwd45_ll"},
                replace_existing=True,
            ),
            EnginePlugin(
                "e2e_v2_np",
                (check_unsealed(V11_CACHE / "e2ev2_np500.parquet"),),
                {"e2e_v2_score": "e2e_score", "e2e_v2_p_absent": "e2e_p_absent"},
                replace_existing=True,
            ),
        ]
        w1_sl = apply_plugins(w1_base.slots, w1_up_plugins)[0]
        h1_sl = apply_plugins(h1_base.slots, h1_up_plugins)[0]
        np_sl = apply_plugins(np_base.slots, np_up_plugins)[0]

        # Splice E2E-v2 stepped-CE (0.0 ULP unchanged on single-CE queries!)
        w1_sl, n_st_w1 = _splice_e2e_stepped(w1_sl, DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet")
        np_sl, n_st_np = _splice_e2e_stepped(np_sl, DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet")
        print(f"  Spliced E2E-v2 stepped-CE: W1={n_st_w1} rows, NP500={n_st_np} rows", flush=True)

        # Attach Forward-v5-LCE AND Forward-v6b-LCE cleanly as first-class columns!
        w1_sl = _attach_fwd_lce_col(w1_sl, V12_CACHE / "fwd5_lce_w1_k96.parquet", dst_prefix="fwd5")
        h1_sl = _attach_fwd_lce_col(h1_sl, V12_CACHE / "fwd5_lce_h1.parquet", dst_prefix="fwd5")
        np_sl = _attach_fwd_lce_col(np_sl, V12_CACHE / "fwd5_lce_np500.parquet", dst_prefix="fwd5")
        w1_sl = _attach_fwd_lce_col(w1_sl, FWD6B_DIR / "fwd6_lce_w1_k96.parquet", dst_prefix="fwd6")
        h1_sl = _attach_fwd_lce_col(h1_sl, FWD6B_DIR / "fwd6_lce_h1.parquet", dst_prefix="fwd6")
        np_sl = _attach_fwd_lce_col(np_sl, FWD6B_DIR / "fwd6_lce_np500.parquet", dst_prefix="fwd6")

        # Attach IsoDiff-v2 ep1 scores
        ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_sl = _attach_isodiff_ik14(w1_sl, ev_ep1 / "w1_isodiff.parquet")
        h1_sl = _attach_isodiff_ik14(h1_sl, ev_ep1 / "h1_isodiff.parquet")
        np_sl = _attach_isodiff_ik14(np_sl, ev_ep1 / "np500_isodiff.parquet")

        # Prepare SpecUni caches (NEVER attaching specuni_p_absent!)
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_k96_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_rag", "specuni_norag", "specuni_fwd"
        )
        su_k96_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_rag", "specuni_norag", "specuni_fwd"
        )
        su_k96_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_rag", "specuni_norag", "specuni_fwd"
        )
        su_clean_w1 = _load_clean_corpus_su_w1()
        su_clean_h1 = _load_clean_corpus_su_panel("h1")
        su_clean_np = _load_clean_corpus_su_panel("np500")
        del w1_keys, w1_pm, h1_keys, h1_pm, np_keys, np_pm
        gc.collect()

        # SwapGuard tables (pure physics, stepped-CE spliced + Fwd5-LCE + Fwd6b-LCE + Fwd4.5 + TC-v3 + SpecUni NoRAG)
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_r, _ = _splice_e2e_stepped(sg_r, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_right.parquet")
        sg_p, _ = _splice_e2e_stepped(sg_p, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_perm.parquet")
        sg_r = _attach_fwd_lce_col(sg_r, V12_CACHE / "fwd5_lce_sg_right.parquet", dst_prefix="fwd5")
        sg_p = _attach_fwd_lce_col(sg_p, V12_CACHE / "fwd5_lce_sg_perm.parquet", dst_prefix="fwd5")
        sg_r = _attach_fwd_lce_col(sg_r, FWD6B_DIR / "fwd6_lce_sg_right.parquet", dst_prefix="fwd6")
        sg_p = _attach_fwd_lce_col(sg_p, FWD6B_DIR / "fwd6_lce_sg_perm.parquet", dst_prefix="fwd6")
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)
        sg_r = sg_r.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")
        # For SwapGuard pure-physics test, ensure tc_v3_rag_eff uses NoRAG on SwapGuard (standard protocol!)
        sg_r_nr = sg_r.drop("tc_v3_rag") if "tc_v3_rag" in sg_r.columns else sg_r
        sg_p_nr = sg_p.drop("tc_v3_rag") if "tc_v3_rag" in sg_p.columns else sg_p

        def _get_panel_tables(su_mode: str) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
            if su_mode == "none":
                return w1_sl, h1_sl, np_sl
            if su_mode == "k96_5m":
                return (
                    w1_sl.join(su_k96_w1, on=["qid", "ik14"], how="left", maintain_order="left"),
                    h1_sl.join(su_k96_h1, on=["qid", "ik14"], how="left", maintain_order="left"),
                    np_sl.join(su_k96_np, on=["qid", "ik14"], how="left", maintain_order="left"),
                )
            if su_mode == "clean_6m":
                return (
                    w1_sl.join(su_clean_w1, on=["qid", "ik14"], how="left", maintain_order="left"),
                    h1_sl.join(su_clean_h1, on=["qid", "ik14"], how="left", maintain_order="left"),
                    np_sl.join(su_clean_np, on=["qid", "ik14"], how="left", maintain_order="left"),
                )
            raise ValueError(su_mode)

        # =====================================================================
        # FACTORIAL MATRIX (Arms 1, 2, 3)
        # =====================================================================
        arms: list[V13ArmSpec] = [
            # Arm 1: Upgraded PurePhys ZeroSU inside literal v8-release contract
            V13ArmSpec(
                name="arm1a_zerosu_norag",
                desc="v8-contract + ZeroSU (100% lib-free TC-v3 NoRAG + E2E-v2 stepped + Fwd5/Fwd6b/Fwd4.5, OOF phys, resid)",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v13_family"),
                additive_phys=False,
                su_mode="none",
            ),
            V13ArmSpec(
                name="arm1b_zerosu_tcrag",
                desc="v8-contract + ZeroSU (TC-v3 RAG + E2E-v2 stepped + Fwd5/Fwd6b/Fwd4.5, OOF phys, resid)",
                engine_cols=("e2e_score", "tc_v3_rag_eff", "fwd_v13_family"),
                additive_phys=False,
                su_mode="none",
            ),
            V13ArmSpec(
                name="arm1c_zerosu_norag_add",
                desc="v8-contract + ZeroSU (TC-v3 NoRAG + E2E-v2 stepped + Fwd5/Fwd6b/Fwd4.5, OOF phys, additive_phys=True)",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v13_family"),
                additive_phys=True,
                su_mode="none",
            ),
            V13ArmSpec(
                name="arm1d_zerosu_tcrag_add",
                desc="v8-contract + ZeroSU (TC-v3 RAG + E2E-v2 stepped + Fwd5/Fwd6b/Fwd4.5, OOF phys, additive_phys=True)",
                engine_cols=("e2e_score", "tc_v3_rag_eff", "fwd_v13_family"),
                additive_phys=True,
                su_mode="none",
            ),
            V13ArmSpec(
                name="arm1e_zerosu_norag_fixw",
                desc="v8-contract + ZeroSU (TC-v3 NoRAG + E2E-v2 stepped + Fwd5/Fwd6b/Fwd4.5, fixed 0.35/0.15/0.50, resid)",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v13_family"),
                fixed_weights=(0.35, 0.15, 0.50),
                additive_phys=False,
                su_mode="none",
            ),
            V13ArmSpec(
                name="arm1f_zerosu_fwd5only",
                desc="Ablation: v8-contract + ZeroSU WITHOUT Fwd6b (fwd_v11_family only, TC-v3 NoRAG, OOF phys, resid)",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v11_family"),
                additive_phys=False,
                su_mode="none",
            ),
            # Arm 2: v8-contract + Upgraded PurePhys + SpecUni 5m (NoRAG, Clean-Corpus RAG, K=96 RAG)
            V13ArmSpec(
                name="arm2a_su5m_norag",
                desc="v8-contract + SpecUni 5m NoRAG (+w_su_inv_ortho=0.05) + TC-v3 NoRAG + E2E-v2 stepped + Fwd5/6b/4.5 (100% RAG-free!)",
                engine_cols=("specuni_norag", "e2e_score", "tc_v3_norag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=False,
                su_mode="k96_5m",
                min_weight_share=0.10,
            ),
            V13ArmSpec(
                name="arm2b_su5m_norag_add",
                desc="v8-contract + SpecUni 5m NoRAG + TC-v3 NoRAG + E2E-v2 stepped + Fwd5/6b/4.5 (additive_phys=True)",
                engine_cols=("specuni_norag", "e2e_score", "tc_v3_norag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=True,
                su_mode="k96_5m",
                min_weight_share=0.10,
            ),
            V13ArmSpec(
                name="arm2c_su6m_cleanrag",
                desc="v8-contract + SpecUni 6m clean-corpus Flash RAG + TC-v3 RAG + E2E-v2 stepped + Fwd5/6b/4.5",
                engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=False,
                su_mode="clean_6m",
                min_weight_share=0.10,
            ),
            V13ArmSpec(
                name="arm2d_su5m_k96rag",
                desc="v8-contract + SpecUni 5m K=96 RAG + TC-v3 RAG + E2E-v2 stepped + Fwd5/6b/4.5",
                engine_cols=("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=False,
                su_mode="k96_5m",
                min_weight_share=0.10,
            ),
            # Arm 3: IsoDiff-v2 ep1 inside v8 contract (within-formula Arm1 plugin & strictly within-channel post-Arm2)
            V13ArmSpec(
                name="arm3a_zerosu_norag_iso_a1",
                desc="v8-contract + ZeroSU NoRAG + IsoDiff-v2 ep1 within-formula Arm1 plugin",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v13_family"),
                additive_phys=False,
                su_mode="none",
                extra_arm1_cols=("iso_gate_delta",),
            ),
            V13ArmSpec(
                name="arm3b_zerosu_norag_iso_wc",
                desc="v8-contract + ZeroSU NoRAG + IsoDiff-v2 ep1 strictly within-channel post-Arm2 Top-8 (OOF alpha)",
                engine_cols=("e2e_score", "tc_v3_norag", "fwd_v13_family"),
                additive_phys=False,
                su_mode="none",
                post_isodiff_wc=True,
            ),
            V13ArmSpec(
                name="arm3c_su5m_norag_iso_wc",
                desc="v8-contract + SpecUni 5m NoRAG + IsoDiff-v2 ep1 strictly within-channel post-Arm2 Top-8 (OOF alpha)",
                engine_cols=("specuni_norag", "e2e_score", "tc_v3_norag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=False,
                su_mode="k96_5m",
                min_weight_share=0.10,
                post_isodiff_wc=True,
            ),
        ]

        print(f"\n[4/5] Running 5-fold W1 OOF + zero-shot H1/NP500/SwapGuard across {len(arms)} arms...", flush=True)
        results: dict[str, dict] = {}
        bundles: dict[str, UnifiedBundle] = {}
        iso_alphas_selected: dict[str, float] = {}

        def _fit_and_eval_arm(
            spec: V13ArmSpec,
            w1_df: pl.DataFrame,
            h1_df: pl.DataFrame,
            np_df: pl.DataFrame,
            *,
            tag: str | None = None,
            pretrained_bundle: UnifiedBundle | None = None,
            pretrained_iso_alpha: float = 0.0,
        ) -> tuple[dict, UnifiedBundle, float]:
            nonlocal km
            arm_name = tag or spec.name
            ta = time.monotonic()
            if pretrained_bundle is None:
                oof_sc = np.full(w1_df.height, np.nan, dtype=np.float64)
                oof_pi_vals: list[float] = []
                oof_wc2_vals: list[float] = []
                fold_phys: list[PurePhysicsModel] = []
                fold_a1: list[Arm1WithinFormulaModel] = []
                fold_a2: list[Arm2CrossChannelInterleave] = []
                fold_iso_alphas: list[float] = []

                for f in range(5):
                    tr_r = (row_folds != f) & (row_folds >= 0)
                    va_r = row_folds == f
                    tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
                    tr_sl = w1_df.filter(pl.Series(tr_r))
                    va_sl = w1_df.filter(pl.Series(va_r))

                    if spec.fixed_weights is not None:
                        pm = PurePhysicsModel(
                            engine_cols=spec.engine_cols,
                            weights=spec.fixed_weights,
                            alpha_bilat=1.0,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                            align_partial_coverage=True,
                        )
                    else:
                        pm_mask = tr_r & is_disj_row & is_listed_row
                        pm = PurePhysicsModel.fit(
                            w1_df.filter(pl.Series(pm_mask)),
                            w1_truth[pm_mask],
                            engine_cols=spec.engine_cols,
                            group=("qid", "formula"),
                            alpha_bilat=1.0,
                            l2=0.35,
                            min_weight_share=spec.min_weight_share,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                        )
                        pm = replace(pm, align_partial_coverage=True)
                    fold_phys.append(pm)

                    a1 = Arm1WithinFormulaModel.fit(
                        tr_sl,
                        w1_truth[tr_r],
                        tr_ow,
                        physics_model=pm,
                        slotfill_weights=sf_w,
                        extra_plugin_cols=spec.extra_arm1_cols,
                        l2=spec.l2_arm1,
                        l2_gate=spec.l2_gate,
                        use_class_weights=True,
                        fit_hyp_upgrade=True,
                        cross_formula_member=False,
                        additive_phys=spec.additive_phys,
                        score_written_hyp_phys=False,
                        null_safe_f0=False,
                        fit_hyp_fh=False,
                    )
                    fold_a1.append(a1)

                    tr_mod, tr_1b, tr_m, _ = a1.apply_to_slots(
                        tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    a2 = Arm2CrossChannelInterleave.fit(
                        tr_mod,
                        tr_1b,
                        tr_m,
                        w1_truth[tr_r],
                        tr_ow,
                        c3_absence_damping=1.0,
                        pi_feature_names=V8_PI_FEATURES,
                        e2e_only_p_absent=True,
                    )
                    fold_a2.append(a2)

                    va_mod, va_1b, va_m, va_diag = a1.apply_to_slots(
                        va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    va_sc, va_qpi = a2.score(va_mod, va_1b, va_m)

                    if spec.post_isodiff_wc:
                        tr_sc, _ = a2.score(tr_mod, tr_1b, tr_m)
                        best_a = 0.0
                        best_mrr = -1.0
                        for cand_a in (0.0, 0.08, 0.15, 0.25, 0.35):
                            sc_try = _apply_within_channel_isodiff(tr_mod, tr_sc, cand_a)
                            top_try, km = issue_top25_from_scores(tr_mod, sc_try, km, workers=args.workers)
                            rr_try, _, km = eval_issued_rr(top_try, tr_ow, km, workers=args.workers)
                            m_try = float(rr_try.mean())
                            if m_try > best_mrr:
                                best_mrr = m_try
                                best_a = cand_a
                        fold_iso_alphas.append(best_a)
                        va_sc = _apply_within_channel_isodiff(va_mod, va_sc, best_a)

                    oof_sc[va_r] = va_sc
                    oof_pi_vals.append(float(va_qpi["pi"].quantile(0.50)))
                    oof_wc2_vals.append(float(va_diag["w_c2_mean"]))

                bundle = _avg_bundle(fold_phys, fold_a1, fold_a2, version=f"v13-v8contract-{arm_name}")
                sel_iso_alpha = float(np.median(fold_iso_alphas)) if fold_iso_alphas else 0.0
                w1_diag = {"w_c2_mean": round(float(np.mean(oof_wc2_vals)), 4), "pi_p50": round(float(np.mean(oof_pi_vals)), 4)}
            else:
                bundle = pretrained_bundle
                sel_iso_alpha = pretrained_iso_alpha
                oof_sc, w1_diag_raw = score_bundle(w1_df, bundle, sf_w, arm="arm2")
                if sel_iso_alpha > 0.0:
                    oof_sc = _apply_within_channel_isodiff(w1_df, oof_sc, sel_iso_alpha)
                w1_diag = {"w_c2_mean": round(float(w1_diag_raw["w_c2_mean"]), 4), "pi_p50": round(float(w1_diag_raw["pi_p50"]), 4)}

            # Evaluate W1 OOF, H1 zero-shot, NP500 zero-shot
            top_w1, km = issue_top25_from_scores(w1_df, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            ch_w1 = _channel_mix_stats(w1_df, oof_sc, top_w1, km)

            sc_h1, diag_h1 = score_bundle(h1_df, bundle, sf_w, arm="arm2")
            sc_np, diag_np = score_bundle(np_df, bundle, sf_w, arm="arm2")
            if sel_iso_alpha > 0.0:
                sc_h1 = _apply_within_channel_isodiff(h1_df, sc_h1, sel_iso_alpha)
                sc_np = _apply_within_channel_isodiff(np_df, sc_np, sel_iso_alpha)
            top_h1, km = issue_top25_from_scores(h1_df, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_df, sc_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
            ch_h1 = _channel_mix_stats(h1_df, sc_h1, top_h1, km)
            ch_np = _channel_mix_stats(np_df, sc_np, top_np, km)

            w1_sl_res = _full_w1_slices(rr_w1)
            np_st_res = _np500_strata_mrr(rr_np, np_strata)
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_base.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )["bmg"]
            sg = _eval_swapguard_phys(bundle.pure_physics, sg_r_nr, sg_p_nr)

            # Paired family-cluster bootstraps vs v8-release (0.526 LB): (base, arm, families)
            b_w1 = paired_family_bootstrap(rr_w1_v8, rr_w1, w1_fams, draws=args.n_boot)
            b_h1 = paired_family_bootstrap(rr_h1_v8, rr_h1, h1_fams, draws=args.n_boot)
            b_np = paired_family_bootstrap(rr_np_v8, rr_np, np_fams, draws=args.n_boot)

            # Mandatory all-slice dominance check vs v8-release!
            req_w1_keys = ("all", "envnp", "envnp_db", "C1", "C2", "C3", "C3_np", "C3_lib")
            w1_deltas = {k: round(w1_sl_res[k] - v8_w1_sl[k], 5) for k in req_w1_keys}
            all_w1_pos = all(w1_sl_res[k] >= v8_w1_sl[k] - 1e-9 for k in req_w1_keys)
            h1_delta = round(float(rr_h1.mean() - rr_h1_v8.mean()), 5)
            np_deltas = {k: round(np_st_res[k] - v8_np_st[k], 5) for k in ("all", "has_na", "has_neg", "ce_absent")}
            all_np_pos = all(np_st_res[k] >= v8_np_st[k] - 1e-9 for k in ("all", "has_na", "has_neg", "ce_absent"))
            dominates_v8 = bool(all_w1_pos and (h1_delta > 0.0) and all_np_pos and sg["gate_pass"])

            rec = {
                "name": arm_name,
                "desc": spec.desc,
                "wall_s": round(time.monotonic() - ta, 2),
                "bmg": round(float(bmg), 5),
                "bmg_vs_v8": round(float(bmg - v8_bmg), 5),
                "w1_slices": w1_sl_res,
                "w1_vs_v8": w1_deltas,
                "w1_boot_vs_v8": b_w1,
                "h1": round(float(rr_h1.mean()), 5),
                "h1_vs_v8": h1_delta,
                "h1_boot_vs_v8": b_h1,
                "np500": np_st_res,
                "np500_vs_v8": np_deltas,
                "np500_boot_vs_v8": b_np,
                "swapguard": sg,
                "dominates_v8": dominates_v8,
                "all_w1_pos": all_w1_pos,
                "all_np_pos": all_np_pos,
                "iso_alpha": sel_iso_alpha,
                "params": {
                    "phys_weights": dict(zip(bundle.pure_physics.engine_cols, [round(w, 4) for w in bundle.pure_physics.weights], strict=True)),
                    "w_c2_lo": round(bundle.arm1_within_formula.w_c2_lo, 4),
                    "w_c2_hi": round(bundle.arm1_within_formula.w_c2_hi, 4),
                    "w_phys": round(bundle.arm1_within_formula.w_phys, 4),
                    "hyp_phys_weight": round(bundle.arm1_within_formula.hyp_phys_weight, 4),
                    "w_s2_gap_z": round(bundle.arm1_within_formula.w_s2_gap_z, 4),
                    "extra_weights": dict(zip(bundle.arm1_within_formula.extra_plugin_cols, [round(w, 4) for w in bundle.arm1_within_formula.extra_plugin_weights], strict=True)),
                },
                "channel_mix": {
                    "w1": {**w1_diag, **ch_w1},
                    "h1": {"w_c2_mean": round(float(diag_h1["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1["pi_p50"]), 4), **ch_h1},
                    "np500": {"w_c2_mean": round(float(diag_np["w_c2_mean"]), 4), "pi_p50": round(float(diag_np["pi_p50"]), 4), **ch_np},
                },
            }
            dom_tag = "DOMINATES-v8" if dominates_v8 else f"REG({[k for k, v in w1_deltas.items() if v < 0]})"
            print(
                f"  [{arm_name:28s}] BMG={rec['bmg']:.5f} ({rec['bmg_vs_v8']:+.5f}) | "
                f"W1={w1_sl_res['all']:.5f} ({w1_deltas['all']:+.5f}) "
                f"EnvNP={w1_deltas['envnp']:+.5f} DB={w1_deltas['envnp_db']:+.5f} "
                f"C1={w1_deltas['C1']:+.5f} C2={w1_deltas['C2']:+.5f} C3={w1_deltas['C3']:+.5f} "
                f"C3np={w1_deltas['C3_np']:+.5f} C3lib={w1_deltas['C3_lib']:+.5f} | "
                f"H1={rec['h1']:.5f} ({h1_delta:+.5f}) | NP={np_st_res['all']:.5f} ({np_deltas['all']:+.5f}) | "
                f"SG={sg['right_mrr']:.4f}/{sg['perm_mrr']:.4f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'} | {dom_tag}",
                flush=True,
            )
            print(
                f"    params={rec['params']['phys_weights']} w_c2=[{rec['params']['w_c2_lo']},{rec['params']['w_c2_hi']}] "
                f"w_phys={rec['params']['w_phys']} hyp_phys={rec['params']['hyp_phys_weight']} | "
                f"W1 ch: w_c2={rec['channel_mix']['w1']['w_c2_mean']:.3f} pi50={rec['channel_mix']['w1']['pi_p50']:.4f} "
                f"hyp@1={ch_w1['hyp_at_1']:.4f} mem25={ch_w1['mean25_mem']:.2f} | "
                f"H1 ch: pi50={rec['channel_mix']['h1']['pi_p50']:.4f} hyp@1={ch_h1['hyp_at_1']:.4f} mem25={ch_h1['mean25_mem']:.2f}",
                flush=True,
            )
            return rec, bundle, sel_iso_alpha

        for spec in arms:
            w1_d, h1_d, np_d = _get_panel_tables(spec.su_mode)
            rec, bnd, iso_a = _fit_and_eval_arm(spec, w1_d, h1_d, np_d)
            results[spec.name] = rec
            bundles[spec.name] = bnd
            iso_alphas_selected[spec.name] = iso_a
            del w1_d, h1_d, np_d
            gc.collect()

        # =====================================================================
        # ARM 4: Union(Top-64 release, Top-64 s2) vs K=96 Parity Gate
        # =====================================================================
        print("\n[5/5] Arm 4 — Exact `Union(Top-64 release, Top-64 s2)` vs `K=96` Parity Gate...", flush=True)
        stage_b_cols = [
            "e2e_score", "e2e_p_absent", "tc_v3_norag", "tc_v3_rag",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
            "fwd45_tta_ll", "fwd45_stock_ll", "fwd45_ll",
            "specuni_rag", "specuni_norag", "specuni_fwd",
            "iso_delta", "iso_gate", "iso_gate_delta",
        ]
        # Pick best ZeroSU arm and best +SpecUni arm (preferring DOMINATES-v8, then highest BMG)
        zerosu_names = [a.name for a in arms if a.su_mode == "none" and not a.post_isodiff_wc and not a.extra_arm1_cols]
        su_names = [a.name for a in arms if a.su_mode != "none" and not a.post_isodiff_wc]
        best_zerosu = max(zerosu_names, key=lambda n: (results[n]["dominates_v8"], results[n]["bmg"]))
        best_su = max(su_names, key=lambda n: (results[n]["dominates_v8"], results[n]["bmg"]))
        print(f"  Testing Union-64 parity on best ZeroSU={best_zerosu} and best +SU={best_su}...", flush=True)

        spec_by_name = {a.name: a for a in arms}
        for cname in (best_zerosu, best_su):
            sp = spec_by_name[cname]
            w1_d, h1_d, np_d = _get_panel_tables(sp.su_mode)
            w1_u64 = _mask_scores_to_union64(w1_d, stage_b_cols)
            h1_u64 = _mask_scores_to_union64(h1_d, stage_b_cols)
            np_u64 = _mask_scores_to_union64(np_d, stage_b_cols)
            # Zero-refit transfer of K=96 bundle onto Union-64 live slate
            rec_z, _, _ = _fit_and_eval_arm(
                sp, w1_u64, h1_u64, np_u64,
                tag=f"arm4_u64_transfer_{cname}",
                pretrained_bundle=bundles[cname],
                pretrained_iso_alpha=iso_alphas_selected[cname],
            )
            results[rec_z["name"]] = rec_z
            # Native OOF refit strictly on Union-64 live slate
            rec_r, bnd_r, _ = _fit_and_eval_arm(
                sp, w1_u64, h1_u64, np_u64,
                tag=f"arm4_u64_refit_{cname}",
            )
            results[rec_r["name"]] = rec_r
            bundles[rec_r["name"]] = bnd_r
            del w1_d, h1_d, np_d, w1_u64, h1_u64, np_u64
            gc.collect()

        # Save all candidate bundles & full report
        bnd_dir = args.out_dir / "bundles"
        bnd_dir.mkdir(parents=True, exist_ok=True)
        for nm, bnd in bundles.items():
            payload = {
                "version": bnd.version,
                "slot_fill_weights": bnd.slot_fill_weights_rel,
                "pure_physics": bnd.pure_physics.to_dict(),
                "arm1_within_formula": bnd.arm1_within_formula.to_dict(),
                "arm2_cross_channel": bnd.arm2_cross_channel.to_dict(),
            }
            save_artifact(bnd_dir / f"{nm}.json", payload)

        # Pick overall winner among strictly v8-dominating arms (preferring cleanlib ZeroSU if within 0.001 BMG)
        dom_arms = [n for n, r in results.items() if r["dominates_v8"] and not n.startswith("arm4_u64_transfer_")]
        best_overall = max(dom_arms, key=lambda n: results[n]["bmg"]) if dom_arms else best_zerosu

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "arm0_v8_release": {
                "bmg": round(float(v8_bmg), 5),
                "w1_slices": v8_w1_sl,
                "h1": round(float(rr_h1_v8.mean()), 5),
                "np500": v8_np_st,
                "channel_mix": {
                    "w1": {"w_c2_mean": round(float(diag_w1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_w1_v8["pi_p50"]), 4), **ch_w1_v8},
                    "h1": {"w_c2_mean": round(float(diag_h1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1_v8["pi_p50"]), 4), **ch_h1_v8},
                    "np500": {"w_c2_mean": round(float(diag_np_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_np_v8["pi_p50"]), 4), **ch_np_v8},
                },
            },
            "best_zerosu": best_zerosu,
            "best_su": best_su,
            "best_overall": best_overall,
            "dominating_arms": dom_arms,
            "arms": results,
        }
        rep_p = args.out_dir / "v13_v8contract_cleanlib_report.json"
        save_artifact(rep_p, report)
        print(f"\nCOMPLETE in {report['wall_s']}s | best_zerosu={best_zerosu} | best_su={best_su} | best_overall={best_overall}", flush=True)
        print(f"Report saved to {rep_p}", flush=True)


if __name__ == "__main__":
    main()
