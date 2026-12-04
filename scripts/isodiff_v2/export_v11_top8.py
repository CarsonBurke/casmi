"""Export exact v11-Unify (cf_e2ev2_v28_hyb_d90) 5-fold family-grouped OOF W1 + zero-shot H1/NP500/SwapGuard
scores, Top-8 same-formula finalists, error budget, and dual-polarity / multi-CE census.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed` enforced on every path)
  - ZERO NIST, ZERO `pc_sids`, ZERO DB popularity priors
  - 5-fold family-grouped OOF on W1 (`seed=20261129`, matching `fit_eval_v11_unify.py` bit-for-bit)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import make_family_folds  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    resolve_metric_keys,
)
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    DATA,
    SEV2_5M_V28_NAMES,
    ArmSpec,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _eval_swapguard,
    _fit_one_bundle,
    _load_np500_strata,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _score_with_bundle,
    _v11_plugins,
)


def _v11_production_spec() -> ArmSpec:
    """Exact exported production v11-Unify spec (`cf_e2ev2_v28_hyb_d90`)."""
    e2e_engines = ("specuni_eff", "e2e_score", "tc_v3_rag_eff", "fwd_v11_family")
    e2e_weights = (0.25, 0.25, 0.10, 0.40)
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
    return ArmSpec(
        name="cf_e2ev2_v28_hyb_d90",
        desc="v11-Unify Full CF (5m+v28 + E2E-v2 + TC-v3 + Fwd-v5/4.5 + FH + C1>=0.80) + Hybrid Arm2, d=0.90",
        specuni_tag="5m_v28",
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
    )


def _query_spectra_flags(q_parquet: Path, store_dir: Path, qids: list[int]) -> pl.DataFrame:
    """Compute per-query polarity, multi-CE, stepped-CE, and scan count metadata."""
    qdf = pl.read_parquet(check_unsealed(q_parquet), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    st = SpectrumStore(check_unsealed(store_dir))
    modes = st.meta["mode"].to_list()
    adducts = st.meta["adduct"].to_list()
    ce_arr = st.ce
    q_map: dict[int, list[int]] = {int(q): [int(s) for s in (sps or ())] for q, sps in qdf.iter_rows()}

    rows = []
    for q in qids:
        sps = q_map.get(int(q), [])
        n_pos = 0
        n_neg = 0
        has_na = False
        n_stepped = 0
        ce_vals_set: set[float] = set()
        for s in sps:
            m = str(modes[s]).lower()
            if m.startswith("pos"):
                n_pos += 1
            elif m.startswith("neg"):
                n_neg += 1
            if "Na" in str(adducts[s]):
                has_na = True
            ce_row = np.atleast_1d(ce_arr[s])
            fin = ce_row[np.isfinite(ce_row) & (ce_row > 0.0)]
            if len(fin) >= 2:
                n_stepped += 1
            for v in fin.tolist():
                ce_vals_set.add(round(float(v), 1))
        rows.append((
            int(q),
            len(sps),
            n_pos,
            n_neg,
            bool(n_pos > 0 and n_neg > 0),
            bool(len(ce_vals_set) > 0),
            bool(len(ce_vals_set) >= 2),
            bool(n_stepped > 0),
            has_na,
        ))
    return pl.DataFrame(
        rows,
        schema=[
            "qid", "n_scans", "n_pos", "n_neg", "dual_polarity",
            "has_ce", "multi_ce", "has_stepped_ce", "has_na",
        ],
        orient="row",
    )


def _extract_top_tables(
    slots: pl.DataFrame,
    scores: np.ndarray,
    phys_scores: np.ndarray,
    owners: pl.DataFrame,
    key_map: dict[str, str],
    *,
    top_roster: int = 40,
    top_k_finalists: int = 8,
    workers: int = 4,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], dict]:
    """Extract deduped Top-40 full roster AND Top-8 same-formula finalists (Rank-1's formula) per query.

    Uses exact `v11-Unify` issuance order (`score DESC, ik14 ASC`, first-seen distinct `metric_key`).
    """
    keep_cols = [c for c in ("qid", "ik14", "smiles", "formula", "member", "written", "hyp", "s2", "fwd5_bilat", "fwd5_ll", "fwd45_tta_ll", "fwd45_ll", "specuni_rag", "specuni_norag", "e2e_score", "tc_v3_rag", "c1_prob") if c in slots.columns]
    work = slots.select(*keep_cols).with_columns(
        pl.Series("v11_score", np.asarray(scores, dtype=np.float64)).fill_nan(None),
        pl.Series("v11_phys", np.asarray(phys_scores, dtype=np.float64)).fill_nan(None),
    )
    ordered = work.sort(["qid", "v11_score", "ik14"], descending=[False, True, False], nulls_last=True)
    head_raw = ordered.group_by("qid", maintain_order=True).head(max(top_roster * 2, 80))

    # Fill missing formulas on written hypotheses with exact RDKit formulas
    head_raw = _fill_missing_formulas_by_smiles(head_raw)
    key_map = resolve_metric_keys(head_raw["smiles"].to_list(), key_map, workers=workers)
    mk_series = pl.Series("metric_key", [key_map.get(s or "", "") for s in head_raw["smiles"].to_list()], dtype=pl.String)
    head_mk = head_raw.with_columns(mk_series).filter(pl.col("metric_key") != "")

    # Deduplicate by first-seen (qid, metric_key) preserving exact v11 issuance rank!
    dedup = (
        head_mk.unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns(v11_rank=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32))
        .filter(pl.col("v11_rank") <= top_roster)
    )
    dedup = dedup.join(owners.select("qid", "truth_key"), on="qid", how="left", maintain_order="left").with_columns(
        (pl.col("metric_key") == pl.col("truth_key")).fill_null(False).alias("is_true")
    ).drop("truth_key")

    # Top-1 formula per query -> select Top-8 same-formula finalists sharing Rank-1's formula within Top-25
    top1_f = (
        dedup.filter(pl.col("v11_rank") == 1)
        .select("qid", pl.col("formula").alias("top1_formula"))
    )
    sf = (
        dedup.filter(pl.col("v11_rank") <= 25)
        .join(top1_f, on="qid", how="left", maintain_order="left")
        .filter(pl.col("formula").is_not_null() & (pl.col("formula") == pl.col("top1_formula")))
        .with_columns(sf_rank=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32))
        .filter(pl.col("sf_rank") <= top_k_finalists)
        .drop("top1_formula")
    )

    # Error budget diagnostics
    n_q = owners.height
    t_all = dedup.filter("is_true")
    t_sf = sf.filter("is_true")
    t_r1 = int((t_all["v11_rank"] == 1).sum())
    t_r2_5 = int(((t_all["v11_rank"] >= 2) & (t_all["v11_rank"] <= 5)).sum())
    t_r2_8 = int(((t_all["v11_rank"] >= 2) & (t_all["v11_rank"] <= 8)).sum())
    t_r2_25 = int(((t_all["v11_rank"] >= 2) & (t_all["v11_rank"] <= 25)).sum())
    sf_r1 = int((t_sf["v11_rank"] == 1).sum())
    sf_r2_5 = int(((t_sf["v11_rank"] >= 2) & (t_sf["v11_rank"] <= 5)).sum())
    sf_r2_8 = int(((t_sf["v11_rank"] >= 2) & (t_sf["v11_rank"] <= 8)).sum())
    sf_r2_25 = int((t_sf["v11_rank"] >= 2).sum())

    # Oracle MRR gain if all Top-8 same-formula truths became Rank-1
    sf_loss = t_sf.filter(pl.col("v11_rank") >= 2)
    sf_mrr_headroom = float((1.0 - 1.0 / sf_loss["v11_rank"].to_numpy()).sum() / max(1, n_q)) if sf_loss.height else 0.0
    all_loss_25 = t_all.filter((pl.col("v11_rank") >= 2) & (pl.col("v11_rank") <= 25))
    all_mrr_headroom = float((1.0 - 1.0 / all_loss_25["v11_rank"].to_numpy()).sum() / max(1, n_q)) if all_loss_25.height else 0.0

    # Counts of competitive Top-8 bags (at least 2 same-formula candidates)
    bag_sizes = sf.group_by("qid").len()
    n_comp_bags = int((bag_sizes["len"] >= 2).sum())

    stats = {
        "n_queries": n_q,
        "competitive_sf_bags": n_comp_bags,
        "mean_sf_top8_size": round(float(bag_sizes["len"].mean()), 2) if bag_sizes.height else 0.0,
        "truth_rank1": t_r1,
        "truth_rank2_5": t_r2_5,
        "truth_rank2_8": t_r2_8,
        "truth_rank2_25": t_r2_25,
        "sf_top8_truth_rank1": sf_r1,
        "sf_top8_truth_rank2_5": sf_r2_5,
        "sf_top8_truth_rank2_8": sf_r2_8,
        "sf_top8_truth_rank2_25": sf_r2_25,
        "sf_top8_mrr_headroom": round(sf_mrr_headroom, 5),
        "all_top25_mrr_headroom": round(all_mrr_headroom, 5),
        "sf_share_of_in_slate_loss": round(sf_mrr_headroom / max(all_mrr_headroom, 1e-12), 4),
    }
    return dedup, sf, key_map, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/isodiff_v2_20261203/top8")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    spec = _v11_production_spec()

    t0 = time.monotonic()
    with Scope() as scope:
        print("[1/4] Loading W1, H1, NP500, and SwapGuard panels with v11-Unify caches...", flush=True)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1.slots, _ = apply_plugins(w1.slots, _v11_plugins(args.cache_dir, "w1"))
        key_map: dict[str, str] = {}
        w1_truth, key_map = _build_truth_mask(w1.slots, w1.owners, key_map, args.workers)
        w1_folds = make_family_folds(w1.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        h1 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        np500 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_sm = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/rows.parquet"), columns=["qid", "ik14", "smiles"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r = sg_r.drop([c for c in ("formula", "smiles", "row") if c in sg_r.columns]).join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left").join(sg_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.drop([c for c in ("formula", "smiles", "row") if c in sg_p.columns]).join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left").join(sg_sm, on=["qid", "ik14"], how="left", maintain_order="left")

        v28_dir = args.cache_dir / "su1m_v28"
        su_w1 = _load_specuni_panel_df(args.cache_dir, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        su_h1 = _load_specuni_panel_df(args.cache_dir, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        su_np = _load_specuni_panel_df(args.cache_dir, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        su_sgr = _load_swapguard_specuni(args.cache_dir, "right", specuni_tag="5m_v28", v28_dir=v28_dir)
        su_sgp = _load_swapguard_specuni(args.cache_dir, "perm", specuni_tag="5m_v28", v28_dir=v28_dir)

        w1.slots = _attach_fh_and_specuni(w1.slots, args.cache_dir / "fh_w1.parquet", su_w1)
        h1.slots = _attach_fh_and_specuni(h1.slots, args.cache_dir / "fh_h1.parquet", su_h1)
        np500.slots = _attach_fh_and_specuni(np500.slots, args.cache_dir / "fh_np500.parquet", su_np)
        sg_r = sg_r.join(su_sgr, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(su_sgp, on=["qid", "ik14"], how="left", maintain_order="left")

        print("[2/4] Running exact 5-fold family-grouped OOF W1 fit + full-W1 zero-shot H1/NP500/SG...", flush=True)
        q_to_fold = dict(zip(w1.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold[int(q)] for q in w1.slots["qid"].to_list()], dtype=np.int32)
        w1_oof_sc = np.full(w1.slots.height, np.nan, dtype=np.float64)
        w1_oof_phys = np.full(w1.slots.height, np.nan, dtype=np.float64)

        for f in range(5):
            tr_m = row_folds != f
            va_m = row_folds == f
            tr_q = w1.owners.filter(pl.Series(w1_folds != f))
            bundle_f = _fit_one_bundle(w1.slots.filter(pl.Series(tr_m)), w1_truth[tr_m], tr_q, sf_weights, spec)
            va_slots = w1.slots.filter(pl.Series(va_m))
            sc_va, _, _ = _score_with_bundle(va_slots, bundle_f, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
            w1_oof_sc[va_m] = sc_va
            w1_oof_phys[va_m] = bundle_f.pure_physics.score(va_slots, group=("qid",))

        w1_iss, key_map = issue_top25_from_scores(w1.slots, w1_oof_sc, key_map, workers=args.workers)
        w1_rr, w1_rk, key_map = eval_issued_rr(w1_iss, w1.owners, key_map, workers=args.workers)

        full_bundle = _fit_one_bundle(w1.slots, w1_truth, w1.owners, sf_weights, spec)
        h1_sc, _, _ = _score_with_bundle(h1.slots, full_bundle, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
        h1_phys = full_bundle.pure_physics.score(h1.slots, group=("qid",))
        h1_iss, key_map = issue_top25_from_scores(h1.slots, h1_sc, key_map, workers=args.workers)
        h1_rr, h1_rk, key_map = eval_issued_rr(h1_iss, h1.owners, key_map, workers=args.workers)

        np_sc, _, _ = _score_with_bundle(np500.slots, full_bundle, sf_weights, use_e2e_p_absent=spec.use_e2e_p_absent)
        np_phys = full_bundle.pure_physics.score(np500.slots, group=("qid",))
        np_iss, key_map = issue_top25_from_scores(np500.slots, np_sc, key_map, workers=args.workers)
        np_rr, np_rk, key_map = eval_issued_rr(np_iss, np500.owners, key_map, workers=args.workers)

        sg_res = _eval_swapguard(full_bundle.pure_physics, sg_r, sg_p)
        sg_r_sc = full_bundle.pure_physics.score(sg_r, group=("qid",))
        sg_p_sc = full_bundle.pure_physics.score(sg_p, group=("qid",))

        print(
            f"  Parity check: W1={w1_rr.mean():.5f} | H1={h1_rr.mean():.5f} | NP500={np_rr.mean():.5f} | "
            f"SG={sg_res['right_mrr']:.5f}/{sg_res['perm_mrr']:.5f}/{sg_res['median_rho']:.4f}",
            flush=True,
        )

        print("[3/4] Extracting Top-40 rosters, Top-8 same-formula finalists, & spectrum metadata...", flush=True)
        w1_flags = _query_spectra_flags(
            DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet",
            DATA / "corpus/spectra_store",
            w1.owners["qid"].to_list(),
        )
        h1_flags = _query_spectra_flags(
            DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            h1.owners["qid"].to_list(),
        )
        np_flags = _query_spectra_flags(
            DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
            DATA / "bench/np-series/input-v1/input/spectra_store",
            np500.owners["qid"].to_list(),
        )

        w1_owners_out = w1.owners.with_columns(
            pl.Series("fold", w1_folds, dtype=pl.Int32),
            pl.Series("v11_rr", w1_rr, dtype=pl.Float64),
            pl.Series("v11_rank", w1_rk, dtype=pl.Int32),
        ).join(w1_flags, on="qid", how="left", maintain_order="left")
        h1_owners_out = h1.owners.with_columns(
            pl.Series("v11_rr", h1_rr, dtype=pl.Float64),
            pl.Series("v11_rank", h1_rk, dtype=pl.Int32),
        ).join(h1_flags, on="qid", how="left", maintain_order="left")
        np_owners_out = np500.owners.with_columns(
            pl.Series("v11_rr", np_rr, dtype=pl.Float64),
            pl.Series("v11_rank", np_rk, dtype=pl.Int32),
        ).join(np_flags, on="qid", how="left", maintain_order="left")

        w1_r40, w1_sf8, key_map, w1_eb = _extract_top_tables(w1.slots, w1_oof_sc, w1_oof_phys, w1.owners, key_map, workers=args.workers)
        h1_r40, h1_sf8, key_map, h1_eb = _extract_top_tables(h1.slots, h1_sc, h1_phys, h1.owners, key_map, workers=args.workers)
        np_r40, np_sf8, key_map, np_eb = _extract_top_tables(np500.slots, np_sc, np_phys, np500.owners, key_map, workers=args.workers)

        # Save SwapGuard right & perm tables with v11 pure-physics scores and Top-8 same-formula selection
        def _export_sg(df: pl.DataFrame, sc: np.ndarray, name: str) -> dict:
            d = df.select("qid", "ik14", "row", "smiles", "formula", "is_true", "fwd5_bilat", "fwd5_ll", "fwd45_tta_ll", "specuni_norag", "e2e_score", "tc_v3_rag").with_columns(
                pl.Series("v11_phys", np.asarray(sc, dtype=np.float64)).fill_nan(None)
            )
            d = d.sort(["qid", "v11_phys", "ik14"], descending=[False, True, False], nulls_last=True).with_columns(
                phys_rank=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32)
            )
            d.write_parquet(out_dir / f"{name}_all.parquet")
            top8 = d.filter(pl.col("phys_rank") <= 8)
            top8.write_parquet(out_dir / f"{name}_top8.parquet")
            return {"rows_all": int(d.height), "rows_top8": int(top8.height), "qids": int(d["qid"].n_unique())}

        sg_r_meta = _export_sg(sg_r, sg_r_sc, "sg_right")
        sg_p_meta = _export_sg(sg_p, sg_p_sc, "sg_perm")

        w1_owners_out.write_parquet(out_dir / "w1_owners.parquet")
        w1_r40.write_parquet(out_dir / "w1_roster40.parquet")
        w1_sf8.write_parquet(out_dir / "w1_top8.parquet")

        h1_owners_out.write_parquet(out_dir / "h1_owners.parquet")
        h1_r40.write_parquet(out_dir / "h1_roster40.parquet")
        h1_sf8.write_parquet(out_dir / "h1_top8.parquet")

        np_owners_out.write_parquet(out_dir / "np500_owners.parquet")
        np_r40.write_parquet(out_dir / "np500_roster40.parquet")
        np_sf8.write_parquet(out_dir / "np500_top8.parquet")

        # Per-slice error budget on W1 (EnvNP, C1, C2, C3, dual-pol C2)
        def _slice_stats(own_df: pl.DataFrame, sf_df: pl.DataFrame, mask: np.ndarray) -> dict:
            sub_o = own_df.filter(pl.Series(mask))
            qset = set(sub_o["qid"].to_list())
            sub_sf = sf_df.filter(pl.col("qid").is_in(list(qset)))
            t_sf = sub_sf.filter("is_true")
            n_q = sub_o.height
            r2_5 = int(((sub_o["v11_rank"] >= 2) & (sub_o["v11_rank"] <= 5)).sum())
            sf_r2_5 = int(((t_sf["v11_rank"] >= 2) & (t_sf["v11_rank"] <= 5)).sum())
            sf_loss = t_sf.filter(pl.col("v11_rank") >= 2)
            headroom = float((1.0 - 1.0 / sf_loss["v11_rank"].to_numpy()).sum() / max(1, n_q)) if sf_loss.height else 0.0
            return {
                "n": n_q,
                "v11_mrr": round(float(sub_o["v11_rr"].mean()), 5) if n_q else 0.0,
                "dual_pol_frac": round(float(sub_o["dual_polarity"].mean()), 4) if n_q else 0.0,
                "multi_ce_frac": round(float(sub_o["multi_ce"].mean()), 4) if n_q else 0.0,
                "stepped_ce_frac": round(float(sub_o["has_stepped_ce"].mean()), 4) if n_q else 0.0,
                "truth_r2_5": r2_5,
                "sf_top8_truth_r2_5": sf_r2_5,
                "sf_top8_mrr_headroom": round(headroom, 5),
            }

        w1_slices = {
            "all": _slice_stats(w1_owners_out, w1_sf8, np.ones(w1_owners_out.height, dtype=bool)),
            "envnp": _slice_stats(w1_owners_out, w1_sf8, (w1_owners_out["pool"] == "np").to_numpy()),
            "C1": _slice_stats(w1_owners_out, w1_sf8, (w1_owners_out["cls"] == "C1").to_numpy()),
            "C2": _slice_stats(w1_owners_out, w1_sf8, (w1_owners_out["cls"] == "C2").to_numpy()),
            "C3": _slice_stats(w1_owners_out, w1_sf8, (w1_owners_out["cls"] == "C3").to_numpy()),
            "C2_dual_pol": _slice_stats(
                w1_owners_out, w1_sf8, ((w1_owners_out["cls"] == "C2") & w1_owners_out["dual_polarity"]).to_numpy()
            ),
            "envnp_dual_pol": _slice_stats(
                w1_owners_out, w1_sf8, ((w1_owners_out["pool"] == "np") & w1_owners_out["dual_polarity"]).to_numpy()
            ),
        }

        summary = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "parity": {
                "w1_mrr": round(float(w1_rr.mean()), 5),
                "h1_mrr": round(float(h1_rr.mean()), 5),
                "np500_mrr": round(float(np_rr.mean()), 5),
                "swapguard": sg_res,
            },
            "error_budget": {
                "w1": w1_eb,
                "w1_slices": w1_slices,
                "h1": h1_eb,
                "h1_meta": _slice_stats(h1_owners_out, h1_sf8, np.ones(h1_owners_out.height, dtype=bool)),
                "np500": np_eb,
                "np500_meta": _slice_stats(np_owners_out, np_sf8, np.ones(np_owners_out.height, dtype=bool)),
            },
            "swapguard_exports": {"right": sg_r_meta, "perm": sg_p_meta},
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[4/4] Summary:", json.dumps(summary["error_budget"], indent=2), flush=True)


if __name__ == "__main__":
    main()
