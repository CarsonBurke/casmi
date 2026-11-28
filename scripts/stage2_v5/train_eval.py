"""Train and evaluate Stage2-v5 decoupled 4-engine (including dual-writer v4+v5) family-OOF LightGBM rankers.

Runs apples-to-apples 5-fold family-held CV across:
  1. W1 disjoint_1713 (both K128 native AND full 853,685-row shelf, pure 4-engine + with-S1 shelf,
     including non-NP cleared evaluation and non-NP cleared training copies for domain-shift robustness)
  2. W1 strict_2736 (both K128 native AND full ~1.36M shelf, split by disjoint vs donor_overlap)
  3. H1-154 (Zero-Shot W1-disjoint -> H1, Zero-Shot W1-strict -> H1, AND in-panel 5-fold H1 OOF;
     reports overall, heavy >= 550 Da, top-1, and exact true-first preservation vs stage2_score)
  4. NP500 (5-fold family-OOF with physical scan veto + shared training-fold spread_floor + swap_clean
     physics hygiene, PLUS Zero-Shot W1 -> NP500; reports right MRR, table_perm <= 0.100, rho <= 0.25)

All three prior-calibration arms (``noprov``, ``nopop``, ``capped_prior``) are evaluated in one CPU run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import compile_cache, receipt, usage
from casmi.stage2_v5.features import GRAPH_PREFIX, masked_graph_features
from scripts.compset_align.read import _rhos
from scripts.four_engine_regime import fusion
from scripts.frontier_autopsy.ranking import Layout, values
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds
from scripts.stage2_v5.features import (
    ARMS,
    FeatureSpec,
    PanelFeatureCache,
    SpreadFloors,
    build_features,
    clear_np_db_features,
    drop_writer_features,
    fit_spread_floors,
)
from scripts.stage2_v5.panels import (
    DEFAULT_E2E_DIR,
    DEFAULT_FWD_DIR,
    DEFAULT_TC_DIR,
    DEFAULT_WRITER_V5_DIR,
    load_panels,
)

FeatureExtension = Callable[[pl.DataFrame, np.ndarray, FeatureSpec], tuple[np.ndarray, FeatureSpec]]


def _lgb_params(spec: FeatureSpec, *, num_leaves: int, min_child_samples: int, lr: float, threads: int) -> dict:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [25],
        "lambdarank_truncation_level": 25,
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "monotone_constraints": list(spec.monotone),
        "deterministic": True,
        "force_col_wise": True,
        "seed": 0,
        "verbose": -1,
        "n_jobs": threads,
    }


def _query_groups(q_idx: np.ndarray, n_q: int, q_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices (grouped contiguously by qid) and LightGBM group sizes for selected queries."""
    row_ix = np.flatnonzero(q_mask[q_idx])
    counts = np.bincount(q_idx[row_ix], minlength=n_q)
    groups = counts[q_mask]
    groups = groups[groups > 0]
    return row_ix, groups


def _member_truth_queries(rows: pl.DataFrame, q_idx: np.ndarray, n_q: int) -> np.ndarray:
    """Boolean mask [n_q] of queries whose truth candidate carries any NP-DB or generation annotation."""
    np_cols = [c for c in ("in_coconut", "in_lotus", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas", "generated") if c in rows.columns]
    if not np_cols:
        return np.zeros(n_q, dtype=bool)
    is_t = rows["is_true"].fill_null(False).to_numpy()
    has_np = np.zeros(len(rows), dtype=bool)
    for c in np_cols:
        has_np |= rows[c].fill_null(False).cast(pl.Boolean).to_numpy()
    out = np.zeros(n_q, dtype=bool)
    out[q_idx[is_t & has_np]] = True
    return out


def _fit_one_booster(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    spec: FeatureSpec,
    *,
    rounds: int,
    num_leaves: int,
    min_child_samples: int,
    lr: float,
    threads: int,
    weights_train: np.ndarray | None = None,
) -> lgb.Booster:
    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        group=groups_train,
        weight=weights_train,
        feature_name=list(spec.names),
        free_raw_data=True,
    )
    params = _lgb_params(
        spec,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        lr=lr,
        threads=threads,
    )
    return lgb.train(params, dtrain, num_boost_round=rounds)


def _feature_gain_summary(boosters: list[lgb.Booster], names: tuple[str, ...]) -> dict[str, float]:
    gains = np.mean([b.feature_importance(importance_type="gain") for b in boosters], axis=0)
    tot = float(gains.sum())
    if tot <= 0.0:
        return {}
    shares = {n: round(float(g / tot), 4) for n, g in zip(names, gains, strict=True)}
    return dict(sorted(shares.items(), key=lambda kv: -kv[1])[:20])


def _block_gain_summary(boosters: list[lgb.Booster], names: tuple[str, ...]) -> dict[str, float]:
    gains = np.mean([b.feature_importance(importance_type="gain") for b in boosters], axis=0)
    tot = float(gains.sum())
    if tot <= 0.0:
        return {}
    blocks: dict[str, float] = {}
    for n, g in zip(names, gains, strict=True):
        if n.startswith("e2e_"):
            b = "e2e"
        elif n.startswith("fwd_"):
            b = "forward"
        elif n.startswith("tc_"):
            b = "treecross"
        elif n.startswith("writer_"):
            b = "writer"
        elif n.startswith(GRAPH_PREFIX):
            b = "structural_consensus"
        elif n.startswith("s1_"):
            b = "stage1_shelf"
        elif n.startswith("cap_"):
            b = "capped_popularity"
        elif n.startswith("in_") or n.startswith("formula_") or n in (
            "generated",
            "n_curated_dbs",
            "n_routes_log",
            "np_likeness",
            "log_formula_n_cands",
            "is_known_db",
            "is_novel_only",
        ):
            b = "curated_db"
        elif n.startswith(("core_phys_", "core_n_", "phys_", "two_cut", "rag_agree", "n_engines")):
            b = "consensus_2cut"
        else:
            b = "acq_context"
        blocks[b] = blocks.get(b, 0.0) + float(g / tot)
    return {k: round(v, 4) for k, v in sorted(blocks.items(), key=lambda kv: -kv[1])}


def fit_oof_panel(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    arm: str,
    include_s1: bool,
    include_shelf_flag: bool,
    rounds: int,
    num_leaves: int,
    min_child_samples: int,
    lr: float,
    threads: int,
    swap_clean: bool = False,
    non_np_share: float = 0.0,
    writer_drop_share: float = 0.0,
    swapped_rows: pl.DataFrame | None = None,
    swapped_queries: pl.DataFrame | None = None,
    cache: PanelFeatureCache | None = None,
    swap_cache: PanelFeatureCache | None = None,
    extra_features: FeatureExtension | None = None,
) -> dict:
    """5-fold family-held LightGBM OOF fit with cached panel arrays, optional non-NP copies & SwapGuard."""
    rows = rows.sort("qid", "ik14")
    queries = queries.sort("qid")
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    folds, fold_src = family_folds(queries)
    if sorted(np.unique(folds)) != list(range(5)):
        raise ValueError("expected 5 complete family folds")

    y_all = rows["is_true"].cast(pl.Int32).to_numpy()
    oof_scores = np.full(len(rows), np.nan, dtype=np.float64)
    oof_non_np = np.full(len(rows), np.nan, dtype=np.float64) if (arm != "noprov" and non_np_share > 0.0) else None
    swap_scores = np.full(len(swapped_rows), np.nan, dtype=np.float64) if swapped_rows is not None else None
    boosters: list[lgb.Booster] = []
    fold_floors: list[SpreadFloors] = []
    spec_ref: FeatureSpec | None = None

    q_idx, n_q = cache.q_idx, cache.n_q
    member_q = _member_truth_queries(rows, q_idx, n_q) if (arm != "noprov" and non_np_share > 0.0) else np.zeros(n_q, dtype=bool)

    if swapped_rows is not None and swapped_queries is not None:
        swapped_rows = swapped_rows.sort("qid", "ik14")
        swapped_queries = swapped_queries.sort("qid")
        if swap_cache is None:
            swap_cache = PanelFeatureCache.from_panel(swapped_rows, swapped_queries)

    for outer in range(5):
        held = folds == outer
        train = fusion.physical_train_mask(queries, swapped_queries, held) if swapped_queries is not None else ~held
        if not np.any(train):
            raise ValueError(f"fold {outer} has zero eligible training queries")

        floors = fit_spread_floors(rows, queries, train, include_s1=include_s1, cache=cache)
        fold_floors.append(floors)
        X, spec = build_features(
            rows,
            queries,
            floors,
            arm=arm,
            include_s1=include_s1,
            include_shelf_flag=include_shelf_flag,
            swap_clean=swap_clean,
            cache=cache,
        )
        if extra_features is not None:
            X, spec = extra_features(rows, X, spec)
        spec_ref = spec

        tr_ix, tr_groups = _query_groups(q_idx, n_q, train)
        X_tr_parts: list[np.ndarray] = [X[tr_ix]]
        y_tr_parts: list[np.ndarray] = [y_all[tr_ix]]
        g_tr_parts: list[np.ndarray] = [tr_groups]
        use_nnp = arm != "noprov" and non_np_share > 0.0
        use_wd = writer_drop_share > 0.0 and not swap_clean

        wd_graph = masked_graph_features(cache, floors) if use_wd else None
        if use_nnp or use_wd:
            w_orig = np.where(member_q[q_idx[tr_ix]], 1.0 - non_np_share, 1.0) if use_nnp else np.ones(len(tr_ix), dtype=np.float64)
            w_tr_parts: list[np.ndarray] = [w_orig * (1.0 - writer_drop_share) if use_wd else w_orig]
            if use_wd:
                graph = wd_graph[tr_ix] if wd_graph is not None else None
                X_tr_parts.append(drop_writer_features(X_tr_parts[0], spec, graph=graph))
                y_tr_parts.append(y_all[tr_ix])
                g_tr_parts.append(tr_groups)
                w_tr_parts.append(w_orig * writer_drop_share)

            # Append NP-DB-cleared copies strictly inside the training fold (exact casmi.rank non_np_share pattern).
            if use_nnp:
                tr_mem = train & member_q
                if np.any(tr_mem):
                    mem_ix, mem_groups = _query_groups(q_idx, n_q, tr_mem)
                    X_cleared = clear_np_db_features(X[mem_ix], spec)
                    w_copy = np.full(len(mem_ix), non_np_share, dtype=np.float64)
                    X_tr_parts.append(X_cleared)
                    y_tr_parts.append(y_all[mem_ix])
                    g_tr_parts.append(mem_groups)
                    w_tr_parts.append(w_copy * (1.0 - writer_drop_share) if use_wd else w_copy)
                    if use_wd:
                        graph = wd_graph[mem_ix] if wd_graph is not None else None
                        X_tr_parts.append(drop_writer_features(X_cleared, spec, graph=graph))
                        y_tr_parts.append(y_all[mem_ix])
                        g_tr_parts.append(mem_groups)
                        w_tr_parts.append(w_copy * writer_drop_share)

            X_tr = np.vstack(X_tr_parts)
            y_tr = np.concatenate(y_tr_parts)
            g_tr = np.concatenate(g_tr_parts)
            w_tr: np.ndarray | None = np.concatenate(w_tr_parts)
        else:
            X_tr, y_tr, g_tr, w_tr = X[tr_ix], y_all[tr_ix], tr_groups, None

        va_ix = np.flatnonzero(held[q_idx])
        booster = _fit_one_booster(
            X_tr,
            y_tr,
            g_tr,
            spec,
            rounds=rounds,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            lr=lr,
            threads=threads,
            weights_train=w_tr,
        )
        oof_scores[va_ix] = booster.predict(X[va_ix])
        if oof_non_np is not None:
            oof_non_np[va_ix] = booster.predict(clear_np_db_features(X[va_ix], spec))
        boosters.append(booster)

        if swapped_rows is not None and swapped_queries is not None and swap_scores is not None and swap_cache is not None:
            X_sw, sw_spec = build_features(
                swapped_rows,
                swapped_queries,
                floors,
                arm=arm,
                include_s1=include_s1,
                include_shelf_flag=include_shelf_flag,
                swap_clean=swap_clean,
                cache=swap_cache,
            )
            if extra_features is not None:
                X_sw, sw_spec = extra_features(swapped_rows, X_sw, sw_spec)
                if sw_spec != spec:
                    raise ValueError("swapped feature extension differs from the right spectrum")
            sw_ix = np.flatnonzero(held[swap_cache.q_idx])
            swap_scores[sw_ix] = booster.predict(X_sw[sw_ix])

    assert spec_ref is not None
    layout = Layout.from_rows(rows, queries)
    rr = layout.rr(oof_scores)
    res: dict = {
        "arm": arm,
        "include_s1": include_s1,
        "include_shelf_flag": include_shelf_flag,
        "swap_clean": swap_clean,
        "non_np_share": non_np_share,
        "writer_drop_share": writer_drop_share,
        "n_features": len(spec_ref.names),
        "folds_source": fold_src,
        "mrr": round(float(rr.mean()), 5),
        "top1": round(float((rr == 1.0).mean()), 5),
        "rr": rr,
        "scores": oof_scores,
        "boosters": boosters,
        "floors": fold_floors,
        "spec": spec_ref,
        "top_features": _feature_gain_summary(boosters, spec_ref.names),
        "block_gains": _block_gain_summary(boosters, spec_ref.names),
    }
    if oof_non_np is not None:
        rr_nnp = layout.rr(oof_non_np)
        res["non_np_mrr"] = round(float(rr_nnp.mean()), 5)
    if swapped_rows is not None and swapped_queries is not None and swap_scores is not None:
        swap_layout = Layout.from_rows(swapped_rows, swapped_queries)
        swap_rr = swap_layout.rr(swap_scores)
        right_df = rows.select("qid", "ik14", "key").with_columns(pl.Series("score", oof_scores))
        perm_df = swapped_rows.select("qid", "ik14", "key").with_columns(pl.Series("score", swap_scores))
        rho_map, _ = _rhos(right_df, perm_df, ("score",), queries)
        med_rho = rho_map["score"]["median_rho"]
        perm_mrr = float(swap_rr.mean())
        res["swap"] = {
            "perm_mrr": round(perm_mrr, 5),
            "median_rho": None if med_rho is None else round(float(med_rho), 5),
            "passed": bool(perm_mrr <= fusion.PERM_CAP and med_rho is not None and med_rho <= fusion.RHO_CAP),
        }
    return res


def predict_zero_shot(
    boosters: list[lgb.Booster],
    fold_floors: list[SpreadFloors],
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    arm: str,
    include_s1: bool,
    include_shelf_flag: bool,
    swap_clean: bool = False,
    cache: PanelFeatureCache | None = None,
) -> np.ndarray:
    """Average standardized predictions from an ensemble of fold boosters (zero target labels touched)."""
    rows = rows.sort("qid", "ik14")
    queries = queries.sort("qid")
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    q_idx, n_q = cache.q_idx, cache.n_q
    q_cnt = np.maximum(cache.q_counts, 1.0)
    preds = np.zeros(len(rows), dtype=np.float64)
    for booster, floors in zip(boosters, fold_floors, strict=True):
        X, _ = build_features(
            rows,
            queries,
            floors,
            arm=arm,
            include_s1=include_s1,
            include_shelf_flag=include_shelf_flag,
            swap_clean=swap_clean,
            cache=cache,
        )
        p = booster.predict(X)
        means = np.bincount(q_idx, weights=p, minlength=n_q) / q_cnt
        cent = p - means[q_idx]
        stds = np.sqrt(np.bincount(q_idx, weights=cent * cent, minlength=n_q) / q_cnt)
        denom = np.where(stds[q_idx] > 1e-12, stds[q_idx], 1.0)
        preds += cent / denom
    preds /= len(boosters)
    return preds


def _slice_report(
    queries: pl.DataFrame,
    rr_map: dict[str, np.ndarray],
    baseline_keys: tuple[str, ...],
) -> dict:
    fams = queries["family"].to_numpy()
    masks: dict[str, np.ndarray] = {"all": np.ones(len(queries), dtype=bool)}
    if "physical_neutral_mass" in queries.columns:
        hm = queries["physical_neutral_mass"].fill_null(0.0).to_numpy() >= 550.0
        if hm.any():
            masks["heavy_550"] = hm
    if "is_disjoint" in queries.columns:
        dj = queries["is_disjoint"].fill_null(False).to_numpy()
        masks["disjoint"] = dj
        masks["donor_overlap"] = ~dj
    for col in ("pool", "cell"):
        if col in queries.columns:
            for v in sorted(queries[col].drop_nulls().unique().to_list()):
                masks[f"{col}/{v}"] = queries[col].to_numpy() == v

    out: dict = {}
    for tag, m in masks.items():
        if not m.any():
            continue
        sec = {
            "n": int(m.sum()),
            "mrr": {k: round(float(v[m].mean()), 5) for k, v in rr_map.items()},
            "paired_vs_base": {},
        }
        for k, v in rr_map.items():
            if k in baseline_keys:
                continue
            for bk in baseline_keys:
                if bk in rr_map:
                    sec["paired_vs_base"][f"{k}_vs_{bk}"] = paired((v - rr_map[bk])[m], fams[m])
        out[tag] = sec
    return out


def _h1_preservation(rr_new: np.ndarray, rr_base: np.ndarray) -> dict[str, float | int]:
    base_top1 = rr_base == 1.0
    new_top1 = rr_new == 1.0
    kept = int((base_top1 & new_top1).sum())
    lost = int((base_top1 & ~new_top1).sum())
    gained = int((~base_top1 & new_top1).sum())
    n_base = int(base_top1.sum())
    return {
        "base_top1": n_base,
        "new_top1": int(new_top1.sum()),
        "kept": kept,
        "lost": lost,
        "gained": gained,
        "preservation_rate": round(kept / max(n_base, 1), 4),
    }


def _baseline_rrs(rows: pl.DataFrame, queries: pl.DataFrame, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    layout = Layout.from_rows(rows, queries)
    return {c: layout.rr(values(rows, c)) for c in names if c in rows.columns}


def run_stage2_v5(
    data: Path,
    out: Path,
    *,
    e2e_dir: Path | None,
    fwd_dir: Path | None,
    tc_dir: Path | None,
    writer_dir: Path | None,
    writer_v5_dir: Path | None,
    arms: tuple[str, ...] = ARMS,
    rounds: int = 300,
    lr: float = 0.04,
    non_np_share: float = 0.45,
    writer_drop_share: float = 0.50,
    include_w1_strict: bool = True,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    threads = max(1, min(compile_cache.grant(), 8))
    t0 = monotonic()

    with usage.Scope() as scope:
        panels = load_panels(
            data,
            e2e_dir=e2e_dir,
            fwd_dir=fwd_dir,
            tc_dir=tc_dir,
            writer_dir=writer_dir,
            writer_v5_dir=writer_v5_dir,
            include_w1_strict=include_w1_strict,
        )
        print(
            f"Loaded panels in {monotonic() - t0:.1f}s "
            f"(threads={threads}, non_np_share={non_np_share}, writer_drop_share={writer_drop_share})",
            flush=True,
        )

        report: dict = {
            "format": "stage2-v5.3-pct-corephys-v1",
            "config": {
                "arms": list(arms),
                "rounds": rounds,
                "lr": lr,
                "non_np_share": non_np_share,
                "writer_drop_share": writer_drop_share,
                "threads": threads,
                "include_w1_strict": include_w1_strict,
            },
            "provenance": {k: v.provenance for k, v in panels.items()},
            "panels": {},
        }

        # --- 1. W1 disjoint_1713: Native K128 (pure 4-eng & +S1) + Full Shelf (4-eng & +S1) ---
        w1d = panels["w1-disjoint"]
        w1_bases = ("noprov", "noprov_2q", "nopop", "nopop_2q", "full", "full_2q")
        w1d_k128_cache = PanelFeatureCache.from_panel(w1d.rows, w1d.queries)
        w1d_k128_rr = _baseline_rrs(w1d.rows, w1d.queries, w1_bases)
        w1d_k128_fits: dict[str, dict] = {}
        w1d_k128_s1_fits: dict[str, dict] = {}
        w1d_k128_meta: dict[str, dict] = {}

        for arm in arms:
            nnp = non_np_share if arm != "noprov" else 0.0
            fit = fit_oof_panel(
                w1d.rows,
                w1d.queries,
                arm=arm,
                include_s1=False,
                include_shelf_flag=False,
                rounds=rounds,
                num_leaves=31,
                min_child_samples=50,
                lr=lr,
                threads=threads,
                non_np_share=nnp,
                writer_drop_share=writer_drop_share,
                cache=w1d_k128_cache,
            )
            w1d_k128_fits[arm] = fit
            w1d_k128_rr[f"v5_{arm}"] = fit["rr"]
            w1d_k128_meta[f"v5_{arm}"] = {
                "mrr": fit["mrr"],
                "top1": fit["top1"],
                "non_np_mrr": fit.get("non_np_mrr"),
                "n_features": fit["n_features"],
                "block_gains": fit["block_gains"],
                "top_features": fit["top_features"],
            }
            print(
                f"[w1-disjoint K128 pure4] {arm}: MRR={fit['mrr']:.5f} top1={fit['top1']:.5f} non_np={fit.get('non_np_mrr')}",
                flush=True,
            )

            fit_s1 = fit_oof_panel(
                w1d.rows,
                w1d.queries,
                arm=arm,
                include_s1=True,
                include_shelf_flag=False,
                rounds=rounds,
                num_leaves=31,
                min_child_samples=50,
                lr=lr,
                threads=threads,
                non_np_share=nnp,
                writer_drop_share=writer_drop_share,
                cache=w1d_k128_cache,
            )
            w1d_k128_s1_fits[arm] = fit_s1
            w1d_k128_rr[f"v5_s1_{arm}"] = fit_s1["rr"]
            w1d_k128_meta[f"v5_s1_{arm}"] = {
                "mrr": fit_s1["mrr"],
                "top1": fit_s1["top1"],
                "non_np_mrr": fit_s1.get("non_np_mrr"),
                "n_features": fit_s1["n_features"],
                "block_gains": fit_s1["block_gains"],
                "top_features": fit_s1["top_features"],
            }
            print(
                f"[w1-disjoint K128 +S1]   {arm}: MRR={fit_s1['mrr']:.5f} top1={fit_s1['top1']:.5f} non_np={fit_s1.get('non_np_mrr')}",
                flush=True,
            )

        report["panels"]["w1-disjoint-k128"] = {
            "queries": len(w1d.queries),
            "rows": len(w1d.rows),
            "models": w1d_k128_meta,
            "slices": _slice_report(w1d.queries, w1d_k128_rr, w1_bases),
        }

        assert w1d.shelf is not None
        w1d_sh_cache = PanelFeatureCache.from_panel(w1d.shelf, w1d.queries)
        w1d_sh_rr = _baseline_rrs(w1d.shelf, w1d.queries, w1_bases)
        w1d_sh_meta: dict[str, dict] = {}
        for mode_tag, inc_s1 in (("shelf4", False), ("shelf_s1", True)):
            for arm in arms:
                nnp = non_np_share if arm != "noprov" else 0.0
                fit = fit_oof_panel(
                    w1d.shelf,
                    w1d.queries,
                    arm=arm,
                    include_s1=inc_s1,
                    include_shelf_flag=True,
                    rounds=rounds,
                    num_leaves=31,
                    min_child_samples=80,
                    lr=lr,
                    threads=threads,
                    non_np_share=nnp,
                    writer_drop_share=writer_drop_share,
                    cache=w1d_sh_cache,
                )
                key = f"v5_{mode_tag}_{arm}"
                w1d_sh_rr[key] = fit["rr"]
                w1d_sh_meta[key] = {
                    "mrr": fit["mrr"],
                    "top1": fit["top1"],
                    "non_np_mrr": fit.get("non_np_mrr"),
                    "n_features": fit["n_features"],
                    "block_gains": fit["block_gains"],
                    "top_features": fit["top_features"],
                }
                print(
                    f"[w1-disjoint SHELF {mode_tag}] {arm}: MRR={fit['mrr']:.5f} top1={fit['top1']:.5f} non_np={fit.get('non_np_mrr')}",
                    flush=True,
                )

        report["panels"]["w1-disjoint-shelf"] = {
            "queries": len(w1d.queries),
            "rows": len(w1d.shelf),
            "models": w1d_sh_meta,
            "slices": _slice_report(w1d.queries, w1d_sh_rr, w1_bases),
        }

        # --- 2. W1 strict_2736: Native K128 + Full Shelf ---
        w1s_k128_fits: dict[str, dict] = {}
        w1s_k128_s1_fits: dict[str, dict] = {}
        if include_w1_strict and "w1-strict" in panels:
            w1s = panels["w1-strict"]
            w1s_k128_cache = PanelFeatureCache.from_panel(w1s.rows, w1s.queries)
            w1s_k128_rr = _baseline_rrs(w1s.rows, w1s.queries, w1_bases)
            w1s_k128_meta: dict[str, dict] = {}
            for arm in arms:
                nnp = non_np_share if arm != "noprov" else 0.0
                fit = fit_oof_panel(
                    w1s.rows,
                    w1s.queries,
                    arm=arm,
                    include_s1=False,
                    include_shelf_flag=False,
                    rounds=rounds,
                    num_leaves=31,
                    min_child_samples=50,
                    lr=lr,
                    threads=threads,
                    non_np_share=nnp,
                    writer_drop_share=writer_drop_share,
                    cache=w1s_k128_cache,
                )
                w1s_k128_fits[arm] = fit
                w1s_k128_rr[f"v5_{arm}"] = fit["rr"]
                w1s_k128_meta[f"v5_{arm}"] = {
                    "mrr": fit["mrr"],
                    "top1": fit["top1"],
                    "non_np_mrr": fit.get("non_np_mrr"),
                    "block_gains": fit["block_gains"],
                }
                print(
                    f"[w1-strict K128 pure4] {arm}: MRR={fit['mrr']:.5f} top1={fit['top1']:.5f} non_np={fit.get('non_np_mrr')}",
                    flush=True,
                )

                fit_s1 = fit_oof_panel(
                    w1s.rows,
                    w1s.queries,
                    arm=arm,
                    include_s1=True,
                    include_shelf_flag=False,
                    rounds=rounds,
                    num_leaves=31,
                    min_child_samples=50,
                    lr=lr,
                    threads=threads,
                    non_np_share=nnp,
                    writer_drop_share=writer_drop_share,
                    cache=w1s_k128_cache,
                )
                w1s_k128_s1_fits[arm] = fit_s1
                w1s_k128_rr[f"v5_s1_{arm}"] = fit_s1["rr"]
                w1s_k128_meta[f"v5_s1_{arm}"] = {
                    "mrr": fit_s1["mrr"],
                    "top1": fit_s1["top1"],
                    "non_np_mrr": fit_s1.get("non_np_mrr"),
                    "block_gains": fit_s1["block_gains"],
                }
                print(
                    f"[w1-strict K128 +S1]   {arm}: MRR={fit_s1['mrr']:.5f} top1={fit_s1['top1']:.5f} non_np={fit_s1.get('non_np_mrr')}",
                    flush=True,
                )

            report["panels"]["w1-strict-k128"] = {
                "queries": len(w1s.queries),
                "rows": len(w1s.rows),
                "models": w1s_k128_meta,
                "slices": _slice_report(w1s.queries, w1s_k128_rr, w1_bases),
            }

            assert w1s.shelf is not None
            w1s_sh_cache = PanelFeatureCache.from_panel(w1s.shelf, w1s.queries)
            w1s_sh_rr = _baseline_rrs(w1s.shelf, w1s.queries, w1_bases)
            w1s_sh_meta: dict[str, dict] = {}
            for mode_tag, inc_s1 in (("shelf4", False), ("shelf_s1", True)):
                for arm in arms:
                    nnp = non_np_share if arm != "noprov" else 0.0
                    fit = fit_oof_panel(
                        w1s.shelf,
                        w1s.queries,
                        arm=arm,
                        include_s1=inc_s1,
                        include_shelf_flag=True,
                        rounds=rounds,
                        num_leaves=31,
                        min_child_samples=100,
                        lr=lr,
                        threads=threads,
                        non_np_share=nnp,
                        writer_drop_share=writer_drop_share,
                        cache=w1s_sh_cache,
                    )
                    key = f"v5_{mode_tag}_{arm}"
                    w1s_sh_rr[key] = fit["rr"]
                    w1s_sh_meta[key] = {
                        "mrr": fit["mrr"],
                        "top1": fit["top1"],
                        "non_np_mrr": fit.get("non_np_mrr"),
                        "block_gains": fit["block_gains"],
                    }
                    print(
                        f"[w1-strict SHELF {mode_tag}] {arm}: MRR={fit['mrr']:.5f} top1={fit['top1']:.5f} non_np={fit.get('non_np_mrr')}",
                        flush=True,
                    )

            report["panels"]["w1-strict-shelf"] = {
                "queries": len(w1s.queries),
                "rows": len(w1s.shelf),
                "models": w1s_sh_meta,
                "slices": _slice_report(w1s.queries, w1s_sh_rr, w1_bases),
            }

        # --- 3. H1-154: Zero-Shot W1 -> H1 Transfer + In-Panel 5-Fold H1 OOF ---
        h1 = panels["h1-k128"]
        h1_cache = PanelFeatureCache.from_panel(h1.rows, h1.queries)
        h1_bases = ("stage2_score", "h1_release_stage2_2q")
        h1_rr = _baseline_rrs(h1.rows, h1.queries, h1_bases)
        h1_layout = Layout.from_rows(h1.rows, h1.queries)
        heavy_m = h1.queries["physical_neutral_mass"].fill_null(0.0).to_numpy() >= 550.0
        h1_pres: dict[str, dict] = {
            "h1_release_stage2_2q": _h1_preservation(h1_rr["h1_release_stage2_2q"], h1_rr["stage2_score"])
        }
        h1_meta: dict[str, dict] = {}

        for arm in arms:
            for src_tag, fits_dict, inc_s1 in (
                ("zs_w1d", w1d_k128_fits, False),
                ("zs_w1d_s1", w1d_k128_s1_fits, True),
                *(
                    (("zs_w1s", w1s_k128_fits, False), ("zs_w1s_s1", w1s_k128_s1_fits, True))
                    if w1s_k128_fits
                    else ()
                ),
            ):
                fobj = fits_dict[arm]
                pred = predict_zero_shot(
                    fobj["boosters"],
                    fobj["floors"],
                    h1.rows,
                    h1.queries,
                    arm=arm,
                    include_s1=inc_s1,
                    include_shelf_flag=False,
                    cache=h1_cache,
                )
                rr = h1_layout.rr(pred)
                k = f"{src_tag}_{arm}"
                h1_rr[k] = rr
                h1_pres[k] = _h1_preservation(rr, h1_rr["stage2_score"])
                h1_meta[k] = {
                    "mrr": round(float(rr.mean()), 5),
                    "heavy_550": round(float(rr[heavy_m].mean()), 5),
                    "top1": round(float((rr == 1.0).mean()), 5),
                }
                print(
                    f"[h1-154 {k}] all={rr.mean():.5f} heavy={rr[heavy_m].mean():.5f} "
                    f"pres={h1_pres[k]['kept']}/{h1_pres[k]['base_top1']} (+{h1_pres[k]['gained']}/-{h1_pres[k]['lost']})",
                    flush=True,
                )

            for mode_tag, inc_s1 in (("oof", False), ("oof_s1", True)):
                fit = fit_oof_panel(
                    h1.rows,
                    h1.queries,
                    arm=arm,
                    include_s1=inc_s1,
                    include_shelf_flag=False,
                    rounds=150,
                    num_leaves=15,
                    min_child_samples=30,
                    lr=0.04,
                    threads=threads,
                    cache=h1_cache,
                )
                k = f"h1_{mode_tag}_{arm}"
                h1_rr[k] = fit["rr"]
                h1_pres[k] = _h1_preservation(fit["rr"], h1_rr["stage2_score"])
                h1_meta[k] = {
                    "mrr": fit["mrr"],
                    "heavy_550": round(float(fit["rr"][heavy_m].mean()), 5),
                    "top1": fit["top1"],
                    "block_gains": fit["block_gains"],
                }
                print(
                    f"[h1-154 {k}] all={fit['mrr']:.5f} heavy={fit['rr'][heavy_m].mean():.5f} "
                    f"pres={h1_pres[k]['kept']}/{h1_pres[k]['base_top1']} (+{h1_pres[k]['gained']}/-{h1_pres[k]['lost']})",
                    flush=True,
                )

        report["panels"]["h1-k128"] = {
            "queries": len(h1.queries),
            "rows": len(h1.rows),
            "models": h1_meta,
            "true_first_preservation": h1_pres,
            "slices": _slice_report(h1.queries, h1_rr, h1_bases),
        }

        # --- 4. NP500: 5-Fold Family-OOF with SwapGuard (swap_clean noprov!) + Zero-Shot W1 -> NP500 ---
        np_r = panels["np500-table"]
        np_s = panels["np500-table_perm"]
        np_r_cache = PanelFeatureCache.from_panel(np_r.rows, np_r.queries)
        np_s_cache = PanelFeatureCache.from_panel(np_s.rows, np_s.queries)
        np_rr: dict[str, np.ndarray] = {}
        np_meta: dict[str, dict] = {}
        np_layout_r = Layout.from_rows(np_r.rows, np_r.queries)
        np_layout_s = Layout.from_rows(np_s.rows, np_s.queries)

        for arm in arms:
            use_swap_clean = arm == "noprov"
            fit = fit_oof_panel(
                np_r.rows,
                np_r.queries,
                arm=arm,
                include_s1=False,
                include_shelf_flag=False,
                rounds=200,
                num_leaves=15,
                min_child_samples=40,
                lr=0.04,
                threads=threads,
                swap_clean=use_swap_clean,
                swapped_rows=np_s.rows,
                swapped_queries=np_s.queries,
                cache=np_r_cache,
                swap_cache=np_s_cache,
            )
            np_rr[f"v5_{arm}"] = fit["rr"]
            np_meta[f"v5_{arm}"] = {
                "mrr": fit["mrr"],
                "top1": fit["top1"],
                "swap_clean": use_swap_clean,
                "swap": fit["swap"],
                "block_gains": fit["block_gains"],
                "top_features": fit["top_features"],
            }
            print(
                f"[np500 OOF] {arm} (swap_clean={use_swap_clean}): right={fit['mrr']:.5f} "
                f"perm={fit['swap']['perm_mrr']:.5f} rho={fit['swap']['median_rho']} PASS={fit['swap']['passed']}",
                flush=True,
            )

            # Zero-shot W1-disjoint -> NP500 (note: noprov transfer uses swap_clean=False W1 model; also fit swap_clean W1 noprov!)
            if arm == "noprov":
                w1d_sc_fit = fit_oof_panel(
                    w1d.rows,
                    w1d.queries,
                    arm="noprov",
                    include_s1=False,
                    include_shelf_flag=False,
                    rounds=rounds,
                    num_leaves=31,
                    min_child_samples=50,
                    lr=lr,
                    threads=threads,
                    swap_clean=True,
                    cache=w1d_k128_cache,
                )
                zs_boosters = w1d_sc_fit["boosters"]
                zs_sc = True
            else:
                zs_boosters = w1d_k128_fits[arm]["boosters"]
                zs_sc = False

            zs_floors = [
                fit_spread_floors(np_r.rows, np_r.queries, np.ones(len(np_r.queries), dtype=bool), cache=np_r_cache)
            ] * len(zs_boosters)
            pr_r = predict_zero_shot(
                zs_boosters,
                zs_floors,
                np_r.rows,
                np_r.queries,
                arm=arm,
                include_s1=False,
                include_shelf_flag=False,
                swap_clean=zs_sc,
                cache=np_r_cache,
            )
            pr_s = predict_zero_shot(
                zs_boosters,
                zs_floors,
                np_s.rows,
                np_s.queries,
                arm=arm,
                include_s1=False,
                include_shelf_flag=False,
                swap_clean=zs_sc,
                cache=np_s_cache,
            )
            rr_r = np_layout_r.rr(pr_r)
            rr_s = np_layout_s.rr(pr_s)
            rho_zs, _ = _rhos(
                np_r.rows.select("qid", "ik14", "key").with_columns(pl.Series("s", pr_r)),
                np_s.rows.select("qid", "ik14", "key").with_columns(pl.Series("s", pr_s)),
                ("s",),
                np_r.queries,
            )
            med_rho_zs = rho_zs["s"]["median_rho"]
            perm_mrr_zs = float(rr_s.mean())
            np_rr[f"zs_w1d_{arm}"] = rr_r
            np_meta[f"zs_w1d_{arm}"] = {
                "mrr": round(float(rr_r.mean()), 5),
                "top1": round(float((rr_r == 1.0).mean()), 5),
                "swap_clean": zs_sc,
                "swap": {
                    "perm_mrr": round(perm_mrr_zs, 5),
                    "median_rho": None if med_rho_zs is None else round(float(med_rho_zs), 5),
                    "passed": bool(
                        perm_mrr_zs <= fusion.PERM_CAP and med_rho_zs is not None and med_rho_zs <= fusion.RHO_CAP
                    ),
                },
            }
            print(
                f"[np500 ZS-W1] {arm} (swap_clean={zs_sc}): right={rr_r.mean():.5f} "
                f"perm={perm_mrr_zs:.5f} rho={np_meta[f'zs_w1d_{arm}']['swap']['median_rho']} "
                f"PASS={np_meta[f'zs_w1d_{arm}']['swap']['passed']}",
                flush=True,
            )

        report["panels"]["np500-table"] = {
            "queries": len(np_r.queries),
            "rows": len(np_r.rows),
            "models": np_meta,
            "slices": _slice_report(np_r.queries, np_rr, ()),
        }

    report["usage"] = scope.report()
    report["wall_s"] = round(monotonic() - t0, 2)
    receipt.write(out / "stage2_v5_report.json", report)
    print(f"Wrote {out / 'stage2_v5_report.json'} in {report['wall_s']}s", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e2e-dir", type=Path, default=None, help="Override E2E score dir (default: e2e_v7)")
    p.add_argument("--fwd-dir", type=Path, default=None, help="Override Forward score dir (default: Forward-v4-cascade)")
    p.add_argument("--tc-dir", type=Path, default=None, help="Override TreeCross score dir (default: TreeCross-v7b)")
    p.add_argument("--writer-dir", type=Path, default=None, help="Override primary Writer v4 dir")
    p.add_argument("--writer-v5-dir", type=Path, default=None, help="Override orthogonal Writer v5 dir (default: analog_v5_24k)")
    p.add_argument("--no-writer-v5", action="store_true", help="Disable orthogonal analog_v5_24k channel")
    p.add_argument("--arms", type=str, default="noprov,nopop,capped_prior")
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--non-np-share", type=float, default=0.45)
    p.add_argument("--writer-drop-share", type=float, default=0.50)
    p.add_argument("--no-w1-strict", action="store_true")
    args = p.parse_args()

    data = args.data.resolve()
    e2e_dir = args.e2e_dir.resolve() if args.e2e_dir else (data / DEFAULT_E2E_DIR)
    fwd_dir = args.fwd_dir.resolve() if args.fwd_dir else (data / DEFAULT_FWD_DIR)
    tc_dir = args.tc_dir.resolve() if args.tc_dir else (data / DEFAULT_TC_DIR)
    writer_dir = args.writer_dir.resolve() if args.writer_dir else None
    if args.no_writer_v5:
        writer_v5_dir = None
    elif args.writer_v5_dir is not None:
        writer_v5_dir = args.writer_v5_dir.resolve()
    else:
        default_v5 = data / DEFAULT_WRITER_V5_DIR
        writer_v5_dir = default_v5 if default_v5.is_dir() else None
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())

    run_stage2_v5(
        data,
        args.out.resolve(),
        e2e_dir=e2e_dir,
        fwd_dir=fwd_dir,
        tc_dir=tc_dir,
        writer_dir=writer_dir,
        writer_v5_dir=writer_v5_dir,
        arms=arms,
        rounds=args.rounds,
        lr=args.lr,
        non_np_share=args.non_np_share,
        writer_drop_share=args.writer_drop_share,
        include_w1_strict=not args.no_w1_strict,
    )


if __name__ == "__main__":
    main()
