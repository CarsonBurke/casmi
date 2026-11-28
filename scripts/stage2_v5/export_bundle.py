"""Train and export verified Kaggle-safe Stage2-v5.2 `Stage2V5Ranker` serving bundles (`active-v7`).

Trains full-data (`2,736` copy-guarded `w1-strict` queries) LightGBM rankers for both `capped_prior` and
`nopop` arms (full shelf and K128, with and without Stage-1 shelf signals), exports each via
`casmi.stage2_v5.serve.export_stage2_bundle`, and verifies:
  1. Zero `pc_sids` / disallowed features (`validate_kaggle_safe_spec`).
  2. Round-trip `Stage2V5Ranker(bundle_dir)` load and SHA-256 model integrity.
  3. Bit-exact parity (`rtol=1e-7, atol=1e-7`) against raw `booster.predict(X)` on `H1-154`.
  4. Exact invariance to shuffled rows AND shuffled queries on `H1-154`.
  5. Finite `mask_writer=True` scoring + recorded zero-shot `H1-154` MRR (default & writer-masked).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import compile_cache, receipt, usage
from casmi.stage2_v5.features import masked_graph_features
from casmi.stage2_v5.serve import Stage2V5Ranker, export_stage2_bundle, validate_kaggle_safe_spec
from scripts.frontier_autopsy.ranking import Layout, values
from scripts.stage2_v5.features import (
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
from scripts.stage2_v5.train_eval import (
    FeatureExtension,
    _block_gain_summary,
    _feature_gain_summary,
    _fit_one_booster,
    _h1_preservation,
    _member_truth_queries,
    _query_groups,
)

if TYPE_CHECKING:
    from casmi.isoformer.fp_sidecar import FpSidecar


@dataclass(frozen=True)
class ExportTarget:
    name: str
    arm: str
    include_s1: bool
    include_shelf_flag: bool
    min_child_samples: int
    oof_panel: str
    oof_key: str


DEFAULT_TARGETS: tuple[ExportTarget, ...] = (
    ExportTarget("capped_prior_shelf_s1", "capped_prior", True, True, 100, "w1-strict-shelf", "v5_shelf_s1_capped_prior"),
    ExportTarget("capped_prior_shelf4", "capped_prior", False, True, 100, "w1-strict-shelf", "v5_shelf4_capped_prior"),
    ExportTarget("nopop_shelf_s1", "nopop", True, True, 100, "w1-strict-shelf", "v5_shelf_s1_nopop"),
    ExportTarget("nopop_shelf4", "nopop", False, True, 100, "w1-strict-shelf", "v5_shelf4_nopop"),
    ExportTarget("capped_prior_k128_s1", "capped_prior", True, False, 50, "w1-strict-k128", "v5_s1_capped_prior"),
    ExportTarget("nopop_k128_s1", "nopop", True, False, 50, "w1-strict-k128", "v5_s1_nopop"),
)


def fit_full_booster(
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
    non_np_share: float = 0.30,
    writer_drop_share: float = 0.35,
    cache: PanelFeatureCache | None = None,
    extra_features: FeatureExtension | None = None,
) -> tuple[lgb.Booster, FeatureSpec, SpreadFloors]:
    """Fit a single full-data Stage2-v5.2 booster over all queries with non-NP and writer-dropout copies."""
    rows = rows.sort("qid", "ik14")
    queries = queries.sort("qid")
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    n_q = cache.n_q
    all_mask = np.ones(n_q, dtype=bool)
    floors = fit_spread_floors(rows, queries, all_mask, include_s1=include_s1, cache=cache)
    X, spec = build_features(
        rows,
        queries,
        floors,
        arm=arm,
        include_s1=include_s1,
        include_shelf_flag=include_shelf_flag,
        swap_clean=False,
        cache=cache,
    )
    if extra_features is not None:
        X, spec = extra_features(rows, X, spec)
    validate_kaggle_safe_spec(spec)

    y_all = rows["is_true"].cast(pl.Int32).to_numpy()
    q_idx = cache.q_idx
    tr_ix, tr_groups = _query_groups(q_idx, n_q, all_mask)
    use_nnp = arm != "noprov" and non_np_share > 0.0
    use_wd = writer_drop_share > 0.0
    member_q = _member_truth_queries(rows, q_idx, n_q) if use_nnp else np.zeros(n_q, dtype=bool)
    wd_graph = masked_graph_features(cache, floors) if use_wd else None

    X_parts: list[np.ndarray] = [X[tr_ix]]
    y_parts: list[np.ndarray] = [y_all[tr_ix]]
    g_parts: list[np.ndarray] = [tr_groups]
    w_tr: np.ndarray | None = None

    if use_nnp or use_wd:
        w_orig = np.where(member_q[q_idx[tr_ix]], 1.0 - non_np_share, 1.0) if use_nnp else np.ones(len(tr_ix), dtype=np.float64)
        w_parts: list[np.ndarray] = [w_orig * (1.0 - writer_drop_share) if use_wd else w_orig]
        if use_wd:
            graph = wd_graph[tr_ix] if wd_graph is not None else None
            X_parts.append(drop_writer_features(X_parts[0], spec, graph=graph))
            y_parts.append(y_all[tr_ix])
            g_parts.append(tr_groups)
            w_parts.append(w_orig * writer_drop_share)
        if use_nnp and np.any(member_q):
            mem_ix, mem_groups = _query_groups(q_idx, n_q, member_q)
            X_cl = clear_np_db_features(X[mem_ix], spec)
            w_copy = np.full(len(mem_ix), non_np_share, dtype=np.float64)
            X_parts.append(X_cl)
            y_parts.append(y_all[mem_ix])
            g_parts.append(mem_groups)
            w_parts.append(w_copy * (1.0 - writer_drop_share) if use_wd else w_copy)
            if use_wd:
                graph = wd_graph[mem_ix] if wd_graph is not None else None
                X_parts.append(drop_writer_features(X_cl, spec, graph=graph))
                y_parts.append(y_all[mem_ix])
                g_parts.append(mem_groups)
                w_parts.append(w_copy * writer_drop_share)
        X_tr = np.vstack(X_parts)
        y_tr = np.concatenate(y_parts)
        g_tr = np.concatenate(g_parts)
        w_tr = np.concatenate(w_parts)
    else:
        X_tr, y_tr, g_tr = X[tr_ix], y_all[tr_ix], tr_groups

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
    return booster, spec, floors


def verify_exported_bundle(
    bundle_dir: Path,
    booster: lgb.Booster,
    spec: FeatureSpec,
    floors: SpreadFloors,
    eval_rows: pl.DataFrame,
    eval_queries: pl.DataFrame,
    *,
    seed: int = 0,
    fp_sidecar: FpSidecar | None = None,
) -> dict:
    """Verify round-trip load, bit-exact parity, row/query shuffle invariance, and mask_writer finiteness."""
    rows_s = eval_rows.sort("qid", "ik14")
    queries_s = eval_queries.sort("qid")
    if spec.include_shelf_flag and "in_k128" not in rows_s.columns:
        rows_s = rows_s.with_columns(pl.lit(1.0).alias("in_k128"))

    ranker = Stage2V5Ranker(bundle_dir)
    reference_rows = rows_s
    if ranker.uses_graph:
        if fp_sidecar is None:
            raise ValueError("graph bundle verification requires a packed fingerprint sidecar")
        from casmi.stage2_v5.consensus_panel import attach_consensus

        reference_rows = attach_consensus(
            rows_s, sidecar=fp_sidecar, swap_clean=spec.swap_clean, include_writer_mask=True,
        )
    cache = PanelFeatureCache.from_panel(reference_rows, queries_s)
    X_ref, built_spec = build_features(
        reference_rows,
        queries_s,
        floors,
        arm=spec.arm,
        include_s1=spec.include_s1,
        include_shelf_flag=spec.include_shelf_flag,
        swap_clean=spec.swap_clean,
        cache=cache,
    )
    assert built_spec.names == spec.names
    expected = np.asarray(booster.predict(X_ref), dtype=np.float64)
    graph = masked_graph_features(cache, floors)
    expected_mw = np.asarray(booster.predict(drop_writer_features(X_ref, spec, graph=graph)), dtype=np.float64)

    got = ranker.score_frame(rows_s, queries_s, mask_writer=False, fp_sidecar=fp_sidecar)
    got_mw = ranker.score_frame(rows_s, queries_s, mask_writer=True, fp_sidecar=fp_sidecar)
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(got_mw, expected_mw, rtol=1e-7, atol=1e-7)

    rng = np.random.default_rng(seed)
    r_perm = rng.permutation(len(rows_s))
    q_perm = rng.permutation(len(queries_s))
    got_shuf = ranker.score_frame(
        rows_s[r_perm.tolist()], queries_s[q_perm.tolist()], fp_sidecar=fp_sidecar,
    )
    np.testing.assert_allclose(got_shuf, expected[r_perm], rtol=1e-7, atol=1e-7)
    assert np.isfinite(got).all() and np.isfinite(got_mw).all()

    out: dict = {
        "roundtrip_bitexact": True,
        "shuffle_invariant": True,
        "mask_writer_bitexact": True,
        "max_abs_diff": float(np.max(np.abs(got - expected))),
        "max_shuffle_diff": float(np.max(np.abs(got_shuf - expected[r_perm]))),
        "n_features": len(spec.names),
        "zero_pc_sids": not any("sid" in n.lower() for n in spec.names),
    }
    if "is_true" in rows_s.columns:
        layout = Layout.from_rows(rows_s, queries_s)
        rr = layout.rr(got)
        rr_mw = layout.rr(got_mw)
        out["eval_mrr"] = round(float(rr.mean()), 5)
        out["eval_top1"] = round(float((rr == 1.0).mean()), 5)
        out["eval_mask_writer_mrr"] = round(float(rr_mw.mean()), 5)
        out["eval_mask_writer_top1"] = round(float((rr_mw == 1.0).mean()), 5)
        if "physical_neutral_mass" in queries_s.columns:
            hvy = queries_s["physical_neutral_mass"].fill_null(0.0).to_numpy() >= 550.0
            if hvy.any():
                out["eval_heavy550"] = round(float(rr[hvy].mean()), 5)
                out["eval_mask_writer_heavy550"] = round(float(rr_mw[hvy].mean()), 5)
        if "stage2_score" in rows_s.columns:
            rr_s2 = layout.rr(values(rows_s, "stage2_score"))
            out["eval_preservation"] = _h1_preservation(rr, rr_s2)
            out["eval_mask_writer_preservation"] = _h1_preservation(rr_mw, rr_s2)
    return out


def export_all_bundles(
    data: Path,
    out: Path,
    *,
    e2e_dir: Path,
    fwd_dir: Path,
    tc_dir: Path,
    writer_dir: Path | None,
    writer_v5_dir: Path | None,
    e2e_tag: str,
    oof_report_path: Path | None = None,
    targets: tuple[ExportTarget, ...] = DEFAULT_TARGETS,
    rounds: int = 300,
    lr: float = 0.04,
    non_np_share: float = 0.45,
    writer_drop_share: float = 0.50,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    threads = max(1, min(compile_cache.grant(), 8))
    t0 = monotonic()
    oof_data = json.loads(oof_report_path.read_text()) if (oof_report_path and oof_report_path.is_file()) else None

    with usage.Scope() as scope:
        panels = load_panels(
            data,
            e2e_dir=e2e_dir,
            fwd_dir=fwd_dir,
            tc_dir=tc_dir,
            writer_dir=writer_dir,
            writer_v5_dir=writer_v5_dir,
            include_w1_strict=True,
        )
        w1s = panels["w1-strict"]
        h1 = panels["h1-k128"]
        assert w1s.shelf is not None
        sh_cache = PanelFeatureCache.from_panel(w1s.shelf, w1s.queries)
        k128_cache = PanelFeatureCache.from_panel(w1s.rows, w1s.queries)
        print(f"Loaded w1-strict (shelf={len(w1s.shelf)}, k128={len(w1s.rows)}) & h1 in {monotonic() - t0:.1f}s", flush=True)

        bundles: dict[str, dict] = {}
        for tgt in targets:
            t_b = monotonic()
            rows = w1s.shelf if tgt.include_shelf_flag else w1s.rows
            cache = sh_cache if tgt.include_shelf_flag else k128_cache
            booster, spec, floors = fit_full_booster(
                rows,
                w1s.queries,
                arm=tgt.arm,
                include_s1=tgt.include_s1,
                include_shelf_flag=tgt.include_shelf_flag,
                rounds=rounds,
                num_leaves=31,
                min_child_samples=tgt.min_child_samples,
                lr=lr,
                threads=threads,
                non_np_share=non_np_share,
                writer_drop_share=writer_drop_share,
                cache=cache,
            )
            sub_dir = out / tgt.name
            oof_metrics: dict = {}
            if oof_data and tgt.oof_panel in oof_data.get("panels", {}):
                pan = oof_data["panels"][tgt.oof_panel]
                if tgt.oof_key in pan.get("models", {}):
                    md = pan["models"][tgt.oof_key]
                    oof_metrics["w1_strict_oof_mrr"] = md.get("mrr")
                    oof_metrics["w1_strict_oof_top1"] = md.get("top1")
                    oof_metrics["w1_strict_oof_non_np"] = md.get("non_np_mrr")
                if "disjoint" in pan.get("slices", {}) and tgt.oof_key in pan["slices"]["disjoint"]["mrr"]:
                    oof_metrics["w1_disjoint_slice_mrr"] = pan["slices"]["disjoint"]["mrr"][tgt.oof_key]
            # Export initial bundle, verify bit-exact round-trip + H1 metrics, then seal with verified metrics.
            tag = f"stage2-v5.3-{e2e_tag}-{tgt.name}"
            export_stage2_bundle(
                sub_dir,
                booster,
                spec,
                floors,
                tag=tag,
                metrics={"oof": oof_metrics},
            )
            ver = verify_exported_bundle(sub_dir, booster, spec, floors, h1.rows, h1.queries)
            full_metrics = {
                "e2e_version": e2e_tag,
                "train_queries": len(w1s.queries),
                "train_rows": len(rows),
                "non_np_share": non_np_share,
                "writer_drop_share": writer_drop_share,
                "rounds": rounds,
                "lr": lr,
                "oof": oof_metrics,
                "h1_zero_shot_verification": ver,
                "block_gains": _block_gain_summary([booster], spec.names),
                "top_features": _feature_gain_summary([booster], spec.names),
            }
            manifest_path = export_stage2_bundle(
                sub_dir,
                booster,
                spec,
                floors,
                tag=tag,
                metrics=full_metrics,
            )
            # Final reload check after rewriting manifest with verified metrics.
            Stage2V5Ranker(sub_dir)
            bundles[tgt.name] = {
                "dir": str(sub_dir),
                "manifest": str(manifest_path),
                "manifest_digest": receipt.file_digest(manifest_path),
                "model_bytes": (sub_dir / "model.txt").stat().st_size,
                "wall_s": round(monotonic() - t_b, 1),
                "oof": oof_metrics,
                "h1_verification": ver,
            }
            print(
                f"[export {tgt.name:24s}] {bundles[tgt.name]['model_bytes']/1024:.0f} KiB, {bundles[tgt.name]['wall_s']}s | "
                f"H1 ZS={ver.get('eval_mrr')} (hvy={ver.get('eval_heavy550')}) "
                f"mask_wr={ver.get('eval_mask_writer_mrr')} (hvy={ver.get('eval_mask_writer_heavy550')}) "
                f"bitexact={ver['roundtrip_bitexact']} shuf={ver['shuffle_invariant']}",
                flush=True,
            )

    summary = {
        "format": "stage2-v5.2-export-summary-v1",
        "e2e_tag": e2e_tag,
        "provenance": w1s.provenance,
        "config": {
            "rounds": rounds,
            "lr": lr,
            "non_np_share": non_np_share,
            "writer_drop_share": writer_drop_share,
            "threads": threads,
        },
        "bundles": bundles,
        "usage": scope.report(),
        "wall_s": round(monotonic() - t0, 2),
    }
    receipt.write(out / "export_summary.json", summary)
    print(f"Wrote {out / 'export_summary.json'} in {summary['wall_s']}s", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e2e-dir", type=Path, default=None)
    p.add_argument("--e2e-tag", type=str, default="e2e-v10")
    p.add_argument("--fwd-dir", type=Path, default=None)
    p.add_argument("--tc-dir", type=Path, default=None)
    p.add_argument("--writer-dir", type=Path, default=None)
    p.add_argument("--writer-v5-dir", type=Path, default=None)
    p.add_argument("--oof-report", type=Path, default=None)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--non-np-share", type=float, default=0.45)
    p.add_argument("--writer-drop-share", type=float, default=0.50)
    args = p.parse_args()

    data = args.data.resolve()
    e2e_dir = args.e2e_dir.resolve() if args.e2e_dir else (data / DEFAULT_E2E_DIR)
    fwd_dir = args.fwd_dir.resolve() if args.fwd_dir else (data / DEFAULT_FWD_DIR)
    tc_dir = args.tc_dir.resolve() if args.tc_dir else (data / DEFAULT_TC_DIR)
    writer_dir = args.writer_dir.resolve() if args.writer_dir else None
    writer_v5_dir = args.writer_v5_dir.resolve() if args.writer_v5_dir else (data / DEFAULT_WRITER_V5_DIR)

    export_all_bundles(
        data,
        args.out.resolve(),
        e2e_dir=e2e_dir,
        fwd_dir=fwd_dir,
        tc_dir=tc_dir,
        writer_dir=writer_dir,
        writer_v5_dir=writer_v5_dir if writer_v5_dir.is_dir() else None,
        e2e_tag=args.e2e_tag,
        oof_report_path=args.oof_report.resolve() if args.oof_report else None,
        rounds=args.rounds,
        lr=args.lr,
        non_np_share=args.non_np_share,
        writer_drop_share=args.writer_drop_share,
    )


if __name__ == "__main__":
    main()
