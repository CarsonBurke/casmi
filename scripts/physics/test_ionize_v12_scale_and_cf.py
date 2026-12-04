"""Fast cached test of matched u-scale weights, cross-formula ionization, and 2-channel decoupled
(`ionize_v1_bpi` + `ionize_v3_pres_minor`) Arm1 integration on live `v11-Unify` & `v12-Unify` + SwapGuard.

Reuses cached IonizeBayes parquets from `data/tmp/physics_trackd_20261203/` (zero neural inference!).
Strict compliance: ZERO H2, ZERO NIST, ZERO `pc_sids`, 5-fold family-grouped W1 OOF, 5,000-draw bootstrap.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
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
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    UnifiedBundle,
    load_bundle,
    make_family_folds,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.physics.audit_ionize_v11_v12 import (  # noqa: E402
    _build_obs_from_parquet,
    _compute_margin_z_and_z_ion,
    _eval_swapguard_vec,
)
from scripts.physics.eval_ionize_pre_arm2 import _score_and_rr  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    DATA,
    SEV2_5M_V28_NAMES,
    _attach_fh_and_specuni,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _v11_plugins,
)


def _with_arm1_plugins(
    bundle: UnifiedBundle,
    cols: tuple[str, ...],
    wts: tuple[float, ...],
    margin_gate: float = 0.0,
) -> UnifiedBundle:
    a1 = bundle.arm1_within_formula
    new_cols = tuple(a1.extra_plugin_cols) + tuple(cols)
    new_wts = tuple(a1.extra_plugin_weights) + tuple(float(w) for w in wts)
    wf_anc = copy.deepcopy(a1.wf_anchor_model) if a1.wf_anchor_model is not None else None
    if wf_anc is not None:
        wf_anc["extra_plugin_cols"] = list(wf_anc.get("extra_plugin_cols", ())) + list(cols)
        wf_anc["extra_plugin_weights"] = list(wf_anc.get("extra_plugin_weights", ())) + [float(w) for w in wts]
        wf_anc["ionize_margin_gate"] = float(margin_gate)
    a1_new = dataclasses.replace(
        a1,
        extra_plugin_cols=new_cols,
        extra_plugin_weights=new_wts,
        ionize_margin_gate=float(margin_gate),
        wf_anchor_model=wf_anc,
    )
    return dataclasses.replace(bundle, arm1_within_formula=a1_new)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--work-dir", type=Path, default=DATA / "tmp/physics_trackd_20261203")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.monotonic()

    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v11_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v11_unify_bundle.json"))
    v12_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v12_unify_bundle.json"))
    v28_dir = args.cache_dir / "su1m_v28"

    with Scope() as scope:
        print("[1/4] Loading panels & cached IonizeBayes scores...", flush=True)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1.slots, _ = apply_plugins(w1.slots, _v11_plugins(args.cache_dir, "w1"))
        w1.slots = _attach_fh_and_specuni(w1.slots, args.cache_dir / "fh_w1.parquet", _load_specuni_panel_df(args.cache_dir, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        w1.slots = w1.slots.join(pl.read_parquet(args.work_dir / "ionize_cache_w1.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")

        h1 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        h1.slots = _attach_fh_and_specuni(h1.slots, args.cache_dir / "fh_h1.parquet", _load_specuni_panel_df(args.cache_dir, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        h1.slots = h1.slots.join(pl.read_parquet(args.work_dir / "ionize_cache_h1.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")

        np5 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))
        np5.slots = _attach_fh_and_specuni(np5.slots, args.cache_dir / "fh_np500.parquet", _load_specuni_panel_df(args.cache_dir, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        np5.slots = np5.slots.join(pl.read_parquet(args.work_dir / "ionize_cache_np500.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"e2e_v2_score": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"e2e_v2_score": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_r = sg_r.join(_load_swapguard_specuni(args.cache_dir, "right", specuni_tag="5m_v28", v28_dir=v28_dir), on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(_load_swapguard_specuni(args.cache_dir, "perm", specuni_tag="5m_v28", v28_dir=v28_dir), on=["qid", "ik14"], how="left", maintain_order="left")
        t_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        t_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r = sg_r.join(t_r, on=["qid", "ik14"], how="left", maintain_order="left").join(pl.read_parquet(args.work_dir / "ionize_cache_sg_r.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(t_p, on=["qid", "ik14"], how="left", maintain_order="left").join(pl.read_parquet(args.work_dir / "ionize_cache_sg_p.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")

        # Diagnose exact Arm1 u_listed top1-top2 gap for v11 vs v12
        for ver, bun in (("v11", v11_bundle), ("v12", v12_bundle)):
            sl = w1.slots.filter((~pl.col("written")) & pl.col("member"))
            u, _, _, _ = bun.arm1_within_formula.score_listed_with_gate(sl.drop("e2e_p_absent") if "e2e_p_absent" in sl.columns else sl)
            g = sl.select("qid").with_columns(pl.Series("__u", u)).sort(["qid", "__u"], descending=[False, True]).group_by("qid").agg(
                g12=pl.col("__u").first() - pl.col("__u").slice(1, 1).first(),
                sd=pl.col("__u").head(25).std(),
            )
            print(f"  [Arm1 u scale] {ver}: med_gap12={float(g['g12'].median()):.4f}, p25={float(g['g12'].quantile(0.25)):.4f}, med_sd25={float(g['sd'].median()):.4f}", flush=True)

        # Build query strata
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        w1_qdf = w1_qdf.filter(pl.col("qid").is_in(w1.owners["qid"].to_list()))
        _, w1_meta = _build_obs_from_parquet(w1_qdf, DATA / "corpus/spectra.parquet", None, is_corpus=True)
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/omni_np_20261124/eval/h1/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        _, h1_meta = _build_obs_from_parquet(h1_qdf, DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra.parquet", DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        _, np_meta = _build_obs_from_parquet(np_qdf, DATA / "bench/np-series/input-v1/input/spectra.parquet", DATA / "bench/np-series/input-v1/input/spectra_store")

        w1_qids = w1.owners["qid"].to_numpy()
        w1_fam = w1.owners["family"].to_numpy()
        w1_folds = make_family_folds(w1_fam, n_folds=5, seed=20261129)
        w1_strata = {
            "all": np.ones(len(w1_qids), dtype=bool),
            "disjoint": w1.owners["is_disjoint"].to_numpy().astype(bool),
            "envnp": (w1.owners["pool"] == "np").to_numpy(),
            "c1": (w1.owners["cls"] == "C1").to_numpy(),
            "c2": (w1.owners["cls"] == "C2").to_numpy(),
            "c3": (w1.owners["cls"] == "C3").to_numpy(),
            "dual_pol": np.array([w1_meta[int(q)]["dual_pol"] for q in w1_qids], dtype=bool),
            "formate": np.array([w1_meta[int(q)]["has_formate"] for q in w1_qids], dtype=bool),
        }
        h1_qids = h1.owners["qid"].to_numpy()
        h1_fam = h1.owners["family"].to_numpy()
        h1_strata = {
            "all": np.ones(len(h1_qids), dtype=bool),
            "minor": np.array([h1_meta[int(q)]["minor_adduct"] for q in h1_qids], dtype=bool),
        }
        np_qids = np5.owners["qid"].to_numpy()
        np_fam = np5.owners["family"].to_numpy()
        np_strata = {
            "all": np.ones(len(np_qids), dtype=bool),
            "has_neg": np.array([np_meta[int(q)]["has_neg"] for q in np_qids], dtype=bool),
            "has_na": np.array([np_meta[int(q)]["has_na"] for q in np_qids], dtype=bool),
            "dual_pol": np.array([np_meta[int(q)]["dual_pol"] for q in np_qids], dtype=bool),
        }

        print("[2/4] Computing exact v11 & v12 baselines...", flush=True)
        key_map: dict[str, str] = {}
        base_rr = {}
        for ver, bun in (("v11", v11_bundle), ("v12", v12_bundle)):
            base_rr[ver] = {}
            for pname, pan in (("w1", w1), ("h1", h1), ("np500", np5)):
                base_rr[ver][pname], key_map = _score_and_rr(pan.slots, pan.owners, bun, sf_weights, key_map, args.workers)

        print("[3/4] Sweeping matched u-scale weights on v12-Unify & 2-channel decoupled plugin on v11/v12...", flush=True)
        report: dict = {"v12_matched_scale": {}, "decoupled_2ch": {}}

        # Sweep wider u-scale weights for v12 (`w = 0.0, 0.12, 0.25, 0.40, 0.60`)
        v12_ws = (0.0, 0.12, 0.25, 0.40, 0.60)
        for ch in ("ionize_v3_pres_minor", "ionize_hyb_v1bpi_v3pres", "ionize_v1_bpi", "ionize_v3_bpi_pres"):
            for mg in (0.0, 1.0):
                tag = f"{ch}_mg{mg:.0f}"
                grid_w1 = {0.0: base_rr["v12"]["w1"]}
                for w in v12_ws[1:]:
                    b_mod = _with_arm1_plugins(v12_bundle, (ch,), (w,), margin_gate=mg)
                    grid_w1[w], key_map = _score_and_rr(w1.slots, w1.owners, b_mod, sf_weights, key_map, args.workers)
                oof_w1 = np.zeros_like(base_rr["v12"]["w1"])
                fold_ws = []
                for f in range(5):
                    tr, va = w1_folds != f, w1_folds == f
                    bw = max(v12_ws, key=lambda w: float(grid_w1[w][tr].mean()))
                    fold_ws.append(bw)
                    oof_w1[va] = grid_w1[bw][va]
                full_w = max(v12_ws, key=lambda w: float(grid_w1[w].mean()))
                eval_w = full_w if full_w > 0.0 else 0.25
                b_eval = _with_arm1_plugins(v12_bundle, (ch,), (eval_w,), margin_gate=mg)
                h1_rr, key_map = _score_and_rr(h1.slots, h1.owners, b_eval, sf_weights, key_map, args.workers)
                np_rr, key_map = _score_and_rr(np5.slots, np5.owners, b_eval, sf_weights, key_map, args.workers)

                # SwapGuard at scaled equivalent weight (w / 3.0 on PurePhysics)
                phys_r = v12_bundle.pure_physics.score(sg_r, group=("qid",))
                phys_p = v12_bundle.pure_physics.score(sg_p, group=("qid",))
                _, zr = _compute_margin_z_and_z_ion(sg_r, phys_r, sg_r[ch].fill_null(0.0).to_numpy(), by_formula=True)
                _, zp = _compute_margin_z_and_z_ion(sg_p, phys_p, sg_p[ch].fill_null(0.0).to_numpy(), by_formula=True)
                sg_res = _eval_swapguard_vec(sg_r, sg_p, phys_r + min(0.15, eval_w * 0.4) * zr, phys_p + min(0.15, eval_w * 0.4) * zp)

                entry = {
                    "fold_ws": fold_ws,
                    "full_w": full_w,
                    "eval_w": eval_w,
                    "swapguard": sg_res,
                    "w1_oof": {s: paired_family_bootstrap(base_rr["v12"]["w1"][m], oof_w1[m], w1_fam[m], draws=5000, seed=0) for s, m in w1_strata.items()},
                    "w1_eval_w": {s: paired_family_bootstrap(base_rr["v12"]["w1"][m], grid_w1[eval_w][m], w1_fam[m], draws=5000, seed=1) for s, m in w1_strata.items()},
                    "h1": {s: paired_family_bootstrap(base_rr["v12"]["h1"][m], h1_rr[m], h1_fam[m], draws=5000, seed=2) for s, m in h1_strata.items()},
                    "np500": {s: paired_family_bootstrap(base_rr["v12"]["np500"][m], np_rr[m], np_fam[m], draws=5000, seed=3) for s, m in np_strata.items()},
                }
                report["v12_matched_scale"][tag] = entry
                w1o = entry["w1_oof"]["all"]
                w1w = entry["w1_eval_w"]["all"]
                w1e = entry["w1_eval_w"]["envnp"]
                w1dp = entry["w1_eval_w"]["dual_pol"]
                w1fm = entry["w1_eval_w"]["formate"]
                h1a = entry["h1"]["all"]
                npa = entry["np500"]["all"]
                npn = entry["np500"]["has_neg"]
                print(
                    f"  [v12] {tag:28s} w={full_w:.2f}({eval_w:.2f}) | "
                    f"W1_oof={w1o['delta']:+.5f}[{w1o['ci95'][0]:+.5f},{w1o['ci95'][1]:+.5f}] "
                    f"W1_w={w1w['delta']:+.5f} EnvNP={w1e['delta']:+.5f} DP={w1dp['delta']:+.5f} Form={w1fm['delta']:+.5f} | "
                    f"H1={h1a['delta']:+.5f} | NP={npa['delta']:+.5f} NPneg={npn['delta']:+.5f} | "
                    f"SG={sg_res['right_mrr']:.5f}/{sg_res['perm_mrr']:.5f}/{sg_res['median_rho']:.4f} {'PASS' if sg_res['gate_pass'] else 'FAIL'}",
                    flush=True,
                )

        # 2-channel decoupled plugin: (`ionize_v1_bpi`, `ionize_v3_pres_minor`) on BOTH v11 and v12
        for ver, bun, pairs in (
            ("v11", v11_bundle, [(0.04, 0.10), (0.06, 0.10), (0.05, 0.12)]),
            ("v12", v12_bundle, [(0.10, 0.25), (0.15, 0.30), (0.15, 0.40)]),
        ):
            report["decoupled_2ch"][ver] = {}
            for wb, wp in pairs:
                tag = f"bpi{wb:.2f}_pres{wp:.2f}"
                b_mod = _with_arm1_plugins(bun, ("ionize_v1_bpi", "ionize_v3_pres_minor"), (wb, wp), margin_gate=0.0)
                w1_rr, key_map = _score_and_rr(w1.slots, w1.owners, b_mod, sf_weights, key_map, args.workers)
                h1_rr, key_map = _score_and_rr(h1.slots, h1.owners, b_mod, sf_weights, key_map, args.workers)
                np_rr, key_map = _score_and_rr(np5.slots, np5.owners, b_mod, sf_weights, key_map, args.workers)
                entry = {
                    "w1": {s: paired_family_bootstrap(base_rr[ver]["w1"][m], w1_rr[m], w1_fam[m], draws=5000, seed=0) for s, m in w1_strata.items()},
                    "h1": {s: paired_family_bootstrap(base_rr[ver]["h1"][m], h1_rr[m], h1_fam[m], draws=5000, seed=1) for s, m in h1_strata.items()},
                    "np500": {s: paired_family_bootstrap(base_rr[ver]["np500"][m], np_rr[m], np_fam[m], draws=5000, seed=2) for s, m in np_strata.items()},
                }
                report["decoupled_2ch"][ver][tag] = entry
                w1a = entry["w1"]["all"]
                w1e = entry["w1"]["envnp"]
                w1dp = entry["w1"]["dual_pol"]
                w1fm = entry["w1"]["formate"]
                h1a = entry["h1"]["all"]
                npa = entry["np500"]["all"]
                npn = entry["np500"]["has_neg"]
                print(
                    f"  [2ch {ver}] {tag:18s} | "
                    f"W1={w1a['delta']:+.5f}[{w1a['ci95'][0]:+.5f},{w1a['ci95'][1]:+.5f}] "
                    f"EnvNP={w1e['delta']:+.5f} DP={w1dp['delta']:+.5f} Form={w1fm['delta']:+.5f} | "
                    f"H1={h1a['delta']:+.5f} | NP={npa['delta']:+.5f} NPneg={npn['delta']:+.5f}",
                    flush=True,
                )

    report["usage"] = {"wall_s": round(time.monotonic() - t0, 1), "scope": scope.summary() if hasattr(scope, "summary") else str(scope)}
    out_path = args.work_dir / "part1c_v12_scale_and_2ch.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[4/4] Saved -> {out_path} ({report['usage']['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
