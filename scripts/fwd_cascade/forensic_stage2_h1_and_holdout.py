"""Zero-GPU forensic autopsy for:
  Task 1: Why Stage2-v5.2 is flat on H1 (.495-.506 vs legacy stage2_score .50158) despite huge W1 (+0.026)
          and pure-physics H1 (+0.073) gains — exact query-by-query decomposition, cap_syn clipping audit,
          legacy ranker_s2 feature & gain audit, W1-vs-H1 distribution shift, obscure/low-synonym H1 slice,
          and controlled W1-only counterfactual ablations.
  Task 2: Audit all local allowed datasets & splits for a fresh, untouched, strictly zero-exposure,
          never-tuned, H1-like holdout panel we can freeze immediately.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from scripts.frontier_autopsy.ranking import Layout
from scripts.iso_unified.evaluate import paired
from scripts.stage2_v5.features import (
    PanelFeatureCache,
    build_features,
    drop_writer_features,
    fit_spread_floors,
)
from scripts.stage2_v5.panels import (
    DEFAULT_FWD_DIR,
    DEFAULT_TC_DIR,
    DEFAULT_WRITER_V5_DIR,
    load_panels,
)
from scripts.stage2_v5.train_eval import (
    _h1_preservation,
    fit_oof_panel,
    predict_zero_shot,
)

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
E2E_V10_DIR = DATA / "tmp/e2e_v10_cascade_20261127/eval"
LEGACY_S2_MODEL = DATA / "tmp/lead/h1e2e/run/tree/data/models/ranker_s2"
LEGACY_H1_TABLE = DATA / "tmp/lead/h1e2e/run/stage2/3308800-0.parquet"
OUT_DIR = DATA / "tmp/codex_fwd_s2_h1_autopsy_20261127"


def inspect_legacy_ranker() -> dict:
    """Inspect the exact LightGBM boosters & feature gains of legacy H1 stage2_score."""
    contract = json.loads((LEGACY_S2_MODEL / "contract.json").read_text())
    boosters = [lgb.Booster(model_file=str(LEGACY_S2_MODEL / f"fold{i}.txt")) for i in range(5)]
    names = boosters[0].feature_name()
    gains = np.mean([b.feature_importance(importance_type="gain") for b in boosters], axis=0)
    tot = float(gains.sum())
    shares = {n: float(g / tot) for n, g in zip(names, gains, strict=True)}
    top35 = sorted(shares.items(), key=lambda kv: -kv[1])[:35]

    blocks: dict[str, float] = {}
    for n, sh in shares.items():
        if "sid" in n:
            b = "pc_sids"
        elif any(k in n for k in ("pc_literature", "pc_synonyms", "pc_patents", "pc_n_cids", "prior", "formula_literature", "seed_literature", "guided_seed_literature")):
            b = "popularity_prior"
        elif any(k in n for k in ("coconut", "lotus", "hmdb", "chebi", "lipidmaps", "npatlas", "np_likeness", "pathway_", "formula_np", "in_pubchem", "in_library", "generated", "n_routes", "edit_", "guided")):
            b = "curated_db_gen"
        elif n.startswith("omni_"):
            b = "omni"
        elif n.startswith("fwd_"):
            b = "forward"
        elif n.startswith(("inv_", "xe_", "joint_")):
            b = "inverse"
        elif n.startswith("lib_") or n == "formula_library":
            b = "library"
        elif n.startswith(("ana_", "anb_", "tana_")):
            b = "analogs"
        elif n in ("ppm", "abs_ppm", "query_mass", "n_cands", "n_formulas", "formula_isomers", "formula_share") or n.startswith("spec_"):
            b = "mass_formula_spec_ctx"
        else:
            b = "other"
        blocks[b] = blocks.get(b, 0.0) + sh

    print("\n" + "=" * 88)
    print("PART 1A: LEGACY H1 `stage2_score` BOOSTER AUTOPSY (casmi-overlay-s2o-nbl-mk-em1-safe-fix)")
    print("=" * 88)
    print(f"Total features: {len(names)}, trees/fold: {boosters[0].num_trees()}")
    print("Block gain shares:")
    for b, sh in sorted(blocks.items(), key=lambda kv: -kv[1]):
        print(f"  {b:<24s}: {100 * sh:6.2f}%")
    print("Top 35 legacy features by gain share:")
    for n, sh in top35:
        print(f"  {n:<34s}: {100 * sh:6.2f}%")
    return {"n_features": len(names), "features": names, "blocks": blocks, "top35": top35, "contract": contract}


def run_task1_autopsy(threads: int = 4) -> dict:
    """Full query-by-query forensic autopsy of Stage2-v5.2 vs legacy stage2_score on H1-154."""
    legacy_info = inspect_legacy_ranker()

    panels = load_panels(
        data=DATA,
        e2e_dir=E2E_V10_DIR,
        fwd_dir=DATA / DEFAULT_FWD_DIR,
        tc_dir=DATA / DEFAULT_TC_DIR,
        writer_dir=None,
        writer_v5_dir=DATA / DEFAULT_WRITER_V5_DIR,
        include_w1_strict=True,
    )
    w1s = panels["w1-strict"]
    h1 = panels["h1-k128"]
    w1s_rows, w1s_q = w1s.rows.sort("qid", "ik14"), w1s.queries.sort("qid")
    h1_rows, h1_q = h1.rows.sort("qid", "ik14"), h1.queries.sort("qid")
    w1s_cache = PanelFeatureCache.from_panel(w1s_rows, w1s_q)
    h1_cache = PanelFeatureCache.from_panel(h1_rows, h1_q)
    h1_layout = Layout.from_rows(h1_rows, h1_q)
    h1_fams = h1_q["family"].to_numpy()

    # Join extra columns from legacy H1 stage2 table (pc_sids, ppm, mono, query_mass, inv_mean, anb_*, omni_*, fwd_readout)
    leg_df = pl.read_parquet(LEGACY_H1_TABLE)
    extra_leg_cols = [
        c
        for c in (
            "pc_sids", "mono", "query_mass", "inv_mean", "xe_max", "joint_max",
            "anb_max", "anb_wmean", "fwd_readout", "omni_total", "omni_ll",
            "omni_r_cell", "omni_r_list", "seed_literature", "guided_seed_literature",
            "coconut_collections", "guided", "spec_n",
        )
        if c in leg_df.columns and c not in h1_rows.columns
    ]
    h1_aug = h1_rows.join(
        leg_df.select(["qid", "ik14", *extra_leg_cols]).unique(subset=["qid", "ik14"]),
        on=["qid", "ik14"],
        how="left",
        validate="1:1",
    )

    # 1. Reproduce exact Stage2-v5.2 (W1-strict K128 -> H1-154 zero-shot)
    fit_cfg = dict(
        include_s1=True,
        include_shelf_flag=False,
        rounds=300,
        num_leaves=31,
        min_child_samples=40,
        lr=0.04,
        threads=threads,
        non_np_share=0.30,
        writer_drop_share=0.35,
    )
    print("\nFitting Stage2-v5.2 arms on W1-strict K128 (zero H1 labels)...")
    res_noprov = fit_oof_panel(w1s_rows, w1s_q, arm="noprov", cache=w1s_cache, **fit_cfg)
    res_nopop = fit_oof_panel(w1s_rows, w1s_q, arm="nopop", cache=w1s_cache, **fit_cfg)
    res_cap = fit_oof_panel(w1s_rows, w1s_q, arm="capped_prior", cache=w1s_cache, **fit_cfg)

    def _zs_predict_custom(res: dict, mask_writer: bool = False) -> np.ndarray:
        q_idx, n_q = h1_cache.q_idx, h1_cache.n_q
        q_cnt = np.maximum(h1_cache.q_counts, 1.0)
        preds = np.zeros(len(h1_rows), dtype=np.float64)
        for b, fl in zip(res["boosters"], res["floors"], strict=True):
            X, sp = build_features(
                h1_rows, h1_q, fl, arm=res["arm"], include_s1=True, include_shelf_flag=False, cache=h1_cache
            )
            if mask_writer:
                X = drop_writer_features(X, sp)
            p = b.predict(X)
            m = np.bincount(q_idx, weights=p, minlength=n_q) / q_cnt
            c = p - m[q_idx]
            sd = np.sqrt(np.bincount(q_idx, weights=c * c, minlength=n_q) / q_cnt)
            preds += c / np.where(sd[q_idx] > 1e-12, sd[q_idx], 1.0)
        return preds / len(res["boosters"])

    sc_s2 = h1_rows["stage2_score"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    sc_noprov = predict_zero_shot(res_noprov["boosters"], res_noprov["floors"], h1_rows, h1_q, arm="noprov", include_s1=True, include_shelf_flag=False, cache=h1_cache)
    sc_nopop = predict_zero_shot(res_nopop["boosters"], res_nopop["floors"], h1_rows, h1_q, arm="nopop", include_s1=True, include_shelf_flag=False, cache=h1_cache)
    sc_cap = _zs_predict_custom(res_cap, mask_writer=False)
    sc_cap_mw = _zs_predict_custom(res_cap, mask_writer=True)

    # Also fit no-writer v5.2 on W1-strict
    res_now = fit_oof_panel(
        w1s_rows, w1s_q, arm="capped_prior", cache=w1s_cache,
        include_s1=True, include_shelf_flag=False, rounds=300, num_leaves=31, min_child_samples=40,
        lr=0.04, threads=threads, non_np_share=0.30, writer_drop_share=1.0,
    )
    sc_now = _zs_predict_custom(res_now, mask_writer=True)

    rr_s2 = h1_layout.rr(sc_s2)
    rr_noprov = h1_layout.rr(sc_noprov)
    rr_nopop = h1_layout.rr(sc_nopop)
    rr_cap = h1_layout.rr(sc_cap)
    rr_cap_mw = h1_layout.rr(sc_cap_mw)
    rr_now = h1_layout.rr(sc_now)

    print("\n" + "=" * 88)
    print("PART 1B: REPRODUCED H1-154 ZERO-SHOT SUMMARY & BLOCK GAINS")
    print("=" * 88)
    print(f"  Legacy stage2_score        : MRR={rr_s2.mean():.5f}  Top1={(rr_s2==1).mean():.5f}")
    print(f"  v5.2 zs_w1s_s1_noprov      : MRR={rr_noprov.mean():.5f}  Top1={(rr_noprov==1).mean():.5f}")
    print(f"  v5.2 zs_w1s_s1_nopop       : MRR={rr_nopop.mean():.5f}  Top1={(rr_nopop==1).mean():.5f}")
    print(f"  v5.2 zs_w1s_s1_capped_prior: MRR={rr_cap.mean():.5f}  Top1={(rr_cap==1).mean():.5f}  pres={_h1_preservation(rr_cap, rr_s2)}")
    print(f"  v5.2 same (writer masked)  : MRR={rr_cap_mw.mean():.5f}  Top1={(rr_cap_mw==1).mean():.5f}  pres={_h1_preservation(rr_cap_mw, rr_s2)}")
    print(f"  v5.2 no-writer fit         : MRR={rr_now.mean():.5f}  Top1={(rr_now==1).mean():.5f}  pres={_h1_preservation(rr_now, rr_s2)}")
    print(f"  v5.2 capped_prior W1 OOF   : MRR={res_cap['mrr']:.5f}  block_gains={res_cap['block_gains']}")
    print(f"  v5.2 capped_prior top feats: {list(res_cap['top_features'].items())[:15]}")
    print(f"  v5.2 no-writer W1 OOF      : MRR={res_now['mrr']:.5f}  block_gains={res_now['block_gains']}")

    # 2. Standalone popularity & cap_syn clipping audit on H1-154!
    print("\n" + "=" * 88)
    print("PART 1C: `cap_syn <= 4.0` CLIPPING & STANDALONE POPULARITY/FEATURE AUDIT ON H1-154")
    print("=" * 88)
    syn_raw = np.maximum(np.nan_to_num(h1_aug["pc_synonyms"].cast(pl.Float64).to_numpy(), nan=0.0), 0.0)
    lit_raw = np.maximum(np.nan_to_num(h1_aug["pc_literature"].cast(pl.Float64).to_numpy(), nan=0.0), 0.0)
    pat_raw = np.maximum(np.nan_to_num(h1_aug["pc_patents"].cast(pl.Float64).to_numpy(), nan=0.0), 0.0)
    cid_raw = np.maximum(np.nan_to_num(h1_aug["pc_n_cids"].cast(pl.Float64).to_numpy(), nan=0.0), 0.0)
    sid_raw = np.maximum(np.nan_to_num(h1_aug["pc_sids"].cast(pl.Float64).to_numpy(), nan=0.0), 0.0) if "pc_sids" in h1_aug.columns else np.zeros(len(h1_aug))
    in_pub = np.nan_to_num(h1_aug["in_pubchem"].cast(pl.Float64).to_numpy(), nan=0.0)
    in_np = np.maximum(
        np.nan_to_num(h1_aug["in_coconut"].cast(pl.Float64).to_numpy(), nan=0.0),
        np.nan_to_num(h1_aug["in_lotus"].cast(pl.Float64).to_numpy(), nan=0.0),
    )

    # casmi.eval.report.prior_score exact formula check
    # Check legacy prior_score: log1p(lit) + 0.5*log1p(pat) + 0.5*log1p(syn) + ...
    from casmi.eval.report import prior_score as _legacy_prior_expr
    leg_prior = h1_aug.select(_legacy_prior_expr().alias("p"))["p"].cast(pl.Float64).fill_null(np.nan).to_numpy()

    def _mrr(arr: np.ndarray) -> float:
        return float(h1_layout.rr(arr).mean())

    def _top1(arr: np.ndarray) -> float:
        return float((h1_layout.rr(arr) == 1.0).mean())

    pop_checks = [
        ("pc_synonyms RAW (uncapped)", np.log1p(syn_raw)),
        ("pc_synonyms capped <= 8.0 (~2980)", np.minimum(np.log1p(syn_raw), 8.0)),
        ("pc_synonyms capped <= 6.0 (~402)", np.minimum(np.log1p(syn_raw), 6.0)),
        ("pc_synonyms capped <= 5.0 (~147)", np.minimum(np.log1p(syn_raw), 5.0)),
        ("pc_synonyms capped <= 4.0 (~54, v5.2)", np.minimum(np.log1p(syn_raw), 4.0)),
        ("pc_literature RAW", np.log1p(lit_raw)),
        ("pc_literature capped <= 4.0", np.minimum(np.log1p(lit_raw), 4.0)),
        ("pc_patents RAW", np.log1p(pat_raw)),
        ("pc_n_cids RAW", np.log1p(cid_raw)),
        ("pc_n_cids capped <= 3.0", np.minimum(np.log1p(cid_raw), 3.0)),
        ("pc_sids RAW (disallowed!)", np.log1p(sid_raw)),
        ("legacy casmi.eval.report.prior_score", leg_prior),
        ("v5.2 composite (capped <=4/4/4/3)", np.minimum(np.log1p(lit_raw), 4.0) + np.minimum(np.log1p(syn_raw), 4.0) + 0.5 * np.minimum(np.log1p(pat_raw), 4.0) + 0.5 * np.minimum(np.log1p(cid_raw), 3.0)),
        ("v5.2 composite UNCAPPED", np.log1p(lit_raw) + np.log1p(syn_raw) + 0.5 * np.log1p(pat_raw) + 0.5 * np.log1p(cid_raw)),
        ("e2e_v10_rag standalone", h1_cache.raw_engines["e2e_rag"]),
        ("fwd_v4_ll standalone", h1_cache.raw_engines["fwd_ll"]),
        ("tc_v7b_norag standalone", h1_cache.raw_engines["tc_norag"]),
        ("s1_inv_max standalone", h1_cache.raw_s1["s1_inv_max"]),
        ("s1_fwd_ll (legacy v2) standalone", h1_cache.raw_s1["s1_fwd_ll"]),
        ("legacy omni_total standalone", h1_aug["omni_total"].cast(pl.Float64).fill_null(np.nan).to_numpy() if "omni_total" in h1_aug.columns else np.full(len(h1_aug), np.nan)),
        ("legacy anb_max standalone", h1_aug["anb_max"].cast(pl.Float64).fill_null(np.nan).to_numpy() if "anb_max" in h1_aug.columns else np.full(len(h1_aug), np.nan)),
        ("legacy ana_max standalone", h1_cache.raw_s1["s1_ana_max"]),
    ]
    for lbl, arr in pop_checks:
        print(f"  {lbl:<40s}: MRR={_mrr(arr):.5f}  Top1={_top1(arr):.5f}")

    # Check how many H1 truths have syn > 54 (log1p > 4.0) AND share cap=4.0 with at least one decoy!
    is_t = h1_rows["is_true"].fill_null(False).to_numpy()
    q_idx = h1_cache.q_idx
    n_q = h1_cache.n_q
    t_syn = np.zeros(n_q)
    t_lit = np.zeros(n_q)
    t_sid = np.zeros(n_q)
    t_pub = np.zeros(n_q)
    t_np = np.zeros(n_q)
    t_w_fin = np.zeros(n_q, dtype=bool)
    n_decoys_at_syn_cap = np.zeros(n_q, dtype=int)
    n_decoys_higher_syn = np.zeros(n_q, dtype=int)
    max_decoy_syn = np.zeros(n_q)
    w_arr = h1_cache.raw_engines["writer"]
    for q in range(n_q):
        m = q_idx == q
        tm = m & is_t
        dm = m & ~is_t
        if tm.any():
            t_syn[q] = float(np.max(syn_raw[tm]))
            t_lit[q] = float(np.max(lit_raw[tm]))
            t_sid[q] = float(np.max(sid_raw[tm]))
            t_pub[q] = float(np.max(in_pub[tm]))
            t_np[q] = float(np.max(in_np[tm]))
            t_w_fin[q] = bool(np.any(np.isfinite(w_arr[tm])))
        if dm.any():
            max_decoy_syn[q] = float(np.max(syn_raw[dm]))
            n_decoys_at_syn_cap[q] = int(np.sum(np.log1p(syn_raw[dm]) >= 4.0))
            n_decoys_higher_syn[q] = int(np.sum(syn_raw[dm] >= t_syn[q]))

    clipped_truths = np.log1p(t_syn) > 4.0
    tied_at_cap = clipped_truths & (n_decoys_at_syn_cap > 0)
    print("\nH1 truth synonym clipping stats (154 queries):")
    print(f"  truth syn == 0          : {int((t_syn == 0).sum())} ({100*(t_syn==0).mean():.1f}%)")
    print(f"  truth syn 1..5          : {int(((t_syn >= 1) & (t_syn <= 5)).sum())} ({100*((t_syn>=1)&(t_syn<=5)).mean():.1f}%)")
    print(f"  truth syn 6..54         : {int(((t_syn >= 6) & (t_syn <= 54)).sum())} ({100*((t_syn>=6)&(t_syn<=54)).mean():.1f}%)")
    print(f"  truth syn > 54 (CLIPPED): {int(clipped_truths.sum())} ({100*clipped_truths.mean():.1f}%)")
    print(f"  truth syn > 54 & >=1 decoy ALSO >= 54 (TIE AT CAP!): {int(tied_at_cap.sum())} ({100*tied_at_cap.mean():.1f}%)")
    print(f"  truth lit == 0          : {int((t_lit == 0).sum())} ({100*(t_lit==0).mean():.1f}%)")
    print(f"  truth in_pubchem == 1   : {int((t_pub > 0).sum())} ({100*(t_pub>0).mean():.1f}%)")
    print(f"  truth in_coconut/lotus  : {int((t_np > 0).sum())} ({100*(t_np>0).mean():.1f}%)")
    print(f"  truth writer finite     : {int(t_w_fin.sum())} ({100*t_w_fin.mean():.1f}%)")

    # 3. Exact Query-by-Query Win/Loss Decomposition & Sliced Table (including obscure/low-synonym slice!)
    print("\n" + "=" * 88)
    print("PART 1D: EXACT QUERY-BY-QUERY WIN/LOSS DECOMPOSITION & SLICED PERFORMANCE ON H1-154")
    print("=" * 88)
    for tag, rr_arm in [
        ("v5.2_capped (w/ writer)", rr_cap),
        ("v5.2_capped (writer masked)", rr_cap_mw),
        ("v5.2_no_writer", rr_now),
    ]:
        diff = rr_arm - rr_s2
        wins = diff > 1e-9
        losses = diff < -1e-9
        ties = ~(wins | losses)
        gain_mass = float(diff[wins].sum() / n_q)
        loss_mass = float(diff[losses].sum() / n_q)
        ci = paired(diff, h1_fams)
        print(f"\n[{tag}] vs legacy stage2_score:")
        print(f"  Overall: {rr_arm.mean():.5f} vs {rr_s2.mean():.5f} (delta={diff.mean():+.5f}, CI={ci['ci95']})")
        print(f"  Wins: {int(wins.sum())} queries (MRR mass gained = +{gain_mass:.5f})")
        print(f"  Loss: {int(losses.sum())} queries (MRR mass lost   = {loss_mass:+.5f})")
        print(f"  Ties: {int(ties.sum())} queries")

    # Sliced breakdown across popularity, literature, writer availability, mass, DB membership
    mass = h1_q["physical_neutral_mass"].fill_null(0.0).to_numpy()
    slices = [
        ("ALL (154)", np.ones(n_q, dtype=bool)),
        ("syn == 0 (obscure!)", t_syn == 0),
        ("syn 1..5 (low)", (t_syn >= 1) & (t_syn <= 5)),
        ("syn 6..54 (mid, unclipped)", (t_syn >= 6) & (t_syn <= 54)),
        ("syn > 54 (CLIPPED!)", t_syn > 54),
        ("syn > 54 & decoy>=54 (TIED)", tied_at_cap),
        ("syn > 54 & no decoy>=54", clipped_truths & ~tied_at_cap),
        ("lit == 0 (obscure lit)", t_lit == 0),
        ("lit > 0", t_lit > 0),
        ("in_coconut/lotus == 1", t_np > 0),
        ("non-NP (pub only)", (t_np == 0) & (t_pub > 0)),
        ("writer finite on truth", t_w_fin),
        ("writer NaN on truth", ~t_w_fin),
        ("mass < 350", mass < 350),
        ("mass 350-550", (mass >= 350) & (mass < 550)),
        ("mass >= 550 (heavy)", mass >= 550),
    ]
    print(f"\n{'H1 Slice':<29s} {'n':>4s} {'leg_s2':>8s} {'noprov':>8s} {'nopop':>8s} {'v52_w':>8s} {'v52_mw':>8s} {'v52_nw':>8s} {'nw-s2':>8s} {'syn_raw':>8s} {'syn_c4':>8s}")
    rr_syn_raw = h1_layout.rr(np.log1p(syn_raw))
    rr_syn_c4 = h1_layout.rr(np.minimum(np.log1p(syn_raw), 4.0))
    for lbl, m in slices:
        if not m.any():
            continue
        print(
            f"{lbl:<29s} {int(m.sum()):>4d} {rr_s2[m].mean():>8.4f} {rr_noprov[m].mean():>8.4f} "
            f"{rr_nopop[m].mean():>8.4f} {rr_cap[m].mean():>8.4f} {rr_cap_mw[m].mean():>8.4f} "
            f"{rr_now[m].mean():>8.4f} {(rr_now[m]-rr_s2[m]).mean():>+8.4f} "
            f"{rr_syn_raw[m].mean():>8.4f} {rr_syn_c4[m].mean():>8.4f}"
        )

    # 4. Top-15 Worst Losses & Top-15 Biggest Wins (v5.2_no_writer AND v5.2_with_writer vs legacy stage2_score)
    def _dump_extremes(name: str, sc_arm: np.ndarray, rr_arm: np.ndarray):
        diff = rr_arm - rr_s2
        qids = h1_q["qid"].to_numpy()
        print(f"\n--- TOP 15 WORST LOSSES: {name} vs legacy stage2_score ---")
        hdr = f"{'qid':>5s} {'dRR':>7s} {'s2':>5s} {'v5':>5s} {'mass':>5s} {'T_syn':>5s} {'R_syn':>5s} {'T_lit':>5s} {'R_lit':>5s} {'T_sid':>5s} {'R_sid':>5s} {'T_pub':>5s} {'R_pub':>5s} {'T_np':>4s} {'R_np':>4s} {'sameF':>5s} {'dE2E':>6s} {'dFwd':>6s} {'dTC':>6s} {'dW4':>6s} {'dOmni':>6s} {'dInv':>6s} {'dPpm':>6s}"
        print(hdr)
        e2e_a = h1_cache.raw_engines["e2e_rag"]
        fwd_a = h1_cache.raw_engines["fwd_ll"]
        tc_a = h1_cache.raw_engines["tc_norag"]
        w4_a = h1_cache.raw_engines["writer"]
        inv_a = h1_cache.raw_s1["s1_inv_max"]
        omni_a = h1_aug["omni_total"].cast(pl.Float64).fill_null(np.nan).to_numpy() if "omni_total" in h1_aug.columns else np.full(len(h1_aug), np.nan)
        ppm_a = np.abs((h1_aug["mono"].cast(pl.Float64).to_numpy() - h1_aug["query_mass"].cast(pl.Float64).to_numpy()) / h1_aug["query_mass"].cast(pl.Float64).to_numpy() * 1e6) if "mono" in h1_aug.columns else np.full(len(h1_aug), np.nan)
        forms = h1_rows["formula"].to_numpy()
        order_loss = np.argsort(diff)[:15]
        order_win = np.argsort(-diff)[:15]
        for label, order in [("WORST LOSSES", order_loss), ("BIGGEST WINS", order_win)]:
            if label == "BIGGEST WINS":
                print(f"\n--- TOP 15 BIGGEST WINS: {name} vs legacy stage2_score ---")
                print(hdr)
            for qi in order:
                m = q_idx == qi
                ix = np.flatnonzero(m)
                t_ix = ix[is_t[ix]]
                if not len(t_ix):
                    continue
                ti = int(t_ix[np.argmax(sc_arm[t_ix])])
                # Pick the rival that beat truth in sc_arm (for losses) or in sc_s2 (for wins)
                d_ix = ix[~is_t[ix]]
                if label == "WORST LOSSES":
                    ri = int(d_ix[np.argmax(sc_arm[d_ix])])
                else:
                    ri = int(d_ix[np.argmax(sc_s2[d_ix])])
                rk_s2 = int(round(1.0 / rr_s2[qi])) if rr_s2[qi] > 0 else 999
                rk_v5 = int(round(1.0 / rr_arm[qi])) if rr_arm[qi] > 0 else 999
                def _d(a, _ti=ti, _ri=ri):
                    v = a[_ti] - a[_ri]
                    return f"{v:+6.2f}" if np.isfinite(v) else "   NaN"
                print(
                    f"{int(qids[qi]):>5d} {diff[qi]:>+7.3f} {rk_s2:>5d} {rk_v5:>5d} {mass[qi]:>5.0f} "
                    f"{syn_raw[ti]:>5.0f} {syn_raw[ri]:>5.0f} {lit_raw[ti]:>5.0f} {lit_raw[ri]:>5.0f} "
                    f"{sid_raw[ti]:>5.0f} {sid_raw[ri]:>5.0f} {int(in_pub[ti]):>5d} {int(in_pub[ri]):>5d} "
                    f"{int(in_np[ti]):>4d} {int(in_np[ri]):>4d} {int(forms[ti]==forms[ri]):>5d} "
                    f"{_d(e2e_a)} {_d(fwd_a)} {_d(tc_a)} {_d(w4_a)} {_d(omni_a)} {_d(inv_a)} {_d(ppm_a)}"
                )

    _dump_extremes("v5.2_capped (w/ writer)", sc_cap, rr_cap)
    _dump_extremes("v5.2_no_writer", sc_now, rr_now)

    # 5. W1 vs H1 Distribution Shift Table
    print("\n" + "=" * 88)
    print("PART 1E: W1-STRICT TRAIN vs H1-154 DISTRIBUTION SHIFT AUDIT")
    print("=" * 88)
    w1_is_t = w1s_rows["is_true"].fill_null(False).to_numpy()
    for name, w_arr_c, h_arr_c in [
        ("writer_v4 finite % (truth)", np.isfinite(w1s_cache.raw_engines["writer"][w1_is_t]), np.isfinite(h1_cache.raw_engines["writer"][is_t])),
        ("writer_v5 finite % (truth)", np.isfinite(w1s_cache.raw_engines["writer_v5"][w1_is_t]), np.isfinite(h1_cache.raw_engines["writer_v5"][is_t])),
        ("ce_present % (queries)", w1s_q["ce_present"].cast(pl.Float64).fill_null(0).to_numpy() > 0, h1_q["ce_present"].cast(pl.Float64).fill_null(0).to_numpy() > 0),
        ("in_pubchem % (truth)", w1s_cache.flags["in_pubchem"][w1_is_t] > 0, h1_cache.flags["in_pubchem"][is_t] > 0),
        ("in_pubchem % (decoys)", w1s_cache.flags["in_pubchem"][~w1_is_t] > 0, h1_cache.flags["in_pubchem"][~is_t] > 0),
        ("in_coconut/lotus % (truth)", np.maximum(w1s_cache.flags["in_coconut"], w1s_cache.flags["in_lotus"])[w1_is_t] > 0, np.maximum(h1_cache.flags["in_coconut"], h1_cache.flags["in_lotus"])[is_t] > 0),
        ("in_coconut/lotus % (decoys)", np.maximum(w1s_cache.flags["in_coconut"], w1s_cache.flags["in_lotus"])[~w1_is_t] > 0, np.maximum(h1_cache.flags["in_coconut"], h1_cache.flags["in_lotus"])[~is_t] > 0),
        ("in_library % (truth)", w1s_cache.flags["in_library"][w1_is_t] > 0, h1_cache.flags["in_library"][is_t] > 0),
        ("generated % (decoys)", w1s_cache.flags["generated"][~w1_is_t] > 0, h1_cache.flags["generated"][~is_t] > 0),
        ("pc_synonyms > 54 % (truth)", w1s_cache.pop_raw["pc_synonyms"][w1_is_t] > 54, h1_cache.pop_raw["pc_synonyms"][is_t] > 54),
        ("pc_literature == 0 % (truth)", w1s_cache.pop_raw["pc_literature"][w1_is_t] == 0, h1_cache.pop_raw["pc_literature"][is_t] == 0),
        ("s1_lib_sim_max > 0 % (truth)", np.nan_to_num(w1s_cache.raw_s1["s1_lib_sim_max"][w1_is_t], nan=0.0) > 0, np.nan_to_num(h1_cache.raw_s1["s1_lib_sim_max"][is_t], nan=0.0) > 0),
        ("s1_ana_max finite % (truth)", np.isfinite(w1s_cache.raw_s1["s1_ana_max"][w1_is_t]), np.isfinite(h1_cache.raw_s1["s1_ana_max"][is_t])),
    ]:
        print(f"  {name:<34s}: W1={100*w_arr_c.mean():6.1f}%  |  H1={100*h_arr_c.mean():6.1f}%")
    if "pool" in w1s_q.columns:
        print("  W1-strict query pools:", w1s_q["pool"].value_counts().to_dicts())

    # 6. Controlled Diagnostic Counterfactuals (fit ONLY on W1-strict, evaluated on H1-154!)
    # Tests EXACT causal contribution of:
    #   (A) Cap on pc_synonyms/lit/pat/cid: 4.0 vs 6.0 vs uncapped (inf)
    #   (B) Adding within-query percentile (`_pct`) & formula-level (`formula_literature`, `formula_syn`, `formula_np`, `formula_share`)
    #   (C) Dropping `s1_lib_*` (zero on H1, huge on W1!) and `ce_present` (100% on W1, 0% on H1)
    #   (D) Using `non_np_share=0.50` / `0.70` (since H1 is 60%+ non-NP standards!)
    #   (E) Adding legacy `pc_sids` ONLY as a diagnostic to measure if legacy stage2_score got an unfair pc_sids edge!
    print("\n" + "=" * 88)
    print("PART 1F: CONTROLLED W1-ONLY COUNTERFACTUAL ABLATIONS (DIAGNOSTIC ONLY!)")
    print("=" * 88)

    # Precompute base matrices for W1-strict and H1 using fold-0 spread floors (fast & deterministic 5-fold CV)
    from scripts.modifinder_align.read import family_folds
    w1_folds, _ = family_folds(w1s_q)
    w1_y = w1s_rows["is_true"].cast(pl.Int32).to_numpy()
    w1_qi, w1_nq = w1s_cache.q_idx, w1s_cache.n_q
    h1_qi, h1_nq = h1_cache.q_idx, h1_cache.n_q
    w1_layout = Layout.from_rows(w1s_rows, w1s_q)

    def _run_cf(label: str, *, cap_val: float | None = 4.0, add_pct: bool = False, add_form_agg: bool = False,
                add_abs_ppm: bool = False, drop_lib_ce: bool = False, non_np: float = 0.30,
                no_writer: bool = True, drop_e180: bool = False, weight_obscure: bool = False):
        oof = np.full(len(w1s_rows), np.nan)
        h1_p = np.zeros(len(h1_rows))
        for fold in range(5):
            held = w1_folds == fold
            tr = ~held
            if drop_e180 and "pool" in w1s_q.columns:
                tr = tr & (w1s_q["pool"].to_numpy() != "e180")
            fl = fit_spread_floors(w1s_rows, w1s_q, tr, include_s1=True, cache=w1s_cache)
            Xw, sp = build_features(w1s_rows, w1s_q, fl, arm="capped_prior", include_s1=True, include_shelf_flag=False, cache=w1s_cache)
            Xh, _ = build_features(h1_rows, h1_q, fl, arm="capped_prior", include_s1=True, include_shelf_flag=False, cache=h1_cache)
            names = list(sp.names)
            mono = list(sp.monotone)

            # Optional cap override on cap_pc_* and composite
            if cap_val != 4.0:
                def _patch_caps(X, cache, _names=names):
                    X = X.copy()
                    idx = {n: i for i, n in enumerate(_names)}
                    c_lim = np.inf if cap_val is None else cap_val
                    c_cid = np.inf if cap_val is None else max(3.0, cap_val - 1.0)
                    lit = np.minimum(np.log1p(cache.pop_raw["pc_literature"]), c_lim)
                    syn = np.minimum(np.log1p(cache.pop_raw["pc_synonyms"]), c_lim)
                    pat = np.minimum(np.log1p(cache.pop_raw["pc_patents"]), c_lim)
                    cid = np.minimum(np.log1p(cache.pop_raw["pc_n_cids"]), c_cid)
                    org = np.minimum(np.log1p(cache.pop_raw["coconut_organisms"] + cache.pop_raw["lotus_organisms"]), c_lim)
                    from scripts.stage2_v5.features import _group_max_gap, _query_mean_std
                    X[:, idx["cap_pc_literature"]] = lit
                    X[:, idx["cap_pc_synonyms"]] = syn
                    X[:, idx["cap_pc_patents"]] = pat
                    X[:, idx["cap_pc_n_cids"]] = cid
                    X[:, idx["cap_organisms"]] = org
                    X[:, idx["cap_syn_qgap"]] = _group_max_gap(syn, cache.q_idx, cache.n_q)
                    X[:, idx["cap_syn_fgap"]] = _group_max_gap(syn, cache.fg_ids, cache.n_fg)
                    X[:, idx["cap_lit_qgap"]] = _group_max_gap(lit, cache.q_idx, cache.n_q)
                    X[:, idx["cap_cid_qgap"]] = _group_max_gap(cid, cache.q_idx, cache.n_q)
                    comp = lit + syn + 0.5 * pat + 0.5 * cid
                    qm, _ = _query_mean_std(comp, cache.q_idx, cache.n_q)
                    sh = cache.q_counts / (cache.q_counts + 4.0)
                    X[:, idx["cap_pop_composite_delta"]] = (comp - qm[cache.q_idx]) * sh[cache.q_idx]
                    X[:, idx["cap_pop_composite_qgap"]] = _group_max_gap(comp, cache.q_idx, cache.n_q)
                    X[:, idx["cap_pop_composite_fgap"]] = _group_max_gap(comp, cache.fg_ids, cache.n_fg)
                    return X
                Xw = _patch_caps(Xw, w1s_cache)
                Xh = _patch_caps(Xh, h1_cache)

            extra_w, extra_h, extra_n, extra_m = [], [], [], []
            if add_pct:
                # Within-query percentile rank of core engines + composite popularity (matching casmi.rank *_pct!)
                def _pcts(rows_df, cache, X, _names=names):
                    idx = {n: i for i, n in enumerate(_names)}
                    cols = []
                    for cn in ("e2e_rag_z", "fwd_ll_z", "tc_norag_z", "cap_pc_synonyms", "cap_pop_composite_delta", "s1_inv_max_z", "s1_ana_max_z"):
                        if cn in idx:
                            s = pl.DataFrame({"q": cache.q_idx, "v": X[:, idx[cn]].astype(np.float64)})
                            r = s.select((pl.col("v").fill_nan(None).rank("average").over("q") / pl.len().over("q")).fill_null(np.nan))["v"].to_numpy()
                            cols.append(r.astype(np.float32))
                    return cols
                pw, ph = _pcts(w1s_rows, w1s_cache, Xw), _pcts(h1_rows, h1_cache, Xh)
                for j, (cw, ch) in enumerate(zip(pw, ph, strict=True)):
                    extra_w.append(cw)
                    extra_h.append(ch)
                    extra_n.append(f"pct_{j}")
                    extra_m.append(1)

            if add_form_agg:
                def _faggs(cache):
                    n_fg = cache.n_fg
                    fg = cache.fg_ids
                    f_syn = np.bincount(fg, weights=cache.pop_raw["pc_synonyms"], minlength=n_fg)[fg]
                    f_lit = np.bincount(fg, weights=cache.pop_raw["pc_literature"], minlength=n_fg)[fg]
                    f_pub = np.bincount(fg, weights=cache.flags["in_pubchem"], minlength=n_fg)[fg]
                    f_share = cache.fg_counts.astype(np.float64) / np.maximum(cache.q_counts[cache.q_idx], 1.0)
                    return [
                        np.log1p(f_syn).astype(np.float32),
                        np.log1p(f_lit).astype(np.float32),
                        np.log1p(f_pub).astype(np.float32),
                        f_share.astype(np.float32),
                    ]
                fw, fh = _faggs(w1s_cache), _faggs(h1_cache)
                for j, (cw, ch) in enumerate(zip(fw, fh, strict=True)):
                    extra_w.append(cw)
                    extra_h.append(ch)
                    extra_n.append(f"fagg_{j}")
                    extra_m.append(0)

            if extra_w:
                Xw = np.column_stack([Xw, *extra_w]).astype(np.float32)
                Xh = np.column_stack([Xh, *extra_h]).astype(np.float32)
                names.extend(extra_n)
                mono.extend(extra_m)

            if no_writer:
                keep_ix = [i for i, n in enumerate(names) if not n.startswith("writer_")]
                Xw, Xh = Xw[:, keep_ix], Xh[:, keep_ix]
                names = [names[i] for i in keep_ix]
                mono = [mono[i] for i in keep_ix]

            if drop_lib_ce:
                drop_set = {"s1_lib_sim_max_z", "s1_lib_sim_max_qgap", "s1_lib_frag_max_z", "s1_lib_frag_max_qgap", "in_library", "ce_present"}
                keep_ix = [i for i, n in enumerate(names) if n not in drop_set]
                Xw, Xh = Xw[:, keep_ix], Xh[:, keep_ix]
                names = [names[i] for i in keep_ix]
                mono = [mono[i] for i in keep_ix]

            # Build train matrix with non_np copies
            tr_ix = np.flatnonzero(tr[w1_qi])
            g_tr = np.bincount(w1_qi[tr_ix], minlength=w1_nq)[tr]
            g_tr = g_tr[g_tr > 0]
            X_parts, y_parts, g_parts, w_parts = [Xw[tr_ix]], [w1_y[tr_ix]], [g_tr], []
            if non_np > 0:
                from scripts.stage2_v5.train_eval import _member_truth_queries
                mem_q = _member_truth_queries(w1s_rows, w1_qi, w1_nq)
                w_orig = np.where(mem_q[w1_qi[tr_ix]], 1.0 - non_np, 1.0)
                w_parts.append(w_orig)
                tr_mem = tr & mem_q
                if tr_mem.any():
                    mem_ix = np.flatnonzero(tr_mem[w1_qi])
                    g_m = np.bincount(w1_qi[mem_ix], minlength=w1_nq)[tr_mem]
                    g_m = g_m[g_m > 0]
                    # Clear NP cols by name
                    from scripts.stage2_v5.features import NP_DB_CLEAR_COLS
                    Xc = Xw[mem_ix].copy()
                    nidx = {n: i for i, n in enumerate(names)}
                    for c in NP_DB_CLEAR_COLS:
                        if c in nidx:
                            Xc[:, nidx[c]] = np.nan if c == "np_likeness" else 0.0
                    X_parts.append(Xc)
                    y_parts.append(w1_y[mem_ix])
                    g_parts.append(g_m)
                    w_parts.append(np.full(len(mem_ix), non_np))
                X_fit = np.vstack(X_parts)
                y_fit = np.concatenate(y_parts)
                g_fit = np.concatenate(g_parts)
                w_fit = np.concatenate(w_parts)
            else:
                X_fit, y_fit, g_fit, w_fit = Xw[tr_ix], w1_y[tr_ix], g_tr, None

            dtr = lgb.Dataset(X_fit, label=y_fit, group=g_fit, weight=w_fit, feature_name=names, free_raw_data=True)
            params = {
                "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [25], "lambdarank_truncation_level": 25,
                "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 1.0, "monotone_constraints": mono,
                "deterministic": True, "force_col_wise": True, "seed": 0, "verbose": -1, "n_jobs": threads,
            }
            bst = lgb.train(params, dtr, num_boost_round=300)
            va_ix = np.flatnonzero(held[w1_qi])
            oof[va_ix] = bst.predict(Xw[va_ix])
            p = bst.predict(Xh)
            q_cnt = np.maximum(h1_cache.q_counts, 1.0)
            m = np.bincount(h1_qi, weights=p, minlength=h1_nq) / q_cnt
            c = p - m[h1_qi]
            sd = np.sqrt(np.bincount(h1_qi, weights=c * c, minlength=h1_nq) / q_cnt)
            h1_p += c / np.where(sd[h1_qi] > 1e-12, sd[h1_qi], 1.0)

        h1_p /= 5.0
        rr_w1 = w1_layout.rr(oof)
        rr_h1 = h1_layout.rr(h1_p)
        hv = mass >= 550
        obs = t_syn <= 5
        clip = t_syn > 54
        print(
            f"  {label:<44s} | W1={rr_w1.mean():.5f} | H1={rr_h1.mean():.5f} "
            f"(hv={rr_h1[hv].mean():.4f}, syn<=5={rr_h1[obs].mean():.4f}, syn>54={rr_h1[clip].mean():.4f}) "
            f"vs_s2={rr_h1.mean()-rr_s2.mean():+.5f}"
        )
        return {"w1": float(rr_w1.mean()), "h1": float(rr_h1.mean()), "h1_hv": float(rr_h1[hv].mean()),
                "h1_low_syn": float(rr_h1[obs].mean()), "h1_clipped": float(rr_h1[clip].mean())}

    cf_results = {}
    # Also check legacy stage2_score's own exact prior_score (uncapped) + raw features
    cf_results["base_nw_cap4"] = _run_cf("Base no-writer (cap=4.0, non_np=0.30)", cap_val=4.0, no_writer=True)
    cf_results["nw_cap6"] = _run_cf("Raise popularity cap 4.0 -> 6.0", cap_val=6.0, no_writer=True)
    cf_results["nw_uncapped"] = _run_cf("UNCAPPED popularity (cap=inf)", cap_val=None, no_writer=True)
    cf_results["nw_cap4_pct"] = _run_cf("+ within-query _pct ranks (cap=4.0)", cap_val=4.0, add_pct=True, no_writer=True)
    cf_results["nw_cap4_fagg"] = _run_cf("+ formula_syn/lit/pub/share (cap=4.0)", cap_val=4.0, add_form_agg=True, no_writer=True)
    cf_results["nw_cap4_droplibce"] = _run_cf("- drop s1_lib_* & ce_present (cap=4.0)", cap_val=4.0, drop_lib_ce=True, no_writer=True)
    cf_results["nw_cap4_nonnp60"] = _run_cf("non_np_share 0.30 -> 0.60 (cap=4.0)", cap_val=4.0, non_np=0.60, no_writer=True)
    cf_results["nw_cap4_no_e180"] = _run_cf("drop e180 from W1 train (cap=4.0)", cap_val=4.0, drop_e180=True, no_writer=True)
    cf_results["nw_uncap_pct_fagg_nonnp60"] = _run_cf("COMBO: uncapped + _pct + fagg + non_np=0.60", cap_val=None, add_pct=True, add_form_agg=True, non_np=0.60, no_writer=True)
    cf_results["with_writer_uncapped"] = _run_cf("WITH writer (cap=inf)", cap_val=None, no_writer=False)
    cf_results["with_writer_cap4_pct"] = _run_cf("WITH writer + _pct (cap=4.0)", cap_val=4.0, add_pct=True, no_writer=False)

    return {
        "legacy": legacy_info,
        "h1_summary": {
            "stage2_score": float(rr_s2.mean()),
            "noprov": float(rr_noprov.mean()),
            "nopop": float(rr_nopop.mean()),
            "v52_capped_w": float(rr_cap.mean()),
            "v52_capped_mw": float(rr_cap_mw.mean()),
            "v52_no_writer": float(rr_now.mean()),
        },
        "counterfactuals": cf_results,
    }


def run_task2_holdout_audit() -> dict:
    """Audit all local open datasets & splits for a fresh, strictly zero-exposure, H1-like holdout panel."""
    print("\n" + "=" * 88)
    print("PART 2: FRESH UNTOUCHED H1-LIKE HOLDOUT PANEL AUDIT (ZERO-EXPOSURE CHECK)")
    print("=" * 88)

    # 1. Gather ALL known training/eval exposure metric_keys (ik14) across the whole codebase!
    from casmi.chem import metric_key
    # V4 training corpus & guard
    corpus_struct = pl.read_parquet(DATA / "corpus/structures.parquet")
    print(f"corpus/structures.parquet: shape={corpus_struct.shape}, cols={corpus_struct.columns}")
    corpus_keys = set(corpus_struct["ik14"].drop_nulls().to_list()) if "ik14" in corpus_struct.columns else set()
    if "key" in corpus_struct.columns:
        corpus_keys |= set(corpus_struct["key"].drop_nulls().to_list())

    # Read corpus spectra breakdown
    corpus_spec = pl.read_parquet(DATA / "corpus/spectra.parquet", columns=["mol_id", "lib", "ce", "adduct", "precursor_mz"]) if (DATA / "corpus/spectra.parquet").exists() else None
    if corpus_spec is not None:
        print(f"corpus/spectra.parquet: {len(corpus_spec):,} rows")
        print("  libs:", corpus_spec["lib"].value_counts().sort("count", descending=True).to_dicts())
        no_ce = corpus_spec.filter(pl.col("ce").is_null() | (pl.col("ce").list.len() == 0))
        print(f"  spectra with null/empty CE: {len(no_ce):,} ({100*len(no_ce)/len(corpus_spec):.1f}%)")
        print("  no-CE by lib:", no_ce["lib"].value_counts().sort("count", descending=True).head(10).to_dicts())

    # Excluded mols in data/splits/train_excluded_mols.npy and val_spectra.npy
    excl_mols = set(np.load(DATA / "splits/train_excluded_mols.npy").tolist())
    mol_id_col = "mol_id" if "mol_id" in corpus_struct.columns else corpus_struct.columns[0]
    key_col = "key" if "key" in corpus_struct.columns else ("metric_key" if "metric_key" in corpus_struct.columns else "ik14")
    # Build trained vs excluded key sets from corpus
    if key_col in corpus_struct.columns and mol_id_col in corpus_struct.columns:
        in_train_corpus = corpus_struct.filter(~pl.col(mol_id_col).is_in(list(excl_mols)))
        in_excl_corpus = corpus_struct.filter(pl.col(mol_id_col).is_in(list(excl_mols)))
        trained_corpus_keys = set(in_train_corpus[key_col].drop_nulls().to_list())
        excl_corpus_keys = set(in_excl_corpus[key_col].drop_nulls().to_list())
        print(f"  corpus trained keys: {len(trained_corpus_keys):,}, train_excluded_mols keys: {len(excl_corpus_keys):,}")
    else:
        trained_corpus_keys, excl_corpus_keys = set(), set()

    # Check H1-154, W1, NP500, clean_z keys
    h1_truth = pl.read_parquet(DATA / "tmp/lead/h1e2e/truth.parquet")
    print(f"H1 truth.parquet: shape={h1_truth.shape}, cols={h1_truth.columns}")
    h1_keys = set()
    for c in ("key", "metric_key", "ik14", "truth_ik14", "inchikey14"):
        if c in h1_truth.columns:
            h1_keys |= {str(x)[:14] for x in h1_truth[c].drop_nulls().to_list()}
    if not h1_keys and "smiles" in h1_truth.columns:
        h1_keys = {metric_key(s) for s in h1_truth["smiles"].drop_nulls().to_list() if metric_key(s)}

    w1_q_df = pl.read_parquet(DATA / "splits/queries.parquet")
    print(f"splits/queries.parquet: shape={w1_q_df.shape}, cols={w1_q_df.columns}")
    w1_keys = set()
    for c in ("key", "metric_key", "ik14", "truth_ik14", "inchikey14"):
        if c in w1_q_df.columns:
            w1_keys |= {str(x)[:14] for x in w1_q_df[c].drop_nulls().to_list()}

    # Check ALL V4/E2E/Writer/TC training key sets we can locate on disk
    extra_train_keys: set[str] = set(trained_corpus_keys)
    for label, p in [
        ("c2_wpack2", DATA / "aligned/wpack2_p128/keys.npy"),
        ("v4_train_keys", DATA / "tmp/forward_v3_20261126/admission/train_keys.npy"),
    ]:
        if p.exists():
            arr = np.load(p, allow_pickle=True)
            ks = {str(x)[:14] for x in arr}
            print(f"  loaded {label}: {len(ks):,} keys")
            extra_train_keys |= ks

    # Check library keys (data/library/)
    for p in sorted((DATA / "library").glob("*.parquet")):
        sch = pl.read_parquet_schema(p)
        kc = next((c for c in ("key", "metric_key", "ik14", "inchikey14") if c in sch), None)
        if kc:
            ks = set(pl.read_parquet(p, columns=[kc])[kc].drop_nulls().to_list())
            print(f"  library/{p.name}: {len(ks):,} unique {kc}")
            extra_train_keys |= {str(x)[:14] for x in ks}

    # Check MassSpecGym1.5.tsv & MassSpecGym.tsv splits + CE!
    print("\n--- Candidate Holdout 1: MassSpecGym / MassSpecGym1.5 ---")
    for fn in ("MassSpecGym.tsv", "MassSpecGym1.5.tsv"):
        p = DATA / "raw/massspecgym" / fn
        if not p.exists():
            continue
        df = pl.read_csv(p, separator="\t", columns=["inchikey", "fold", "collision_energy", "instrument_type", "adduct", "precursor_mz", "smiles"], ignore_errors=True)
        df = df.with_columns(pl.col("inchikey").str.slice(0, 14).alias("ik14"))
        print(f"  {fn}: rows={len(df):,}, folds={df['fold'].value_counts().to_dicts()}")
        for fld in ("test", "val"):
            sub = df.filter(pl.col("fold") == fld)
            if len(sub) == 0:
                continue
            iks = set(sub["ik14"].drop_nulls().to_list())
            in_corp = iks & corpus_keys
            in_tr = iks & extra_train_keys
            in_w1 = iks & w1_keys
            in_h1 = iks & h1_keys
            fresh = iks - extra_train_keys - w1_keys - h1_keys
            no_ce_sub = sub.filter(pl.col("collision_energy").is_null() | (pl.col("collision_energy").cast(pl.String) == "nan"))
            fresh_no_ce = set(no_ce_sub["ik14"].drop_nulls().to_list()) - extra_train_keys - w1_keys - h1_keys
            print(f"    fold={fld}: {len(sub):,} spec, {len(iks):,} ik14 | in_corpus={len(in_corp)}, in_train/lib={len(in_tr)}, in_W1={len(in_w1)}, in_H1={len(in_h1)} | FRESH={len(fresh)} (no-CE fresh={len(fresh_no_ce)})")

    # Candidate Holdout 2: panel_policy_fresh.parquet & panel_enveda_ext_frozen.parquet
    print("\n--- Candidate Holdout 2: data/splits/panel_*.parquet ---")
    for fn in ("panel_policy_fresh.parquet", "panel_enveda_ext_frozen.parquet"):
        df = pl.read_parquet(DATA / "splits" / fn)
        iks = {str(x)[:14] for x in df["key"].drop_nulls().to_list()}
        in_tr = iks & extra_train_keys
        in_corp = iks & corpus_keys
        in_w1 = iks & w1_keys
        in_h1 = iks & h1_keys
        fresh = iks - extra_train_keys - w1_keys - h1_keys
        print(f"  {fn}: {len(df):,} rows, {len(iks)} unique keys | in_corpus={len(in_corp)}, in_train/lib={len(in_tr)}, in_W1={len(in_w1)}, in_H1={len(in_h1)} | FRESH_UNSEEN={len(fresh)}")

    # Candidate Holdout 3: CASMI 2016 & CASMI 2017 (`data/raw/casmi_hist/`)
    print("\n--- Candidate Holdout 3: CASMI 2016 & CASMI 2017 (data/raw/casmi_hist/) ---")
    for fn in ("dl/2016_solutions_casmi2016_cat2and3.csv", "dl/2017_CASMI-solutions.csv"):
        p = DATA / "raw/casmi_hist" / fn
        if not p.exists():
            continue
        df = pl.read_csv(p, ignore_errors=True)
        print(f"  {fn}: shape={df.shape}, cols={df.columns[:10]}")
        ik_col = next((c for c in df.columns if "inchikey" in c.lower()), None)
        sm_col = next((c for c in df.columns if "smiles" in c.lower()), None)
        iks = set()
        if ik_col:
            iks = {str(x).strip()[:14] for x in df[ik_col].drop_nulls().to_list() if len(str(x).strip()) >= 14}
        elif sm_col:
            iks = {metric_key(s) for s in df[sm_col].drop_nulls().to_list() if metric_key(s)}
        in_tr = iks & extra_train_keys
        in_corp = iks & corpus_keys
        in_w1 = iks & w1_keys
        in_h1 = iks & h1_keys
        fresh = iks - extra_train_keys - w1_keys - h1_keys
        print(f"    unique ik14={len(iks)} | in_corpus={len(in_corp)}, in_train/lib={len(in_tr)}, in_W1={len(in_w1)}, in_H1={len(in_h1)} | FRESH_UNSEEN={len(fresh)}")

    # Candidate Holdout 4: clean_z (`z_np`, `z_other`) & `np500` & `data/raw/gnps2` / `enveda180_zenodo`
    print("\n--- Candidate Holdout 4: clean_z (z_np, z_other) & data/raw/enveda180_zenodo & gnps2 ---")
    cz_dir = DATA / "tmp/iso_rag_20261124/clean-z-stage"
    if cz_dir.exists():
        for p in sorted(cz_dir.rglob("*.parquet")):
            if "queries" in p.name or "truth" in p.name or "manifest" in p.name:
                df = pl.read_parquet(p)
                kc = next((c for c in ("truth_key", "key", "ik14", "truth_ik14") if c in df.columns), None)
                n_u = df[kc].n_unique() if kc else len(df)
                print(f"  clean_z/{p.relative_to(cz_dir)}: shape={df.shape}, unique({kc})={n_u}")

    # Check all parquet/tsv/mgf files under data/raw/enveda180_zenodo, data/raw/massbank, data/raw/mona, data/raw/gnps2
    for sub in ("enveda180_zenodo", "massbank", "mona", "mona_gnps", "gnps_nist14_matches"):
        d = DATA / "raw" / sub
        if d.exists():
            files = [(f.name, round(f.stat().st_size / 1e6, 1)) for f in sorted(d.iterdir()) if f.is_file()]
            print(f"  raw/{sub}: {files[:8]}")

    # Check if there are held-out corpus structures in `train_excluded_mols` that are NOT in W1/H1/NP500!
    qrr = pl.read_parquet(DATA / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-report/query_rr.parquet")
    np500_keys = {str(x)[:14] for x in qrr.filter(pl.col("panel") == "np500-k128")["truth_key"].drop_nulls().to_list()}
    w1_eval_keys = {str(x)[:14] for x in qrr.filter(pl.col("panel") == "w1")["truth_key"].drop_nulls().to_list()}
    excl_unused = excl_corpus_keys - w1_keys - w1_eval_keys - h1_keys - np500_keys
    print("\n--- Candidate Holdout 5: Unused train_excluded_mols in data/corpus ---")
    print(f"  excl_corpus_keys={len(excl_corpus_keys):,}, w1_keys={len(w1_keys):,}, w1_eval={len(w1_eval_keys):,}, np500={len(np500_keys):,}, h1={len(h1_keys):,}")
    print(f"  excl_corpus_keys NOT in W1/NP500/H1: {len(excl_unused):,}")
    if excl_unused and corpus_spec is not None:
        mids = set(corpus_struct.filter(pl.col(key_col).is_in(list(excl_unused)))[mol_id_col].to_list())
        sub_sp = corpus_spec.filter(pl.col("mol_id").is_in(list(mids)))
        print(f"    unused excl spectra: {len(sub_sp):,}, libs: {sub_sp['lib'].value_counts().head(10).to_dicts()}")
        print(f"    unused excl null/empty CE spectra: {len(sub_sp.filter(pl.col('ce').is_null() | (pl.col('ce').list.len() == 0))):,}")

    # Check data/tmp/toys_20261119/astra for any frozen external panels (e.g. M4, CASMI, external standards)
    astra_dir = DATA / "tmp/toys_20261119/astra"
    if astra_dir.exists():
        print("\n--- Candidate Holdout 6: Astra frozen panels ---")
        for p in sorted(astra_dir.rglob("*.json"))[:20]:
            print(f"  {p.relative_to(DATA)}")

    return {"h1_keys": len(h1_keys), "w1_keys": len(w1_keys), "excl_unused": len(excl_unused)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t1 = run_task1_autopsy(threads=4)
    t2 = run_task2_holdout_audit()
    out_path = OUT_DIR / "autopsy_summary.json"
    out_path.write_text(json.dumps({"task1": t1, "task2": t2}, indent=2, default=str))
    print(f"\nSaved autopsy summary to {out_path}")


if __name__ == "__main__":
    main()
