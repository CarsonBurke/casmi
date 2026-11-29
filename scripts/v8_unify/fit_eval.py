"""End-to-end 5-fold family-OOF fit and zero-shot evaluation of v8-unify (3-Pillar: PurePhysics, Arm 1a/1b, Arm 2).

Supports drop-in plugin parquets (e.g. NP500-right K64 freshly scored tapes, Forward-TTA,
IonizeBayes, Forward-v5, SpecDuel) via ``--extra-plugins``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl

from casmi import compile_cache, usage
from casmi.absent import slotfill
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    make_family_folds,
    save_artifact,
)
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import (
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    UnifiedPanel,
    eval_issued_rr,
    evaluate_swapguard,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
    replay_v7fix_baseline,
)

DATA = Path("/home/marvin/Documents/repositories/casmi/data")


def _truth_mask(panel: UnifiedPanel, workers: int) -> np.ndarray:
    from casmi.chem import keys_sharing
    from casmi.specworld.data import check_unsealed
    from scripts.specworld.formula_picker_panels import W1_LEDGER

    drawings = pl.read_parquet(check_unsealed(DATA / W1_LEDGER), columns=["qid", "truth_key", "truth_smiles"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    owners_t = panel.owners.select("qid", "truth_key").join(drawings, on=["qid", "truth_key"], how="left")
    keys = keys_sharing(
        panel.slots["smiles"],
        owners_t["truth_smiles"],
        workers,
        groups=panel.slots["qid"],
        target_groups=owners_t["qid"],
    )
    mk = pl.Series(np.char.decode(keys, "ascii"))
    joined = panel.slots.select("qid").with_columns(__mk=mk).join(
        panel.owners.select("qid", "truth_key"), on="qid", how="left", maintain_order="left"
    )
    return (joined["__mk"] == joined["truth_key"]).fill_null(False).to_numpy()


def _average_arm1(models: list[Arm1WithinFormulaModel], avg_phys: PurePhysicsModel) -> Arm1WithinFormulaModel:
    ref = models[0]
    return Arm1WithinFormulaModel(
        w_s2_gap_z=float(np.mean([m.w_s2_gap_z for m in models])),
        w_c2_lo=float(np.mean([m.w_c2_lo for m in models])),
        w_c2_hi=float(np.mean([m.w_c2_hi for m in models])),
        alpha_q=float(np.mean([m.alpha_q for m in models])),
        gate_bias=float(np.mean([m.gate_bias for m in models])),
        gate_weights=tuple(float(np.mean([m.gate_weights[i] for m in models])) for i in range(4)),
        w_phys=float(np.mean([m.w_phys for m in models])),
        w_w5=float(np.mean([m.w_w5 for m in models])),
        extra_plugin_cols=ref.extra_plugin_cols,
        extra_plugin_weights=tuple(
            float(np.mean([m.extra_plugin_weights[i] for m in models])) for i in range(len(ref.extra_plugin_cols))
        ),
        physics_model=avg_phys,
        hyp_f0_extra=float(np.mean([m.hyp_f0_extra for m in models])),
        hyp_f0_rank_extra=float(np.mean([m.hyp_f0_rank_extra for m in models])),
        hyp_phys_weight=float(np.mean([m.hyp_phys_weight for m in models])),
    )


def _average_arm2(models: list[Arm2CrossChannelInterleave]) -> Arm2CrossChannelInterleave:
    ref = models[0]
    return Arm2CrossChannelInterleave(
        tau_m=float(np.mean([m.tau_m for m in models])),
        gamma_m=float(np.mean([m.gamma_m for m in models])),
        tau_h=float(np.mean([m.tau_h for m in models])),
        gamma_h=float(np.mean([m.gamma_h for m in models])),
        pi_bias=float(np.mean([m.pi_bias for m in models])),
        pi_weights=tuple(float(np.mean([m.pi_weights[i] for m in models])) for i in range(len(ref.pi_weights))),
        pi_feature_names=ref.pi_feature_names,
        channel_norm_k=ref.channel_norm_k,
    )


def _w1_strata_report(owners: pl.DataFrame, base_rr: np.ndarray, arm_rr: np.ndarray, draws: int = 5000) -> dict:
    fams = owners["family"].to_numpy()
    out: dict = {}
    out["all_2736"] = paired_family_bootstrap(base_rr, arm_rr, fams, draws=draws)

    disj = owners["is_disjoint"].to_numpy()
    out["disjoint_1713"] = paired_family_bootstrap(base_rr[disj], arm_rr[disj], fams[disj], draws=draws)

    for tag, mask in (("all_class_mix", np.ones(owners.height, dtype=bool)), ("disjoint_class_mix", disj)):
        sub_o = owners.filter(pl.Series(mask))
        cls_arr = sub_o["cls"].to_numpy()
        w = np.zeros(len(cls_arr), dtype=np.float64)
        for c, share in (("C1", 0.16), ("C2", 0.45), ("C3", 0.39)):
            cm = cls_arr == c
            if cm.any():
                w[cm] = share / cm.sum()
        out[tag] = paired_family_bootstrap(base_rr[mask], arm_rr[mask], fams[mask], weights=w, draws=draws)

    for col in ("weight_median", "weight_host_median", "weight", "board_weight"):
        if col in owners.columns:
            w = owners[col].fill_null(0.0).to_numpy().astype(np.float64)
            valid = w > 0
            if valid.any():
                out[f"chemistry_{col}"] = paired_family_bootstrap(
                    base_rr[valid], arm_rr[valid], fams[valid], weights=w[valid], draws=draws
                )
                vd = valid & disj
                if vd.any():
                    out[f"disjoint_chemistry_{col}"] = paired_family_bootstrap(
                        base_rr[vd], arm_rr[vd], fams[vd], weights=w[vd], draws=draws
                    )

    for cls in ("C1", "C2", "C3"):
        m = (owners["cls"] == cls).to_numpy()
        out[f"all_{cls}"] = paired_family_bootstrap(base_rr[m], arm_rr[m], fams[m], draws=draws)
        md = m & disj
        out[f"disj_{cls}"] = paired_family_bootstrap(base_rr[md], arm_rr[md], fams[md], draws=draws)

    if "pc_true" in owners.columns:
        c3_m = (owners["cls"] == "C3").to_numpy()
        pc_t = owners["pc_true"].fill_null(True).to_numpy().astype(bool)
        gen_abs = c3_m & (~pc_t)
        masked_c3 = c3_m & pc_t
        out["c3_genuinely_absent"] = paired_family_bootstrap(
            base_rr[gen_abs], arm_rr[gen_abs], fams[gen_abs], draws=draws
        )
        out["c3_masked_present"] = paired_family_bootstrap(
            base_rr[masked_c3], arm_rr[masked_c3], fams[masked_c3], draws=draws
        )
    return out


def _load_extra_plugins(spec_path: Path | None) -> dict[str, list[EnginePlugin]]:
    out: dict[str, list[EnginePlugin]] = {"w1": [], "h1": [], "np500": [], "sg_right": [], "sg_perm": []}
    if spec_path is None:
        return out
    raw = json.loads(spec_path.read_text())
    for panel_key, items in raw.items():
        for item in items:
            out.setdefault(panel_key, []).append(
                EnginePlugin(
                    name=item["name"],
                    paths=tuple(Path(p) for p in item["paths"]),
                    column_map=dict(item["column_map"]),
                    higher_is_better=bool(item.get("higher_is_better", True)),
                    is_pure_physics=bool(item.get("is_pure_physics", True)),
                    dedupe_strategy=str(item.get("dedupe_strategy", "first")),
                )
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA / "tmp/v8_unify_20261129/v6_final")
    ap.add_argument("--extra-plugins", type=Path, default=None)
    ap.add_argument("--np500-top64-dir", type=Path, default=None)
    ap.add_argument("--ionize-bayes-dir", type=Path, default=None)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--c3-damping", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=0.05)
    ap.add_argument("--l2-gate", type=float, default=0.10)
    args = ap.parse_args()

    t0 = monotonic()
    workers = min(compile_cache.grant(), 4)
    extra = _load_extra_plugins(args.extra_plugins)
    ionize_map = None
    if args.ionize_bayes_dir is not None:
        ibd = Path(args.ionize_bayes_dir)
        ionize_map = {
            k: ibd / fn
            for k, fn in (
                ("w1", "w1_ionize_scores.parquet"),
                ("h1", "h1_k128_ionize_scores.parquet"),
                ("np500", "np500_k128_ionize_scores.parquet"),
            )
            if (ibd / fn).is_file()
        }
    if args.np500_top64_dir is not None or ionize_map:
        m_extra = build_plugin_manifest(np500_top64_dir=args.np500_top64_dir, ionize_bayes=ionize_map)
        for k, plist in m_extra.items():
            extra.setdefault(k, []).extend(plist)
    sf_weights = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)

    with usage.Scope() as scope:
        print("Loading panels...", flush=True)
        w1 = load_w1_held_panel(DATA, extra_plugins=extra["w1"])
        h1 = load_h1_panel(DATA, extra_plugins=extra["h1"])
        np500 = load_np500_panel(DATA, extra_plugins=extra["np500"])
        sg_right, sg_perm, sg_queries = load_swapguard_tables(
            DATA, extra_right_plugins=extra["sg_right"], extra_perm_plugins=extra["sg_perm"]
        )
        print(
            f"Loaded W1 ({w1.slots.height} rows, {w1.owners.height}q), H1 ({h1.slots.height} rows, {h1.owners.height}q), "
            f"NP500 ({np500.slots.height} rows, {np500.owners.height}q) in {monotonic()-t0:.1f}s",
            flush=True,
        )

        # 1. Exact literal baseline verification
        baselines = {}
        for name, panel in (("w1", w1), ("h1", h1), ("np500", np500)):
            b_scores = replay_v7fix_baseline(panel.slots, DATA / SLOT_WEIGHTS_REL)
            b_iss, panel.key_map = issue_top25_from_scores(panel.slots, b_scores, panel.key_map, workers=workers)
            rr_re, _, panel.key_map = eval_issued_rr(b_iss, panel.owners, panel.key_map, workers=workers)
            rr_arch, _, panel.key_map = eval_issued_rr(panel.base_issued, panel.owners, panel.key_map, workers=workers)
            max_diff = float(np.max(np.abs(rr_re - rr_arch)))
            if max_diff > 1e-12:
                raise AssertionError(f"{name}: exact v7-fix baseline parity failed (max_diff={max_diff})")
            baselines[name] = rr_re
            print(f"  [{name.upper()}] EXACT baseline parity OK: {rr_re.mean():.5f} (max_diff={max_diff:.2e})", flush=True)

        # 2. Exact W1 truth mask & 5-fold family split
        w1_truth_mask = _truth_mask(w1, workers)
        owner_folds = make_family_folds(w1.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        qid_to_fold = dict(zip(w1.owners["qid"].to_list(), owner_folds.tolist(), strict=True))
        row_folds = np.array([qid_to_fold.get(int(q), -1) for q in w1.slots["qid"].to_list()], dtype=np.int32)
        disj_qids = set(w1.owners.filter("is_disjoint")["qid"].to_list())
        is_disj_row = np.array([int(q) in disj_qids for q in w1.slots["qid"].to_list()], dtype=bool)
        is_listed_row = (~w1.slots["written"]).to_numpy()

        # Pure-physics extra plugin cols (excluding standard core overrides)
        core_known = {"e2e_score", "e2e_ll", "e2e_r_iso", "e2e_p_absent", "e2e_norag", "tc_rag", "tc_norag", "tc_bi",
                      "fwd40_ll", "fwd40_expl", "fwd40_unm_sum", "fwd40_unm_max", "fwd44_ll", "fwd44_expl",
                      "fwd45_ll", "fwd45_expl", "fwd40_tta_ll", "fwd45_tta_ll", "fwd_tta_ll", "w5_q", "w5_pmi", "w5_prior", "n_scans"}
        extra_phys_cols = tuple(
            dict.fromkeys(
                col for p in extra["w1"] if p.is_pure_physics for col in p.column_map.values() if col not in core_known
            )
        )
        extra_nonphys_cols = tuple(
            dict.fromkeys(
                col for p in extra["w1"] if not p.is_pure_physics for col in p.column_map.values() if col not in core_known
            )
        )

        # 3. 5-fold Family-OOF fitting for PurePhysics + Arm 1a/1b + Arm 2
        oof_scores_1a = np.full(w1.slots.height, np.nan, dtype=np.float64)
        oof_scores_1b = np.full(w1.slots.height, np.nan, dtype=np.float64)
        oof_scores_2 = np.full(w1.slots.height, np.nan, dtype=np.float64)
        fold_phys: list[PurePhysicsModel] = []
        fold_arm1: list[Arm1WithinFormulaModel] = []
        fold_arm2: list[Arm2CrossChannelInterleave] = []

        for f in range(5):
            tr_row = (row_folds != f) & (row_folds >= 0)
            va_row = row_folds == f
            tr_owners = w1.owners.filter(pl.Series(owner_folds != f))
            tr_slots = w1.slots.filter(pl.Series(tr_row))
            va_slots = w1.slots.filter(pl.Series(va_row))

            # Fit PurePhysics strictly on training fold's disjoint listed rows!
            pm_mask = tr_row & is_disj_row & is_listed_row
            pm = PurePhysicsModel.fit(
                w1.slots.filter(pl.Series(pm_mask)),
                w1_truth_mask[pm_mask],
                extra_plugin_cols=extra_phys_cols,
                group=("qid", "formula"),
            )
            fold_phys.append(pm)

            m1 = Arm1WithinFormulaModel.fit(
                tr_slots,
                w1_truth_mask[tr_row],
                tr_owners,
                physics_model=pm,
                slotfill_weights=sf_weights,
                extra_plugin_cols=extra_nonphys_cols,
                l2=args.l2,
                l2_gate=args.l2_gate,
                fit_hyp_upgrade=True,
            )
            fold_arm1.append(m1)

            _, va_1a, _, _ = m1.apply_to_slots(va_slots, sf_weights, upgrade_hypotheses=False, member_only_within_formula=True)
            va_mod, va_1b, va_m, va_diag = m1.apply_to_slots(va_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True)
            oof_scores_1a[va_row] = va_1a
            oof_scores_1b[va_row] = va_1b

            tr_mod, tr_1b, tr_m, _ = m1.apply_to_slots(tr_slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True)
            m2 = Arm2CrossChannelInterleave.fit(
                tr_mod,
                tr_1b,
                tr_m,
                w1_truth_mask[tr_row],
                tr_owners,
                c3_absence_damping=args.c3_damping,
            )
            fold_arm2.append(m2)
            va_2, _ = m2.score(va_mod, va_1b, va_m)
            oof_scores_2[va_row] = va_2

            print(
                f"  Fold {f}: phys={dict(zip(pm.engine_cols, [round(x,2) for x in pm.weights]))} | "
                f"s2_gap={m1.w_s2_gap_z:.2f} c2=[{m1.w_c2_lo:.2f},{m1.w_c2_hi:.2f}](a={m1.alpha_q:.2f}) "
                f"w_phys={m1.w_phys:.2f} w_w5={m1.w_w5:.2f} w_c2_med={va_diag['w_c2_p50']:.2f}",
                flush=True,
            )

        # Average PurePhysics across 5 folds & verify SwapGuard!
        avg_phys = PurePhysicsModel(
            engine_cols=fold_phys[0].engine_cols,
            weights=tuple(float(np.mean([m.weights[i] for m in fold_phys])) for i in range(len(fold_phys[0].weights))),
            alpha_bilat=fold_phys[0].alpha_bilat,
            w_neg_unm=fold_phys[0].w_neg_unm,
            pct_mix=fold_phys[0].pct_mix,
        )
        sg_res = evaluate_swapguard(sg_right, sg_perm, sg_queries, avg_phys.score(sg_right), avg_phys.score(sg_perm))
        print(
            f"\n[SWAPGUARD Pure-Physics] weights={dict(zip(avg_phys.engine_cols, [round(x, 4) for x in avg_phys.weights]))}\n"
            f"  right_mrr={sg_res['right_mrr']:.5f} | perm_mrr={sg_res['perm_mrr']:.5f} (<= {sg_res['perm_cap']}) | "
            f"median_rho={sg_res['median_rho']:.5f} (<= {sg_res['rho_cap']}) | PASSED={sg_res['passed']}",
            flush=True,
        )

        # Evaluate W1 OOF exact literal top-25 issuance!
        w1_results = {}
        for arm_name, sc in (
            ("arm1a_within_formula", oof_scores_1a),
            ("arm1b_joint_hyp", oof_scores_1b),
            ("arm2_cross_channel", oof_scores_2),
        ):
            iss, w1.key_map = issue_top25_from_scores(w1.slots, sc, w1.key_map, workers=workers)
            rr, _, w1.key_map = eval_issued_rr(iss, w1.owners, w1.key_map, workers=workers)
            w1_results[arm_name] = _w1_strata_report(w1.owners, baselines["w1"], rr, draws=args.draws)

        # Zero-shot evaluation on H1 (154q) and NP500-right (500q)!
        avg_arm1 = _average_arm1(fold_arm1, avg_phys)
        avg_arm2 = _average_arm2(fold_arm2)
        zs_results: dict[str, dict] = {}
        for pname, panel in (("h1", h1), ("np500", np500)):
            zs_results[pname] = {}
            fams = panel.owners["family"].to_numpy()
            _, sc_1a, _, _ = avg_arm1.apply_to_slots(panel.slots, sf_weights, upgrade_hypotheses=False, member_only_within_formula=True)
            mod_p, sc_1b, m_p, diag_p = avg_arm1.apply_to_slots(panel.slots, sf_weights, upgrade_hypotheses=True, member_only_within_formula=True)
            sc_2, q_pi = avg_arm2.score(mod_p, sc_1b, m_p)
            for arm_name, sc in (
                ("arm1a_within_formula", sc_1a),
                ("arm1b_joint_hyp", sc_1b),
                ("arm2_cross_channel", sc_2),
            ):
                iss, panel.key_map = issue_top25_from_scores(panel.slots, sc, panel.key_map, workers=workers)
                rr, _, panel.key_map = eval_issued_rr(iss, panel.owners, panel.key_map, workers=workers)
                zs_results[pname][arm_name] = paired_family_bootstrap(baselines[pname], rr, fams, draws=args.draws)
            zs_results[pname]["c2_gate_diag"] = diag_p
            zs_results[pname]["pi_summary"] = {
                "p10": float(q_pi["pi"].quantile(0.10)),
                "p50": float(q_pi["pi"].quantile(0.50)),
                "p90": float(q_pi["pi"].quantile(0.90)),
                "mean": float(q_pi["pi"].mean()),
            }
            print(f"  [{pname.upper()}] c2_gate={diag_p} | pi_med={zs_results[pname]['pi_summary']['p50']:.3f}", flush=True)

        print("\n================ RESULTS SUMMARY (EXACT LITERAL TOP-25 MRR@25) ================", flush=True)
        for arm_name in ("arm1a_within_formula", "arm1b_joint_hyp", "arm2_cross_channel"):
            print(f"\n--- {arm_name} ---", flush=True)
            w1r = w1_results[arm_name]
            for k in (
                "all_2736",
                "disjoint_1713",
                "disjoint_class_mix",
                "all_C1",
                "all_C2",
                "all_C3",
                "c3_genuinely_absent",
                "c3_masked_present",
                *[c for c in w1r if "chemistry" in c],
            ):
                if k in w1r:
                    r = w1r[k]
                    print(
                        f"  W1 {k:30s}: {r['base']:.5f} -> {r['arm']:.5f} (Δ={r['delta']:+.5f} [{r['ci95'][0]:+.5f},{r['ci95'][1]:+.5f}] R/H={r['rescues']}/{r['harms']} HL={r['head_lost']})",
                        flush=True,
                    )
            for pname in ("h1", "np500"):
                r = zs_results[pname][arm_name]
                print(
                    f"  {pname.upper():5s} ZERO-SHOT{'':18s}: {r['base']:.5f} -> {r['arm']:.5f} (Δ={r['delta']:+.5f} [{r['ci95'][0]:+.5f},{r['ci95'][1]:+.5f}] R/H={r['rescues']}/{r['harms']} HL={r['head_lost']})",
                    flush=True,
                )

        report = {
            "wall_s": monotonic() - t0,
            "usage": scope.report(),
            "baselines": {k: float(v.mean()) for k, v in baselines.items()},
            "swapguard_pure_physics": {**sg_res, "model": avg_phys.to_dict()},
            "arm1_avg_model": avg_arm1.to_dict(),
            "arm2_avg_model": avg_arm2.to_dict(),
            "w1_oof": w1_results,
            "zero_shot": zs_results,
        }
        save_artifact(args.out / "report.json", report)
        save_artifact(
            args.out / "model_bundle.json",
            {
                "version": "v8-unify-v1",
                "pure_physics": avg_phys.to_dict(),
                "arm1_within_formula": avg_arm1.to_dict(),
                "arm2_cross_channel": avg_arm2.to_dict(),
                "slot_fill_weights": str(SLOT_WEIGHTS_REL),
            },
        )
        print(f"\nSaved full report & model bundle to {args.out} ({monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
