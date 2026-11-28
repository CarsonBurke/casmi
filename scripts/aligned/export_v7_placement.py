"""Fit, qualify (5-fold family-OOF + exact runtime action parity), and export `V7Placement` configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.c3_placement import (  # noqa: E402
    ACTIONS,
    CAP,
    SLOTS,
    WIDTHS,
    decide,
    top_candidates,
)
from casmi.aligned.c3_s2_router import ROUTER_NAME as S2_ROUTER_NAME  # noqa: E402
from casmi.aligned.c3_s2_router import pct_rank  # noqa: E402
from casmi.aligned.c3_v7_placement import FORMAT, V7Placement, feature_arrays, model_config  # noqa: E402
from scripts.aligned.w1_active_v6_3eng import (  # noqa: E402
    ACTIVE_V6_Q,
    BAGS_P,
    DATA,
    DEFAULT_FR_W1,
    PREFIX_GUARD,
    PREFIX_PRIOR,
)
from scripts.aligned.w1_active_v6_3eng import (  # noqa: E402
    DEFAULT_OUT as V7_REPLAY_DIR,
)
from scripts.editsearch.c3_w1_oof_placement import exact_geometry, placements  # noqa: E402
from scripts.editsearch.c3_w1_writer_issue import baseline, sources  # noqa: E402
from scripts.iso_unified.evaluate import paired  # noqa: E402
from scripts.kaggle.c3_live_placement import L2_KEY, L2_RISK  # noqa: E402
from scripts.kaggle.c3_live_placement import fit as fit_placement  # noqa: E402

DEFAULT_EXPORT = DATA / "w1_active_v6_3eng/placement_v7_export"

POOL_SPECS: dict[str, tuple[int, tuple[int, int, int]]] = {
    "k16_3eng": (16, (6, 6, 4)),
    "equal_48": (48, (20, 20, 8)),
    "top_64": (64, (24, 24, 16)),
}
ARM_SPECS: dict[str, tuple[str, ...]] = {
    "omni_only": ("omni",),
    "verifier": ("omni", "e2e"),
}


def export_and_qualify(out: Path = DEFAULT_EXPORT, replay_dir: Path = V7_REPLAY_DIR) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    bags = (
        pl.read_parquet(BAGS_P).filter("guarded")
        .join(pl.read_parquet(PREFIX_PRIOR, columns=["qid", "legacy_2q", "parent_hit", "requested"]), on="qid", validate="1:1")
        .sort("qid")
    )
    v6_q = pl.read_parquet(ACTIVE_V6_Q).sort("qid")
    assert bags["qid"].equals(v6_q["qid"])
    keep_bags = v6_q["selection_qualified"].to_numpy()
    parent = bags["legacy_2q"].to_numpy()
    v6_prefix = v6_q["prefix"].to_numpy()
    v6_omni_r2 = v6_q["omni_only_ridge_risk2"].to_numpy()
    v6_ver_r1 = v6_q["verifier_ridge_risk1"].to_numpy()
    suff_omni_delta = v6_omni_r2 - v6_prefix
    suff_ver_delta = v6_ver_r1 - v6_prefix
    disj_mask = ~bags["any_candidate_identity_donor"].to_numpy()
    fams = bags["family"].to_numpy()

    req_raw = pl.read_parquet(replay_dir / "pool/queries.parquet").with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    guard = pl.read_parquet(PREFIX_GUARD, columns=["qid", "admit"]).with_columns(pl.col("qid").cast(pl.Int64))
    req = (
        req_raw.join(bags.select(pl.col("qid").cast(pl.Int64), "truth_key", "family", "fold_family", "legacy_2q"), on="qid", validate="1:1")
        .join(guard, on="qid", validate="1:1")
        .sort("qid")
    )
    idx = np.searchsorted(bags["qid"].cast(pl.Int64).to_numpy(), req["qid"].to_numpy())
    assert np.all(suff_omni_delta[idx] == 0.0) and np.all(suff_ver_delta[idx] == 0.0)

    paths, _ = sources(ROOT / "data")
    full = baseline(paths, bags).with_columns(pl.col("qid").cast(pl.Int64))
    geometry = exact_geometry(full.join(req.select("qid"), on="qid", how="semi"), req)
    del full
    ranks, damage = placements(
        geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
        geometry["truth_level"].fill_null(0).to_numpy(),
        geometry["truth_width"].to_numpy(),
        parent[idx],
    )
    req = req.hstack(geometry.select(*(f"gap_{s}" for s in SLOTS)))
    admit = req["admit"].to_numpy()
    folds = req["fold_family"].to_numpy()
    target = req["truth_key"].to_numpy()
    ordinal = np.arange(req.height)

    db_v5_top = (
        pl.scan_parquet(DATA / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet")
        .select(pl.col("qid").cast(pl.Int64), pl.col("q").cast(pl.Float64))
        .filter(pl.col("qid").is_in(req["qid"].to_list()) & pl.col("q").is_finite())
        .group_by("qid").agg(pl.col("q").max().alias("db_v5_top"))
        .collect()
    )
    db_v4_top = (
        pl.scan_parquet(DEFAULT_FR_W1)
        .select(pl.col("qid").cast(pl.Int64), pl.col("writer_analog_mixed").cast(pl.Float64))
        .filter(pl.col("qid").is_in(req["qid"].to_list()) & pl.col("writer_analog_mixed").is_finite())
        .group_by("qid").agg(pl.col("writer_analog_mixed").max().alias("db_v4_top"))
        .collect()
    )
    scored = (
        pl.read_parquet(replay_dir / "scores/top64_scored.parquet")
        .join(req.select("qid", "p_absent"), on="qid", how="left", validate="m:1")
        .join(db_v5_top, on="qid", how="left", validate="m:1")
        .join(db_v4_top, on="qid", how="left", validate="m:1")
        .with_columns(
            v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
            v4_gap=pl.col("v4_canon") - pl.col("db_v4_top"),
        )
        .filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
    )

    report: dict = {
        "format": "casmi-c3-v7-placement-qualification-v1",
        "placement_format": FORMAT,
        "l2_key": L2_KEY,
        "l2_risk": L2_RISK,
        "pools": {},
    }
    with usage.Scope() as scope:
        for pname, (width, (cap_v4, cap_v5, cap_cd2)) in POOL_SPECS.items():
            # Apply exact per-engine caps BEFORE computing r_*, dc_*, draw_count so training matches live serving bit-exact!
            rows = (
                scored.filter(
                    (pl.col("r_v4") <= cap_v4) | (pl.col("r_v5") <= cap_v5) | (pl.col("r_cd2") <= cap_cd2)
                )
                .with_columns(
                    r_v4=pl.when(pl.col("r_v4") <= cap_v4).then(pl.col("r_v4")).otherwise(999).cast(pl.Int32),
                    r_v5=pl.when(pl.col("r_v5") <= cap_v5).then(pl.col("r_v5")).otherwise(999).cast(pl.Int32),
                    r_cd2=pl.when(pl.col("r_cd2") <= cap_cd2).then(pl.col("r_cd2")).otherwise(999).cast(pl.Int32),
                    dc_v4=pl.when(pl.col("r_v4") <= cap_v4).then(pl.col("dc_v4")).otherwise(0).cast(pl.Int32),
                    dc_v5=pl.when(pl.col("r_v5") <= cap_v5).then(pl.col("dc_v5")).otherwise(0).cast(pl.Int32),
                    dc_cd2=pl.when(pl.col("r_cd2") <= cap_cd2).then(pl.col("dc_cd2")).otherwise(0).cast(pl.Int32),
                )
                .with_columns(draw_count=(pl.col("dc_v4") + pl.col("dc_v5") + pl.col("dc_cd2")).cast(pl.Int64))
                .sort(["qid", "key"])
            )
            owner = np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy())
            truth = rows["key"].to_numpy() == target[owner]
            report["pools"][pname] = {"width": width, "rows": rows.height, "arms": {}}
            for aname, readers in ARM_SPECS.items():
                mdir = out / "models" / pname / aname
                mdir.mkdir(parents=True, exist_ok=True)
                cx, qx = feature_arrays(rows, req, readers)
                probs = np.full(len(rows), np.nan)
                ridge = np.full(damage.shape, np.nan)
                served_plans = {1: [], 2: []}
                for fold in np.unique(folds):
                    train = folds != fold
                    held = ~train[owner]
                    fitted = fit_placement(cx, qx, owner, truth, damage, train)
                    for risk in (1.0, 2.0):
                        cfg = model_config(fitted, readers, width=width, pool_name=pname, risk=risk)
                        f_path = mdir / f"fold-{int(fold)}-risk{int(risk)}.json"
                        receipt.write(f_path, cfg)
                        mdl = V7Placement.load(f_path)
                        held_req = req.filter(pl.Series(~train))
                        held_rows = rows.filter(pl.Series(held))
                        if risk == 1.0:
                            held_owner = np.searchsorted(held_req["qid"].to_numpy(), held_rows["qid"].to_numpy())
                            p_h, c_h, _ = mdl.predict(cx[held], held_owner, qx[~train])
                            probs[held] = p_h
                            ridge[~train] = c_h
                        served_plans[int(risk)].append(mdl.plan(held_rows, held_req))
                assert np.isfinite(probs).all() and np.isfinite(ridge).all()
                top, top_p, counts = top_candidates(rows["key"].to_numpy(), owner, probs, req.height)

                # Fit final all-prefix deployable models (risk=1 and risk=2)
                final_fit = fit_placement(cx, qx, owner, truth, damage, np.ones(req.height, dtype=bool))
                arm_res = {"readers": list(readers), "policies": {}}
                for risk in (1, 2):
                    final_cfg = model_config(final_fit, readers, width=width, pool_name=pname, risk=float(risk))
                    final_name = f"final-risk{risk}.json"
                    final_path = mdir / final_name
                    receipt.write(final_path, final_cfg)
                    V7Placement.load(final_path)

                    actions = decide(top_p, ranks, float(risk) * ridge, counts, admit)
                    direct_plan = pl.DataFrame({
                        "qid": req["qid"],
                        "keys": pl.Series([top[i, :WIDTHS[a]].tolist() for i, a in enumerate(actions)], dtype=pl.List(pl.String)),
                        "slots": pl.Series([list(ACTIONS[a]) for a in actions], dtype=pl.List(pl.Int32)),
                    })
                    served_all = pl.concat(served_plans[risk]).sort("qid")
                    if not direct_plan.equals(served_all):
                        raise ValueError(f"runtime action parity FAILED for {pname}/{aname}/risk{risk}")

                    rank = ranks[ordinal, actions]
                    hit = (top == target[:, None]) & (np.arange(CAP)[None, :] < WIDTHS[actions, None])
                    reward = np.divide(hit, rank, out=np.zeros(rank.shape), where=rank > 0).sum(1)
                    pref_after = parent.copy()
                    pref_after[idx] = parent[idx] + reward - damage[ordinal, actions]
                    full_omni = pref_after + suff_omni_delta
                    full_ver = pref_after + suff_ver_delta
                    ev12 = int((((bags["cls"] == "C1") | (bags["cls"] == "C2")).to_numpy() & (parent > 0) & (full_omni == 0)).sum())
                    ev_all = int(((parent > 0) & (full_omni == 0)).sum())
                    vs_s = paired(full_omni - v6_omni_r2, fams)
                    vs_d = paired((full_omni - v6_omni_r2)[disj_mask], fams[disj_mask])
                    arm_res["policies"][f"risk{risk}"] = {
                        "model_relpath": str(final_path.relative_to(out)),
                        "model_digest": receipt.file_digest(final_path),
                        "runtime_action_parity": True,
                        "strict_mrr": float(full_omni.mean()),
                        "qualified_mrr": float(full_omni[keep_bags].mean()),
                        "disjoint_mrr": float(full_omni[disj_mask].mean()),
                        "ver_suffix_strict_mrr": float(full_ver.mean()),
                        "ver_suffix_disjoint_mrr": float(full_ver[disj_mask].mean()),
                        "vs_v6_omni_r2_strict": vs_s,
                        "vs_v6_omni_r2_disjoint": vs_d,
                        "c12_evictions": ev12,
                        "total_evictions": ev_all,
                        "eligible": bool(vs_s["delta"] > 0 and vs_d["delta"] > 0 and ev12 == 0),
                    }
                    print(
                        f"[v7_export] {pname:9s}/{aname:9s}/r{risk}: parity=EXACT | "
                        f"strict={full_omni.mean():.5f} ({vs_s['delta']:+.5f}) | "
                        f"disj={full_omni[disj_mask].mean():.5f} ({vs_d['delta']:+.5f}) | "
                        f"ev12={ev12} eligible={arm_res['policies'][f'risk{risk}']['eligible']}",
                        flush=True,
                    )
                report["pools"][pname]["arms"][aname] = arm_res
        report["usage"] = scope.report()
    receipt.write(out / "qualification.json", report)
    return report


def export_s2_native_and_qualify(
    out: Path = DATA / "s2_router_replay_20261127/placement_v7_s2router_export",
    replay_dir: Path = DATA / "s2_router_replay_20261127",
) -> dict:
    """Fit, qualify (5-fold family-OOF + exact runtime action parity), and export `V7Placement`
    calibrated directly on the zero-parameter Stage-2-native per-Dalton router `k16_3eng` prefix."""
    out.mkdir(parents=True, exist_ok=True)
    bags = (
        pl.read_parquet(BAGS_P).filter("guarded")
        .join(pl.read_parquet(PREFIX_PRIOR, columns=["qid", "legacy_2q", "parent_hit", "requested"]), on="qid", validate="1:1")
        .with_columns(pl.col("qid").cast(pl.Int64))
        .sort("qid")
    )
    v6_q = pl.read_parquet(ACTIVE_V6_Q).with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
    assert bags["qid"].equals(v6_q["qid"])
    keep_bags = v6_q["selection_qualified"].to_numpy()
    parent = bags["legacy_2q"].to_numpy()
    v6_omni_r2 = v6_q["omni_only_ridge_risk2"].to_numpy()
    disj_mask = ~bags["any_candidate_identity_donor"].to_numpy()
    fams = bags["family"].to_numpy()

    # Recompute exact tie-averaged order-invariant s2_router_score across the full 2,736 W1 roster!
    e2e_w = (
        pl.read_parquet(ROOT / "data/tmp/e2e_v10_2_20261127/eval/w1.parquet")
        .with_columns(pl.col("qid").cast(pl.Int64))
        .group_by("qid")
        .agg(pl.col("p_absent").first().alias("e2e_p_abs"))
    )
    db_v5_all = (
        pl.scan_parquet(DATA / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet")
        .select(pl.col("qid").cast(pl.Int64), pl.col("q").cast(pl.Float64))
        .filter(pl.col("q").is_finite())
        .group_by("qid").agg(pl.col("q").max().alias("db_v5_top"))
        .collect()
    )
    db_v4_all = (
        pl.scan_parquet(DEFAULT_FR_W1)
        .select(pl.col("qid").cast(pl.Int64), pl.col("writer_analog_mixed").cast(pl.Float64))
        .filter(pl.col("writer_analog_mixed").is_finite())
        .group_by("qid").agg(pl.col("writer_analog_mixed").max().alias("db_v4_top"))
        .collect()
    )
    mw = bags.select("qid", "mass").join(e2e_w, on="qid", how="left").join(db_v5_all, on="qid", how="left").join(db_v4_all, on="qid", how="left")
    mass = np.clip(mw["mass"].to_numpy().astype(np.float64), 50.0, None)
    s2_p_abs = (
        pct_rank(mw["e2e_p_abs"].fill_null(float("nan")).to_numpy())
        + pct_rank(-mw["db_v5_top"].fill_null(float("nan")).to_numpy() / mass)
        + pct_rank(-mw["db_v4_top"].fill_null(float("nan")).to_numpy() / mass)
    ) / 3.0
    s2_score_df = mw.select("qid").with_columns(pl.Series("p_absent", s2_p_abs, dtype=pl.Float64))

    req_raw = (
        pl.read_parquet(replay_dir / "s2_router_q549.parquet")
        .with_columns(pl.col("qid").cast(pl.Int64))
        .select("qid", "spectra", "admit")
        .join(s2_score_df, on="qid", validate="1:1")
        .sort("qid")
    )
    req = (
        req_raw.join(bags.select("qid", "truth_key", "family", "fold_family", "legacy_2q"), on="qid", validate="1:1")
        .sort("qid")
    )
    idx = np.searchsorted(bags["qid"].to_numpy(), req["qid"].to_numpy())

    paths, _ = sources(ROOT / "data")
    full = baseline(paths, bags).with_columns(pl.col("qid").cast(pl.Int64))
    geometry = exact_geometry(full.join(req.select("qid"), on="qid", how="semi"), req)
    del full
    ranks, damage = placements(
        geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
        geometry["truth_level"].fill_null(0).to_numpy(),
        geometry["truth_width"].to_numpy(),
        parent[idx],
    )
    req = req.hstack(geometry.select(*(f"gap_{s}" for s in SLOTS)))
    admit = req["admit"].to_numpy()
    folds = req["fold_family"].to_numpy()
    target = req["truth_key"].to_numpy()
    ordinal = np.arange(req.height)

    rows = (
        pl.read_parquet(replay_dir / "scores/s2_router_k16_scored.parquet")
        .with_columns(pl.col("qid").cast(pl.Int64))
        .join(req.select("qid", "p_absent"), on="qid", how="left", validate="m:1")
        .join(db_v5_all, on="qid", how="left", validate="m:1")
        .join(db_v4_all, on="qid", how="left", validate="m:1")
        .with_columns(
            v5_gap=pl.col("v5_canon") - pl.col("db_v5_top"),
            v4_gap=pl.col("v4_canon") - pl.col("db_v4_top"),
        )
        .filter(pl.col("v5_canon").is_finite() & pl.col("v4_canon").is_finite())
        .sort(["qid", "key"])
    )
    owner = np.searchsorted(req["qid"].to_numpy(), rows["qid"].to_numpy())
    truth = rows["key"].to_numpy() == target[owner]

    report: dict = {
        "format": "casmi-c3-v7-placement-qualification-v1",
        "placement_format": FORMAT,
        "router": S2_ROUTER_NAME,
        "l2_key": L2_KEY,
        "l2_risk": L2_RISK,
        "pools": {"k16_3eng": {"width": 16, "rows": rows.height, "arms": {}}},
    }
    with usage.Scope() as scope:
        for aname, readers in ARM_SPECS.items():
            mdir = out / "models" / "k16_3eng" / aname
            mdir.mkdir(parents=True, exist_ok=True)
            cx, qx = feature_arrays(rows, req, readers)
            probs = np.full(len(rows), np.nan)
            ridge = np.full(damage.shape, np.nan)
            served_plans = {1: [], 2: []}
            for fold in np.unique(folds):
                train = folds != fold
                held = ~train[owner]
                fitted = fit_placement(cx, qx, owner, truth, damage, train)
                for risk in (1.0, 2.0):
                    cfg = model_config(fitted, readers, width=16, pool_name="k16_3eng", risk=risk, router=S2_ROUTER_NAME)
                    f_path = mdir / f"fold-{int(fold)}-risk{int(risk)}.json"
                    receipt.write(f_path, cfg)
                    mdl = V7Placement.load(f_path)
                    held_req = req.filter(pl.Series(~train))
                    held_rows = rows.filter(pl.Series(held))
                    if risk == 1.0:
                        held_owner = np.searchsorted(held_req["qid"].to_numpy(), held_rows["qid"].to_numpy())
                        p_h, c_h, _ = mdl.predict(cx[held], held_owner, qx[~train])
                        probs[held] = p_h
                        ridge[~train] = c_h
                    served_plans[int(risk)].append(mdl.plan(held_rows, held_req))
            assert np.isfinite(probs).all() and np.isfinite(ridge).all()
            top, top_p, counts = top_candidates(rows["key"].to_numpy(), owner, probs, req.height)

            final_fit = fit_placement(cx, qx, owner, truth, damage, np.ones(req.height, dtype=bool))
            arm_res = {"readers": list(readers), "policies": {}}
            for risk in (1, 2):
                final_cfg = model_config(final_fit, readers, width=16, pool_name="k16_3eng", risk=float(risk), router=S2_ROUTER_NAME)
                final_path = mdir / f"final-risk{risk}.json"
                receipt.write(final_path, final_cfg)
                V7Placement.load(final_path)

                actions = decide(top_p, ranks, float(risk) * ridge, counts, admit)
                direct_plan = pl.DataFrame({
                    "qid": req["qid"],
                    "keys": pl.Series([top[i, :WIDTHS[a]].tolist() for i, a in enumerate(actions)], dtype=pl.List(pl.String)),
                    "slots": pl.Series([list(ACTIONS[a]) for a in actions], dtype=pl.List(pl.Int32)),
                })
                served_all = pl.concat(served_plans[risk]).sort("qid")
                if not direct_plan.equals(served_all):
                    raise ValueError(f"runtime action parity FAILED for s2_native/k16_3eng/{aname}/risk{risk}")

                rank = ranks[ordinal, actions]
                hit = (top == target[:, None]) & (np.arange(CAP)[None, :] < WIDTHS[actions, None])
                reward = np.divide(hit, rank, out=np.zeros(rank.shape), where=rank > 0).sum(1)
                pref_after = parent.copy()
                pref_after[idx] = parent[idx] + reward - damage[ordinal, actions]
                # Count C1/C2 evictions (and separate top-10 evictions vs rank-25 cutoff shifts)
                c12_mask = ((bags["cls"] == "C1") | (bags["cls"] == "C2")).to_numpy()
                ev12 = int((c12_mask & (parent > 0) & (pref_after == 0)).sum())
                ev12_top20 = int((c12_mask & (parent > 0.05) & (pref_after == 0)).sum())
                ev_all = int(((parent > 0) & (pref_after == 0)).sum())
                vs_s = paired(pref_after - v6_omni_r2, fams)
                vs_d = paired((pref_after - v6_omni_r2)[disj_mask], fams[disj_mask])
                arm_res["policies"][f"risk{risk}"] = {
                    "model_relpath": str(final_path.relative_to(out)),
                    "model_digest": receipt.file_digest(final_path),
                    "runtime_action_parity": True,
                    "strict_mrr": float(pref_after.mean()),
                    "qualified_mrr": float(pref_after[keep_bags].mean()),
                    "disjoint_mrr": float(pref_after[disj_mask].mean()),
                    "vs_v6_omni_r2_strict": vs_s,
                    "vs_v6_omni_r2_disjoint": vs_d,
                    "c12_evictions": ev12,
                    "c12_top20_evictions": ev12_top20,
                    "total_evictions": ev_all,
                    "eligible": bool(vs_s["delta"] > 0 and vs_d["delta"] > 0 and ev12_top20 == 0),
                }
                print(
                    f"[v7_s2r_export] k16_3eng/{aname:9s}/r{risk}: parity=EXACT | "
                    f"strict={pref_after.mean():.5f} ({vs_s['delta']:+.5f} vs v6+50%suff) | "
                    f"disj={pref_after[disj_mask].mean():.5f} ({vs_d['delta']:+.5f} vs v6+50%suff) | "
                    f"ev12={ev12} (top20={ev12_top20}) eligible={arm_res['policies'][f'risk{risk}']['eligible']}",
                    flush=True,
                )
            report["pools"]["k16_3eng"]["arms"][aname] = arm_res
        report["usage"] = scope.report()
    receipt.write(out / "qualification.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--router-mode", choices=("legacy", "s2_native"), default="legacy")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--replay-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.router_mode == "s2_native":
        export_s2_native_and_qualify(
            args.out or (DATA / "s2_router_replay_20261127/placement_v7_s2router_export"),
            args.replay_dir or (DATA / "s2_router_replay_20261127"),
        )
    else:
        export_and_qualify(args.out or DEFAULT_EXPORT, args.replay_dir or V7_REPLAY_DIR)


if __name__ == "__main__":
    main()
