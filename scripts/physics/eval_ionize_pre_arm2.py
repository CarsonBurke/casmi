"""Pre-Arm2 Live Integration Test of IonizeBayes (`v1`, `v3-coupled`, `hybrid_v1bpi_v3pres`, `ens_v1v3`)
inside `v11-Unify` (`configs/v11_unify_bundle.json`) and `v12-Unify` (`configs/v12_unify_bundle.json`).

Root-cause fix vs post-Arm2 test:
  `Arm2` rank-interleaving produces median top1-top2 gaps of `1.31–1.68`, masking small continuous
  Bayes factors. Here we inject SwapGuard-clean IonizeBayes channels at the exact continuous scales
  where `v11`/`v12` actually resolve tight candidates:
    (A) Inside `Arm1WithinFormulaModel` (`extra_plugin_cols` + `ionize_margin_gate`, on BOTH `cf` and
        `v12`'s `wf_anchor_model`), BEFORE `Arm2`;
    (B) Inside `PurePhysicsModel` (`p_phys` consensus, feeding `Arm1`, `edit`/`written` C3 hypotheses,
        `Arm2` `pm_hm_gap`, and directly gated on `SwapGuard`).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, ZERO raw BPI, 5-fold family-grouped
W1 OOF weight selection, 5,000-draw paired family-cluster bootstraps, exact `issue_top25_from_scores`.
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
import torch  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.ionize.evaluate import load_checkpoint  # noqa: E402
from casmi.ionize.features import WL_DIM, PackedGraphs, extract_physchem_and_wl  # noqa: E402
from casmi.ionize.train import predict_molecules_batched  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    score_bundle,
)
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
    paired_family_bootstrap,
)
from scripts.physics.audit_ionize_v11_v12 import (  # noqa: E402
    V1_CKPT,
    V3_CKPT,
    _build_obs_from_parquet,
    _compute_margin_z_and_z_ion,
    _eval_swapguard_vec,
    _predict_unique_smiles_both,
    _score_df_channels,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    DATA,
    SEV2_5M_V28_NAMES,
    _attach_fh_and_specuni,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _v11_plugins,
)


def _with_arm1_ionize(
    bundle: UnifiedBundle,
    ion_col: str,
    weight: float,
    margin_gate: float,
) -> UnifiedBundle:
    """Return a copy of `bundle` with `ion_col` attached to `Arm1` (and `wf_anchor_model` if present)."""
    a1 = bundle.arm1_within_formula
    new_cols = tuple(a1.extra_plugin_cols) + (ion_col,)
    new_wts = tuple(a1.extra_plugin_weights) + (float(weight),)
    wf_anc = copy.deepcopy(a1.wf_anchor_model) if a1.wf_anchor_model is not None else None
    if wf_anc is not None:
        wf_anc["extra_plugin_cols"] = list(wf_anc.get("extra_plugin_cols", ())) + [ion_col]
        wf_anc["extra_plugin_weights"] = list(wf_anc.get("extra_plugin_weights", ())) + [float(weight)]
        wf_anc["ionize_margin_gate"] = float(margin_gate)
    a1_new = dataclasses.replace(
        a1,
        extra_plugin_cols=new_cols,
        extra_plugin_weights=new_wts,
        ionize_margin_gate=float(margin_gate),
        wf_anchor_model=wf_anc,
    )
    return dataclasses.replace(bundle, arm1_within_formula=a1_new)


def _with_phys_ionize(
    bundle: UnifiedBundle,
    ion_col: str,
    phys_share: float,
) -> UnifiedBundle:
    """Return a copy of `bundle` adding `ion_col` directly into `PurePhysicsModel` (`p_phys` & `p_phys_q`)."""
    def _add_pm(pm):
        cols = tuple(pm.engine_cols) + (ion_col,)
        old_w = tuple(float(w) * (1.0 - phys_share) for w in pm.weights)
        wts = old_w + (float(phys_share),)
        return dataclasses.replace(pm, engine_cols=cols, weights=wts)

    a1 = bundle.arm1_within_formula
    wf_anc = copy.deepcopy(a1.wf_anchor_model) if a1.wf_anchor_model is not None else None
    if wf_anc is not None:
        pm_d = wf_anc["physics_model"]
        pm_d["engine_cols"] = list(pm_d["engine_cols"]) + [ion_col]
        pm_d["weights"] = [float(w) * (1.0 - phys_share) for w in pm_d["weights"]] + [float(phys_share)]
    a1_new = dataclasses.replace(a1, physics_model=_add_pm(a1.physics_model), wf_anchor_model=wf_anc)
    return dataclasses.replace(bundle, arm1_within_formula=a1_new, pure_physics=_add_pm(bundle.pure_physics))


def _score_and_rr(
    slots: pl.DataFrame,
    owners: pl.DataFrame,
    bundle: UnifiedBundle,
    sf_weights: slotfill.Weights,
    key_map: dict[str, str],
    workers: int,
) -> tuple[np.ndarray, dict[str, str]]:
    sl = slots.drop("e2e_p_absent") if "e2e_p_absent" in slots.columns else slots
    sc, _ = score_bundle(sl, bundle, sf_weights, arm="arm2")
    iss, key_map = issue_top25_from_scores(slots, sc, key_map, workers=workers)
    rr, _, key_map = eval_issued_rr(iss, owners, key_map, workers=workers)
    return rr, key_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--work-dir", type=Path, default=DATA / "tmp/physics_trackd_20261203")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v11_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v11_unify_bundle.json"))
    v12_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v12_unify_bundle.json"))
    v28_dir = args.cache_dir / "su1m_v28"

    with Scope() as scope:
        print("[1/5] Loading full v11/v12 panels (W1, H1, NP500, SwapGuard)...", flush=True)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1.slots, _ = apply_plugins(w1.slots, _v11_plugins(args.cache_dir, "w1"))
        w1.slots = _attach_fh_and_specuni(w1.slots, args.cache_dir / "fh_w1.parquet", _load_specuni_panel_df(args.cache_dir, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))

        h1 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        h1.slots = _attach_fh_and_specuni(h1.slots, args.cache_dir / "fh_h1.parquet", _load_specuni_panel_df(args.cache_dir, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))

        np5 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))
        np5.slots = _attach_fh_and_specuni(np5.slots, args.cache_dir / "fh_np500.parquet", _load_specuni_panel_df(args.cache_dir, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir))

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
        t_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        t_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r = sg_r.join(t_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(t_p, on=["qid", "ik14"], how="left", maintain_order="left")

        # Load query obs & strata
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        w1_qdf = w1_qdf.filter(pl.col("qid").is_in(w1.owners["qid"].to_list()))
        w1_obs, w1_meta = _build_obs_from_parquet(w1_qdf, DATA / "corpus/spectra.parquet", None, is_corpus=True)
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/omni_np_20261124/eval/h1/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        h1_obs, h1_meta = _build_obs_from_parquet(h1_qdf, DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra.parquet", DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        np_obs, np_meta = _build_obs_from_parquet(np_qdf, DATA / "bench/np-series/input-v1/input/spectra.parquet", DATA / "bench/np-series/input-v1/input/spectra_store")
        sg_p_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        sg_p_obs, _ = _build_obs_from_parquet(sg_p_qdf, DATA / "bench/np-series/input-v1/input/spectra.parquet", DATA / "bench/np-series/input-v1/input/spectra_store")

        print("[2/5] Computing & caching IonizeBayes (v1 & v3-coupled) on Top-48 active slates...", flush=True)
        cache_files = {
            "w1": args.work_dir / "ionize_cache_w1.parquet",
            "h1": args.work_dir / "ionize_cache_h1.parquet",
            "np500": args.work_dir / "ionize_cache_np500.parquet",
            "sg_r": args.work_dir / "ionize_cache_sg_r.parquet",
            "sg_p": args.work_dir / "ionize_cache_sg_p.parquet",
        }
        if not all(p.is_file() for p in cache_files.values()):
            # Select Top-48 candidates per query by baseline v12_score + s2 (covers 100% of Top-25 + swap headroom!)
            sub_dfs = {}
            for pname, panel in (("w1", w1), ("h1", h1), ("np500", np5)):
                sl = panel.slots
                sc12, _ = score_bundle(sl.drop("e2e_p_absent") if "e2e_p_absent" in sl.columns else sl, v12_bundle, sf_weights, arm="arm2")
                tmp = sl.select("qid", "ik14", "smiles", "formula", "s2").with_columns(
                    pl.Series("__sc12", sc12),
                    pl.Series("__ri", np.arange(sl.height, dtype=np.int64)),
                )
                r12 = tmp.select("qid", "__ri", "__sc12").sort(["qid", "__sc12"], descending=[False, True], nulls_last=True).with_columns(r=pl.int_range(1, pl.len() + 1).over("qid")).filter(pl.col("r") <= 48).select("__ri")
                rs2 = tmp.select("qid", "__ri", "s2").sort(["qid", "s2"], descending=[False, True], nulls_last=True).with_columns(r=pl.int_range(1, pl.len() + 1).over("qid")).filter(pl.col("r") <= 32).select("__ri")
                keep_ri = pl.concat([r12, rs2]).unique()
                sub_dfs[pname] = tmp.join(keep_ri, on="__ri", how="inner").select("qid", "ik14", "smiles", "formula").unique(["qid", "ik14"])

            uniq_smis = sorted({s for d in sub_dfs.values() for s in d["smiles"].to_list() if s})
            smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
            device = torch.device("cpu")
            torch.set_num_threads(max(1, args.workers))
            m_v1, ckpt_v1 = load_checkpoint(check_unsealed(V1_CKPT), device)
            m_v3, ckpt_v3 = load_checkpoint(check_unsealed(V3_CKPT), device)
            models = {"v1": (m_v1, ckpt_v1), "v3": (m_v3, ckpt_v3)}
            params_by_m, _ = _predict_unique_smiles_both(uniq_smis, models, device)

            for pname, obs_map in (("w1", w1_obs), ("h1", h1_obs), ("np500", np_obs)):
                d = sub_dfs[pname]
                uidx = np.array([smi_to_u.get(s, -1) if s else -1 for s in d["smiles"].to_list()], dtype=np.int64)
                s1 = _score_df_channels(d, obs_map, uidx, params_by_m["v1"], ckpt_v1, group_by_formula=True)
                s3 = _score_df_channels(d, obs_map, uidx, params_by_m["v3"], ckpt_v3, group_by_formula=True)
                out_df = d.select("qid", "ik14").with_columns(
                    pl.Series("ionize_v1_bpi", s1["ll_bpi_only"], dtype=pl.Float32),
                    pl.Series("ionize_v1_bpi_prec", s1["ll_bpi_prec"], dtype=pl.Float32),
                    pl.Series("ionize_v1_pres_minor", s1["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v1_bpi_pres", s1["ll_bpi_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v3_bpi", s3["ll_bpi_only"], dtype=pl.Float32),
                    pl.Series("ionize_v3_pres_minor", s3["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v3_bpi_pres", s3["ll_bpi_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_hyb_v1bpi_v3pres", s1["ll_bpi_only"] + 0.5 * s3["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_ens_v1v3", 0.5 * (s1["ll_bpi_pres_minor"] + s3["ll_bpi_pres_minor"]), dtype=pl.Float32),
                )
                out_df.write_parquet(cache_files[pname])

            # SwapGuard packed rows
            sg_rows = np.unique(np.concatenate([sg_r["row"].to_numpy(), sg_p["row"].to_numpy()]).astype(np.int64))
            sg_pg = PackedGraphs.open(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/packed"))
            sg_pf, sg_wo, sg_wi, sg_wv = extract_physchem_and_wl(sg_pg, sg_rows, wl_dim=WL_DIM)
            r2u = {int(r): i for i, r in enumerate(sg_rows)}
            sg_p1 = predict_molecules_batched(m_v1, sg_pg, sg_rows, sg_pf, sg_wo, sg_wi, sg_wv, device, batch_size=2048, amp_dtype=torch.float32)
            sg_p3 = predict_molecules_batched(m_v3, sg_pg, sg_rows, sg_pf, sg_wo, sg_wi, sg_wv, device, batch_size=2048, amp_dtype=torch.float32)
            for tag_sg, df_sg, obs_sg in (("sg_r", sg_r, np_obs), ("sg_p", sg_p, sg_p_obs)):
                uidx = np.array([r2u[int(r)] for r in df_sg["row"].to_numpy()], dtype=np.int64)
                s1 = _score_df_channels(df_sg, obs_sg, uidx, sg_p1, ckpt_v1, group_by_formula=True)
                s3 = _score_df_channels(df_sg, obs_sg, uidx, sg_p3, ckpt_v3, group_by_formula=True)
                df_sg.select("qid", "ik14").with_columns(
                    pl.Series("ionize_v1_bpi", s1["ll_bpi_only"], dtype=pl.Float32),
                    pl.Series("ionize_v1_bpi_prec", s1["ll_bpi_prec"], dtype=pl.Float32),
                    pl.Series("ionize_v1_pres_minor", s1["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v1_bpi_pres", s1["ll_bpi_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v3_bpi", s3["ll_bpi_only"], dtype=pl.Float32),
                    pl.Series("ionize_v3_pres_minor", s3["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_v3_bpi_pres", s3["ll_bpi_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_hyb_v1bpi_v3pres", s1["ll_bpi_only"] + 0.5 * s3["ll_pres_minor"], dtype=pl.Float32),
                    pl.Series("ionize_ens_v1v3", 0.5 * (s1["ll_bpi_pres_minor"] + s3["ll_bpi_pres_minor"]), dtype=pl.Float32),
                ).write_parquet(cache_files[tag_sg])

        # Join cached ionize scores onto W1, H1, NP500, SwapGuard
        ion_cols = [
            "ionize_v1_bpi",
            "ionize_v1_bpi_prec",
            "ionize_v1_pres_minor",
            "ionize_v1_bpi_pres",
            "ionize_v3_bpi",
            "ionize_v3_pres_minor",
            "ionize_v3_bpi_pres",
            "ionize_hyb_v1bpi_v3pres",
            "ionize_ens_v1v3",
        ]
        w1.slots = w1.slots.join(pl.read_parquet(cache_files["w1"]), on=["qid", "ik14"], how="left", maintain_order="left")
        h1.slots = h1.slots.join(pl.read_parquet(cache_files["h1"]), on=["qid", "ik14"], how="left", maintain_order="left")
        np5.slots = np5.slots.join(pl.read_parquet(cache_files["np500"]), on=["qid", "ik14"], how="left", maintain_order="left")
        sg_r = sg_r.join(pl.read_parquet(cache_files["sg_r"]), on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(pl.read_parquet(cache_files["sg_p"]), on=["qid", "ik14"], how="left", maintain_order="left")

        # For PurePhysicsModel, replace 0.0 (inactive) with NaN so align_partial_coverage treats inactive queries as clean abstention!
        for c in ion_cols:
            for obj in (w1, h1, np5):
                obj.slots = obj.slots.with_columns(
                    pl.when(pl.col(c).abs() > 1e-6).then(pl.col(c)).otherwise(None).alias(f"{c}_nz")
                )
            sg_r = sg_r.with_columns(pl.when(pl.col(c).abs() > 1e-6).then(pl.col(c)).otherwise(None).alias(f"{c}_nz"))
            sg_p = sg_p.with_columns(pl.when(pl.col(c).abs() > 1e-6).then(pl.col(c)).otherwise(None).alias(f"{c}_nz"))

        print("[3/5] Computing exact v11 & v12 baselines...", flush=True)
        key_map: dict[str, str] = {}
        base_rr = {}
        for ver, bun in (("v11", v11_bundle), ("v12", v12_bundle)):
            base_rr[ver] = {}
            for pname, pan in (("w1", w1), ("h1", h1), ("np500", np5)):
                rr, key_map = _score_and_rr(pan.slots, pan.owners, bun, sf_weights, key_map, args.workers)
                base_rr[ver][pname] = rr
            print(
                f"  {ver} exact baseline: W1={base_rr[ver]['w1'].mean():.5f} | H1={base_rr[ver]['h1'].mean():.5f} | NP500={base_rr[ver]['np500'].mean():.5f}",
                flush=True,
            )

        # Strata masks
        w1_qids = w1.owners["qid"].to_numpy()
        w1_fam = w1.owners["family"].to_numpy()
        w1_folds = make_family_folds(w1_fam, n_folds=5, seed=20261129)
        w1_strata = {
            "all": np.ones(len(w1_qids), dtype=bool),
            "envnp": (w1.owners["pool"] == "np").to_numpy(),
            "c2": (w1.owners["cls"] == "C2").to_numpy(),
            "c3": (w1.owners["cls"] == "C3").to_numpy(),
            "disjoint": w1.owners["is_disjoint"].to_numpy().astype(bool),
            "dual_pol": np.array([w1_meta[int(q)]["dual_pol"] for q in w1_qids], dtype=bool),
            "envnp_dual_pol": np.array([(p == "np") and w1_meta[int(q)]["dual_pol"] for q, p in zip(w1_qids, w1.owners["pool"].to_list(), strict=True)], dtype=bool),
            "formate": np.array([w1_meta[int(q)]["has_formate"] for q in w1_qids], dtype=bool),
        }
        h1_qids = h1.owners["qid"].to_numpy()
        h1_fam = h1.owners["family"].to_numpy()
        h1_strata = {
            "all": np.ones(len(h1_qids), dtype=bool),
            "minor_adduct": np.array([h1_meta[int(q)]["minor_adduct"] for q in h1_qids], dtype=bool),
            "formate": np.array([h1_meta[int(q)]["has_formate"] for q in h1_qids], dtype=bool),
        }
        np_qids = np5.owners["qid"].to_numpy()
        np_fam = np5.owners["family"].to_numpy()
        np_strata = {
            "all": np.ones(len(np_qids), dtype=bool),
            "has_neg": np.array([np_meta[int(q)]["has_neg"] for q in np_qids], dtype=bool),
            "has_na": np.array([np_meta[int(q)]["has_na"] for q in np_qids], dtype=bool),
            "dual_pol": np.array([np_meta[int(q)]["dual_pol"] for q in np_qids], dtype=bool),
        }

        print("[4/5] Sweeping Pre-Arm2 Arm1 & PurePhysics IonizeBayes injections on v11 & v12...", flush=True)
        # Candidate configurations to test cleanly via 5-fold W1 OOF + zero-shot H1/NP500 + SwapGuard
        channels_to_test = [
            "ionize_v1_bpi",
            "ionize_v1_bpi_pres",
            "ionize_v3_pres_minor",
            "ionize_v3_bpi_pres",
            "ionize_hyb_v1bpi_v3pres",
            "ionize_ens_v1v3",
        ]
        report: dict = {"baselines": {}, "arm1_inject": {}, "phys_inject": {}}
        for ver in ("v11", "v12"):
            report["baselines"][ver] = {
                "w1": round(float(base_rr[ver]["w1"].mean()), 5),
                "w1_envnp": round(float(base_rr[ver]["w1"][w1_strata["envnp"]].mean()), 5),
                "h1": round(float(base_rr[ver]["h1"].mean()), 5),
                "np500": round(float(base_rr[ver]["np500"].mean()), 5),
                "np500_neg": round(float(base_rr[ver]["np500"][np_strata["has_neg"]].mean()), 5),
            }

        # (A) Arm1 extra_plugin_cols + ionize_margin_gate (mg=0.0 and mg=1.0)
        arm1_ws = (0.0, 0.03, 0.06, 0.10, 0.16)
        for ver, base_bun in (("v11", v11_bundle), ("v12", v12_bundle)):
            report["arm1_inject"][ver] = {}
            for ch in channels_to_test:
                for mg in (0.0, 1.0):
                    tag = f"{ch}_mg{mg:.0f}"
                    grid_w1 = {0.0: base_rr[ver]["w1"]}
                    for w in arm1_ws[1:]:
                        b_mod = _with_arm1_ionize(base_bun, ch, w, mg)
                        grid_w1[w], key_map = _score_and_rr(w1.slots, w1.owners, b_mod, sf_weights, key_map, args.workers)
                    # 5-fold W1 OOF weight selection
                    oof_w1 = np.zeros_like(base_rr[ver]["w1"])
                    fold_ws = []
                    for f in range(5):
                        tr = w1_folds != f
                        va = w1_folds == f
                        bw = max(arm1_ws, key=lambda w: float(grid_w1[w][tr].mean()))
                        fold_ws.append(bw)
                        oof_w1[va] = grid_w1[bw][va]
                    full_w = max(arm1_ws, key=lambda w: float(grid_w1[w].mean()))
                    eval_w = full_w if full_w > 0.0 else 0.06
                    b_eval = _with_arm1_ionize(base_bun, ch, eval_w, mg)
                    h1_rr, key_map = _score_and_rr(h1.slots, h1.owners, b_eval, sf_weights, key_map, args.workers)
                    np_rr, key_map = _score_and_rr(np5.slots, np5.owners, b_eval, sf_weights, key_map, args.workers)

                    # SwapGuard check at eval_w (pure_physics + eval_w * z_ion)
                    phys_r = base_bun.pure_physics.score(sg_r, group=("qid",))
                    phys_p = base_bun.pure_physics.score(sg_p, group=("qid",))
                    _, zr = _compute_margin_z_and_z_ion(sg_r, phys_r, sg_r[ch].fill_null(0.0).to_numpy(), by_formula=True)
                    _, zp = _compute_margin_z_and_z_ion(sg_p, phys_p, sg_p[ch].fill_null(0.0).to_numpy(), by_formula=True)
                    sg_res = _eval_swapguard_vec(sg_r, sg_p, phys_r + eval_w * zr, phys_p + eval_w * zp)

                    entry = {
                        "oof_fold_ws": fold_ws,
                        "w1_full_w": full_w,
                        "eval_w": eval_w,
                        "swapguard": sg_res,
                        "w1_oof": {s: paired_family_bootstrap(base_rr[ver]["w1"][m], oof_w1[m], w1_fam[m], draws=5000, seed=0) for s, m in w1_strata.items()},
                        "w1_eval_w": {s: paired_family_bootstrap(base_rr[ver]["w1"][m], grid_w1[eval_w][m], w1_fam[m], draws=5000, seed=1) for s, m in w1_strata.items()},
                        "h1": {s: paired_family_bootstrap(base_rr[ver]["h1"][m], h1_rr[m], h1_fam[m], draws=5000, seed=2) for s, m in h1_strata.items()},
                        "np500": {s: paired_family_bootstrap(base_rr[ver]["np500"][m], np_rr[m], np_fam[m], draws=5000, seed=3) for s, m in np_strata.items()},
                    }
                    report["arm1_inject"][ver][tag] = entry
                    w1a = entry["w1_oof"]["all"]
                    w1e = entry["w1_eval_w"]["envnp"]
                    w1dp = entry["w1_eval_w"]["dual_pol"]
                    h1a = entry["h1"]["all"]
                    npa = entry["np500"]["all"]
                    npn = entry["np500"]["has_neg"]
                    print(
                        f"  [Arm1 {ver}] {tag:28s} w={full_w:.2f}({eval_w:.2f}) | "
                        f"W1_oof={w1a['delta']:+.5f} W1_w={entry['w1_eval_w']['all']['delta']:+.5f} "
                        f"EnvNP={w1e['delta']:+.5f} DP={w1dp['delta']:+.5f} | "
                        f"H1={h1a['delta']:+.5f} | NP={npa['delta']:+.5f} NPneg={npn['delta']:+.5f} | "
                        f"SG={sg_res['right_mrr']:.5f}/{sg_res['perm_mrr']:.5f}/{sg_res['median_rho']:.4f} {'PASS' if sg_res['gate_pass'] else 'FAIL'}",
                        flush=True,
                    )

        # (B) PurePhysicsModel direct consensus injection (flows into Arm1 + C3 written/edit + Arm2 + SwapGuard!)
        phys_shares = (0.0, 0.03, 0.06, 0.10)
        for ver, base_bun in (("v11", v11_bundle), ("v12", v12_bundle)):
            report["phys_inject"][ver] = {}
            for ch in ("ionize_v1_bpi_pres", "ionize_v3_bpi_pres", "ionize_v3_pres_minor", "ionize_hyb_v1bpi_v3pres", "ionize_ens_v1v3"):
                ch_nz = f"{ch}_nz"
                grid_w1 = {0.0: base_rr[ver]["w1"]}
                for sh in phys_shares[1:]:
                    b_mod = _with_phys_ionize(base_bun, ch_nz, sh)
                    grid_w1[sh], key_map = _score_and_rr(w1.slots, w1.owners, b_mod, sf_weights, key_map, args.workers)
                oof_w1 = np.zeros_like(base_rr[ver]["w1"])
                fold_shs = []
                for f in range(5):
                    tr = w1_folds != f
                    va = w1_folds == f
                    bs = max(phys_shares, key=lambda s: float(grid_w1[s][tr].mean()))
                    fold_shs.append(bs)
                    oof_w1[va] = grid_w1[bs][va]
                full_sh = max(phys_shares, key=lambda s: float(grid_w1[s].mean()))
                eval_sh = full_sh if full_sh > 0.0 else 0.06
                b_eval = _with_phys_ionize(base_bun, ch_nz, eval_sh)
                h1_rr, key_map = _score_and_rr(h1.slots, h1.owners, b_eval, sf_weights, key_map, args.workers)
                np_rr, key_map = _score_and_rr(np5.slots, np5.owners, b_eval, sf_weights, key_map, args.workers)
                sg_res = _eval_swapguard_vec(
                    sg_r,
                    sg_p,
                    b_eval.pure_physics.score(sg_r, group=("qid",)),
                    b_eval.pure_physics.score(sg_p, group=("qid",)),
                )
                entry = {
                    "oof_fold_shares": fold_shs,
                    "w1_full_share": full_sh,
                    "eval_share": eval_sh,
                    "swapguard": sg_res,
                    "w1_oof": {s: paired_family_bootstrap(base_rr[ver]["w1"][m], oof_w1[m], w1_fam[m], draws=5000, seed=0) for s, m in w1_strata.items()},
                    "w1_eval_sh": {s: paired_family_bootstrap(base_rr[ver]["w1"][m], grid_w1[eval_sh][m], w1_fam[m], draws=5000, seed=1) for s, m in w1_strata.items()},
                    "h1": {s: paired_family_bootstrap(base_rr[ver]["h1"][m], h1_rr[m], h1_fam[m], draws=5000, seed=2) for s, m in h1_strata.items()},
                    "np500": {s: paired_family_bootstrap(base_rr[ver]["np500"][m], np_rr[m], np_fam[m], draws=5000, seed=3) for s, m in np_strata.items()},
                }
                report["phys_inject"][ver][ch] = entry
                w1a = entry["w1_oof"]["all"]
                w1e = entry["w1_eval_sh"]["envnp"]
                w1dp = entry["w1_eval_sh"]["dual_pol"]
                h1a = entry["h1"]["all"]
                npa = entry["np500"]["all"]
                npn = entry["np500"]["has_neg"]
                print(
                    f"  [Phys {ver}] {ch:28s} s={full_sh:.2f}({eval_sh:.2f}) | "
                    f"W1_oof={w1a['delta']:+.5f} W1_s={entry['w1_eval_sh']['all']['delta']:+.5f} "
                    f"EnvNP={w1e['delta']:+.5f} DP={w1dp['delta']:+.5f} | "
                    f"H1={h1a['delta']:+.5f} | NP={npa['delta']:+.5f} NPneg={npn['delta']:+.5f} | "
                    f"SG={sg_res['right_mrr']:.5f}/{sg_res['perm_mrr']:.5f}/{sg_res['median_rho']:.4f} {'PASS' if sg_res['gate_pass'] else 'FAIL'}",
                    flush=True,
                )

    report["usage"] = {
        "wall_s": round(time.monotonic() - t0, 1),
        "scope": scope.summary() if hasattr(scope, "summary") else str(scope),
    }
    out_path = args.work_dir / "part1b_pre_arm2_eval.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[5/5] Saved pre-Arm2 live integration report -> {out_path} ({report['usage']['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
