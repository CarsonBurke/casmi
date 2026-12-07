#!/usr/bin/env python3
"""100% CPU training & strict evaluation for Issuer v3.0 (Unified Exact-Key Finalist Posterior).

Evaluates strictly on identical canonical mixed slates (5-fold family-grouped OOF + nested
inner-fold calibration on W1; zero-shot on H1, NP500, W1 C3/np DB-only, z_np DBdecoys &
z_np EmptyDB; REAL Terminal Mixed-Roster + DB-Roster + Pure-Physics SwapGuard with live
C1 + live Pass-2 + real incumbent writers; 5,000-draw paired family bootstraps vs
`v13-v8contract`; AND official `scripts.kaggle.protocol_panel` vs exact scored `.526` `v8`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import compile_cache, usage  # noqa: E402
from casmi.specworld.clean_slim_issuer import (  # noqa: E402
    CleanSlimIssuerConfig,
    CleanSlimStackIssuer,
    _sha256_file,
    attach_extra_physics_parquets,
    attach_isodiff_parquets,
    extract_clean_slim_features,
    verify_isodiff_provenance,
)
from casmi.specworld.data import SpectrumStore, check_unsealed  # noqa: E402
from casmi.specworld.exact_key_issuer import (  # noqa: E402
    FIN_FEATURE_NAMES,
    OUT_FEATURE_NAMES,
    ExactKeyIssuerConfig,
    UnifiedExactKeyIssuer,
    load_base_oof_cache,
    oof_cache_fingerprint,
    save_base_oof_cache,
    train_exact_key_fold,
)
from casmi.v8_unify.decision import make_family_folds  # noqa: E402
from casmi.v8_unify.replay import paired_family_bootstrap  # noqa: E402
from scripts.kaggle.protocol_panel import BANDS  # noqa: E402
from scripts.kaggle.protocol_panel import evaluate as evaluate_protocol_panel  # noqa: E402
from scripts.specworld.train_eval_clean_slim_issuer import (  # noqa: E402
    CLEAN_SLATES_DIR,
    ENRICHED_SLATES_DIR,
    _compute_bmg,
    _count_r1_theft,
    _eval_scores_mrr_at_25,
    _override_c1_scores,
    _resolve_panel_plugin_parquets,
    _run_terminal_swapguard,
    _verified_e2e_eq_parquet,
    _verify_e2e_eq_provenance,
    _w1_slices,
)

DATA = ROOT / "data" if (ROOT / "data/db").is_dir() else ROOT.parents[1] / "data"
DEFAULT_OUT = DATA / "tmp/issuer_v3_exact_key_20261206"
V8_PAIRED_REF = DATA / "tmp/issuer_v23_equal_sawri_20261206/eval_armG_r3_final/paired_vs_v8_526.parquet"
PROTOCOL_PANEL_DIR = DATA / "tmp/kaggle_v8_20261128/protocol_panel"


def _run_protocol_panel_vs_v8(
    w1_owners: pl.DataFrame,
    rr_w1: np.ndarray,
    out_dir: Path,
) -> dict[str, Any] | None:
    """Run official `scripts.kaggle.protocol_panel` paired vs exact scored `.526` `v8`."""
    panel_p = PROTOCOL_PANEL_DIR / "w1_protocol_cells.parquet"
    vis_p = PROTOCOL_PANEL_DIR / "visible_acquisitions.parquet"
    if not (V8_PAIRED_REF.is_file() and panel_p.is_file() and vis_p.is_file()):
        return None
    v8_ref = pl.read_parquet(V8_PAIRED_REF).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("control_rr").cast(pl.Float64),
    )
    cand = pl.DataFrame(
        {
            "qid": w1_owners["qid"].cast(pl.Int64),
            "candidate_rr": pl.Series(rr_w1, dtype=pl.Float64),
        }
    )
    paired = (
        v8_ref.join(cand, on="qid", how="left", maintain_order="left")
        .with_columns(pl.col("candidate_rr").fill_null(0.0))
        .sort("qid")
    )
    paired.write_parquet(out_dir / "paired_vs_v8_526.parquet")

    panel = pl.read_parquet(panel_p)
    vis = pl.read_parquet(vis_p)
    vc = {str(r["band"]): int(r["len"]) for r in vis.group_by("band").len().iter_rows(named=True)}
    v_mass = np.array([float(vc.get(b, 0)) for b in BANDS], dtype=np.float64)
    v_mass = v_mass / max(float(v_mass.sum()), 1.0)

    res = {
        "raw_w1_2750_v8": round(float(paired["control_rr"].mean()), 5),
        "raw_w1_2750_cand": round(float(paired["candidate_rr"].mean()), 5),
        "raw_w1_2750_delta": round(float((paired["candidate_rr"] - paired["control_rr"]).mean()), 5),
        "timstof_only": evaluate_protocol_panel(panel, paired, v_mass, same_instrument=True, draws=10000),
        "all_instruments": evaluate_protocol_panel(panel, paired, v_mass, same_instrument=False, draws=10000),
    }
    (out_dir / "protocol_panel_vs_v8_526.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def _compute_critical_slices(
    w1_owners: pl.DataFrame,
    rr_w1: np.ndarray,
    np_owners: pl.DataFrame,
    rr_np: np.ndarray,
) -> dict[str, Any]:
    """Compute critical sparse/0%-CE diagnostic slices on W1 C2 and NP500."""
    out: dict[str, Any] = {}
    panel_p = PROTOCOL_PANEL_DIR / "w1_protocol_cells.parquet"
    if panel_p.is_file():
        pc = pl.read_parquet(panel_p).select(
            pl.col("qid").cast(pl.Int64),
            pl.col("scans").cast(pl.Int32),
            pl.col("has_ce").cast(pl.Boolean),
            pl.col("query_mass").cast(pl.Float64),
            pl.col("instrument").list.contains("timstof").fill_null(False).alias("is_timstof"),
        )
        w1_j = w1_owners.select(pl.col("qid").cast(pl.Int64), pl.col("cls").cast(pl.String)).join(
            pc, on="qid", how="left", maintain_order="left"
        )
        is_c2 = (w1_j["cls"] == "C2").to_numpy()
        is_1scan = (w1_j["scans"].fill_null(0) == 1).to_numpy()
        is_ce0 = (~w1_j["has_ce"].fill_null(True)).to_numpy()
        is_heavy = (w1_j["query_mass"].fill_null(0.0) >= 550.0).to_numpy()
        is_ts = w1_j["is_timstof"].fill_null(False).to_numpy()
        for name, mask in (
            ("w1_c2_1scan", is_c2 & is_1scan),
            ("w1_c2_ce0", is_c2 & is_ce0),
            ("w1_c2_1scan_ce0", is_c2 & is_1scan & is_ce0),
            ("w1_all_1scan", is_1scan),
            ("w1_all_ce0", is_ce0),
            ("w1_heavy_550", is_heavy),
            ("w1_heavy_550_timstof", is_heavy & is_ts),
        ):
            n_m = int(mask.sum())
            out[name] = {"n": n_m, "mrr": round(float(rr_w1[mask].mean()), 5) if n_m > 0 else 0.0}

    np_q_p = DATA / "tmp/verifier_20261122/np500/table/queries.parquet"
    np_st_p = DATA / "bench/np-series/input-v1/input/spectra_store"
    if np_q_p.is_file() and np_st_p.is_dir():
        qdf = pl.read_parquet(check_unsealed(np_q_p)).with_columns(pl.col("qid").cast(pl.Int64))
        st = SpectrumStore(check_unsealed(np_st_p))
        adducts = st.meta["adduct"].to_list()
        modes = st.meta["mode"].to_list()
        ce_arr = st.ce
        q_to_flags: dict[int, tuple[bool, bool, bool]] = {}
        for qid, sps in qdf.select("qid", "spectra").iter_rows():
            has_na = any("Na" in str(adducts[s]) for s in sps)
            has_neg = any(str(modes[s]).lower().startswith("neg") for s in sps)
            ce_pres = any(np.isfinite(ce_arr[s]).any() and (np.nan_to_num(ce_arr[s], nan=0.0) > 0).any() for s in sps)
            q_to_flags[int(qid)] = (has_na, has_neg, ce_pres)
        qids_np = np_owners["qid"].to_list()
        na_m = np.array([q_to_flags.get(int(q), (False, False, True))[0] for q in qids_np], dtype=bool)
        neg_m = np.array([q_to_flags.get(int(q), (False, False, True))[1] for q in qids_np], dtype=bool)
        ce_m = np.array([q_to_flags.get(int(q), (False, False, True))[2] for q in qids_np], dtype=bool)
        for name, mask in (
            ("np500_ce_absent", ~ce_m),
            ("np500_ce_present", ce_m),
            ("np500_has_na", na_m),
            ("np500_has_neg", neg_m),
        ):
            n_m = int(mask.sum())
            out[name] = {"n": n_m, "mrr": round(float(rr_np[mask].mean()), 5) if n_m > 0 else 0.0}
    return out


_REQUIRED_C1_OVERRIDE_FILES: tuple[tuple[str, str], ...] = (
    ("w1", "w1_c1_scores.parquet"),
    ("h1", "h1_c1_scores.parquet"),
    ("np500", "np500_c1_scores.parquet"),
    ("sg_right", "sg_c1_right.parquet"),
    ("sg_perm", "sg_c1_perm.parquet"),
)


def _collect_c1_override_provenance(c1_scores_dir: Path) -> dict[str, Any]:
    """Fail-closed validation and SHA-256 provenance collection for `--c1-scores-dir`."""
    c1d = Path(c1_scores_dir)
    if not c1d.is_dir():
        raise FileNotFoundError(f"[c1] FAIL-CLOSED: --c1-scores-dir does not exist: {c1d}")
    c1d = check_unsealed(c1d).resolve()
    per_slate_sha256: dict[str, str] = {}
    for panel, fname in _REQUIRED_C1_OVERRIDE_FILES:
        fp = c1d / fname
        if not fp.is_file():
            raise FileNotFoundError(f"[c1] FAIL-CLOSED: missing required C1 override parquet {fp}")
        per_slate_sha256[panel] = _sha256_file(fp)
    out: dict[str, Any] = {
        "c1_scores_dir": str(c1d),
        "per_slate_sha256": per_slate_sha256,
    }
    summary_p = c1d / "score_summary.json"
    if summary_p.is_file():
        out["score_summary_sha256"] = _sha256_file(summary_p)
        with contextlib.suppress(Exception):
            sm = json.loads(summary_p.read_text())
            ckpt_raw = sm.get("ckpt")
            if isinstance(ckpt_raw, str) and ckpt_raw:
                out["checkpoint_path"] = ckpt_raw
                ckpt_p = Path(ckpt_raw)
                if ckpt_p.is_file():
                    out["checkpoint_sha256"] = _sha256_file(ckpt_p)
    return out


def _collect_extra_physics_provenance(extra_phys_dir: Path) -> dict[str, Any]:
    """Collect SHA-256 provenance for all panel parquets and metadata JSONs in `--extra-physics-dir`."""
    epd = Path(extra_phys_dir).resolve()
    per_slate_sha256: dict[str, str] = {}
    for panel in ("w1", "h1", "np500", "sg_right", "sg_perm"):
        fp = epd / f"{panel}.parquet"
        if fp.is_file():
            per_slate_sha256[panel] = _sha256_file(fp)
    out: dict[str, Any] = {
        "extra_physics_dir": str(epd),
        "per_slate_sha256": per_slate_sha256,
    }
    for cand_name in ("su36_provenance.json", "su34_provenance.json", "provenance.json"):
        for cand_dir in (epd, epd.parent):
            cand_p = cand_dir / cand_name
            if cand_p.is_file():
                out[f"{cand_name}_sha256"] = _sha256_file(cand_p)
                with contextlib.suppress(Exception):
                    out[cand_name] = json.loads(cand_p.read_text())
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--extra-physics-dir", type=Path, default=None)
    ap.add_argument("--c1-scores-dir", type=Path, default=None)
    ap.add_argument(
        "--isodiff-scores-dir",
        type=Path,
        default=None,
        help="Optional Top-K IsoDiff-v3 scores dir (w1/h1/np500/sg_right/sg_perm.parquet) wired strictly into finalist posterior",
    )
    ap.add_argument("--no-continuous-c1", action="store_true", help="Disable continuous C1JointModel (v3.2 ablation)")
    ap.add_argument("--no-isodiff-finalist", action="store_true", help="Disable IsoDiff-v3 Top-K finalist features")
    ap.add_argument(
        "--no-c1-in-u-full",
        action="store_true",
        help="Exclude legacy c1_* features from 96-row u_full LGBM so C1JointModel owns C1 cleanly without double-counting",
    )
    ap.add_argument(
        "--c1-ev-offset",
        type=float,
        default=0.0,
        help="Logit offset for continuous db_c1_joint_ev = max(0, c1_j_logit - c1_ev_offset) (e.g. -0.80 activates from p>=0.31)",
    )
    ap.add_argument(
        "--e2e-eq-dir",
        type=Path,
        default=None,
        help="Optional Equal-Evidence E2E-v10.2 + E2E-v2 export dir (w1/h1/np500/sg_right/sg_perm.parquet)",
    )
    ap.add_argument(
        "--e2e-eq-mode",
        choices=("none", "coalesce", "coalesce_anchored", "coalesce_sawri", "substitute"),
        default="none",
        help="How to apply e2e_v10_eq_score/e2e_v2_eq_score on Stage-A",
    )
    ap.add_argument("--precomputed-base-model-dir", type=Path, default=None, help="Optional saved CleanSlimStackIssuer dir to skip base LGBM refit during fast ablations")
    ap.add_argument("--base-oof-cache", type=Path, default=None, help="Optional npz cache for 5-fold inner OOF base predictions during fast ablations")
    ap.add_argument("--beta-db-phys", type=float, default=0.75)
    ap.add_argument("--prior-exp-alpha", type=float, default=1.00)
    ap.add_argument("--prior-sig-tau", type=float, default=1.40)
    ap.add_argument("--r1-nd-phys-floor", type=float, default=-0.15)
    ap.add_argument("--fg-ctrl-q-lo", type=float, default=0.90)
    ap.add_argument("--no-query-prior-trust", action="store_true")
    ap.add_argument("--mlp-hidden", type=int, default=32)
    ap.add_argument("--db-cls-upweight", type=float, default=3.0)
    ap.add_argument("--disagree-upweight", type=float, default=1.5)
    ap.add_argument("--np-upweight", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    workers = int(args.workers) if args.workers > 0 else max(1, int(compile_cache.grant()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    src = check_unsealed(CLEAN_SLATES_DIR)
    enr = check_unsealed(ENRICHED_SLATES_DIR)

    with usage.Scope() as scope:
        w1_df = pl.read_parquet(enr / "w1_enriched.parquet")
        h1_df = pl.read_parquet(enr / "h1_enriched.parquet")
        np_df = pl.read_parquet(enr / "np500_enriched.parquet")
        c3np_df = pl.read_parquet(enr / "c3np_enriched.parquet")
        znp_db_df = pl.read_parquet(enr / "znp_enriched.parquet")
        znp_empty_df = pl.read_parquet(src / "z_np_emptydb_mixed.parquet")
        sg_r_df = pl.read_parquet(enr / "sg_right_enriched.parquet")
        sg_p_df = pl.read_parquet(enr / "sg_perm_enriched.parquet")

        w1_owners = pl.read_parquet(src / "w1_owners.parquet")
        h1_owners = pl.read_parquet(src / "h1_owners.parquet")
        np_owners = pl.read_parquet(src / "np500_owners.parquet")
        znp_owners = pl.read_parquet(src / "z_np_owners.parquet")
        sg_queries = pl.read_parquet(src / "sg_queries.parquet")
        sg_c1_r = pl.read_parquet(src / "sg_c1_right.parquet")
        sg_c1_p = pl.read_parquet(src / "sg_c1_perm.parquet")
        c1_prov: dict[str, Any] | None = None
        if args.c1_scores_dir is not None:
            c1_prov = _collect_c1_override_provenance(args.c1_scores_dir)
            c1d = Path(c1_prov["c1_scores_dir"])
            w1_df = _override_c1_scores(w1_df, c1d / "w1_c1_scores.parquet")
            h1_df = _override_c1_scores(h1_df, c1d / "h1_c1_scores.parquet")
            np_df = _override_c1_scores(np_df, c1d / "np500_c1_scores.parquet")
            c3np_df = _override_c1_scores(c3np_df, c1d / "w1_c1_scores.parquet")
            sg_r_df = _override_c1_scores(sg_r_df, c1d / "sg_c1_right.parquet")
            sg_p_df = _override_c1_scores(sg_p_df, c1d / "sg_c1_perm.parquet")
            sg_c1_r = pl.read_parquet(c1d / "sg_c1_right.parquet")
            sg_c1_p = pl.read_parquet(c1d / "sg_c1_perm.parquet")
        sg_p2_r = pl.read_parquet(src / "sg_p2_right.parquet")
        sg_p2_p = pl.read_parquet(src / "sg_p2_perm.parquet")
        sg_wri_r = pl.read_parquet(src / "sg_wri_right.parquet")
        sg_wri_p = pl.read_parquet(src / "sg_wri_perm.parquet")

        c3np_qids = set(int(q) for q in c3np_df["qid"].unique().to_list())
        c3np_owners = w1_owners.filter(pl.col("qid").is_in(c3np_qids))

        extra_phys_dir = Path(args.extra_physics_dir).resolve() if args.extra_physics_dir is not None else None
        extra_phys_prov = _collect_extra_physics_provenance(extra_phys_dir) if extra_phys_dir is not None else None
        e2e_eq_dir = Path(args.e2e_eq_dir).resolve() if args.e2e_eq_dir is not None else None
        isodiff_dir = Path(args.isodiff_scores_dir).resolve() if args.isodiff_scores_dir is not None else None
        e2e_eq_mode = str(args.e2e_eq_mode)
        if e2e_eq_dir is not None and e2e_eq_mode == "none":
            e2e_eq_mode = "coalesce"
        need_e2e_eq = e2e_eq_mode != "none"
        if need_e2e_eq and e2e_eq_dir is None and extra_phys_dir is None:
            raise ValueError("--e2e-eq-mode requires --e2e-eq-dir or --extra-physics-dir")
        e2e_eq_prov: dict[str, Any] | None = None
        if need_e2e_eq:
            verify_dir = e2e_eq_dir if e2e_eq_dir is not None else extra_phys_dir
            assert verify_dir is not None
            e2e_eq_prov = _verify_e2e_eq_provenance(verify_dir)

        def _panel_plugs(panel_key: str, aliases: tuple[str, ...]) -> list[Path]:
            return _resolve_panel_plugin_parquets(
                extra_phys_dir,
                e2e_eq_dir,
                e2e_eq_prov,
                need_e2e_eq=need_e2e_eq,
                panel_key=panel_key,
                aliases=aliases,
            )

        w1_plug = _panel_plugs("w1", ("w1", "w1_full_mixed", "w1_enriched"))
        h1_plug = _panel_plugs("h1", ("h1", "h1_mixed", "h1_enriched"))
        np_plug = _panel_plugs("np500", ("np500", "np500_mixed", "np500_enriched"))
        c3_plug = _panel_plugs("c3np", ("c3np", "w1_c3np_dbonly_mixed", "c3np_enriched"))
        zd_plug = _panel_plugs("z_np_dbdecoys", ("z_np_dbdecoys", "znp", "znp_enriched"))
        ze_plug = _panel_plugs("z_np_emptydb", ("z_np_emptydb", "z_np_emptydb_mixed"))
        sgr_plug = _panel_plugs("sg_right", ("sg_right", "sg_right_enriched"))
        sgp_plug = _panel_plugs("sg_perm", ("sg_perm", "sg_perm_enriched"))
        isodiff_prov: dict[str, Any] | None = None
        if isodiff_dir is not None:
            isodiff_prov = verify_isodiff_provenance(isodiff_dir)
            iso_vp = isodiff_prov["_verified_paths"]
            w1_iso = [iso_vp["w1"]]
            h1_iso = [iso_vp["h1"]]
            np_iso = [iso_vp["np500"]]
            c3_iso = [iso_vp["w1"]]
            sgr_iso = [iso_vp["sg_right"]]
            sgp_iso = [iso_vp["sg_perm"]]
        else:
            w1_iso = []
            h1_iso = []
            np_iso = []
            c3_iso = []
            sgr_iso = []
            sgp_iso = []
        c3_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "c3np"))
        zd_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "z_np_dbdecoys"))
        ze_has_e2e = bool(_verified_e2e_eq_parquet(e2e_eq_prov, "z_np_emptydb"))

        w1_df, extra_cols = attach_extra_physics_parquets(
            w1_df, w1_plug, slim_engines=True, e2e_eq_mode=e2e_eq_mode
        )
        if w1_iso:
            w1_df = attach_isodiff_parquets(w1_df, w1_iso, verify_provenance=True)
        print(
            f"[load] Loaded all panels in {time.monotonic() - t0:.1f}s "
            f"(workers={workers}, e2e_eq_mode={e2e_eq_mode}, extra_physics_cols={list(extra_cols)}, "
            f"isodiff_parquets={[p.name for p in w1_iso]})",
            flush=True,
        )

        t_feat = time.monotonic()
        c1_in_u_full = not bool(args.no_c1_in_u_full)
        w1_feats = extract_clean_slim_features(
            w1_df, slim_engines=True, extra_physics_cols=extra_cols, c1_in_u_full=c1_in_u_full
        )
        print(
            f"[feat] W1 Slim features extracted in {time.monotonic() - t_feat:.1f}s "
            f"(d_phys={w1_feats.x_phys.shape[1]}, d_full={w1_feats.x_full.shape[1]}, d_nd={w1_feats.x_nondb_sa.shape[1]}, c1_in_u_full={c1_in_u_full})",
            flush=True,
        )

        pre_base_by_fold: dict[int, Any] = {}
        if args.precomputed_base_model_dir is not None and args.precomputed_base_model_dir.is_dir():
            pre_iss = CleanSlimStackIssuer.load(args.precomputed_base_model_dir)
            if pre_iss.cfg.e2e_eq_mode != e2e_eq_mode:
                raise ValueError(
                    f"[base] FAIL-CLOSED: precomputed base model has e2e_eq_mode={pre_iss.cfg.e2e_eq_mode!r}, "
                    f"expected {e2e_eq_mode!r}!"
                )
            pre_base_by_fold = {fm.fold: fm for fm in pre_iss.folds}
            base_cfg = pre_iss.cfg
            print(f"[base] Reusing precomputed base folds from {args.precomputed_base_model_dir}", flush=True)
        else:
            base_cfg = CleanSlimIssuerConfig(
                slim_engines=True,
                extra_physics_cols=extra_cols,
                e2e_eq_mode=e2e_eq_mode,
                c1_in_u_full=c1_in_u_full,
            )

        cfg = ExactKeyIssuerConfig(
            base_cfg=base_cfg,
            beta_db_phys=args.beta_db_phys,
            prior_exp_alpha=args.prior_exp_alpha,
            prior_sig_tau=args.prior_sig_tau,
            r1_nd_phys_floor=args.r1_nd_phys_floor,
            fg_ctrl_q_lo=args.fg_ctrl_q_lo,
            apply_query_prior_trust=not args.no_query_prior_trust,
            mlp_hidden=args.mlp_hidden,
            db_cls_upweight=args.db_cls_upweight,
            disagree_upweight=args.disagree_upweight,
            np_upweight=args.np_upweight,
            e2e_eq_mode=e2e_eq_mode,
            use_continuous_c1=not args.no_continuous_c1,
            use_isodiff_finalist=not args.no_isodiff_finalist,
            require_isodiff_provenance=bool(isodiff_dir is not None),
            c1_ev_offset=float(args.c1_ev_offset),
        )

        w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_feats.qids], dtype=np.int32)
        owner_labels = [
            (int(q), str(tk), str(c), str(p))
            for q, tk, c, p in zip(
                w1_owners["qid"].to_list(),
                w1_owners["truth_key"].to_list(),
                w1_owners["cls"].to_list(),
                w1_owners["pool"].to_list(),
                strict=True,
            )
        ]
        verified_e2e_parquets = list((e2e_eq_prov or {}).get("_verified_paths", {}).values())
        cache_fp = oof_cache_fingerprint(
            w1_feats.qids,
            w1_feats.metric_keys,
            row_folds,
            extra_phys_dir,
            smiles=w1_feats.smiles,
            feature_arrays=(w1_feats.x_phys, w1_feats.x_full, w1_feats.x_nondb_sa),
            extra_physics_parquets=w1_plug,
            e2e_eq_dir=e2e_eq_dir,
            e2e_eq_mode=e2e_eq_mode,
            e2e_eq_parquets=verified_e2e_parquets,
            isodiff_dir=isodiff_dir,
            isodiff_parquets=w1_iso,
            owner_labels=owner_labels,
            config_payload=cfg.to_dict(),
            seed=int(args.seed),
            precomputed_base_model_dir=args.precomputed_base_model_dir,
            cache_path=args.base_oof_cache,
        )

        oof_cache_in: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if args.base_oof_cache is not None and args.base_oof_cache.is_file():
            oof_cache_in = load_base_oof_cache(args.base_oof_cache, cache_fp)
            print(f"[cache] Loaded verified base inner OOF predictions from {args.base_oof_cache}", flush=True)

        fold_models = []
        fold_logs = []
        oof_row_scores = np.full(w1_df.height, -1e9, dtype=np.float64)
        oof_save_dict: dict[str, np.ndarray] = {}

        t_tr = time.monotonic()
        for f in range(5):
            fm, log, oof_f = train_exact_key_fold(
                w1_feats,
                w1_owners,
                w1_folds,
                val_fold=f,
                cfg=cfg,
                workers=workers,
                seed=args.seed,
                precomputed_base_fold=pre_base_by_fold.get(f),
                precomputed_oof_preds=oof_cache_in.get(f),
            )
            oof_save_dict[f"p{f}"], oof_save_dict[f"f{f}"], oof_save_dict[f"n{f}"] = oof_f
            fold_models.append(fm)
            fold_logs.append(log)

            fold_issuer = UnifiedExactKeyIssuer(cfg, [fm])
            va_row_m = row_folds == f
            va_df = w1_df.filter(pl.Series(va_row_m))
            _, _, va_sc, _ = fold_issuer.issue_top25(
                va_df,
                k=25,
                extra_physics_parquets=w1_plug if need_e2e_eq else None,
                isodiff_parquets=w1_iso if w1_iso else None,
            )
            oof_row_scores[va_row_m] = va_sc
            print(
                f"  [fold {f}] ek_l2_mlp={log['ek_best_l2']} shift={log['ek_nondb_shift']:+.2f} "
                f"ek_inner_mrr={log['ek_inner_mrr']:.5f} out_bias={log['ek_out_bias']:+.3f} "
                f"mlp_w2={log.get('ek_mlp_w2_norm', 0.0):.3f}",
                flush=True,
            )

        if args.base_oof_cache is not None and not args.base_oof_cache.is_file():
            save_base_oof_cache(args.base_oof_cache, oof_save_dict, cache_fp)
            print(f"[cache] Saved verified base inner OOF predictions to {args.base_oof_cache}", flush=True)

        print(f"[train] 5-fold Issuer v3.0 completed in {time.monotonic() - t_tr:.1f}s.", flush=True)
        issuer = UnifiedExactKeyIssuer(cfg, fold_models)
        issuer.save(args.out_dir / "model")

        # Print top learned exact-key weights (averaged across 5 folds)
        mean_wf = np.mean([fm.exact_key_model.fin_w for fm in fold_models], axis=0)
        mean_wo = np.mean([fm.exact_key_model.out_w for fm in fold_models], axis=0)
        top_wf = sorted(zip(FIN_FEATURE_NAMES, mean_wf.tolist(), strict=True), key=lambda kv: -abs(kv[1]))[:15]
        print("  [weights] Top-15 finalist weights:", ", ".join(f"{k}={v:+.3f}" for k, v in top_wf), flush=True)
        top_wo = sorted(zip(OUT_FEATURE_NAMES, mean_wo.tolist(), strict=True), key=lambda kv: -abs(kv[1]))[:6]
        print("  [weights] Top-6 OUTSIDE weights:", ", ".join(f"{k}={v:+.3f}" for k, v in top_wo), flush=True)

        # Strict OOF evaluation on W1 C3/np DB-only
        c3np_row_folds = np.array([q_to_fold.get(int(q), -1) for q in c3np_df["qid"].to_list()], dtype=np.int32)
        sc_c3 = np.full(c3np_df.height, -1e9, dtype=np.float64)
        if need_e2e_eq and not c3_has_e2e:
            print("[eval] Skipping C3/np DB-only (no c3np e2e_eq sidecar).", flush=True)
        else:
            for f, fm in enumerate(fold_models):
                m_c3_f = c3np_row_folds == f
                if not m_c3_f.any():
                    continue
                fold_issuer = UnifiedExactKeyIssuer(cfg, [fm])
                _, _, sc_c3_f, _ = fold_issuer.issue_top25(
                    c3np_df.filter(pl.Series(m_c3_f)),
                    k=25,
                    extra_physics_parquets=c3_plug,
                    isodiff_parquets=c3_iso if c3_iso else None,
                )
                sc_c3[m_c3_f] = sc_c3_f

        # Blind panels (zero-shot)
        iss_h1, _, sc_h1, aud_h1 = issuer.issue_top25(
            h1_df, k=25, extra_physics_parquets=h1_plug, isodiff_parquets=h1_iso if h1_iso else None
        )
        iss_np, _, sc_np, aud_np = issuer.issue_top25(
            np_df, k=25, extra_physics_parquets=np_plug, isodiff_parquets=np_iso if np_iso else None
        )
        if need_e2e_eq and not zd_has_e2e:
            sc_zd = np.full(znp_db_df.height, -1e9, dtype=np.float64)
            aud_zd: dict[str, Any] = {"n_queries": int(znp_owners.height), "z_np_skipped_no_sidecar": True}
            print("[eval] Skipping z_np_DB (no z_np e2e_eq sidecar).", flush=True)
        else:
            _, _, sc_zd, aud_zd = issuer.issue_top25(znp_db_df, k=25, extra_physics_parquets=zd_plug)
        if need_e2e_eq and not ze_has_e2e:
            sc_ze = np.full(znp_empty_df.height, -1e9, dtype=np.float64)
            aud_ze: dict[str, Any] = {"n_queries": int(znp_owners.height), "z_np_skipped_no_sidecar": True}
            print("[eval] Skipping z_np_Empty (no z_np e2e_eq sidecar).", flush=True)
        else:
            _, _, sc_ze, aud_ze = issuer.issue_top25(znp_empty_df, k=25, extra_physics_parquets=ze_plug)

        h1_r1_theft = _count_r1_theft(iss_h1, h1_owners)
        np_r1_theft = _count_r1_theft(iss_np, np_owners)

        # Control: v13-v8contract (`base_score`)
        v13_w1 = w1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_h1 = h1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_np = np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_c3 = c3np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_zd = znp_db_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
        v13_ze = np.full(znp_empty_df.height, -1e9, dtype=np.float64)

        def _summarize(name: str, s_w1, s_h1, s_np, s_c3, s_zd, s_ze):
            rr_w1, _ = _eval_scores_mrr_at_25(w1_df, s_w1, w1_owners)
            rr_h1, _ = _eval_scores_mrr_at_25(h1_df, s_h1, h1_owners)
            rr_np, _ = _eval_scores_mrr_at_25(np_df, s_np, np_owners)
            rr_c3, _ = _eval_scores_mrr_at_25(c3np_df, s_c3, c3np_owners)
            rr_zd, _ = _eval_scores_mrr_at_25(znp_db_df, s_zd, znp_owners)
            rr_ze, _ = _eval_scores_mrr_at_25(znp_empty_df, s_ze, znp_owners)
            sl = _w1_slices(rr_w1, w1_owners)
            h1_m = round(float(rr_h1.mean()), 5)
            np_m = round(float(rr_np.mean()), 5)
            c3_m = round(float(rr_c3.mean()), 5)
            zd_m = round(float(rr_zd.mean()), 5)
            ze_m = round(float(rr_ze.mean()), 5)
            bmg = _compute_bmg(sl["all"], sl["envnp"], h1_m, np_m)
            summary = {
                "BMG": bmg,
                "W1_All": sl["all"],
                "W1_EnvNP": sl["envnp"],
                "W1_EnvNP_DB": sl["envnp_db"],
                "W1_C1": sl["C1"],
                "W1_C2": sl["C2"],
                "W1_C3": sl["C3"],
                "W1_C3_np_full": sl["C3_np"],
                "W1_C3_np_dbonly": c3_m,
                "H1": h1_m,
                "NP500": np_m,
                "z_np_dbdecoys": zd_m,
                "z_np_emptydb": ze_m,
            }
            print(
                f"  [{name:22s}] BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} "
                f"C1={sl['C1']:.5f} W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={h1_m:.5f} NP500={np_m:.5f} "
                f"| C3npDB={c3_m:.5f} zNP_DB={zd_m:.5f} zNP_Emp={ze_m:.5f}",
                flush=True,
            )
            return summary, {"w1": rr_w1, "h1": rr_h1, "np500": rr_np, "c3np": rr_c3, "znp_db": rr_zd, "znp_emp": rr_ze}

        print("=== Head-to-Head Evaluation on Identical Canonical Mixed Slates ===", flush=True)
        sum_v13, rr_v13 = _summarize("v13_v8contract", v13_w1, v13_h1, v13_np, v13_c3, v13_zd, v13_ze)
        sum_v3, rr_v3 = _summarize("issuer_v3_exact_key", oof_row_scores, sc_h1, sc_np, sc_c3, sc_zd, sc_ze)
        print(
            f"  [R1 theft] H1={h1_r1_theft}/154 (sa_nd_r1={aud_h1['sa_nondb_r1_queries']}), "
            f"NP500={np_r1_theft}/500 (sa_nd_r1={aud_np['sa_nondb_r1_queries']})",
            flush=True,
        )

        # Save W1 OOF RR, H1 RR, NP500 RR
        pl.DataFrame({"qid": w1_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_v3["w1"], dtype=pl.Float64)}).write_parquet(
            args.out_dir / "w1_oof_rr.parquet"
        )
        pl.DataFrame({"qid": h1_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_v3["h1"], dtype=pl.Float64)}).write_parquet(
            args.out_dir / "h1_rr.parquet"
        )
        pl.DataFrame({"qid": np_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_v3["np500"], dtype=pl.Float64)}).write_parquet(
            args.out_dir / "np500_rr.parquet"
        )

        # Critical sparse / 0%-CE slice reads (W1 C2 1-scan, W1 C2 0%-CE, NP500 ce_absent)
        crit_slices = _compute_critical_slices(w1_owners, rr_v3["w1"], np_owners, rr_v3["np500"])
        if crit_slices:
            parts = [f"{k}={v['mrr']:.5f} (n={v['n']})" for k, v in crit_slices.items()]
            print("  [critical slices] " + " | ".join(parts), flush=True)

        # Official protocol_panel vs .526 v8
        pp = _run_protocol_panel_vs_v8(w1_owners, rr_v3["w1"], args.out_dir)
        if pp is not None:
            ts_bm = pp["timstof_only"].get("block_means") or []
            heavy_ts_d = float(ts_bm[5]) if len(ts_bm) > 5 else float("nan")
            print(
                f"  [protocol_panel vs .526 v8] raw_W1_2750={pp['raw_w1_2750_cand']:.5f} ({pp['raw_w1_2750_delta']:+.5f}) "
                f"| timsTOF host_med={pp['timstof_only']['host_median_scenario_delta']:+.5f} "
                f"ci95=[{pp['timstof_only']['host_median_scenario_ci95'][0]:+.5f}, {pp['timstof_only']['host_median_scenario_ci95'][1]:+.5f}] "
                f"(heavy>=550={heavy_ts_d:+.5f}) "
                f"| ALL host_med={pp['all_instruments']['host_median_scenario_delta']:+.5f} "
                f"ci95=[{pp['all_instruments']['host_median_scenario_ci95'][0]:+.5f}, {pp['all_instruments']['host_median_scenario_ci95'][1]:+.5f}]",
                flush=True,
            )

        # REAL Terminal Mixed-Roster + DB-Roster + Pure-Physics SwapGuard
        sg = _run_terminal_swapguard(
            issuer,  # type: ignore[arg-type]
            sg_r_df,
            sg_p_df,
            sg_queries,
            sg_c1_r,
            sg_c1_p,
            sg_p2_r,
            sg_p2_p,
            sg_wri_r,
            sg_wri_p,
            extra_r=sgr_plug,
            extra_p=sgp_plug,
            isodiff_r=sgr_iso if sgr_iso else None,
            isodiff_p=sgp_iso if sgp_iso else None,
        )
        print(
            f"  [SwapGuard] passed={sg['passed']} | term_right={sg['terminal_right_mrr']:.5f} "
            f"term_perm={sg['terminal_perm_mrr']:.5f} term_rho={sg['terminal_med_rho']:.5f} "
            f"term_rho_common={sg['terminal_med_rho_common']:.5f} ({sg['terminal_common_comparable_queries']}/500) "
            f"perm_c1_fp={sg['perm_c1_fp']} "
            f"| db_perm={sg['db_roster_swapguard']['perm']:.5f} db_rho={sg['db_roster_swapguard']['med_rho']:.5f} "
            f"| u_phys_perm={sg['u_phys_only_swapguard']['perm']:.5f} u_phys_rho={sg['u_phys_only_swapguard']['med_rho']:.5f}",
            flush=True,
        )

        # Paired 5,000-draw family bootstraps vs v13_v8contract
        w1_fams = w1_owners["family"].to_numpy()
        cls_w1 = w1_owners["cls"].to_numpy()
        pool_w1 = w1_owners["pool"].to_numpy()
        m_envdb = (pool_w1 == "np") & ((cls_w1 == "C1") | (cls_w1 == "C2"))
        h1_fams = h1_owners["family"].to_numpy() if "family" in h1_owners.columns else h1_owners["qid"].to_numpy()
        np_fams = np_owners["family"].to_numpy() if "family" in np_owners.columns else np_owners["qid"].to_numpy()
        boot_vs_v13 = {
            "W1_All": paired_family_bootstrap(rr_v13["w1"], rr_v3["w1"], w1_fams, draws=args.n_boot),
            "W1_EnvNP_DB": paired_family_bootstrap(rr_v13["w1"][m_envdb], rr_v3["w1"][m_envdb], w1_fams[m_envdb], draws=args.n_boot),
            "W1_C2": paired_family_bootstrap(rr_v13["w1"][cls_w1 == "C2"], rr_v3["w1"][cls_w1 == "C2"], w1_fams[cls_w1 == "C2"], draws=args.n_boot),
            "W1_C1": paired_family_bootstrap(rr_v13["w1"][cls_w1 == "C1"], rr_v3["w1"][cls_w1 == "C1"], w1_fams[cls_w1 == "C1"], draws=args.n_boot),
            "W1_C3": paired_family_bootstrap(rr_v13["w1"][cls_w1 == "C3"], rr_v3["w1"][cls_w1 == "C3"], w1_fams[cls_w1 == "C3"], draws=args.n_boot),
            "H1": paired_family_bootstrap(rr_v13["h1"], rr_v3["h1"], h1_fams, draws=args.n_boot),
            "NP500": paired_family_bootstrap(rr_v13["np500"], rr_v3["np500"], np_fams, draws=args.n_boot),
        }

    report = {
        "wall_s": round(time.monotonic() - t0, 2),
        "workers": workers,
        "e2e_eq_mode": e2e_eq_mode,
        "e2e_eq_dir": str(e2e_eq_dir) if e2e_eq_dir is not None else None,
        "extra_physics_provenance": extra_phys_prov,
        "c1_provenance": c1_prov,
        "isodiff_scores_dir": str(isodiff_dir) if isodiff_dir is not None else None,
        "isodiff_checkpoint_sha256": (isodiff_prov or {}).get("checkpoint_sha256"),
        "isodiff_per_slate_sha256": (isodiff_prov or {}).get("per_slate_sha256"),
        "e2e_eq_per_slate_sha256": (e2e_eq_prov or {}).get("per_slate_sha256"),
        "cfg": cfg.to_dict(),
        "scope": scope.report(),
        "fold_logs": fold_logs,
        "arms": {"v13_v8contract": sum_v13, "issuer_v3_exact_key": sum_v3},
        "critical_slices": crit_slices,
        "diagnostics": {
            "h1_r1_theft": h1_r1_theft,
            "np500_r1_theft": np_r1_theft,
            "audits": {"h1": aud_h1, "np500": aud_np, "znp_db": aud_zd, "znp_empty": aud_ze},
            "top_fin_weights": [{"feature": k, "weight": round(v, 5)} for k, v in top_wf],
            "top_out_weights": [{"feature": k, "weight": round(v, 5)} for k, v in top_wo],
        },
        "swapguard": sg,
        "protocol_panel_vs_v8_526": pp,
        "boot_vs_v13": boot_vs_v13,
    }
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[done] Saved {args.out_dir / 'eval_report.json'} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
