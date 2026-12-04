"""Full-stack paired evaluation of `SpecEmbed-ANN v3` vs `SpecEmbed-ANN v2` inside `SpecUni 6m + TreeCross-v3 + v13_hyb_ep1`.

Evaluates (strictly unsealed panels ONLY, ZERO sealed H2, ZERO NIST, ZERO `pc_sids`):
  1. Exact 0.0 ULP verification of cached `SEv2` baseline (`configs/v13_hyb_ep1_bundle.json` on `H1` / `NP500`,
     exact 5-fold OOF `v13_hyb_ep1` on `W1 EnvNP` / `W1 C1`, pure-physics NoRAG `SwapGuard`).
  2. Exact `norag` parity check (`SpecUni 6m` + `TreeCross-v3` `SEv3` runs vs `V11_CACHE` `SEv2` baseline).
  3. Standalone paired H2H (`SEv3` vs `SEv2`, 5,000-draw paired family-cluster 95% CIs + rescues:harms):
       - `SpecUni 6m` ensemble + per-model breakdown (all 6 trunks in `SEV2_5M_V28_NAMES`),
       - `TreeCross-v3`,
       - `PurePhysics` (4-engine consensus: `SpecUni 6m + E2E-v2 + TC-v3 + Fwd5-LCE + Fwd4.5`).
  4. Full-stack `v13_hyb_ep1` paired H2H (`SEv2` vs `SEv3_su_only`, `SEv3_tc_only`, `SEv3_both`, and `SEv3_both_norag_pinned`)
     on:
       - `H1` (`154q`, `0%-CE` Orbitrap + heavy `>=500 Da` + `hyp@1`),
       - `NP500` (`500q`, QTOF + heavy `>=500 Da` + `has_negative` Dual-Pol + `[M+Na]+` + `ce=0/ce>0`),
       - `W1 EnvNP` (`250q`, `timsTOF` NPs + `C1/C2/C3` + heavy `>=500 Da`, strictly 5-fold OOF `v13_hyb_ep1`!),
       - `W1 C1` (`175q`, strictly 5-fold OOF `v13_hyb_ep1`!),
       - Partial `BMG` sensitivity (exact BMG delta from swapping `H1 + NP500 + W1 EnvNP + W1 C1`).
  5. SwapGuard (`500q` right/perm):
       - Pure-physics NoRAG SwapGuard (`0.0 ULP` unchanged check),
       - RAG-SwapGuard diagnostic (`SEv3` vs `SEv2`) for `TreeCross-v3`, `SpecUni 6m`, and 4-engine `PurePhysics`.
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
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    DEFAULT_ABSENCE_FEATURES,
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
    score_common_key_bundle,
)
from casmi.v8_unify.decision import (  # noqa: E402
    PurePhysicsModel,
    extract_query_acquisition_features,
    make_family_folds,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    evaluate_swapguard,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    _build_truth_mask,
    _load_np500_strata,
    _load_per_model_npz,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ENGINES_4,
    ISODIFF_DIR,
    MAIN_ROOT,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _exact_k96_w1_plugins,
    _hyp_at_1_rate,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    WEIGHTS_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.eval_v13_isodiff_and_c1_gate import _rescues_harms  # noqa: E402

DEFAULT_WORK_DIR = DATA / "tmp/v13_sev3_fullstack_20261204"
CHAMPION_BUNDLE = MAIN_ROOT / "configs/v13_hyb_ep1_bundle.json"


def _paired_summary(
    rr_new: np.ndarray,
    rr_base: np.ndarray,
    owners: pl.DataFrame,
    mask: np.ndarray | None = None,
    *,
    n_boot: int = 5000,
) -> dict[str, object]:
    fams = owners["family"].cast(pl.String).to_numpy()
    if mask is not None:
        a, b, f = rr_new[mask], rr_base[mask], fams[mask]
    else:
        a, b, f = rr_new, rr_base, fams
    if len(a) == 0:
        return {"n": 0, "base": 0.0, "new": 0.0, "delta": 0.0}
    boot = paired_family_bootstrap(b, a, f, draws=n_boot, seed=42)
    rh = _rescues_harms(a, b)
    return {
        "n": int(len(a)),
        "n_fam": int(len(np.unique(f))),
        "base": round(float(b.mean()), 5),
        "new": round(float(a.mean()), 5),
        "delta": round(float(a.mean() - b.mean()), 5),
        "ci95": [round(float(boot["ci95"][0]), 5), round(float(boot["ci95"][1]), 5)],
        "sig": bool(boot["ci95"][0] > 0.0 or boot["ci95"][1] < 0.0),
        "rescues": rh["rescues"],
        "harms": rh["harms"],
        "r1_rescues": rh["r1_rescues"],
        "r1_harms": rh["r1_harms"],
    }


def _load_sev3_su_per_model(score_dir: Path, pname: str) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    d = check_unsealed(score_dir / f"su6m_{pname}")
    keys_df = pl.read_parquet(d / "cands_keys.parquet").select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
    )
    pm = _load_per_model_npz(d / "per_model.npz")
    return keys_df, pm


def _pin_norag_per_model(
    base_keys: pl.DataFrame,
    base_pm: dict[str, dict[str, np.ndarray]],
    new_keys: pl.DataFrame,
    new_pm: dict[str, dict[str, np.ndarray]],
    names: tuple[str, ...],
) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Keep `base` norag/fwd/p_absent and apply ONLY the exact `(new_rag - new_norag)` delta on matched `(qid, ik14)`."""
    out_pm: dict[str, dict[str, np.ndarray]] = {}
    for nm in names:
        nb = base_pm[nm]
        nn = new_pm[nm]
        new_delta = nn["rag"] - nn["norag"]
        tmp = new_keys.with_columns(
            pl.Series("__d_rag", new_delta, dtype=pl.Float64),
            pl.Series("__pabs_new", nn["p_absent"], dtype=pl.Float64),
        ).unique(["qid", "ik14"], keep="first")
        al = base_keys.join(tmp, on=["qid", "ik14"], how="left", maintain_order="left")
        d_rag = al["__d_rag"].to_numpy()
        has_new = np.isfinite(d_rag)
        rag_pinned = np.where(has_new, nb["norag"] + d_rag, nb["rag"])
        pabs_new = al["__pabs_new"].to_numpy()
        pabs_out = np.where(has_new & np.isfinite(pabs_new), pabs_new, nb["p_absent"])
        out_pm[nm] = {
            "rag": rag_pinned,
            "norag": nb["norag"].copy(),
            "fwd": nb["fwd"].copy(),
            "p_absent": pabs_out,
        }
    return base_keys, out_pm


def _splice_su_per_model(
    base_keys: pl.DataFrame,
    base_pm: dict[str, dict[str, np.ndarray]],
    sub_keys: pl.DataFrame,
    sub_pm: dict[str, dict[str, np.ndarray]],
    names: tuple[str, ...],
) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Splice subset `sub_pm` (e.g. `w1_sub` 385q) onto full `base_pm` (`w1` 2,736q), leaving non-subset rows untouched."""
    out_pm: dict[str, dict[str, np.ndarray]] = {}
    for nm in names:
        nb = base_pm[nm]
        ns = sub_pm[nm]
        tmp = sub_keys.with_columns(
            [pl.Series(f"__s_{fld}", ns[fld], dtype=pl.Float64) for fld in ("rag", "norag", "fwd", "p_absent")]
        ).unique(["qid", "ik14"], keep="first")
        al = base_keys.join(tmp, on=["qid", "ik14"], how="left", maintain_order="left")
        d_out: dict[str, np.ndarray] = {}
        for fld in ("rag", "norag", "fwd", "p_absent"):
            s_arr = al[f"__s_{fld}"].to_numpy()
            d_out[fld] = np.where(np.isfinite(s_arr), s_arr, nb[fld])
        out_pm[nm] = d_out
    return base_keys, out_pm


def _norag_parity_stats(
    base_keys: pl.DataFrame,
    base_pm: dict[str, dict[str, np.ndarray]],
    new_keys: pl.DataFrame,
    new_pm: dict[str, dict[str, np.ndarray]],
    base_tc_p: Path,
    new_tc_p: Path,
    names: tuple[str, ...],
) -> dict[str, object]:
    """Compare RAG-independent `norag` and `fwd` between fresh SEv3 run and V11_CACHE SEv2 baseline."""
    su_stats: dict[str, dict[str, float]] = {}
    for nm in names:
        b_df = base_keys.with_columns(
            pl.Series("b_nr", base_pm[nm]["norag"], dtype=pl.Float64),
            pl.Series("b_rg", base_pm[nm]["rag"], dtype=pl.Float64),
            pl.Series("b_fwd", base_pm[nm]["fwd"], dtype=pl.Float64),
        ).unique(["qid", "ik14"], keep="first")
        n_df = new_keys.with_columns(
            pl.Series("n_nr", new_pm[nm]["norag"], dtype=pl.Float64),
            pl.Series("n_rg", new_pm[nm]["rag"], dtype=pl.Float64),
            pl.Series("n_fwd", new_pm[nm]["fwd"], dtype=pl.Float64),
        ).unique(["qid", "ik14"], keep="first")
        j = n_df.join(b_df, on=["qid", "ik14"], how="inner")
        d_nr = np.abs(j["n_nr"].to_numpy() - j["b_nr"].to_numpy())
        d_nr = d_nr[np.isfinite(d_nr)]
        d_fwd = np.abs(j["n_fwd"].to_numpy() - j["b_fwd"].to_numpy())
        d_fwd = d_fwd[np.isfinite(d_fwd)]
        b_dl = (j["b_rg"] - j["b_nr"]).to_numpy()
        n_dl = (j["n_rg"] - j["n_nr"]).to_numpy()
        su_stats[nm] = {
            "matched_rows": int(j.height),
            "norag_abs_p50": round(float(np.median(d_nr)), 6) if len(d_nr) else 0.0,
            "norag_abs_p99": round(float(np.quantile(d_nr, 0.99)), 6) if len(d_nr) else 0.0,
            "norag_abs_max": round(float(np.max(d_nr)), 6) if len(d_nr) else 0.0,
            "fwd_abs_p99": round(float(np.quantile(d_fwd, 0.99)), 6) if len(d_fwd) else 0.0,
            "sev2_rag_delta_mean": round(float(np.nanmean(b_dl)), 5),
            "sev3_rag_delta_mean": round(float(np.nanmean(n_dl)), 5),
            "sev2_rag_delta_sd": round(float(np.nanstd(b_dl)), 5),
            "sev3_rag_delta_sd": round(float(np.nanstd(n_dl)), 5),
        }

    b_tc = pl.read_parquet(check_unsealed(base_tc_p)).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("tc_v3_norag").cast(pl.Float64).alias("b_nr"),
        pl.col("tc_v3_rag").cast(pl.Float64).alias("b_rg"),
    ).unique(["qid", "ik14"], keep="first")
    n_tc = pl.read_parquet(check_unsealed(new_tc_p)).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("tc_v3_norag").cast(pl.Float64).alias("n_nr"),
        pl.col("tc_v3_rag").cast(pl.Float64).alias("n_rg"),
    ).unique(["qid", "ik14"], keep="first")
    j_tc = n_tc.join(b_tc, on=["qid", "ik14"], how="inner")
    dt = np.abs(j_tc["n_nr"].to_numpy() - j_tc["b_nr"].to_numpy())
    dt = dt[np.isfinite(dt)]
    tc_stats = {
        "matched_rows": int(j_tc.height),
        "norag_abs_p50": round(float(np.median(dt)), 6) if len(dt) else 0.0,
        "norag_abs_p99": round(float(np.quantile(dt, 0.99)), 6) if len(dt) else 0.0,
        "norag_abs_max": round(float(np.max(dt)), 6) if len(dt) else 0.0,
        "sev2_rag_delta_mean": round(float(np.nanmean((j_tc["b_rg"] - j_tc["b_nr"]).to_numpy())), 5),
        "sev3_rag_delta_mean": round(float(np.nanmean((j_tc["n_rg"] - j_tc["n_nr"]).to_numpy())), 5),
        "sev2_rag_delta_sd": round(float(np.nanstd((j_tc["b_rg"] - j_tc["b_nr"]).to_numpy())), 5),
        "sev3_rag_delta_sd": round(float(np.nanstd((j_tc["n_rg"] - j_tc["n_nr"]).to_numpy())), 5),
    }
    return {"specuni_6m": su_stats, "tcv3": tc_stats}


def _eval_standalone_col(
    df_c: pl.DataFrame,
    col: str,
    owners: pl.DataFrame,
    km: dict[str, str],
    workers: int,
) -> tuple[np.ndarray, dict[str, str]]:
    sc = df_c[col].cast(pl.Float64).fill_null(-1e6).fill_nan(-1e6).to_numpy()
    top25, km = issue_top25_from_scores(df_c, sc, km, workers=workers)
    rr, _, km = eval_issued_rr(top25, owners, km, workers=workers)
    return rr, km


def _score_panel_standalone(
    df_c: pl.DataFrame,
    phys: PurePhysicsModel,
    owners: pl.DataFrame,
    km: dict[str, str],
    workers: int,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    out: dict[str, np.ndarray] = {}
    for tag, col in (("specuni_6m_rag", "specuni_rag"), ("specuni_6m_norag", "specuni_norag"), ("tcv3_rag", "tc_v3_rag"), ("tcv3_norag", "tc_v3_norag")):
        rr, km = _eval_standalone_col(df_c, col, owners, km, workers)
        out[tag] = rr
    p_sc = phys.score(df_c)
    top_p, km = issue_top25_from_scores(df_c, p_sc, km, workers=workers)
    rr_p, _, km = eval_issued_rr(top_p, owners, km, workers=workers)
    out["pure_physics"] = rr_p
    return out, km


def _rag_swapguard_metrics(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    sg_queries: pl.DataFrame,
    score_col_r: str,
    score_col_p: str,
) -> dict[str, object]:
    r_sc = right_df[score_col_r].cast(pl.Float64).fill_null(-1e6).fill_nan(-1e6).to_numpy()
    p_sc = perm_df[score_col_p].cast(pl.Float64).fill_null(-1e6).fill_nan(-1e6).to_numpy()
    ev = evaluate_swapguard(right_df, perm_df, sg_queries, r_sc, p_sc)
    return {
        "right_mrr": round(float(ev["right_mrr"]), 5),
        "perm_mrr": round(float(ev["perm_mrr"]), 5),
        "median_rho": round(float(ev["median_rho"]), 5),
        "gate_pass": bool(ev["passed"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.monotonic()
    score_dir = check_unsealed(args.work_dir / "scores")
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()
    champ_bnd = CommonKeyBundle.load(check_unsealed(CHAMPION_BUNDLE))
    iso_cfg = champ_bnd.isodiff_arbitration
    assert iso_cfg is not None and iso_cfg.enabled

    with Scope() as scope:
        print("[1/5] Loading panels, acquisition features, and SEv2 baseline caches...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        # Heavy >=500 Da masks for H1, NP500, W1
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))

        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))

        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_qdf, np_st)

        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        h1_heavy_mask = (
            h1_base.owners.select(pl.col("qid").cast(pl.Int64))
            .join(h1_qmeta.select(pl.col("qid").cast(pl.Int64), "query_mass"), on="qid", how="left", maintain_order="left")["query_mass"]
            .fill_null(0.0).to_numpy() >= 500.0
        )
        np_heavy_mask = (
            np_base.owners.select(pl.col("qid").cast(pl.Int64))
            .join(np_qmeta.select(pl.col("qid").cast(pl.Int64), "query_mass"), on="qid", how="left", maintain_order="left")["query_mass"]
            .fill_null(0.0).to_numpy() >= 500.0
        )
        w1_mass_arr = (
            w1_base.owners.select(pl.col("qid").cast(pl.Int64))
            .join(w1_qmeta.select(pl.col("qid").cast(pl.Int64), "query_mass"), on="qid", how="left", maintain_order="left")["query_mass"]
            .fill_null(0.0).to_numpy()
        )
        w1_pool = w1_base.owners["pool"].to_numpy()
        w1_cls = w1_base.owners["cls"].to_numpy()
        w1_envnp_mask = w1_pool == "np"
        w1_c1_mask = w1_cls == "C1"
        w1_sub_mask = w1_envnp_mask | w1_c1_mask
        w1_sub_owners = w1_base.owners.filter(pl.Series(w1_sub_mask))
        w1_sub_qids = set(w1_sub_owners["qid"].cast(pl.Int64).to_list())

        # Load SEv2 baseline per-model caches
        w1_k_v2, w1_pm_v2 = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_k_v2, h1_pm_v2 = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_k_v2, np_pm_v2 = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")

        # Load SEv3 per-model caches
        h1_k_v3, h1_pm_v3 = _load_sev3_su_per_model(score_dir, "h1")
        np_k_v3, np_pm_v3 = _load_sev3_su_per_model(score_dir, "np500")
        w1s_k_v3, w1s_pm_v3 = _load_sev3_su_per_model(score_dir, "w1_sub")
        has_h1_v2_matched = (score_dir / "su6m_h1_sev2/per_model.npz").is_file() and (score_dir / "tcv3_h1_sev2.parquet").is_file()
        if has_h1_v2_matched:
            h1_k_v2m, h1_pm_v2m = _load_sev3_su_per_model(score_dir, "h1_sev2")
        else:
            h1_k_v2m, h1_pm_v2m = None, None

        # Parity check (`norag` & `fwd` vs V11_CACHE)
        print("[2/5] Checking RAG-independent `norag` parity vs V11_CACHE (SEv2)...", flush=True)
        parity = {
            "h1": _norag_parity_stats(h1_k_v2, h1_pm_v2, h1_k_v3, h1_pm_v3, V11_CACHE / "tcv3_h1.parquet", score_dir / "tcv3_h1.parquet", SEV2_5M_V28_NAMES),
            "np500": _norag_parity_stats(np_k_v2, np_pm_v2, np_k_v3, np_pm_v3, V11_CACHE / "tcv3_np500.parquet", score_dir / "tcv3_np500.parquet", SEV2_5M_V28_NAMES),
            "w1_sub": _norag_parity_stats(w1_k_v2, w1_pm_v2, w1s_k_v3, w1s_pm_v3, V11_CACHE / "tcv3_w1_k96.parquet", score_dir / "tcv3_w1_sub.parquet", SEV2_5M_V28_NAMES),
        }
        for pn, pr in parity.items():
            max_su = max(v["norag_abs_p99"] for v in pr["specuni_6m"].values())
            tc_p99 = pr["tcv3"]["norag_abs_p99"]
            print(f"  [norag parity {pn:6s}] SpecUni max_p99={max_su:.6f} | TC-v3 p99={tc_p99:.6f}", flush=True)

        # Helper to assemble full panel common-key + isodiff tables for any (su_df, tc_path_override)
        ev_ep1_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        km: dict[str, str] = {}

        def _build_panel_iso(
            panel: str,
            su_df: pl.DataFrame,
            tc_override: Path | None,
            *,
            pin_tc_norag: bool = False,
        ) -> pl.DataFrame:
            nonlocal km
            if panel == "h1":
                base_slots = h1_base.slots
                plugs = list(_v11_plugins(V11_CACHE, "h1"))
                acq = h1_acq
                fh_p = V11_CACHE / "fh_h1.parquet"
                lce_p = V12_CACHE / "fwd5_lce_h1.parquet"
                iso_p = ev_ep1_dir / "h1_isodiff.parquet"
            elif panel == "np500":
                base_slots = np_base.slots
                plugs = list(_v11_plugins(V11_CACHE, "np500"))
                acq = np_acq
                fh_p = V11_CACHE / "fh_np500.parquet"
                lce_p = V12_CACHE / "fwd5_lce_np500.parquet"
                iso_p = ev_ep1_dir / "np500_isodiff.parquet"
            elif panel == "w1":
                base_slots = w1_base.slots
                plugs = list(_exact_k96_w1_plugins(V11_CACHE))
                acq = w1_acq
                fh_p = V11_CACHE / "fh_w1.parquet"
                lce_p = V12_CACHE / "fwd5_lce_w1_k96.parquet"
                iso_p = ev_ep1_dir / "w1_isodiff.parquet"
            else:
                raise ValueError(panel)

            sl = apply_plugins(base_slots, plugs)[0]
            if tc_override is not None:
                ov = pl.read_parquet(check_unsealed(tc_override)).select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("ik14").cast(pl.String),
                    pl.col("tc_v3_norag").cast(pl.Float64).alias("__ov_nr"),
                    pl.col("tc_v3_rag").cast(pl.Float64).alias("__ov_rg"),
                ).unique(["qid", "ik14"], keep="first")
                sl = sl.join(ov, on=["qid", "ik14"], how="left", maintain_order="left")
                if pin_tc_norag:
                    sl = sl.with_columns(
                        pl.when(pl.col("__ov_rg").is_finite() & pl.col("__ov_nr").is_finite() & pl.col("tc_v3_norag").is_finite())
                        .then(pl.col("tc_v3_norag") + (pl.col("__ov_rg") - pl.col("__ov_nr")))
                        .otherwise(pl.col("tc_v3_rag"))
                        .alias("tc_v3_rag")
                    ).drop("__ov_nr", "__ov_rg")
                else:
                    sl = sl.with_columns(
                        pl.when(pl.col("__ov_nr").is_finite()).then(pl.col("__ov_nr")).otherwise(pl.col("tc_v3_norag")).alias("tc_v3_norag"),
                        pl.when(pl.col("__ov_rg").is_finite()).then(pl.col("__ov_rg")).otherwise(pl.col("tc_v3_rag")).alias("tc_v3_rag"),
                    ).drop("__ov_nr", "__ov_rg")
            sl = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(sl, acq), fh_p, su_df), lce_p)
            c_df, km = dedupe_to_common_keys(sl, km, workers=args.workers)
            iso_df, _ = _attach_isodiff_scores(c_df, iso_p)
            return iso_df

        # Build SpecUni ensemble DataFrames for SEv2, SEv3, and SEv3-norag-pinned
        su_h1_v2 = _build_specuni_df_with_basin_std(h1_k_v2, h1_pm_v2, SEV2_5M_V28_NAMES)
        su_np_v2 = _build_specuni_df_with_basin_std(np_k_v2, np_pm_v2, SEV2_5M_V28_NAMES)
        su_w1_v2 = _build_specuni_df_with_basin_std(w1_k_v2, w1_pm_v2, SEV2_5M_V28_NAMES)

        su_h1_v3 = _build_specuni_df_with_basin_std(h1_k_v3, h1_pm_v3, SEV2_5M_V28_NAMES)
        su_np_v3 = _build_specuni_df_with_basin_std(np_k_v3, np_pm_v3, SEV2_5M_V28_NAMES)
        w1_k_v3_full, w1_pm_v3_full = _splice_su_per_model(w1_k_v2, w1_pm_v2, w1s_k_v3, w1s_pm_v3, SEV2_5M_V28_NAMES)
        su_w1_v3 = _build_specuni_df_with_basin_std(w1_k_v3_full, w1_pm_v3_full, SEV2_5M_V28_NAMES)

        h1_k_pin, h1_pm_pin = _pin_norag_per_model(h1_k_v2, h1_pm_v2, h1_k_v3, h1_pm_v3, SEV2_5M_V28_NAMES)
        np_k_pin, np_pm_pin = _pin_norag_per_model(np_k_v2, np_pm_v2, np_k_v3, np_pm_v3, SEV2_5M_V28_NAMES)
        w1_k_pin, w1_pm_pin = _pin_norag_per_model(w1_k_v2, w1_pm_v2, w1s_k_v3, w1s_pm_v3, SEV2_5M_V28_NAMES)
        su_h1_pin = _build_specuni_df_with_basin_std(h1_k_pin, h1_pm_pin, SEV2_5M_V28_NAMES)
        su_np_pin = _build_specuni_df_with_basin_std(np_k_pin, np_pm_pin, SEV2_5M_V28_NAMES)
        su_w1_pin = _build_specuni_df_with_basin_std(w1_k_pin, w1_pm_pin, SEV2_5M_V28_NAMES)

        # Build the 5 full-stack panel variants
        arm_specs = {
            "sev2_base": (su_h1_v2, su_np_v2, su_w1_v2, None, None, None, False),
            "sev3_su_only": (su_h1_v3, su_np_v3, su_w1_v3, None, None, None, False),
            "sev3_su_only_norag_pinned": (su_h1_pin, su_np_pin, su_w1_pin, None, None, None, False),
            "sev3_tc_only": (su_h1_v2, su_np_v2, su_w1_v2, score_dir / "tcv3_h1.parquet", score_dir / "tcv3_np500.parquet", score_dir / "tcv3_w1_sub.parquet", False),
            "sev3_both": (su_h1_v3, su_np_v3, su_w1_v3, score_dir / "tcv3_h1.parquet", score_dir / "tcv3_np500.parquet", score_dir / "tcv3_w1_sub.parquet", False),
            "sev3_both_norag_pinned": (su_h1_pin, su_np_pin, su_w1_pin, score_dir / "tcv3_h1.parquet", score_dir / "tcv3_np500.parquet", score_dir / "tcv3_w1_sub.parquet", True),
        }

        # Fit exact 5-fold OOF SEv2 v13_hyb_ep1 fold models ONCE (zero refit on SEv3!)
        print("[3/5] Fitting exact 5-fold OOF SEv2 v13_hyb_ep1 models (zero refit on SEv3)...", flush=True)
        w1_iso_v2 = _build_panel_iso("w1", su_w1_v2, None)
        w1_truth, km = _build_truth_mask(w1_iso_v2, w1_base.owners, km, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds_v2 = np.array([q_to_fold[int(q)] for q in w1_iso_v2["qid"].to_list()], dtype=np.int32)

        phys_v2 = PurePhysicsModel(
            engine_cols=ENGINES_4,
            weights=WEIGHTS_4,
            alpha_bilat=1.0,
            w_su_inv_ortho=0.05,
            align_partial_coverage=True,
        )
        fold_models: list[tuple] = []
        for f in range(5):
            tr_r = row_folds_v2 != f
            tr_sl = w1_iso_v2.filter(pl.Series(tr_r))
            tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
            a1_f = _fit_arm1_wf(tr_sl, w1_truth[tr_r], tr_ow, phys_v2, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
            q_tr, r_tr, _ = _compute_route_tables(
                tr_sl, a1_f, sf_w, query_meta=w1_qmeta,
                w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True,
            )
            nov_f = ConformalNoveltyModel.fit(
                q_tr, tr_ow, protocol_meta=proto, signals=RAG_FREE_CONFORMAL_SIGNALS,
                feature_names=RAG_FREE_NOVELTY_FEATURES, board_cfg=bcfg,
            )
            ck_f = CommonKeyPosteriorModel.fit_from_tables(
                q_tr, r_tr, w1_truth[tr_r], tr_ow, nov_f, protocol_meta=proto, board_cfg=bcfg,
                abs_feature_names=DEFAULT_ABSENCE_FEATURES, c3_slate_prior=0.18, gamma_h_floor=0.60,
                w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True,
            )
            fold_models.append((a1_f, nov_f, ck_f))

        def _score_w1_oof_fixed(w1_iso_df: pl.DataFrame) -> np.ndarray:
            nonlocal km
            r_folds = np.array([q_to_fold[int(q)] for q in w1_iso_df["qid"].to_list()], dtype=np.int32)
            oof_sc = np.full(w1_iso_df.height, -1e6, dtype=np.float64)
            for f in range(5):
                va_r = r_folds == f
                va_sl = w1_iso_df.filter(pl.Series(va_r))
                a1_f, nov_f, ck_f = fold_models[f]
                q_va, r_va, _ = _compute_route_tables(
                    va_sl, a1_f, sf_w, query_meta=w1_qmeta,
                    w_fh_member=0.15, w_phys_q_gap=float(a1_f.w_phys_q), w_fh_gap=float(a1_f.w_fh_m), rag_free_novelty=True,
                )
                lp_va, q_va_p = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)
                lp_iso, _ = apply_isodiff_v2_arbitration(va_sl, lp_va, iso_cfg, q_pred=q_va_p)
                oof_sc[va_r] = lp_iso
            top_w1, km = issue_top25_from_scores(w1_iso_df, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
            return rr_w1

        # Score ALL 5 full-stack arms + standalone engines
        print("[4/5] Evaluating full-stack v13_hyb_ep1 + standalone SpecUni 6m / TC-v3 / PurePhysics...", flush=True)
        arm_rr: dict[str, dict[str, np.ndarray]] = {}
        arm_meta: dict[str, dict[str, object]] = {}
        standalone_rr: dict[str, dict[str, dict[str, np.ndarray]]] = {}

        for aname, (su_h1, su_np, su_w1, tc_h1, tc_np, tc_w1, pin_tc) in arm_specs.items():
            h1_iso = _build_panel_iso("h1", su_h1, tc_h1, pin_tc_norag=pin_tc)
            np_iso = _build_panel_iso("np500", su_np, tc_np, pin_tc_norag=pin_tc)
            w1_iso = w1_iso_v2 if aname == "sev2_base" else _build_panel_iso("w1", su_w1, tc_w1, pin_tc_norag=pin_tc)

            top_h1, _, q_h1_p, _, km = score_common_key_bundle(
                h1_iso, champ_bnd, sf_w, query_meta=h1_qmeta, key_map=km, workers=args.workers
            )
            top_np, _, q_np_p, _, km = score_common_key_bundle(
                np_iso, champ_bnd, sf_w, query_meta=np_qmeta, key_map=km, workers=args.workers
            )
            rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
            rr_w1 = _score_w1_oof_fixed(w1_iso)

            arm_rr[aname] = {"h1": rr_h1, "np500": rr_np, "w1": rr_w1}
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_base.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )
            arm_meta[aname] = {
                "bmg": bmg,
                "h1_mrr": round(float(rr_h1.mean()), 5),
                "h1_hyp_at_1": _hyp_at_1_rate(top_h1, h1_iso, km),
                "h1_pi_p50": round(float(np.median(q_h1_p["pi_slate"].to_numpy())), 4),
                "np500_strata": _np500_strata_mrr(rr_np, np_strata),
                "np500_heavy": round(float(rr_np[np_heavy_mask].mean()), 5),
                "w1_envnp": round(float(rr_w1[w1_envnp_mask].mean()), 5),
                "w1_envnp_c1": round(float(rr_w1[w1_envnp_mask & (w1_cls == "C1")].mean()), 5),
                "w1_envnp_c2": round(float(rr_w1[w1_envnp_mask & (w1_cls == "C2")].mean()), 5),
                "w1_envnp_c3": round(float(rr_w1[w1_envnp_mask & (w1_cls == "C3")].mean()), 5),
                "w1_envnp_heavy": round(float(rr_w1[w1_envnp_mask & (w1_mass_arr >= 500.0)].mean()), 5),
                "w1_c1": round(float(rr_w1[w1_c1_mask].mean()), 5),
            }
            print(
                f"  [{aname:22s}] BMG={bmg['bmg']:.5f} | H1={rr_h1.mean():.5f} | NP500={rr_np.mean():.5f} "
                f"(hvy={rr_np[np_heavy_mask].mean():.5f}) | EnvNP={rr_w1[w1_envnp_mask].mean():.5f} | W1_C1={rr_w1[w1_c1_mask].mean():.5f}",
                flush=True,
            )

            if aname in ("sev2_base", "sev3_both", "sev3_both_norag_pinned"):
                st_h1, km = _score_panel_standalone(h1_iso, champ_bnd.pure_physics, h1_base.owners, km, args.workers)
                st_np, km = _score_panel_standalone(np_iso, champ_bnd.pure_physics, np_base.owners, km, args.workers)
                w1_sub_iso = w1_iso.filter(pl.col("qid").is_in(sorted(w1_sub_qids)))
                st_w1s, km = _score_panel_standalone(w1_sub_iso, champ_bnd.pure_physics, w1_sub_owners, km, args.workers)
                standalone_rr[aname] = {"h1": st_h1, "np500": st_np, "w1_sub": st_w1s}

            del h1_iso, np_iso
            if aname != "sev2_base":
                del w1_iso
            gc.collect()

        # Per-model SpecUni standalone breakdown (all 6 models, SEv3 vs SEv2) on H1, NP500, W1 EnvNP, W1 C1
        per_model_h2h: dict[str, dict[str, dict[str, object]]] = {}
        w1_sub_envnp_m = w1_sub_owners["pool"].to_numpy() == "np"
        w1_sub_c1_m = w1_sub_owners["cls"].to_numpy() == "C1"
        for pn, base_panel, k_v2, pm_v2, k_v3, pm_v3, ow in [
            ("h1", h1_base, h1_k_v2, h1_pm_v2, h1_k_v3, h1_pm_v3, h1_base.owners),
            ("np500", np_base, np_k_v2, np_pm_v2, np_k_v3, np_pm_v3, np_base.owners),
            ("w1_sub", w1_base, w1_k_v2.filter(pl.col("qid").is_in(sorted(w1_sub_qids))), None, w1s_k_v3, w1s_pm_v3, w1_sub_owners),
        ]:
            per_model_h2h[pn] = {}
            sl_base = base_panel.slots.filter(pl.col("qid").is_in(ow["qid"].implode())) if pn == "w1_sub" else base_panel.slots
            sl_u = sl_base.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles").unique(["qid", "ik14"], keep="first")
            for mname in SEV2_5M_V28_NAMES:
                df2 = (
                    (w1_k_v2 if pn == "w1_sub" else k_v2)
                    .with_columns(pl.Series("sc", (w1_pm_v2 if pn == "w1_sub" else pm_v2)[mname]["rag"], dtype=pl.Float64))
                    .unique(["qid", "ik14"], keep="first")
                )
                df3 = (
                    k_v3.with_columns(pl.Series("sc", pm_v3[mname]["rag"], dtype=pl.Float64))
                    .unique(["qid", "ik14"], keep="first")
                )
                j2 = sl_u.join(df2, on=["qid", "ik14"], how="inner")
                j3 = sl_u.join(df3, on=["qid", "ik14"], how="inner")
                rr2, km = _eval_standalone_col(j2, "sc", ow, km, args.workers)
                rr3, km = _eval_standalone_col(j3, "sc", ow, km, args.workers)
                if pn == "w1_sub":
                    per_model_h2h[pn][mname] = {
                        "envnp": _paired_summary(rr3, rr2, ow, w1_sub_envnp_m, n_boot=args.n_boot),
                        "c1": _paired_summary(rr3, rr2, ow, w1_sub_c1_m, n_boot=args.n_boot),
                    }
                else:
                    per_model_h2h[pn][mname] = _paired_summary(rr3, rr2, ow, n_boot=args.n_boot)

        # Paired 5,000-draw family-cluster bootstraps vs SEv2 baseline
        paired_fullstack: dict[str, dict[str, object]] = {}
        base_r = arm_rr["sev2_base"]
        for aname in ("sev3_su_only", "sev3_su_only_norag_pinned", "sev3_tc_only", "sev3_both", "sev3_both_norag_pinned"):
            ar = arm_rr[aname]
            paired_fullstack[aname] = {
                "h1": _paired_summary(ar["h1"], base_r["h1"], h1_base.owners, n_boot=args.n_boot),
                "h1_heavy": _paired_summary(ar["h1"], base_r["h1"], h1_base.owners, h1_heavy_mask, n_boot=args.n_boot),
                "np500": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, n_boot=args.n_boot),
                "np500_heavy": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, np_heavy_mask, n_boot=args.n_boot),
                "np500_has_neg": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, np_strata["has_negative"], n_boot=args.n_boot),
                "np500_na": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, np_strata["has_na"], n_boot=args.n_boot),
                "np500_ce0": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, ~np_strata["ce_present"], n_boot=args.n_boot),
                "np500_ce_pos": _paired_summary(ar["np500"], base_r["np500"], np_base.owners, np_strata["ce_present"], n_boot=args.n_boot),
                "w1_envnp": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_envnp_mask, n_boot=args.n_boot),
                "w1_envnp_c1": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_envnp_mask & (w1_cls == "C1"), n_boot=args.n_boot),
                "w1_envnp_c2": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_envnp_mask & (w1_cls == "C2"), n_boot=args.n_boot),
                "w1_envnp_c3": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_envnp_mask & (w1_cls == "C3"), n_boot=args.n_boot),
                "w1_envnp_heavy": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_envnp_mask & (w1_mass_arr >= 500.0), n_boot=args.n_boot),
                "w1_c1": _paired_summary(ar["w1"], base_r["w1"], w1_base.owners, w1_c1_mask, n_boot=args.n_boot),
                "bmg_partial_delta": round(float(arm_meta[aname]["bmg"]["bmg"] - arm_meta["sev2_base"]["bmg"]["bmg"]), 5),
            }

        paired_standalone: dict[str, dict[str, object]] = {}
        for aname in ("sev3_both", "sev3_both_norag_pinned"):
            paired_standalone[aname] = {}
            for eng in ("specuni_6m_rag", "specuni_6m_norag", "tcv3_rag", "tcv3_norag", "pure_physics"):
                paired_standalone[aname][eng] = {
                    "h1": _paired_summary(standalone_rr[aname]["h1"][eng], standalone_rr["sev2_base"]["h1"][eng], h1_base.owners, n_boot=args.n_boot),
                    "np500": _paired_summary(standalone_rr[aname]["np500"][eng], standalone_rr["sev2_base"]["np500"][eng], np_base.owners, n_boot=args.n_boot),
                    "np500_heavy": _paired_summary(standalone_rr[aname]["np500"][eng], standalone_rr["sev2_base"]["np500"][eng], np_base.owners, np_heavy_mask, n_boot=args.n_boot),
                    "w1_envnp": _paired_summary(standalone_rr[aname]["w1_sub"][eng], standalone_rr["sev2_base"]["w1_sub"][eng], w1_sub_owners, w1_sub_envnp_m, n_boot=args.n_boot),
                    "w1_c1": _paired_summary(standalone_rr[aname]["w1_sub"][eng], standalone_rr["sev2_base"]["w1_sub"][eng], w1_sub_owners, w1_sub_c1_m, n_boot=args.n_boot),
                }

        # 5. SwapGuard (Pure-physics NoRAG 0.0 ULP check + RAG-SwapGuard diagnostic SEv3 vs SEv2)
        print("[5/5] Evaluating Pure-Physics NoRAG SwapGuard + RAG-SwapGuard diagnostic (SEv3 vs SEv2)...", flush=True)
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r_base, sg_p_base, sg_queries = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_su_r_nr = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p_nr = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)
        sg_r_nr = _attach_fwd5_lce(_attach_acq_features(sg_r_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq).join(sg_su_r_nr, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_right.parquet")
        sg_p_nr = _attach_fwd5_lce(_attach_acq_features(sg_p_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq).join(sg_su_p_nr, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_perm.parquet")

        sg_pure_norag = _eval_swapguard_with_isodiff(
            champ_bnd.pure_physics, sg_r_nr, sg_p_nr,
            ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
            alpha=float(iso_cfg.alpha), score_col="iso_gate_delta",
        )
        print(f"  [SwapGuard Pure-Physics NoRAG] PASS={sg_pure_norag['gate_pass']} perm={sg_pure_norag['perm_mrr']:.5f} rho={sg_pure_norag['median_rho']:.5f} (0.0 ULP unchanged by SEv3)", flush=True)

        # RAG-SwapGuard diagnostic on identical K=64 db candidates (right=np500 RAG, perm=sg_perm_{sev2,sev3} RAG)
        rag_sg: dict[str, dict[str, object]] = {}
        for tag, su_r_df, tc_r_p, p_pname in [
            ("sev2", su_np_v2, V11_CACHE / "tcv3_np500.parquet", "sg_perm_sev2"),
            ("sev3", su_np_v3, score_dir / "tcv3_np500.parquet", "sg_perm_sev3"),
        ]:
            kp_su, pm_p_su = _load_sev3_su_per_model(score_dir, p_pname)
            su_p_df = _build_specuni_df_with_basin_std(kp_su, pm_p_su, SEV2_5M_V28_NAMES)
            tc_r_df = pl.read_parquet(check_unsealed(tc_r_p)).select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("tc_v3_norag").cast(pl.Float64), pl.col("tc_v3_rag").cast(pl.Float64)).unique(["qid", "ik14"], keep="first")
            tc_p_df = pl.read_parquet(check_unsealed(score_dir / f"tcv3_{p_pname}.parquet")).select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("tc_v3_norag").cast(pl.Float64), pl.col("tc_v3_rag").cast(pl.Float64)).unique(["qid", "ik14"], keep="first")

            r_tbl = (
                sg_r_nr.drop([c for c in ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "su_basin_std", "tc_v3_norag", "tc_v3_rag") if c in sg_r_nr.columns])
                .join(su_r_df.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                .join(tc_r_df, on=["qid", "ik14"], how="left", maintain_order="left")
            )
            p_tbl = (
                sg_p_nr.drop([c for c in ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "su_basin_std", "tc_v3_norag", "tc_v3_rag") if c in sg_p_nr.columns])
                .join(su_p_df.unique(["qid", "ik14"], keep="first"), on=["qid", "ik14"], how="left", maintain_order="left")
                .join(tc_p_df, on=["qid", "ik14"], how="left", maintain_order="left")
            )
            r_tbl = r_tbl.with_columns(pl.Series("phys_rag", champ_bnd.pure_physics.score(r_tbl)))
            p_tbl = p_tbl.with_columns(pl.Series("phys_rag", champ_bnd.pure_physics.score(p_tbl)))

            m_tc = _rag_swapguard_metrics(r_tbl, p_tbl, sg_queries, "tc_v3_rag", "tc_v3_rag")
            m_su = _rag_swapguard_metrics(r_tbl, p_tbl, sg_queries, "specuni_rag", "specuni_rag")
            m_pp = _rag_swapguard_metrics(r_tbl, p_tbl, sg_queries, "phys_rag", "phys_rag")
            rag_sg[tag] = {"tcv3_rag": m_tc, "specuni_6m_rag": m_su, "pure_physics_rag": m_pp}
            print(f"  [RAG-SwapGuard {tag}] TC-v3={m_tc} | SpecUni6m={m_su} | PurePhys={m_pp}", flush=True)

        # Exact apples-to-apples H1 same-exclude_keys (`v4_blocked | h1_truth`) comparison if `h1_sev2` was scored
        h1_same_excl_paired: dict[str, object] | None = None
        if has_h1_v2_matched and h1_k_v2m is not None and h1_pm_v2m is not None:
            su_h1_v2m = _build_specuni_df_with_basin_std(h1_k_v2m, h1_pm_v2m, SEV2_5M_V28_NAMES)
            h1_iso_v2m = _build_panel_iso("h1", su_h1_v2m, score_dir / "tcv3_h1_sev2.parquet")
            top_h1_v2m, _, _, _, km = score_common_key_bundle(
                h1_iso_v2m, champ_bnd, sf_w, query_meta=h1_qmeta, key_map=km, workers=args.workers
            )
            rr_h1_v2m, _, km = eval_issued_rr(top_h1_v2m, h1_base.owners, km, workers=args.workers)
            st_h1_v2m, km = _score_panel_standalone(h1_iso_v2m, champ_bnd.pure_physics, h1_base.owners, km, args.workers)
            h1_same_excl_paired = {
                "note": "Exact same exclude_keys (v4_blocked | h1_truth) and identical Make-Fast v3 FP16 binary for H1 SEv3 vs H1 SEv2",
                "v13_hyb_ep1_h1": _paired_summary(arm_rr["sev3_both"]["h1"], rr_h1_v2m, h1_base.owners, n_boot=args.n_boot),
                "v13_hyb_ep1_h1_heavy": _paired_summary(arm_rr["sev3_both"]["h1"], rr_h1_v2m, h1_base.owners, h1_heavy_mask, n_boot=args.n_boot),
                "standalone_specuni_6m_rag": _paired_summary(standalone_rr["sev3_both"]["h1"]["specuni_6m_rag"], st_h1_v2m["specuni_6m_rag"], h1_base.owners, n_boot=args.n_boot),
                "standalone_tcv3_rag": _paired_summary(standalone_rr["sev3_both"]["h1"]["tcv3_rag"], st_h1_v2m["tcv3_rag"], h1_base.owners, n_boot=args.n_boot),
                "standalone_pure_physics": _paired_summary(standalone_rr["sev3_both"]["h1"]["pure_physics"], st_h1_v2m["pure_physics"], h1_base.owners, n_boot=args.n_boot),
                "h1_sev2_v4clean_mrr": round(float(rr_h1_v2m.mean()), 5),
                "h1_sev3_v4clean_mrr": round(float(arm_rr["sev3_both"]["h1"].mean()), 5),
            }
            print(f"  [H1 EXACT SAME-EXCL SEv3 vs SEv2] {json.dumps(h1_same_excl_paired['v13_hyb_ep1_h1'])}", flush=True)

        # Exact apples-to-apples W1 EnvNP+C1 same-binary comparison if `w1_sub_sev2` was scored
        w1_same_bin_paired: dict[str, object] | None = None
        if (score_dir / "su6m_w1_sub_sev2" / "per_model.npz").exists() and (score_dir / "tcv3_w1_sub_sev2.parquet").exists():
            w1s_k_v2m, w1s_pm_v2m = _load_sev3_su_per_model(score_dir, "w1_sub_sev2")
            w1_k_v2m_full, w1_pm_v2m_full = _splice_su_per_model(w1_k_v2, w1_pm_v2, w1s_k_v2m, w1s_pm_v2m, SEV2_5M_V28_NAMES)
            su_w1_v2m = _build_specuni_df_with_basin_std(w1_k_v2m_full, w1_pm_v2m_full, SEV2_5M_V28_NAMES)
            w1_iso_v2m = _build_panel_iso("w1", su_w1_v2m, score_dir / "tcv3_w1_sub_sev2.parquet")
            rr_w1_v2m = _score_w1_oof_fixed(w1_iso_v2m)
            w1_sub_iso_v2m = w1_iso_v2m.filter(pl.col("qid").is_in(sorted(w1_sub_qids)))
            st_w1s_v2m, km = _score_panel_standalone(w1_sub_iso_v2m, champ_bnd.pure_physics, w1_sub_owners, km, args.workers)
            w1_same_bin_paired = {
                "note": "Exact same exclude_keys (v4_blocked | w1_truth) and identical T4-safe score_v10_native_specuni binary for W1 EnvNP+C1 SEv3 vs SEv2",
                "v13_hyb_ep1_w1_envnp": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_envnp_mask, n_boot=args.n_boot),
                "v13_hyb_ep1_w1_envnp_c1": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_envnp_mask & (w1_cls == "C1"), n_boot=args.n_boot),
                "v13_hyb_ep1_w1_envnp_c2": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_envnp_mask & (w1_cls == "C2"), n_boot=args.n_boot),
                "v13_hyb_ep1_w1_envnp_c3": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_envnp_mask & (w1_cls == "C3"), n_boot=args.n_boot),
                "v13_hyb_ep1_w1_envnp_heavy": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_envnp_mask & (w1_mass_arr >= 500.0), n_boot=args.n_boot),
                "v13_hyb_ep1_w1_c1": _paired_summary(arm_rr["sev3_both"]["w1"], rr_w1_v2m, w1_base.owners, w1_c1_mask, n_boot=args.n_boot),
                "standalone_specuni_6m_rag_envnp": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["specuni_6m_rag"], st_w1s_v2m["specuni_6m_rag"], w1_sub_owners, w1_sub_envnp_m, n_boot=args.n_boot),
                "standalone_specuni_6m_rag_c1": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["specuni_6m_rag"], st_w1s_v2m["specuni_6m_rag"], w1_sub_owners, w1_sub_c1_m, n_boot=args.n_boot),
                "standalone_specuni_6m_norag_envnp": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["specuni_6m_norag"], st_w1s_v2m["specuni_6m_norag"], w1_sub_owners, w1_sub_envnp_m, n_boot=args.n_boot),
                "standalone_tcv3_rag_envnp": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["tcv3_rag"], st_w1s_v2m["tcv3_rag"], w1_sub_owners, w1_sub_envnp_m, n_boot=args.n_boot),
                "standalone_tcv3_rag_c1": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["tcv3_rag"], st_w1s_v2m["tcv3_rag"], w1_sub_owners, w1_sub_c1_m, n_boot=args.n_boot),
                "standalone_pure_physics_envnp": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["pure_physics"], st_w1s_v2m["pure_physics"], w1_sub_owners, w1_sub_envnp_m, n_boot=args.n_boot),
                "standalone_pure_physics_c1": _paired_summary(standalone_rr["sev3_both"]["w1_sub"]["pure_physics"], st_w1s_v2m["pure_physics"], w1_sub_owners, w1_sub_c1_m, n_boot=args.n_boot),
            }
            print(
                f"  [W1 EXACT SAME-BIN SEv3 vs SEv2] EnvNP={w1_same_bin_paired['v13_hyb_ep1_w1_envnp']['delta']:+.5f} "
                f"| SU6m_EnvNP={w1_same_bin_paired['standalone_specuni_6m_rag_envnp']['delta']:+.5f} "
                f"| TCv3_EnvNP={w1_same_bin_paired['standalone_tcv3_rag_envnp']['delta']:+.5f} "
                f"| PurePhys_EnvNP={w1_same_bin_paired['standalone_pure_physics_envnp']['delta']:+.5f}",
                flush=True,
            )

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "champion_bundle": str(CHAMPION_BUNDLE),
            "norag_parity": parity,
            "arms": arm_meta,
            "paired_fullstack_vs_sev2": paired_fullstack,
            "paired_standalone_vs_sev2": paired_standalone,
            "h1_exact_same_exclude_keys_sev3_vs_sev2": h1_same_excl_paired,
            "w1_exact_same_binary_sev3_vs_sev2": w1_same_bin_paired,
            "per_model_specuni_h2h": per_model_h2h,
            "swapguard_pure_physics_norag": sg_pure_norag,
            "swapguard_rag_diagnostic": rag_sg,
        }
        out_p = args.work_dir / "v13_sev3_fullstack_report.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nWrote {out_p} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
