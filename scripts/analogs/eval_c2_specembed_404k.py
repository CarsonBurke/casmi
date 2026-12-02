"""Evaluate `C2-SpecEmbed-404k` (`q_se404`) standalone, on SwapGuard, and inside `v10-Native`.

Strictly unsealed panels ONLY (`H1` 154q, `NP500` 500q, `SwapGuard` NP500-k64).
NEVER touches sealed `H2`. ZERO NIST, ZERO `pc_sids`, ZERO LightGBM/`s2`/`e0`/`Fwd`,
strict V4 zero-exposure (`v4_leak_check == 0`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.analogs_c2 import (  # noqa: E402
    load_flash_c2_donors,
    merge_se_flash_donors,
    retrieve_specembed_c2_donors,
    score_c2_tanimoto,
)
from casmi.chem import morgan_cache, pack_morgan  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
)
from casmi.v10_native.serve import (  # noqa: E402
    V10NativeDecisionParams,
    _z_col,
)


def _fast_mrr25_from_slate(
    qids: np.ndarray,
    is_true: np.ndarray,
    scores: np.ndarray,
    n_total_q: int,
) -> dict:
    """Vectorized exact MRR@25 / Top-1 / Top-5 / Recall@25 on unique-(qid, metric_key) slate (< 1 ms)."""
    sc = np.where(np.isfinite(scores), scores, -1e9)
    order = np.lexsort((-sc, qids))
    q_ord = qids[order]
    t_ord = is_true[order]
    starts = np.flatnonzero(np.r_[True, q_ord[1:] != q_ord[:-1]])
    ends = np.r_[starts[1:], len(q_ord)]
    rr_sum = 0.0
    t1 = 0
    t5 = 0
    r25 = 0
    for a, b in zip(starts, ends, strict=True):
        seg = t_ord[a : min(b, a + 25)]
        hits = np.flatnonzero(seg)
        if hits.size > 0:
            rk = int(hits[0]) + 1
            rr_sum += 1.0 / rk
            r25 += 1
            if rk == 1:
                t1 += 1
            if rk <= 5:
                t5 += 1
    denom = float(max(1, n_total_q))
    return {
        "mrr25": round(rr_sum / denom, 5),
        "top1": round(t1 / denom, 5),
        "top5": round(t5 / denom, 5),
        "recall25": round(r25 / denom, 5),
        "finite_frac": round(float(np.isfinite(scores).mean()), 5),
    }


def _build_slate_truth_mask(slate: pl.DataFrame, owners: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(qids, is_true_bool, n_total_q)` aligned 1:1 with `slate` (unique metric_key per qid)."""
    joined = slate.select("qid", "metric_key").join(
        owners.select(pl.col("qid").cast(pl.Int64), "truth_key"),
        on="qid",
        how="left",
        maintain_order="left",
    )
    is_true = (joined["metric_key"] == joined["truth_key"]).fill_null(False).to_numpy()
    return slate["qid"].cast(pl.Int64).to_numpy(), is_true, int(owners.height)


def _precompute_fps(slate: pl.DataFrame, donors: pl.DataFrame, workers: int) -> tuple[np.ndarray, np.ndarray]:
    fps = morgan_cache()
    d_sorted = donors.sort(["qid", "sim", "key"], descending=[False, True, False])
    c_smi = slate["smiles"].cast(pl.String)
    d_smi = d_sorted["smiles"].cast(pl.String)
    all_uniq = pl.concat([c_smi, d_smi]).drop_nulls().unique()
    uniq_rows = fps.rows(all_uniq, workers=workers)
    idx, _, off = fps.arrays()
    uniq_fp = pack_morgan(idx, off, uniq_rows)
    smi_to_i = {s: i for i, s in enumerate(all_uniq.to_list())}
    zero_fp = np.zeros((1, uniq_fp.shape[1]), dtype=np.uint64)
    fp_table = np.vstack([uniq_fp, zero_fp])
    miss = uniq_fp.shape[0]
    c_idx = np.fromiter((smi_to_i.get(s, miss) for s in c_smi.to_list()), dtype=np.int64, count=slate.height)
    d_idx = np.fromiter((smi_to_i.get(s, miss) for s in d_smi.to_list()), dtype=np.int64, count=d_sorted.height)
    return fp_table[c_idx], fp_table[d_idx]


def _precompute_v10_base(scored_slate: pl.DataFrame, p: V10NativeDecisionParams) -> dict:
    """Precompute fixed `v10-Native` decision-layer arrays so each sweep takes < 1 ms."""
    from casmi.v10_native.serve import _sigmoid, sanitize_v10_slots

    clean = sanitize_v10_slots(scored_slate, context="c2-se404-eval")
    z_su = _z_col(clean, "specuni_rag", ("qid", "hyp"), clip_val=5.0)
    z_q = _z_col(clean, "q", ("qid",), clip_val=p.z_q_clip, null_z=p.z_q_null)
    z_pmi = _z_col(clean, "pmi", ("qid",), clip_val=p.z_q_clip, null_z=p.z_q_null)

    q_expr = pl.when(pl.col("q").is_finite()).then(pl.col("q").cast(pl.Float64)).otherwise(None)
    pmi_expr = pl.when(pl.col("pmi").is_finite()).then(pl.col("pmi").cast(pl.Float64)).otherwise(None)
    rel_df = clean.select(
        "qid",
        pl.col("specuni_rag").cast(pl.Float64).alias("__su"),
        q_expr.alias("__q"),
        pmi_expr.alias("__pmi"),
    ).group_by("qid").agg(
        pmi_med=(pl.col("__pmi").median().fill_null(0.0) / 5.0).clip(-3.0, 3.0),
        pmi_max=(pl.col("__pmi").max().fill_null(0.0) / 8.0).clip(-3.0, 3.0),
        corr_su_q=pl.corr("__su", "__q").fill_null(0.0).fill_nan(0.0).clip(-1.0, 1.0),
        q_max=((pl.col("__q").max().fill_null(-10.0) + 10.0) / 10.0).clip(-3.0, 3.0),
    )
    r_aligned = clean.select("qid").join(rel_df, on="qid", how="left", maintain_order="left")
    R_mat = np.column_stack([
        r_aligned["pmi_med"].fill_null(0.0).fill_nan(0.0).to_numpy(),
        r_aligned["pmi_max"].fill_null(0.0).fill_nan(0.0).to_numpy(),
        r_aligned["corr_su_q"].fill_null(0.0).fill_nan(0.0).to_numpy(),
        r_aligned["q_max"].fill_null(0.0).fill_nan(0.0).to_numpy(),
    ])
    g_c2 = _sigmoid(p.gate_bias + R_mat @ np.asarray(p.gate_weights, dtype=np.float64))
    w_c2 = p.w_c2_lo + (p.w_c2_hi - p.w_c2_lo) * g_c2
    c2_sig = p.alpha_q * z_q + (1.0 - p.alpha_q) * z_pmi

    f0_v = pl.when(pl.col("f0").is_finite()).then(pl.col("f0").cast(pl.Float64)).otherwise(None)
    f0_gap = clean.select(((f0_v - f0_v.max().over("qid")) / 5.0).clip(-4.0, 0.0).fill_null(0.0).fill_nan(0.0)).to_series().to_numpy()
    hyp_mask = clean["hyp"].to_numpy().astype(bool)
    z_a = _z_col(clean, "a", ("qid",), clip_val=4.0)
    a_term = np.where(hyp_mask, p.w_a_hyp * z_a, 0.0)

    u_base = z_su + w_c2 * c2_sig + p.w_f0 * f0_gap + a_term
    return {
        "clean": clean,
        "u_base": u_base,
        "u_no_c2": z_su + p.w_f0 * f0_gap + a_term,
        "hyp_mask": hyp_mask,
        "qids": clean["qid"].to_numpy(),
        "su": clean["specuni_rag"].to_numpy().astype(np.float64),
        "pa": clean["specuni_p_absent"].to_numpy().astype(np.float64),
        "f0": clean.select(f0_v).to_series().to_numpy(),
        "p": p,
    }


def _eval_v10_fast(base: dict, extra_u: np.ndarray, is_true: np.ndarray, n_total_q: int, *, replace_c2: bool = False) -> dict:
    """Exact mirror of `allocate_v10_native_slots` in < 2 ms."""
    from casmi.v10_native.serve import _log_softmax_per_group, _sigmoid

    p: V10NativeDecisionParams = base["p"]
    hyp_mask: np.ndarray = base["hyp_mask"]
    m_mask = ~hyp_mask
    qids: np.ndarray = base["qids"]
    u = (base["u_no_c2"] if replace_c2 else base["u_base"]) + extra_u
    n = len(u)

    log_p = np.full(n, -1e9, dtype=np.float64)
    if m_mask.any():
        log_p[m_mask] = _log_softmax_per_group(u[m_mask], qids[m_mask], p.tau_m)
    if hyp_mask.any():
        log_p[hyp_mask] = _log_softmax_per_group(u[hyp_mask], qids[hyp_mask], p.tau_h)

    # Exact per-query pi(q)
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    starts = np.flatnonzero(np.r_[True, q_ord[1:] != q_ord[:-1]])
    ends = np.r_[starts[1:], n]
    ch_prior = np.zeros(n, dtype=np.float64)
    su = base["su"]
    pa = base["pa"]
    f0 = base["f0"]
    for a, b in zip(starts, ends, strict=True):
        idx = order[a:b]
        hm = hyp_mask[idx]
        mm = ~hm
        if not (hm.any() and mm.any()):
            continue
        su_i = su[idx]
        sd = float(np.std(su_i, ddof=1)) if len(su_i) > 1 else 1.0
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
        pabs_c = float(np.clip(pa[idx[0]], 0.0, 1.0)) - 0.5
        m_idx = idx[mm]
        h_idx = idx[hm]
        m_ord = np.argsort(-u[m_idx])
        h_ord = np.argsort(-u[h_idx])
        m1 = m_idx[m_ord[0]]
        m2 = m_idx[m_ord[1]] if len(m_ord) > 1 else m1
        h1 = h_idx[h_ord[0]]
        su_hm_adv = float(np.clip((su[h1] - su[m1]) / sd, -3.0, 3.0))
        su_m1_margin = float(np.clip((su[m1] - su[m2]) / sd, 0.0, 4.0)) if len(m_ord) > 1 else 0.0
        f0_gap = (
            float(np.clip((f0[h1] - f0[m1]) / 5.0, -3.0, 3.0))
            if (np.isfinite(f0[h1]) and np.isfinite(f0[m1]))
            else 0.0
        )
        pi_logit = (
            p.pi_bias
            + p.w_pabs * pabs_c
            + p.w_hm_adv * su_hm_adv
            - p.w_m1_margin * su_m1_margin
            + p.w_f0_hm * f0_gap
        )
        pi_q = float(np.clip(_sigmoid(np.array([pi_logit]))[0], p.pi_min, p.pi_max))
        ch_prior[m_idx] = np.log(1.0 - pi_q)
        ch_prior[h_idx] = np.log(pi_q)

    final_scores = ch_prior + log_p
    return _fast_mrr25_from_slate(qids, is_true, final_scores, n_total_q)


def _compute_swapguard(rt: pl.DataFrame, pm: pl.DataFrame, col: str) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a = g["sc_r"].to_numpy()
            b = g["sc_p"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 10 and np.std(a[ok]) > 1e-8 and np.std(b[ok]) > 1e-8:
                rhos.append(float(spearmanr(a[ok], b[ok]).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt.with_columns(pl.col(col).fill_nan(-1e9).fill_null(-1e9)), "qid", "is_true", col, 500)
    mrr_p = mrr25_denom(pm.with_columns(pl.col(col).fill_nan(-1e9).fill_null(-1e9)), "qid", "is_true", col, 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "n_rho_qids": len(rhos),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--runs-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    data = args.data_root.resolve()
    runs = args.runs_root.resolve()
    se_ckpt = check_unsealed(runs / "analogs/specembed_ann_v1/best.pt")
    se_idx = check_unsealed(data / "cache/specembed_ann_v1_library_gnps")
    gnps_dir = check_unsealed(data / "library_gnps")
    v4_blocked = set(
        pl.read_parquet(check_unsealed(data / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"), columns=["metric_key"])[
            "metric_key"
        ].to_list()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    results: dict = {"device": str(device), "panels": {}}

    with usage.Scope() as scope:
        # ------------------------------------------------------------------
        # 1. H1 (154q) & NP500 (500q) on cached v10-release rc1 scored slates
        # ------------------------------------------------------------------
        h1_panel = load_h1_panel(data, include_archived_plugins=False)
        np_panel = load_np500_panel(data, include_archived_plugins=False)

        panel_specs = [
            {
                "name": "h1",
                "owners": h1_panel.owners,
                "slate_p": data / "tmp/v10_release_rc1_20261201/unsealed_arms/h1/scored_slate.parquet",
                "q_p": data / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                "q_store": data / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
                "fl_hits": data / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
                "fl_ref": data / "tmp/lead/h1e2e/run/tree/data/corpus",
                "exclude_keys": v4_blocked | set(h1_panel.owners["truth_key"].to_list()),
            },
            {
                "name": "np500",
                "owners": np_panel.owners,
                "slate_p": data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/scored_slate.parquet",
                "q_p": data / "tmp/verifier_20261122/np500/table/queries.parquet",
                "q_store": data / "bench/np-series/input-v1/input/spectra_store",
                "fl_hits": data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/np500_v4_clean_hits.parquet",
                "fl_ref": data / "library",
                "exclude_keys": v4_blocked | set(np_panel.owners["truth_key"].to_list()),
            },
        ]

        for spec in panel_specs:
            pname = spec["name"]
            print(f"\n=== Evaluating {pname.upper()} ===", flush=True)
            slate = pl.read_parquet(check_unsealed(spec["slate_p"]))
            qdf = pl.read_parquet(check_unsealed(spec["q_p"]), columns=["qid", "spectra"]).with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            sel_qids = set(slate["qid"].unique().to_list())
            qdf = qdf.filter(pl.col("qid").is_in(sorted(sel_qids))).sort("qid")
            q_store = SpectrumStore(check_unsealed(spec["q_store"]))

            se128, se_tel = retrieve_specembed_c2_donors(
                qdf, q_store, se_ckpt, se_idx, gnps_dir, device, top_k=128, exclude_keys=spec["exclude_keys"], use_fp16=True
            )
            fl32 = load_flash_c2_donors(
                check_unsealed(spec["fl_hits"]),
                check_unsealed(spec["fl_ref"]),
                qids=sel_qids,
                exclude_keys=spec["exclude_keys"],
                top_k=32,
            )
            se64 = se128.group_by("qid", maintain_order=True).head(64)
            union_d = merge_se_flash_donors(se64, fl32, se_top=64, fl_top=32, flash_scale=0.85)

            # Precompute truth mask and v10 base once (< 1 ms per sweep!)
            sl_qids, sl_is_true, n_total_q = _build_slate_truth_mask(slate, spec["owners"])
            v10_base = _precompute_v10_base(slate, V10NativeDecisionParams())
            p_res: dict = {
                "se_retrieval": se_tel,
                "fl_donors": int(fl32.height),
                "fl_qids": int(fl32["qid"].n_unique()),
                "standalone": {},
                "v10_integration": {},
            }

            # Legacy writer q standalone & v10 baseline
            p_res["standalone"]["legacy_writer_q"] = _fast_mrr25_from_slate(
                sl_qids, sl_is_true, slate["q"].cast(pl.Float64).to_numpy(), n_total_q
            )
            p_res["v10_integration"]["baseline_rc1_cal_pi"] = _eval_v10_fast(
                v10_base, np.zeros(slate.height, dtype=np.float64), sl_is_true, n_total_q
            )
            print(f"[{pname}] baseline v10 (cal_pi): {p_res['v10_integration']['baseline_rc1_cal_pi']}", flush=True)

            # Evaluate donor sources x agg x t_min (all with withhold_own=True)
            donor_sets = {"flash32": fl32, "se64": se64, "union64_32": union_d}
            best_se_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for dname, ddf in donor_sets.items():
                cfp, dfp = _precompute_fps(slate, ddf, workers)
                for agg in ("max_st", "wmean_sm", "blend"):
                    for t_min in (0.0, 0.30, 0.35, 0.40):
                        tag = f"{dname}_{agg}_tm{int(round(t_min * 100)):02d}"
                        q_sc, s1_sc, tel = score_c2_tanimoto(
                            slate, ddf, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                            cand_fp_override=cfp, donor_fp_override=dfp
                        )
                        st = _fast_mrr25_from_slate(sl_qids, sl_is_true, q_sc, n_total_q)
                        st["s1_p50"] = round(float(np.median(s1_sc)), 4)
                        st["active_q_frac"] = round(
                            float(
                                slate.with_columns(pl.Series("_q", q_sc))
                                .group_by("qid")
                                .agg((pl.col("_q").max() > 0.0).alias("act"))["act"]
                                .mean()
                            ),
                            4,
                        )
                        st["self_masked"] = tel["self_masked_rows"]
                        st["tanimoto_s"] = tel["tanimoto_s"]
                        p_res["standalone"][tag] = st
                        best_se_scores[tag] = (q_sc, s1_sc)
                        if agg in ("max_st", "blend") and t_min in (0.0, 0.35, 0.40):
                            print(
                                f"[{pname}][standalone][{tag:26s}] mrr25={st['mrr25']:.5f} T1={st['top1']:.4f} "
                                f"T5={st['top5']:.4f} act_q={st['active_q_frac']:.3f}",
                                flush=True,
                            )

            # Sweep low-DOF v10-Native integration for all candidates
            for tag, (q_sc, s1_sc) in best_se_scores.items():
                tmp_df = slate.with_columns(pl.Series("__q_se", q_sc, dtype=pl.Float64))
                z_se = _z_col(tmp_df, "__q_se", ("qid",), clip_val=3.0, null_z=-1.0)
                for w_se in (0.15, 0.25, 0.35, 0.50):
                    for (s1_th, s1_sc_val) in ((0.0, 0.0), (0.50, 0.10)):
                        g_se = (
                            1.0 / (1.0 + np.exp(-np.clip((s1_sc - s1_th) / s1_sc_val, -20.0, 20.0)))
                            if s1_sc_val > 0.0
                            else (s1_sc >= s1_th).astype(np.float64)
                        )
                        k_int = f"{tag}__w{w_se:.2f}_th{s1_th:.2f}"
                        p_res["v10_integration"][k_int] = _eval_v10_fast(
                            v10_base, w_se * g_se * z_se, sl_is_true, n_total_q
                        )

            # Also test calibrated two-channel fusion with hinge-thresholded Tanimoto: flash32 + se64
            for tm_str in ("tm30", "tm35", "tm40"):
                fk = f"flash32_max_st_{tm_str}"
                sk = f"se64_max_st_{tm_str}"
                if fk in best_se_scores and sk in best_se_scores:
                    qf, s1f = best_se_scores[fk]
                    qs, _ = best_se_scores[sk]
                    zf = _z_col(slate.with_columns(pl.Series("__qf", qf, dtype=pl.Float64)), "__qf", ("qid",), clip_val=3.0, null_z=-1.0)
                    zs = _z_col(slate.with_columns(pl.Series("__qs", qs, dtype=pl.Float64)), "__qs", ("qid",), clip_val=3.0, null_z=-1.0)
                    gf = 1.0 / (1.0 + np.exp(-np.clip((s1f - 0.50) / 0.10, -20.0, 20.0)))
                    for w_fl in (0.25, 0.35):
                        for w_se in (0.05, 0.10, 0.15):
                            k_2c = f"twoch_{tm_str}_fl{w_fl:.2f}_se{w_se:.2f}"
                            p_res["v10_integration"][k_2c] = _eval_v10_fast(
                                v10_base, w_fl * gf * zf + w_se * zs, sl_is_true, n_total_q
                            )

            # Print top 10 v10_integration arms for this panel
            top10_int = sorted(p_res["v10_integration"].items(), key=lambda kv: -kv[1]["mrr25"])[:10]
            print(f"[{pname}] Top v10 integrations:", flush=True)
            for k_i, v_i in top10_int:
                print(f"  {k_i:44s}: mrr25={v_i['mrr25']:.5f} T1={v_i['top1']:.4f} T5={v_i['top5']:.4f}", flush=True)

            results["panels"][pname] = p_res

        # ------------------------------------------------------------------
        # 2. SwapGuard (NP500-k64: table vs table_perm)
        # ------------------------------------------------------------------
        print("\n=== Evaluating SwapGuard (NP500-k64) ===", flush=True)
        arch = check_unsealed(data / "tmp/verifier_20261122/np500")
        rows_smi = (
            pl.read_parquet(arch / "rows.parquet", columns=["qid", "ik14", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"], keep="first")
        )
        q_store_np = SpectrumStore(check_unsealed(data / "bench/np-series/input-v1/input/spectra_store"))
        np_excl = v4_blocked | set(np_panel.owners["truth_key"].to_list())
        sg_tables: dict[str, pl.DataFrame] = {}
        sg_donors: dict[str, pl.DataFrame] = {}
        sg_fps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        sg_q_maps: dict[str, pl.DataFrame] = {}
        for nm in ("table", "table_perm"):
            tdir = arch / nm
            qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            sg_q_maps[nm] = qdf
            tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
            jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
            sub = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
                .join(rows_smi, on=["qid", "ik14"], how="left")
            )
            if "metric_key" not in sub.columns:
                sub = sub.with_columns(pl.col("ik14").alias("metric_key"))
            donors_nm, _ = retrieve_specembed_c2_donors(
                qdf, q_store_np, se_ckpt, se_idx, gnps_dir, device, top_k=64, exclude_keys=np_excl, use_fp16=True
            )
            sg_tables[nm] = sub
            sg_donors[nm] = donors_nm
            sg_fps[nm] = _precompute_fps(sub, donors_nm, workers)

        # Also evaluate Flash32 SwapGuard by mapping table_perm spectra back to source qid!
        spec_to_src_qid = {
            tuple(sorted(int(x) for x in sl)): int(q)
            for q, sl in zip(sg_q_maps["table"]["qid"].to_list(), sg_q_maps["table"]["spectra"].to_list(), strict=True)
        }
        perm_to_src = {
            int(q): spec_to_src_qid.get(tuple(sorted(int(x) for x in sl)), -1)
            for q, sl in zip(sg_q_maps["table_perm"]["qid"].to_list(), sg_q_maps["table_perm"]["spectra"].to_list(), strict=True)
        }
        fl_np = load_flash_c2_donors(
            check_unsealed(data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/np500_v4_clean_hits.parquet"),
            check_unsealed(data / "library"),
            exclude_keys=np_excl,
            top_k=32,
        )
        perm_map_df = pl.DataFrame(
            {"perm_qid": list(perm_to_src.keys()), "qid": list(perm_to_src.values())},
            schema={"perm_qid": pl.Int64, "qid": pl.Int64},
        )
        fl_np_perm = (
            fl_np.join(perm_map_df, on="qid", how="inner")
            .drop("qid")
            .rename({"perm_qid": "qid"})
            .select("qid", "key", "mol_id", "sim", "smiles")
        )
        fl_sg_fps_rt = _precompute_fps(sg_tables["table"], fl_np, workers)
        fl_sg_fps_pm = _precompute_fps(sg_tables["table_perm"], fl_np_perm, workers)

        sg_res: dict = {}
        for agg in ("max_st", "wmean_sm", "blend"):
            for t_min in (0.0, 0.30, 0.35, 0.40):
                tag = f"se64_{agg}_tm{int(round(t_min * 100)):02d}"
                rt_q, _, _ = score_c2_tanimoto(
                    sg_tables["table"], sg_donors["table"], agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                    cand_fp_override=sg_fps["table"][0], donor_fp_override=sg_fps["table"][1]
                )
                pm_q, _, _ = score_c2_tanimoto(
                    sg_tables["table_perm"], sg_donors["table_perm"], agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                    cand_fp_override=sg_fps["table_perm"][0], donor_fp_override=sg_fps["table_perm"][1]
                )
                rt_df = sg_tables["table"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_se", rt_q))
                pm_df = sg_tables["table_perm"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_se", pm_q))
                sg_res[tag] = _compute_swapguard(rt_df, pm_df, "q_se")
                print(f"[SwapGuard][{tag:24s}] {json.dumps(sg_res[tag])}", flush=True)
        for agg in ("max_st", "wmean_sm", "blend"):
            for t_min in (0.0, 0.30, 0.35, 0.40):
                tag = f"flash32_{agg}_tm{int(round(t_min * 100)):02d}"
                rt_q, _, _ = score_c2_tanimoto(
                    sg_tables["table"], fl_np, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                    cand_fp_override=fl_sg_fps_rt[0], donor_fp_override=fl_sg_fps_rt[1]
                )
                pm_q, _, _ = score_c2_tanimoto(
                    sg_tables["table_perm"], fl_np_perm, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                    cand_fp_override=fl_sg_fps_pm[0], donor_fp_override=fl_sg_fps_pm[1]
                )
                rt_df = sg_tables["table"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_fl", rt_q))
                pm_df = sg_tables["table_perm"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_fl", pm_q))
                sg_res[tag] = _compute_swapguard(rt_df, pm_df, "q_fl")
                print(f"[SwapGuard][{tag:24s}] {json.dumps(sg_res[tag])}", flush=True)
        results["panels"]["swapguard"] = sg_res

    results["usage"] = scope.report()
    out_p = args.out / "c2_specembed_404k_eval.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
