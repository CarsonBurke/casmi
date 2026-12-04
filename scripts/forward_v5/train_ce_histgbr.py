"""Train fast, OOD-robust HistGBR Effective-CE Estimator (`Part B.1` champion) on all 1.02M V4-clean scans.

Saves domain-aware and domain-blind HistGBR predictors for:
  - `ce_eff_mu` (Forward-v5 calibrated CE_eff, L1 loss)
  - `ce_raw_mu` (raw instrument CE in eV/NCE, L1 loss — for SpecUni / E2E-v2 / TreeCross-v3)
  - `ce_eff_sigma` (non-parametric heteroscedastic spread from q20/q80 quantile HistGBR)
  - `log_p_grid` (calibrated discrete prior over G = [10, 20, 30, 40, 55, 75] eV)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from casmi import compile_cache, usage
from casmi.data.domains import DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.latent_ce import CE_GRID_DEFAULT, extract_features_from_store
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.spectra import SpectrumStore
from scripts.forward_v3 import report as native
from scripts.fwd_gap import fit_eval


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "mae": round(float(np.abs(err).mean()), 3),
        "rmse": round(float(np.sqrt((err * err).mean())), 3),
        "bias": round(float(err.mean()), 3),
        "rho": round(float(spearmanr(y_pred, y_true).statistic), 4) if len(y_true) >= 5 else float("nan"),
        "pred_std": round(float(np.std(y_pred)), 2),
        "true_std": round(float(np.std(y_true)), 2),
    }


def _gaussian_grid_log_prior(mu: np.ndarray, sigma: np.ndarray, grid: tuple[float, ...] = CE_GRID_DEFAULT) -> np.ndarray:
    g = np.asarray(grid, dtype=np.float64)[None, :]
    m = np.asarray(mu, dtype=np.float64)[:, None]
    s = np.clip(np.asarray(sigma, dtype=np.float64), 4.0, 40.0)[:, None]
    logits = -0.5 * ((m - g) / s) ** 2
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(logits - mx), axis=-1, keepdims=True))
    return (logits - lse).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument(
        "--fwd-ckpt",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/runs/forward/v5_10x_zeroce/ema_fixed.pt"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/latent_ce_zeroce_20261203/ce_estimator"),
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    _ = compile_cache.grant()

    with usage.Scope() as scope:
        st = torch.load(args.fwd_ckpt, map_location="cpu", weights_only=False)
        fwd_cfg = PhysicsV5Config(**st["config"]["model"])
        fwd_model = ForwardPhysicsV5(fwd_cfg).eval()
        fwd_model.load_state_dict(st["weights"], strict=True)
        obs = fwd_model.obs
        del st

        roster = np.load(args.data / "tmp/path_ion_full_20261126/epoch/roster.npy")
        owners_all, sids_all = roster[:, 0], roster[:, 1]
        ss = SpectrumStore(args.data / "corpus/spectra_store")
        ce_all = ss.ce[sids_all]
        fin_all = np.isfinite(ce_all) & (ce_all > 0.0)
        single_mask = fin_all.sum(axis=1) == 1
        owners = owners_all[single_mask]
        sids = sids_all[single_mask]
        ce_single = ce_all[single_mask]
        y_raw = np.where(np.isfinite(ce_single) & (ce_single > 0.0), ce_single, 0.0).sum(axis=1).astype(np.float32)
        ok_ce = (y_raw >= 1.0) & (y_raw <= 160.0)
        owners, sids, ce_single, y_raw = owners[ok_ce], sids[ok_ce], ce_single[ok_ce], y_raw[ok_ce]

        pmz = ss.precursor_mz[sids].astype(np.float32)
        dom = ss.domain_id[sids].astype(np.int64)
        add = ss.adduct_id[sids].astype(np.int64)
        with torch.no_grad():
            ce_cal, _, _, _ = obs.calibrate_ce(
                torch.from_numpy(ce_single.astype(np.float32)),
                torch.from_numpy(pmz),
                torch.from_numpy(dom),
            )
            y_eff = ce_cal[:, 0].numpy().astype(np.float32)

        X_all = extract_features_from_store(ss, sids, grass_tau=float(fwd_cfg.grass_tau))
        is_val = ((owners * 2654435761) & 0xFFFFFFFF) % 20 == 0
        tr, va = ~is_val, is_val

        # Domain-balanced weights (inverse sqrt frequency)
        dom_counts = np.bincount(dom[tr], minlength=len(DOMAINS)).astype(np.float64)
        dom_w = np.where(dom_counts > 0, 1.0 / np.sqrt(np.maximum(dom_counts, 1.0)), 0.0)
        dom_w /= dom_w[dom[tr]].mean()
        w_tr = dom_w[dom[tr]].astype(np.float64)

        inputs = native.Inputs()
        _, stages, _, _ = fit_eval.registered_inputs(args.data, inputs)
        stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}
        panel_data = {}
        for pname in ("h1-k128", "np500-k128", "np500-table", "np500-table_perm"):
            stp = stage_by_name[pname]
            man = json.loads((stp / "manifest.json").read_text())
            sp = PackedSpectra.load(Path(man["spectra"]))
            all_idx = np.arange(len(sp.precursor_mz), dtype=np.int64)
            Xp = extract_features_from_store(sp, all_idx, grass_tau=float(fwd_cfg.grass_tau))
            ce_p = sp.ce
            fin_p = np.isfinite(ce_p) & (ce_p > 0.0)
            nce_p = fin_p.sum(axis=1)
            raw_p = np.where(nce_p > 0, np.where(fin_p, ce_p, 0.0).sum(axis=1) / np.maximum(nce_p, 1), np.nan)
            with torch.no_grad():
                c_cal_p, _, lp_p, _ = obs.calibrate_ce(
                    torch.from_numpy(ce_p.astype(np.float32)),
                    torch.from_numpy(sp.precursor_mz.astype(np.float32)),
                    torch.from_numpy(sp.domain_id.astype(np.int64)),
                )
                pi_p = torch.where(torch.isfinite(lp_p), torch.exp(lp_p.clamp(max=0.0)), torch.zeros_like(lp_p))
                eff_p = (pi_p * c_cal_p).sum(dim=-1).numpy()
            panel_data[pname] = {
                "X": Xp,
                "add": sp.adduct_id.astype(np.int64),
                "dom": sp.domain_id.astype(np.int64),
                "nce": nce_p,
                "y_raw": raw_p,
                "y_eff": eff_p,
                "used_sids": np.unique(np.load(stp / "i_spec.npy")),
            }

        report: dict = {"models": {}}
        n_f = X_all.shape[1]

        for label, use_dom in (("histgbr_dom_aware", True), ("histgbr_dom_blind", False)):
            t_m = time.monotonic()
            if use_dom:
                Xtr_m = np.column_stack([X_all[tr], add[tr], dom[tr]])
                Xva_m = np.column_stack([X_all[va], add[va], dom[va]])
                cat_idx = [n_f, n_f + 1]
            else:
                Xtr_m = np.column_stack([X_all[tr], add[tr]])
                Xva_m = np.column_stack([X_all[va], add[va]])
                cat_idx = [n_f]

            kw = dict(max_iter=400, max_leaf_nodes=63, learning_rate=0.06, min_samples_leaf=40,
                      categorical_features=cat_idx, random_state=42026)
            m_eff = HistGradientBoostingRegressor(loss="absolute_error", **kw).fit(Xtr_m, y_eff[tr], sample_weight=w_tr)
            m_raw = HistGradientBoostingRegressor(loss="absolute_error", **kw).fit(Xtr_m, y_raw[tr], sample_weight=w_tr)
            m_q20 = HistGradientBoostingRegressor(loss="quantile", quantile=0.20, max_iter=200, max_leaf_nodes=31,
                                                  learning_rate=0.08, min_samples_leaf=50, categorical_features=cat_idx,
                                                  random_state=42026).fit(Xtr_m, y_eff[tr], sample_weight=w_tr)
            m_q80 = HistGradientBoostingRegressor(loss="quantile", quantile=0.80, max_iter=200, max_leaf_nodes=31,
                                                  learning_rate=0.08, min_samples_leaf=50, categorical_features=cat_idx,
                                                  random_state=42026).fit(Xtr_m, y_eff[tr], sample_weight=w_tr)
            train_s = time.monotonic() - t_m

            bundle = {"use_domain": use_dom, "m_eff": m_eff, "m_raw": m_raw, "m_q20": m_q20, "m_q80": m_q80}
            with open(args.out / f"{label}.pkl", "wb") as f:
                pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

            pva_eff = np.clip(m_eff.predict(Xva_m), 2.0, 160.0).astype(np.float32)
            pva_raw = np.clip(m_raw.predict(Xva_m), 2.0, 160.0).astype(np.float32)

            val_rep = {
                "overall_eff": _metrics(y_eff[va], pva_eff),
                "overall_raw": _metrics(y_raw[va], pva_raw),
                "by_domain_eff": {},
                "by_domain_raw": {},
            }
            for d_i, d_name in enumerate(DOMAINS):
                dm = dom[va] == d_i
                if dm.sum() >= 20:
                    val_rep["by_domain_eff"][d_name] = _metrics(y_eff[va][dm], pva_eff[dm])
                    val_rep["by_domain_raw"][d_name] = _metrics(y_raw[va][dm], pva_raw[dm])

            for pname, pd in panel_data.items():
                Xp_m = np.column_stack([pd["X"], pd["add"], pd["dom"]]) if use_dom else np.column_stack([pd["X"], pd["add"]])
                t_inf = time.monotonic()
                pe = np.clip(m_eff.predict(Xp_m), 2.0, 160.0).astype(np.float32)
                pr = np.clip(m_raw.predict(Xp_m), 2.0, 160.0).astype(np.float32)
                q20 = m_q20.predict(Xp_m)
                q80 = m_q80.predict(Xp_m)
                # For Gaussian, (q80 - q20) = 1.683 * sigma
                sig = np.clip((q80 - q20) / 1.683, 5.0, 35.0).astype(np.float32)
                lpg = _gaussian_grid_log_prior(pe, sig)
                inf_ms = (time.monotonic() - t_inf) * 1000.0
                np.savez_compressed(
                    args.out / f"pred_{label}_{pname}.npz",
                    ce_eff_mu=pe, ce_eff_sigma=sig, ce_raw_mu=pr, log_p_grid=lpg,
                )
                if pname == "h1-k128":
                    h1_inf_ms = inf_ms
                    h1_q_eff = np.quantile(pe[pd["used_sids"]], [0.05, 0.25, 0.5, 0.75, 0.95]).round(1).tolist()
                    h1_q_raw = np.quantile(pr[pd["used_sids"]], [0.05, 0.25, 0.5, 0.75, 0.95]).round(1).tolist()
                if pname == "np500-k128":
                    u = pd["used_sids"]
                    ce_m = pd["nce"][u] > 0
                    s_m = pd["nce"][u] == 1
                    st_m = pd["nce"][u] >= 2
                    du = pd["dom"][u]
                    np_rep = {
                        "all_ce_eff": _metrics(pd["y_eff"][u][ce_m], pe[u][ce_m]),
                        "all_ce_raw": _metrics(pd["y_raw"][u][ce_m], pr[u][ce_m]),
                        "single_eff": _metrics(pd["y_eff"][u][s_m], pe[u][s_m]),
                        "single_raw": _metrics(pd["y_raw"][u][s_m], pr[u][s_m]),
                        "stepped_eff": _metrics(pd["y_eff"][u][st_m], pe[u][st_m]),
                        "by_domain_eff": {
                            d_name: _metrics(pd["y_eff"][u][ce_m & (du == d_i)], pe[u][ce_m & (du == d_i)])
                            for d_i, d_name in enumerate(DOMAINS) if (ce_m & (du == d_i)).sum() >= 5
                        },
                        "by_domain_raw": {
                            d_name: _metrics(pd["y_raw"][u][ce_m & (du == d_i)], pr[u][ce_m & (du == d_i)])
                            for d_i, d_name in enumerate(DOMAINS) if (ce_m & (du == d_i)).sum() >= 5
                        },
                        "mean_sigma_eff": round(float(sig[u].mean()), 2),
                    }

            report["models"][label] = {
                "train_s": round(train_s, 2),
                "h1_infer_ms": round(h1_inf_ms, 2),
                "h1_ce_eff_quantiles": h1_q_eff,
                "h1_ce_raw_quantiles": h1_q_raw,
                "val_v4": val_rep,
                "np500_heldout": np_rep,
            }
            print(
                f"[{label}] train={train_s:.1f}s h1_inf={h1_inf_ms:.1f}ms | "
                f"V4-val eff MAE={val_rep['overall_eff']['mae']:.2f} rho={val_rep['overall_eff']['rho']:.4f} "
                f"(orb={val_rep['by_domain_eff']['orbitrap']['mae']:.2f}/{val_rep['by_domain_eff']['orbitrap']['rho']:.4f}, "
                f"qtof={val_rep['by_domain_eff']['qtof']['mae']:.2f}/{val_rep['by_domain_eff']['qtof']['rho']:.4f}) | "
                f"NP500 held-out eff MAE={np_rep['all_ce_eff']['mae']:.2f} rho={np_rep['all_ce_eff']['rho']:.4f} "
                f"(raw MAE={np_rep['all_ce_raw']['mae']:.2f} rho={np_rep['all_ce_raw']['rho']:.4f}, "
                f"qtof={np_rep['by_domain_eff']['qtof']['mae']:.2f}/{np_rep['by_domain_eff']['qtof']['rho']:.4f}, "
                f"timstof={np_rep['by_domain_eff']['timstof']['mae']:.2f}/{np_rep['by_domain_eff']['timstof']['rho']:.4f})",
                flush=True,
            )

    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = scope.report()
    (args.out / "report_histgbr.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {args.out / 'report_histgbr.json'} ({report['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
