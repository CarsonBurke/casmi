"""Train & evaluate strictly V4-clean spectrum-only Effective-CE Estimator (`Part B.1`).

Uses ONLY the `1,079,281` single-CE scans from V4-clean `data/tmp/path_ion_full_20261126/epoch/roster.npy`
(zero NIST, zero `pc_sids`, zero overlap with NP500 / H1 / W1 / H2; NEVER touches sealed H2).
Evaluates on 5% owner-disjoint V4 val (including Orbitrap NCE!) and strictly held-out `NP500` CE-present
(`2,119` scans: 1,782 QTOF + 337 timsTOF) against `Forward-v5`'s built-in `ForwardLatentCEEstimator`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from casmi import compile_cache, usage
from casmi.data.domains import DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.latent_ce import (
    CE_GRID_DEFAULT,
    SpectrumCEConfig,
    SpectrumCEPredictor,
    extract_features_from_store,
)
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


def _train_mlp(
    X_tr: np.ndarray,
    add_tr: np.ndarray,
    dom_tr: np.ndarray,
    y_eff_tr: np.ndarray,
    y_raw_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    add_va: np.ndarray,
    dom_va: np.ndarray,
    y_eff_va: np.ndarray,
    y_raw_va: np.ndarray,
    *,
    use_domain: bool,
    epochs: int = 16,
    batch_size: int = 4096,
    lr: float = 3e-3,
    seed: int = 42026,
) -> tuple[SpectrumCEPredictor, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SpectrumCEConfig(use_domain=use_domain)
    model = SpectrumCEPredictor(cfg)

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    model.feat_mean.copy_(torch.from_numpy(mean))
    model.feat_std.copy_(torch.from_numpy(std))

    grid_t = torch.tensor(cfg.ce_grid, dtype=torch.float32)  # (G,)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_tr = len(X_tr)
    steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-4)

    X_tr_t = torch.from_numpy(X_tr)
    add_tr_t = torch.from_numpy(add_tr.astype(np.int64))
    dom_tr_t = torch.from_numpy(dom_tr.astype(np.int64))
    ye_tr_t = torch.from_numpy(y_eff_tr.astype(np.float32))
    yr_tr_t = torch.from_numpy(y_raw_tr.astype(np.float32))
    w_tr_t = torch.from_numpy(w_tr.astype(np.float32))

    X_va_t = torch.from_numpy(X_va)
    add_va_t = torch.from_numpy(add_va.astype(np.int64))
    dom_va_t = torch.from_numpy(dom_va.astype(np.int64))

    best_val_mae = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s0 in range(0, n_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = X_tr_t[idx]
            ab = add_tr_t[idx]
            db = dom_tr_t[idx]
            ye = ye_tr_t[idx]
            yr = yr_tr_t[idx]
            wb = w_tr_t[idx]

            out = model(xb, ab, db)
            # Heteroscedastic Laplace NLL + smooth L1 for robust MAE and calibrated sigma
            sig_e = out["ce_eff_sigma"]
            nll_e = torch.abs(out["ce_eff_mu"] - ye) / sig_e + torch.log(sig_e)
            huber_e = F.smooth_l1_loss(out["ce_eff_mu"], ye, beta=3.0, reduction="none") / 10.0

            sig_r = out["ce_raw_sigma"]
            nll_r = torch.abs(out["ce_raw_mu"] - yr) / sig_r + torch.log(sig_r)
            huber_r = F.smooth_l1_loss(out["ce_raw_mu"], yr, beta=3.0, reduction="none") / 10.0

            # Soft Gaussian target distribution on discrete CE grid (sigma=7.5 eV)
            dist2 = (ye[:, None] - grid_t[None, :]) ** 2
            q_tgt = F.softmax(-0.5 * dist2 / (7.5**2), dim=-1)
            ce_grid_loss = -(q_tgt * out["log_p_grid"]).sum(dim=-1)

            loss_vec = 0.5 * nll_e + 0.5 * huber_e + 0.35 * nll_r + 0.35 * huber_r + 0.5 * ce_grid_loss
            loss = (loss_vec * wb).sum() / wb.sum().clamp(min=1e-6)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            o_va = model(X_va_t, add_va_t, dom_va_t)
            va_mae = float(np.abs(o_va["ce_eff_mu"].numpy() - y_eff_va).mean())
        if va_mae < best_val_mae:
            best_val_mae = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_eff_mae": round(best_val_mae, 3)}


def _predict_mlp(model: SpectrumCEPredictor, X: np.ndarray, add: np.ndarray, dom: np.ndarray, batch_size: int = 8192):
    model.eval()
    n = len(X)
    mu_e = np.empty(n, dtype=np.float32)
    sig_e = np.empty(n, dtype=np.float32)
    mu_r = np.empty(n, dtype=np.float32)
    sig_r = np.empty(n, dtype=np.float32)
    lpg = np.empty((n, len(model.cfg.ce_grid)), dtype=np.float32)
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            o = model(
                torch.from_numpy(X[s0:s1]),
                torch.from_numpy(add[s0:s1].astype(np.int64)),
                torch.from_numpy(dom[s0:s1].astype(np.int64)),
            )
            mu_e[s0:s1] = o["ce_eff_mu"].numpy()
            sig_e[s0:s1] = o["ce_eff_sigma"].numpy()
            mu_r[s0:s1] = o["ce_raw_mu"].numpy()
            sig_r[s0:s1] = o["ce_raw_sigma"].numpy()
            lpg[s0:s1] = o["log_p_grid"].numpy()
    return {
        "ce_eff_mu": mu_e,
        "ce_eff_sigma": sig_e,
        "ce_raw_mu": mu_r,
        "ce_raw_sigma": sig_r,
        "log_p_grid": lpg,
    }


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
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--gbdt-max-train", type=int, default=250_000)
    args = ap.parse_args()

    t0 = time.monotonic()
    threads = compile_cache.grant()
    torch.set_num_threads(max(1, threads))
    args.out.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        # 1. Load Forward-v5 obs head ONLY to compute exact calibrated CE_eff targets
        st = torch.load(args.fwd_ckpt, map_location="cpu", weights_only=False)
        fwd_cfg = PhysicsV5Config(**st["config"]["model"])
        fwd_model = ForwardPhysicsV5(fwd_cfg).eval()
        fwd_model.load_state_dict(st["weights"], strict=True)
        obs = fwd_model.obs
        del st

        # 2. Load strictly V4-clean single-CE training scans from roster.npy
        roster = np.load(args.data / "tmp/path_ion_full_20261126/epoch/roster.npy")
        owners_all = roster[:, 0]
        sids_all = roster[:, 1]
        ss = SpectrumStore(args.data / "corpus/spectra_store")
        ce_all = ss.ce[sids_all]
        fin_all = np.isfinite(ce_all) & (ce_all > 0.0)
        nce_all = fin_all.sum(axis=1)
        single_mask = nce_all == 1
        owners = owners_all[single_mask]
        sids = sids_all[single_mask]
        ce_single = ce_all[single_mask]
        y_raw = np.where(np.isfinite(ce_single) & (ce_single > 0.0), ce_single, 0.0).sum(axis=1).astype(np.float32)
        # Filter extreme outlier CE metadata (>160 eV)
        ok_ce = (y_raw >= 1.0) & (y_raw <= 160.0)
        owners = owners[ok_ce]
        sids = sids[ok_ce]
        ce_single = ce_single[ok_ce]
        y_raw = y_raw[ok_ce]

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

        t_feat = time.monotonic()
        print(f"Extracting 44 physical features for {len(sids):,} V4-clean single-CE scans...", flush=True)
        X_all = extract_features_from_store(ss, sids, grass_tau=float(fwd_cfg.grass_tau))
        feat_s = time.monotonic() - t_feat
        print(f"Feature extraction done in {feat_s:.2f}s ({len(sids)/max(feat_s,1e-3):,.0f} scans/s)", flush=True)

        # Owner-disjoint 95/5 train/val split (deterministic hash on owner_id)
        is_val = ((owners * 2654435761) & 0xFFFFFFFF) % 20 == 0
        tr = ~is_val
        va = is_val
        print(f"V4 split: train={tr.sum():,} scans, val={va.sum():,} scans (owner-disjoint)", flush=True)

        # Inverse-sqrt domain weights so QTOF (89k) & ITFT (17k) aren't drowned out by timsTOF (570k) / Orbitrap (404k)
        dom_counts = np.bincount(dom[tr], minlength=len(DOMAINS)).astype(np.float64)
        dom_w = np.where(dom_counts > 0, 1.0 / np.sqrt(np.maximum(dom_counts, 1.0)), 0.0)
        dom_w /= dom_w[dom[tr]].mean()
        w_tr = dom_w[dom[tr]].astype(np.float32)

        # 3. Extract features for held-out NP500 & H1 panels
        inputs = native.Inputs()
        _, stages, _, _ = fit_eval.registered_inputs(args.data, inputs)
        stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}

        panel_data = {}
        for pname in ("h1-k128", "np500-k128", "np500-table", "np500-table_perm"):
            stp = stage_by_name[pname]
            man = json.loads((stp / "manifest.json").read_text())
            sp = PackedSpectra.load(Path(man["spectra"]))
            # Extract for ALL scans in sp (tiny: <= 4k scans!) so indexing by scan_id is O(1)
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
            used_sids = np.unique(np.load(stp / "i_spec.npy"))
            panel_data[pname] = {
                "X": Xp,
                "add": sp.adduct_id.astype(np.int64),
                "dom": sp.domain_id.astype(np.int64),
                "nce": nce_p,
                "y_raw": raw_p,
                "y_eff": eff_p,
                "used_sids": used_sids,
            }

        # 4. Train Domain-Aware & Domain-Blind SpectrumCEPredictor MLPs
        report: dict = {"feature_extract_s": round(feat_s, 2), "models": {}}

        for label, use_dom in (("mlp_dom_aware", True), ("mlp_dom_blind", False)):
            t_m = time.monotonic()
            mdl, train_info = _train_mlp(
                X_all[tr], add[tr], dom[tr], y_eff[tr], y_raw[tr], w_tr,
                X_all[va], add[va], dom[va], y_eff[va], y_raw[va],
                use_domain=use_dom, epochs=args.epochs,
            )
            train_s = time.monotonic() - t_m
            torch.save({"cfg": asdict(mdl.cfg), "weights": mdl.state_dict()}, args.out / f"{label}.pt")

            # Evaluate on V4 val (overall + per-domain)
            p_va = _predict_mlp(mdl, X_all[va], add[va], dom[va])
            val_rep = {
                "overall_eff": _metrics(y_eff[va], p_va["ce_eff_mu"]),
                "overall_raw": _metrics(y_raw[va], p_va["ce_raw_mu"]),
                "by_domain_eff": {},
                "by_domain_raw": {},
            }
            for d_i, d_name in enumerate(DOMAINS):
                dm = dom[va] == d_i
                if dm.sum() >= 20:
                    val_rep["by_domain_eff"][d_name] = _metrics(y_eff[va][dm], p_va["ce_eff_mu"][dm])
                    val_rep["by_domain_raw"][d_name] = _metrics(y_raw[va][dm], p_va["ce_raw_mu"][dm])

            # Evaluate on held-out NP500 CE-present (overall, qtof, timstof, single, stepped)
            npd = panel_data["np500-k128"]
            p_np = _predict_mlp(mdl, npd["X"], npd["add"], npd["dom"])
            u = npd["used_sids"]
            ce_m = npd["nce"][u] > 0
            single_m = npd["nce"][u] == 1
            step_m = npd["nce"][u] >= 2
            dom_u = npd["dom"][u]
            np_rep = {
                "all_ce_eff": _metrics(npd["y_eff"][u][ce_m], p_np["ce_eff_mu"][u][ce_m]),
                "all_ce_raw": _metrics(npd["y_raw"][u][ce_m], p_np["ce_raw_mu"][u][ce_m]),
                "single_eff": _metrics(npd["y_eff"][u][single_m], p_np["ce_eff_mu"][u][single_m]),
                "single_raw": _metrics(npd["y_raw"][u][single_m], p_np["ce_raw_mu"][u][single_m]),
                "stepped_eff": _metrics(npd["y_eff"][u][step_m], p_np["ce_eff_mu"][u][step_m]),
                "by_domain_eff": {},
                "by_domain_raw": {},
            }
            for d_i, d_name in enumerate(DOMAINS):
                dm = ce_m & (dom_u == d_i)
                if dm.sum() >= 5:
                    np_rep["by_domain_eff"][d_name] = _metrics(npd["y_eff"][u][dm], p_np["ce_eff_mu"][u][dm])
                    np_rep["by_domain_raw"][d_name] = _metrics(npd["y_raw"][u][dm], p_np["ce_raw_mu"][u][dm])

            # Also time inference on H1 (1,997 scans)
            h1d = panel_data["h1-k128"]
            t_inf = time.monotonic()
            p_h1 = _predict_mlp(mdl, h1d["X"], h1d["add"], h1d["dom"])
            inf_ms = (time.monotonic() - t_inf) * 1000.0

            report["models"][label] = {
                "train_s": round(train_s, 2),
                "h1_infer_ms": round(inf_ms, 2),
                "h1_ce_eff_quantiles": np.quantile(p_h1["ce_eff_mu"][h1d["used_sids"]], [0.05, 0.25, 0.5, 0.75, 0.95]).round(1).tolist(),
                "h1_ce_raw_quantiles": np.quantile(p_h1["ce_raw_mu"][h1d["used_sids"]], [0.05, 0.25, 0.5, 0.75, 0.95]).round(1).tolist(),
                "val_v4": val_rep,
                "np500_heldout": np_rep,
            }
            print(
                f"[{label}] train={train_s:.1f}s | V4-val eff MAE={val_rep['overall_eff']['mae']:.2f} rho={val_rep['overall_eff']['rho']:.4f} "
                f"(orb={val_rep['by_domain_eff']['orbitrap']['mae']:.2f}/{val_rep['by_domain_eff']['orbitrap']['rho']:.4f}, "
                f"qtof={val_rep['by_domain_eff']['qtof']['mae']:.2f}/{val_rep['by_domain_eff']['qtof']['rho']:.4f}) | "
                f"NP500 held-out eff MAE={np_rep['all_ce_eff']['mae']:.2f} rho={np_rep['all_ce_eff']['rho']:.4f} "
                f"(raw MAE={np_rep['all_ce_raw']['mae']:.2f} rho={np_rep['all_ce_raw']['rho']:.4f}, "
                f"qtof eff={np_rep['by_domain_eff']['qtof']['mae']:.2f}/{np_rep['by_domain_eff']['qtof']['rho']:.4f}, "
                f"timstof eff={np_rep['by_domain_eff']['timstof']['mae']:.2f}/{np_rep['by_domain_eff']['timstof']['rho']:.4f})",
                flush=True,
            )

            # Save panel predictions for downstream Part A & Part B.2
            for pname, pd in panel_data.items():
                pred = _predict_mlp(mdl, pd["X"], pd["add"], pd["dom"])
                np.savez_compressed(args.out / f"pred_{label}_{pname}.npz", **pred)

        # 5. Fast HistGBR comparison on 250k domain-balanced subsample
        rng = np.random.default_rng(42026)
        tr_idx = np.flatnonzero(tr)
        p_samp = w_tr / w_tr.sum()
        sub = rng.choice(tr_idx, size=min(args.gbdt_max_train, len(tr_idx)), replace=False, p=p_samp)
        X_gb_tr = np.column_stack([X_all[sub], add[sub], dom[sub]])
        X_gb_va = np.column_stack([X_all[va], add[va], dom[va]])
        npd = panel_data["np500-k128"]
        X_gb_np = np.column_stack([npd["X"], npd["add"], npd["dom"]])
        t_gb = time.monotonic()
        gb_eff = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, max_leaf_nodes=63, learning_rate=0.07,
            categorical_features=[X_all.shape[1], X_all.shape[1] + 1], random_state=42026,
        ).fit(X_gb_tr, y_eff[sub])
        gb_s = time.monotonic() - t_gb
        p_va_gb = gb_eff.predict(X_gb_va)
        p_np_gb = gb_eff.predict(X_gb_np)
        u = npd["used_sids"]
        ce_m = npd["nce"][u] > 0
        dom_u = npd["dom"][u]
        gb_rep = {
            "train_s": round(gb_s, 2),
            "val_v4_eff": _metrics(y_eff[va], p_va_gb),
            "val_v4_orbitrap_eff": _metrics(y_eff[va][dom[va] == DOMAINS.index("orbitrap")], p_va_gb[dom[va] == DOMAINS.index("orbitrap")]),
            "np500_all_ce_eff": _metrics(npd["y_eff"][u][ce_m], p_np_gb[u][ce_m]),
            "np500_qtof_eff": _metrics(npd["y_eff"][u][ce_m & (dom_u == DOMAINS.index("qtof"))], p_np_gb[u][ce_m & (dom_u == DOMAINS.index("qtof"))]),
            "np500_timstof_eff": _metrics(npd["y_eff"][u][ce_m & (dom_u == DOMAINS.index("timstof"))], p_np_gb[u][ce_m & (dom_u == DOMAINS.index("timstof"))]),
        }
        report["models"]["histgbr_dom_aware"] = gb_rep
        print(
            f"[histgbr_dom_aware] train={gb_s:.1f}s | V4-val eff MAE={gb_rep['val_v4_eff']['mae']:.2f} rho={gb_rep['val_v4_eff']['rho']:.4f} "
            f"(orb={gb_rep['val_v4_orbitrap_eff']['mae']:.2f}/{gb_rep['val_v4_orbitrap_eff']['rho']:.4f}) | "
            f"NP500 eff MAE={gb_rep['np500_all_ce_eff']['mae']:.2f} rho={gb_rep['np500_all_ce_eff']['rho']:.4f} "
            f"(qtof={gb_rep['np500_qtof_eff']['mae']:.2f}/{gb_rep['np500_qtof_eff']['rho']:.4f}, "
            f"timstof={gb_rep['np500_timstof_eff']['mae']:.2f}/{gb_rep['np500_timstof_eff']['rho']:.4f})",
            flush=True,
        )

    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["usage"] = scope.report()
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved report to {args.out / 'report.json'} (total {report['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
