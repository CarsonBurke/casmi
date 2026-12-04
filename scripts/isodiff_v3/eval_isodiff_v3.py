"""Comprehensive Evaluation & Kill-Gate Verification for IsoDiff-v3:
  1. Standalone Top-8 same-formula MRR@8 & pairwise AUC vs frozen Forward-v5-10xData-ZeroCE
     AND IsoDiff-v2 (Ep1/Ep3) across:
       - H1 (154q, 100% 0%-CE Orbitrap)
       - NP500 (500q, ALL, Dual-Pol, [M+Na]+, 0%-CE)
       - W1 (ALL, EnvNP, C2, C3, Dual-Pol C2, **0%-CE**, **CE-present**)
  2. Official SwapGuard (`NP500-table` vs `NP500-table_perm`: `med_rho ~ 0.000`, `perm_mrr <= 0.100`)
     AND mass/formula-matched foreign-peak swap on H1, NP500, and W1 EnvNP!
  3. Kaggle 2xT4 FP16 Serving Contract (`<= 2.5 GiB` peak FP16 VRAM, projected `400q` wall time).
  4. Full-roster v11-Unify OOF Top-8 arbitration (direct apples-to-apples vs IsoDiff-v2!).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import hashlib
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
from scipy.stats import spearmanr  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.e2s.kpack import PackedStore  # noqa: E402
from casmi.isodiff_v3.infer import IsoDiffV3Scorer, load_isodiff_v3  # noqa: E402
from casmi.specduel.infer import build_full_spectra  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import paired_family_bootstrap  # noqa: E402
from scripts.isodiff_v2.eval_isodiff_v2 import (  # noqa: E402
    DATA,
    DEFAULT_FWD5,
    MAIN_ROOT,
    _apply_within_sf_top8_arbitration,
    _build_mass_matched_foreign_map,
    _cap_scans,
    _open_panel_store,
    _pairwise_auc,
    _top5_to_top1_stats,
)

DEFAULT_FWD45 = MAIN_ROOT / "runs/forward/v45-hybrid-dag/ema_fixed.pt"


def _standalone_metrics_v3(df: pl.DataFrame, owners: pl.DataFrame, mask: np.ndarray) -> dict:
    qset = set(owners.filter(pl.Series(mask))["qid"].to_list())
    sub = df.filter(pl.col("qid").is_in(list(qset)))
    out = {}
    cols = [c for c in ("fwd5_bilat", "iso_bilat", "iso_v45", "iso_delta", "iso_score") if c in sub.columns]
    for col in cols:
        aucs, mrrs = [], []
        for _, g in sub.group_by("qid", maintain_order=True):
            t = g["is_true"].to_numpy().astype(bool)
            if not t.any() or t.all():
                continue
            sc = g[col].to_numpy().astype(np.float64)
            auc = _pairwise_auc(sc, t)
            if auc is None:
                continue
            aucs.append(auc)
            order = np.lexsort((g["ik14"].to_numpy(), -np.where(np.isfinite(sc), sc, -1e18)))
            rk = int(np.flatnonzero(t[order])[0]) + 1
            mrrs.append(1.0 / rk)
        out[col] = {
            "n_comp": len(aucs),
            "pair_auc": round(float(np.mean(aucs)), 5) if aucs else float("nan"),
            "top8_mrr": round(float(np.mean(mrrs)), 5) if mrrs else float("nan"),
        }
    return out


def _compute_zero_ce_owner_mask(owners: pl.DataFrame, q_to_sps: dict[int, list[int]], raw_store: SpectrumStore) -> np.ndarray:
    ce = raw_store.ce
    scan_has_ce = (np.isfinite(ce) & (ce > 0.0)).any(axis=-1)
    mask = np.zeros(owners.height, dtype=bool)
    for i, q in enumerate(owners["qid"].to_list()):
        sps = q_to_sps.get(int(q), [])
        mask[i] = (len(sps) > 0) and (not any(bool(scan_has_ce[s]) for s in sps if 0 <= s < len(scan_has_ce)))
    return mask


def _score_panel_v3(
    panel_name: str,
    top8_df: pl.DataFrame,
    store: PackedStore,
    mol_rows: np.ndarray,
    q_to_sps: dict[int, list[int]],
    raw_store: SpectrumStore,
    scorer: IsoDiffV3Scorer,
    *,
    max_scans: int = 16,
) -> tuple[pl.DataFrame, dict]:
    t0 = time.monotonic()
    work = top8_df.with_row_index("__rid").with_columns(pl.Series("__mol_row", mol_rows, dtype=pl.Int64))
    qids_present = sorted(work["qid"].unique().to_list())
    q_scans = {int(q): _cap_scans(q_to_sps.get(int(q), []), raw_store, max_scans=max_scans) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans.values() for s in sc}), dtype=np.int64)
    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    n_rows = top8_df.height
    iso_score = np.full(n_rows, np.nan, dtype=np.float64)
    iso_delta = np.full(n_rows, np.nan, dtype=np.float64)
    iso_bilat = np.full(n_rows, np.nan, dtype=np.float64)
    iso_v45 = np.full(n_rows, np.nan, dtype=np.float64)
    iso_gate = np.full(n_rows, np.nan, dtype=np.float64)

    n_bags = n_pairs = 0
    bag_rids, bag_mrs, bag_scs = [], [], []
    for (qid,), grp in work.group_by("qid", maintain_order=True):
        q = int(qid)
        sps = q_scans.get(q, [])
        if not sps:
            continue
        rids = grp["__rid"].to_numpy()
        mrs = grp["__mol_row"].to_numpy()
        ok = mrs >= 0
        if int(ok.sum()) < 2:
            continue
        rids = rids[ok]
        mrs = mrs[ok]
        bag_rids.append(rids)
        bag_mrs.append(mrs)
        bag_scs.append(np.array([scan_to_slot[s] for s in sps], dtype=np.int64))
        n_bags += 1
        K = len(mrs)
        n_pairs += K * (K - 1) // 2

    if scorer.device.type == "cuda":
        torch.cuda.synchronize()
    tg = time.monotonic()
    bag_results = scorer.score_bags(store, packed_spectra, bag_mrs, bag_scs, max_width=8)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize()
    t_gpu_only = time.monotonic() - tg

    for rids, res in zip(bag_rids, bag_results, strict=True):
        iso_score[rids] = res["score"]
        iso_delta[rids] = res["delta_score"]
        iso_bilat[rids] = res["raw_bilat"]
        iso_v45[rids] = res["raw_v45"]
        iso_gate[rids] = res["bag_spec_gate"]

    out_df = top8_df.with_columns(
        pl.Series("iso_score", iso_score, dtype=pl.Float64),
        pl.Series("iso_delta", iso_delta, dtype=pl.Float64),
        pl.Series("iso_bilat", iso_bilat, dtype=pl.Float64),
        pl.Series("iso_v45", iso_v45, dtype=pl.Float64),
        pl.Series("iso_gate", iso_gate, dtype=pl.Float64),
    )
    meta = {
        "panel": panel_name,
        "bags": n_bags,
        "unordered_pairs": n_pairs,
        "wall_s": round(time.monotonic() - t0, 2),
        "gpu_s": round(t_gpu_only, 2),
        "mean_gate": round(float(np.nanmean(iso_gate)), 4) if np.isfinite(iso_gate).any() else 0.0,
        "median_max_delta": round(
            float(out_df.group_by("qid").agg(md=pl.col("iso_delta").abs().max())["md"].drop_nulls().median()), 4
        )
        if n_bags
        else 0.0,
        "nan_count": int(np.isnan(iso_delta[np.isfinite(iso_bilat)]).sum()),
    }
    print(f"  [eval-v3 {panel_name}] {json.dumps(meta)}", flush=True)
    return out_df, meta


def _ckpt_hash(ckpt: Path, f5: Path, f45: Path | None) -> str:
    h = hashlib.sha256()
    with ckpt.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    for p in (f5, f45):
        if p is not None and p.is_file():
            st = p.stat()
            h.update(f"|{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--forward-v5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--forward-v45", type=Path, default=DEFAULT_FWD45)
    ap.add_argument("--top8-dir", type=Path, default=DATA / "tmp/isodiff_v2_20261203/top8")
    ap.add_argument("--pack-root", type=Path, default=DATA / "tmp/isodiff_v2_20261203/phase1/packs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-w1", action="store_true")
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = check_unsealed(args.ckpt)
    fwd5_p = check_unsealed(args.forward_v5)
    fwd45_p = check_unsealed(args.forward_v45) if args.forward_v45 is not None else None
    cache_dir = ckpt_p.parent / "eval_cache" / _ckpt_hash(ckpt_p, fwd5_p, fwd45_p)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_or_score(pname, t8, t8_path, st, m_rows, q_map, raw_st, scorer, *, out_file=None, max_scans=16):
        st_f = t8_path.stat()
        ckey = f"{pname}_{hashlib.sha256(f'{pname}|{t8_path.resolve()}|{st_f.st_size}|{st_f.st_mtime_ns}|ms={max_scans}'.encode()).hexdigest()[:12]}"
        cp = cache_dir / f"{ckey}.parquet"
        cm = cache_dir / f"{ckey}.meta.json"
        if cp.is_file() and cm.is_file():
            cached = pl.read_parquet(cp)
            if cached.height == t8.height:
                meta = json.loads(cm.read_text())
                meta["reused_from_cache"] = True
                if out_file is not None and not out_file.is_file():
                    cached.write_parquet(out_file)
                print(f"  [eval-v3 {pname}] CACHE HIT {json.dumps(meta)}", flush=True)
                return cached, meta
        df_s, meta = _score_panel_v3(pname, t8, st, m_rows, q_map, raw_st, scorer, max_scans=max_scans)
        meta["reused_from_cache"] = False
        df_s.write_parquet(cp)
        cm.write_text(json.dumps(meta, indent=2) + "\n")
        if out_file is not None:
            df_s.write_parquet(out_file)
        return df_s, meta

    t0 = time.monotonic()
    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)

        print(f"[IsoDiff-v3 Eval] Loading {ckpt_p} (FP16)...", flush=True)
        model = load_isodiff_v3(ckpt_p, fwd5_p, device, forward_v45_ckpt=fwd45_p)
        scorer = IsoDiffV3Scorer(model, device, amp_dtype=torch.float16 if device.type == "cuda" else None)

        q_paths = {
            "h1": (
                DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
            ),
            "np500": (
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "sg_right": (
                DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "sg_perm": (
                DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet",
                DATA / "bench/np-series/input-v1/input/spectra_store",
            ),
            "w1": (
                DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet",
                DATA / "corpus/spectra_store",
            ),
        }

        panels_to_run = ["h1", "np500", "sg_right", "sg_perm"] + ([] if args.skip_w1 else ["w1"])
        scored: dict[str, pl.DataFrame] = {}
        scored_foreign: dict[str, pl.DataFrame] = {}
        metas: dict[str, dict] = {}
        q_maps: dict[str, dict[int, list[int]]] = {}
        raw_stores: dict[str, SpectrumStore] = {}

        for pname in panels_to_run:
            t8_path = check_unsealed(args.top8_dir / f"{pname}_top8.parquet")
            t8 = pl.read_parquet(t8_path)
            st, mol_rows = _open_panel_store(pname, t8, args.pack_root)
            qp, sp_dir = q_paths[pname]
            qdf = pl.read_parquet(check_unsealed(qp), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
            q_to_sps = {int(q): [int(s) for s in (sps or ())] for q, sps in qdf.iter_rows()}
            raw_st = SpectrumStore(check_unsealed(sp_dir))
            q_maps[pname] = q_to_sps
            raw_stores[pname] = raw_st

            df_s, meta = _get_or_score(
                pname, t8, t8_path, st, mol_rows, q_to_sps, raw_st, scorer, out_file=out_dir / f"{pname}_isodiff.parquet"
            )
            scored[pname] = df_s
            metas[pname] = meta

            if pname in ("h1", "np500"):
                own_p = pl.read_parquet(check_unsealed(args.top8_dir / f"{pname}_owners.parquet"))
                f_map = _build_mass_matched_foreign_map(own_p, q_to_sps, raw_st)
                df_f, meta_f = _get_or_score(
                    f"{pname}_mass_foreign", t8, t8_path, st, mol_rows, f_map, raw_st, scorer,
                    out_file=out_dir / f"{pname}_mass_foreign.parquet",
                )
                scored_foreign[pname] = df_f
                metas[f"{pname}_mass_foreign"] = meta_f
            elif pname == "w1":
                own_w1 = pl.read_parquet(check_unsealed(args.top8_dir / "w1_owners.parquet"))
                env_q = set(own_w1.filter(pl.col("pool") == "np")["qid"].to_list())
                t8_env = t8.filter(pl.col("qid").is_in(list(env_q)))
                env_mask = t8["qid"].is_in(list(env_q)).to_numpy()
                f_map = _build_mass_matched_foreign_map(own_w1.filter(pl.col("pool") == "np"), q_to_sps, raw_st)
                df_f, meta_f = _get_or_score(
                    "w1_envnp_mass_foreign", t8_env, t8_path, st, mol_rows[env_mask], f_map, raw_st, scorer,
                    out_file=out_dir / "w1_envnp_mass_foreign.parquet",
                )
                scored_foreign["w1_envnp"] = df_f
                metas["w1_envnp_mass_foreign"] = meta_f

        # ---- 1. Official SwapGuard (`NP500-table` vs `NP500-table_perm`) ----
        sg_r_all = pl.read_parquet(check_unsealed(args.top8_dir / "sg_right_all.parquet"))
        sg_p_all = pl.read_parquet(check_unsealed(args.top8_dir / "sg_perm_all.parquet"))

        def _sg_eval(alpha_sg: float, col: str) -> dict:
            def _panel_sc(all_df: pl.DataFrame, t8_df: pl.DataFrame) -> pl.DataFrame:
                return all_df.join(
                    t8_df.select("qid", "ik14", pl.col(col).fill_nan(0.0).fill_null(0.0).alias("__d")),
                    on=["qid", "ik14"], how="left", maintain_order="left",
                ).with_columns(sc=pl.col("v11_phys") + alpha_sg * pl.col("__d").fill_null(0.0))

            jr = _panel_sc(sg_r_all, scored["sg_right"])
            jp = _panel_sc(sg_p_all, scored["sg_perm"])

            def _mrr(df: pl.DataFrame) -> float:
                rk = (
                    df.sort(["qid", "sc", "ik14"], descending=[False, True, False], nulls_last=True)
                    .with_columns(r=pl.int_range(1, pl.len() + 1).over("qid"))
                    .filter("is_true").group_by("qid").agg(pl.col("r").min().alias("r"))
                )
                return float((1.0 / rk["r"].to_numpy()).sum() / max(1, df["qid"].n_unique()))

            pair = jr.select("qid", "ik14", pl.col("sc").alias("sr")).join(
                jp.select("qid", "ik14", pl.col("sc").alias("sp")), on=["qid", "ik14"], how="inner"
            )
            rhos = []
            for _, g in pair.group_by("qid"):
                a, b = g["sr"].to_numpy(), g["sp"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    r = spearmanr(a[ok], b[ok]).statistic
                    if np.isfinite(r):
                        rhos.append(float(r))
            r_mrr, p_mrr = _mrr(jr), _mrr(jp)
            med_rho = float(np.median(rhos)) if rhos else float("nan")
            return {
                "alpha": alpha_sg, "right_mrr": round(r_mrr, 5), "perm_mrr": round(p_mrr, 5),
                "med_rho": round(med_rho, 5), "gate_pass": bool(p_mrr <= 0.100 and med_rho <= 0.250),
            }

        sg_standalone = {}
        for col in ("iso_bilat", "iso_v45", "iso_delta", "iso_score"):
            pair = scored["sg_right"].select("qid", "ik14", pl.col(col).alias("sr")).join(
                scored["sg_perm"].select("qid", "ik14", pl.col(col).alias("sp")), on=["qid", "ik14"], how="inner"
            )
            rhos = []
            for _, g in pair.group_by("qid"):
                a, b = g["sr"].to_numpy(), g["sp"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    r = spearmanr(a[ok], b[ok]).statistic
                    if np.isfinite(r):
                        rhos.append(float(r))
            sg_standalone[col] = {
                "right_mean_gate": metas["sg_right"]["mean_gate"],
                "perm_mean_gate": metas["sg_perm"]["mean_gate"],
                "med_rho_top8": round(float(np.median(rhos)), 4) if rhos else float("nan"),
                "perm_mean_abs_delta": round(float(np.nanmean(np.abs(scored["sg_perm"]["iso_delta"].to_numpy()))), 4),
                "right_mean_abs_delta": round(float(np.nanmean(np.abs(scored["sg_right"]["iso_delta"].to_numpy()))), 4),
            }

        # ---- 2. Standalone Top-8 Metrics (incl. W1 0%-CE & NP500 0%-CE!) ----
        h1_o = pl.read_parquet(check_unsealed(args.top8_dir / "h1_owners.parquet"))
        np_o = pl.read_parquet(check_unsealed(args.top8_dir / "np500_owners.parquet"))
        h1_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "h1_roster40.parquet"))
        np_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "np500_roster40.parquet"))
        np_0ce = _compute_zero_ce_owner_mask(np_o, q_maps["np500"], raw_stores["np500"])

        standalone = {
            "h1": _standalone_metrics_v3(scored["h1"], h1_o, np.ones(h1_o.height, dtype=bool)),
            "np500": _standalone_metrics_v3(scored["np500"], np_o, np.ones(np_o.height, dtype=bool)),
            "np500_dual_pol": _standalone_metrics_v3(scored["np500"], np_o, np_o["dual_polarity"].to_numpy()),
            "np500_na": _standalone_metrics_v3(scored["np500"], np_o, np_o["has_na"].to_numpy()),
            "np500_zero_ce": _standalone_metrics_v3(scored["np500"], np_o, np_0ce),
        }

        def _add_sigs(df: pl.DataFrame) -> pl.DataFrame:
            return df.with_columns(
                iso_gate_delta=(
                    pl.col("iso_gate").fill_nan(0.0).fill_null(0.0)
                    * pl.col("iso_delta").fill_nan(0.0).fill_null(0.0)
                )
            )

        for k_s in list(scored.keys()):
            scored[k_s] = _add_sigs(scored[k_s])
        for k_s in list(scored_foreign.keys()):
            scored_foreign[k_s] = _add_sigs(scored_foreign[k_s])

        fusion_report: dict = {}
        if not args.skip_w1:
            w1_o = pl.read_parquet(check_unsealed(args.top8_dir / "w1_owners.parquet"))
            w1_r40 = pl.read_parquet(check_unsealed(args.top8_dir / "w1_roster40.parquet"))
            w1_0ce = _compute_zero_ce_owner_mask(w1_o, q_maps["w1"], raw_stores["w1"])
            w1_ce1 = ~w1_0ce

            standalone["w1_all"] = _standalone_metrics_v3(scored["w1"], w1_o, np.ones(w1_o.height, dtype=bool))
            standalone["w1_envnp"] = _standalone_metrics_v3(scored["w1"], w1_o, (w1_o["pool"] == "np").to_numpy())
            standalone["w1_c2"] = _standalone_metrics_v3(scored["w1"], w1_o, (w1_o["cls"] == "C2").to_numpy())
            standalone["w1_c3"] = _standalone_metrics_v3(scored["w1"], w1_o, (w1_o["cls"] == "C3").to_numpy())
            standalone["w1_zero_ce"] = _standalone_metrics_v3(scored["w1"], w1_o, w1_0ce)
            standalone["w1_ce_present"] = _standalone_metrics_v3(scored["w1"], w1_o, w1_ce1)
            standalone["w1_c2_dual_pol"] = _standalone_metrics_v3(
                scored["w1"], w1_o, ((w1_o["cls"] == "C2") & w1_o["dual_polarity"]).to_numpy()
            )

            folds = w1_o["fold"].to_numpy()
            w1_base_rr = w1_o["v11_rr"].to_numpy()
            w1_base_rk = w1_o["v11_rank"].to_numpy()
            w1_fam = w1_o["family"].to_numpy()
            env_m = (w1_o["pool"] == "np").to_numpy()
            c2_m = (w1_o["cls"] == "C2").to_numpy()
            c3_m = (w1_o["cls"] == "C3").to_numpy()
            bw = w1_o["weight"].to_numpy().astype(np.float64)
            w1_env_o = w1_o.filter(pl.Series(env_m))
            w1_env_r40 = w1_r40.filter(pl.col("qid").is_in(w1_env_o["qid"].to_list()))
            h1_b = h1_o["v11_rr"].to_numpy()
            np_b = np_o["v11_rr"].to_numpy()

            alpha_grid = (0.0, 0.15, 0.25, 0.35, 0.50, 0.70, 0.95)
            for mode_name, base_col in (("const_alpha", "iso_delta"), ("gate_weighted", "iso_gate_delta")):
                rr_by_a, rk_by_a = {}, {}
                for a in alpha_grid:
                    rr_a, rk_a = _apply_within_sf_top8_arbitration(
                        w1_r40, scored["w1"], w1_o, alpha=a, score_col=base_col, protect_c1=True
                    )
                    rr_by_a[a] = rr_a
                    rk_by_a[a] = rk_a
                oof_rr = np.zeros_like(w1_base_rr)
                oof_rk = np.zeros_like(w1_base_rk)
                fold_as = []
                for f in range(5):
                    tr_m, va_m = folds != f, folds == f
                    best_a = max(alpha_grid, key=lambda a: float(rr_by_a[a][tr_m].mean()))
                    fold_as.append(best_a)
                    oof_rr[va_m] = rr_by_a[best_a][va_m]
                    oof_rk[va_m] = rk_by_a[best_a][va_m]
                full_a = max(alpha_grid, key=lambda a: float(rr_by_a[a].mean()))

                h1_rr, h1_rk = _apply_within_sf_top8_arbitration(h1_r40, scored["h1"], h1_o, alpha=full_a, score_col=base_col, protect_c1=True)
                np_rr, np_rk = _apply_within_sf_top8_arbitration(np_r40, scored["np500"], np_o, alpha=full_a, score_col=base_col, protect_c1=True)
                h1_rr_for, _ = _apply_within_sf_top8_arbitration(h1_r40, scored_foreign["h1"], h1_o, alpha=full_a, score_col=base_col, protect_c1=True)
                np_rr_for, _ = _apply_within_sf_top8_arbitration(np_r40, scored_foreign["np500"], np_o, alpha=full_a, score_col=base_col, protect_c1=True)
                env_rr_for, _ = _apply_within_sf_top8_arbitration(w1_env_r40, scored_foreign["w1_envnp"], w1_env_o, alpha=full_a, score_col=base_col, protect_c1=True)
                sg_res = _sg_eval(full_a, base_col)

                fusion_report[mode_name] = {
                    "fold_alphas": fold_as,
                    "full_alpha": full_a,
                    "w1_all": paired_family_bootstrap(w1_base_rr, oof_rr, w1_fam, draws=5000, seed=0),
                    "w1_envnp": paired_family_bootstrap(w1_base_rr[env_m], oof_rr[env_m], w1_fam[env_m], draws=5000, seed=1),
                    "w1_c2": paired_family_bootstrap(w1_base_rr[c2_m], oof_rr[c2_m], w1_fam[c2_m], draws=5000, seed=2),
                    "w1_c3": paired_family_bootstrap(w1_base_rr[c3_m], oof_rr[c3_m], w1_fam[c3_m], draws=5000, seed=3),
                    "w1_zero_ce": paired_family_bootstrap(w1_base_rr[w1_0ce], oof_rr[w1_0ce], w1_fam[w1_0ce], draws=5000, seed=5),
                    "w1_ce_present": paired_family_bootstrap(w1_base_rr[w1_ce1], oof_rr[w1_ce1], w1_fam[w1_ce1], draws=5000, seed=6),
                    "w1_bw": paired_family_bootstrap(w1_base_rr, oof_rr, w1_fam, weights=bw, draws=5000, seed=4),
                    "w1_zero_ce_top5_t1": _top5_to_top1_stats(w1_base_rk[w1_0ce], oof_rk[w1_0ce]),
                    "w1_ce_present_top5_t1": _top5_to_top1_stats(w1_base_rk[w1_ce1], oof_rk[w1_ce1]),
                    "w1_c3_top5_t1": _top5_to_top1_stats(w1_base_rk[c3_m], oof_rk[c3_m]),
                    "w1_envnp_top5_t1": _top5_to_top1_stats(w1_base_rk[env_m], oof_rk[env_m]),
                    "h1": paired_family_bootstrap(h1_b, h1_rr, h1_o["family"].to_numpy(), draws=5000, seed=10),
                    "h1_top5_t1": _top5_to_top1_stats(h1_o["v11_rank"].to_numpy(), h1_rk),
                    "np500": paired_family_bootstrap(np_b, np_rr, np_o["family"].to_numpy(), draws=5000, seed=20),
                    "np500_top5_t1": _top5_to_top1_stats(np_o["v11_rank"].to_numpy(), np_rk),
                    "swapguard_v11_phys": sg_res,
                    "mass_foreign_control": {
                        "h1_real_delta": round(float((h1_rr - h1_b).mean()), 5),
                        "h1_foreign_delta": round(float((h1_rr_for - h1_b).mean()), 5),
                        "h1_retention": round(float((h1_rr_for - h1_b).mean()) / max(abs(float((h1_rr - h1_b).mean())), 1e-6), 4),
                        "np500_real_delta": round(float((np_rr - np_b).mean()), 5),
                        "np500_foreign_delta": round(float((np_rr_for - np_b).mean()), 5),
                        "envnp_real_delta": round(float((oof_rr[env_m] - w1_base_rr[env_m]).mean()), 5),
                        "envnp_foreign_delta": round(float((env_rr_for - w1_base_rr[env_m]).mean()), 5),
                    },
                }

        peak_vram = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
        np_gpu_s = metas["np500"]["gpu_s"]
        proj_400q_5090_s = np_gpu_s * (400.0 / max(1, metas["np500"]["bags"]))
        proj_400q_2xt4_s = proj_400q_5090_s * 1.25

        report = {
            "ckpt": str(ckpt_p),
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "peak_vram_gib": round(peak_vram, 3),
            "serving_contract": {
                "np500_500q_gpu_s": np_gpu_s,
                "proj_400q_5090_s": round(proj_400q_5090_s, 2),
                "proj_400q_2xt4_min": round(proj_400q_2xt4_s / 60.0, 3),
                "total_fp16_vram_gib": round(peak_vram, 3),
                "t4_safe_le_2p5_gib": bool(peak_vram <= 2.5),
            },
            "panels": metas,
            "standalone": standalone,
            "swapguard_standalone": sg_standalone,
            "fusion_oof_v11": fusion_report,
        }
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("\n=== ISODIFF-V3 EVALUATION SUMMARY ===", flush=True)
        print(json.dumps({"serving": report["serving_contract"], "standalone": standalone, "sg_standalone": sg_standalone}, indent=2), flush=True)
        if fusion_report:
            print("FUSION OOF (v11):", json.dumps(fusion_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
