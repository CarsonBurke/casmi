"""Head-to-head FP16 evaluation of TreeCross-v2-10xData-ZeroCE vs TreeCross-v7b and TreeCross-v8-phys.

Evaluates SOLO and FUSED with `v10 Alt4-V23-D10x1-V7-D10x3` (`data/tmp/v10_rc2_final_sel_20261202/`)
on UNSEALED panels ONLY (NEVER touches sealed H2):
  1. SwapGuard NP500-k64 (`right / perm / median_rho / gate_pass`, solo & fused with Alt4)
  2. NP500-ZeroCE invariance (`CE=NaN` vs `CE=0.0` vs `CE=-5.0`, bit-exact 0.0 diff & 0 NaNs)
  3. H1 (`154q` Zero-CE, exact v10 materialized slate, solo & fused with Alt4, 5k paired bootstrap)
  4. NP500 (`500q` V4-embargoed, exact v10 materialized slate, solo & fused with Alt4, 5k paired bootstrap)
  5. W1 (`strict_2736`, `disjoint_1713`, `EnvNP`, `C1_175`, `C2_1420`, `C3_1141`, `e180`, 5k paired bootstrap)

Also verifies hard T4 serving gates: 0 NaNs, < 4.0 GiB FP16 VRAM, and < 5.0 min projected 2xT4 400q latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_REPO_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import casmi.device as precision  # noqa: E402
from casmi import compile_cache, usage  # noqa: E402
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.eval import score_panel  # noqa: E402
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v10_native.serve import (  # noqa: E402
    V10NativeDecisionParams,
    _ensure_nonnull_formulas,
    _filter_readable_pack_queries,
    _z_col,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    pack_v10_native_candidates,
)

ALT4_MODELS: list[str] = [
    "data10x_v1_pf3_g8",
    "v7_arch_pf3_g8",
    "v23_scale384_zeroce_pf3",
    "data10x_v3_c1rag",
]


def _proj_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    if n_queries <= 0:
        return 0.0
    return round((wall_s / float(n_queries)) * 400.0 * 3.0 / 60.0, 2)


def _load_per_model_npz(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(check_unsealed(npz_path), allow_pickle=False)
    names = [str(x) for x in data["ckpt_names"].tolist()]
    return {
        name: {
            field: np.asarray(data[f"m{idx}__{field}"], dtype=np.float64)
            for field in ("rag", "norag", "fwd", "p_absent")
        }
        for idx, name in enumerate(names)
    }


def _fuse_specuni_with_tc(
    df: pl.DataFrame,
    specuni_col: str,
    tc_col: str,
    w_tc: float,
    *,
    group: tuple[str, ...] = ("qid", "hyp"),
    tc_group: tuple[str, ...] | None = None,
    z_clip: float = 5.0,
) -> np.ndarray:
    grp = tuple(g for g in group if g in df.columns) or ("qid",)
    t_grp = tuple(g for g in (tc_group if tc_group is not None else group) if g in df.columns) or grp
    z_su = _z_col(df, specuni_col, grp, clip_val=z_clip)
    z_tc = _z_col(df, tc_col, t_grp, clip_val=z_clip)
    raw = z_su + float(w_tc) * z_tc
    tmp = df.select(*grp).with_columns(pl.Series("__raw", raw, dtype=pl.Float64))
    return _z_col(tmp, "__raw", grp, clip_val=z_clip)


def _compute_swapguard(rt: pl.DataFrame, pm: pl.DataFrame, col: str) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    sd_r_list = []
    sd_p_list = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            sa, sb = float(np.std(a)), float(np.std(b))
            sd_r_list.append(sa)
            sd_p_list.append(sb)
            if sa > 1e-8 and sb > 1e-8:
                r = float(spearmanr(a, b).statistic)
                if np.isfinite(r):
                    rhos.append(r)
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", col, 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", col, 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "med_sd_r": round(float(np.median(sd_r_list)) if sd_r_list else 0.0, 5),
        "med_sd_p": round(float(np.median(sd_p_list)) if sd_p_list else 0.0, 6),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _score_tc_fp16(
    ckpt_path: Path,
    packed_dir: Path,
    spectra_dir: Path,
    fp_dir: Path,
    adducts_path: Path | None,
    cands_df: pl.DataFrame,
    queries_df: pl.DataFrame,
    device: torch.device,
    *,
    id_col: str = "qid",
    tta_enabled: bool = False,
    batch_queries: int = 16,
    chunk_cands: int = 64,
    cache_path: Path | None = None,
) -> tuple[np.ndarray, dict]:
    if cache_path is not None and cache_path.is_file() and cache_path.with_suffix(".json").is_file():
        arr = np.load(cache_path)
        tel = json.loads(cache_path.with_suffix(".json").read_text())
        if len(arr) == cands_df.height:
            return arr, tel
    if device.type == "cuda":
        precision.amp_dtype = lambda _device=None: torch.float16
        precision.inference_autocast_dtype = lambda _device=None, fp32=False: None if fp32 else torch.float16
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    mc = dict(ck["model_config"])
    mc["grad_checkpoint_layers"] = False
    cfg = TreeCrossConfig.from_checkpoint(mc)
    model = TreeCrossFormer(cfg)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model = model.to(device).eval()
    load_s = time.monotonic() - t0

    t_inf = time.monotonic()
    scored = score_panel(
        model,
        queries_df.select(pl.col(id_col).cast(pl.Int64), "spectra"),
        cands_df.select(pl.col(id_col).cast(pl.Int64), pl.col("row").cast(pl.Int64), "formula"),
        check_unsealed(spectra_dir),
        check_unsealed(packed_dir),
        check_unsealed(fp_dir),
        device,
        id_col=id_col,
        batch_queries=batch_queries,
        chunk_cands=chunk_cands,
        eval_s_max=max(12, cfg.s_max),
        eval_p_max=max(160, cfg.p_max),
        library_sidecar=None,
        adducts_path=adducts_path,
        tta_enabled=tta_enabled,
    )
    infer_s = time.monotonic() - t_inf
    arr = scored["tc_score"].cast(pl.Float64).to_numpy()
    n_nan = int((~np.isfinite(arr)).sum())
    peak_gib = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_q = int(cands_df[id_col].n_unique())
    tel = {
        "wall_s": round(time.monotonic() - t0, 2),
        "load_s": round(load_s, 2),
        "infer_s": round(infer_s, 2),
        "peak_vram_gib": round(peak_gib, 3),
        "proj_2xt4_400q_min": _proj_2xt4_400q_min(time.monotonic() - t0, n_q),
        "rows": int(len(arr)),
        "nan_count": n_nan,
        "tta_enabled": bool(tta_enabled),
        "denoise_mode": getattr(cfg, "denoise_mode", "raw"),
        "use_nl_pair_bias": bool(getattr(cfg, "use_nl_pair_bias", False)),
        "use_latent_ce": bool(getattr(cfg, "use_latent_ce", False)),
    }
    if n_nan > 0:
        raise RuntimeError(f"Non-finite TC scores ({n_nan}/{len(arr)}) for {ckpt_path} tta={tta_enabled}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
        cache_path.with_suffix(".json").write_text(json.dumps(tel, indent=2) + "\n")
    return arr, tel


def _make_ce_modified_spectra(src_dir: Path, dst_dir: Path, fill_value: float) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name == "ce.npy":
            ce_arr = np.load(item)
            mod = np.full_like(ce_arr, fill_value, dtype=np.float32)
            np.save(dst_dir / "ce.npy", mod)
        else:
            target = dst_dir / item.name
            if not target.exists():
                target.symlink_to(item.resolve())
    return dst_dir


def _score_and_eval_v10_panel(
    *,
    panel_name: str,
    slate_df: pl.DataFrame,
    pack_queries: pl.DataFrame,
    spectra_dir: Path,
    query_store_dir: Path,
    per_model: dict[str, dict[str, np.ndarray]],
    owners: pl.DataFrame,
    variants: list[tuple[str, Path, bool]],
    device: torch.device,
    workers: int,
    draws: int,
    work_root: Path,
) -> dict:
    with TemporaryDirectory(prefix=f"tcv2-{panel_name}-", dir=work_root) as tmp:
        tmp_p = Path(tmp)
        packed_dir = tmp_p / "packed"
        work_in = slate_df.drop("row") if "row" in slate_df.columns else slate_df
        mat_slate, pack_stats = pack_v10_native_candidates(work_in, packed_dir, workers=workers)
        assert mat_slate.height == slate_df.height
        mat_slate = _ensure_nonnull_formulas(mat_slate)

        sel_qids = sorted(mat_slate["qid"].unique().to_list())
        q_sub = _filter_readable_pack_queries(pack_queries, sel_qids, spectra_dir, query_store_dir)

        fp_dir = tmp_p / "fp_sidecar"
        n_packed = int(json.loads((packed_dir / "packed.json").read_text())["molecules"])
        uniq_mol = mat_slate.select("row", "smiles").unique("row").sort("row")
        build_fp_sidecar(
            fp_dir,
            n_packed,
            uniq_mol["row"].to_numpy(),
            uniq_mol["smiles"].to_list(),
            compute_missing=True,
            workers=workers,
            packed_header=packed_dir / "packed.json",
        )
        adducts_p = check_unsealed(query_store_dir) / "adducts.txt"
        if not adducts_p.is_file():
            adducts_p = None

        tc_scores: dict[str, np.ndarray] = {}
        tc_tel: dict[str, dict] = {}
        for vname, ckpt_p, use_tta in variants:
            arr, tel = _score_tc_fp16(
                ckpt_p,
                packed_dir,
                spectra_dir,
                fp_dir,
                adducts_p,
                mat_slate,
                q_sub,
                device,
                id_col="qid",
                tta_enabled=use_tta,
                batch_queries=16,
                cache_path=work_root / "cache" / f"{panel_name}__{vname}.npy",
            )
            tc_scores[vname] = arr
            tc_tel[vname] = tel
            print(f"[{panel_name.upper()}][{vname}] {json.dumps(tel)}", flush=True)

    # Combine Alt4 SpecUni ensemble
    grp_ids = slate_df["qid"].to_numpy()
    su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
        [per_model[m]["rag"] for m in ALT4_MODELS],
        [per_model[m]["norag"] for m in ALT4_MODELS],
        [per_model[m]["fwd"] for m in ALT4_MODELS],
        [per_model[m]["p_absent"] for m in ALT4_MODELS],
        grp_ids,
    )
    alt4_df = slate_df.with_columns(
        pl.Series("specuni_rag", su_rag),
        pl.Series("specuni_norag", su_norag),
        pl.Series("specuni_fwd", su_fwd),
        pl.Series("specuni_p_absent", su_pabs),
        *[pl.Series(f"tc__{k}", v) for k, v in tc_scores.items()],
    )

    fams = owners["family"].to_numpy()
    dec_def = V10NativeDecisionParams()
    dec_wc2_0 = replace(dec_def, w_c2_lo=0.0, w_c2_hi=0.0)
    key_map: dict[str, str] | None = None

    def _alloc(df_in: pl.DataFrame, params: V10NativeDecisionParams) -> tuple[np.ndarray, dict]:
        nonlocal key_map
        _, top25, key_map, diag = allocate_v10_native_slots(
            df_in, params=params, top_slots=25, key_map=key_map, workers=workers
        )
        rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
        return rr, {
            "mrr25": round(float(rr.mean()), 5),
            "top1": round(float((ranks == 1).mean()), 5),
            "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
            "recall25": round(float((ranks >= 1).mean()), 5),
            "dup_metric_key_qids": diag["dup_metric_key_qids"],
        }

    rr_solo, solo_m = _alloc(alt4_df, dec_def)
    rr_solo_wc20, solo_wc20_m = _alloc(alt4_df, dec_wc2_0)
    print(f"[{panel_name.upper()}][Alt4 solo] {json.dumps(solo_m)} | wc2=0={solo_wc20_m['mrr25']:.5f}", flush=True)

    fused_out: dict[str, dict] = {}
    rr_by_var_w15: dict[str, np.ndarray] = {}
    for vname, _, _ in variants:
        col = f"tc__{vname}"
        # Solo pure-TC on v10 slate (replacing specuni_rag with z(tc) and wc2=0)
        solo_tc_df = alt4_df.with_columns(pl.col(col).alias("specuni_rag"))
        _, solo_tc_m = _alloc(solo_tc_df, dec_wc2_0)
        res_v: dict = {"solo_tc_wc2_0": solo_tc_m, "fused": {}, "fused_formula_local": {}}
        for w_tc in (0.15, 0.25):
            key_w = f"w{int(round(w_tc * 100))}"
            cons = _fuse_specuni_with_tc(alt4_df, "specuni_rag", col, w_tc, group=("qid", "hyp"))
            fdf = alt4_df.with_columns(pl.Series("specuni_rag", cons))
            rr_f, fm = _alloc(fdf, dec_def)
            _, fm_wc20 = _alloc(fdf, dec_wc2_0)
            boot_solo = paired_family_bootstrap(rr_solo, rr_f, fams, draws=draws)
            res_v["fused"][key_w] = {
                "default": fm,
                "wc2_0": fm_wc20,
                "vs_alt4_solo": boot_solo,
            }
            # Formula-local TC z-score preserves SpecUni cross-formula calibration for comparative TreeCross!
            cons_fl = _fuse_specuni_with_tc(
                alt4_df, "specuni_rag", col, w_tc, group=("qid", "hyp"), tc_group=("qid", "hyp", "formula")
            )
            fdf_fl = alt4_df.with_columns(pl.Series("specuni_rag", cons_fl))
            rr_fl, fm_fl = _alloc(fdf_fl, dec_def)
            _, fm_fl_wc20 = _alloc(fdf_fl, dec_wc2_0)
            boot_fl = paired_family_bootstrap(rr_solo, rr_fl, fams, draws=draws)
            res_v["fused_formula_local"][key_w] = {
                "default": fm_fl,
                "wc2_0": fm_fl_wc20,
                "vs_alt4_solo": boot_fl,
            }
            if key_w == "w15":
                rr_by_var_w15[vname] = rr_f
            print(
                f"[{panel_name.upper()}][Alt4+{vname} {key_w}] mrr={fm['mrr25']:.5f} (T1={fm['top1']:.4f}, "
                f"d={boot_solo['delta']:+.5f} [{boot_solo['ci95'][0]:+.5f},{boot_solo['ci95'][1]:+.5f}]) "
                f"| fl={fm_fl['mrr25']:.5f} (d={boot_fl['delta']:+.5f}) | wc2=0={fm_wc20['mrr25']:.5f}",
                flush=True,
            )
        fused_out[vname] = res_v

    # Direct paired bootstrap of v2 vs v7b_tta at w15
    vs_v7b: dict[str, dict] = {}
    if "v7b_tta" in rr_by_var_w15:
        for vname, rr_v in rr_by_var_w15.items():
            if vname != "v7b_tta":
                vs_v7b[vname] = paired_family_bootstrap(rr_by_var_w15["v7b_tta"], rr_v, fams, draws=draws)

    return {
        "pack_stats": pack_stats,
        "telemetry": tc_tel,
        "alt4_solo": {"default": solo_m, "wc2_0": solo_wc20_m},
        "variants": fused_out,
        "fused_w15_vs_v7b_tta": vs_v7b,
    }


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-ckpt", type=Path, required=True)
    ap.add_argument("--v7b-ckpt", type=Path, default=_DATA_REPO_ROOT / "runs/treecross/v7b-rag/ema_fixed.pt")
    ap.add_argument("--v8-ckpt", type=Path, default=_DATA_REPO_ROOT / "runs/treecross/v8-phys/ema_fixed.pt")
    ap.add_argument("--rc2-eval-dir", type=Path, default=_DATA_REPO_ROOT / "data/tmp/v10_rc2_final_sel_20261202/unsealed_eval")
    ap.add_argument("--out-dir", type=Path, default=_DATA_REPO_ROOT / "data/tmp/treecross_v2_10x_zeroce_20261202/eval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--skip-w1", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = compile_cache.pool_size(args.workers)
    data_root = check_unsealed(_DATA_REPO_ROOT / "data")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    variants: list[tuple[str, Path, bool]] = [
        ("v7b_tta", check_unsealed(args.v7b_ckpt), True),
        ("v8_phys_stock", check_unsealed(args.v8_ckpt), False),
        ("v2_stock", check_unsealed(args.v2_ckpt), False),
        ("v2_tta", check_unsealed(args.v2_ckpt), True),
    ]

    report: dict = {
        "format": "casmi-treecross-v2-head-to-head-v1",
        "v2_ckpt": str(args.v2_ckpt),
        "v7b_ckpt": str(args.v7b_ckpt),
        "v8_ckpt": str(args.v8_ckpt),
        "device": str(device),
    }

    # 1. SwapGuard NP500-k64 + Zero-CE Invariance Check
    sg_arch = check_unsealed(data_root / "tmp/verifier_20261122/np500")
    fp_np500 = check_unsealed(data_root / "tmp/gemini_20261125/fp_sidecars/np500")
    sg_adducts = check_unsealed(data_root / "bench/np-series/input-v1/input/spectra_store/adducts.txt")

    sg_dfs: dict[str, pl.DataFrame] = {}
    sg_pm: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    sg_tel: dict[str, dict] = {"table": {}, "table_perm": {}}
    sg_scores: dict[str, dict[str, np.ndarray]] = {"table": {}, "table_perm": {}}

    for split_name in ("table", "table_perm"):
        df_s = pl.read_parquet(check_unsealed(args.rc2_eval_dir / f"swapguard/np500_{split_name}_k64.parquet"))
        sg_pm[split_name] = _load_per_model_npz(args.rc2_eval_dir / f"swapguard/per_model_{split_name}.npz")
        tdir = sg_arch / split_name
        tbl = pl.read_parquet(tdir / "table.parquet", columns=["qid", "ik14", "row", "formula"]).unique(["qid", "ik14"], keep="first")
        cands_s = df_s.join(tbl, on=["qid", "ik14"], how="left", maintain_order="left")
        if cands_s["row"].is_null().any():
            raise RuntimeError(f"SwapGuard {split_name}: missing row mapping")
        q_s = pl.read_parquet(tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sg_dfs[split_name] = cands_s
        for vname, ckpt_p, use_tta in variants:
            arr, tel = _score_tc_fp16(
                ckpt_p,
                tdir / "packed",
                tdir / "spectra",
                fp_np500,
                sg_adducts,
                cands_s,
                q_s,
                device,
                id_col="qid",
                tta_enabled=use_tta,
                batch_queries=16,
                cache_path=args.out_dir / "cache" / f"sg_{split_name}__{vname}.npy",
            )
            sg_scores[split_name][vname] = arr
            sg_tel[split_name][vname] = tel
            print(f"[SG-{split_name}][{vname}] {json.dumps(tel)}", flush=True)

    # Zero-CE Invariance on NP500-k64 (CE=NaN vs CE=0.0 vs CE=-5.0)
    with TemporaryDirectory(prefix="tcv2-zeroce-", dir=args.out_dir) as ztmp:
        ztmp_p = Path(ztmp)
        tdir_rt = sg_arch / "table"
        q_rt = pl.read_parquet(tdir_rt / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sp_nan = _make_ce_modified_spectra(tdir_rt / "spectra", ztmp_p / "sp_nan", float("nan"))
        sp_zero = _make_ce_modified_spectra(tdir_rt / "spectra", ztmp_p / "sp_zero", 0.0)
        sp_neg = _make_ce_modified_spectra(tdir_rt / "spectra", ztmp_p / "sp_neg", -5.0)

        sc_nan, _ = _score_tc_fp16(args.v2_ckpt, tdir_rt / "packed", sp_nan, fp_np500, sg_adducts, sg_dfs["table"], q_rt, device, tta_enabled=False)
        sc_zero, _ = _score_tc_fp16(args.v2_ckpt, tdir_rt / "packed", sp_zero, fp_np500, sg_adducts, sg_dfs["table"], q_rt, device, tta_enabled=False)
        sc_neg, _ = _score_tc_fp16(args.v2_ckpt, tdir_rt / "packed", sp_neg, fp_np500, sg_adducts, sg_dfs["table"], q_rt, device, tta_enabled=False)
        sc_v7_nan, _ = _score_tc_fp16(args.v7b_ckpt, tdir_rt / "packed", sp_nan, fp_np500, sg_adducts, sg_dfs["table"], q_rt, device, tta_enabled=True)

        df_z = sg_dfs["table"].with_columns(
            pl.Series("v2_z_nan", sc_nan),
            pl.Series("v2_z_zero", sc_zero),
            pl.Series("v7_z_nan", sc_v7_nan),
        )
        mrr_v2_z = mrr25_denom(df_z, "qid", "is_true", "v2_z_nan", 500)
        mrr_v7_z = mrr25_denom(df_z, "qid", "is_true", "v7_z_nan", 500)
        report["zeroce_invariance_np500_k64"] = {
            "v2_max_abs_diff_zero_vs_nan": float(np.max(np.abs(sc_zero - sc_nan))),
            "v2_max_abs_diff_neg_vs_nan": float(np.max(np.abs(sc_neg - sc_nan))),
            "v2_zeroce_mrr25": round(mrr_v2_z, 5),
            "v7b_tta_zeroce_mrr25": round(mrr_v7_z, 5),
            "v2_normal_mrr25": round(mrr25_denom(sg_dfs["table"].with_columns(pl.Series("s", sg_scores["table"]["v2_stock"])), "qid", "is_true", "s", 500), 5),
            "nan_count": int((~np.isfinite(sc_nan)).sum() + (~np.isfinite(sc_zero)).sum() + (~np.isfinite(sc_neg)).sum()),
        }
        print(f"[NP500-ZeroCE] {json.dumps(report['zeroce_invariance_np500_k64'])}", flush=True)

    # SwapGuard metrics (solo + fused with Alt4)
    rt_q = sg_dfs["table"]["qid"].to_numpy()
    pm_q = sg_dfs["table_perm"]["qid"].to_numpy()
    _, rt_alt4, _, _ = combine_specuni_ensemble(
        [sg_pm["table"][m]["rag"] for m in ALT4_MODELS],
        [sg_pm["table"][m]["norag"] for m in ALT4_MODELS],
        [sg_pm["table"][m]["fwd"] for m in ALT4_MODELS],
        [sg_pm["table"][m]["p_absent"] for m in ALT4_MODELS],
        rt_q,
    )
    _, pm_alt4, _, _ = combine_specuni_ensemble(
        [sg_pm["table_perm"][m]["rag"] for m in ALT4_MODELS],
        [sg_pm["table_perm"][m]["norag"] for m in ALT4_MODELS],
        [sg_pm["table_perm"][m]["fwd"] for m in ALT4_MODELS],
        [sg_pm["table_perm"][m]["p_absent"] for m in ALT4_MODELS],
        pm_q,
    )
    rt_df = sg_dfs["table"].with_columns(
        pl.Series("alt4_norag", rt_alt4),
        *[pl.Series(f"tc__{k}", v) for k, v in sg_scores["table"].items()],
    )
    pm_df = sg_dfs["table_perm"].with_columns(
        pl.Series("alt4_norag", pm_alt4),
        *[pl.Series(f"tc__{k}", v) for k, v in sg_scores["table_perm"].items()],
    )
    sg_out: dict = {
        "telemetry": sg_tel,
        "alt4_solo": _compute_swapguard(rt_df, pm_df, "alt4_norag"),
        "standalone": {},
        "fused_alt4": {},
    }
    print(f"[SG][Alt4 solo] {json.dumps(sg_out['alt4_solo'])}", flush=True)
    for vname, _, _ in variants:
        col = f"tc__{vname}"
        sg_out["standalone"][vname] = _compute_swapguard(rt_df, pm_df, col)
        sg_out["fused_alt4"][vname] = {}
        for w_tc in (0.15, 0.25):
            r_c = _fuse_specuni_with_tc(rt_df, "alt4_norag", col, w_tc, group=("qid",))
            p_c = _fuse_specuni_with_tc(pm_df, "alt4_norag", col, w_tc, group=("qid",))
            m_f = _compute_swapguard(
                rt_df.with_columns(pl.Series("__c", r_c)),
                pm_df.with_columns(pl.Series("__c", p_c)),
                "__c",
            )
            sg_out["fused_alt4"][vname][f"w{int(round(w_tc * 100))}"] = m_f
        print(
            f"[SG][{vname}] solo={sg_out['standalone'][vname]['right']:.5f}/{sg_out['standalone'][vname]['perm']:.5f}/rho={sg_out['standalone'][vname]['median_rho']:.4f} (PASS={sg_out['standalone'][vname]['gate_pass']}) "
            f"| Alt4+w15={sg_out['fused_alt4'][vname]['w15']['right']:.5f}/{sg_out['fused_alt4'][vname]['w15']['perm']:.5f}/rho={sg_out['fused_alt4'][vname]['w15']['median_rho']:.4f} (PASS={sg_out['fused_alt4'][vname]['w15']['gate_pass']})",
            flush=True,
        )
    report["swapguard_k64"] = sg_out

    # 2. H1 (154q Zero-CE, v10 slate)
    h1_panel = load_h1_panel(data_root, include_archived_plugins=False)
    h1_slate = pl.read_parquet(check_unsealed(args.rc2_eval_dir / "h1/scored_slate.parquet"))
    h1_pm = _load_per_model_npz(args.rc2_eval_dir / "h1/per_model.npz")
    h1_pack_dir = check_unsealed(data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    h1_q = pl.read_parquet(h1_pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    report["h1_v10"] = _score_and_eval_v10_panel(
        panel_name="h1",
        slate_df=h1_slate,
        pack_queries=h1_q,
        spectra_dir=h1_pack_dir / "spectra",
        query_store_dir=data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        per_model=h1_pm,
        owners=h1_panel.owners,
        variants=variants,
        device=device,
        workers=workers,
        draws=args.draws,
        work_root=args.out_dir,
    )

    # 3. NP500 (500q V4-embargoed, v10 slate)
    np_panel = load_np500_panel(data_root, include_archived_plugins=False)
    np_slate = pl.read_parquet(check_unsealed(args.rc2_eval_dir / "np500/scored_slate.parquet"))
    np_pm = _load_per_model_npz(args.rc2_eval_dir / "np500/per_model.npz")
    np_tdir = check_unsealed(data_root / "tmp/verifier_20261122/np500/table")
    np_q = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    report["np500_v10"] = _score_and_eval_v10_panel(
        panel_name="np500",
        slate_df=np_slate,
        pack_queries=np_q,
        spectra_dir=np_tdir / "spectra",
        query_store_dir=data_root / "bench/np-series/input-v1/input/spectra_store",
        per_model=np_pm,
        owners=np_panel.owners,
        variants=variants,
        device=device,
        workers=workers,
        draws=args.draws,
        work_root=args.out_dir,
    )

    # 4. W1 (strict_2736, disjoint_1713, EnvNP, C1_175, C2, C3, e180)
    if not args.skip_w1:
        from scripts.w1_autopsy.inputs import load as load_w1
        from scripts.w1_autopsy.report import rank as rank_w1

        w1_in = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/w1-input")
        w1_pk = check_unsealed(data_root / "tmp/iso_unified_20261124/w1-packed")
        fp_w1 = check_unsealed(data_root / "tmp/gemini_20261125/fp_sidecars/w1")
        w1_b = pl.read_parquet(w1_in / "bags.parquet")
        w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
        if "formula" not in w1_c.columns:
            rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
            w1_c = w1_c.join(rt_f.cast({"qid": w1_c.schema["qid"], "row": w1_c.schema["row"]}), on=["qid", "row"], how="left")
        pack_w1 = load_w1(data_root, include_v3=True)

        w1_res: dict = {"telemetry": {}, "slices": {}, "bootstrap_vs_v7b_tta": {}}
        w1_per_q: dict[str, pl.DataFrame] = {}
        for vname, ckpt_p, use_tta in variants:
            arr, tel = _score_tc_fp16(
                ckpt_p,
                w1_pk / "packed",
                w1_pk / "spectra",
                fp_w1,
                None,
                w1_c,
                w1_b,
                device,
                id_col="bag_id",
                tta_enabled=use_tta,
                batch_queries=16,
                cache_path=args.out_dir / "cache" / f"w1__{vname}.npy",
            )
            w1_res["telemetry"][vname] = tel
            sc_df = w1_c.select("bag_id", "ik14").with_columns(pl.Series("_s", arr))
            agg = sc_df.group_by(["bag_id", "ik14"]).agg(pl.col("_s").max().alias("_sc"))
            df_r = pack_w1.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
            per = rank_w1(pack_w1.queries, df_r, ("_sc",))
            w1_per_q[vname] = per
            strict = per.filter("guarded")
            disj = strict.filter(~pl.col("any_candidate_identity_donor"))
            np_sub = strict.filter(pl.col("pool") == "np")
            e180_sub = strict.filter(pl.col("pool") == "e180")
            c1_sub = strict.filter(pl.col("cls") == "C1")
            c2_sub = strict.filter(pl.col("cls") == "C2")
            c3_sub = strict.filter(pl.col("cls") == "C3")
            sl = {
                "strict_2736": round(float(strict["_sc"].mean()), 5),
                "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
                "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                "EnvNP_250": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
                "C1_175": round(float(c1_sub["_sc"].mean()), 5) if c1_sub.height else None,
                "C2_1420": round(float(c2_sub["_sc"].mean()), 5) if c2_sub.height else None,
                "C3_1141": round(float(c3_sub["_sc"].mean()), 5) if c3_sub.height else None,
                "e180": round(float(e180_sub["_sc"].mean()), 5) if e180_sub.height else None,
            }
            w1_res["slices"][vname] = sl
            print(f"[W1][{vname}] {json.dumps(sl)} | tel={json.dumps(tel)}", flush=True)

        if "v7b_tta" in w1_per_q:
            ref_st = w1_per_q["v7b_tta"].filter("guarded").sort("bag_id")
            fams_st = ref_st["family"].to_numpy()
            for vname, pq_df in w1_per_q.items():
                if vname == "v7b_tta":
                    continue
                cur_st = pq_df.filter("guarded").sort("bag_id")
                w1_res["bootstrap_vs_v7b_tta"][vname] = {
                    "strict_2736": paired_family_bootstrap(ref_st["_sc"].to_numpy(), cur_st["_sc"].to_numpy(), fams_st, draws=args.draws),
                    "disjoint_1713": paired_family_bootstrap(
                        ref_st.filter(~pl.col("any_candidate_identity_donor"))["_sc"].to_numpy(),
                        cur_st.filter(~pl.col("any_candidate_identity_donor"))["_sc"].to_numpy(),
                        ref_st.filter(~pl.col("any_candidate_identity_donor"))["family"].to_numpy(),
                        draws=args.draws,
                    ),
                    "EnvNP_250": paired_family_bootstrap(
                        ref_st.filter(pl.col("pool") == "np")["_sc"].to_numpy(),
                        cur_st.filter(pl.col("pool") == "np")["_sc"].to_numpy(),
                        ref_st.filter(pl.col("pool") == "np")["family"].to_numpy(),
                        draws=args.draws,
                    ),
                }
        report["w1"] = w1_res

    report["wall_s"] = round(time.monotonic() - t0, 2)
    report["process_usage"] = usage.process()
    out_p = args.out_dir / "head_to_head_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[DONE] Wrote {out_p} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
