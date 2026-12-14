from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import metric_keys
from casmi.pipeline.crossfit import ROOT, c1_gate, catalogue, folds, inference, lb_calibrate, panel, roster

TRAIN = ROOT / "data/raw/competition/train.parquet"
EXT_LIB = ROOT / "data/library_open_v2"
MASSBANK_2026 = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
CLEAN_EXT_V1 = ROOT / "data/cache/clean_ext_spectral_lib_v1.parquet"
OPEN_EXT_V4 = ROOT / "data/tmp/crossfit_20261212/open_ext_v4_ms2_hr.parquet"
OPEN_EXT_V3 = ROOT / "data/tmp/crossfit_20261212/open_ext_netnew_ms2_hr.parquet"
OPEN_EXT_WAVE2 = ROOT / "data/tmp/crossfit_20261212/open_ext_wave2_ms2_hr.parquet"
OUT = panel.RUNS / "c1_gate"
FEATURES_SCHEMA_V2 = "c1_lib_features_v2"
FEATURES_SCHEMA_V4 = "c1_lib_features_v4"
FEATURES_SCHEMA_V5 = "c1_lib_features_v5_neural"
FEATURES_SCHEMA_V5_OOF = "c1_lib_features_v5_neural_oof"
FEATURES_SCHEMA_V6_OOF = "c1_lib_features_v6_c1v5_oof"
LIB_FEATURE_SCHEMA = {
    "batch": pl.Int64,
    "molecule_id": pl.String,
    "rank": pl.Int64,
    "key": pl.String,
    "ik14": pl.String,
    "smiles": pl.String,
    "s1": pl.Float64,
    "s1_mean": pl.Float64,
    "s2": pl.Float64,
    "margin": pl.Float64,
    "s_noprec": pl.Float64,
    "s_noprec_mean": pl.Float64,
    "s_noprec_margin": pl.Float64,
    "modcos_nl": pl.Float64,
    "modcos_nl_mean": pl.Float64,
    "s_logcos": pl.Float64,
    "s_logcos_mean": pl.Float64,
    "min_expl_int": pl.Float64,
    "max_unm_int": pl.Float64,
    "frac_scans_ge50": pl.Float64,
    "n_matched_frag": pl.Int64,
    "n_frag": pl.Int64,
    "same_adduct": pl.Float64,
    "pmz_err_ppm": pl.Float64,
    "n_ge50": pl.Int64,
    "n_ge70": pl.Int64,
    "n_ge80": pl.Int64,
    "gap_to_best": pl.Float64,
    "rank_score": pl.Float64,
    "bitp_cos": pl.Float64,
    "bitq_pearson": pl.Float64,
}


def _load_own_map_and_mol_keys() -> tuple[dict[str, str], dict[int, set[str]]]:
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "train_ik14s"])
    own = (
        struct.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key")
        .explode("ik14", empty_as_null=True)
        .drop_nulls("ik14")
        .filter(pl.col("ik14") != "")
        .unique(["ik14", "key"])
    )
    own_map = dict(zip(own["ik14"].to_list(), own["key"].to_list(), strict=True))
    mol_keys: dict[int, set[str]] = {}
    for mid, k, tiks in zip(
        struct["mol_id"].to_list(),
        struct["key"].to_list(),
        struct["train_ik14s"].to_list(),
        strict=True,
    ):
        ks: set[str] = set()
        if k:
            ks.add(str(k))
        if tiks:
            for x in tiks:
                if x:
                    ks.add(str(x))
        if ks:
            mol_keys[int(mid)] = ks
    return own_map, mol_keys


def _keys_for_mol_ids(mol_ids: list[int], mol_keys: dict[int, set[str]]) -> set[str]:
    out: set[str] = set()
    for mid in mol_ids:
        ks = mol_keys.get(int(mid))
        if ks:
            out.update(ks)
    return out


def _copy_mol_ids_by_batch(arm: str) -> dict[int, list[int]]:
    rem_full_p = panel.PANEL / "removal.parquet"
    if not rem_full_p.is_file():
        return {}
    table = roster.load()
    all_bags = panel.bags(table)
    rc_raw = pl.read_parquet(rem_full_p, columns=["bag", "class", "molecules", "copy_molecules"])
    cm_expr = (
        pl.when(pl.col("class") == 1)
        .then(pl.col("copy_molecules").list.set_difference("molecules"))
        .otherwise(pl.col("copy_molecules"))
        if arm == "class"
        else pl.col("copy_molecules")
    )
    rc_df = (
        rc_raw.with_columns(_cm=cm_expr)
        .join(all_bags.select("bag", "batch"), on="bag", how="inner")
        .group_by("batch")
        .agg(pl.col("_cm").list.explode(keep_nulls=False, empty_as_null=False).unique())
    )
    out: dict[int, list[int]] = {}
    for b_k, cms in rc_df.iter_rows():
        if cms:
            out[int(b_k)] = [int(x) for x in cms]
    return out


def _encode_query_frame_bits(
    q_sub: pl.DataFrame,
    bag_model: object,
    bag_adduct_names: list[str],
    device: object,
    *,
    shift_pos: bool,
    amp_dtype: object | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if q_sub.is_empty():
        return {}, {}
    mids_col = q_sub["molecule_id"].cast(pl.String).to_list()
    by_mol: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids_col):
        by_mol.setdefault(mid, []).append(idx)
    mol_ids = list(by_mol.keys())
    sel_cols = inference._extract_scan_selection_cols(q_sub)
    selected_groups = [inference._select_bag_scans(q_sub, by_mol[m], 7, _cols=sel_cols) for m in mol_ids]
    spectra_bag, neutral = inference._pack_bag_scans(
        q_sub,
        bag_adduct_names,
        max_peaks=96,
        above_precursor_da=2.5,
        shift_pos=shift_pos,
    )
    n_mols = len(mol_ids)
    scans = np.full((n_mols, 7), -1, dtype=np.int32)
    mass = np.zeros(n_mols, dtype=np.float64)
    valid_q = np.zeros(n_mols, dtype=np.bool_)
    for i, use in enumerate(selected_groups):
        scans[i, : len(use)] = use
        ms = neutral[np.asarray(use, dtype=np.int64)]
        ms = ms[np.isfinite(ms) & (ms > 0.0)]
        if len(ms):
            mass[i] = float(np.median(ms))
            valid_q[i] = True
    v_idx = np.flatnonzero(valid_q)
    if len(v_idx) == 0:
        return {}, {}
    q_bits, q_bitq = c1_gate.encode_bag_units_bits(
        bag_model,
        spectra_bag,
        scans[v_idx],
        mass[v_idx],
        device,
        amp_dtype=amp_dtype,
    )
    bits_map = {mol_ids[q_i]: q_bits[j] for j, q_i in enumerate(v_idx.tolist())}
    bitq_map = {mol_ids[q_i]: q_bitq[j] for j, q_i in enumerate(v_idx.tolist())}
    return bits_map, bitq_map


def parse_bag_ckpt_by_fold(items: Sequence[str] | None) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for raw in items or ():
        text = str(raw).strip()
        if "=" not in text:
            raise ValueError(f"--bag-ckpt-by-fold entry must be FOLD=PATH, got {raw!r}")
        fold_s, path_s = text.split("=", 1)
        fold_s = fold_s.strip()
        path_s = path_s.strip()
        if not fold_s or not path_s:
            raise ValueError(f"--bag-ckpt-by-fold entry must be FOLD=PATH, got {raw!r}")
        try:
            fold_i = int(fold_s)
        except ValueError as exc:
            raise ValueError(f"invalid fold integer in --bag-ckpt-by-fold: {raw!r}") from exc
        if fold_i in out:
            raise ValueError(f"duplicate fold {fold_i} in --bag-ckpt-by-fold")
        out[fold_i] = Path(path_s)
    return out


def _neural_quantiles(vals: list[float]) -> dict[str, float | int]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "med": float("nan"), "q90": float("nan")}
    return {
        "n": int(len(arr)),
        "med": round(float(np.median(arr)), 4),
        "q90": round(float(np.quantile(arr, 0.90)), 4),
    }


def extract_panel_features(
    out_dir: Path,
    *,
    force: bool = False,
    top_k: int = 10,
    rank_mode: str = "v1",
    tol: float | None = None,
    tol_ppm: float | None = None,
    ext_lib_dir: Path | None = None,
    extra_ms2_parquets: list[Path] | None = None,
    prefix: str = "lib_features",
    bag_ckpt: Path | None = None,
    bag_ckpt_by_fold: dict[int, Path] | None = None,
    fold_by_mid: dict[str, int] | None = None,
    neural_rerank_w: float = 0.0,
    device_name: str = "auto",
    c1_v5: bool = False,
    only_mids: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    p_cls = out_dir / f"{prefix}_class.parquet"
    p_all = out_dir / f"{prefix}_all.parquet"
    meta_p = out_dir / f"{prefix}_meta.json"
    use_by_fold = bool(bag_ckpt_by_fold)
    if use_by_fold and fold_by_mid is None:
        raise ValueError("bag_ckpt_by_fold requires fold_by_mid mapping")
    schema_tag = (
        FEATURES_SCHEMA_V6_OOF
        if (c1_v5 and use_by_fold)
        else (
            FEATURES_SCHEMA_V5_OOF
            if use_by_fold
            else (FEATURES_SCHEMA_V5 if bag_ckpt is not None else (FEATURES_SCHEMA_V4 if rank_mode == "v2" else FEATURES_SCHEMA_V2))
        )
    )
    eff_tol = (c1_gate.TOL_V2 if rank_mode == "v2" else c1_gate.entropy.TOL) if tol is None else float(tol)
    eff_tol_ppm = (c1_gate.TOL_PPM_V2 if rank_mode == "v2" else 0.0) if tol_ppm is None else float(tol_ppm)
    extra_names = [str(p) for p in (extra_ms2_parquets or ())]
    ext_str = str(ext_lib_dir) if ext_lib_dir is not None else ""
    bag_str = str(Path(bag_ckpt).resolve()) if (bag_ckpt is not None and not use_by_fold) else ""
    bag_fold_meta = (
        {str(int(f)): str(Path(p).resolve()) for f, p in sorted(bag_ckpt_by_fold.items())}
        if use_by_fold and bag_ckpt_by_fold is not None
        else {}
    )
    if not force and p_cls.exists() and p_all.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if (
            meta.get("schema") == schema_tag
            and meta.get("panel") == panel.PANEL.name
            and meta.get("rank_mode", "v1") == rank_mode
            and abs(float(meta.get("tol", c1_gate.entropy.TOL)) - eff_tol) < 1e-9
            and abs(float(meta.get("tol_ppm", 0.0)) - eff_tol_ppm) < 1e-9
            and meta.get("ext_lib_dir", "") == ext_str
            and meta.get("extra_ms2_parquets", []) == extra_names
            and meta.get("bag_ckpt", "") == bag_str
            and meta.get("bag_ckpt_by_fold", {}) == bag_fold_meta
            and abs(float(meta.get("neural_rerank_w", 0.0)) - float(neural_rerank_w)) < 1e-9
        ):
            return pl.read_parquet(p_cls), pl.read_parquet(p_all)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    bag_model = None
    bag_adduct_names: list[str] | None = None
    bag_models_by_fold: dict[int, tuple[object, list[str]]] = {}
    bag_dev = None
    bag_amp = None
    if use_by_fold or bag_ckpt is not None:
        import importlib

        import torch

        from casmi.core import device as casmi_device

        bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
        bag_dev = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device_name == "auto"
            else torch.device(device_name)
        )
        bag_amp = casmi_device.amp_dtype(bag_dev) if bag_dev.type == "cuda" else torch.float32
        if use_by_fold and bag_ckpt_by_fold is not None:
            load_dev = torch.device("cpu") if (len(bag_ckpt_by_fold) > 1 and bag_dev.type == "cuda") else bag_dev
            for f_id, cp in sorted(bag_ckpt_by_fold.items()):
                bm, _rec, bm_adds, _pr = bag_serve.load_bag_checkpoint(Path(cp), load_dev)
                bag_models_by_fold[int(f_id)] = (bm, bm_adds)
        elif bag_ckpt is not None:
            bag_model, _rec, bag_adduct_names, _pr = bag_serve.load_bag_checkpoint(Path(bag_ckpt), bag_dev)

    own_map, mol_keys = _load_own_map_and_mol_keys()
    lib = c1_gate.LibraryIndex(
        TRAIN,
        ext_lib_dir=ext_lib_dir,
        extra_ms2_parquets=extra_ms2_parquets,
        own_map=own_map,
    )
    rem = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
    rem_cls = {int(b): np.asarray(r, dtype=np.int64) for b, r in zip(rem["batch"].to_list(), rem["remove_rows"].to_list(), strict=True)}
    rem_all = {int(b): np.asarray(r, dtype=np.int64) for b, r in zip(rem["batch"].to_list(), rem["remove_rows_all"].to_list(), strict=True)}
    has_ext = ext_lib_dir is not None or bool(extra_ms2_parquets)
    rem_k_cls: dict[int, set[str]] = {}
    rem_k_all: dict[int, set[str]] = {}
    if has_ext:
        copy_cls = _copy_mol_ids_by_batch("class")
        copy_all = _copy_mol_ids_by_batch("all")
        if "remove_molecules" in rem.columns:
            for b, mids in zip(rem["batch"].to_list(), rem["remove_molecules"].to_list(), strict=True):
                all_m = list(mids) + copy_cls.get(int(b), [])
                rem_k_cls[int(b)] = _keys_for_mol_ids(all_m, mol_keys)
        if "remove_molecules_all" in rem.columns:
            for b, mids in zip(rem["batch"].to_list(), rem["remove_molecules_all"].to_list(), strict=True):
                all_m = list(mids) + copy_all.get(int(b), [])
                rem_k_all[int(b)] = _keys_for_mol_ids(all_m, mol_keys)

    rows_cls: list[dict] = []
    rows_all: list[dict] = []
    batches = sorted(rem_cls.keys())
    stage_fold_models = bool(bag_models_by_fold and len(bag_models_by_fold) > 1 and bag_dev is not None and bag_dev.type == "cuda")
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for b_id in batches:
        q_path = panel.QUERIES / f"batch{b_id:02d}/test.parquet"
        if not q_path.exists():
            continue
        q_df = pl.read_parquet(q_path)
        if only_mids is not None:
            q_df = q_df.filter(pl.col("molecule_id").cast(pl.String).is_in(list(only_mids)))
            if q_df.is_empty():
                continue
        is_tims = pl.col("instrument_type").eq_missing(panel.TIMSTOF)
        q_parts = [
            (q_df.filter(is_tims), True),
            (q_df.filter(~is_tims), False),
        ]
        q_neural_parts: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
        if not use_by_fold and bag_model is not None and bag_adduct_names is not None and bag_dev is not None:
            for q_sub, use_shift in q_parts:
                q_neural_parts.append(
                    _encode_query_frame_bits(
                        q_sub,
                        bag_model,
                        bag_adduct_names,
                        bag_dev,
                        shift_pos=use_shift,
                        amp_dtype=bag_amp,
                    )
                )
        if len(peaks_cache) > 200_000:
            n_evict = len(peaks_cache) - 200_000
            for old_k in list(peaks_cache.keys())[:n_evict]:
                peaks_cache.pop(old_k, None)
        arm_hits_by_part: list[tuple[list[dict], list[dict[str, list[dict]]]]] = []
        for rmap, kmap, target in ((rem_cls, rem_k_cls, rows_cls), (rem_all, rem_k_all, rows_all)):
            part_maps: list[dict[str, list[dict]]] = []
            for part_idx, (q_sub, use_shift) in enumerate(q_parts):
                if q_sub.is_empty():
                    part_maps.append({})
                    continue
                hits_map = c1_gate.search_library(
                    q_sub,
                    lib,
                    removed_rows=rmap[b_id],
                    removed_keys=kmap.get(b_id) if has_ext else None,
                    own_map=own_map,
                    top_k=top_k,
                    hidden_electron_shift=use_shift,
                    peaks_cache=peaks_cache,
                    tol=eff_tol,
                    tol_ppm=eff_tol_ppm,
                    rank_mode=rank_mode,
                )
                if not use_by_fold and bag_model is not None and bag_adduct_names is not None and bag_dev is not None and hits_map:
                    qb_map, qq_map = q_neural_parts[part_idx]
                    c1_gate.compute_c1_neural_similarities(
                        [bag_model],
                        qb_map,
                        qq_map,
                        lib,
                        hits_map,
                        bag_dev,
                        max_hits=min(top_k, 12 if c1_v5 else 8),
                        min_classical_sim=0.0 if c1_v5 else 0.40,
                        adduct_names=bag_adduct_names,
                        peaks_cache=peaks_cache,
                        rerank_w=neural_rerank_w,
                        amp_dtype=bag_amp,
                    )
                part_maps.append(hits_map)
            arm_hits_by_part.append((target, part_maps))

        if use_by_fold and bag_models_by_fold and fold_by_mid is not None and bag_dev is not None:
            import torch

            for f_id, (bm_f, adds_f) in sorted(bag_models_by_fold.items()):
                need_parts: list[tuple[int, pl.DataFrame, bool, set[str]]] = []
                for part_idx, (q_sub, use_shift) in enumerate(q_parts):
                    if q_sub.is_empty():
                        continue
                    part_mids = {
                        mid
                        for _, pmaps in arm_hits_by_part
                        for mid in pmaps[part_idx]
                        if fold_by_mid.get(mid) == f_id
                    }
                    if part_mids:
                        q_sub_f = q_sub.filter(pl.col("molecule_id").cast(pl.String).is_in(list(part_mids)))
                        if not q_sub_f.is_empty():
                            need_parts.append((part_idx, q_sub_f, use_shift, part_mids))
                if not need_parts:
                    continue
                if stage_fold_models and hasattr(bm_f, "to"):
                    bm_f.to(bag_dev)
                try:
                    for part_idx, q_sub_f, use_shift, part_mids in need_parts:
                        qb_map_f, qq_map_f = _encode_query_frame_bits(
                            q_sub_f,
                            bm_f,
                            adds_f,
                            bag_dev,
                            shift_pos=use_shift,
                            amp_dtype=bag_amp,
                        )
                        for _, pmaps in arm_hits_by_part:
                            hmap = pmaps[part_idx]
                            sub_h = {m: hmap[m] for m in part_mids if m in hmap}
                            if not sub_h:
                                continue
                            c1_gate.compute_c1_neural_similarities(
                                [bm_f],
                                qb_map_f,
                                qq_map_f,
                                lib,
                                sub_h,
                                bag_dev,
                                max_hits=min(top_k, 12 if c1_v5 else 8),
                                min_classical_sim=0.0 if c1_v5 else 0.40,
                                adduct_names=adds_f,
                                peaks_cache=peaks_cache,
                                rerank_w=neural_rerank_w,
                                amp_dtype=bag_amp,
                                stage_gpu=False,
                            )
                            for m, upd in sub_h.items():
                                hmap[m] = upd
                finally:
                    if stage_fold_models and hasattr(bm_f, "to"):
                        bm_f.to(torch.device("cpu"))
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

        for target, pmaps in arm_hits_by_part:
            for hits_map in pmaps:
                for mid, hits in hits_map.items():
                    for rank_i, h in enumerate(hits):
                        target.append({
                            "batch": b_id,
                            "molecule_id": mid,
                            "rank": rank_i,
                            "key": h["key"],
                            "ik14": h["ik14"],
                            "smiles": h["smiles"],
                            "s1": h["s1"],
                            "s1_mean": h["s1_mean"],
                            "s2": h["s2"],
                            "margin": h["margin"],
                            "s_noprec": h["s_noprec"],
                            "s_noprec_mean": h["s_noprec_mean"],
                            "s_noprec_margin": h["s_noprec_margin"],
                            "modcos_nl": h["modcos_nl"],
                            "modcos_nl_mean": h["modcos_nl_mean"],
                            "s_logcos": float(h.get("s_logcos", h["modcos_nl"])),
                            "s_logcos_mean": float(h.get("s_logcos_mean", h["modcos_nl_mean"])),
                            "min_expl_int": float(h.get("min_expl_int", h["s_noprec"])),
                            "max_unm_int": float(h.get("max_unm_int", 1.0 - h["s_noprec"])),
                            "frac_scans_ge50": h["frac_scans_ge50"],
                            "n_matched_frag": h["n_matched_frag"],
                            "n_frag": h["n_frag"],
                            "same_adduct": h["same_adduct"],
                            "pmz_err_ppm": h["pmz_err_ppm"],
                            "n_ge50": h["n_ge50"],
                            "n_ge70": h["n_ge70"],
                            "n_ge80": h["n_ge80"],
                            "gap_to_best": h["gap_to_best"],
                            "rank_score": h.get("rank_score", h["s1"]),
                            "bitp_cos": float(h.get("bitp_cos", 0.0)),
                            "bitq_pearson": float(h.get("bitq_pearson", 0.0)),
                        })
        print(f"batch{b_id:02d} done in {time.time() - t0:.1f}s (cls={len(rows_cls)}, all={len(rows_all)})", flush=True)

    df_cls = pl.DataFrame(rows_cls, schema=LIB_FEATURE_SCHEMA)
    df_all = pl.DataFrame(rows_all, schema=LIB_FEATURE_SCHEMA)
    df_cls.write_parquet(p_cls)
    df_all.write_parquet(p_all)
    meta_p.write_text(
        json.dumps(
            {
                "schema": schema_tag,
                "panel": panel.PANEL.name,
                "rank_mode": rank_mode,
                "tol": eff_tol,
                "tol_ppm": eff_tol_ppm,
                "ext_lib_dir": ext_str,
                "extra_ms2_parquets": extra_names,
                "bag_ckpt": bag_str,
                "bag_ckpt_by_fold": bag_fold_meta,
                "neural_rerank_w": float(neural_rerank_w),
                "n_lib": lib.n,
                "elapsed_s": round(time.time() - t0, 2),
            },
            indent=2,
        )
        + "\n"
    )
    return df_cls, df_all


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    sum_pos_r = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_r - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pass_min_sim_expr(min_s1: float, is_v3: bool) -> pl.Expr:
    if is_v3:
        return pl.max_horizontal("s1", "s_noprec", "modcos_nl") >= min_s1
    return pl.col("s1") >= min_s1


def evaluate_c1_metrics(
    annotated: pl.DataFrame,
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    gate: c1_gate.C1Gate,
    *,
    held_fold: int = 0,
    top_k_eval: int = 5,
) -> dict:
    val_bags = annotated.filter((pl.col("fold") == held_fold) & pl.col("population").is_null()).select(
        "bag", "molecule_id", "class", "kind", "absent", "tims", truth=pl.col("key")
    )
    tims_bags = val_bags.filter(pl.col("tims"))
    tims_c1 = tims_bags.filter(pl.col("class") == 1)
    c1_mids = set(tims_c1["molecule_id"].to_list())
    all_mids = set(tims_bags["molecule_id"].to_list())
    truth_by_mid = dict(zip(tims_bags["molecule_id"].to_list(), tims_bags["truth"].to_list(), strict=True))

    cls_by_mid: dict[str, list[dict]] = {}
    for row in df_cls.filter(pl.col("molecule_id").is_in(list(c1_mids))).sort(["molecule_id", "rank"]).iter_rows(named=True):
        cls_by_mid.setdefault(row["molecule_id"], []).append(row)

    all_by_mid: dict[str, list[dict]] = {}
    for row in df_all.filter(pl.col("molecule_id").is_in(list(all_mids))).sort(["molecule_id", "rank"]).iter_rows(named=True):
        all_by_mid.setdefault(row["molecule_id"], []).append(row)

    def _cell_rr(sub_df: pl.DataFrame) -> float:
        mids_c = sub_df["molecule_id"].to_list()
        if not mids_c:
            return float("nan")
        rrs: list[float] = []
        for m in mids_c:
            tr = truth_by_mid[m]
            hits = cls_by_mid.get(m, [])[:25]
            rr = 0.0
            for idx_h, h in enumerate(hits):
                if h["key"] == tr:
                    rr = 1.0 / (idx_h + 1)
                    break
            rrs.append(rr)
        return float(np.mean(rrs))

    def _cell_rr_by_gate(sub_df: pl.DataFrame) -> float:
        mids_c = sub_df["molecule_id"].to_list()
        if not mids_c:
            return float("nan")
        rrs: list[float] = []
        for m in mids_c:
            tr = truth_by_mid[m]
            hits = cls_by_mid.get(m, [])[:25]
            scored = sorted(
                [(gate.predict_prob(h), h.get("rank_score", h["s1"]), h["key"]) for h in hits],
                key=lambda t: (-t[0], -t[1]),
            )
            rr = 0.0
            for idx_h, (_, _, k) in enumerate(scored):
                if k == tr:
                    rr = 1.0 / (idx_h + 1)
                    break
            rrs.append(rr)
        return float(np.mean(rrs))

    f_np = tims_c1.filter(pl.col("kind") == "np")
    f_in = tims_c1.filter((pl.col("kind") == "other") & (~pl.col("absent")))
    f_ab = tims_c1.filter((pl.col("kind") == "other") & pl.col("absent"))

    bag_pos_p: list[float] = []
    bag_pos_rank1: list[bool] = []
    bag_fp_p: list[float] = []
    tp_hits: list[dict] = []
    tp_hit_p: list[float] = []
    tp_hit_hi_p: list[float] = []
    fp_r0_p: list[float] = []
    val_bitp_tp: list[float] = []
    val_bitp_fp: list[float] = []
    val_bitq_tp: list[float] = []
    val_bitq_fp: list[float] = []
    hit_y: list[int] = []
    hit_p: list[float] = []
    hard_y: list[int] = []
    hard_p: list[float] = []

    for m in tims_c1["molecule_id"].to_list():
        tr = truth_by_mid[m]
        hits = cls_by_mid.get(m, [])[:top_k_eval]
        tp_p = 0.0
        best_other_p = -1.0
        for h in hits:
            p = gate.predict_prob(h)
            is_tp = h["key"] == tr
            if is_tp:
                tp_p = max(tp_p, p)
                tp_hit_p.append(p)
                tp_hits.append(h)
                val_bitp_tp.append(float(h.get("bitp_cos", 0.0)))
                val_bitq_tp.append(float(h.get("bitq_pearson", 0.0)))
                if max(float(h["s1"]), float(h.get("s_noprec", 0.0)), float(h.get("modcos_nl", 0.0))) >= 0.90 and int(h.get("n_matched_frag", h.get("n_frag", 0))) >= 15:
                    tp_hit_hi_p.append(p)
            else:
                best_other_p = max(best_other_p, p)
                val_bitp_fp.append(float(h.get("bitp_cos", 0.0)))
                val_bitq_fp.append(float(h.get("bitq_pearson", 0.0)))
            hit_y.append(1 if is_tp else 0)
            hit_p.append(p)
            if float(h.get("modcos_nl", 0.0)) >= 0.80:
                hard_y.append(1 if is_tp else 0)
                hard_p.append(p)
        bag_pos_p.append(tp_p)
        bag_pos_rank1.append(tp_p > 0.0 and tp_p >= best_other_p)

    for m in tims_bags["molecule_id"].to_list():
        hits = all_by_mid.get(m, [])[:top_k_eval]
        max_fp = 0.0
        for idx_h, h in enumerate(hits):
            p = gate.predict_prob(h)
            if idx_h == 0:
                fp_r0_p.append(p)
            if p > max_fp:
                max_fp = p
            val_bitp_fp.append(float(h.get("bitp_cos", 0.0)))
            val_bitq_fp.append(float(h.get("bitq_pearson", 0.0)))
            hit_y.append(0)
            hit_p.append(p)
            if float(h.get("modcos_nl", 0.0)) >= 0.80:
                hard_y.append(0)
                hard_p.append(p)
        bag_fp_p.append(max_fp)

    bag_pos_arr = np.asarray(bag_pos_p, dtype=np.float64)
    bag_fp_arr = np.asarray(bag_fp_p, dtype=np.float64)
    bag_y = np.concatenate([np.ones(len(bag_pos_arr), dtype=np.int8), np.zeros(len(bag_fp_arr), dtype=np.int8)])
    bag_s = np.concatenate([bag_pos_arr, bag_fp_arr])
    auc_bag = _auroc(bag_y, bag_s)
    auc_hit = _auroc(np.asarray(hit_y, dtype=np.int8), np.asarray(hit_p, dtype=np.float64))
    auc_hard = _auroc(np.asarray(hard_y, dtype=np.int8), np.asarray(hard_p, dtype=np.float64))

    thr_10 = float(np.quantile(bag_fp_arr, 0.90)) if len(bag_fp_arr) else 1.0
    rec_10_fpr = float(np.mean((bag_pos_arr > thr_10) & np.asarray(bag_pos_rank1, dtype=np.bool_))) if len(bag_pos_arr) else float("nan")
    rec_10_any = float(np.mean(bag_pos_arr > thr_10)) if len(bag_pos_arr) else float("nan")

    probe_hit = {
        "s1": 0.96,
        "s1_mean": 0.94,
        "margin": 0.25,
        "s_noprec": 0.95,
        "s_noprec_mean": 0.92,
        "s_noprec_margin": 0.25,
        "modcos_nl": 0.96,
        "modcos_nl_mean": 0.93,
        "frac_scans_ge50": 1.0,
        "n_matched_frag": 47,
        "n_frag": 47,
        "same_adduct": 1.0,
        "pmz_err_ppm": 0.8,
        "n_ge70": 1,
        "gap_to_best": 0.0,
        "rank_score": 0.96,
        "bitp_cos": 0.95,
        "bitq_pearson": 0.90,
    }
    drift_tp_med: dict[str, float] = {}
    drift_probe: dict[str, float] = {}
    for d_ppm in (0.0, 2.0, 4.0, 6.0):
        lbl = f"+{int(d_ppm)}ppm"
        drift_probe[lbl] = round(gate.predict_prob({**probe_hit, "pmz_err_ppm": float(d_ppm)}), 4)
        if tp_hits:
            drift_tp_med[lbl] = round(
                float(np.median([gate.predict_prob({**h, "pmz_err_ppm": float(d_ppm)}) for h in tp_hits])),
                4,
            )
    return {
        "c1_np": round(_cell_rr(f_np), 4),
        "c1_in": round(_cell_rr(f_in), 4),
        "c1_ab": round(_cell_rr(f_ab), 4),
        "c1_np_gated": round(_cell_rr_by_gate(f_np), 4),
        "c1_in_gated": round(_cell_rr_by_gate(f_in), 4),
        "c1_ab_gated": round(_cell_rr_by_gate(f_ab), 4),
        "auc_bag": round(auc_bag, 4),
        "auc_hit_top5": round(auc_hit, 4),
        "auc_hit_hard_mc80": round(auc_hard, 4),
        "val_hard_mc80_n": len(hard_y),
        "rec_at_10pct_fpr": round(rec_10_fpr, 4),
        "rec_at_10pct_fpr_any": round(rec_10_any, 4),
        "thr_10pct_fpr": round(thr_10, 4),
        "val_tims_c1_tp_n": len(tp_hit_p),
        "val_tims_c1_tp_med_p": round(float(np.median(tp_hit_p)), 4) if tp_hit_p else float("nan"),
        "val_tims_c1_tp_ge50": round(float(np.mean([p >= 0.50 for p in tp_hit_p])), 4) if tp_hit_p else float("nan"),
        "val_tims_c1_tp_hi_n": len(tp_hit_hi_p),
        "val_tims_c1_tp_hi_med_p": round(float(np.median(tp_hit_hi_p)), 4) if tp_hit_hi_p else float("nan"),
        "val_fp_r0_n": len(fp_r0_p),
        "val_fp_r0_med_p": round(float(np.median(fp_r0_p)), 4) if fp_r0_p else float("nan"),
        "val_fp_r0_q90": round(float(np.quantile(fp_r0_p, 0.90)), 4) if fp_r0_p else float("nan"),
        "val_fp_r0_ge50": round(float(np.mean([p >= 0.50 for p in fp_r0_p])), 4) if fp_r0_p else float("nan"),
        "val_fp_r0_ge25": round(float(np.mean([p >= 0.25 for p in fp_r0_p])), 4) if fp_r0_p else float("nan"),
        "probe_s96_nf47_p": round(gate.predict_prob(probe_hit), 4),
        "drift_tp_med_p": drift_tp_med,
        "drift_probe_s96_nf47_p": drift_probe,
        "val_bitp_cos_tp": _neural_quantiles(val_bitp_tp),
        "val_bitp_cos_fp": _neural_quantiles(val_bitp_fp),
        "val_bitq_pearson_tp": _neural_quantiles(val_bitq_tp),
        "val_bitq_pearson_fp": _neural_quantiles(val_bitq_fp),
    }


def compute_bag_normalized_weights(
    c1_pos: pl.DataFrame,
    c1_neg: pl.DataFrame,
    all_neg: pl.DataFrame,
    *,
    n_c1_tot: int,
    n_all_tot: int,
    target_c1_prior: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_c1_safe = max(int(n_c1_tot), 1)
    n_all_safe = max(int(n_all_tot), 1)
    pos_mids = c1_pos["molecule_id"].to_list() if c1_pos.height else []
    c1_neg_mids = c1_neg["molecule_id"].to_list() if c1_neg.height else []
    all_neg_mids = all_neg["molecule_id"].to_list() if all_neg.height else []

    pos_counts: dict[str, int] = {}
    for m in pos_mids:
        pos_counts[m] = pos_counts.get(m, 0) + 1
    c1_neg_counts: dict[str, int] = {}
    for m in c1_neg_mids:
        c1_neg_counts[m] = c1_neg_counts.get(m, 0) + 1
    all_neg_counts: dict[str, int] = {}
    for m in all_neg_mids:
        all_neg_counts[m] = all_neg_counts.get(m, 0) + 1

    n_tp_bags = len(pos_counts)
    n_c1_notp_fp_bags = sum(1 for m in c1_neg_counts if m not in pos_counts)
    n_c1_fp_bags = len(c1_neg_counts)
    n_nonc1_fp_bags = len(all_neg_counts)

    r_tp = n_tp_bags / n_c1_safe
    r_c1_fp = n_c1_notp_fp_bags / n_c1_safe
    r_nonc1_fp = n_nonc1_fp_bags / n_all_safe

    mass_pos = target_c1_prior * r_tp
    mass_neg_c1 = target_c1_prior * r_c1_fp
    mass_neg_nonc1 = (1.0 - target_c1_prior) * r_nonc1_fp
    if mass_neg_c1 == 0.0 and n_c1_fp_bags > 0 and mass_neg_nonc1 > 0.0:
        mass_neg_c1 = 0.10 * mass_neg_nonc1
        mass_neg_nonc1 = 0.90 * mass_neg_nonc1
    mass_tot = max(mass_pos + mass_neg_c1 + mass_neg_nonc1, 1e-12)

    w_bag_pos = (mass_pos / mass_tot) / max(n_tp_bags, 1)
    w_bag_neg_c1 = (mass_neg_c1 / mass_tot) / max(n_c1_fp_bags, 1)
    w_bag_neg_nonc1 = (mass_neg_nonc1 / mass_tot) / max(n_nonc1_fp_bags, 1)

    w_pos = np.array([w_bag_pos / pos_counts[m] for m in pos_mids], dtype=np.float64)
    w_neg_c1 = np.array([w_bag_neg_c1 / c1_neg_counts[m] for m in c1_neg_mids], dtype=np.float64)
    w_neg_nonc1 = np.array([w_bag_neg_nonc1 / all_neg_counts[m] for m in all_neg_mids], dtype=np.float64)
    return w_pos, w_neg_c1, w_neg_nonc1


def _ppm_jitter_deltas(mid: str, std: float, n_jitter: int = 3) -> tuple[float, ...]:
    if std <= 0.0:
        return (0.0,)
    seed = int.from_bytes(hashlib.blake2b(f"c1_ppm_jitter:{mid}".encode(), digest_size=8).digest(), "little")
    draws = np.random.default_rng(seed).normal(0.0, std, size=n_jitter)
    return (0.0, *(float(v) for v in draws.tolist()))


def fit_gate_on_fit_folds(
    annotated: pl.DataFrame,
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    *,
    held_fold: int = 0,
    target_c1_prior: float = 0.17,
    l2: float = 2.0,
    timstof_only: bool = True,
    v3: bool = False,
    v4: bool = False,
    v5: bool = False,
    feature_names: tuple[str, ...] | None = None,
    top_train_rank: int = 5,
    calibrate: bool = False,
    min_s1: float = 0.45,
    neural_rerank_w: float = 0.0,
    oof_fit_folds: Sequence[int] | set[int] | None = None,
    ppm_jitter_std: float = 0.0,
    iso_w_pos: float = 0.0,
    iso_w_neg: float = 0.0,
    iso_w_hit_gap: float = 0.0,
) -> tuple[c1_gate.C1Gate, dict]:
    if not np.isfinite(ppm_jitter_std) or float(ppm_jitter_std) < 0.0:
        raise ValueError(f"ppm_jitter_std must be finite and >= 0.0, got {ppm_jitter_std!r}")
    eff_jitter_std = float(ppm_jitter_std)
    n_copies = 4 if eff_jitter_std > 0.0 else 1
    is_v3_like = bool(v3 or v4 or v5)
    is_v4_like = bool(v4 or v5)
    fit_m = folds.fit_mask(annotated["fold"].to_numpy(), annotated["buffer"].to_numpy(), (held_fold,))
    flt = pl.Series(fit_m) & pl.col("population").is_null()
    if timstof_only:
        flt = flt & pl.col("tims")
    allowed_oof: list[int] | None = None
    if oof_fit_folds is not None:
        allowed_oof = sorted({int(f) for f in oof_fit_folds if int(f) != int(held_fold)})
        if not allowed_oof:
            raise ValueError(f"oof_fit_folds={list(oof_fit_folds)!r} contains no fit folds != held_fold={held_fold}")
        flt = flt & pl.col("fold").is_in(allowed_oof)
    fit_bags = annotated.filter(flt).select(
        "bag", "molecule_id", "class", "kind", "tims", "fold", "cluster", truth=pl.col("key")
    )
    use_fnames = (
        feature_names
        if feature_names is not None
        else (
            c1_gate.FEATURE_NAMES_V5
            if v5
            else (c1_gate.FEATURE_NAMES_V4 if v4 else (c1_gate.FEATURE_NAMES_V3 if v3 else c1_gate.FEATURE_NAMES))
        )
    )
    rank_cap = int(top_train_rank) if is_v3_like else 1
    sub_cls = df_cls.filter(pl.col("rank") < rank_cap)
    sub_all = df_all.filter(pl.col("rank") < rank_cap)

    c1_all_fit = fit_bags.filter(pl.col("class") == 1)
    c1_fit = c1_all_fit.join(sub_cls, on="molecule_id", how="inner")
    c23_fit = fit_bags.join(sub_all, on="molecule_id", how="inner")

    sim_expr = _pass_min_sim_expr(min_s1, is_v3_like)
    c1_pos = c1_fit.filter((pl.col("key") == pl.col("truth")) & sim_expr)
    c1_neg = c1_fit.filter((pl.col("key") != pl.col("truth")) & sim_expr)
    all_neg = c23_fit.filter(sim_expr)

    w_pos_arr, w_neg_c1_arr, w_neg_nonc1_arr = compute_bag_normalized_weights(
        c1_pos,
        c1_neg,
        all_neg,
        n_c1_tot=c1_all_fit.height,
        n_all_tot=fit_bags.height,
        target_c1_prior=target_c1_prior,
    )

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    w_rows: list[float] = []
    g_fold_rows: list[int] = []
    g_cluster_rows: list[int] = []
    fit_bitp_tp: list[float] = []
    fit_bitp_fp: list[float] = []
    fit_bitq_tp: list[float] = []
    fit_bitq_fp: list[float] = []

    delta_cache: dict[str, tuple[float, ...]] = {}

    def _append_group(frame: pl.DataFrame, weights: np.ndarray, label: float, bitp_out: list[float], bitq_out: list[float]) -> None:
        for row, w_i in zip(frame.iter_rows(named=True), weights.tolist(), strict=True):
            mid_s = str(row["molecule_id"])
            deltas = delta_cache.get(mid_s)
            if deltas is None:
                deltas = _ppm_jitter_deltas(mid_s, eff_jitter_std)
                delta_cache[mid_s] = deltas
            base_w = (w_i * (2.0 if row["tims"] else 1.0)) / n_copies
            fold_i = int(row["fold"])
            cl_i = int(row["cluster"]) % 4
            raw_ppm = float(row["pmz_err_ppm"])
            finite_ppm = np.isfinite(raw_ppm)
            for d_ppm in deltas:
                row_use = {**row, "pmz_err_ppm": abs(raw_ppm + d_ppm)} if (d_ppm != 0.0 and finite_ppm) else row
                x_rows.append(c1_gate.hit_features(row_use, use_fnames, is_v3=is_v3_like))
                y_rows.append(label)
                w_rows.append(base_w)
                g_fold_rows.append(fold_i)
                g_cluster_rows.append(cl_i)
            bitp_out.append(float(row.get("bitp_cos", 0.0)))
            bitq_out.append(float(row.get("bitq_pearson", 0.0)))

    _append_group(c1_pos, w_pos_arr, 1.0, fit_bitp_tp, fit_bitq_tp)
    _append_group(c1_neg, w_neg_c1_arr, 0.0, fit_bitp_fp, fit_bitq_fp)
    _append_group(all_neg, w_neg_nonc1_arr, 0.0, fit_bitp_fp, fit_bitq_fp)

    x_arr = np.vstack(x_rows)
    y_arr = np.array(y_rows, dtype=np.float64)
    w_arr = np.array(w_rows, dtype=np.float64)
    g_fold_arr = np.array(g_fold_rows, dtype=np.int64)
    g_arr = g_fold_arr if len(np.unique(g_fold_arr)) >= 2 else np.array(g_cluster_rows, dtype=np.int64)

    nonneg_v3 = (
        "s1",
        "s_noprec",
        "s_noprec_mean",
        "modcos_nl",
        "modcos_nl_mean",
        "frac_scans_ge50",
        "log1p_n_frag",
        "same_adduct",
        "best_sim_hinge80",
        "best_sim_hinge90",
        "best_sim_x_lognf",
        "sn_hinge70",
        "sn_hinge85",
        "mc_hinge70",
        "mc_hinge85",
        "gap_near_tie",
    )
    nonneg = (
        (nonneg_v3 + c1_gate.NEURAL_FEATURE_NAMES + ("s_logcos", "s_logcos_mean", "min_expl_int"))
        if v5
        else ((nonneg_v3 + c1_gate.NEURAL_FEATURE_NAMES) if v4 else (nonneg_v3 if v3 else ("same_adduct",)))
    )
    nonpos = (
        ("pmz_err_ppm_excess", "pmz_err_ppm_scaled", "log1p_n_comp_ge70", "gap_to_best", "max_unm_int")
        if v5
        else (("pmz_err_ppm_excess", "pmz_err_ppm_scaled", "log1p_n_comp_ge70", "gap_to_best") if is_v3_like else ())
    )
    schema_v = (
        c1_gate.C1_GATE_SCHEMA_V5
        if v5
        else (c1_gate.C1_GATE_SCHEMA_V4 if v4 else (c1_gate.C1_GATE_SCHEMA_V3 if v3 else c1_gate.C1_GATE_SCHEMA_V1))
    )
    gate = c1_gate.fit_c1_gate(
        x_arr,
        y_arr,
        sample_weights=w_arr,
        l2=l2 * n_copies,
        held_fold=held_fold,
        fold_generation=folds.generation(),
        min_s1=min_s1,
        feature_names=use_fnames,
        schema_version=schema_v,
        rank_aware=is_v3_like,
        nonneg_features=nonneg,
        nonpos_features=nonpos,
        calibrate=calibrate or is_v3_like,
        cv_groups=g_arr,
    )
    if is_v4_like and neural_rerank_w > 0.0:
        gate = replace(gate, neural_rerank_w=float(neural_rerank_w))
    if v5 and (iso_w_pos != 0.0 or iso_w_neg != 0.0 or iso_w_hit_gap != 0.0):
        gate = replace(
            gate,
            iso_w_pos=float(iso_w_pos),
            iso_w_neg=float(iso_w_neg),
            iso_w_hit_gap=float(iso_w_hit_gap),
        )

    diag = evaluate_c1_metrics(annotated, df_cls, df_all, gate, held_fold=held_fold, top_k_eval=rank_cap if is_v3_like else 1)
    diag["fit_pos"] = c1_pos.height
    diag["fit_neg"] = c1_neg.height + all_neg.height
    diag["ppm_jitter_std"] = eff_jitter_std
    diag["fit_folds_used"] = sorted({int(f) for f in fit_bags["fold"].to_list()})
    if allowed_oof is not None:
        diag["oof_fit_folds"] = allowed_oof
    diag["fit_pos_weight_rate"] = round(float(np.sum(w_arr * y_arr) / max(float(w_arr.sum()), 1e-12)), 4)
    diag["fit_bitp_cos_tp"] = _neural_quantiles(fit_bitp_tp)
    diag["fit_bitp_cos_fp"] = _neural_quantiles(fit_bitp_fp)
    diag["fit_bitq_pearson_tp"] = _neural_quantiles(fit_bitq_tp)
    diag["fit_bitq_pearson_fp"] = _neural_quantiles(fit_bitq_fp)
    return gate, diag


def eval_gate_on_raw_top(
    raw_top_path: Path,
    out_prefix: Path,
    gate: c1_gate.C1Gate,
    df_cls: pl.DataFrame,
    df_all: pl.DataFrame,
    *,
    alpha_prior: float = 0.75,
    mode: str = "mixture",
) -> None:
    raw = pl.read_parquet(raw_top_path)
    cat = catalogue.Catalogue()
    store_dir = catalogue.STORE
    heap = np.load(store_dir / "smiles_heap.npy", mmap_mode="r")
    off = np.load(store_dir / "smiles_off.npy", mmap_mode="r")
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []
    urows = raw["row"].unique().to_numpy()
    smis = [bytes(heap[int(off[r]) : int(off[r + 1])]).decode() if r < cat.n else ext_smi[r - cat.n] for r in urows.tolist()]
    keys = [k.decode() if k else "" for k in metric_keys(smis, 4)]
    rmap = dict(zip(urows.tolist(), keys, strict=True))

    by_mol: dict[str, tuple[list[str], np.ndarray]] = {}
    raw_sc = (raw["s1"] + raw["cross"] + alpha_prior * raw["prior"]).to_numpy()
    raw_r = raw["row"].to_numpy()
    raw_m = raw["molecule_id"].to_list()
    buckets: dict[str, tuple[list[str], list[float]]] = {}
    for mid, r, sc in zip(raw_m, raw_r.tolist(), raw_sc.tolist(), strict=True):
        ks, scs = buckets.setdefault(mid, ([], []))
        ks.append(rmap[r])
        scs.append(sc)
    for mid, (ks, scs) in buckets.items():
        by_mol[mid] = (ks, np.asarray(scs, dtype=np.float64))

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for arm, df_lib in (("class", df_cls), ("all", df_all)):
        lib_by_mol: dict[str, list[dict]] = {}
        for row in df_lib.filter(pl.col("molecule_id").is_in(list(by_mol.keys()))).sort(["molecule_id", "rank"]).iter_rows(named=True):
            lib_by_mol.setdefault(row["molecule_id"], []).append(row)
        mids_o, ranks_o, keys_o = [], [], []
        for mid, (ks, scs) in by_mol.items():
            fused = c1_gate.fuse_bayes(ks, scs, lib_by_mol.get(mid), gate, max_rank=25, mode=mode)
            for rnk, (k, _, _) in enumerate(fused):
                mids_o.append(mid)
                ranks_o.append(rnk)
                keys_o.append(k)
        pl.DataFrame({"molecule_id": mids_o, "rank": pl.Series(ranks_o, dtype=pl.Int32), "key": keys_o}).write_parquet(
            out_prefix.parent / f"{out_prefix.name}__{arm}.parquet"
        )


def _held_fold_excluded_keys(held_fold: int) -> set[str]:
    if int(held_fold) < 0:
        return set()
    fdf = folds.load()
    f_arr = fdf["fold"].to_numpy()
    b_arr = fdf["buffer"].to_numpy() if "buffer" in fdf.columns else np.zeros(fdf.height, dtype=np.uint8)
    drop_mask = ~folds.fit_mask(f_arr, b_arr, (int(held_fold),))
    sub = fdf.filter(pl.Series(drop_mask))
    if sub.is_empty():
        return set()
    ex: set[str] = set()
    for col in ("key", "inchikey14", "metric_key"):
        if col in sub.columns:
            ex.update(str(v) for v in sub[col].drop_nulls().to_list() if v)
    sp = ROOT / "data/corpus/structures.parquet"
    if sp.is_file() and ex:
        st = pl.read_parquet(sp, columns=["key", "train_ik14s"])
        ex_list = sorted(ex)
        matched = st.filter(
            pl.col("key").is_in(ex_list)
            | pl.col("train_ik14s").list.eval(pl.element().is_in(ex_list)).list.any()
        )
        for k, iks in zip(matched["key"].to_list(), matched["train_ik14s"].to_list(), strict=True):
            if k:
                ex.add(str(k))
            if iks:
                ex.update(str(x) for x in iks if x)
    return ex


def _load_own_map() -> dict[str, str] | None:
    sp = ROOT / "data/corpus/structures.parquet"
    if not sp.is_file():
        return None
    m = c1_gate._load_structures_canon_map(sp)
    return m if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--gate-out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--held-fold", type=int, default=0)
    ap.add_argument("--target-c1-prior", type=float, default=0.17)
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--ppm-jitter-std", type=float, default=0.0)
    ap.add_argument("--neural-temp", type=float, default=1.0)
    ap.add_argument("--absent-floor", type=float, default=0.15)
    ap.add_argument("--fusion-mode", choices=("mixture", "bayes_odds"), default="mixture")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--v4", action="store_true")
    ap.add_argument("--v5", action="store_true")
    ap.add_argument("--iso-w-pos", type=float, default=0.0)
    ap.add_argument("--iso-w-neg", type=float, default=0.0)
    ap.add_argument("--iso-w-hit-gap", type=float, default=0.0)
    ap.add_argument("--fit-same-ce", action="store_true")
    ap.add_argument("--same-ce-scale", type=float, default=1.0)
    ap.add_argument("--same-ce-min-cos", type=float, default=0.80)
    ap.add_argument("--base-gate", type=Path, default=None)
    ap.add_argument("--bag-ckpt", type=Path, default=None)
    ap.add_argument("--bag-ckpt-by-fold", action="append", default=None)
    ap.add_argument("--allow-insample-bag-fit", action="store_true")
    ap.add_argument("--neural-rerank-w", type=float, default=0.30)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--tol-ppm", type=float, default=None)
    ap.add_argument("--top-train-rank", type=int, default=5)
    ap.add_argument("--use-extlib", action="store_true")
    ap.add_argument("--use-massbank2026", action="store_true")
    ap.add_argument("--use-clean-ext-v1", action="store_true")
    ap.add_argument("--use-open-ext-v3", action="store_true")
    ap.add_argument("--use-open-ext-v4", action="store_true")
    ap.add_argument("--use-open-ext-wave2", action="store_true")
    ap.add_argument("--tims-only", action="store_true")
    ap.add_argument("--only-oof-folds", action="store_true")
    ap.add_argument("--skip-raw-top", action="store_true")
    args = ap.parse_args()

    if args.base_gate is not None:
        if not args.fit_same_ce:
            raise ValueError("--base-gate requires --fit-same-ce")
        gate = c1_gate.C1Gate.load(args.base_gate)
        ex_keys = _held_fold_excluded_keys(args.held_fold)
        sc_m, sc_s, sc_w, sc_b, sc_diag = c1_gate.fit_same_ce_physics_llr(
            TRAIN,
            excluded_keys=ex_keys,
            own_map=_load_own_map(),
            min_cos=args.same_ce_min_cos,
        )
        gate = replace(
            gate,
            same_ce_mean=sc_m,
            same_ce_spread=sc_s,
            same_ce_weight=sc_w,
            same_ce_bias=sc_b,
            same_ce_scale=float(args.same_ce_scale),
            same_ce_min_cos=float(args.same_ce_min_cos),
        )
        gate_out = args.gate_out if args.gate_out is not None else (args.out / f"c1_gate_f{args.held_fold}_v6.json")
        gate.save(gate_out)
        diag_out = gate_out.with_name(f"{gate_out.stem}_diag.json")
        diag_out.write_text(json.dumps({"base_gate": str(args.base_gate), "held_fold": int(args.held_fold), "excluded_keys": len(ex_keys), "same_ce": sc_diag}, indent=2) + "\n")
        print("Fitted C1Gate (base+same_ce):", json.dumps(gate.to_dict(), indent=2), flush=True)
        print("Same-CE diag:", json.dumps(sc_diag, indent=2), flush=True)
        return

    is_v4_like = bool(args.v4 or args.v5)
    ckpt_by_fold = parse_bag_ckpt_by_fold(args.bag_ckpt_by_fold) if is_v4_like else {}
    oof_fit_folds: list[int] | None = None
    if is_v4_like:
        if ckpt_by_fold:
            if args.bag_ckpt is not None and args.held_fold not in ckpt_by_fold:
                ckpt_by_fold[int(args.held_fold)] = args.bag_ckpt
            oof_fit_folds = sorted(f for f in ckpt_by_fold if f != int(args.held_fold))
            if not oof_fit_folds:
                raise ValueError("--bag-ckpt-by-fold must include at least one fit fold != --held-fold")
        elif args.bag_ckpt is None:
            raise ValueError("--v4/--v5 requires --bag-ckpt-by-fold FOLD=PATH (or --bag-ckpt PATH with --allow-insample-bag-fit)")
        elif not args.allow_insample_bag_fit:
            raise ValueError(
                "single --bag-ckpt leaks in-sample BagModel predictions on fit folds; pass --bag-ckpt-by-fold FOLD=PATH or --allow-insample-bag-fit"
            )
    is_v3_like = bool(args.v3 or args.v4 or args.v5)
    rank_mode = "v2" if is_v3_like else "v1"
    ext_dir = EXT_LIB if args.use_extlib else None
    extras_list: list[Path] = []
    if args.use_massbank2026:
        extras_list.append(MASSBANK_2026)
    if args.use_clean_ext_v1 and CLEAN_EXT_V1.is_file():
        extras_list.append(CLEAN_EXT_V1)
    if args.use_open_ext_v4 and OPEN_EXT_V4.is_file():
        extras_list.append(OPEN_EXT_V4)
    elif args.use_open_ext_v3 and OPEN_EXT_V3.is_file():
        extras_list.append(OPEN_EXT_V3)
    if args.use_open_ext_wave2 and OPEN_EXT_WAVE2.is_file():
        extras_list.append(OPEN_EXT_WAVE2)
    extras = extras_list if extras_list else None
    prefix = (
        "lib_features_v6_c1v5_oof"
        if (args.v5 and ckpt_by_fold)
        else (
            "lib_features_v6_c1v5"
            if args.v5
            else (
                "lib_features_v5_neural_oof"
                if (args.v4 and ckpt_by_fold)
                else ("lib_features_v5_neural" if is_v4_like else ("lib_features_v4" if args.v3 else "lib_features"))
            )
        )
    )
    table = roster.load()
    annotated = lb_calibrate.annotate_panel(table=table)
    fold_by_mid = (
        dict(zip(annotated["molecule_id"].cast(pl.String).to_list(), [int(f) for f in annotated["fold"].to_list()], strict=True))
        if ckpt_by_fold
        else None
    )
    only_mids: set[str] | None = None
    sub_tags: list[str] = []
    if args.tims_only or args.only_oof_folds:
        sub_ann = annotated.filter(pl.col("population").is_null())
        if args.tims_only:
            sub_ann = sub_ann.filter(pl.col("tims"))
            sub_tags.append("tims")
        if args.only_oof_folds and ckpt_by_fold:
            oof_fs = sorted(ckpt_by_fold.keys())
            sub_ann = sub_ann.filter(pl.col("fold").is_in(oof_fs))
            sub_tags.append("f" + "".join(str(f) for f in oof_fs))
        only_mids = set(sub_ann["molecule_id"].cast(pl.String).to_list())
    eff_top_k = 12 if args.v5 else 10
    if sub_tags:
        prefix = f"{prefix}_{'_'.join(sub_tags)}_k{eff_top_k}"
    elif args.v5:
        prefix = f"{prefix}_k{eff_top_k}"
    df_cls, df_all = extract_panel_features(
        args.out,
        force=args.force,
        top_k=eff_top_k,
        rank_mode=rank_mode,
        tol=args.tol,
        tol_ppm=args.tol_ppm,
        ext_lib_dir=ext_dir,
        extra_ms2_parquets=extras,
        prefix=prefix,
        bag_ckpt=args.bag_ckpt if (is_v4_like and not ckpt_by_fold) else None,
        bag_ckpt_by_fold=ckpt_by_fold if ckpt_by_fold else None,
        fold_by_mid=fold_by_mid,
        neural_rerank_w=args.neural_rerank_w if is_v4_like else 0.0,
        device_name=args.device,
        c1_v5=args.v5,
        only_mids=only_mids,
    )
    fnames = (
        c1_gate.FEATURE_NAMES_V5
        if args.v5
        else (c1_gate.FEATURE_NAMES_V4 if args.v4 else (c1_gate.FEATURE_NAMES_V3 if args.v3 else c1_gate.FEATURE_NAMES))
    )

    gate, diag = fit_gate_on_fit_folds(
        annotated,
        df_cls,
        df_all,
        held_fold=args.held_fold,
        target_c1_prior=args.target_c1_prior,
        l2=args.l2,
        v3=args.v3,
        v4=args.v4,
        v5=args.v5,
        feature_names=fnames,
        top_train_rank=args.top_train_rank,
        calibrate=is_v3_like,
        neural_rerank_w=args.neural_rerank_w if is_v4_like else 0.0,
        oof_fit_folds=oof_fit_folds,
        ppm_jitter_std=args.ppm_jitter_std,
        iso_w_pos=args.iso_w_pos,
        iso_w_neg=args.iso_w_neg,
        iso_w_hit_gap=args.iso_w_hit_gap,
    )
    gate = replace(gate, neural_temp=args.neural_temp, absent_floor=args.absent_floor)
    if args.fit_same_ce:
        ex_keys = _held_fold_excluded_keys(args.held_fold)
        sc_m, sc_s, sc_w, sc_b, sc_diag = c1_gate.fit_same_ce_physics_llr(
            TRAIN,
            excluded_keys=ex_keys,
            own_map=_load_own_map(),
            min_cos=args.same_ce_min_cos,
        )
        gate = replace(
            gate,
            same_ce_mean=sc_m,
            same_ce_spread=sc_s,
            same_ce_weight=sc_w,
            same_ce_bias=sc_b,
            same_ce_scale=float(args.same_ce_scale),
            same_ce_min_cos=float(args.same_ce_min_cos),
        )
        diag["same_ce"] = sc_diag
    default_name = (
        f"c1_gate_f{args.held_fold}_v5.json"
        if args.v5
        else (
            f"c1_gate_f{args.held_fold}_v4.json"
            if args.v4
            else (f"c1_gate_f{args.held_fold}_v3.json" if args.v3 else f"c1_gate_f{args.held_fold}.json")
        )
    )
    gate_out = args.gate_out if args.gate_out is not None else (args.out / default_name)
    gate.save(gate_out)
    diag_out = gate_out.with_name(f"{gate_out.stem}_diag.json")
    diag_out.write_text(json.dumps(diag, indent=2) + "\n")
    print("Fitted C1Gate:", json.dumps(gate.to_dict(), indent=2), flush=True)
    print("Fold-0 diag:", json.dumps(diag, indent=2), flush=True)

    if not args.skip_raw_top:
        for tag, raw_p in (
            ("inverse_bag_f0", panel.RUNS / "inverse_bag_f0/raw_top_f0.parquet"),
            ("inverse_bag_v3_f0", panel.RUNS / "inverse_bag_v3_f0/raw_top_f0.parquet"),
        ):
            if raw_p.exists():
                sfx = "_gated_v4" if args.v4 else ("_gated_v3" if args.v3 else "_gated")
                eval_gate_on_raw_top(raw_p, args.out / f"{tag}{sfx}", gate, df_cls, df_all, mode=args.fusion_mode)
                print(f"Wrote gated ({args.fusion_mode}) rankings for {tag}", flush=True)


if __name__ == "__main__":
    main()
