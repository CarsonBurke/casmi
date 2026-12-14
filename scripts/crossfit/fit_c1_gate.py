from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import metric_keys
from casmi.pipeline.crossfit import ROOT, c1_gate, catalogue, folds, lb_calibrate, panel, roster

TRAIN = ROOT / "data/raw/competition/train.parquet"
EXT_LIB = ROOT / "data/library_open_v2"
MASSBANK_2026 = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
OUT = panel.RUNS / "c1_gate"
FEATURES_SCHEMA_V2 = "c1_lib_features_v2"
FEATURES_SCHEMA_V4 = "c1_lib_features_v4"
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
) -> tuple[pl.DataFrame, pl.DataFrame]:
    p_cls = out_dir / f"{prefix}_class.parquet"
    p_all = out_dir / f"{prefix}_all.parquet"
    meta_p = out_dir / f"{prefix}_meta.json"
    schema_tag = FEATURES_SCHEMA_V4 if rank_mode == "v2" else FEATURES_SCHEMA_V2
    eff_tol = (c1_gate.TOL_V2 if rank_mode == "v2" else c1_gate.entropy.TOL) if tol is None else float(tol)
    eff_tol_ppm = (c1_gate.TOL_PPM_V2 if rank_mode == "v2" else 0.0) if tol_ppm is None else float(tol_ppm)
    extra_names = [str(p) for p in (extra_ms2_parquets or ())]
    ext_str = str(ext_lib_dir) if ext_lib_dir is not None else ""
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
        ):
            return pl.read_parquet(p_cls), pl.read_parquet(p_all)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = c1_gate.LibraryIndex(
        TRAIN,
        ext_lib_dir=ext_lib_dir,
        extra_ms2_parquets=extra_ms2_parquets,
    )
    own_map, mol_keys = _load_own_map_and_mol_keys()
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
    for b_id in batches:
        q_path = panel.QUERIES / f"batch{b_id:02d}/test.parquet"
        if not q_path.exists():
            continue
        q_df = pl.read_parquet(q_path)
        is_tims = pl.col("instrument_type").eq_missing(panel.TIMSTOF)
        q_parts = [
            (q_df.filter(is_tims), True),
            (q_df.filter(~is_tims), False),
        ]
        peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for rmap, kmap, target in ((rem_cls, rem_k_cls, rows_cls), (rem_all, rem_k_all, rows_all)):
            for q_sub, use_shift in q_parts:
                if q_sub.is_empty():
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
                            "frac_scans_ge50": h["frac_scans_ge50"],
                            "n_matched_frag": h["n_matched_frag"],
                            "n_frag": h["n_frag"],
                            "same_adduct": h["same_adduct"],
                            "pmz_err_ppm": h["pmz_err_ppm"],
                            "n_ge50": h["n_ge50"],
                            "n_ge70": h["n_ge70"],
                            "n_ge80": h["n_ge80"],
                            "gap_to_best": h["gap_to_best"],
                            "rank_score": h["rank_score"],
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
    hit_y: list[int] = []
    hit_p: list[float] = []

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
                if max(float(h["s1"]), float(h.get("s_noprec", 0.0)), float(h.get("modcos_nl", 0.0))) >= 0.90 and int(h.get("n_matched_frag", h.get("n_frag", 0))) >= 15:
                    tp_hit_hi_p.append(p)
            else:
                best_other_p = max(best_other_p, p)
            hit_y.append(1 if is_tp else 0)
            hit_p.append(p)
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
            hit_y.append(0)
            hit_p.append(p)
        bag_fp_p.append(max_fp)

    bag_pos_arr = np.asarray(bag_pos_p, dtype=np.float64)
    bag_fp_arr = np.asarray(bag_fp_p, dtype=np.float64)
    bag_y = np.concatenate([np.ones(len(bag_pos_arr), dtype=np.int8), np.zeros(len(bag_fp_arr), dtype=np.int8)])
    bag_s = np.concatenate([bag_pos_arr, bag_fp_arr])
    auc_bag = _auroc(bag_y, bag_s)
    auc_hit = _auroc(np.asarray(hit_y, dtype=np.int8), np.asarray(hit_p, dtype=np.float64))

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
    }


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
    feature_names: tuple[str, ...] | None = None,
    top_train_rank: int = 5,
    calibrate: bool = False,
    min_s1: float = 0.45,
) -> tuple[c1_gate.C1Gate, dict]:
    fit_m = folds.fit_mask(annotated["fold"].to_numpy(), annotated["buffer"].to_numpy(), (held_fold,))
    flt = pl.Series(fit_m) & pl.col("population").is_null()
    if timstof_only:
        flt = flt & pl.col("tims")
    fit_bags = annotated.filter(flt).select(
        "bag", "molecule_id", "class", "kind", "tims", "fold", "cluster", truth=pl.col("key")
    )
    use_fnames = feature_names if feature_names is not None else (c1_gate.FEATURE_NAMES_V3 if v3 else c1_gate.FEATURE_NAMES)
    rank_cap = int(top_train_rank) if v3 else 1
    sub_cls = df_cls.filter(pl.col("rank") < rank_cap)
    sub_all = df_all.filter(pl.col("rank") < rank_cap)

    c1_all_fit = fit_bags.filter(pl.col("class") == 1)
    c1_fit = c1_all_fit.join(sub_cls, on="molecule_id", how="inner")
    c23_fit = fit_bags.join(sub_all, on="molecule_id", how="inner")

    sim_expr = _pass_min_sim_expr(min_s1, v3)
    c1_pos = c1_fit.filter((pl.col("key") == pl.col("truth")) & sim_expr)
    c1_neg = c1_fit.filter((pl.col("key") != pl.col("truth")) & sim_expr)
    all_neg = c23_fit.filter(sim_expr)

    n_c1_tot = max(c1_all_fit.height, 1)
    n_all_tot = max(fit_bags.height, 1)
    r_tp = c1_pos.height / n_c1_tot
    r_c1_fp = c1_neg.height / n_c1_tot
    r_nonc1_fp = all_neg.height / n_all_tot
    mass_pos = target_c1_prior * r_tp
    mass_neg_c1 = target_c1_prior * r_c1_fp
    mass_neg_nonc1 = (1.0 - target_c1_prior) * r_nonc1_fp
    mass_tot = max(mass_pos + mass_neg_c1 + mass_neg_nonc1, 1e-12)
    w_pos = (mass_pos / mass_tot) / max(c1_pos.height, 1)
    w_neg_c1 = (mass_neg_c1 / mass_tot) / max(c1_neg.height, 1)
    w_neg_nonc1 = (mass_neg_nonc1 / mass_tot) / max(all_neg.height, 1)

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    w_rows: list[float] = []
    g_rows: list[int] = []

    for row in c1_pos.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row, use_fnames))
        y_rows.append(1.0)
        w_rows.append(w_pos * (2.0 if row["tims"] else 1.0))
        g_rows.append(int(row["fold"]))
    for row in c1_neg.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row, use_fnames))
        y_rows.append(0.0)
        w_rows.append(w_neg_c1 * (2.0 if row["tims"] else 1.0))
        g_rows.append(int(row["fold"]))
    for row in all_neg.iter_rows(named=True):
        x_rows.append(c1_gate.hit_features(row, use_fnames))
        y_rows.append(0.0)
        w_rows.append(w_neg_nonc1 * (2.0 if row["tims"] else 1.0))
        g_rows.append(int(row["fold"]))

    x_arr = np.vstack(x_rows)
    y_arr = np.array(y_rows, dtype=np.float64)
    w_arr = np.array(w_rows, dtype=np.float64)
    g_arr = np.array(g_rows, dtype=np.int64)

    nonneg = (
        (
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
        if v3
        else ("same_adduct",)
    )
    nonpos = ("pmz_err_ppm_excess", "pmz_err_ppm_scaled", "log1p_n_comp_ge70", "gap_to_best") if v3 else ()
    gate = c1_gate.fit_c1_gate(
        x_arr,
        y_arr,
        sample_weights=w_arr,
        l2=l2,
        held_fold=held_fold,
        fold_generation=folds.generation(),
        min_s1=min_s1,
        feature_names=use_fnames,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3 if v3 else c1_gate.C1_GATE_SCHEMA_V1,
        rank_aware=v3,
        nonneg_features=nonneg,
        nonpos_features=nonpos,
        calibrate=calibrate or v3,
        cv_groups=g_arr,
    )

    diag = evaluate_c1_metrics(annotated, df_cls, df_all, gate, held_fold=held_fold, top_k_eval=rank_cap if v3 else 1)
    diag["fit_pos"] = c1_pos.height
    diag["fit_neg"] = c1_neg.height + all_neg.height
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--gate-out", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--held-fold", type=int, default=0)
    ap.add_argument("--target-c1-prior", type=float, default=0.17)
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--neural-temp", type=float, default=1.0)
    ap.add_argument("--absent-floor", type=float, default=0.15)
    ap.add_argument("--fusion-mode", choices=("mixture", "bayes_odds"), default="mixture")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--tol-ppm", type=float, default=None)
    ap.add_argument("--top-train-rank", type=int, default=5)
    ap.add_argument("--use-extlib", action="store_true")
    ap.add_argument("--use-massbank2026", action="store_true")
    ap.add_argument("--skip-raw-top", action="store_true")
    args = ap.parse_args()

    rank_mode = "v2" if args.v3 else "v1"
    ext_dir = EXT_LIB if args.use_extlib else None
    extras = [MASSBANK_2026] if args.use_massbank2026 else None
    prefix = "lib_features_v4" if args.v3 else "lib_features"
    df_cls, df_all = extract_panel_features(
        args.out,
        force=args.force,
        rank_mode=rank_mode,
        tol=args.tol,
        tol_ppm=args.tol_ppm,
        ext_lib_dir=ext_dir,
        extra_ms2_parquets=extras,
        prefix=prefix,
    )
    table = roster.load()
    annotated = lb_calibrate.annotate_panel(table=table)
    fnames = c1_gate.FEATURE_NAMES_V3 if args.v3 else c1_gate.FEATURE_NAMES

    gate, diag = fit_gate_on_fit_folds(
        annotated,
        df_cls,
        df_all,
        held_fold=args.held_fold,
        target_c1_prior=args.target_c1_prior,
        l2=args.l2,
        v3=args.v3,
        feature_names=fnames,
        top_train_rank=args.top_train_rank,
        calibrate=args.v3,
    )
    gate = replace(gate, neural_temp=args.neural_temp, absent_floor=args.absent_floor)
    gate_out = args.gate_out if args.gate_out is not None else (args.out / (f"c1_gate_f{args.held_fold}_v3.json" if args.v3 else f"c1_gate_f{args.held_fold}.json"))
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
                sfx = "_gated_v3" if args.v3 else "_gated"
                eval_gate_on_raw_top(raw_p, args.out / f"{tag}{sfx}", gate, df_cls, df_all, mode=args.fusion_mode)
                print(f"Wrote gated ({args.fusion_mode}) rankings for {tag}", flush=True)


if __name__ == "__main__":
    main()
