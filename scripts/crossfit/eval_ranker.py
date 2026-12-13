from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.metric import MAX_RANK, expected_rr
from casmi.pipeline.crossfit import ROOT, component, folds, lgb_baseline, rankeval, roster

RUNS = ROOT / "runs/crossfit"
ACQ_SLICES = ("ce_regime", "polarity_regime", "adduct_regime", "n_scans_bin", "heavy")


def _json_default(obj: object) -> object:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _csv_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _csv_ints(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    return vals or None


def _opt_pos_int(raw: str) -> int | None:
    if raw.strip().lower() == "none":
        return None
    val = int(raw)
    return None if val <= 0 else val


def _summarize_1d(arr: np.ndarray) -> list[float]:
    lo, hi = np.quantile(arr[1:], [0.025, 0.975])
    return [float(arr[0]), float(lo), float(hi)]


def _summarize_paired(raw: dict, order: tuple[str, ...] | None = None) -> dict[str, dict]:
    cells = raw["cells"]
    keys = [k for k in (order or ()) if k in cells] + [k for k in sorted(cells) if order is None or k not in order]
    out: dict[str, dict] = {}
    for c in keys:
        info = cells[c]
        d = info["draws"]
        diff = d[:, 0] - d[:, 1]
        out[c] = {
            "bags": info["bags"],
            "clusters": info["clusters"],
            "n_eff_clusters": info["n_eff_clusters"],
            "arm": _summarize_1d(d[:, 0]),
            "zp_arm": _summarize_1d(d[:, 1]),
            "delta": _summarize_1d(diff),
            "p_better": float(np.mean(diff[1:] > 0.0)),
        }
    return out


def _oof_to_bags(oof: pl.DataFrame, arm: str) -> pl.DataFrame:
    better_col = f"better_{arm}"
    tied_col = f"tied_{arm}"
    if better_col not in oof.columns or tied_col not in oof.columns:
        raise ValueError(f"arm {arm!r} missing required columns {better_col!r}/{tied_col!r}")
    listed = oof["listed"].cast(pl.Boolean).fill_null(False).to_numpy()
    better = oof[better_col].cast(pl.Int64).to_numpy()
    tied = oof[tied_col].cast(pl.Int64).to_numpy()
    rr = np.where(listed, expected_rr(better, tied), 0.0)
    top1 = (listed & (better == 0) & (tied == 0)).astype(np.float64)
    recall_at_25 = (listed & (better + tied < MAX_RANK)).astype(np.float64)
    cols: dict[str, pl.Series | np.ndarray] = {
        "bag": oof["bag"].cast(pl.Int64),
        "listed": listed,
        "better": better,
        "tied": tied,
        "rr": rr,
        "top1": top1,
        "recall_at_25": recall_at_25,
    }
    if "size" in oof.columns:
        cols["size"] = oof["size"].cast(pl.Int64)
    if "null_logp" in oof.columns:
        cols["null_score"] = oof["null_logp"].cast(pl.Float64)
    if "withheld_null_logp" in oof.columns:
        cols["withheld_null_score"] = oof["withheld_null_logp"].cast(pl.Float64)
    return pl.DataFrame(cols)


def _posterior_summary(
    arm_by_g: dict[str, np.ndarray],
    zp_by_g: dict[str, np.ndarray],
    post: dict,
) -> dict:
    contrast = rankeval.posterior_integrated_contrast(arm_by_g, zp_by_g, post)
    groups = list(post["groups"])
    w = np.asarray(post["weights"], dtype=np.float64)
    first = next(iter(arm_by_g.values()))
    n_rows = len(first)
    arm_mat = np.zeros((n_rows, len(groups)), dtype=np.float64)
    zp_mat = np.zeros((n_rows, len(groups)), dtype=np.float64)
    for i, g in enumerate(groups):
        if g in arm_by_g:
            arm_mat[:, i] = arm_by_g[g]
        if g in zp_by_g:
            zp_mat[:, i] = zp_by_g[g]
    w_mean_raw = w.mean(axis=0)
    w_mean_sum = float(w_mean_raw.sum())
    w_mean = w_mean_raw / w_mean_sum if w_mean_sum > 0.0 else np.full(len(groups), 1.0 / len(groups), dtype=np.float64)
    m = min(n_rows - 1, w.shape[0])
    arm_joint = np.sum(arm_mat[1 : m + 1] * w[:m], axis=1)
    zp_joint = np.sum(zp_mat[1 : m + 1] * w[:m], axis=1)
    arm_lo, arm_hi = np.quantile(arm_joint, [0.025, 0.975])
    zp_lo, zp_hi = np.quantile(zp_joint, [0.025, 0.975])
    return {
        "posterior": {k: v for k, v in post.items() if k != "weights"},
        "mean_weights": dict(contrast["mean_weights"]),
        "median_weights": dict(contrast["median_weights"]),
        "contrast": contrast,
        "arm_joint": [float(arm_mat[0] @ w_mean), float(arm_lo), float(arm_hi)],
        "zp_joint": [float(zp_mat[0] @ w_mean), float(zp_lo), float(zp_hi)],
    }


def _absence_aurocs(df: pl.DataFrame) -> dict:
    if "absent" not in df.columns or "arm_null_score" not in df.columns:
        return {}
    absent = df["absent"].cast(pl.Boolean).fill_null(False).to_numpy()
    np_mask = df["np"].cast(pl.Boolean).fill_null(False).to_numpy() if "np" in df.columns else np.zeros(df.height, dtype=bool)
    null_s = df["arm_null_score"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    ok_n = np.isfinite(null_s)
    out: dict[str, object] = {
        "n_absent": int((absent & ok_n).sum()),
        "n_present": int((~absent & ok_n).sum()),
        "genuine_absent_vs_present": rankeval.safe_auc(null_s[absent & ok_n], null_s[~absent & ok_n]),
    }
    if "arm_withheld_null_score" in df.columns:
        wnull_s = df["arm_withheld_null_score"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        ok_w = np.isfinite(wnull_s)
        out["withheld_vs_plain_present"] = rankeval.safe_auc(wnull_s[~absent & ok_w], null_s[~absent & ok_n])
        out["withheld_np_vs_plain_np"] = rankeval.safe_auc(
            wnull_s[~absent & np_mask & ok_w],
            null_s[~absent & np_mask & ok_n],
        )
    return out


def _headline_tables(report: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows: list[dict] = []
    for n_key, entry in report["lb_posterior"].items():
        cm = entry["contrast"]["delta_median_mix"]
        cj = entry["contrast"]["delta_joint"]
        rows.append(
            {
                "section": "lb_posterior",
                "label": f"median_mix_n{n_key}",
                "bags": report["bags"],
                "clusters": report["clusters"],
                "n_eff_clusters": None,
                "arm": cm["alt"][0],
                "zp_arm": cm["lgb"][0],
                "delta": cm["point"],
                "ci_lo": cm["ci"][0],
                "ci_hi": cm["ci"][1],
                "p_better": cm["p_better"],
            }
        )
        rows.append(
            {
                "section": "lb_posterior",
                "label": f"joint_n{n_key}",
                "bags": report["bags"],
                "clusters": report["clusters"],
                "n_eff_clusters": None,
                "arm": entry["arm_joint"][0],
                "zp_arm": entry["zp_joint"][0],
                "delta": cj["point"],
                "ci_lo": cj["ci"][0],
                "ci_hi": cj["ci"][1],
                "p_better": cj["p_better"],
            }
        )
    for section, mapping in (
        ("stratum_bag", report["strata_bag"]),
        ("stratum_clu", report["strata_cluster_equal"]),
        ("timstof_bag", report["timstof_strata_bag"]),
        ("timstof_clu", report["timstof_strata_cluster_equal"]),
    ):
        for label, info in mapping.items():
            rows.append(
                {
                    "section": section,
                    "label": label,
                    "bags": info["bags"],
                    "clusters": info["clusters"],
                    "n_eff_clusters": info["n_eff_clusters"],
                    "arm": info["arm"][0],
                    "zp_arm": info["zp_arm"][0],
                    "delta": info["delta"][0],
                    "ci_lo": info["delta"][1],
                    "ci_hi": info["delta"][2],
                    "p_better": info["p_better"],
                }
            )

    acq_rows: list[dict] = []
    for col, mapping in report["acquisition_slices"].items():
        for val, info in mapping.items():
            acq_rows.append(
                {
                    "slice": col,
                    "value": val,
                    "bags": info["bags"],
                    "clusters": info["clusters"],
                    "n_eff_clusters": info["n_eff_clusters"],
                    "arm": info["arm"][0],
                    "zp_arm": info["zp_arm"][0],
                    "delta": info["delta"][0],
                    "ci_lo": info["delta"][1],
                    "ci_hi": info["delta"][2],
                    "p_better": info["p_better"],
                }
            )
    return pl.DataFrame(rows), pl.DataFrame(acq_rows)


def cmd_headline(args: argparse.Namespace) -> int:
    run_dir = RUNS / args.run
    paths = sorted(run_dir.glob("fold*/oof.parquet"))
    if not paths:
        raise FileNotFoundError(f"no fold*/oof.parquet found under {run_dir}")
    oof = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed").sort("bag")
    arm_bags = _oof_to_bags(oof, args.arm)
    zp_bags = _oof_to_bags(oof, args.zp_arm)

    ann = rankeval.annotate_roster(load_pack=not args.no_pack)
    arm_r = arm_bags.rename({c: f"arm_{c}" for c in arm_bags.columns if c != "bag"})
    zp_r = zp_bags.rename({c: f"zp_{c}" for c in zp_bags.columns if c != "bag"})
    joined = ann.join(arm_r, on="bag", how="inner").join(zp_r, on="bag", how="inner").sort("bag")
    if joined.height == 0:
        raise ValueError("no overlapping bags between oof and annotated roster")

    clusters = joined["cluster"].to_numpy()
    probe_groups = joined["probe_group"].to_numpy()
    domain_groups = joined["domain_group"].to_numpy()
    arm_rr = joined["arm_rr"].to_numpy().astype(np.float64)
    zp_rr = joined["zp_rr"].to_numpy().astype(np.float64)

    draws_bag = rankeval.bayesian_cluster_draws(
        clusters, probe_groups, {"arm": arm_rr, "zp_arm": zp_rr}, draws=args.draws, seed=rankeval.SEED, cluster_equal=False,
    )
    draws_clu = rankeval.bayesian_cluster_draws(
        clusters, probe_groups, {"arm": arm_rr, "zp_arm": zp_rr}, draws=args.draws, seed=rankeval.SEED, cluster_equal=True,
    )
    strata_bag = _summarize_paired(draws_bag, order=rankeval.ALL_GROUPS)
    strata_clu = _summarize_paired(draws_clu, order=rankeval.ALL_GROUPS)

    arm_by_g = {g: info["draws"][:, 0] for g, info in draws_bag["cells"].items()}
    zp_by_g = {g: info["draws"][:, 1] for g, info in draws_bag["cells"].items()}
    arm_clu_g = {g: info["draws"][:, 0] for g, info in draws_clu["cells"].items()}
    zp_clu_g = {g: info["draws"][:, 1] for g, info in draws_clu["cells"].items()}

    sizes = list(dict.fromkeys([int(args.public_size), 133, 200]))
    lb_posterior: dict[str, dict] = {}
    lb_posterior_clu: dict[str, dict] = {}
    for n_pub in sizes:
        post = rankeval.lb_posterior_draws(public_size=n_pub, draws=args.draws, seed=rankeval.SEED)
        lb_posterior[str(n_pub)] = _posterior_summary(arm_by_g, zp_by_g, post)
        lb_posterior_clu[str(n_pub)] = _posterior_summary(arm_clu_g, zp_clu_g, post)

    tims_mask = joined["domain"].to_numpy() == "timstof"
    tims_order = tuple(f"{g}|timstof" for g in rankeval.TIMSTOF_PRIMARY_GROUPS)
    timstof_strata_bag: dict[str, dict] = {}
    timstof_strata_clu: dict[str, dict] = {}
    timstof_np_neff = 0.0
    if tims_mask.any():
        td_bag = rankeval.bayesian_cluster_draws(
            clusters[tims_mask],
            domain_groups[tims_mask],
            {"arm": arm_rr[tims_mask], "zp_arm": zp_rr[tims_mask]},
            draws=args.draws,
            seed=rankeval.SEED,
            cluster_equal=False,
        )
        td_clu = rankeval.bayesian_cluster_draws(
            clusters[tims_mask],
            domain_groups[tims_mask],
            {"arm": arm_rr[tims_mask], "zp_arm": zp_rr[tims_mask]},
            draws=args.draws,
            seed=rankeval.SEED,
            cluster_equal=True,
        )
        all_td_bag = _summarize_paired(td_bag, order=tims_order)
        all_td_clu = _summarize_paired(td_clu, order=tims_order)
        timstof_strata_bag = {k: all_td_bag[k] for k in tims_order if k in all_td_bag}
        timstof_strata_clu = {k: all_td_clu[k] for k in tims_order if k in all_td_clu}
        np_ts = tims_mask & np.isin(probe_groups, ("np_annotated", "np_unannotated"))
        if np_ts.any():
            timstof_np_neff = rankeval.n_eff_clusters(clusters[np_ts])

    acq_slices: dict[str, dict] = {}
    for col in ACQ_SLICES:
        if col in joined.columns:
            vals = joined[col].cast(pl.String).fill_null("null").to_numpy()
            acq_raw = rankeval.bayesian_cluster_draws(
                clusters, vals, {"arm": arm_rr, "zp_arm": zp_rr}, draws=args.draws, seed=rankeval.SEED, cluster_equal=False,
            )
            acq_slices[col] = _summarize_paired(acq_raw)

    absence_auroc = {
        "all": _absence_aurocs(joined),
        "timstof": _absence_aurocs(joined.filter(pl.col("domain") == "timstof")),
    }

    report = {
        "run": args.run,
        "folds": [p.parent.name for p in paths],
        "arm": args.arm,
        "zp_arm": args.zp_arm,
        "draws": int(args.draws),
        "public_size": int(args.public_size),
        "pack_loaded": not args.no_pack,
        "bags": int(joined.height),
        "clusters": int(draws_bag["clusters"]),
        "strata_bag": strata_bag,
        "strata_cluster_equal": strata_clu,
        "lb_posterior": lb_posterior,
        "lb_posterior_cluster_equal": lb_posterior_clu,
        "timstof_np_n_eff_clusters": float(timstof_np_neff),
        "timstof_strata_bag": timstof_strata_bag,
        "timstof_strata_cluster_equal": timstof_strata_clu,
        "acquisition_slices": acq_slices,
        "absence_auroc": absence_auroc,
    }

    out_path = Path(args.out) if args.out else run_dir / "rankeval_headline.json"
    _write_json(out_path, report)

    main_tbl, acq_tbl = _headline_tables(report)
    with pl.Config(tbl_rows=100, tbl_cols=20, fmt_str_lengths=48, tbl_width_chars=240):
        print(main_tbl)
        if acq_tbl.height:
            print(acq_tbl)
    print("absence_auroc", json.dumps(absence_auroc, default=_json_default))
    print("wrote", out_path)
    return 0


def _reduce_by_fold(
    cands: pl.DataFrame,
    row_fold: np.ndarray,
    scores: np.ndarray,
    fold_temps: dict[int, float],
    schema: lgb_baseline.FeatureSchema,
) -> pl.DataFrame:
    keep_cols = [schema.bag_col, schema.key_col, schema.truth_col]
    if schema.formula_col in cands.columns and schema.formula_col not in keep_cols:
        keep_cols.append(schema.formula_col)
    parts: list[pl.DataFrame] = []
    for k in sorted(fold_temps):
        mask = row_fold == k
        if not mask.any():
            continue
        sub_scores = scores[mask]
        if not np.isfinite(sub_scores).all():
            raise ValueError(f"fold {k}: non-finite predictions in evaluated fold")
        sub = cands.filter(pl.Series(mask)).select(keep_cols)
        if schema.bag_col != "bag":
            sub = sub.rename({schema.bag_col: "bag"})
        sub = sub.with_columns(pl.Series("_score", sub_scores))
        parts.append(
            rankeval.reduce_candidates(
                sub,
                temperature=float(fold_temps[k]),
                key_col=schema.key_col,
                formula_col=schema.formula_col,
                score_col="_score",
                truth_col=schema.truth_col,
            )
        )
    if not parts:
        empty = pl.DataFrame(
            schema={"bag": pl.Int64, schema.key_col: pl.String, "_score": pl.Float64, schema.truth_col: pl.Boolean}
        )
        return rankeval.reduce_candidates(
            empty, key_col=schema.key_col, formula_col=schema.formula_col, score_col="_score", truth_col=schema.truth_col,
        )
    return pl.concat(parts, how="vertical_relaxed").sort("bag")


def _bag_summary(bags_df: pl.DataFrame) -> dict:
    if bags_df.height == 0:
        return {"bags": 0}
    listed = bags_df["listed"].cast(pl.Boolean).fill_null(False).to_numpy()
    out: dict[str, object] = {
        "bags": int(bags_df.height),
        "listed_share": float(listed.mean()),
        "rr": float(bags_df["rr"].mean()),
        "top1": float(bags_df["top1"].mean()),
        "recall_at_25": float(bags_df["recall_at_25"].mean()),
    }
    for col in ("wf_rr", "xf_rr", "nll_raw", "nll_cal"):
        if col in bags_df.columns:
            arr = bags_df[col].to_numpy().astype(np.float64)
            fin = arr[np.isfinite(arr)]
            out[col] = float(fin.mean()) if len(fin) else None
    return out


def cmd_fit_lgb(args: argparse.Namespace) -> int:
    cands = pl.read_parquet(args.panel)
    folds_df = folds.load().sort("mol_id")
    ppm_col = None if args.ppm_col.strip().lower() == "none" else args.ppm_col.strip()
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=_csv_tuple(args.spectral_cols),
        prior_cols=_csv_tuple(args.prior_cols),
        shape_cols=_csv_tuple(args.shape_cols),
        np_clear_cols=_csv_tuple(args.np_clear_cols),
        categorical_cols=_csv_tuple(args.categorical_cols),
        ppm_col=ppm_col,
        np_flag_cols=_csv_tuple(args.np_flag_cols),
    )
    if schema.key_col not in cands.columns:
        raise ValueError(f"panel missing required key column {schema.key_col!r}")

    bag_to_mol: dict[int, int] | None = None
    if "mol_id" in cands.columns:
        row_mol = cands["mol_id"].to_numpy().astype(np.int64)
    else:
        r = roster.load().select("bag", "mol_id")
        bag_to_mol = dict(zip(r["bag"].to_list(), r["mol_id"].to_list(), strict=True))
        row_mol = np.array([bag_to_mol[int(b)] for b in cands[schema.bag_col].to_list()], dtype=np.int64)
    fold_arr = folds_df["fold"].to_numpy().astype(np.int64)
    row_fold = fold_arr[row_mol]

    rounds_ladder = _csv_ints(args.rounds_ladder)
    if not rounds_ladder:
        raise ValueError("--rounds-ladder must be non-empty")
    eval_folds = _csv_ints(args.folds)
    recipes = lgb_baseline.RECIPES if args.recipe == "both" else (args.recipe,)
    out_root = Path(args.out_dir)

    summary_rows: list[dict] = []
    for recipe in recipes:
        cfg = lgb_baseline.LgbConfig(
            recipe=recipe,
            rounds_ladder=rounds_ladder,
            non_np_share=args.non_np_share,
            max_neg=args.max_neg,
            num_threads=args.threads,
            seed=args.seed,
        )
        res = lgb_baseline.fit_crossfit_lgb(
            cands,
            folds_df,
            schema,
            cfg,
            bag_to_mol=bag_to_mol,
            eval_folds=eval_folds,
        )

        oof_bags = _reduce_by_fold(cands, row_fold, res.oof_scores, res.fold_temps, schema)
        zp_bags = _reduce_by_fold(cands, row_fold, res.zp_scores, res.fold_temps, schema)
        swap_bags = _reduce_by_fold(cands, row_fold, res.swap_scores, res.fold_temps, schema)
        swap_ppm_bags = _reduce_by_fold(cands, row_fold, res.swap_ppm_scores, res.fold_temps, schema)

        base_cols = [schema.bag_col, schema.key_col, schema.truth_col]
        eval_mask = np.isin(row_fold, sorted(res.fold_temps))
        eval_base = cands.filter(pl.Series(eval_mask)).select(base_cols)
        if schema.bag_col != "bag":
            eval_base = eval_base.rename({schema.bag_col: "bag"})
        m_swap = rankeval.swapguard_metrics(
            eval_base.with_columns(pl.Series("_score", res.zp_scores[eval_mask])),
            eval_base.with_columns(pl.Series("_score", res.swap_scores[eval_mask])),
            key_col=schema.key_col,
            score_col="_score",
            truth_col=schema.truth_col,
            mode="zp_swap",
        )
        m_swap_ppm = rankeval.swapguard_metrics(
            eval_base.with_columns(pl.Series("_score", res.zp_scores[eval_mask])),
            eval_base.with_columns(pl.Series("_score", res.swap_ppm_scores[eval_mask])),
            key_col=schema.key_col,
            score_col="_score",
            truth_col=schema.truth_col,
            mode="zp_swap_ppm",
        )

        recipe_dir = out_root / recipe
        recipe_dir.mkdir(parents=True, exist_ok=True)
        oof_bags.write_parquet(recipe_dir / "oof.parquet")
        zp_bags.write_parquet(recipe_dir / "zp.parquet")
        for k, booster in sorted(res.boosters.items()):
            booster.save_model(str(recipe_dir / f"fold{k}.txt"))
        np.savez_compressed(
            recipe_dir / "component_trained.npz",
            **{f"fold_{k}": np.asarray(v, dtype=bool) for k, v in sorted(res.component_trained.items())},
        )

        swap_payload = {
            **m_swap,
            "zp_swap": m_swap,
            "zp_swap_ppm": m_swap_ppm,
            "reduced": {
                "swap": _bag_summary(swap_bags),
                "swap_ppm": _bag_summary(swap_ppm_bags),
            },
        }
        _write_json(recipe_dir / "swap.json", swap_payload)

        oof_sum = _bag_summary(oof_bags)
        zp_sum = _bag_summary(zp_bags)
        meta_payload = {
            "recipe": recipe,
            "panel": str(Path(args.panel)),
            "eval_folds": list(sorted(res.fold_rounds)),
            "config": asdict(cfg),
            "schema": asdict(schema),
            "feature_names": res.feature_names,
            "group_map": res.group_map,
            "fold_rounds": {str(k): int(v) for k, v in sorted(res.fold_rounds.items())},
            "fold_temps": {str(k): float(v) for k, v in sorted(res.fold_temps.items())},
            "fold_cat_categories": {
                str(k): {col: list(cats) for col, cats in sorted(cmap.items())}
                for k, cmap in sorted(res.fold_cat_categories.items())
            },
            "inner_history": {
                str(k): {str(r): float(val) for r, val in sorted(hist.items())}
                for k, hist in sorted(res.inner_history.items())
            },
            "oof_summary": oof_sum,
            "zp_summary": zp_sum,
        }
        _write_json(recipe_dir / "meta.json", meta_payload)

        summary_rows.append(
            {
                "recipe": recipe,
                "bags": oof_sum["bags"],
                "oof_rr": oof_sum.get("rr"),
                "zp_rr": zp_sum.get("rr"),
                "swap_perm_rr": m_swap["perm_rr"],
                "swap_rho": m_swap["median_rho"],
                "swap_ppm_perm_rr": m_swap_ppm["perm_rr"],
                "swap_ppm_rho": m_swap_ppm["median_rho"],
                "rounds": ",".join(f"{k}:{v}" for k, v in sorted(res.fold_rounds.items())),
            }
        )

    with pl.Config(tbl_rows=20, tbl_cols=20, fmt_str_lengths=48, tbl_width_chars=240):
        print(pl.DataFrame(summary_rows))
    return 0


def _load_swap(path: str | None) -> dict | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    if "perm_rr" not in data and "zp_swap" in data:
        return dict(data["zp_swap"])
    return data


def _load_trained_components(
    path: Path | str | None,
    arm_name: str,
    exposed: bool,
) -> dict[int, component.Component] | None:
    if not path:
        return None
    p = Path(path)
    out: dict[int, component.Component] = {}
    with np.load(p, allow_pickle=False) as data:
        for key in data.files:
            if not key.startswith("fold_"):
                raise ValueError(f"{p}: unexpected key {key!r}, expected 'fold_<int>'")
            try:
                fold_id = int(key[5:])
            except ValueError as exc:
                raise ValueError(f"{p}: invalid fold key {key!r}") from exc
            arr = np.asarray(data[key])
            if arr.ndim != 1 or arr.dtype != np.bool_:
                raise ValueError(f"{p}[{key!r}] must be a 1D bool array, got shape={arr.shape} dtype={arr.dtype}")
            out[fold_id] = component.Component(
                name=f"{arm_name}_fold{fold_id}",
                role="ranking",
                trained=arr.copy(),
                exposed=exposed,
            )
    if not out:
        raise ValueError(f"{p}: no fold arrays found")
    return out


def cmd_compare(args: argparse.Namespace) -> int:
    if bool(args.serve_csv) != bool(args.offline_keys):
        raise ValueError("--serve-csv and --offline-keys must be supplied together")
    if bool(args.alt_zp) != bool(args.lgb_zp):
        raise ValueError("--alt-zp and --lgb-zp must be supplied together")
    if bool(args.alt_swap) != bool(args.lgb_swap):
        raise ValueError("--alt-swap and --lgb-swap must be supplied together")

    alt_bags = pl.read_parquet(args.alt)
    lgb_bags = pl.read_parquet(args.lgb)
    alt_zp_bags = pl.read_parquet(args.alt_zp) if args.alt_zp else None
    lgb_zp_bags = pl.read_parquet(args.lgb_zp) if args.lgb_zp else None
    alt_swap = _load_swap(args.alt_swap)
    lgb_swap = _load_swap(args.lgb_swap)
    alt_component = _load_trained_components(args.alt_trained, "alt", args.alt_exposed)
    lgb_component = _load_trained_components(args.lgb_trained, "lgb", args.lgb_exposed)

    serve_parity = None
    if args.serve_csv and args.offline_keys:
        offline_keys = json.loads(Path(args.offline_keys).read_text())
        serve_parity = rankeval.verify_serve_parity(offline_keys, Path(args.serve_csv))

    ann = rankeval.annotate_roster(load_pack=not args.no_pack)
    cfg = rankeval.GateConfig(public_size=args.public_size, draws=args.draws)
    report = rankeval.compare_rankers(
        alt_bags,
        lgb_bags,
        ann,
        alt_zp_bags=alt_zp_bags,
        lgb_zp_bags=lgb_zp_bags,
        alt_swap=alt_swap,
        lgb_swap=lgb_swap,
        alt_component=alt_component,
        lgb_component=lgb_component,
        serve_parity=serve_parity,
        config=cfg,
    )

    if args.out:
        _write_json(Path(args.out), report)

    with pl.Config(tbl_rows=100, tbl_cols=20, fmt_str_lengths=48, tbl_width_chars=240):
        print(rankeval.summary_table(report))

    verdict_view = {
        "verdict": report["verdict"],
        "gate_statuses": report["gate_statuses"],
        "missing_gates": report["missing_gates"],
        "insufficient_power_gates": report["insufficient_power_gates"],
        "gates": {
            name: {"status": gate["status"], "checks": gate.get("checks")}
            for name, gate in report["gates"].items()
        },
    }
    print(json.dumps(verdict_view, indent=2, default=_json_default))
    if args.strict and report["verdict"] != "PASS":
        return 1
    if args.fail_on_reject and report["verdict"] == "FAIL":
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="eval_ranker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_head = sub.add_parser("headline")
    p_head.add_argument("--run", default="scorer_v1")
    p_head.add_argument("--arm", default="np78")
    p_head.add_argument("--zp-arm", default="likelihood")
    p_head.add_argument("--out", default=None)
    p_head.add_argument("--draws", type=int, default=2048)
    p_head.add_argument("--public-size", type=int, default=133)
    p_head.add_argument("--no-pack", action="store_true")
    p_head.set_defaults(func=cmd_headline)

    p_fit = sub.add_parser("fit-lgb")
    p_fit.add_argument("--panel", required=True)
    p_fit.add_argument("--out-dir", required=True)
    p_fit.add_argument("--recipe", choices=(*lgb_baseline.RECIPES, "both"), default="both")
    p_fit.add_argument("--spectral-cols", required=True)
    p_fit.add_argument("--prior-cols", required=True)
    p_fit.add_argument("--shape-cols", default="")
    p_fit.add_argument("--np-clear-cols", default="")
    p_fit.add_argument("--categorical-cols", default="")
    p_fit.add_argument("--np-flag-cols", default="in_coconut,in_lotus,in_npatlas")
    p_fit.add_argument("--ppm-col", default="ppm")
    p_fit.add_argument("--folds", default=None)
    p_fit.add_argument("--rounds-ladder", default="100,200,300,500,800,1200")
    p_fit.add_argument("--non-np-share", type=float, default=0.22)
    p_fit.add_argument("--max-neg", type=_opt_pos_int, default=2000)
    p_fit.add_argument("--threads", type=int, default=4)
    p_fit.add_argument("--seed", type=int, default=20261212)
    p_fit.set_defaults(func=cmd_fit_lgb)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--alt", required=True)
    p_cmp.add_argument("--lgb", required=True)
    p_cmp.add_argument("--alt-zp", default=None)
    p_cmp.add_argument("--lgb-zp", default=None)
    p_cmp.add_argument("--alt-swap", default=None)
    p_cmp.add_argument("--lgb-swap", default=None)
    p_cmp.add_argument("--alt-trained", type=Path, default=None)
    p_cmp.add_argument("--lgb-trained", type=Path, default=None)
    p_cmp.add_argument("--alt-exposed", action="store_true")
    p_cmp.add_argument("--lgb-exposed", action="store_true")
    p_cmp.add_argument("--serve-csv", default=None)
    p_cmp.add_argument("--offline-keys", default=None)
    p_cmp.add_argument("--out", default=None)
    p_cmp.add_argument("--draws", type=int, default=4096)
    p_cmp.add_argument("--public-size", type=int, default=133)
    p_cmp.add_argument("--no-pack", action="store_true")
    p_cmp.add_argument("--fail-on-reject", action="store_true")
    p_cmp.add_argument("--strict", action="store_true")
    p_cmp.set_defaults(func=cmd_compare)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
