from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.core.data.domains import instrument_domain
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, bench_f0, lb_calibrate, panel, perturb
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    ReferenceMask,
    predict_dataframe,
)
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig

EXPOSURE_DIR = ROOT / "data/tmp/exposure_map_20261212"
EVALSETS_PATH = EXPOSURE_DIR / "evalsets.parquet"
V13_SCORES_DIR = EXPOSURE_DIR / "scores"
PANEL_META_PATH = ROOT / "data/tmp/v32_full_slates_20261211/eval_1012_v13cond/panel_meta.json"
DEFAULT_OUT_DIR = panel.RUNS / "panel1012_f0"
SEED = 20261213

SLICE_ORDER: tuple[str, ...] = (
    "strict_db_c2",
    "pure_c2_strict",
    "c1_48q",
    "timstof_np_250",
    "low_lit_low_fam_np_c2",
    "writer_unexposed_pub",
    "non_mh_and_heavy550",
    "e180_clean",
    "c2_no_c3_queries",
)


def _resolve_bundle_paths(bundle: Path, config_path: Path | None = None) -> tuple[Path, Path]:
    b = Path(bundle)
    if config_path is not None:
        cfg_p = Path(config_path)
        bundle_root = b.parent if (b.name == "artifacts" and not (b / "artifacts").is_dir()) else b
        return bundle_root, cfg_p
    direct_art = b / "artifacts" / PIPELINE_CONFIG_NAME
    if direct_art.is_file():
        return b, direct_art
    in_place = b / PIPELINE_CONFIG_NAME
    if b.name == "artifacts" and in_place.is_file():
        return b.parent, in_place
    return b, direct_art


def _read_train_rows(train_path: Path, spec_ids: np.ndarray) -> pl.DataFrame:
    want = np.unique(np.asarray(spec_ids, dtype=np.int64))
    if len(want) == 0:
        return pl.DataFrame(schema={"spec_id": pl.UInt32})
    raw = pq.ParquetFile(train_path)
    cols = [*panel.QUERY_COLUMNS, "inchikey14"]
    got: list[pl.DataFrame] = []
    base = 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        sel = want[(want >= base) & (want < base + n)]
        if len(sel):
            part = pl.from_arrow(raw.read_row_group(g, columns=cols))[sel - base]
            got.append(part.with_columns(spec_id=pl.Series(sel.astype(np.uint32))))
        base += n
    if not got:
        return pl.DataFrame(schema={"spec_id": pl.UInt32})
    return pl.concat(got)


def _load_key_aliases_for_mols(
    bags: pl.DataFrame,
    struct_path: Path | None = None,
) -> dict[str, set[str]]:
    sp = (ROOT / "data/corpus/structures.parquet") if struct_path is None else Path(struct_path)
    out: dict[str, set[str]] = {}
    for row in bags.select("key").iter_rows(named=True):
        k = str(row["key"])
        out.setdefault(k, {k})
    if not sp.is_file():
        return out
    struct = pl.read_parquet(sp, columns=["mol_id", "key", "train_ik14s"])
    mids = bags["mol_id"].cast(struct.schema["mol_id"], strict=False).drop_nulls().unique().to_list()
    keys_seed = sorted(out.keys())
    seed_rows = struct.filter(
        pl.col("mol_id").is_in(mids) | pl.col("key").is_in(keys_seed)
    )
    if seed_rows.is_empty():
        return out
    all_seed_keys: set[str] = set(keys_seed)
    for k, iks in zip(seed_rows["key"].to_list(), seed_rows["train_ik14s"].to_list(), strict=True):
        if k:
            all_seed_keys.add(str(k))
        if iks:
            all_seed_keys.update(str(x) for x in iks if x)
    partners = struct.filter(
        pl.col("key").is_in(sorted(all_seed_keys))
        | pl.col("train_ik14s").list.eval(pl.element().is_in(sorted(all_seed_keys))).list.any()
    )
    key_to_group: dict[str, set[str]] = {}
    for k, iks in zip(partners["key"].to_list(), partners["train_ik14s"].to_list(), strict=True):
        grp: set[str] = set()
        if k:
            grp.add(str(k))
        if iks:
            grp.update(str(x) for x in iks if x)
        merged = set(grp)
        for g_k in grp:
            if g_k in key_to_group:
                merged |= key_to_group[g_k]
        for g_k in merged:
            key_to_group[g_k] = merged
    for k in list(out.keys()):
        if k in key_to_group:
            out[k] = set(key_to_group[k])
    return out


def _all_train_rows_for_keys(train_path: Path, keys: set[str]) -> pl.DataFrame:
    if not keys:
        return pl.DataFrame(schema={"spec_id": pl.UInt32, "inchikey14": pl.String, "instrument_type": pl.String})
    return (
        pl.scan_parquet(train_path)
        .select("inchikey14", "instrument_type")
        .with_row_index("spec_id")
        .filter(pl.col("inchikey14").is_in(sorted(keys)))
        .collect()
    )


def load_panel1012_queries(
    fold: int = 0,
    *,
    evalsets_path: Path = EVALSETS_PATH,
    panel_meta_path: Path = PANEL_META_PATH,
    train_path: Path = panel.TRAIN,
    struct_path: Path | None = None,
    strict_db_only: bool = True,
    limit: int | None = None,
) -> tuple[list[tuple[str, pl.DataFrame, ReferenceMask]], pl.DataFrame, dict[str, set[str]]]:
    ev = pl.read_parquet(evalsets_path)
    meta = json.loads(Path(panel_meta_path).read_text(encoding="utf-8"))
    base_slice = "strict_db_c2" if strict_db_only else "c2_no_c3_queries"
    base_uids = set(meta["slices_uids"][base_slice])
    c1_uids = set(meta["slices_uids"]["c1_48q"])

    sub = (
        ev.filter(
            (pl.col("evalset") == "panel_1012")
            & (pl.col("fold") == int(fold))
            & pl.col("qid").is_in(sorted(base_uids))
        )
        .sort("qid")
        .with_row_index("bag")
        .with_columns(
            pl.col("qid").cast(pl.String).alias("molecule_id"),
            pl.col("qid").is_in(sorted(c1_uids)).alias("is_c1"),
            pl.col("family").cast(pl.String).fill_null(pl.col("qid").cast(pl.String)).alias("cluster"),
        )
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError(f"limit must be >= 1, got {limit}")
        sub = sub.head(int(limit))
    if sub.is_empty():
        raise ValueError(f"no panel_1012 {base_slice} queries found for fold={fold}")

    want_qids = set(sub["qid"].to_list())
    slices_map: dict[str, set[str]] = {
        k: (set(v) & want_qids) for k, v in meta["slices_uids"].items() if (set(v) & want_qids)
    }
    slices_map["pure_c2_strict"] = (set(meta["slices_uids"]["strict_db_c2"]) & want_qids) - (c1_uids & want_qids)

    row_map = (
        sub.select("molecule_id", "spec_ids")
        .explode("spec_ids", keep_nulls=False, empty_as_null=False)
        .rename({"spec_ids": "spec_id"})
        .with_columns(pl.col("spec_id").cast(pl.UInt32))
    )
    spec_df = _read_train_rows(train_path, row_map["spec_id"].to_numpy())
    q_all = (
        row_map.join(spec_df, on="spec_id", how="inner")
        .with_columns(pl.col("spec_id").cast(pl.String).alias("spectrum_id"))
        .select("molecule_id", "spectrum_id", *panel.QUERY_COLUMNS, "spec_id")
        .sort("molecule_id", "spec_id")
    )
    if q_all["molecule_id"].n_unique() != sub.height:
        raise ValueError(
            f"missing query spectra from {train_path}: got {q_all['molecule_id'].n_unique()}/{sub.height}"
        )

    batches: list[tuple[str, pl.DataFrame, ReferenceMask]] = []
    c1_bags = sub.filter(pl.col("is_c1"))
    if not c1_bags.is_empty():
        c1_mids = set(c1_bags["molecule_id"].to_list())
        df_c1 = q_all.filter(pl.col("molecule_id").is_in(sorted(c1_mids)))
        c1_alias_map = _load_key_aliases_for_mols(c1_bags, struct_path=struct_path)
        c1_keys = {k_a for ks_a in c1_alias_map.values() for k_a in ks_a}
        tr_c1 = _all_train_rows_for_keys(train_path, c1_keys)
        rem_c1_set: set[int] = set(int(x) for x in df_c1["spec_id"].to_list())
        q_dom_by_key: dict[str, set[str]] = {}
        mid_to_key = dict(zip(c1_bags["molecule_id"].to_list(), c1_bags["key"].to_list(), strict=True))
        for row in c1_bags.select("key", "instrument").iter_rows(named=True):
            dom_q = instrument_domain(row["instrument"])
            for k_r in c1_alias_map.get(str(row["key"]), {str(row["key"])}):
                q_dom_by_key.setdefault(k_r, set()).add(dom_q)
        for mid_s, inst_s in df_c1.select("molecule_id", "instrument_type").iter_rows():
            k_m = str(mid_to_key.get(str(mid_s), ""))
            dom_s = instrument_domain(inst_s)
            for k_r in c1_alias_map.get(k_m, {k_m}):
                q_dom_by_key.setdefault(k_r, set()).add(dom_s)
        for sid, ik, inst in tr_c1.iter_rows():
            doms = q_dom_by_key.get(str(ik))
            dom_r = instrument_domain(inst)
            if doms and (dom_r in doms or dom_r == "unknown"):
                rem_c1_set.add(int(sid))
        rem_c1 = np.array(sorted(rem_c1_set), dtype=np.int64)
        batches.append(("c1_48q", df_c1.drop("spec_id"), ReferenceMask(removed_rows=rem_c1)))

    c2_bags = sub.filter(~pl.col("is_c1"))
    if not c2_bags.is_empty():
        c2_mids = set(c2_bags["molecule_id"].to_list())
        df_c2 = q_all.filter(pl.col("molecule_id").is_in(sorted(c2_mids)))
        c2_keys = perturb.removed_keys_for_bags(
            c2_bags.select("mol_id", "key"),
            arm="all",
            struct_path=struct_path,
        )
        tr_c2 = _all_train_rows_for_keys(train_path, c2_keys)
        rem_c2_set = set(int(x) for x in df_c2["spec_id"].to_list())
        rem_c2_set.update(int(x) for x in tr_c2["spec_id"].to_list())
        rem_c2 = np.array(sorted(rem_c2_set), dtype=np.int64)
        batches.append(
            ("c2_pool", df_c2.drop("spec_id"), ReferenceMask(removed_rows=rem_c2, removed_keys=c2_keys or None))
        )

    return batches, sub, slices_map


def _cluster_boot_diff(
    rr_s2: np.ndarray,
    rr_ref: np.ndarray,
    clusters: np.ndarray,
    *,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    if len(rr_s2) == 0:
        return {"n": 0, "clusters": 0, "s2": float("nan"), "ref": float("nan"), "delta": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = np.ones(len(rr_s2), dtype=np.float64)
    st_s2 = lb_calibrate._cluster_boot(rr_s2, w, clusters, draws=draws, seed=seed)
    st_ref = lb_calibrate._cluster_boot(rr_ref, w, clusters, draws=draws, seed=seed + 1)
    st_d = lb_calibrate._cluster_boot(rr_s2 - rr_ref, w, clusters, draws=draws, seed=seed + 2)
    return {
        "n": int(st_s2["bags"]),
        "clusters": int(st_s2["clusters"]),
        "s2": float(st_s2["rr"]),
        "ref": float(st_ref["rr"]),
        "delta": float(st_d["rr"]),
        "se": float(st_d["se"]),
        "lo": float(st_d["lo"]),
        "hi": float(st_d["hi"]),
    }


def judge_panel1012(
    issued: pl.DataFrame,
    bags_df: pl.DataFrame,
    slices_map: dict[str, set[str]],
    *,
    scores_dir: Path = V13_SCORES_DIR,
    draws: int = 1000,
    seed: int = SEED,
) -> dict:
    rr_df, flags = bench_f0._judge_against_bags(issued, bags_df)
    j = bags_df.join(rr_df, on="bag", how="inner")

    s_ship = pl.read_parquet(scores_dir / "panel_1012__v13_shipped_raw_mass_emulated.parquet").select(
        pl.col("qid").cast(pl.String),
        pl.col("score").cast(pl.Float64).alias("v13_ship"),
        pl.col("writer_exposure").cast(pl.String),
    )
    s_nowr = pl.read_parquet(scores_dir / "panel_1012__v13_nowrites_raw_mass_emulated.parquet").select(
        pl.col("qid").cast(pl.String),
        pl.col("score").cast(pl.Float64).alias("v13_nowr"),
    )
    s_v32 = pl.read_parquet(scores_dir / "panel_1012__v32.parquet").select(
        pl.col("qid").cast(pl.String),
        pl.col("score").cast(pl.Float64).alias("v32"),
    )
    j = (
        j.join(s_ship, on="qid", how="left")
        .join(s_nowr, on="qid", how="left")
        .join(s_v32, on="qid", how="left")
    )

    def _summarize_sub(sub_df: pl.DataFrame, s_off: int) -> dict:
        if sub_df.is_empty():
            return {"n": 0, "clusters": 0, "rr": float("nan"), "top1": float("nan"), "hit25": float("nan")}
        rr = sub_df["rr"].to_numpy().astype(np.float64)
        out = {
            "n": int(sub_df.height),
            "clusters": int(sub_df["cluster"].n_unique()),
            "rr": float(rr.mean()),
            "top1": float(sub_df["top1"].mean()),
            "top5": float(sub_df["top5"].mean()),
            "hit25": float(sub_df["hit25"].mean()),
        }
        for col_name in ("v13_nowr", "v13_ship", "v32"):
            valid = sub_df.filter(pl.col(col_name).is_not_null())
            if not valid.is_empty():
                out[f"vs_{col_name}"] = _cluster_boot_diff(
                    valid["rr"].to_numpy().astype(np.float64),
                    valid[col_name].to_numpy().astype(np.float64),
                    valid["cluster"].to_numpy(),
                    draws=draws,
                    seed=seed + s_off,
                )
        return out

    slices_out: dict[str, dict] = {}
    for idx, sname in enumerate(SLICE_ORDER):
        qset = slices_map.get(sname)
        if not qset:
            continue
        slices_out[sname] = _summarize_sub(j.filter(pl.col("qid").is_in(sorted(qset))), 100 + idx * 10)

    by_cls_inst: dict[str, dict] = {}
    for idx, ((cls_v, inst_v), g) in enumerate(j.group_by(["cls", "instrument"], maintain_order=True)):
        by_cls_inst[f"{cls_v}|{inst_v}"] = _summarize_sub(g, 400 + idx * 10)

    by_exp: dict[str, dict] = {}
    for idx, ((exp_v,), g) in enumerate(j.group_by(["writer_exposure"], maintain_order=True)):
        by_exp[str(exp_v)] = _summarize_sub(g, 700 + idx * 10)

    return {
        "n_bags": int(j.height),
        "n_clusters": int(j["cluster"].n_unique()),
        "flags": flags,
        "overall": _summarize_sub(j, 0),
        "slices": slices_out,
        "by_cls_inst": by_cls_inst,
        "by_writer_exposure": by_exp,
    }


def format_panel1012_table(summary: dict) -> str:
    lines = [
        "slice                  |   n  cl |    S2  top1   h25 | v13_nw   d_nw [lo, hi]       | v13_sh   d_sh |   v32  d_v32",
        "-" * 116,
    ]
    for sname in SLICE_ORDER:
        row = summary["slices"].get(sname)
        if not row:
            continue
        nw = row.get("vs_v13_nowr", {})
        sh = row.get("vs_v13_ship", {})
        v32 = row.get("vs_v32", {})
        lines.append(
            f"{sname:<22} | {row['n']:3d} {row['clusters']:3d} | "
            f"{row['rr']:.4f} {row['top1']:.3f} {row['hit25']:.3f} | "
            f"{nw.get('ref', float('nan')):.4f} {nw.get('delta', float('nan')):+.4f} "
            f"[{nw.get('lo', float('nan')):+.3f},{nw.get('hi', float('nan')):+.3f}] | "
            f"{sh.get('ref', float('nan')):.4f} {sh.get('delta', float('nan')):+.4f} | "
            f"{v32.get('ref', float('nan')):.4f} {v32.get('delta', float('nan')):+.4f}"
        )
    if summary.get("flags"):
        lines.append("flags: " + ",".join(summary["flags"]))
    return "\n".join(lines)


def _predictions_to_issued(
    ranked_keys: dict[str, list[str]],
    ranked_smiles: dict[str, list[str]],
) -> pl.DataFrame:
    rows: list[tuple[str, int, str, str]] = []
    for mid in sorted(ranked_keys.keys()):
        ks = ranked_keys[mid]
        smis = ranked_smiles.get(mid, [])
        for r_i, k in enumerate(ks[:MAX_RANK]):
            smi = smis[r_i] if r_i < len(smis) else ""
            rows.append((str(mid), int(r_i), str(k), str(smi)))
    return pl.DataFrame(
        rows,
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
        orient="row",
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--zero-prior", action="store_true")
    ap.add_argument("--keep-c3", action="store_true")
    ap.add_argument("--include-v13-masked-c3", action="store_true")
    ap.add_argument("--force-fp16", action="store_true")
    ap.add_argument("--allow-fold-mismatch", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    if args.force_fp16:
        os.environ["CASMI_FORCE_FP16"] = "1"

    bundle_root, cfg_path = _resolve_bundle_paths(args.bundle, args.config)
    cfg = PipelineConfig.load(cfg_path)
    if args.zero_prior:
        cfg = replace(cfg, alpha_prior=0.0, prior_margin_scale=0.0, s2v6_zero_prior=True)
    if not args.keep_c3:
        cfg = replace(cfg, use_c3=False)

    fold_audit_flags = bench_f0.enforce_bundle_fold(
        bundle_root, int(args.fold), cfg, allow_mismatch=args.allow_fold_mismatch
    )
    batches, bags_df, slices_map = load_panel1012_queries(
        fold=args.fold,
        strict_db_only=not args.include_v13_masked_c3,
        limit=args.limit,
    )
    assets = InferenceAssets.load(bundle_root, args.static_root, cfg, device_name=args.device, strict=True)

    merged_keys: dict[str, list[str]] = {}
    merged_smiles: dict[str, list[str]] = {}
    reports: dict[str, dict] = {}
    t0 = time.perf_counter()
    for b_name, df_b, mask_b in batches:
        res = predict_dataframe(df_b, assets, cfg, mask=mask_b, strict=True)
        merged_keys.update(res.ranked_keys)
        merged_smiles.update(res.ranked_smiles)
        reports[b_name] = res.report
    elapsed_s = round(time.perf_counter() - t0, 2)

    issued = _predictions_to_issued(merged_keys, merged_smiles)
    summary = judge_panel1012(issued, bags_df, slices_map, draws=args.draws)
    if fold_audit_flags:
        summary["flags"] = list(summary.get("flags", [])) + list(fold_audit_flags)
    summary["tag"] = args.tag
    summary["fold"] = int(args.fold)
    summary["zero_prior"] = bool(args.zero_prior)
    summary["keep_c3"] = bool(args.keep_c3)
    summary["strict_db_only"] = bool(not args.include_v13_masked_c3)
    summary["force_fp16"] = bool(args.force_fp16)
    summary["limit"] = int(args.limit) if args.limit is not None else None
    summary["elapsed_s"] = elapsed_s
    summary["reports"] = reports

    out_dir = Path(args.out_dir) / ("_smoke" if args.limit is not None else ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_zp" if args.zero_prior else ""
    fp_suffix = "_fp16" if args.force_fp16 else ""
    stem = f"{args.tag}__f{args.fold}{suffix}{fp_suffix}"
    issued.write_parquet(out_dir / f"{stem}.parquet")
    clean_summary = perturb.json_sanitize(summary)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(clean_summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(format_panel1012_table(summary))


if __name__ == "__main__":
    main()
