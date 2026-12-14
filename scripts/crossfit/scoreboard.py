from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.pipeline.crossfit import bench_f0, catalogue, lb_calibrate, panel, perturb, roster

HELD = panel.RUNS / "heldout"
C3_SUBSETS = ("c3b_tan85", "c3b_tan65", "c3a_tan85", "c3a_fold_disjoint")
TIMS_GAP_DROP_THRESHOLD = -0.06


def _sort_desc(val: float | None) -> float:
    if val is None:
        return -1e9
    f = float(val)
    return f if np.isfinite(f) else -1e9


def _resolve_path(raw: str) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    if p.exists():
        return str(p.resolve())
    return str(panel.RUNS / p)


def _default_registry() -> dict[str, dict]:
    reg: dict[str, dict] = {}
    cand = {
        "v3_spectral": ("bag_v3_f0", "inverse_bag_v3_f0/spectral"),
        "v3_full": ("bag_v3_f0", "inverse_bag_v3_f0/full"),
        "v3_gated": ("bag_v3_f0_gated", "c1_gate/inverse_bag_v3_f0_gated"),
        "v4_spectral": ("bag_v4_f0", "inverse_bag_v4_f0/spectral"),
        "v4_full": ("bag_v4_f0", "inverse_bag_v4_f0/full"),
        "v4_1_spectral": ("bag_v4_1_f0", "inverse_bag_v4_1_f0/spectral"),
        "v4_1_full": ("bag_v4_1_f0", "inverse_bag_v4_1_f0/full"),
        "v5_spectral": ("bag_v5_f0", "inverse_bag_v5_f0/spectral"),
        "v5_full": ("bag_v5_f0", "inverse_bag_v5_f0/full"),
        "v5_1_spectral": ("bag_v5_1_f0", "inverse_bag_v5_1_f0/spectral"),
        "v5_1_full": ("bag_v5_1_f0", "inverse_bag_v5_1_f0/full"),
        "anchor4_v3_iso_gated": ("anchor4_v3_iso_gated_s2_f0", "anchor4_v3_isophys/v3_spec+iso4+prior+c1gate"),
    }
    for name, (fam, prefix) in cand.items():
        p_cls = panel.RUNS / f"{prefix}__class.parquet"
        p_all = panel.RUNS / f"{prefix}__all.parquet"
        if p_cls.is_file() and p_all.is_file():
            reg[name] = {
                "family": fam,
                "fold": 0,
                "learned": True,
                "score": None,
                "panel_issued": {"class": str(p_cls), "all": str(p_all)},
            }
    return reg


def _discover_bench_files(
    c2_args: list[list[str]],
    ext_args: list[list[str]],
    c3_args: list[list[str]],
    *,
    auto_discover: bool = True,
) -> tuple[dict[str, Path], dict[str, Path], list[tuple[str, str, Path]]]:
    c2_map: dict[str, Path] = {}
    ext_map: dict[str, Path] = {}
    c3_list: list[tuple[str, str, Path]] = []
    seen_c3: set[tuple[str, str]] = set()
    if auto_discover:
        c2_dir = bench_f0.C2_BENCH_DIR / "issued"
        if c2_dir.is_dir():
            for p in sorted(c2_dir.glob("*.parquet")):
                c2_map[p.stem] = p
        ext_dir = bench_f0.EXT_BENCH_DIR / "issued"
        if ext_dir.is_dir():
            for p in sorted(ext_dir.glob("*.parquet")):
                ext_map[p.stem] = p
        c3_dir = bench_f0.C3_BENCH_DIR / "issued"
        if c3_dir.is_dir():
            for p in sorted(c3_dir.glob("*.parquet")):
                for sub in C3_SUBSETS:
                    suffix = f"__{sub}"
                    if p.stem.endswith(suffix):
                        sys_name = p.stem[: -len(suffix)]
                        seen_c3.add((sys_name, sub))
                        c3_list.append((sys_name, sub, p))
                        break
    for name, raw_p in c2_args:
        p = Path(_resolve_path(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"--c2-bench {name}: file not found: {p}")
        c2_map[name] = p
    for name, raw_p in ext_args:
        p = Path(_resolve_path(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"--ext-bench {name}: file not found: {p}")
        ext_map[name] = p
    for name, sub, raw_p in c3_args:
        if sub not in C3_SUBSETS:
            raise ValueError(f"--c3-bench {name}: unknown subset {sub!r}; expected one of {C3_SUBSETS}")
        p = Path(_resolve_path(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"--c3-bench {name} {sub}: file not found: {p}")
        if (name, sub) in seen_c3:
            c3_list = [x for x in c3_list if (x[0], x[1]) != (name, sub)]
        seen_c3.add((name, sub))
        c3_list.append((name, sub, p))
    return c2_map, ext_map, c3_list


def audit_issued_files(
    entry: dict,
    wanted_mols: set[str],
    *,
    c3_bags: pl.DataFrame | None = None,
    spec_ext_keys: set[str] | None = None,
) -> list[str]:
    extra = entry.get("panel_issued")
    if not extra or "class" not in extra or "all" not in extra:
        return []
    flags: list[str] = []
    dfs: dict[str, pl.DataFrame] = {}
    for arm in ("class", "all"):
        p = Path(extra[arm])
        if not p.is_absolute():
            p = panel.RUNS / p
        if not p.is_file():
            continue
        schema_cols = set(pq.read_schema(p).names)
        read_cols = ["molecule_id", "rank", "key"] + (["smiles"] if "smiles" in schema_cols else [])
        df = pl.read_parquet(p, columns=read_cols)
        dfs[arm] = df
        n_total = df.height
        n_uniq = df.unique(["molecule_id", "key"]).height
        if n_uniq < n_total:
            flags.append(f"{arm}:dup_keys={n_total - n_uniq}")
        top_df = bench_f0._top_ranked(df)
        if "smiles" in df.columns:
            n_km = bench_f0.count_key_smiles_mismatches(top_df)
            if n_km > 0:
                flags.append(f"{arm}:KEY_SMILES_MISMATCH={n_km}")
        if c3_bags is not None and not c3_bags.is_empty():
            spec_audit = bench_f0.detect_spectral_ext_c3_leak(
                top_df, c3_bags, spec_ext_keys=spec_ext_keys
            )
            if spec_audit["leaked"]:
                flags.append(
                    f"{arm}:C3_SPEC_EXT_LEAK={spec_audit['spec_hits']}/{spec_audit['n_spec']}(p={spec_audit['pvalue']:.1e})"
                )
        seen = set(df["molecule_id"].unique().to_list())
        cov = len(seen & wanted_mols) / max(len(wanted_mols), 1)
        if cov < 0.95:
            flags.append(f"{arm}:cov={cov:.2f}")
    if "class" in dfs and "all" in dfs and dfs["class"].height == dfs["all"].height:
        c0 = dfs["class"].filter(pl.col("rank") == 0).sort("molecule_id")
        a0 = dfs["all"].filter(pl.col("rank") == 0).sort("molecule_id")
        if c0.height == a0.height and c0["key"].to_list() == a0["key"].to_list():
            flags.append("class_eq_all")
    return flags


def _strip_rr_df(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "rr_df"}


def evaluate_supplementary_benches(
    c2_map: dict[str, Path],
    ext_map: dict[str, Path],
    c3_list: list[tuple[str, str, Path]],
    *,
    panel_ref_by_name: dict[str, float] | None = None,
    c2_bench_dir: Path | None = None,
    ext_bench_dir: Path | None = None,
    c3_bench_dir: Path | None = None,
    draws: int = 1000,
    seed: int = 20261213,
) -> dict[str, list[dict]]:
    c2_rows: list[dict] = []
    c2_rr_by_name: dict[str, float] = {}
    for name, p in c2_map.items():
        if not p.is_file():
            raise FileNotFoundError(f"c2_np_bench_f0 file not found for {name}: {p}")
        res = bench_f0.judge_c2_np_bench(p, bench_dir=c2_bench_dir, draws=draws, seed=seed)
        c2_rr_by_name[name] = float(res["overall"]["rr"])
        c2_rows.append({"name": name, **_strip_rr_df(res)})
    c2_rows.sort(key=lambda r: _sort_desc(r["overall"]["rr"]), reverse=True)

    ext_rows: list[dict] = []
    for name, p in ext_map.items():
        if not p.is_file():
            raise FileNotFoundError(f"ext_bench_f0 file not found for {name}: {p}")
        res = bench_f0.judge_ext_bench(p, bench_dir=ext_bench_dir, draws=draws, seed=seed)
        ext_rr = float(res["overall"]["rr"])
        ref_rr = c2_rr_by_name.get(name)
        ref_source: str | None = "c2_np_bench_f0" if ref_rr is not None else None
        if ref_rr is None and panel_ref_by_name is not None and name in panel_ref_by_name:
            ref_rr = panel_ref_by_name[name]
            ref_source = "panel_n_npc"
        flags = list(res["flags"])
        if ref_rr is not None and np.isfinite(ref_rr) and ref_rr >= 0.30 and (ext_rr < 0.15 or ext_rr < 0.5 * ref_rr):
            flags.append("EXT_PRIOR_COLLAPSE")
        elif np.isfinite(ext_rr) and ext_rr < 0.15:
            flags.append("EXT_LOW_RR")
        ext_rows.append(
            {"name": name, **{**_strip_rr_df(res), "flags": flags, "ref_rr": ref_rr, "ref_source": ref_source}}
        )
    ext_rows.sort(key=lambda r: _sort_desc(r["overall"]["rr"]), reverse=True)

    c3_rows: list[dict] = []
    spec_ext_keys = catalogue.spectral_lib_ext_keys() if any(sub.startswith("c3a_") for _, sub, _ in c3_list) else set()
    for name, sub, p in c3_list:
        if not p.is_file():
            raise FileNotFoundError(f"c3_bench_f0 file not found for {name} ({sub}): {p}")
        res = bench_f0.judge_c3_bench(
            p, sub, bench_dir=c3_bench_dir, spec_ext_keys=spec_ext_keys, draws=draws, seed=seed
        )
        c3_rows.append({"name": name, "subset": sub, **_strip_rr_df(res)})
    c3_rows.sort(key=lambda r: (r["subset"], -_sort_desc(r["overall"]["rr"])))

    return {"c2_np_bench_f0": c2_rows, "ext_bench_f0": ext_rows, "c3_bench_f0": c3_rows}


def build_scoreboard(
    entries: dict[str, dict],
    *,
    fold: int = 0,
    baseline: str = "anchor4_v3_iso_gated",
    draws: int = 1000,
    mass_ok_only: bool = True,
    seed: int = 20261213,
    include_slices: bool = False,
) -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    table = roster.load()
    panel_bags_all = panel.bags(table)
    annotated = lb_calibrate.annotate_panel(panel_bags=panel_bags_all, table=table, mass_ok_only=mass_ok_only)
    rr_dir = HELD / "rr/all"
    fk_annotated = annotated.filter(pl.col("fold") == fold)
    fk_mols = set(fk_annotated["molecule_id"].to_list())
    fk_absent_c1_bags = set(
        fk_annotated.filter((pl.col("class") == 1) & pl.col("absent"))["bag"].to_list()
    )
    fk_primary_present = fk_annotated.filter(
        (~pl.col("absent")) & (pl.col("population").is_null() | (pl.col("population") != panel.PAIRED_OTHER))
    )
    fk_c3_bags = fk_annotated.filter((pl.col("class") == 3) & pl.col("population").is_null())
    spec_ext_keys = catalogue.spectral_lib_ext_keys()
    q_meta = bench_f0.panel_query_meta() if include_slices else None

    summaries_fk: dict[str, dict] = {}
    loaded_rr: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    hygiene: dict[str, list[str]] = {}
    for name, entry in entries.items():
        rr_cls, rr_all = lb_calibrate.load_rr(rr_dir, name, entry, table, panel_bags_all)
        if rr_cls is None or rr_all is None:
            continue
        loaded_rr[name] = (rr_cls, rr_all)
        if entry.get("fold") == fold:
            hygiene[name] = audit_issued_files(
                entry,
                fk_mols,
                c3_bags=fk_c3_bags,
                spec_ext_keys=spec_ext_keys,
            )
        summaries_fk[name] = lb_calibrate.summarize_system(
            annotated,
            rr_cls,
            rr_all,
            mode="timstof_primary",
            fold=entry.get("fold"),
            draws=draws,
            seed=seed,
        )

    scores = {k: float(entries[k]["score"]) for k in loaded_rr if entries[k].get("score") is not None}
    families = {k: str(entries[k].get("family", k)) for k in loaded_rr}
    learned = {k: bool(entries[k].get("learned", entries[k].get("fold") is not None)) for k in loaded_rr}
    cons = lb_calibrate.default_probe_constraints()
    tight_cons = lb_calibrate.tight_probe_constraints()
    vecs = {k: summaries_fk[k]["vector"] for k in loaded_rr}
    ses = {k: summaries_fk[k]["se_vector"] for k in loaded_rr}
    cal_diag = {
        "timstof_primary": lb_calibrate.evaluate_calibration(vecs, scores, families, se_vectors=ses, constraints=cons),
        "discounted_tight": lb_calibrate.evaluate_discounted_calibration(
            vecs, scores, learned, families=families, constraints=tight_cons
        ),
    }

    base_gap = None
    if baseline in summaries_fk and entries[baseline].get("fold") in (None, fold):
        g_b = summaries_fk[baseline]["paired_np_tims_gap"]["gap"]
        if np.isfinite(g_b):
            base_gap = float(g_b)

    fk_names = [k for k in loaded_rr if entries[k].get("fold") == fold]
    rows_out: list[dict] = []
    slices_out: dict[str, dict] = {}
    for name in fk_names:
        rc, ra = loaded_rr[name]
        st_obj = summaries_fk[name]
        st = st_obj["strata"]
        rw = st_obj["raw"]
        tgap = st_obj["paired_np_tims_gap"]
        sp = lb_calibrate.score_sensitivity_priors(annotated, rc, ra, fold=fold)
        sp_st = sp["strata"]
        comp = None
        if baseline in loaded_rr and name != baseline and entries[baseline].get("fold") in (None, fold):
            r_ac, r_aa = loaded_rr[baseline]
            comp = lb_calibrate.compare_sensitivity_priors(
                annotated,
                r_ac,
                r_aa,
                rc,
                ra,
                fold=fold,
                draws=draws,
                seed=seed,
            )
        flags = list(hygiene.get(name, []))
        c3_np_rr = float(st["c3_np"]["rr"])
        c3_ot_rr = float(st["c3_other"]["rr"])
        if fk_absent_c1_bags:
            leak_all = float(ra.filter(pl.col("bag").is_in(list(fk_absent_c1_bags)))["rr"].max() or 0.0)
            if leak_all > 0.0:
                flags.append("ALL_ARM_ABSENT_LEAK" if (c3_np_rr == 0.0 and c3_ot_rr == 0.0) else "ALL_ARM_ABSENT_HIT(c3)")
        if comp is not None and (c3_np_rr > 0.0 or c3_ot_rr > 0.0) and comp["min_delta"] < -0.005:
            flags.append("C3_TAXES_C12")
        if comp is not None and comp.get("fame_driven"):
            flags.append("FAME_DRIVEN")
        if tgap.get("tims_synth_bias"):
            flags.append("TIMS_SYNTH_BIAS")
        if (
            base_gap is not None
            and name != baseline
            and np.isfinite(tgap["gap"])
            and (float(tgap["gap"]) - base_gap) < TIMS_GAP_DROP_THRESHOLD
        ):
            flags.append("TIMS_GAP_DROP")
        c1_np_rr = float(st["c1_np"]["rr"])
        c1_ab_rr = float(rw["c1_other_absent"]["rr"])
        same_rr = rc.sort("bag")["rr"].equals(ra.sort("bag")["rr"])
        if (
            "class_eq_all" not in flags
            and not same_rr
            and np.isfinite(c1_np_rr)
            and c1_np_rr >= 0.50
            and np.isfinite(c1_ab_rr)
            and c1_ab_rr < 0.25
        ):
            flags.append("C1_AB_COLLAPSE")
        bal_c12 = float(sp["scores"]["balanced"])
        c3_sens = {k: round(v, 4) for k, v in lb_calibrate.c3_sensitivity_scores(bal_c12, c3_np_rr).items()}
        if all(s in st and np.isfinite(st[s]["rr"]) for s in lb_calibrate.PROBE_ALIGNED_WEIGHTS):
            probe_aligned = float(sum(w * float(st[s]["rr"]) for s, w in lb_calibrate.PROBE_ALIGNED_WEIGHTS.items()))
        else:
            probe_aligned = float("nan")
        if include_slices and q_meta is not None and not q_meta.is_empty():
            fk_present = fk_primary_present.join(ra.select("bag", "rr"), on="bag", how="inner")
            slices_out[name] = bench_f0.slice_diagnostics(fk_present, q_meta, draws=0)
        rows_out.append({
            "name": name,
            "lb_true": scores.get(name),
            "pareto": {
                "c1_np": round(float(st["c1_np"]["rr"]), 4),
                "c1_o_in": round(float(rw["c1_other_in_cat"]["rr"]), 4),
                "c1_o_ab": round(float(rw["c1_other_absent"]["rr"]), 4),
                "n_hi": round(float(sp_st["c2_np_highlit_pool"]["rr"]), 4),
                "n_md": round(float(sp_st["c2_np_modlit_pool"]["rr"]), 4),
                "n_lo": round(float(sp_st["c2_np_lowlit_pool"]["rr"]), 4),
                "n_npc": round(float(sp_st["c2_np_not_pc"]["rr"]), 4),
                "o_hi": round(float(sp_st["c2_other_highlit"]["rr"]), 4),
                "o_lo": round(float(sp_st["c2_other_lowlit"]["rr"]), 4),
                "c3_np": round(c3_np_rr, 4),
                "c3_ot": round(c3_ot_rr, 4),
            },
            "paired_np_tims_gap": {
                "pairs": int(tgap["pairs"]),
                "clusters": int(tgap["clusters"]),
                "rr_tims": round(float(tgap["rr_tims"]), 4) if np.isfinite(tgap["rr_tims"]) else None,
                "rr_other": round(float(tgap["rr_other"]), 4) if np.isfinite(tgap["rr_other"]) else None,
                "gap": round(float(tgap["gap"]), 4) if np.isfinite(tgap["gap"]) else None,
                "se": round(float(tgap["se"]), 4) if np.isfinite(tgap["se"]) else None,
                "lo": round(float(tgap["lo"]), 4) if np.isfinite(tgap["lo"]) else None,
                "hi": round(float(tgap["hi"]), 4) if np.isfinite(tgap["hi"]) else None,
                "tims_synth_bias": bool(tgap["tims_synth_bias"]),
            },
            "priors": {k: round(float(v), 4) for k, v in sp["scores"].items()},
            "probe_aligned": round(probe_aligned, 4) if np.isfinite(probe_aligned) else None,
            "c3_sensitivity": c3_sens,
            "fame_immune": round(float(sp["fame_immune"]), 4),
            "min_prior": round(float(sp["min_score"]), 4),
            "vs_baseline": comp,
            "flags": flags,
        })

    rows_out.sort(key=lambda r: (_sort_desc(r["min_prior"]), _sort_desc(r["priors"]["balanced"])), reverse=True)
    return rows_out, cal_diag, slices_out


def _discover_panel1012_runs(fold: int = 0, root_dir: Path | None = None) -> list[dict]:
    base = (panel.RUNS / "panel1012_f0") if root_dir is None else Path(root_dir)
    if not base.is_dir():
        return []
    out: list[dict] = []
    for p in sorted(base.glob("*.json")):
        if "_smoke" in p.stem:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or d.get("limit") is not None:
            continue
        raw_fold = d.get("fold", 0)
        if raw_fold is None or isinstance(raw_fold, bool):
            continue
        try:
            if int(raw_fold) != int(fold):
                continue
        except (TypeError, ValueError):
            continue
        sl = d.get("slices")
        sd = sl.get("strict_db_c2") if isinstance(sl, dict) else None
        if not isinstance(sd, dict):
            continue
        label = str(d.get("tag") or p.stem)
        if d.get("zero_prior"):
            label += "[zp]"
        if d.get("force_fp16"):
            label += "[fp16]"
        out.append({
            "name": label,
            "path": str(p),
            "n": int(sd.get("n") or 0),
            "strict_rr": float(sd["rr"]) if sd.get("rr") is not None else None,
            "top1": float(sd["top1"]) if sd.get("top1") is not None else None,
            "hit25": float(sd["hit25"]) if sd.get("hit25") is not None else None,
            "d_v13nw": float(sd["vs_v13_nowr"]["delta"]) if isinstance(sd.get("vs_v13_nowr"), dict) and sd["vs_v13_nowr"].get("delta") is not None else None,
            "d_v13sh": float(sd["vs_v13_ship"]["delta"]) if isinstance(sd.get("vs_v13_ship"), dict) and sd["vs_v13_ship"].get("delta") is not None else None,
            "d_v32": float(sd["vs_v32"]["delta"]) if isinstance(sd.get("vs_v32"), dict) and sd["vs_v32"].get("delta") is not None else None,
            "pure_c2": float(sl["pure_c2_strict"]["rr"]) if isinstance(sl.get("pure_c2_strict"), dict) and sl["pure_c2_strict"].get("rr") is not None else None,
            "e180": float(sl["e180_clean"]["rr"]) if isinstance(sl.get("e180_clean"), dict) and sl["e180_clean"].get("rr") is not None else None,
            "w_unexp": float(sl["writer_unexposed_pub"]["rr"]) if isinstance(sl.get("writer_unexposed_pub"), dict) and sl["writer_unexposed_pub"].get("rr") is not None else None,
            "tims250": float(sl["timstof_np_250"]["rr"]) if isinstance(sl.get("timstof_np_250"), dict) and sl["timstof_np_250"].get("rr") is not None else None,
            "c1_48q": float(sl["c1_48q"]["rr"]) if isinstance(sl.get("c1_48q"), dict) and sl["c1_48q"].get("rr") is not None else None,
            "flags": list(d.get("flags") or []),
        })
    out.sort(key=lambda r: _sort_desc(r["strict_rr"]), reverse=True)
    return out


def _print_panel1012(rows: list[dict], fold: int) -> None:
    if not rows:
        return
    print(f"\nApples-to-apples panel_1012 Fold-{fold} vs v13 (0.529 LB) / v32 (strict_db_c2):")
    hdr = (
        f"{'system':30s} | {'n':>3s} {'strC2':>6s} {'top1':>5s} {'h25':>5s} | "
        f"{'d_v13nw':>7s} {'d_v13sh':>7s} {'d_v32':>7s} | "
        f"{'e180':>6s} {'wUnexp':>6s} {'tim250':>6s} {'c1_48':>6s} | flags"
    )
    print(hdr)
    print("-" * len(hdr))
    def _f(val: float | None, w: int = 6, signed: bool = False) -> str:
        if val is None or not np.isfinite(val):
            return f"{'n/a':>{w}s}"
        return f"{val:+{w}.4f}" if signed else f"{val:{w}.4f}"
    for r in rows:
        fl = ",".join(r["flags"]) if r["flags"] else "-"
        t1_s = f"{r['top1']:5.3f}" if (r["top1"] is not None and np.isfinite(r["top1"])) else "  n/a"
        h25_s = f"{r['hit25']:5.3f}" if (r["hit25"] is not None and np.isfinite(r["hit25"])) else "  n/a"
        print(
            f"{r['name'][:30]:30s} | {r['n']:3d} {_f(r['strict_rr'])} {t1_s} {h25_s} | "
            f"{_f(r['d_v13nw'], 7, True)} {_f(r['d_v13sh'], 7, True)} {_f(r['d_v32'], 7, True)} | "
            f"{_f(r['e180'])} {_f(r['w_unexp'])} {_f(r['tims250'])} {_f(r['c1_48q'])} | {fl}"
        )


def _print_benches(benches: dict[str, list[dict]]) -> None:
    c2_rows = benches.get("c2_np_bench_f0", [])
    if c2_rows:
        print("\nSupplementary c2_np_bench_f0 (600 unique Fold-0 clusters, mass_ok):")
        hdr = f"{'system':24s} | {'RR':>6s} {'SE':>6s} {'top1':>5s} {'h25':>5s} | {'le10':>5s} {'11_100':>6s} {'101_1k':>6s} {'gt1k':>5s} | {'orbi':>5s} {'qtof':>5s} | flags"
        print(hdr)
        print("-" * len(hdr))
        for r in c2_rows:
            ov = r["overall"]
            bl = r["by_lit_bin"]
            bd = r["by_domain"]
            fl = ",".join(r["flags"]) if r["flags"] else "-"
            print(
                f"{r['name']:24s} | {ov['rr']:6.4f} {ov['se']:6.4f} {r['top1']:5.3f} {r['hit25']:5.3f} | "
                f"{bl['le10']['rr']:5.3f} {bl['11_100']['rr']:6.3f} {bl['101_1000']['rr']:6.3f} {bl['gt1000']['rr']:5.3f} | "
                f"{bd['orbitrap']['rr']:5.3f} {bd['qtof']['rr']:5.3f} | {fl}"
            )

    ext_rows = benches.get("ext_bench_f0", [])
    if ext_rows:
        print("\nSupplementary ext_bench_f0 (52 Fold-0 curated-extension bags / 35 clusters):")
        hdr = f"{'system':24s} | {'RR':>6s} {'SE':>6s} {'top1':>5s} {'h25':>5s} | {'refRR':>6s} | flags"
        print(hdr)
        print("-" * len(hdr))
        for r in ext_rows:
            ov = r["overall"]
            ref_s = f"{r['ref_rr']:6.4f}" if (r.get("ref_rr") is not None and np.isfinite(r["ref_rr"])) else "   n/a"
            fl = ",".join(r["flags"]) if r["flags"] else "-"
            print(f"{r['name']:24s} | {ov['rr']:6.4f} {ov['se']:6.4f} {r['top1']:5.3f} {r['hit25']:5.3f} | {ref_s} | {fl}")

    c3_rows = benches.get("c3_bench_f0", [])
    if c3_rows:
        print("\nSupplementary c3_bench_f0 (Fold-0 masked C3 benchmarks):")
        hdr = f"{'system':24s} {'subset':18s} | {'RR':>6s} {'SE':>6s} {'top1':>5s} {'top5':>5s} {'h25':>5s} | {'libH':>4s} {'dbH':>4s} | flags"
        print(hdr)
        print("-" * len(hdr))
        for r in c3_rows:
            ov = r["overall"]
            fl = ",".join(r["flags"]) if r["flags"] else "-"
            print(
                f"{r['name']:24s} {r['subset']:18s} | {ov['rr']:6.4f} {ov['se']:6.4f} {r['top1']:5.3f} {r['top5']:5.3f} {r['hit25']:5.3f} | "
                f"{r['lib_mask_hits']:4d} {r['db_mask_hits']:4d} | {fl}"
            )


def _print_slices(rows_out: list[dict], slices_out: dict[str, dict]) -> None:
    if not slices_out:
        return
    print("\nFold-0 panel_s2 primary present all-arm slice diagnostics (RR@25, excluding PAIRED_OTHER):")
    for group_name, keys in (
        ("adduct", ("[M+H]+", "[M-H]-", "other_add", "unknown")),
        ("polarity", ("single_pol", "multi_pol", "unknown")),
        ("mass_bin", ("<250", "250-350", "350-450", "450-600", ">600", "unknown")),
        ("e180_mass_band", ("245-460", "outside", "unknown")),
        ("ppm_bin", ("<2ppm", "2-5ppm", "5-10ppm", ">10ppm", "unknown")),
    ):
        present_keys = [
            k for k in keys if any(k in slices_out.get(r["name"], {}).get(group_name, {}) for r in rows_out)
        ]
        if not present_keys:
            continue
        col_labels: dict[str, str] = {}
        for k in present_keys:
            cnts = {
                slices_out[r["name"]][group_name][k]["bags"]
                for r in rows_out
                if r["name"] in slices_out and k in slices_out[r["name"]].get(group_name, {})
            }
            col_labels[k] = f"{k}({next(iter(cnts))})" if len(cnts) == 1 else k
        cols = " ".join(f"{col_labels[k]:>12s}" for k in present_keys)
        hdr = f"{'system':24s} | {cols}"
        print(f"  [{group_name}]")
        print("  " + hdr)
        print("  " + "-" * len(hdr))
        for r in rows_out:
            sd = slices_out.get(r["name"], {}).get(group_name, {})
            if not sd:
                continue
            vals = " ".join(f"{sd[k]['rr']:12.3f}" if k in sd else f"{'-':>12s}" for k in present_keys)
            print(f"  {r['name']:24s} | {vals}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=HELD / "public.json")
    parser.add_argument("--anchors", type=Path, default=HELD / "anchors_s2_f0.json")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--arm", nargs=3, action="append", metavar=("NAME", "CLASS_PQ", "ALL_PQ"), default=[])
    parser.add_argument("--c2-bench", nargs=2, action="append", metavar=("NAME", "PQ"), default=[])
    parser.add_argument("--ext-bench", nargs=2, action="append", metavar=("NAME", "PQ"), default=[])
    parser.add_argument("--c3-bench", nargs=3, action="append", metavar=("NAME", "SUBSET", "PQ"), default=[])
    parser.add_argument("--no-auto-benches", action="store_true")
    parser.add_argument("--slices", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--baseline", default="anchor4_v3_iso_gated")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--include-bad-mass", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    entries = json.loads(args.public.read_text())
    if args.anchors.is_file():
        entries.update(json.loads(args.anchors.read_text()))
    for k, v in _default_registry().items():
        entries.setdefault(k, v)
    for ep in args.extra:
        entries.update(json.loads(ep.read_text()))
    for name, cls_p, all_p in args.arm:
        entries[name] = {
            "family": name,
            "fold": args.fold,
            "learned": True,
            "score": None,
            "panel_issued": {"class": _resolve_path(cls_p), "all": _resolve_path(all_p)},
        }

    rows_out, cal_diag, slices_out = build_scoreboard(
        entries,
        fold=args.fold,
        baseline=args.baseline,
        draws=args.draws,
        mass_ok_only=not args.include_bad_mass,
        include_slices=args.slices,
    )

    hdr = (
        f"{'system':24s} | {'c1_np':>5s} {'c1_in':>5s} {'c1_ab':>5s} | "
        f"{'n_hi':>5s} {'n_md':>5s} {'n_lo':>5s} {'n_npc':>5s} {'o_hi':>5s} {'o_lo':>5s} | "
        f"{'c3_np':>5s} {'c3_ot':>5s} | {'npHvy':>5s} {'Bal':>5s} {'FmLo':>5s} {'FmImm':>5s} {'LbPrb':>5s} {'tsGap':>6s} | "
        f"{'minD [minLo] (dFmImm) vs ' + args.baseline}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        p = r["pareto"]
        pr = r["priors"]
        comp = r["vs_baseline"]
        tg = r["paired_np_tims_gap"]["gap"]
        tg_s = f"{tg:+6.3f}" if tg is not None else "   n/a"
        if comp is not None:
            tag = " PASS" if comp["passes_gate"] else ""
            fi_d = comp["fame_immune"]["delta"]
            d_str = f"{comp['min_delta']:+.4f} [{comp['min_ci95_lo']:+.4f}] ({fi_d:+.3f}){tag}"
        else:
            d_str = "(baseline)" if r["name"] == args.baseline else "-"
        if r["lb_true"] is not None:
            d_str += f" (*LB {r['lb_true']:.3f})"
        if r["flags"]:
            d_str += " [" + ",".join(r["flags"]) + "]"
        lp_s = f"{r['probe_aligned']:5.3f}" if r.get("probe_aligned") is not None else "  n/a"
        print(
            f"{r['name']:24s} | {p['c1_np']:5.3f} {p['c1_o_in']:5.3f} {p['c1_o_ab']:5.3f} | "
            f"{p['n_hi']:5.3f} {p['n_md']:5.3f} {p['n_lo']:5.3f} {p['n_npc']:5.3f} {p['o_hi']:5.3f} {p['o_lo']:5.3f} | "
            f"{p['c3_np']:5.3f} {p['c3_ot']:5.3f} | "
            f"{pr['np_heavy']:5.3f} {pr['balanced']:5.3f} {pr['fame_low']:5.3f} {r['fame_immune']:5.3f} {lp_s} {tg_s} | {d_str}"
        )

    c2_map, ext_map, c3_list = _discover_bench_files(
        args.c2_bench,
        args.ext_bench,
        args.c3_bench,
        auto_discover=not args.no_auto_benches,
    )
    panel_ref_by_name = {r["name"]: float(r["pareto"]["n_npc"]) for r in rows_out}
    benches = evaluate_supplementary_benches(
        c2_map,
        ext_map,
        c3_list,
        panel_ref_by_name=panel_ref_by_name,
        draws=args.draws,
    )

    if any(r["pareto"]["c3_np"] > 0.0 for r in rows_out) or benches["c3_bench_f0"]:
        print("\nExplicit C3 weight sensitivity (Bal_C12 vs panel c3_np):")
        chdr = f"{'system':24s} | {'Bal':>6s} {'c3_np':>6s} | {'wC3=0%':>6s} {'wC3=20%':>7s} {'wC3=30%':>7s}"
        print(chdr)
        print("-" * len(chdr))
        for r in rows_out:
            cs = r["c3_sensitivity"]
            print(
                f"{r['name']:24s} | {r['priors']['balanced']:6.4f} {r['pareto']['c3_np']:6.4f} | "
                f"{cs['w00']:6.4f} {cs['w20']:7.4f} {cs['w30']:7.4f}"
            )

    _print_benches(benches)
    p1012_rows = [] if args.no_auto_benches else _discover_panel1012_runs(fold=args.fold)
    _print_panel1012(p1012_rows, fold=args.fold)
    if args.slices:
        _print_slices(rows_out, slices_out)

    dt = cal_diag["discounted_tight"]
    if "best_alpha" in dt:
        lofo = dt.get("lofo", {})
        lofo_s = f" LOFO R2={lofo['r2']:.4f} RMSE={lofo['rmse']:.4f}" if "r2" in lofo else ""
        print(
            f"\nLB-anchor diagnostic (5-fold weight-free + f0 learned, tight bounds): "
            f"alpha={dt['best_alpha']:.2f} s_min={dt['min_feasible_slack']:.4f} "
            f"in_sample R2={dt['in_sample']['r2']:.4f} LOO R2={dt['loo']['r2']:.4f} RMSE={dt['loo']['rmse']:.4f}{lofo_s}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"rows": rows_out, "calibrations": cal_diag, "benches": benches, "panel1012": p1012_rows}
        if args.slices:
            payload["slices"] = slices_out
        args.out.write_text(json.dumps(perturb.json_sanitize(payload), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
