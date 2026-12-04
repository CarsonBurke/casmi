"""Evaluate fixed, strictly leak-free `ModularNPIndex` (Part-1 baseline) on `z_np`, `W1 C3/np`, and `envnp_250`.

Computes and caches strictly blind `FormulaHead (±20 ppm)` predictions for all 454 queries
(`250 envnp_250` [containing `97 W1 C3/np`] + `204 z_np`) on CPU, then evaluates:
  1. Strictly V4-clean `ModularNPIndex.load_default(v4_clean=True)` (all 95,539 V4 embargo keys
     removed BEFORE indexing DB/library and BEFORE deriving hydrolysis parts, plus per-query
     canonical `metric_key` & hydrolysis-parent exclusion).
  2. Masked-truth `ModularNPIndex.load_default(v4_clean=False)` with strict per-query canonical
     `metric_key` & hydrolysis-parent exclusion (diagnostic comparison to pre-fix masked-truth read).

Zero H2, zero NIST, zero `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import FormulaIndex, WriterPack  # noqa: E402
from casmi.aligned.writer import Writer, config_of  # noqa: E402
from casmi.chem import formula_mass, metric_key, parse_formula  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.generate.modular_np import (  # noqa: E402
    ModularNPConfig,
    ModularNPIndex,
    QueryScan,
    assemble_query,
)
from casmi.v8_unify.formula_recall import score_formula_head_blind  # noqa: E402
from casmi.writer.specgen import DEFAULT_WPACK  # noqa: E402

CKPT_V5 = DATA_ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt"
WPACK_DIR = DATA_ROOT / DEFAULT_WPACK
HOLDOUT_Z = DATA_ROOT / "data/aligned/holdouts/novel_z.parquet"
Z_NP_META = DATA_ROOT / "data/tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"


def _load_panels(pack: WriterPack) -> dict[str, list[dict]]:
    """Build exact query rosters + scans for `z_np` (204q), `envnp_250` (250q), and `w1_c3_np` (97q)."""
    mols = pack.molecules.with_row_index("mol").select(["mol", "mol_id", "key", "formula"])
    q_w1 = pl.read_parquet(DATA_ROOT / "data/splits/queries.parquet").with_row_index("split_qid")
    key_to_smi = dict(
        zip(q_w1["key"].to_list(), q_w1["smiles"].to_list(), strict=True)
    )
    key_to_mass = dict(
        zip(q_w1["key"].to_list(), q_w1["mass"].to_list(), strict=True)
    )

    zmeta = pl.read_parquet(Z_NP_META)
    z_key_to_smi = dict(zip(zmeta["key"].to_list(), zmeta["smiles"].to_list(), strict=True))

    def _extract_scans(spec_ids: list[int]) -> list[QueryScan]:
        scans: list[QueryScan] = []
        for s in spec_ids:
            a, b = int(pack.peak_off[s]), int(pack.peak_off[s + 1])
            if b <= a:
                continue
            mz = np.asarray(pack.p_mz[a:b], dtype=np.float64)
            # WriterPack stores p_w = sqrt(rel_intensity); convert back to linear relative intensity
            w_sqrt = np.asarray(pack.p_w[a:b], dtype=np.float32)
            inten = np.square(w_sqrt)
            pol = 1 if int(pack.s_charge[s]) >= 0 else -1
            pmz = float(pack.s_pmz[s])
            scans.append(QueryScan(precursor_mz=pmz, polarity=pol, mz=mz, intensity=inten))
        return scans

    # envnp_250 (W1 pool == "np", 250q) and W1 C3/np (subset of 97q)
    pq_np = (
        pack.queries.filter(pl.col("pool") == "np")
        .join(mols, on="mol", how="left", suffix="_m")
        .sort("qid")
    )
    envnp_items: list[dict] = []
    w1_c3_items: list[dict] = []
    for r in pq_np.iter_rows(named=True):
        key = str(r["key"])[:14]
        smi = key_to_smi.get(key, "")
        mk = metric_key(smi) if smi else key
        fm = str(r["formula"])
        mass = float(key_to_mass.get(key) or formula_mass(parse_formula(fm) or {}))
        item = {
            "qid": int(r["qid"]),
            "cls": str(r["cls"]),
            "key": key,
            "metric_key": mk,
            "smiles": smi,
            "formula": fm,
            "mass": mass,
            "spectra_ids": [int(x) for x in r["spectra"]],
            "scans": _extract_scans(r["spectra"]),
        }
        envnp_items.append(item)
        if item["cls"] == "C3":
            w1_c3_items.append(item)

    # z_np (204q)
    hq = (
        holdout_queries(pack, HOLDOUT_Z)
        .filter(pl.col("pool") == "z_np")
        .join(mols, on="mol", how="left", suffix="_m")
        .sort("qid")
    )
    z_np_items: list[dict] = []
    for r in hq.iter_rows(named=True):
        key = str(r["key"])[:14]
        smi = z_key_to_smi.get(key, "")
        mk = metric_key(smi) if smi else key
        fm = str(r["formula"])
        mass = float(formula_mass(parse_formula(fm) or {}))
        z_np_items.append(
            {
                "qid": int(r["qid"]),
                "cls": "z_np",
                "key": key,
                "metric_key": mk,
                "smiles": smi,
                "formula": fm,
                "mass": mass,
                "spectra_ids": [int(x) for x in r["spectra"]],
                "scans": _extract_scans(r["spectra"]),
            }
        )

    assert len(envnp_items) == 250, f"Expected 250 envnp queries, got {len(envnp_items)}"
    assert len(w1_c3_items) == 97, f"Expected 97 W1 C3/np queries, got {len(w1_c3_items)}"
    assert len(z_np_items) == 204, f"Expected 204 z_np queries, got {len(z_np_items)}"
    return {"z_np": z_np_items, "w1_c3_np": w1_c3_items, "envnp_250": envnp_items}


def _compute_or_load_fh_preds(
    pack: WriterPack,
    panels: dict[str, list[dict]],
    cache_path: Path,
) -> dict[tuple[str, int], list[tuple[str, float]]]:
    """Compute (or load cached) strictly blind `FormulaHead ±20ppm` predictions on CPU."""
    if cache_path.is_file():
        df = pl.read_parquet(cache_path)
    else:
        t0 = time.perf_counter()
        device = torch.device("cpu")
        print("[FormulaHead] Loading analog_v5_24k on CPU...", flush=True)
        state = torch.load(CKPT_V5, map_location=device, weights_only=False)
        vocab = Vocab(tuple(state["vocab"]))
        model = Writer(config_of(state["config"]), vocab).to(device).eval()
        model.load_state_dict(state["model"])
        fidx = FormulaIndex(WPACK_DIR)
        max_sp = model.config.spectra

        dfs: list[pl.DataFrame] = []
        for pname in ("envnp_250", "z_np"):
            items = panels[pname]
            qids = np.asarray([x["qid"] for x in items], dtype=np.int64)
            specs = [np.asarray(x["spectra_ids"][:max_sp], dtype=np.int64) for x in items]
            tp = time.perf_counter()
            fh_df = score_formula_head_blind(
                model,
                pack,
                fidx,
                qids,
                specs,
                tol_ppm=20.0,
                tol_min_da=0.005,
                max_cands=512,
                top_k=10,
                batch_size=32,
                device=device,
            ).with_columns(pl.lit(pname).alias("panel"))
            dfs.append(fh_df)
            print(
                f"  [FormulaHead] {pname}: {len(items)}q -> {fh_df.height} rows in {time.perf_counter() - tp:.1f}s",
                flush=True,
            )

        df = pl.concat(dfs)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(cache_path)
        del model, state, fidx
        gc.collect()
        print(f"[FormulaHead] Saved {cache_path} ({df.height} rows) in {time.perf_counter() - t0:.1f}s", flush=True)

    preds: dict[tuple[str, int], list[tuple[str, float]]] = {}
    for (pname, qid), grp in df.group_by(["panel", "qid"]):
        g = grp.sort("fh_prob", descending=True)
        preds[(str(pname), int(qid))] = list(
            zip(g["formula"].to_list(), [float(p) for p in g["fh_prob"].to_list()], strict=True)
        )
    # w1_c3_np is an exact subset of envnp_250
    for item in panels["w1_c3_np"]:
        qid = item["qid"]
        if ("envnp_250", qid) in preds:
            preds[("w1_c3_np", qid)] = preds[("envnp_250", qid)]
    return preds


def _eval_panel(
    panel_name: str,
    items: list[dict],
    mode: str,
    fh_preds: dict[tuple[str, int], list[tuple[str, float]]],
    index: ModularNPIndex,
    cfg: ModularNPConfig,
    *,
    workers: int,
) -> dict:
    t0 = time.perf_counter()

    def _run_one(item: dict) -> dict:
        qid = item["qid"]
        tmk = item["metric_key"]
        tf = item["formula"]
        targets = [(tf, 1.0)] if mode == "oracle" else fh_preds.get((panel_name, qid), [])
        t1 = bool(targets and targets[0][0] == tf)
        t3 = bool(any(fm == tf for fm, _ in targets[:3]))
        cands = assemble_query(
            item["scans"],
            targets,
            index,
            exclude_ik14s={tmk, item["key"]},
            cfg=cfg,
        )
        rank = -1
        hit_lane = ""
        for i, c in enumerate(cands, start=1):
            if c.metric_key == tmk:
                rank = i
                hit_lane = c.lane
                break
        return {
            "qid": qid,
            "mass": item["mass"],
            "t1": t1,
            "t3": t3,
            "n_cands": len(cands),
            "rank": rank,
            "lane": hit_lane,
        }

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_run_one, items))
    else:
        rows = [_run_one(it) for it in items]

    wall_s = time.perf_counter() - t0
    n = len(rows)
    heavy_n = sum(1 for r in rows if r["mass"] >= 500.0)
    h8 = [r for r in rows if 1 <= r["rank"] <= 8]
    h16 = [r for r in rows if 1 <= r["rank"] <= 16]
    h32 = [r for r in rows if 1 <= r["rank"] <= 32]
    heavy_h32 = [r for r in h32 if r["mass"] >= 500.0]
    lanes = Counter(r["lane"] for r in h32)
    return {
        "panel": panel_name,
        "mode": mode,
        "n": n,
        "heavy_n": heavy_n,
        "formula_t1": sum(1 for r in rows if r["t1"]),
        "formula_t3": sum(1 for r in rows if r["t3"]),
        "hits_k8": len(h8),
        "hits_k16": len(h16),
        "hits_k32": len(h32),
        "rate_k32": round(len(h32) / max(n, 1), 4),
        "heavy_hits_k32": len(heavy_h32),
        "heavy_rate_k32": round(len(heavy_h32) / max(heavy_n, 1), 4),
        "lane_hits_k32": dict(lanes),
        "mean_cands": round(float(np.mean([r["n_cands"] for r in rows])), 2),
        "wall_s": round(wall_s, 2),
        "ms_per_q": round(1000.0 * wall_s / max(n, 1), 1),
        "proj_min_400q": round((wall_s / max(n, 1)) * 400.0 / 60.0, 2),
        "hit_qids_k32": sorted(r["qid"] for r in h32),
        "heavy_hit_qids_k32": sorted(r["qid"] for r in heavy_h32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_ROOT / "data/tmp/modular_np_v2_20261204",
    )
    ap.add_argument("--workers", type=int, default=min(4, compile_cache.grant()))
    ap.add_argument("--also-masked-truth", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, args.workers))

    with usage.Scope() as scope:
        pack = WriterPack(WPACK_DIR)
        panels = _load_panels(pack)
        fh_preds = _compute_or_load_fh_preds(pack, panels, args.out_dir / "fh_blind_454q.parquet")
        del pack
        gc.collect()

        cfg = ModularNPConfig(max_candidates=32)
        results: dict[str, dict] = {}

        # 1. Strictly V4-clean index (default v4_clean=True)
        t_ld = time.perf_counter()
        idx_v4 = ModularNPIndex.load_default(DATA_ROOT / "data", v4_clean=True)
        load_v4_s = time.perf_counter() - t_ld
        n_hydro_v4 = sum(1 for r in idx_v4.mass_sorted_records if r.is_hydro_part)
        print(
            f"[Index v4_clean=True] loaded in {load_v4_s:.2f}s | donors={len(idx_v4.mass_sorted_records):,} "
            f"(hydro={n_hydro_v4:,}) | formulas={len(idx_v4.by_formula):,} "
            f"| embargo_keys={len(idx_v4._global_exclude_keys):,}",
            flush=True,
        )
        # Compliance assertion: zero eval truths in V4-clean index!
        for pname, items in panels.items():
            for it in items:
                assert it["metric_key"] in idx_v4._global_exclude_keys, (
                    f"{pname} qid={it['qid']} missing from V4 embargo!"
                )

        results["telemetry_v4_clean"] = {
            "load_s": round(load_v4_s, 2),
            "n_donors": len(idx_v4.mass_sorted_records),
            "n_hydro_parts": n_hydro_v4,
            "n_formulas": len(idx_v4.by_formula),
            "n_embargo_keys": len(idx_v4._global_exclude_keys),
            "workers": args.workers,
        }
        for pname in ("z_np", "w1_c3_np", "envnp_250"):
            for mode in ("blind", "oracle"):
                res = _eval_panel(pname, panels[pname], mode, fh_preds, idx_v4, cfg, workers=args.workers)
                results[f"v4clean_{pname}_{mode}"] = res
                print(
                    f"  [v4_clean] {pname:10s} {mode:6s}: k8={res['hits_k8']:2d} k16={res['hits_k16']:2d} "
                    f"k32={res['hits_k32']:2d}/{res['n']} ({100*res['rate_k32']:5.1f}%) "
                    f"heavy={res['heavy_hits_k32']:2d}/{res['heavy_n']} ({100*res['heavy_rate_k32']:5.1f}%) "
                    f"lanes={res['lane_hits_k32']} ({res['wall_s']:.1f}s, {res['proj_min_400q']:.2f}m/400q)",
                    flush=True,
                )

        del idx_v4
        gc.collect()

        # 2. Masked-truth (v4_clean=False, strict per-query tautomer + hydrolysis-parent exclusion)
        if args.also_masked_truth:
            t_ld2 = time.perf_counter()
            idx_mt = ModularNPIndex.load_default(DATA_ROOT / "data", v4_clean=False)
            load_mt_s = time.perf_counter() - t_ld2
            n_hydro_mt = sum(1 for r in idx_mt.mass_sorted_records if r.is_hydro_part)
            print(
                f"[Index v4_clean=False masked-truth] loaded in {load_mt_s:.2f}s | "
                f"donors={len(idx_mt.mass_sorted_records):,} (hydro={n_hydro_mt:,})",
                flush=True,
            )
            results["telemetry_masked_truth"] = {
                "load_s": round(load_mt_s, 2),
                "n_donors": len(idx_mt.mass_sorted_records),
                "n_hydro_parts": n_hydro_mt,
                "n_formulas": len(idx_mt.by_formula),
            }
            for pname in ("z_np", "w1_c3_np", "envnp_250"):
                for mode in ("blind", "oracle"):
                    res = _eval_panel(pname, panels[pname], mode, fh_preds, idx_mt, cfg, workers=args.workers)
                    results[f"masked_{pname}_{mode}"] = res
                    print(
                        f"  [masked  ] {pname:10s} {mode:6s}: k8={res['hits_k8']:2d} k16={res['hits_k16']:2d} "
                        f"k32={res['hits_k32']:2d}/{res['n']} ({100*res['rate_k32']:5.1f}%) "
                        f"heavy={res['heavy_hits_k32']:2d}/{res['heavy_n']} ({100*res['heavy_rate_k32']:5.1f}%) "
                        f"lanes={res['lane_hits_k32']} ({res['wall_s']:.1f}s, {res['proj_min_400q']:.2f}m/400q)",
                        flush=True,
                    )

    results["scope"] = scope.report()
    out_json = args.out_dir / "part1_baseline.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_json} | scope={results['scope']}", flush=True)


if __name__ == "__main__":
    main()
