"""Arm D: Isolated Evaluation of the 3 Formula Surgical Micro-Fixes across H1, W1 EnvNP_DB, NP500, and z_np.

Tests strictly isolated vs stock:
  1. `median_m0`: exact median `m0` across active scans in `neutral_mass_from_pmz`,
  2. `adduct_strat_rows9`: adduct-stratified round-robin selection for `rows[:9]` in `hypothesis_rows`,
  3. `heavy500_rescue_k5`: `rescue_top_k=5` for heavy `m0 >= 500 Da` (`top_k=3` for `< 500 Da`).

Measures Top-1/Top-2/Top-3/Top-5 exact formula recall, R:H win/loss counts, and `±20ppm` DB window rescue
hits/noise on H1 (154q), W1 EnvNP_DB (153q), NP500 (500q), and z_np (204q, incl. 96q heavy >=500 Da).
Keep ONLY fixes that are strictly non-regressive across ALL 4 panels!

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library_open_v2").exists() else _REPO_ROOT.parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import casmi.device as precision  # noqa: E402
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired  # noqa: E402
from casmi.aligned.serve import query_rows  # noqa: E402
from casmi.aligned.writer import Writer, config_of  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.formula_recall import (  # noqa: E402
    load_formula_index,
    score_formula_head_blind,
    select_window_rescue_formulas,
)
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402

DATA = _DATA_ROOT / "data"
PKG_V7 = DATA / "tmp/kaggle_c3_live_20261126/package-v7"
FH_WRITER_CKPT = PKG_V7 / "engines/writer_v5/best_bf16.pt"
FH_INDEX_DIR = PKG_V7 / "formula/index"


def _eval_fh_df(
    fh_df: pl.DataFrame,
    truth_map: dict[int, str],
    existing_qf: pl.DataFrame | None,
    *,
    heavy_qids: set[int] | None = None,
    rescue_top_k: int = 3,
    heavy_mass_da: float | None = None,
    heavy_top_k: int | None = None,
    min_prob: float = 0.05,
) -> tuple[dict, dict[int, int]]:
    qids = sorted(truth_map.keys())
    rk_by_q: dict[int, list[tuple[int, str, float]]] = {}
    for qv, fv, rk, pr in fh_df.select("qid", "formula", "fh_rank", "fh_prob").iter_rows():
        rk_by_q.setdefault(int(qv), []).append((int(rk), str(fv), float(pr)))

    truth_rank: dict[int, int] = {}
    t1 = t2 = t3 = t5 = 0
    mrr_sum = 0.0
    ht1 = ht3 = ht5 = 0
    h_n = 0
    for q in qids:
        tf = truth_map[q]
        rows = sorted(rk_by_q.get(q, []), key=lambda x: x[0])
        r_hit = 0
        for rk, fm, _pr in rows:
            if fm == tf:
                r_hit = rk
                break
        truth_rank[q] = r_hit
        if r_hit == 1:
            t1 += 1
        if 1 <= r_hit <= 2:
            t2 += 1
        if 1 <= r_hit <= 3:
            t3 += 1
        if 1 <= r_hit <= 5:
            t5 += 1
        if r_hit > 0:
            mrr_sum += 1.0 / r_hit
        if heavy_qids is not None and q in heavy_qids:
            h_n += 1
            if r_hit == 1:
                ht1 += 1
            if 1 <= r_hit <= 3:
                ht3 += 1
            if 1 <= r_hit <= 5:
                ht5 += 1

    n = max(1, len(qids))
    res = {
        "n": len(qids),
        "top1": round(t1 / n, 5),
        "top2": round(t2 / n, 5),
        "top3": round(t3 / n, 5),
        "top5": round(t5 / n, 5),
        "mrr10": round(mrr_sum / n, 5),
        "hits_1_2_3_5": [t1, t2, t3, t5],
    }
    if heavy_qids is not None and h_n > 0:
        res["heavy_n"] = h_n
        res["heavy_hits_1_3_5"] = [ht1, ht3, ht5]
        res["heavy_top1"] = round(ht1 / h_n, 5)
        res["heavy_top3"] = round(ht3 / h_n, 5)
        res["heavy_top5"] = round(ht5 / h_n, 5)

    if existing_qf is not None:
        resc = select_window_rescue_formulas(
            fh_df,
            existing_qf,
            top_k=rescue_top_k,
            min_prob=min_prob,
            heavy_mass_da=heavy_mass_da,
            heavy_top_k=heavy_top_k,
        )
        resc_pairs = {(int(q), str(f)) for q, f in resc.select("qid", "formula").iter_rows()}
        ex_pairs = {(int(q), str(f)) for q, f in existing_qf.select("qid", "formula").iter_rows()}
        missing_truth_q = [q for q in qids if (q, truth_map[q]) not in ex_pairs]
        rescued_truth_q = [q for q in missing_truth_q if (q, truth_map[q]) in resc_pairs]
        res["rescue_window"] = {
            "missing_truth_q": len(missing_truth_q),
            "rescued_truth_q": len(rescued_truth_q),
            "total_rescued_formulas": int(resc.height),
            "rescued_qids": rescued_truth_q,
        }
    return res, truth_rank


def _compare_ranks(arm_rk: dict[int, int], base_rk: dict[int, int]) -> dict:
    r_win = r_loss = t1_gain = t1_loss = t3_gain = t3_loss = t5_gain = t5_loss = 0
    for q, br in base_rk.items():
        ar = arm_rk.get(q, 0)
        b_rr = (1.0 / br) if br > 0 else 0.0
        a_rr = (1.0 / ar) if ar > 0 else 0.0
        if a_rr > b_rr + 1e-9:
            r_win += 1
        elif a_rr < b_rr - 1e-9:
            r_loss += 1
        if (ar == 1) and (br != 1):
            t1_gain += 1
        elif (br == 1) and (ar != 1):
            t1_loss += 1
        if (1 <= ar <= 3) and not (1 <= br <= 3):
            t3_gain += 1
        elif (1 <= br <= 3) and not (1 <= ar <= 3):
            t3_loss += 1
        if (1 <= ar <= 5) and not (1 <= br <= 5):
            t5_gain += 1
        elif (1 <= br <= 5) and not (1 <= ar <= 5):
            t5_loss += 1
    return {
        "mrr_R_H": [r_win, r_loss],
        "t1_gain_loss": [t1_gain, t1_loss],
        "t3_gain_loss": [t3_gain, t3_loss],
        "t5_gain_loss": [t5_gain, t5_loss],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_d")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with Scope() as scope:
        if device.type == "cuda":
            precision.amp_dtype = lambda _d=None: torch.float16
            precision.inference_autocast_dtype = lambda _d=None, fp32=False: None if fp32 else torch.float16
            torch.cuda.reset_peak_memory_stats(device)

        state = torch.load(check_unsealed(FH_WRITER_CKPT), map_location="cpu", weights_only=False)
        w_cfg = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        model = Writer(w_cfg, vocab).to(device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        del state
        fidx = load_formula_index(check_unsealed(FH_INDEX_DIR))
        cap = PEAKS_LOSSLESS if w_cfg.lossless else PEAKS

        # Load the 4 unsealed panels one by one and release slot tables immediately to keep RSS < 2.2 GB!
        h1 = load_h1_panel(DATA, include_archived_plugins=False)
        h1_ans = pl.read_parquet(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/answers.parquet")) if (DATA / "tmp/lead/h1e2e/run/tree/data/test/answers.parquet").is_file() else None
        h1_truth_f: dict[int, str] = {}
        if h1_ans is not None and "formula" in h1_ans.columns:
            for qv, fv in h1_ans.select(pl.col("qid").cast(pl.Int64), "formula").iter_rows():
                if fv:
                    h1_truth_f[int(qv)] = str(fv)
        if not h1_truth_f:
            from casmi.v8_unify.replay import resolve_metric_keys

            km_h1 = resolve_metric_keys(h1.slots["smiles"].unique().to_list(), {}, workers=2)
            tk_h1 = dict(h1.owners.select(pl.col("qid").cast(pl.Int64), "truth_key").iter_rows())
            for qv, sm, fm in h1.slots.select("qid", "smiles", "formula").iter_rows():
                qi = int(qv)
                if qi not in h1_truth_f and km_h1.get(sm, "") == tk_h1.get(qi, "") and fm:
                    h1_truth_f[qi] = str(fm)
            missing_h1 = {tk_h1[q]: q for q in tk_h1 if q not in h1_truth_f and tk_h1[q]}
            if missing_h1:
                for struct_p in (DATA / "library_open_v2/structures.parquet", DATA / "db/structures.parquet"):
                    if not struct_p.is_file() or not missing_h1:
                        continue
                    cols_s = pl.read_parquet_schema(struct_p)
                    kcol = "ik14" if "ik14" in cols_s else ("key" if "key" in cols_s else None)
                    if kcol and "formula" in cols_s:
                        sub = (
                            pl.scan_parquet(struct_p)
                            .select(pl.col(kcol).cast(pl.String).str.slice(0, 14).alias("k14"), pl.col("formula").cast(pl.String))
                            .filter(pl.col("k14").is_in(list(missing_h1.keys())))
                            .collect(engine="streaming")
                        )
                        for k14, fm in sub.iter_rows():
                            if k14 in missing_h1 and fm:
                                h1_truth_f[missing_h1.pop(k14)] = str(fm)
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qst = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        h1_ex = h1.slots.filter(pl.col("member") & ~pl.col("written")).select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
        del h1
        gc.collect()

        # 2. W1 EnvNP_DB (153q)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        envnp_db_ow = w1.owners.filter((pl.col("pool") == "np") & (pl.col("cls") != "C3")).sort("qid")
        envnp_qids = set(int(q) for q in envnp_db_ow["qid"].to_list())
        npex_recs = json.loads(check_unsealed(DATA / "tmp/isorefine_v2_20261204/eval/prep/npex_records.json").read_text())
        w1_truth_f = {int(r["qid"]): str(r["truth_formula"]) for r in npex_recs if int(r["qid"]) in envnp_qids and r.get("truth_formula")}
        w1_heavy = {int(r["qid"]) for r in npex_recs if int(r["qid"]) in envnp_qids and bool(r.get("is_heavy_500"))}
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(sorted(w1_truth_f.keys())))
        w1_qst = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        w1_ex = w1.slots.filter(pl.col("qid").is_in(sorted(w1_truth_f.keys())) & pl.col("member") & ~pl.col("written")).select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
        del w1
        gc.collect()

        # 3. NP500 (500q)
        import re

        from casmi.chem import ELEMENT_MASSES, ELEMENTS

        _EL_MASS = {el: float(m) for el, m in zip(ELEMENTS, ELEMENT_MASSES, strict=True)}

        def _fmass(fm: str) -> float:
            tot = 0.0
            for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", fm):
                tot += _EL_MASS.get(el, 0.0) * (int(cnt) if cnt else 1)
            return tot

        np500 = load_np500_panel(DATA, include_archived_plugins=False)
        np_ans = pl.read_parquet(check_unsealed(DATA / "bench/np-series/input-v1/answers.parquet"))
        np_mid_to_q = dict(np500.owners.select("molecule_id", pl.col("qid").cast(pl.Int64)).iter_rows())
        np_truth_f: dict[int, str] = {}
        np_heavy: set[int] = set()
        for row in np_ans.iter_rows(named=True):
            qi = np_mid_to_q.get(row["molecule_id"])
            if qi is None:
                continue
            fm = str(row.get("formula") or "").strip()
            if fm:
                np_truth_f[int(qi)] = fm
                if _fmass(fm) >= 500.0:
                    np_heavy.add(int(qi))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qst = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        np_ex = np500.slots.filter(pl.col("member") & ~pl.col("written")).select(pl.col("qid").cast(pl.Int64), pl.col("formula").cast(pl.String)).unique()
        del np500
        gc.collect()

        # 4. z_np (204q, 96 heavy)
        znp_recs = json.loads(check_unsealed(DATA / "tmp/isorefine_v2_20261204/eval/prep/znp_records.json").read_text())
        znp_truth_f = {int(r["qid"]): str(r["truth_formula"]) for r in znp_recs if r.get("truth_formula")}
        znp_heavy = {int(r["qid"]) for r in znp_recs if bool(r.get("is_heavy_500"))}
        znp_qdf = pl.DataFrame(
            {
                "qid": pl.Series([int(r["qid"]) for r in znp_recs], dtype=pl.Int64),
                "spectra": pl.Series([[int(s) for s in r["raw_spectra"]] for r in znp_recs], dtype=pl.List(pl.Int64)),
            }
        )
        znp_qst = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))

        panels = [
            ("h1", h1_qdf, h1_qst, h1_truth_f, None, h1_ex),
            ("w1_envnp_db", w1_qdf, w1_qst, w1_truth_f, w1_heavy, w1_ex),
            ("np500", np_qdf, np_qst, np_truth_f, np_heavy, np_ex),
            ("z_np", znp_qdf, znp_qst, znp_truth_f, znp_heavy, None),
        ]

        variants = [
            ("stock", False, False, 3, None, None),
            ("fix1_median_m0", True, False, 3, None, None),
            ("fix2_adduct_strat9", False, True, 3, None, None),
            ("fix3_heavy500_k5", False, False, 3, 500.0, 5),
            ("fix12_median_plus_strat9", True, True, 3, None, None),
            ("fix123_all3", True, True, 3, 500.0, 5),
        ]

        report: dict = {"panels": {}}
        for pname, qdf, qst, tmap, hset, ex_qf in panels:
            q_ord = qdf.filter(pl.col("qid").is_in(sorted(tmap.keys()))).sort("qid")
            q_rows, own_map = query_rows(q_ord, qst)
            valid_qids = [int(q) for q in q_ord["qid"].to_list() if len(own_map.get(int(q), ())) > 0]
            acq = Acquired.of(qst, q_rows, vocab, peaks=cap)
            s_ce_clean = np.where(acq.s_ce > 0.0, acq.s_ce, np.nan).astype(np.float32)
            acq = replace(acq, s_ce=s_ce_clean)
            valid_sp = [own_map[q] for q in valid_qids]

            # Cache FormulaHead outputs by (use_median_m0, adduct_stratified)
            fh_cache: dict[tuple[bool, bool], pl.DataFrame] = {}
            p_res: dict = {}
            base_rk: dict[int, int] = {}
            for vname, med, strat, rtk, hda, htk in variants:
                ckey = (med, strat)
                if ckey not in fh_cache:
                    fh_cache[ckey] = score_formula_head_blind(
                        model,
                        acq,
                        fidx,
                        np.asarray(valid_qids, dtype=np.int64),
                        valid_sp,
                        tol_ppm=20.0,
                        tol_min_da=0.005,
                        max_cands=512,
                        top_k=10,
                        batch_size=32,
                        cand_chunk=256,
                        device=device,
                        use_median_m0=med,
                        adduct_stratified=strat,
                    )
                metrics, rk_map = _eval_fh_df(
                    fh_cache[ckey],
                    tmap,
                    ex_qf,
                    heavy_qids=hset,
                    rescue_top_k=rtk,
                    heavy_mass_da=hda,
                    heavy_top_k=htk,
                )
                if vname == "stock":
                    base_rk = rk_map
                else:
                    metrics["vs_stock"] = _compare_ranks(rk_map, base_rk)
                p_res[vname] = metrics
                print(
                    f"  [{pname:12s}] {vname:25s} | T1={metrics['top1']:.4f} T3={metrics['top3']:.4f} "
                    f"T5={metrics['top5']:.4f} MRR={metrics['mrr10']:.4f} "
                    f"vs={metrics.get('vs_stock', {}).get('mrr_R_H', '-')} "
                    f"resc={metrics.get('rescue_window', {}).get('rescued_truth_q', '-')}/"
                    f"{metrics.get('rescue_window', {}).get('total_rescued_formulas', '-')}",
                    flush=True,
                )
            report["panels"][pname] = p_res
            del acq
            gc.collect()

        peak_vram = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        report["peak_vram_gib"] = peak_vram
        report["wall_s"] = round(time.monotonic() - t0, 2)
        report["usage"] = scope.report()
        out_p = args.out_dir / "arm_d_formula_report.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[Arm D COMPLETE] saved {out_p} in {report['wall_s']}s (peak_vram={peak_vram} GiB)", flush=True)


if __name__ == "__main__":
    main()
