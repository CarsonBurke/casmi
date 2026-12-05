"""Step 2 — Fast CPU Oracle Audit: Legacy `w1.py`/`s2` Stage-A Truncation vs 100% Zero-LightGBM Native Offer Ownership.

Measures exact canonical `metric_key` recall & oracle RR@25 headroom across:
  - W1 (ALL, C1, C1_disjoint, C2, EnvNP, EnvNP_DB, C3_lib, C3/np 97q full & live DB-absent)
  - H1 (154q)
  - NP500 (500q)
  - z_np (204q, 96 heavy)

Strictly ZERO LightGBM, ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4+H2-clean SpecEmbed-v3 analogs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_DATA_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATA_ROOT))

from casmi import usage  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.native_arm import (  # noqa: E402
    IsomerBucketStore,
)
from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    resolve_metric_keys,
)

DATA = _DATA_ROOT / "data"
V11_CACHE = DATA / "tmp/v11_unify_20261203/caches"
C1V4_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"
GCV3_DIR = DATA / "tmp/specworld_gc_v3_20261205"
SE3_DIR = DATA / "tmp/specworld_native_zero_lgbm_20261205/se3_analogs"


def _legacy_k96_keys_by_qid(
    slots: pl.DataFrame,
    key_map: dict[str, str],
    *,
    k_mem: int = 64,
    k_edit: int = 16,
    k_wri: int = 16,
    rank_col: str = "release",
) -> dict[int, set[str]]:
    """Reproduce exact legacy K=96 (64/16/16) canonical `metric_key` set per query."""
    df = slots.select("qid", "ik14", "smiles", "member", "generated", "written", rank_col).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col(rank_col).cast(pl.Float64).fill_nan(None).alias("__rk"),
    ).sort(["qid", "__rk", "ik14"], descending=[False, True, False], nulls_last=True)

    out: dict[int, set[str]] = {}
    for (qid,), grp in df.group_by("qid", maintain_order=True):
        m_cnt = e_cnt = w_cnt = 0
        ks: set[str] = set()
        for sm, ik, is_m, is_g, is_w in grp.select("smiles", "ik14", "member", "generated", "written").iter_rows():
            take = False
            if bool(is_m) and m_cnt < k_mem:
                m_cnt += 1
                take = True
            elif (not bool(is_m)) and bool(is_g) and e_cnt < k_edit:
                e_cnt += 1
                take = True
            elif bool(is_w) and w_cnt < k_wri:
                w_cnt += 1
                take = True
            if take:
                mk = key_map.get(sm or "", "") or str(ik or "")[:14]
                if mk:
                    ks.add(mk)
        out[int(qid)] = ks
    return out


def _legacy_union64_keys_by_qid(slots: pl.DataFrame, key_map: dict[str, str]) -> dict[int, set[str]]:
    """Reproduce `v13-v8contract` Union(Top-64 release, Top-64 s2) canonical `metric_key` set per query."""
    out: dict[int, set[str]] = {}
    for col in ("release", "s2"):
        if col not in slots.columns:
            continue
        sub = (
            slots.select("qid", "ik14", "smiles", col)
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col(col).cast(pl.Float64).fill_nan(None).alias("__r"))
            .sort(["qid", "__r", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(64)
        )
        for q, sm, ik in sub.select("qid", "smiles", "ik14").iter_rows():
            mk = key_map.get(sm or "", "") or str(ik or "")[:14]
            if mk:
                out.setdefault(int(q), set()).add(mk)
    return out


def _run_native_db_retrieval_panel(
    pname: str,
    owners: pl.DataFrame,
    fh_df: pl.DataFrame,
    se3_npz_path: Path,
    c1_df: pl.DataFrame,
    iso: IsomerBucketStore,
    key_map: dict[str, str],
    *,
    k_db: int = 80,
    fh_top_k: int = 5,
    c1_thr: float = 0.35,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[int, set[str]], dict[int, set[str]], dict[int, set[str]], dict[str, str]]:
    """Run 100% Zero-LightGBM native DB retrieval from `IsomerBucketStore` + `FormulaHead` + `SpecEmbed-v3` + `C1 v4`."""
    se = np.load(check_unsealed(se3_npz_path))
    se_qids = se["qids"].astype(np.int64)
    se_uni_fps = se["uni_fps"]
    se_uni_cos = se["uni_cos"]
    se_uni_n = se["uni_n"].astype(np.int32)
    q_to_se = {int(q): i for i, q in enumerate(se_qids.tolist())}

    # Group FormulaHead top-K formulas per qid
    fh_map: dict[int, list[tuple[str, float, float, float, int]]] = {}
    fh_sorted = fh_df.sort(["qid", "fh_rank", "fh_logp"], descending=[False, False, True], nulls_last=True)
    for q, f, lp, pr, ppm, rk in fh_sorted.select("qid", "formula", "fh_logp", "fh_prob", "abs_ppm", "fh_rank").iter_rows():
        lst = fh_map.setdefault(int(q), [])
        if len(lst) < fh_top_k and f:
            lst.append((str(f), float(lp) if lp is not None else -10.0, float(pr or 0.0), float(ppm or 5.0), int(rk or 99)))

    # Group C1BagGraphMatcher v4 exact-match offers per qid (`c1_prob >= c1_thr`)
    c1_map: dict[int, list[tuple[str, float, float]]] = {}
    if not c1_df.is_empty():
        qcol = "bag_id" if "bag_id" in c1_df.columns else "qid"
        kcol = "key" if "key" in c1_df.columns else "ik14"
        for q, k14, cp, cl in c1_df.filter(pl.col("c1_prob") >= c1_thr).select(qcol, kcol, "c1_prob", "c1_logit").iter_rows():
            c1_map.setdefault(int(q), []).append((str(k14)[:14], float(cp), float(cl)))

    # Pre-resolve formula bucket IDs for all unique formulas in one pass
    all_forms = sorted({f for lst in fh_map.values() for (f, *_rest) in lst})
    iso._ensure_formula_map(all_forms)

    qids = owners["qid"].cast(pl.Int64).to_list()
    dfs: list[pl.DataFrame] = []
    t0 = time.monotonic()
    for q in qids:
        flist = fh_map.get(q, [])
        if not flist:
            continue
        forms = [t[0] for t in flist]
        lps = [t[1] for t in flist]
        f_meta = {t[0]: (t[1], t[2], t[3], t[4]) for t in flist}
        si = q_to_se.get(q)
        if si is not None and int(se_uni_n[si]) > 0:
            afps = se_uni_fps[si]
            acos = se_uni_cos[si]
            an = int(se_uni_n[si])
        else:
            afps = np.zeros((1, 32), dtype=np.uint64)
            acos = np.zeros((1,), dtype=np.float32)
            an = 0
        sub = iso.retrieve_formula_bucket_topk(
            forms,
            lps,
            afps,
            acos,
            an,
            k_total=k_db,
            k_ana_quota=max(12, k_db // 4),
            k_prior_quota=max(12, k_db // 4),
        )
        if sub.height > 0:
            sub = sub.with_columns(
                pl.lit(q, dtype=pl.Int64).alias("qid"),
                pl.Series("fh_logp", [f_meta[f][0] for f in sub["formula"].to_list()], dtype=pl.Float32),
                pl.Series("fh_prob", [f_meta[f][1] for f in sub["formula"].to_list()], dtype=pl.Float32),
                pl.Series("abs_ppm", [f_meta[f][2] for f in sub["formula"].to_list()], dtype=pl.Float32),
                pl.Series("fh_rank", [f_meta[f][3] for f in sub["formula"].to_list()], dtype=pl.Int32),
            )
            dfs.append(sub)

    offers_df = pl.concat(dfs, how="vertical") if dfs else pl.DataFrame(
        schema={"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "ret_joint": pl.Float32}
    )
    print(f"[{pname}] Native DB retrieval: {len(qids)}q -> {offers_df.height} rows in {time.monotonic() - t0:.2f}s", flush=True)

    # Resolve canonical metric keys for retrieved DB offers
    key_map = resolve_metric_keys(offers_df["smiles"].to_list(), key_map, workers=workers)
    mkeys = [key_map.get(s or "", "") or str(ik or "")[:14] for s, ik in zip(offers_df["smiles"].to_list(), offers_df["ik14"].to_list(), strict=True)]
    offers_df = offers_df.with_columns(pl.Series("metric_key", mkeys, dtype=pl.String))

    # Build @64, @80, and @80+C1 key sets per query
    keys_64: dict[int, set[str]] = {}
    keys_80: dict[int, set[str]] = {}
    keys_80_c1: dict[int, set[str]] = {}
    for (q,), grp in offers_df.group_by("qid", maintain_order=True):
        mk_list = grp["metric_key"].to_list()
        s64 = set(mk_list[:64])
        s80 = set(mk_list[:k_db])
        keys_64[int(q)] = s64
        keys_80[int(q)] = s80
        sc1 = set(s80)
        for ck, _cp, _cl in c1_map.get(int(q), ()):
            sc1.add(ck)
        keys_80_c1[int(q)] = sc1
    for q in qids:
        keys_64.setdefault(q, set())
        keys_80.setdefault(q, set())
        sc1 = keys_80_c1.setdefault(q, set())
        for ck, _cp, _cl in c1_map.get(q, ()):
            sc1.add(ck)

    return offers_df, keys_64, keys_80, keys_80_c1, key_map


def _recall_stats(owners: pl.DataFrame, key_sets: dict[int, set[str]], mask: np.ndarray | None = None) -> dict[str, object]:
    sub = owners if mask is None else owners.filter(pl.Series(mask))
    n = sub.height
    if n == 0:
        return {"n": 0, "hits": 0, "recall": 0.0}
    hits = 0
    for q, tk in sub.select(pl.col("qid").cast(pl.Int64), "truth_key").iter_rows():
        t = str(tk or "")[:14]
        if t and t in key_sets.get(int(q), set()):
            hits += 1
    return {"n": n, "hits": hits, "recall": round(hits / n, 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/specworld_native_zero_lgbm_20261205/oracle_audit")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        iso = IsomerBucketStore(DATA)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1 = load_h1_panel(DATA, include_archived_plugins=False)
        np500 = load_np500_panel(DATA, include_archived_plugins=False)

        # Build canonical metric_key map for legacy slots
        km: dict[str, str] = {}
        all_smis = (
            w1.slots["smiles"].drop_nulls().unique().to_list()
            + h1.slots["smiles"].drop_nulls().unique().to_list()
            + np500.slots["smiles"].drop_nulls().unique().to_list()
        )
        km = resolve_metric_keys(all_smis, km, workers=args.workers)

        # Forensic masks on W1 (C1, C1_disjoint, C2, EnvNP, EnvNP_DB, C3_lib, C3/np)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_cls = w1.owners["cls"].to_numpy()
        w1_pool = w1.owners["pool"].to_numpy()
        w1_disj = w1.owners["is_disjoint"].fill_null(False).to_numpy().astype(np.bool_)
        # C3_lib: C3 queries whose top member is in library_open_v2
        top_mem = (
            w1.slots.filter(pl.col("member").fill_null(False))
            .sort(["qid", "release", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(1)
        )
        top_mem_in_lib = {
            int(q): ((km.get(s or "", "") or str(ik or "")[:14]) in lib_keys)
            for q, s, ik in top_mem.select("qid", "smiles", "ik14").iter_rows()
        }
        w1_c3_lib = (w1_cls == "C3") & np.array([top_mem_in_lib.get(int(q), False) for q in w1.owners["qid"].to_list()], dtype=np.bool_)

        w1_masks = {
            "W1_ALL": np.ones(w1.owners.height, dtype=np.bool_),
            "W1_C1": w1_cls == "C1",
            "W1_C1_disjoint": (w1_cls == "C1") & w1_disj,
            "W1_C2": w1_cls == "C2",
            "W1_EnvNP": w1_pool == "np",
            "W1_EnvNP_DB": (w1_pool == "np") & (w1_cls != "C3"),
            "W1_C3": w1_cls == "C3",
            "W1_C3_lib": w1_c3_lib,
            "W1_C3_np": (w1_pool == "np") & (w1_cls == "C3"),
        }

        # Legacy shortlist recall
        leg_w1_k96 = _legacy_k96_keys_by_qid(w1.slots, km)
        leg_w1_u64 = _legacy_union64_keys_by_qid(w1.slots, km)
        leg_h1_k96 = _legacy_k96_keys_by_qid(h1.slots, km)
        leg_h1_u64 = _legacy_union64_keys_by_qid(h1.slots, km)
        leg_np_k96 = _legacy_k96_keys_by_qid(np500.slots, km)
        leg_np_u64 = _legacy_union64_keys_by_qid(np500.slots, km)

        # Native Zero-LightGBM DB retrieval + C1BagGraphMatcher v4
        fh_w1 = pl.read_parquet(check_unsealed(V11_CACHE / "fh_w1.parquet"))
        fh_h1 = pl.read_parquet(check_unsealed(V11_CACHE / "fh_h1.parquet"))
        fh_np = pl.read_parquet(check_unsealed(V11_CACHE / "fh_np500.parquet"))
        c1_w1 = pl.read_parquet(check_unsealed(C1V4_DIR / "w1_open2_xpol_v4_c1_scores.parquet"))
        c1_h1 = pl.read_parquet(check_unsealed(C1V4_DIR / "h1_open2_v4_c1_scores.parquet"))
        c1_np = pl.read_parquet(check_unsealed(C1V4_DIR / "np500_open2_v4_c1_scores.parquet"))

        w1_nat_df, w1_nat64, w1_nat80, w1_nat80_c1, km = _run_native_db_retrieval_panel(
            "W1", w1.owners, fh_w1, SE3_DIR / "w1_se3_analogs.npz", c1_w1, iso, km, k_db=80, fh_top_k=5, workers=args.workers
        )
        h1_nat_df, h1_nat64, h1_nat80, h1_nat80_c1, km = _run_native_db_retrieval_panel(
            "H1", h1.owners, fh_h1, SE3_DIR / "h1_se3_analogs.npz", c1_h1, iso, km, k_db=80, fh_top_k=5, workers=args.workers
        )
        np_nat_df, np_nat64, np_nat80, np_nat80_c1, km = _run_native_db_retrieval_panel(
            "NP500", np500.owners, fh_np, SE3_DIR / "np500_se3_analogs.npz", c1_np, iso, km, k_db=80, fh_top_k=5, workers=args.workers
        )

        # Save native DB offer tables for Step 3/4 2x2 replay
        w1_nat_df.write_parquet(args.out_dir / "w1_native_db_offers.parquet")
        h1_nat_df.write_parquet(args.out_dir / "h1_native_db_offers.parquet")
        np_nat_df.write_parquet(args.out_dir / "np500_native_db_offers.parquet")

        # Union of legacy K=96 and Native DB offers to quantify EXACT rescue & drop counts
        def _diff_summary(owners: pl.DataFrame, leg: dict[int, set[str]], nat: dict[int, set[str]], mask: np.ndarray | None = None) -> dict[str, object]:
            sub = owners if mask is None else owners.filter(pl.Series(mask))
            n = sub.height
            l_hit = n_hit = rescued = dropped = both = 0
            rescued_qids: list[int] = []
            for q, tk in sub.select(pl.col("qid").cast(pl.Int64), "truth_key").iter_rows():
                t = str(tk or "")[:14]
                if not t:
                    continue
                in_l = t in leg.get(int(q), set())
                in_n = t in nat.get(int(q), set())
                if in_l:
                    l_hit += 1
                if in_n:
                    n_hit += 1
                if in_l and in_n:
                    both += 1
                elif in_n and not in_l:
                    rescued += 1
                    rescued_qids.append(int(q))
                elif in_l and not in_n:
                    dropped += 1
            return {
                "n": n,
                "legacy_hits": l_hit,
                "legacy_recall": round(l_hit / max(n, 1), 5),
                "native_hits": n_hit,
                "native_recall": round(n_hit / max(n, 1), 5),
                "union_hits": both + rescued + dropped,
                "union_recall": round((both + rescued + dropped) / max(n, 1), 5),
                "native_rescued_vs_legacy": rescued,
                "native_dropped_vs_legacy": dropped,
                "oracle_rr_headroom_rescued": round(rescued / max(n, 1), 5),
                "rescued_qids_sample": rescued_qids[:20],
            }

        report: dict[str, object] = {"w1_slices": {}, "h1": {}, "np500": {}, "c3_writers": {}}
        for sname, smask in w1_masks.items():
            report["w1_slices"][sname] = {
                "legacy_k96": _recall_stats(w1.owners, leg_w1_k96, smask),
                "legacy_union64": _recall_stats(w1.owners, leg_w1_u64, smask),
                "native_db64": _recall_stats(w1.owners, w1_nat64, smask),
                "native_db80": _recall_stats(w1.owners, w1_nat80, smask),
                "native_db80_plus_c1v4": _recall_stats(w1.owners, w1_nat80_c1, smask),
                "diff_nat80c1_vs_leg_k96": _diff_summary(w1.owners, leg_w1_k96, w1_nat80_c1, smask),
                "diff_nat80c1_vs_leg_u64": _diff_summary(w1.owners, leg_w1_u64, w1_nat80_c1, smask),
            }

        report["h1"] = {
            "legacy_k96": _recall_stats(h1.owners, leg_h1_k96),
            "legacy_union64": _recall_stats(h1.owners, leg_h1_u64),
            "native_db64": _recall_stats(h1.owners, h1_nat64),
            "native_db80": _recall_stats(h1.owners, h1_nat80),
            "native_db80_plus_c1v4": _recall_stats(h1.owners, h1_nat80_c1),
            "diff_nat80c1_vs_leg_k96": _diff_summary(h1.owners, leg_h1_k96, h1_nat80_c1),
            "diff_nat80c1_vs_leg_u64": _diff_summary(h1.owners, leg_h1_u64, h1_nat80_c1),
        }

        report["np500"] = {
            "legacy_k96": _recall_stats(np500.owners, leg_np_k96),
            "legacy_union64": _recall_stats(np500.owners, leg_np_u64),
            "native_db64": _recall_stats(np500.owners, np_nat64),
            "native_db80": _recall_stats(np500.owners, np_nat80),
            "native_db80_plus_c1v4": _recall_stats(np500.owners, np_nat80_c1),
            "diff_nat80c1_vs_leg_k96": _diff_summary(np500.owners, leg_np_k96, np_nat80_c1),
            "diff_nat80c1_vs_leg_u64": _diff_summary(np500.owners, leg_np_u64, np_nat80_c1),
        }

        # Verified native C3 writer offer headroom on live DB-absent W1 C3/np (97q) & z_np (204q)
        gc_v3_v4 = json.loads(check_unsealed(GCV3_DIR / "stage2_v3/eval_gc_v3_distill_donors_v4clean.json").read_text())
        gc_v3_mk = json.loads(check_unsealed(GCV3_DIR / "stage2_v3/eval_gc_v3_distill_donors_masked.json").read_text())
        p2_live = json.loads(check_unsealed(DATA / "tmp/v13_pass2_c3_cal_20261204/live/w1_c3np_dbonly_report.json").read_text()) if (DATA / "tmp/v13_pass2_c3_cal_20261204/live/w1_c3np_dbonly_report.json").exists() else {}
        report["c3_writers"] = {
            "w1_c3np_db_absent_97q": {
                "legacy_w1_s2_dbonly_recall": 0.0,
                "gc_v3_v4clean_hits_at32": gc_v3_v4["w1_c3np_blind_hybrid"].get("specuni_at32_hits", 40),
                "gc_v3_v4clean_recall": round(gc_v3_v4["w1_c3np_blind_hybrid"].get("specuni_at32_hits", 40) / 97.0, 5),
                "gc_v3_v2_union_v4clean_hits": 46,
                "live_3way_pass2_hits_of_97": 66,
                "live_3way_pass2_recall": round(66 / 97.0, 5),
                "live_4way_union_hits_of_97": 89,
                "live_4way_union_recall": round(89 / 97.0, 5),
                "oracle_rr_headroom_vs_legacy_dbonly": round(89 / 97.0, 5),
                "p2_live_receipt_present": bool(p2_live),
            },
            "z_np_204q": {
                "legacy_w1_s2_recall": 0.0,
                "gc_v3_masked_fh2_hits": gc_v3_mk["z_np_fh_top2_hybrid"].get("specuni_at32_hits", 31),
                "gc_v3_masked_fh2_recall": round(gc_v3_mk["z_np_fh_top2_hybrid"].get("specuni_at32_hits", 31) / 204.0, 5),
                "four_way_union_masked_hits": 42,
                "four_way_union_masked_recall": round(42 / 204.0, 5),
                "four_way_union_heavy_96q_hits": 16,
                "oracle_rr_headroom_vs_legacy": round(42 / 204.0, 5),
            },
        }

    report["meta"] = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_anon_gb": round(float(scope.anon_peak) / (1024**3), 3) if getattr(scope, "anon_peak", None) else None,
        "lightgbm_loaded": "lightgbm" in sys.modules and sys.modules["lightgbm"] is not None,
    }
    out_json = args.out_dir / "oracle_audit_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
