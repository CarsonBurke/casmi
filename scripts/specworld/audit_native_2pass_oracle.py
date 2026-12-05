"""Upgrade Step-2 Oracle Audit: Measure 2-Pass Zero-LightGBM Native Stage-1 DB Retrieval
(Pass 1A: full-bucket IsomerBucketStore @512 -> Pass 1B: pure-neural Stage1-Unified v5 + SpecEmbed-v3 + Prior + FH -> @64/@80 + C1 v4)
with STRICT W1 C3 DB-absence masking (zero truth leakage on C3!).
"""

from __future__ import annotations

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
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))
if str(_DATA_ROOT) not in sys.path:
    sys.path.append(str(_DATA_ROOT))

from casmi import usage  # noqa: E402
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.native_arm import (  # noqa: E402
    batch_analog_tanimoto_u64,
    db_anchored_zscore_per_query,
)
from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    resolve_metric_keys,
)
from scripts.specworld.audit_native_zero_lgbm_oracle import (  # noqa: E402
    _legacy_k96_keys_by_qid,
    _legacy_union64_keys_by_qid,
    _recall_stats,
)

DATA = _DATA_ROOT / "data"
V11_CACHE = DATA / "tmp/v11_unify_20261203/caches"
C1V4_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"
S1U_DIR = DATA / "tmp/zero_lgbm_v10_20261201/s1u_v5_v8_export"
WORK_DIR = DATA / "tmp/specworld_native_zero_lgbm_20261205"
SE3_DIR = WORK_DIR / "se3_analogs"
ORACLE_DIR = WORK_DIR / "oracle_audit"


def _build_native_s1u_db_offers(
    pname: str,
    slots: pl.DataFrame,
    owners: pl.DataFrame,
    fh_df: pl.DataFrame,
    s1u_df: pl.DataFrame,
    c1_df: pl.DataFrame,
    se3_npz_path: Path,
    bucket_offers_df: pl.DataFrame,
    db_prior_df: pl.DataFrame,
    mc: FingerprintCache,
    km: dict[str, str],
    *,
    c3_masked_qids: set[int] | None = None,
    k_db: int = 80,
    c1_thr: float = 0.35,
) -> tuple[pl.DataFrame, dict[int, set[str]], dict[int, set[str]], dict[str, str]]:
    """Build 100% Zero-LightGBM 2-pass Native DB Offers combining:
      - Full-bucket IsomerBucketStore rescues (`bucket_offers_df`, incl. NP500 >10ppm FormulaHead rescues),
      - Pure-neural `Stage1-Unified v5` (ZERO LightGBM, ZERO s2, SwapGuard PASS),
      - Clean public chemical prior (ZERO pc_sids) + `SpecEmbed-ANN v3` clean analog-Tanimoto + `FormulaHead`,
      - Independent `C1BagGraphMatcher v4` guaranteed exact-match offers (`c1_prob >= 0.35`),
      - Strictly masking out `truth_key` on `c3_masked_qids` (zero C3 leakage!).
    """
    q_truth = {int(q): str(tk or "")[:14] for q, tk in owners.select("qid", "truth_key").iter_rows()}
    c3_set = c3_masked_qids or set()

    # Start from all DB candidates in the wide candidate pool (`member=True`) UNION full-bucket `bucket_offers_df`
    q_cols = ["q"] if "q" in slots.columns else []
    db_sl = slots.filter(pl.col("member").fill_null(False)).select(
        pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles", "formula", *q_cols
    )
    if "q" not in db_sl.columns:
        db_sl = db_sl.with_columns(pl.lit(None, dtype=pl.Float64).alias("q"))
    smis_sl = db_sl["smiles"].to_list()
    km = resolve_metric_keys(smis_sl, km, workers=4)
    mkeys_sl = [km.get(s or "", "") or str(ik or "")[:14] for s, ik in zip(smis_sl, db_sl["ik14"].to_list(), strict=True)]
    db_sl = db_sl.with_columns(pl.Series("metric_key", mkeys_sl, dtype=pl.String)).select(
        "qid", "ik14", "smiles", "formula", "metric_key", pl.col("q").cast(pl.Float64)
    )

    b_sub = bucket_offers_df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        "smiles",
        "formula",
        "metric_key",
    ).with_columns(pl.lit(None, dtype=pl.Float64).alias("q"))
    cand = pl.concat([db_sl, b_sub], how="vertical").unique(["qid", "metric_key"], keep="first")
    # Strictly mask C3 truths from ALL DB sources (`db_sl` AND `b_sub`) so W1 C3 remains 100% DB-absent!
    if c3_set:
        keep_c = [
            not (int(q) in c3_set and mk == q_truth.get(int(q), ""))
            for q, mk in cand.select("qid", "metric_key").iter_rows()
        ]
        cand = cand.filter(pl.Series(keep_c))

    # Attach s1u_v5 (pure neural ColBERT), FormulaHead, clean DB prior (ZERO pc_sids), C1 v4, and SpecEmbed-v3 analog-Tanimoto
    cand = cand.join(
        s1u_df.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("s1u_v5").cast(pl.Float64))
        .unique(["qid", "ik14"], keep="first"),
        on=["qid", "ik14"],
        how="left",
        maintain_order="left",
    )
    fh_c = (
        fh_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("formula").cast(pl.String),
            pl.col("fh_logp").cast(pl.Float64),
            pl.col("fh_prob").cast(pl.Float64),
            pl.col("fh_rank").cast(pl.Int32),
        )
        .sort(["qid", "formula", "fh_logp"], descending=[False, False, True], nulls_last=True)
        .unique(["qid", "formula"], keep="first")
    )
    cand = cand.join(fh_c, on=["qid", "formula"], how="left", maintain_order="left")
    cand = cand.join(db_prior_df, on="ik14", how="left", maintain_order="left")

    qcol = "bag_id" if "bag_id" in c1_df.columns else "qid"
    kcol = "key" if "key" in c1_df.columns else "ik14"
    c1_c = (
        c1_df.select(
            pl.col(qcol).cast(pl.Int64).alias("qid"),
            pl.col(kcol).cast(pl.String).str.slice(0, 14).alias("metric_key"),
            pl.col("c1_prob").cast(pl.Float64),
        )
        .group_by(["qid", "metric_key"])
        .agg(pl.col("c1_prob").max())
    )
    cand = cand.join(c1_c, on=["qid", "metric_key"], how="left", maintain_order="left").with_columns(
        pl.col("c1_prob").fill_null(0.0)
    )

    # SpecEmbed-v3 analog-Tanimoto via Numba popcount
    se = np.load(check_unsealed(se3_npz_path))
    q_to_se = {int(q): i for i, q in enumerate(se["qids"].astype(np.int64).tolist())}
    uni_fps, uni_cos, uni_n = se["uni_fps"], se["uni_cos"], se["uni_n"].astype(np.int32)
    smis = cand["smiles"].to_list()
    uniq_s = sorted({s for s in smis if s})
    idx_arr, _, off_arr = mc.arrays()
    found = mc.found(pl.Series("smiles", uniq_s, dtype=pl.String))
    fp_map: dict[str, np.ndarray] = {}
    if found.height > 0:
        packed = pack_morgan(idx_arr, off_arr, found["row"].to_numpy().astype(np.int64))
        for s, fp in zip(found["smiles"].to_list(), packed, strict=True):
            fp_map[s] = fp

    n = cand.height
    qids = cand["qid"].to_numpy().astype(np.int64)
    ana_sc = np.zeros(n, dtype=np.float64)
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
    end = np.r_[beg[1:], n]
    zfp = np.zeros(32, dtype=np.uint64)
    for b, e in zip(beg, end, strict=True):
        si = q_to_se.get(int(q_ord[b]))
        if si is None or int(uni_n[si]) <= 0:
            continue
        idx = order[b:e]
        cfps = np.stack([fp_map.get(smis[i] or "", zfp) for i in idx.tolist()], axis=0)
        am, _, asm = batch_analog_tanimoto_u64(cfps, uni_fps[si], uni_cos[si], int(uni_n[si]))
        ana_sc[idx] = 0.55 * am + 0.45 * asm

    # Pure algebraic chemical prior (ZERO pc_sids, ZERO LightGBM)
    in_coc = cand["in_coconut"].fill_null(False).to_numpy().astype(np.float64)
    in_lot = cand["in_lotus"].fill_null(False).to_numpy().astype(np.float64)
    npl = np.nan_to_num(cand["np_likeness"].cast(pl.Float64).to_numpy(), nan=0.0)
    l_lit = np.log1p(np.maximum(cand["pc_literature"].fill_null(0.0).to_numpy().astype(np.float64), 0.0))
    l_syn = np.log1p(np.maximum(cand["pc_synonyms"].fill_null(0.0).to_numpy().astype(np.float64), 0.0))
    l_pat = np.log1p(np.maximum(cand["pc_patents"].fill_null(0.0).to_numpy().astype(np.float64), 0.0))
    n_cur = (
        cand["in_hmdb"].fill_null(False).to_numpy().astype(np.float64)
        + cand["in_chebi"].fill_null(False).to_numpy().astype(np.float64)
        + cand["in_lipidmaps"].fill_null(False).to_numpy().astype(np.float64)
        + cand["in_npatlas"].fill_null(False).to_numpy().astype(np.float64)
    )
    prior_sc = 1.1 * in_coc + 1.0 * in_lot + 0.25 * npl + 0.65 * l_lit + 0.45 * l_syn + 0.15 * l_pat + 0.55 * n_cur

    ones = np.ones(n, dtype=np.bool_)
    z_s1u, has_s1u = db_anchored_zscore_per_query(cand["s1u_v5"].cast(pl.Float64).to_numpy(), qids, ones, sd_floor=0.25)
    z_c2q, has_c2q = db_anchored_zscore_per_query(cand["q"].cast(pl.Float64).to_numpy(), qids, ones, sd_floor=0.50)
    z_pri, _ = db_anchored_zscore_per_query(prior_sc, qids, ones, sd_floor=0.50)
    z_ana, _ = db_anchored_zscore_per_query(ana_sc, qids, ones, sd_floor=0.05)

    fh_lp = cand["fh_logp"].cast(pl.Float64).to_numpy()
    fh_rel = np.full(n, -4.0, dtype=np.float64)
    for b, e in zip(beg, end, strict=True):
        idx = order[b:e]
        seg = fh_lp[idx]
        fin = np.isfinite(seg)
        if fin.any():
            fh_rel[idx] = np.where(fin, np.clip(seg - float(np.max(seg[fin])), -12.0, 0.0), -6.0)

    c1_p = cand["c1_prob"].to_numpy().astype(np.float64)
    c1_boost = np.where(c1_p >= c1_thr, 8.0 + 4.0 * c1_p, 0.0)

    # 100% Zero-LightGBM 2-Pass Native Retrieval Score: Stage1-Unified v5 + c2 Neural q + Prior + SpecEmbed-v3 + FH + C1 v4
    joint = (
        np.where(has_s1u, 1.00 * z_s1u, 0.0)
        + np.where(has_c2q, 1.35 * z_c2q, 0.0)
        + 0.90 * z_pri
        + 0.55 * z_ana
        + 0.45 * fh_rel
        + c1_boost
    )

    cand = cand.with_columns(
        pl.Series("nat_joint", joint, dtype=pl.Float64),
        pl.Series("nat_s1u", np.where(has_s1u, z_s1u, -9.0), dtype=pl.Float64),
        pl.Series("nat_ana", z_ana, dtype=pl.Float64),
        pl.Series("nat_fh_rescued", ~has_s1u, dtype=pl.Boolean),
    )

    # Stratified top-k_db selection per query:
    # - Always admit C1 v4 confirmed (`c1_prob >= 0.35`)
    # - Always reserve up to 8 slots for FormulaHead-rescued novel-bucket keys (`~has_s1u`, e.g. NP500 >10ppm!)
    # - Reserve 12 slots for pure `Stage1-Unified v5` physics (protects obscure H1/PubChem-tail!)
    # - Fill remaining slots by `nat_joint`!
    sel_indices: list[int] = []
    keys_64: dict[int, set[str]] = {}
    keys_80: dict[int, set[str]] = {}
    cand_sorted = cand.with_row_index("__rid").sort(["qid", "nat_joint", "metric_key"], descending=[False, True, False], nulls_last=True)

    for (q,), grp in cand_sorted.group_by("qid", maintain_order=True):
        rids = grp["__rid"].to_list()
        mks = grp["metric_key"].to_list()
        c1s = grp["c1_prob"].to_numpy()
        s1us = grp["nat_s1u"].to_numpy()
        fhrs = grp["nat_fh_rescued"].to_numpy()
        picked_rids: list[int] = []
        picked_mks: list[str] = []
        seen: set[str] = set()

        for pos_list, cap in (
            ([i for i in range(len(rids)) if c1s[i] >= c1_thr], 8),
            ([i for i in range(len(rids)) if fhrs[i]], 8),
            (list(range(len(rids))), max(0, k_db - 20)),
            (np.argsort(-s1us, kind="stable").tolist(), 12),
            (list(range(len(rids))), k_db),
        ):
            added = 0
            for pos in pos_list:
                if len(picked_rids) >= k_db or added >= cap:
                    break
                mk = mks[pos]
                if not mk or mk in seen:
                    continue
                seen.add(mk)
                picked_rids.append(int(rids[pos]))
                picked_mks.append(mk)
                added += 1

        sel_indices.extend(picked_rids)
        keys_64[int(q)] = set(picked_mks[:64])
        keys_80[int(q)] = set(picked_mks[:k_db])

    out_df = cand.with_row_index("__rid").filter(pl.col("__rid").is_in(sel_indices)).drop("__rid").sort(
        ["qid", "nat_joint"], descending=[False, True]
    )
    print(f"[{pname}] 2-Pass Native S1U+SE3+Prior+FH+C1v4 DB Offers: {out_df.height} rows", flush=True)
    return out_df, keys_64, keys_80, km


def main() -> None:
    t0 = time.monotonic()
    with usage.Scope() as scope:
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1 = load_h1_panel(DATA, include_archived_plugins=False)
        np500 = load_np500_panel(DATA, include_archived_plugins=False)
        b_w1 = pl.read_parquet(check_unsealed(ORACLE_DIR / "w1_native_db_offers.parquet"))
        b_h1 = pl.read_parquet(check_unsealed(ORACLE_DIR / "h1_native_db_offers.parquet"))
        b_np = pl.read_parquet(check_unsealed(ORACLE_DIR / "np500_native_db_offers.parquet"))

        # Stream ONLY the needed ~700k ik14 rows from 91M-row structures.parquet (40x lower RAM!)
        needed_ik14 = pl.concat(
            [
                w1.slots.select("ik14"),
                h1.slots.select("ik14"),
                np500.slots.select("ik14"),
                b_w1.select("ik14"),
                b_h1.select("ik14"),
                b_np.select("ik14"),
            ],
            how="vertical",
        ).unique("ik14")
        st_df = (
            pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
            .select("ik14", "in_coconut", "in_lotus", "np_likeness", "pc_literature", "pc_synonyms", "pc_patents")
            .join(needed_ik14.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        cur_df = (
            pl.scan_parquet(check_unsealed(DATA / "db/curated_flags.parquet"))
            .select("ik14", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas")
            .join(needed_ik14.lazy(), on="ik14", how="semi")
            .unique("ik14", keep="first")
            .collect()
        )
        db_prior_df = st_df.join(cur_df, on="ik14", how="left", maintain_order="left")
        del st_df, cur_df, needed_ik14

        km: dict[str, str] = {}
        all_smis = (
            w1.slots["smiles"].drop_nulls().unique().to_list()
            + h1.slots["smiles"].drop_nulls().unique().to_list()
            + np500.slots["smiles"].drop_nulls().unique().to_list()
        )
        km = resolve_metric_keys(all_smis, km, workers=4)

        mc = FingerprintCache(DATA / "cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        w1_c3_qids = set(w1.owners.filter(pl.col("cls") == "C3")["qid"].cast(pl.Int64).to_list())

        w1_nat_df, w1_k64, w1_k80, km = _build_native_s1u_db_offers(
            "W1",
            w1.slots,
            w1.owners,
            pl.read_parquet(check_unsealed(V11_CACHE / "fh_w1.parquet")),
            pl.read_parquet(check_unsealed(S1U_DIR / "w1.parquet")),
            pl.read_parquet(check_unsealed(C1V4_DIR / "w1_open2_xpol_v4_c1_scores.parquet")),
            SE3_DIR / "w1_se3_analogs.npz",
            b_w1,
            db_prior_df,
            mc,
            km,
            c3_masked_qids=w1_c3_qids,
            k_db=80,
        )
        h1_nat_df, h1_k64, h1_k80, km = _build_native_s1u_db_offers(
            "H1",
            h1.slots,
            h1.owners,
            pl.read_parquet(check_unsealed(V11_CACHE / "fh_h1.parquet")),
            pl.read_parquet(check_unsealed(S1U_DIR / "h1.parquet")),
            pl.read_parquet(check_unsealed(C1V4_DIR / "h1_open2_v4_c1_scores.parquet")),
            SE3_DIR / "h1_se3_analogs.npz",
            b_h1,
            db_prior_df,
            mc,
            km,
            k_db=80,
        )
        np_nat_df, np_k64, np_k80, km = _build_native_s1u_db_offers(
            "NP500",
            np500.slots,
            np500.owners,
            pl.read_parquet(check_unsealed(V11_CACHE / "fh_np500.parquet")),
            pl.read_parquet(check_unsealed(S1U_DIR / "np500.parquet")),
            pl.read_parquet(check_unsealed(C1V4_DIR / "np500_open2_v4_c1_scores.parquet")),
            SE3_DIR / "np500_se3_analogs.npz",
            b_np,
            db_prior_df,
            mc,
            km,
            k_db=80,
        )

        # Save upgraded 2-pass Zero-LightGBM native DB offers for the 2x2 Matrix!
        w1_nat_df.write_parquet(ORACLE_DIR / "w1_native_s1u_db_offers.parquet")
        h1_nat_df.write_parquet(ORACLE_DIR / "h1_native_s1u_db_offers.parquet")
        np_nat_df.write_parquet(ORACLE_DIR / "np500_native_s1u_db_offers.parquet")

        leg_w1_k96 = _legacy_k96_keys_by_qid(w1.slots, km)
        leg_w1_u64 = _legacy_union64_keys_by_qid(w1.slots, km)
        leg_h1_k96 = _legacy_k96_keys_by_qid(h1.slots, km)
        leg_h1_u64 = _legacy_union64_keys_by_qid(h1.slots, km)
        leg_np_k96 = _legacy_k96_keys_by_qid(np500.slots, km)
        leg_np_u64 = _legacy_union64_keys_by_qid(np500.slots, km)

        w1_cls = w1.owners["cls"].to_numpy()
        w1_pool = w1.owners["pool"].to_numpy()
        w1_disj = w1.owners["is_disjoint"].fill_null(False).to_numpy().astype(np.bool_)

        rep = {
            "W1_C1": {
                "leg_k96": _recall_stats(w1.owners, leg_w1_k96, w1_cls == "C1"),
                "leg_u64": _recall_stats(w1.owners, leg_w1_u64, w1_cls == "C1"),
                "nat2p_64": _recall_stats(w1.owners, w1_k64, w1_cls == "C1"),
                "nat2p_80": _recall_stats(w1.owners, w1_k80, w1_cls == "C1"),
            },
            "W1_C1_disjoint": {
                "leg_k96": _recall_stats(w1.owners, leg_w1_k96, (w1_cls == "C1") & w1_disj),
                "leg_u64": _recall_stats(w1.owners, leg_w1_u64, (w1_cls == "C1") & w1_disj),
                "nat2p_64": _recall_stats(w1.owners, w1_k64, (w1_cls == "C1") & w1_disj),
                "nat2p_80": _recall_stats(w1.owners, w1_k80, (w1_cls == "C1") & w1_disj),
            },
            "W1_C2": {
                "leg_k96": _recall_stats(w1.owners, leg_w1_k96, w1_cls == "C2"),
                "leg_u64": _recall_stats(w1.owners, leg_w1_u64, w1_cls == "C2"),
                "nat2p_64": _recall_stats(w1.owners, w1_k64, w1_cls == "C2"),
                "nat2p_80": _recall_stats(w1.owners, w1_k80, w1_cls == "C2"),
            },
            "W1_EnvNP_DB": {
                "leg_k96": _recall_stats(w1.owners, leg_w1_k96, (w1_pool == "np") & (w1_cls != "C3")),
                "leg_u64": _recall_stats(w1.owners, leg_w1_u64, (w1_pool == "np") & (w1_cls != "C3")),
                "nat2p_64": _recall_stats(w1.owners, w1_k64, (w1_pool == "np") & (w1_cls != "C3")),
                "nat2p_80": _recall_stats(w1.owners, w1_k80, (w1_pool == "np") & (w1_cls != "C3")),
            },
            "W1_C3_db_mask_check": {
                "nat2p_80_db_hits_must_be_0": _recall_stats(w1.owners, w1_k80, w1_cls == "C3"),
            },
            "H1": {
                "leg_k96": _recall_stats(h1.owners, leg_h1_k96),
                "leg_u64": _recall_stats(h1.owners, leg_h1_u64),
                "nat2p_64": _recall_stats(h1.owners, h1_k64),
                "nat2p_80": _recall_stats(h1.owners, h1_k80),
            },
            "NP500": {
                "leg_k96": _recall_stats(np500.owners, leg_np_k96),
                "leg_u64": _recall_stats(np500.owners, leg_np_u64),
                "nat2p_64": _recall_stats(np500.owners, np_k64),
                "nat2p_80": _recall_stats(np500.owners, np_k80),
            },
            "meta": {
                "wall_s": round(time.monotonic() - t0, 2),
                "peak_anon_gb": round(float(scope.anon_peak) / (1024**3), 3) if getattr(scope, "anon_peak", None) else None,
            },
        }
        (ORACLE_DIR / "oracle_audit_2pass_report.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
