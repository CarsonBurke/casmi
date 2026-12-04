"""Step 1 (CPU): Extract exact v11-Unify Top-8 finalists across W1 EnvNP_250, H1, NP500, and SwapGuard,
enumerate & verify exact metric_key-equivalent neutral tautomers (max_tautomers=4, RDKit ScoreTautomer sorted),
report prevalence diagnostics, and pack expanded Top-8 graphs for GPU scoring.

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.chem import metric_keys, tautomer_enumerator  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import load_bundle  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    EnginePlugin,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
)
from casmi.v10_native.serve import pack_v10_native_candidates  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    _attach_fh_and_specuni,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _score_with_bundle,
    _v11_plugins,
)

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
V11_CACHE_DIR = check_unsealed(DATA / "tmp/v11_unify_20261203/caches")
V11_BUNDLE_PATH = check_unsealed(DATA / "tmp/v11_unify_20261203/fit_eval/bundle_cf_e2ev2_v28_hyb_d90.json")
OUT_DIR = check_unsealed(DATA / "tmp/top8_tautomer_stepped_ce_20261203")


def _enum_tautomers_chunk(args: tuple[list[str], int]) -> list[list[tuple[str, float, bool]]]:
    """Enumerate up to `enum_cap` RDKit neutral tautomers with same formula & formal charge."""
    smiles_list, enum_cap = args
    RDLogger.DisableLog("rdApp.*")
    enum = tautomer_enumerator(enum_cap)
    out: list[list[tuple[str, float, bool]]] = []
    for smi in smiles_list:
        if not smi:
            out.append([])
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append([])
            continue
        can_orig_flat = Chem.MolToSmiles(mol, isomericSmiles=False)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        charge = Chem.GetFormalCharge(mol)
        orig_score = float(enum.ScoreTautomer(mol))

        # Enumerate tautomers; keep exact formula & formal charge, dedupe by stereo-free canonical SMILES
        # (Wait: Forward-v5 & SpecUni graph encoders ignore stereo; keep stereo-free canonical forms
        # so we don't waste tautomer slots on identical 2D graphs!)
        alts: dict[str, tuple[str, float]] = {}
        try:
            forms = list(enum.Enumerate(mol))
        except Exception:
            forms = []
        for form in forms:
            try:
                if Chem.GetFormalCharge(form) != charge:
                    continue
                if rdMolDescriptors.CalcMolFormula(form) != formula:
                    continue
                flat = Chem.MolToSmiles(form, isomericSmiles=False)
                if flat == can_orig_flat:
                    continue
                sc = float(enum.ScoreTautomer(form))
                prev = alts.get(flat)
                if prev is None or sc > prev[1]:
                    alts[flat] = (flat, sc)
            except Exception:
                continue

        # Original literal drawing first (taut_idx=0), then top-scoring distinct 2D tautomers
        ordered = [(smi, orig_score, True)]
        for flat_smi, sc in sorted(alts.values(), key=lambda kv: (-kv[1], kv[0])):
            ordered.append((flat_smi, sc, False))
        out.append(ordered)
    return out


def enumerate_and_verify_tautomers(
    unique_smiles: list[str],
    *,
    max_tautomers: int = 4,
    enum_cap: int = 16,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict]:
    """Enumerate up to `max_tautomers` (including original) and strictly verify exact metric_key equality."""
    t0 = time.monotonic()
    # 1. Exact metric keys for originals
    orig_keys = metric_keys(unique_smiles, workers)
    orig_key_map = dict(zip(unique_smiles, orig_keys, strict=True))

    # 2. Enumerate candidate tautomers in parallel
    chunk_sz = max(32, (len(unique_smiles) + workers * 4 - 1) // (workers * 4))
    chunks = [(unique_smiles[i : i + chunk_sz], enum_cap) for i in range(0, len(unique_smiles), chunk_sz)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver")) as pool:
        enum_results = [item for block in pool.map(_enum_tautomers_chunk, chunks) for item in block]
    t_enum = time.monotonic() - t0

    # 3. Collect all alternate SMILES that need exact metric_key verification
    alt_set: set[str] = set()
    for _orig_smi, cands in zip(unique_smiles, enum_results, strict=True):
        # Verify up to max_tautomers + 4 candidates so even if 1 fails exact metric_key we can fill up to max_tautomers
        for smi, _, is_orig in cands[: max_tautomers + 4]:
            if not is_orig:
                alt_set.add(smi)
    alt_list = sorted(alt_set)
    t_v0 = time.monotonic()
    alt_keys = metric_keys(alt_list, workers) if alt_list else []
    alt_key_map = dict(zip(alt_list, alt_keys, strict=True))
    t_verify = time.monotonic() - t_v0

    # 4. Assemble verified exact-metric-key tautomer table
    rows_orig: list[str] = []
    rows_mkey: list[str] = []
    rows_taut_idx: list[int] = []
    rows_taut_smi: list[str] = []
    rows_taut_sc: list[float] = []
    rows_n_taut: list[int] = []
    n_rejected_mkey = 0

    for orig_smi, cands in zip(unique_smiles, enum_results, strict=True):
        okey = orig_key_map.get(orig_smi, "")
        kept: list[tuple[str, float]] = []
        if not cands:
            kept.append((orig_smi, 0.0))
        else:
            # Always keep original as taut_idx=0
            kept.append((orig_smi, cands[0][1]))
            for smi, sc, is_orig in cands[1:]:
                if is_orig:
                    continue
                if len(kept) >= max_tautomers:
                    break
                akey = alt_key_map.get(smi, "")
                if okey and akey == okey:
                    kept.append((smi, sc))
                else:
                    n_rejected_mkey += 1
        nt = len(kept)
        for ti, (tsmi, tsc) in enumerate(kept):
            rows_orig.append(orig_smi)
            rows_mkey.append(okey)
            rows_taut_idx.append(ti)
            rows_taut_smi.append(tsmi)
            rows_taut_sc.append(tsc)
            rows_n_taut.append(nt)

    df = pl.DataFrame(
        {
            "orig_smiles": rows_orig,
            "mkey": rows_mkey,
            "taut_idx": pl.Series(rows_taut_idx, dtype=pl.Int32),
            "taut_smiles": rows_taut_smi,
            "rdkit_taut_score": pl.Series(rows_taut_sc, dtype=pl.Float64),
            "n_tautomers": pl.Series(rows_n_taut, dtype=pl.Int32),
        }
    )
    stats = {
        "n_unique_orig": len(unique_smiles),
        "n_alt_checked": len(alt_list),
        "n_alt_rejected_mkey": n_rejected_mkey,
        "n_verified_rows": df.height,
        "n_unique_taut_smiles": int(df["taut_smiles"].n_unique()),
        "enum_s": round(t_enum, 2),
        "verify_s": round(t_verify, 2),
    }
    return df, stats


def _extract_top_k_distinct(
    slots: pl.DataFrame,
    scores: np.ndarray,
    owners: pl.DataFrame,
    *,
    k_top: int = 8,
    k_save: int = 25,
    workers: int = 4,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Rank panel by `scores`, deduplicate by exact metric_key on Top-k_save, and return (top_k, top_save, stats)."""
    df = slots.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("smiles").cast(pl.String),
        pl.col("formula").cast(pl.String) if "formula" in slots.columns else pl.lit("").alias("formula"),
    ).with_columns(pl.Series("v11_score", np.asarray(scores, dtype=np.float64)).fill_nan(None))

    # Take top 40 per qid before exact metric_key dedup (plenty of headroom for duplicate tautomers)
    cand = (
        df.filter(pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_chars() > 0))
        .sort(["qid", "v11_score", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(40)
    )
    uniq_smi = cand["smiles"].unique().to_list()
    mk_map = dict(zip(uniq_smi, metric_keys(uniq_smi, workers), strict=True))
    cand = (
        cand.with_columns(
            pl.col("smiles").replace_strict(mk_map, default=pl.col("ik14")).alias("mkey")
        )
        .unique(["qid", "mkey"], keep="first", maintain_order=True)
        .sort(["qid", "v11_score", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("v11_rank"))
    )
    # Attach truth flag by exact truth_key
    own_t = owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String))
    cand = cand.join(own_t, on="qid", how="left", maintain_order="left").with_columns(
        (pl.col("mkey") == pl.col("truth_key")).fill_null(False).alias("is_true")
    )

    top_save = cand.filter(pl.col("v11_rank") <= k_save)
    top_k = cand.filter(pl.col("v11_rank") <= k_top)

    # Compute exact MRR@25 and Top-8 recall
    n_q = int(owners.height)
    hit25 = top_save.filter("is_true").group_by("qid").agg(pl.col("v11_rank").min().alias("rk"))
    hit8 = top_k.filter("is_true").group_by("qid").agg(pl.col("v11_rank").min().alias("rk"))
    mrr25 = float((1.0 / hit25["rk"].to_numpy()).sum() / max(1, n_q)) if hit25.height else 0.0
    mrr8 = float((1.0 / hit8["rk"].to_numpy()).sum() / max(1, n_q)) if hit8.height else 0.0
    stats = {
        "n_queries": n_q,
        "top8_rows": int(top_k.height),
        "top25_rows": int(top_save.height),
        "v11_mrr25": round(mrr25, 5),
        "v11_mrr8": round(mrr8, 5),
        "truth_in_top8": int(hit8.height),
        "truth_in_top8_frac": round(hit8.height / max(1, n_q), 4),
        "truth_in_top25": int(hit25.height),
    }
    return top_k, top_save, stats


def _prevalence_stats(top8_df: pl.DataFrame, taut_df: pl.DataFrame) -> dict:
    """Summarize tautomer multiplicity across Top-8 finalists and queries."""
    per_smi = taut_df.select("orig_smiles", "n_tautomers").unique("orig_smiles")
    j = top8_df.join(per_smi, left_on="smiles", right_on="orig_smiles", how="left").with_columns(
        pl.col("n_tautomers").fill_null(1)
    )
    nt = j["n_tautomers"].to_numpy()
    q_any = j.group_by("qid").agg((pl.col("n_tautomers") >= 2).any().alias("has_multi"))
    t_rows = j.filter("is_true")
    dist = {int(k): int((nt == k).sum()) for k in (1, 2, 3, 4)}
    return {
        "n_queries": int(q_any.height),
        "n_finalists": int(j.height),
        "finalists_ge2_frac": round(float((nt >= 2).mean()), 4) if j.height else 0.0,
        "queries_ge2_frac": round(float(q_any["has_multi"].mean()), 4) if q_any.height else 0.0,
        "mean_tautomers": round(float(nt.mean()), 3) if j.height else 1.0,
        "dist": dist,
        "truth_in_top8_ge2_frac": round(float((t_rows["n_tautomers"].to_numpy() >= 2).mean()), 4)
        if t_rows.height
        else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--max-tautomers", type=int, default=4)
    ap.add_argument("--enum-cap", type=int, default=16)
    ap.add_argument("--workers", type=int, default=max(1, min(4, grant())))
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    with Scope() as scope:
        print(f"[prep] Loading v11-Unify bundle {V11_BUNDLE_PATH.name} (workers={args.workers})...", flush=True)
        bundle = load_bundle(V11_BUNDLE_PATH)
        sf_weights = slotfill.Weights.load(check_unsealed(DATA / bundle.slot_fill_weights_rel))
        v28_dir = V11_CACHE_DIR / "su1m_v28"

        # 1. Load W1 (filter to EnvNP_250), H1, NP500 with exact v11 plugins + FH + SpecUni 5m+v28
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(V11_CACHE_DIR, "w1"))
        envnp_owners = w1_base.owners.filter(pl.col("pool") == "np").sort("qid")
        envnp_qids = set(envnp_owners["qid"].to_list())
        w1_su = _load_specuni_panel_df(V11_CACHE_DIR, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        envnp_slots = _attach_fh_and_specuni(
            w1_base.slots.filter(pl.col("qid").is_in(list(envnp_qids))),
            V11_CACHE_DIR / "fh_w1.parquet",
            w1_su.filter(pl.col("qid").is_in(list(envnp_qids))),
        )
        sc_envnp, _, _ = _score_with_bundle(envnp_slots, bundle, sf_weights, use_e2e_p_absent=False)
        envnp_top8, envnp_top25, envnp_bstats = _extract_top_k_distinct(
            envnp_slots, sc_envnp, envnp_owners, k_top=8, k_save=25, workers=args.workers
        )
        print(f"[prep] W1 EnvNP_250: {envnp_bstats}", flush=True)

        # Also inspect W1 EnvNP_250 stepped-CE breakdown for Part 2!
        w1_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        envnp_q = w1_q.filter(pl.col("qid").is_in(list(envnp_qids))).sort("qid")
        stepped_qids: list[int] = []
        single_only_qids: list[int] = []
        n_stepped_scans = 0
        n_total_scans = 0
        for qid, sps in envnp_q.select("qid", "spectra").iter_rows():
            has_step = False
            for s in sps:
                n_total_scans += 1
                ce_row = w1_st.ce[int(s)]
                n_fin = int(np.sum(np.isfinite(ce_row) & (ce_row > 0)))
                if n_fin >= 2:
                    has_step = True
                    n_stepped_scans += 1
            if has_step:
                stepped_qids.append(int(qid))
            else:
                single_only_qids.append(int(qid))
        envnp_ce_meta = {
            "n_queries": int(envnp_q.height),
            "n_stepped_queries": len(stepped_qids),
            "n_single_only_queries": len(single_only_qids),
            "n_total_scans": n_total_scans,
            "n_stepped_scans": n_stepped_scans,
            "stepped_scan_frac": round(n_stepped_scans / max(1, n_total_scans), 4),
            "stepped_qids": stepped_qids,
        }
        print(
            f"[prep] W1 EnvNP_250 CE profile: {len(stepped_qids)}/{envnp_q.height} stepped queries, "
            f"{n_stepped_scans}/{n_total_scans} ({envnp_ce_meta['stepped_scan_frac']*100:.1f}%) stepped scans",
            flush=True,
        )

        # H1
        h1_base = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(V11_CACHE_DIR, "h1"))
        h1_su = _load_specuni_panel_df(V11_CACHE_DIR, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        h1_slots = _attach_fh_and_specuni(h1_base.slots, V11_CACHE_DIR / "fh_h1.parquet", h1_su)
        sc_h1, _, _ = _score_with_bundle(h1_slots, bundle, sf_weights, use_e2e_p_absent=False)
        h1_top8, h1_top25, h1_bstats = _extract_top_k_distinct(
            h1_slots, sc_h1, h1_base.owners, k_top=8, k_save=25, workers=args.workers
        )
        print(f"[prep] H1 154q: {h1_bstats}", flush=True)

        # NP500
        np_base = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(V11_CACHE_DIR, "np500"))
        np_su = _load_specuni_panel_df(V11_CACHE_DIR, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        np_slots = _attach_fh_and_specuni(np_base.slots, V11_CACHE_DIR / "fh_np500.parquet", np_su)
        sc_np, _, _ = _score_with_bundle(np_slots, bundle, sf_weights, use_e2e_p_absent=False)
        np_top8, np_top25, np_bstats = _extract_top_k_distinct(
            np_slots, sc_np, np_base.owners, k_top=8, k_save=25, workers=args.workers
        )
        print(f"[prep] NP500 500q: {np_bstats}", flush=True)

        # SwapGuard (NP500-K64 right + perm)
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (V11_CACHE_DIR / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (V11_CACHE_DIR / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_su_r = _load_swapguard_specuni(V11_CACHE_DIR, "right", specuni_tag="5m_v28", v28_dir=v28_dir)
        sg_su_p = _load_swapguard_specuni(V11_CACHE_DIR, "perm", specuni_tag="5m_v28", v28_dir=v28_dir)
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_smi = pl.read_parquet(
            check_unsealed(DATA / "tmp/simdata_20261124/np500-native/panel.parquet"),
            columns=["qid", "ik14", "smiles", "mkey"],
        ).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])

        sg_r = sg_r.join(sg_f_r, on=["qid", "ik14"], how="left").join(sg_su_r, on=["qid", "ik14"], how="left").join(sg_smi, on=["qid", "ik14"], how="left")
        sg_p = sg_p.join(sg_f_p, on=["qid", "ik14"], how="left").join(sg_su_p, on=["qid", "ik14"], how="left").join(sg_smi, on=["qid", "ik14"], how="left")
        assert sg_r["smiles"].null_count() == 0 and sg_p["smiles"].null_count() == 0, "Missing SwapGuard SMILES"

        sc_sgr = bundle.pure_physics.score(sg_r, group=("qid",))
        sc_sgp = bundle.pure_physics.score(sg_p, group=("qid",))
        sg_r_full = sg_r.select("qid", "ik14", "smiles", "formula", "mkey", "is_true", "fwd5_bilat", "specuni_norag").with_columns(
            pl.Series("v11_phys_score", sc_sgr, dtype=pl.Float64)
        )
        sg_p_full = sg_p.select("qid", "ik14", "smiles", "formula", "mkey", "is_true", "fwd5_bilat", "specuni_norag").with_columns(
            pl.Series("v11_phys_score", sc_sgp, dtype=pl.Float64)
        )
        sg_r_top8 = (
            sg_r_full.sort(["qid", "v11_phys_score", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(8)
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("v11_rank"))
        )
        sg_p_top8 = (
            sg_p_full.sort(["qid", "v11_phys_score", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(8)
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("v11_rank"))
        )
        print(f"[prep] SwapGuard: right_top8={sg_r_top8.height}, perm_top8={sg_p_top8.height}", flush=True)

        # 2. Enumerate & verify exact metric_key tautomers across ALL unique Top-8 SMILES
        all_smi = sorted(
            set(envnp_top8["smiles"].to_list())
            | set(h1_top8["smiles"].to_list())
            | set(np_top8["smiles"].to_list())
            | set(sg_r_top8["smiles"].to_list())
            | set(sg_p_top8["smiles"].to_list())
        )
        print(f"[prep] Enumerating exact-mkey tautomers (max={args.max_tautomers}) for {len(all_smi)} unique Top-8 SMILES...", flush=True)
        taut_df, taut_stats = enumerate_and_verify_tautomers(
            all_smi, max_tautomers=args.max_tautomers, enum_cap=args.enum_cap, workers=args.workers
        )
        print(f"[prep] Tautomer enumeration done: {taut_stats}", flush=True)

        prev = {
            "w1_envnp": _prevalence_stats(envnp_top8, taut_df),
            "h1": _prevalence_stats(h1_top8, taut_df),
            "np500": _prevalence_stats(np_top8, taut_df),
            "sg_right": _prevalence_stats(sg_r_top8, taut_df),
            "sg_perm": _prevalence_stats(sg_p_top8, taut_df),
        }
        for pname, ps in prev.items():
            print(
                f"  [{pname:8s}] finalists>=2: {ps['finalists_ge2_frac']*100:5.1f}% | "
                f"queries>=2: {ps['queries_ge2_frac']*100:5.1f}% | mean_taut={ps['mean_tautomers']:.2f} | "
                f"truth>=2: {ps['truth_in_top8_ge2_frac']*100:5.1f}% | dist={ps['dist']}",
                flush=True,
            )

        # Save all frozen tables
        envnp_top8.write_parquet(out_dir / "w1_envnp_top8.parquet")
        envnp_top25.write_parquet(out_dir / "w1_envnp_top25.parquet")
        h1_top8.write_parquet(out_dir / "h1_top8.parquet")
        h1_top25.write_parquet(out_dir / "h1_top25.parquet")
        np_top8.write_parquet(out_dir / "np500_top8.parquet")
        np_top25.write_parquet(out_dir / "np500_top25.parquet")
        sg_r_full.write_parquet(out_dir / "sg_right_k64.parquet")
        sg_p_full.write_parquet(out_dir / "sg_perm_k64.parquet")
        sg_r_top8.write_parquet(out_dir / "sg_right_top8.parquet")
        sg_p_top8.write_parquet(out_dir / "sg_perm_top8.parquet")
        taut_df.write_parquet(out_dir / "tautomer_map.parquet")

        # 3. Pack unique tautomer SMILES once for SpecUni v29 (if prevalence >= 10% on any panel)
        max_q_ge2 = max(ps["queries_ge2_frac"] for ps in prev.values())
        pack_stats = None
        if max_q_ge2 >= 0.10:
            uniq_taut = taut_df.select(pl.col("taut_smiles").alias("smiles")).unique("smiles").sort("smiles")
            uniq_taut = uniq_taut.with_columns(
                pl.lit(0, dtype=pl.Int64).alias("qid"),
                pl.format("T{}", pl.int_range(0, pl.len())).alias("ik14"),
                pl.lit("").alias("formula"),
            )
            packed_dir = out_dir / "packed_taut"
            t_pk0 = time.monotonic()
            mat_taut, pack_stats = pack_v10_native_candidates(uniq_taut, packed_dir, workers=args.workers)
            mat_taut.select("smiles", "row").write_parquet(out_dir / "taut_smiles_to_row.parquet")
            pack_stats["pack_wall_s"] = round(time.monotonic() - t_pk0, 2)
            print(f"[prep] Packed {mat_taut.height} unique tautomer graphs in {pack_stats['pack_wall_s']}s", flush=True)

        # Also save W1 EnvNP_250 K=96 slate subset (from w1_k96_pack or v11 slots) for Part 2!
        envnp_k96_src = DATA / "tmp/v11_unify_20261203/caches/su7m_w1_k96/cands_keys.parquet"
        envnp_k96_pack = DATA / "tmp/v11_unify_20261203/w1_k96_pack"
        envnp_k96_ready = envnp_k96_pack.is_dir() and (envnp_k96_pack / "mat_slate.parquet").is_file()
        print(f"[prep] W1 K=96 pack exists: {envnp_k96_ready} ({envnp_k96_src.is_file()})", flush=True)

    usage_d = scope.report()
    report = {
        "wall_s": round(time.monotonic() - t0, 2),
        "usage": usage_d,
        "baselines": {
            "w1_envnp": envnp_bstats,
            "h1": h1_bstats,
            "np500": np_bstats,
        },
        "envnp_ce_profile": envnp_ce_meta,
        "tautomer_enum": taut_stats,
        "prevalence": prev,
        "pack_stats": pack_stats,
        "early_stop_low_prevalence": bool(max_q_ge2 < 0.10),
    }
    (out_dir / "prevalence_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[prep] ALL DONE in {report['wall_s']}s | peak_anon={usage_d.get('anon_peak_gb')} GiB", flush=True)


if __name__ == "__main__":
    main()
