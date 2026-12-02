"""Part 1: V4-clean compliance audit of `data/library_gnps` + C1 recall lift on H1, W1, and competition/test."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.isoformer.c1_peakformer import (
    DEFAULT_M_MAX,
    C1PeakFormer,
    C1PeakFormerConfig,
    score_candidate_pairs_peakformer,
)
from casmi.isoformer.library_copy import quarantine_donors
from casmi.spectra import SpectrumStore
from casmi.v8_unify.serve_c1_matcher import _adduct_neutral_offsets, build_live_c1_pairs

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs"

FORBIDDEN_RE = re.compile(
    r"(nist\s*(?:17|20|23|24|25)|wiley|mzcloud|metlin|commercial|proprietary)",
    re.IGNORECASE,
)


def audit_library_gnps() -> dict:
    """Verify data/library_gnps has ZERO disallowed NIST20/23 or proprietary sources."""
    lib_dir = DATA / "library_gnps"
    corp_dir = DATA / "corpus"

    lib_json = json.loads((lib_dir / "library.json").read_text())
    spec_added = pl.read_parquet(
        lib_dir / "spectra.parquet",
        columns=["lib", "domain", "instrument", "high_res", "mode", "accession", "contributor", "license"],
    )
    meta_gnps = pl.read_parquet(lib_dir / "spectra_store/meta.parquet")
    meta_corp = pl.read_parquet(corp_dir / "spectra_store/meta.parquet")
    struct_gnps = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "libs"])
    struct_corp = pl.read_parquet(corp_dir / "structures.parquet", columns=["mol_id", "key", "libs"])

    # Check high-res distinct 14-char keys
    def _hr_keys(meta: pl.DataFrame, struct: pl.DataFrame) -> int:
        hr_mols = meta.filter(
            pl.col("high_res").fill_null(False) & (pl.col("n_peaks") >= 2) & (pl.col("adduct_id") >= 0)
        ).select(pl.col("mol_id").cast(pl.UInt32).unique())
        return (
            struct.join(hr_mols, on="mol_id", how="semi")
            .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
            ["key"]
            .n_unique()
        )

    corp_hr_keys = _hr_keys(meta_corp, struct_corp)
    gnps_hr_keys = _hr_keys(meta_gnps, struct_gnps)

    # Check every lib, license, domain, contributor, accession, and library.json gnps key
    libs_meta = meta_gnps["lib"].value_counts(sort=True).to_dicts()
    libs_added = spec_added["lib"].value_counts(sort=True).to_dicts()
    licenses_added = spec_added["license"].value_counts(sort=True).to_dicts()
    gnps_input_names = sorted(lib_json.get("inputs", {}).get("gnps", {}).keys())

    forbidden_hits: dict[str, list[str]] = {}
    for field_name, vals in [
        ("meta.lib", [str(d["lib"]) for d in libs_meta]),
        ("added.lib", [str(d["lib"]) for d in libs_added]),
        ("added.license", [str(d["license"]) for d in licenses_added]),
        ("library.json.gnps", gnps_input_names),
    ]:
        hits = [v for v in vals if FORBIDDEN_RE.search(v)]
        if hits:
            forbidden_hits[field_name] = hits

    # Scan full added accession + contributor columns for any forbidden patterns
    for col in ("accession", "contributor", "instrument"):
        bad = (
            spec_added.select(pl.col(col).cast(pl.String).drop_nulls().unique())
            .filter(pl.col(col).str.contains(FORBIDDEN_RE.pattern))
            [col]
            .to_list()
        )
        if bad:
            forbidden_hits[f"added.{col}"] = bad[:20]

    # Specifically check any mention of "nist" (case-insensitive) across all metadata
    nist_mentions = {}
    for col in ("lib", "accession", "contributor", "license"):
        vals = (
            spec_added.select(pl.col(col).cast(pl.String).drop_nulls().unique())
            .filter(pl.col(col).str.contains("(?i)nist"))
            [col]
            .to_list()
        )
        if vals:
            nist_mentions[f"added.{col}"] = vals[:20]
    meta_nist = (
        meta_gnps.select(pl.col("lib").cast(pl.String).drop_nulls().unique())
        .filter(pl.col("lib").str.contains("(?i)nist"))
        ["lib"]
        .to_list()
    )
    if meta_nist:
        nist_mentions["meta.lib"] = meta_nist
    json_nist = [k for k in gnps_input_names if "nist" in k.lower()]
    if json_nist:
        nist_mentions["library.json.gnps"] = json_nist

    return {
        "corpus_structures": struct_corp.height,
        "corpus_spectra": meta_corp.height,
        "corpus_hr_keys": corp_hr_keys,
        "library_gnps_structures": struct_gnps.height,
        "library_gnps_spectra": meta_gnps.height,
        "library_gnps_hr_keys": gnps_hr_keys,
        "added_hr_keys": gnps_hr_keys - corp_hr_keys,
        "added_hr_keys_pct": round(100.0 * (gnps_hr_keys - corp_hr_keys) / max(1, corp_hr_keys), 2),
        "meta_libs": libs_meta,
        "added_libs": libs_added,
        "added_licenses": licenses_added,
        "n_gnps_input_files": len(gnps_input_names),
        "forbidden_hits": forbidden_hits,
        "nist_mentions": nist_mentions,
        "zero_disallowed_nist": len(forbidden_hits) == 0,
    }


def _eval_panel_c1_pairs(
    name: str,
    bags: pl.DataFrame,
    lists: pl.DataFrame,
    query_store: SpectrumStore,
    ref_store: SpectrumStore,
    ref_struct: pl.DataFrame,
    *,
    allow_cross_polarity: bool,
    exclude_same_query_row: bool = False,
) -> dict:
    """Measure V4-clean C1 pair recall on a labeled eval panel (H1 or W1)."""
    q_df = bags.select(pl.col("bag_id").alias("qid"), "spectra")
    cands = lists.select(
        pl.col("bag_id").alias("qid"),
        pl.col("key").alias("ik14"),
    )
    pairs, meta = build_live_c1_pairs(
        cands,
        q_df,
        query_store,
        ref_store,
        ref_struct,
        precursor_da=0.02,
        quarantine=not exclude_same_query_row,
        exclude_same_lib=True,
        allow_cross_polarity=allow_cross_polarity,
    )
    if exclude_same_query_row and not pairs.is_empty():
        pairs = pairs.filter(pl.col("query_row") != pl.col("lib_row"))
        # Apply symmetric copy-quarantine for both corpus and library_gnps on W1
        veto = quarantine_donors(
            query_store,
            ref_store,
            pairs["query_row"].unique().to_numpy().astype(np.int64),
            pairs["lib_row"].unique().to_numpy().astype(np.int64),
        )
        if len(veto) > 0:
            meta["n_quarantined"] = int(len(veto))
            pairs = pairs.filter(~pl.col("lib_row").is_in(pl.Series(veto, dtype=pl.Int64).implode()))

    truth_bags = bags.select("bag_id", pl.col("truth_key").alias("key"))
    n_q = bags.height
    cand_bags_hit = pairs["bag_id"].n_unique() if not pairs.is_empty() else 0
    cand_keys_hit = pairs.select("bag_id", "key").unique().height if not pairs.is_empty() else 0
    true_pairs = pairs.join(truth_bags, on=["bag_id", "key"], how="inner") if not pairs.is_empty() else pairs
    true_bags_hit = true_pairs["bag_id"].n_unique() if not true_pairs.is_empty() else 0

    # Also check cross-polarity true hits specifically
    q_modes = query_store.meta.with_row_index("query_row").select(
        pl.col("query_row").cast(pl.Int64), pl.col("mode").alias("q_mode")
    )
    r_modes = ref_store.meta.with_row_index("lib_row").select(
        pl.col("lib_row").cast(pl.Int64), pl.col("mode").alias("r_mode")
    )
    xpol_true_bags = 0
    if not true_pairs.is_empty():
        tp_m = true_pairs.join(q_modes, on="query_row", how="left").join(r_modes, on="lib_row", how="left")
        xpol_true_bags = tp_m.filter(pl.col("q_mode") != pl.col("r_mode"))["bag_id"].n_unique()

    return {
        "panel": name,
        "n_queries": n_q,
        "allow_cross_polarity": allow_cross_polarity,
        "n_cand_bags": int(cand_bags_hit),
        "n_cand_keys": int(cand_keys_hit),
        "n_pairs": int(pairs.height),
        "n_quarantined": int(meta["n_quarantined"]),
        "true_c1_bags": int(true_bags_hit),
        "true_c1_recall_pct": round(100.0 * true_bags_hit / max(1, n_q), 2),
        "xpol_true_c1_bags": int(xpol_true_bags),
    }


def _eval_competition_test(
    ref_name: str,
    ref_store: SpectrumStore,
    ref_struct: pl.DataFrame,
    model: C1PeakFormer,
    device: torch.device,
    *,
    allow_cross_polarity: bool,
) -> dict:
    """Measure neutral-mass/precursor-matched C1 opportunities and C1PeakFormer hits on 400q competition/test."""
    test_q = pl.read_parquet(DATA / "test/queries.parquet")
    test_store = SpectrumStore(DATA / "test/spectra_store")

    qmeta = test_store.meta.with_row_index("query_row").select(
        pl.col("query_row").cast(pl.Int64),
        pl.col("mode").alias("q_mode"),
        pl.col("adduct").cast(pl.String).alias("q_adduct"),
        pl.col("precursor_mz").cast(pl.Float64).alias("q_prec"),
    )
    q_df = (
        test_q.select(pl.col("mol_id").cast(pl.Int64).alias("bag_id"), "spectra")
        .explode("spectra", empty_as_null=False)
        .rename({"spectra": "query_row"})
        .with_columns(pl.col("query_row").cast(pl.Int64))
        .join(qmeta, on="query_row", how="left")
        .filter(pl.col("q_prec").is_finite() & (pl.col("q_prec") > 0.0))
    )

    ref_owners = ref_struct.select(
        pl.col("mol_id").cast(pl.Int64),
        pl.col("key").cast(pl.String).alias("key"),
    ).filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))

    rmeta = (
        ref_store.meta.with_row_index("lib_row")
        .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
        .filter(
            pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
        .join(ref_owners, on="mol_id", how="inner")
        .select(
            "key",
            pl.col("mode").alias("r_mode"),
            pl.col("adduct").cast(pl.String).alias("r_adduct"),
            "lib_row",
            pl.col("precursor_mz").cast(pl.Float64).alias("r_prec"),
        )
    )

    ad_offsets = _adduct_neutral_offsets(pl.concat([q_df["q_adduct"], rmeta["r_adduct"]]))
    q_df = q_df.with_columns(
        q_neu=pl.col("q_prec") + pl.col("q_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
    )
    rmeta = rmeta.with_columns(
        r_neu=pl.col("r_prec") + pl.col("r_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
    )

    # Fast sorted searchsorted matching on neutral mass (within 0.02 Da) and same-adduct precursor mass
    tol = 0.02
    r_valid = rmeta.filter(pl.col("r_neu").is_not_null()).sort("r_neu")
    r_neu = r_valid["r_neu"].to_numpy()
    r_lib_row = r_valid["lib_row"].to_numpy()
    r_key = r_valid["key"].to_numpy()
    r_mode = r_valid["r_mode"].to_numpy()

    bag_ids_out: list[np.ndarray] = []
    q_rows_out: list[np.ndarray] = []
    l_rows_out: list[np.ndarray] = []
    keys_out: list[np.ndarray] = []

    q_valid = q_df.filter(pl.col("q_neu").is_not_null())
    q_bag_arr = q_valid["bag_id"].to_numpy()
    q_row_arr = q_valid["query_row"].to_numpy()
    q_neu_arr = q_valid["q_neu"].to_numpy()
    q_mode_arr = q_valid["q_mode"].to_numpy()

    los = np.searchsorted(r_neu, q_neu_arr - tol, side="left")
    his = np.searchsorted(r_neu, q_neu_arr + tol, side="right")

    for i in range(len(q_neu_arr)):
        lo, hi = int(los[i]), int(his[i])
        if hi <= lo:
            continue
        sl_l = r_lib_row[lo:hi]
        sl_k = r_key[lo:hi]
        if not allow_cross_polarity:
            m_ok = r_mode[lo:hi] == q_mode_arr[i]
            sl_l = sl_l[m_ok]
            sl_k = sl_k[m_ok]
        if len(sl_l) == 0:
            continue
        bag_ids_out.append(np.full(len(sl_l), q_bag_arr[i], dtype=np.int64))
        q_rows_out.append(np.full(len(sl_l), q_row_arr[i], dtype=np.int64))
        l_rows_out.append(sl_l)
        keys_out.append(sl_k)

    pairs = pl.DataFrame(
        {
            "bag_id": np.concatenate(bag_ids_out) if bag_ids_out else np.zeros(0, dtype=np.int64),
            "key": np.concatenate(keys_out) if keys_out else np.array([], dtype=object),
            "query_row": np.concatenate(q_rows_out) if q_rows_out else np.zeros(0, dtype=np.int64),
            "lib_row": np.concatenate(l_rows_out) if l_rows_out else np.zeros(0, dtype=np.int64),
        }
    ).unique()

    # Copy quarantine
    n_quar = 0
    if not pairs.is_empty():
        veto = quarantine_donors(
            test_store,
            ref_store,
            pairs["query_row"].unique().to_numpy().astype(np.int64),
            pairs["lib_row"].unique().to_numpy().astype(np.int64),
        )
        if len(veto) > 0:
            n_quar = int(len(veto))
            pairs = pairs.filter(~pl.col("lib_row").is_in(pl.Series(veto, dtype=pl.Int64).implode()))

    # Assign contiguous row index per (bag_id, key) for C1PeakFormer
    cand_keys = pairs.select("bag_id", "key").unique().sort(["bag_id", "key"]).with_row_index("row").with_columns(
        pl.col("row").cast(pl.Int64)
    )
    pairs = pairs.join(cand_keys, on=["bag_id", "key"], how="inner").select(
        "bag_id", "row", "key", "query_row", "lib_row"
    )

    print(
        f"  [test {ref_name} xpol={allow_cross_polarity}] cand_bags={cand_keys['bag_id'].n_unique()}/400 "
        f"cand_keys={cand_keys.height} pairs={pairs.height} quar={n_quar}",
        flush=True,
    )
    if model is None:
        return {
            "ref": ref_name,
            "allow_cross_polarity": allow_cross_polarity,
            "n_test_queries": int(test_q.height),
            "n_cand_bags": int(cand_keys["bag_id"].n_unique()),
            "n_cand_keys": int(cand_keys.height),
            "n_pairs": int(pairs.height),
            "n_quarantined": n_quar,
        }

    t0 = time.monotonic()
    scores = score_candidate_pairs_peakformer(pairs, test_store, ref_store, model, device, m_max=DEFAULT_M_MAX)
    score_s = time.monotonic() - t0

    hit_p80 = scores.filter((pl.col("c1_prob") >= 0.80) & (pl.col("c1_max_n_matched") >= 2))
    hit_p90 = scores.filter((pl.col("c1_prob") >= 0.90) & (pl.col("c1_max_n_matched") >= 2))
    hit_p95 = scores.filter((pl.col("c1_prob") >= 0.95) & (pl.col("c1_max_n_matched") >= 2))

    return {
        "ref": ref_name,
        "allow_cross_polarity": allow_cross_polarity,
        "n_test_queries": int(test_q.height),
        "n_cand_bags": int(cand_keys["bag_id"].n_unique()),
        "n_cand_keys": int(cand_keys.height),
        "n_pairs": int(pairs.height),
        "n_quarantined": n_quar,
        "peakformer_score_s": round(score_s, 2),
        "c1_hits_p80_bags": int(hit_p80["bag_id"].n_unique()),
        "c1_hits_p90_bags": int(hit_p90["bag_id"].n_unique()),
        "c1_hits_p95_bags": int(hit_p95["bag_id"].n_unique()),
        "c1_hits_p80_keys": int(hit_p80.height),
        "c1_hits_p90_keys": int(hit_p90.height),
    }


def main() -> None:
    t_all = time.monotonic()
    out_dir = DATA / "tmp/specembed_ann_v1_20261201"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Auditing data/library_gnps compliance (ZERO NIST20/23) ===", flush=True)
    compliance = audit_library_gnps()
    print(json.dumps(compliance, indent=2), flush=True)
    assert compliance["zero_disallowed_nist"], f"DISALLOWED SOURCES FOUND: {compliance['forbidden_hits']}"

    # Load stores
    corp_store = SpectrumStore(DATA / "corpus/spectra_store")
    corp_struct = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "key"])
    gnps_store = SpectrumStore(DATA / "library_gnps/spectra_store")
    gnps_struct = pl.read_parquet(DATA / "library_gnps/structures.parquet", columns=["mol_id", "key"])

    # Load H1 (154q primary) and W1 (2,736q guarded strict)
    h1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/lists_s3.parquet").join(
        h1_bags.select("bag_id"), on="bag_id", how="semi"
    )
    h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")

    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1_pack

    w1_pack = load_w1_pack(DATA, include_v3=False)
    strict_bag_ids = w1_pack.queries.filter("guarded").select("bag_id")
    w1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet").join(
        strict_bag_ids, on="bag_id", how="semi"
    )
    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet").join(
        strict_bag_ids, on="bag_id", how="semi"
    )

    print("\n=== 2. Measuring V4-clean C1 Recall Lift (corpus vs library_gnps x cross-polarity) ===", flush=True)
    panel_results = []
    for ref_name, rstore, rstruct in [
        ("corpus_268k", corp_store, corp_struct),
        ("library_gnps_404k", gnps_store, gnps_struct),
    ]:
        for xpol in (False, True):
            r_h1 = _eval_panel_c1_pairs(
                f"H1_{ref_name}", h1_bags, h1_lists, h1_qstore, rstore, rstruct, allow_cross_polarity=xpol
            )
            r_w1 = _eval_panel_c1_pairs(
                f"W1_{ref_name}",
                w1_bags,
                w1_lists,
                corp_store,
                rstore,
                rstruct,
                allow_cross_polarity=xpol,
                exclude_same_query_row=True,
            )
            panel_results.extend([r_h1, r_w1])
            print(
                f"  H1 {ref_name:18s} xpol={str(xpol):5s} | true_C1={r_h1['true_c1_bags']:3d}/154 ({r_h1['true_c1_recall_pct']:5.2f}%, xpol={r_h1['xpol_true_c1_bags']}) | cand_bags={r_h1['n_cand_bags']} pairs={r_h1['n_pairs']}",
                flush=True,
            )
            print(
                f"  W1 {ref_name:18s} xpol={str(xpol):5s} | true_C1={r_w1['true_c1_bags']:3d}/{r_w1['n_queries']} ({r_w1['true_c1_recall_pct']:5.2f}%, xpol={r_w1['xpol_true_c1_bags']}) | cand_bags={r_w1['n_cand_bags']} pairs={r_w1['n_pairs']}",
                flush=True,
            )

    # Load C1PeakFormer v1 if CUDA is available (under gpuscope), else count pairs cleanly on CPU
    use_gpu = torch.cuda.is_available()
    pf_model = None
    device = torch.device("cuda" if use_gpu else "cpu")
    if use_gpu:
        ck = torch.load(RUNS / "c1_matcher/peakformer_v1/best.pt", map_location="cpu", weights_only=False)
        pf_cfg = C1PeakFormerConfig(**ck["cfg"])
        pf_model = C1PeakFormer(pf_cfg).to(device)
        pf_model.load_state_dict(ck["state_dict"], strict=True)
        pf_model.eval()
    print(f"\n=== 3. Competition test.parquet (400q) C1 opportunities (gpu_pf={use_gpu}) ===", flush=True)

    test_results = []
    for ref_name, rstore, rstruct in [
        ("corpus_268k", corp_store, corp_struct),
        ("library_gnps_404k", gnps_store, gnps_struct),
    ]:
        for xpol in (False, True):
            rt = _eval_competition_test(ref_name, rstore, rstruct, pf_model, device, allow_cross_polarity=xpol)
            test_results.append(rt)
            if use_gpu:
                print(
                    f"  TEST {ref_name:18s} xpol={str(xpol):5s} | cand_bags={rt['n_cand_bags']:3d}/400 cand_keys={rt['n_cand_keys']:5d} pairs={rt['n_pairs']:6d} | "
                    f"PF p>=0.80: {rt['c1_hits_p80_bags']:3d}/400 ({rt['c1_hits_p80_keys']} keys) | p>=0.90: {rt['c1_hits_p90_bags']:3d}/400 | p>=0.95: {rt['c1_hits_p95_bags']:3d}/400 ({rt['peakformer_score_s']}s)",
                    flush=True,
                )

    report = {
        "compliance": compliance,
        "panels": panel_results,
        "competition_test": test_results,
        "wall_s": round(time.monotonic() - t_all, 2),
    }
    out_path = out_dir / "part1_library_gnps_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Part 1 audit to {out_path} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
