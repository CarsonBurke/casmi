"""Audit `data/library_open_v2` for Zero-NIST compliance and evaluate C1 + SpecEmbed-ANN v1 retrieval vs `data/library_gnps`."""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi.analogs_embed import (  # noqa: E402
    adduct_neutral_offset_lut,
    load_specembed_checkpoint,
    merge_union_rankings,
    pool_bag_embeddings,
    search_specembed_ann,
)
from casmi.isoformer.c1_peakformer import (  # noqa: E402
    C1PeakFormer,
    C1PeakFormerConfig,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.analogs.audit_library_gnps_c1 import (  # noqa: E402
    _eval_competition_test,
    _eval_panel_c1_pairs,
)
from scripts.analogs.eval_specembed_ann_strict import (  # noqa: E402
    _eval_pure_analog,
    _load_donors_by_bag,
)
from scripts.analogs.train_eval_specembed_ann import (  # noqa: E402
    _build_library_index,
    _encode_store_rows,
    _lookup_morgan_packed,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"

FORBIDDEN_RE = re.compile(
    r"(nist\s*(?:05|08|11|12|14|17|20|23|24|25)|wiley|massfinder|metlin|mzcloud|"
    r"metabobase|sumner\s+library|\bitree\b|sciex[\s_-]*library|pcdl|proprietary|commercial\s+license)",
    re.IGNORECASE,
)


def audit_library_zero_nist(lib_dir: Path, ref_dir: Path) -> dict:
    """Verify `lib_dir` has ZERO disallowed NIST or proprietary sources and compute exact delta vs `ref_dir`."""
    lib_json = json.loads((lib_dir / "library.json").read_text())
    spec_added = pl.read_parquet(
        lib_dir / "spectra.parquet",
        columns=["lib", "domain", "instrument", "high_res", "mode", "accession", "contributor", "license"],
    )
    meta_new = pl.read_parquet(lib_dir / "spectra_store/meta.parquet")
    meta_ref = pl.read_parquet(ref_dir / "spectra_store/meta.parquet")
    struct_new = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "libs"])
    struct_ref = pl.read_parquet(ref_dir / "structures.parquet", columns=["mol_id", "key", "libs"])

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

    ref_hr_keys = _hr_keys(meta_ref, struct_ref)
    new_hr_keys = _hr_keys(meta_new, struct_new)
    ref_hr_spec = int(meta_ref.filter(pl.col("high_res").fill_null(False) & (pl.col("n_peaks") >= 2) & (pl.col("adduct_id") >= 0)).height)
    new_hr_spec = int(meta_new.filter(pl.col("high_res").fill_null(False) & (pl.col("n_peaks") >= 2) & (pl.col("adduct_id") >= 0)).height)

    libs_meta = meta_new["lib"].value_counts(sort=True).to_dicts()
    libs_added = spec_added["lib"].value_counts(sort=True).to_dicts()
    licenses_added = spec_added["license"].value_counts(sort=True).to_dicts()

    forbidden_hits: dict[str, list[str]] = {}
    for col in ("lib", "accession", "contributor", "instrument", "license"):
        vals = (
            spec_added.select(pl.col(col).cast(pl.String).drop_nulls().unique())
            .filter(pl.col(col).str.contains(FORBIDDEN_RE.pattern))
            [col]
            .to_list()
        )
        # GNPS-NIST14-MATCHES is explicitly allowed by AGENTS.md
        vals = [v for v in vals if "gnps-nist14-matches" not in v.lower()]
        if vals:
            forbidden_hits[f"added.{col}"] = vals[:20]

    meta_bad = [
        str(d["lib"]) for d in libs_meta
        if FORBIDDEN_RE.search(str(d["lib"])) and "gnps-nist14-matches" not in str(d["lib"]).lower()
    ]
    if meta_bad:
        forbidden_hits["meta.lib"] = meta_bad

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

    return {
        "ref_structures": struct_ref.height,
        "ref_spectra": meta_ref.height,
        "ref_hr_spectra": ref_hr_spec,
        "ref_hr_keys": ref_hr_keys,
        "new_structures": struct_new.height,
        "new_spectra": meta_new.height,
        "new_hr_spectra": new_hr_spec,
        "new_hr_keys": new_hr_keys,
        "delta_structures": struct_new.height - struct_ref.height,
        "delta_spectra": meta_new.height - meta_ref.height,
        "delta_hr_spectra": new_hr_spec - ref_hr_spec,
        "delta_hr_keys": new_hr_keys - ref_hr_keys,
        "added_libs": libs_added,
        "added_licenses": licenses_added,
        "forbidden_hits": forbidden_hits,
        "nist_mentions": nist_mentions,
        "zero_disallowed_nist": len(forbidden_hits) == 0,
        "provenance_audit": lib_json.get("provenance_audit", {}),
    }


def _load_cached_lib_index(cache_dir: Path, lib_dir: Path, device: torch.device) -> dict:
    """Load precomputed FP16 SpecEmbed-ANN v1 embeddings + Morgan fingerprints for fast eval."""
    z = torch.from_numpy(np.load(cache_dir / "embeddings.npy")).to(device=device, dtype=torch.float16)
    kdf = pl.read_parquet(cache_dir / "keys.parquet", columns=["key", "mol_id"])
    struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "smiles"])
    joined = kdf.join(struct.cast({"mol_id": pl.Int64}), on="mol_id", how="left", maintain_order="left")
    keys = joined["key"].to_list()
    smis = joined["smiles"].to_list()
    fp, pop = _lookup_morgan_packed(smis, ROOT)
    return {
        "z": z,
        "keys": keys,
        "key_to_idx": {k: i for i, k in enumerate(keys)},
        "fp": fp,
        "pop": pop,
    }


def _eval_w1_legal_c1_for_lib(
    w1_bags: pl.DataFrame,
    corp_store: SpectrumStore,
    lib_store: SpectrumStore,
    lib_struct: pl.DataFrame,
    model: torch.nn.Module,
    device: torch.device,
    *,
    max_peaks: int = 96,
) -> dict:
    """Strict V4-clean cross-library C1 Recall@25 on W1 (`2,736q`) against `lib_store`."""
    adducts = (corp_store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    q_lib_arr = corp_store.meta["lib"].to_list()
    q_mode_arr = corp_store.meta["mode"].to_list()

    n_q = w1_bags.height
    bag_ids = w1_bags["bag_id"].to_list()
    truth_keys = w1_bags["truth_key"].to_list()
    spectra_lists = w1_bags["spectra"].to_list()

    tk_to_qlibs: dict[str, set[str]] = {}
    w1_q_modes: dict[int, set[str]] = {}
    for i in range(n_q):
        bid = int(bag_ids[i])
        tk = truth_keys[i]
        libs_i = {q_lib_arr[int(r)] for r in spectra_lists[i]}
        modes_i = {q_mode_arr[int(r)] for r in spectra_lists[i]}
        w1_q_modes[bid] = modes_i
        tk_to_qlibs.setdefault(tk, set()).update(libs_i)

    # Exclude all scans of W1 truth keys whose lib (or base alias) matches the query's own lib
    from casmi.spectra import LIB_ALIASES
    m2k = dict(zip(lib_struct["mol_id"].to_list(), lib_struct["key"].to_list(), strict=True))
    m_ids = lib_store.meta["mol_id"].to_numpy()
    l_libs = lib_store.meta["lib"].to_list()
    l_modes = lib_store.meta["mode"].to_list()
    l_hr = lib_store.meta["high_res"].fill_null(False).to_numpy()
    l_npk = lib_store.meta["n_peaks"].to_numpy()
    l_aid = lib_store.meta["adduct_id"].to_numpy()

    excl_rows = []
    legal_modes_by_tk: dict[str, set[str]] = {}
    for idx in range(len(m_ids)):
        k = m2k.get(int(m_ids[idx]))
        if k is not None and k in tk_to_qlibs:
            base_lib = LIB_ALIASES.get(l_libs[idx], l_libs[idx])
            if l_libs[idx] in tk_to_qlibs[k] or base_lib in tk_to_qlibs[k]:
                excl_rows.append(idx)
            elif l_hr[idx] and l_npk[idx] >= 2 and l_aid[idx] >= 0:
                legal_modes_by_tk.setdefault(k, set()).add(l_modes[idx])

    excl_arr = np.asarray(excl_rows, dtype=np.int64)
    lib_strict = _build_library_index(
        model, lib_store, lib_struct, device, max_peaks=max_peaks, exclude_rows=excl_arr
    )

    q_rows_flat, q_bidx_flat = [], []
    for i, sl in enumerate(spectra_lists):
        for r in sl:
            q_rows_flat.append(int(r))
            q_bidx_flat.append(i)

    z_q_scans, g_q_scans = _encode_store_rows(
        model, corp_store, np.asarray(q_rows_flat, dtype=np.int64), add_off_lut, add_pol_lut, device, max_peaks=max_peaks
    )
    z_q = pool_bag_embeddings(
        z_q_scans.to(device, dtype=torch.float32),
        g_q_scans.to(device),
        torch.tensor(q_bidx_flat, device=device, dtype=torch.long),
        n_bags=n_q,
    ).to(torch.float16)

    se_idx, _ = search_specembed_ann(z_q, lib_strict["z"], top_k=25)
    lib_keys = lib_strict["keys"]

    has_legal = np.zeros(n_q, dtype=np.bool_)
    xpol_only = np.zeros(n_q, dtype=np.bool_)
    hit_c1 = np.zeros(n_q, dtype=np.bool_)
    for i in range(n_q):
        tk = truth_keys[i]
        bid = int(bag_ids[i])
        lmodes = legal_modes_by_tk.get(tk, set())
        if lmodes:
            has_legal[i] = True
            if not (lmodes & w1_q_modes[bid]):
                xpol_only[i] = True
        top_ks = [lib_keys[j] for j in se_idx[i].tolist()]
        if tk in top_ks:
            hit_c1[i] = True

    return {
        "n_excluded_scans": int(len(excl_arr)),
        "n_queries": n_q,
        "all_c1_r25": round(100.0 * float(hit_c1.mean()), 2),
        "n_has_legal_c1": int(has_legal.sum()),
        "legal_c1_r25": round(100.0 * float(hit_c1[has_legal].mean()), 2) if has_legal.any() else 0.0,
        "n_xpol_only": int(xpol_only.sum()),
        "xpol_only_c1_r25": round(100.0 * float(hit_c1[xpol_only].mean()), 2) if xpol_only.any() else 0.0,
    }


def main() -> None:
    t_all = time.monotonic()
    out_dir = DATA / "tmp/reflib_open_v2_20261202"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Zero-NIST Compliance Audit of data/library_open_v2 ===", flush=True)
    compliance = audit_library_zero_nist(DATA / "library_open_v2", DATA / "library_gnps")
    print(json.dumps({k: v for k, v in compliance.items() if k != "provenance_audit"}, indent=2), flush=True)
    assert compliance["zero_disallowed_nist"], f"DISALLOWED SOURCES FOUND: {compliance['forbidden_hits']}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corp_store = SpectrumStore(DATA / "corpus/spectra_store")
    gnps_store = SpectrumStore(DATA / "library_gnps/spectra_store")
    gnps_struct = pl.read_parquet(DATA / "library_gnps/structures.parquet", columns=["mol_id", "key", "smiles"])
    open_store = SpectrumStore(DATA / "library_open_v2/spectra_store")
    open_struct = pl.read_parquet(DATA / "library_open_v2/structures.parquet", columns=["mol_id", "key", "smiles"])

    # Load H1 (154q), NP500 (500q), W1 (2,736q guarded strict)
    h1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/lists_s3.parquet").join(
        h1_bags.select("bag_id"), on="bag_id", how="semi"
    )
    h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")

    np500_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    np500_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")

    from scripts.w1_autopsy.inputs import load as load_w1_pack
    w1_pack = load_w1_pack(DATA, include_v3=False)
    strict_bag_ids = w1_pack.queries.filter("guarded").select("bag_id")
    w1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet").join(
        strict_bag_ids, on="bag_id", how="semi"
    )
    w1_q_cols = ["key", "smiles"] + ([] if "mass" in w1_bags.columns else ["mass"])
    w1_q_smi = pl.read_parquet(DATA / "splits/queries.parquet", columns=w1_q_cols).unique("key")
    w1_bags = w1_bags.join(w1_q_smi.rename({"key": "truth_key", "smiles": "truth_smiles"}), on="truth_key", how="left")
    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet").join(
        strict_bag_ids, on="bag_id", how="semi"
    )

    print("\n=== 2. V4-Clean C1 Recall Lift (library_gnps vs library_open_v2) ===", flush=True)
    c1_panels = []
    for ref_name, rstore, rstruct in [
        ("library_gnps", gnps_store, gnps_struct),
        ("library_open_v2", open_store, open_struct),
    ]:
        for xpol in (False, True):
            r_h1 = _eval_panel_c1_pairs(
                f"H1_{ref_name}", h1_bags, h1_lists, h1_qstore, rstore, rstruct, allow_cross_polarity=xpol
            )
            r_w1 = _eval_panel_c1_pairs(
                f"W1_{ref_name}", w1_bags, w1_lists, corp_store, rstore, rstruct,
                allow_cross_polarity=xpol, exclude_same_query_row=True,
            )
            c1_panels.extend([r_h1, r_w1])
            print(
                f"  H1 {ref_name:16s} xpol={str(xpol):5s} | true_C1={r_h1['true_c1_bags']:3d}/154 ({r_h1['true_c1_recall_pct']:5.2f}%, xpol={r_h1['xpol_true_c1_bags']}) | pairs={r_h1['n_pairs']}",
                flush=True,
            )
            print(
                f"  W1 {ref_name:16s} xpol={str(xpol):5s} | true_C1={r_w1['true_c1_bags']:3d}/{r_w1['n_queries']} ({r_w1['true_c1_recall_pct']:5.2f}%, xpol={r_w1['xpol_true_c1_bags']}) | pairs={r_w1['n_pairs']}",
                flush=True,
            )

    # Free C1-pair-only frames before 400q test PeakFormer scoring
    del h1_lists, w1_lists, w1_pack, strict_bag_ids
    gc.collect()

    # Competition test 400q C1 candidate key coverage (CPU pair/quarantine count, no 3M-pair PeakFormer RAM spike)
    test_results = []
    for ref_name, rstore, rstruct in [
        ("library_gnps", gnps_store, gnps_struct),
        ("library_open_v2", open_store, open_struct),
    ]:
        for xpol in (False, True):
            rt = _eval_competition_test(ref_name, rstore, rstruct, None, device, allow_cross_polarity=xpol)
            test_results.append(rt)
            gc.collect()

    print("\n=== 3. SpecEmbed-ANN v1 Pure-Analog + Legal C1 + SwapGuard ===", flush=True)
    se_model, _ = load_specembed_checkpoint(RUNS / "analogs/specembed_ann_v1/best.pt", device)

    h1_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input/donors.parquet")
    np500_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/donors.parquet")
    corp_struct = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "key"])
    m2k_c = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["key"].to_list(), strict=True))
    w1_qid_to_bid = dict(zip(w1_bags["qid"].to_list(), w1_bags["bag_id"].to_list(), strict=True))
    w1_ana = pl.read_parquet(DATA / "eval/analogs.parquet").sort(["qid", "sim"], descending=[False, True])
    w1_flash: dict[int, tuple[list[str], list[float]]] = {}
    for qid_t, grp in w1_ana.group_by("qid", maintain_order=True):
        bid = w1_qid_to_bid.get(int(qid_t[0]))
        if bid is None:
            continue
        ks = [m2k_c[m] for m in grp["mol_id"].to_list() if m in m2k_c]
        ss = [float(s) for m, s in zip(grp["mol_id"].to_list(), grp["sim"].to_list(), strict=True) if m in m2k_c]
        w1_flash[bid] = (ks[:25], ss[:25])
    del w1_ana, corp_struct, m2k_c
    gc.collect()

    analog_results = {}
    gnps_idx = _load_cached_lib_index(DATA / "cache/specembed_ann_v1_library_gnps", DATA / "library_gnps", device)
    analog_results["library_gnps"] = {
        "H1": _eval_pure_analog("H1_library_gnps", h1_bags, h1_qstore, se_model, gnps_idx, h1_flash, device),
        "NP500": _eval_pure_analog("NP500_library_gnps", np500_bags, np500_qstore, se_model, gnps_idx, np500_flash, device),
        "W1": _eval_pure_analog("W1_library_gnps", w1_bags, corp_store, se_model, gnps_idx, w1_flash, device),
    }
    del gnps_idx
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    open_idx = _load_cached_lib_index(DATA / "cache/specembed_ann_v1_library_open_v2", DATA / "library_open_v2", device)
    analog_results["library_open_v2"] = {
        "H1": _eval_pure_analog("H1_library_open_v2", h1_bags, h1_qstore, se_model, open_idx, h1_flash, device),
        "NP500": _eval_pure_analog("NP500_library_open_v2", np500_bags, np500_qstore, se_model, open_idx, np500_flash, device),
        "W1": _eval_pure_analog("W1_library_open_v2", w1_bags, corp_store, se_model, open_idx, w1_flash, device),
    }

    # SwapGuard on W1 against library_open_v2 (explicitly verify 0.00% C1 FP!)
    swap_analog = _eval_pure_analog("W1_SwapGuard", w1_bags, corp_store, se_model, open_idx, w1_flash, device, swapguard=True)
    # Also compute exact SwapGuard C1 FP rate
    adducts = (corp_store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)
    w1_spec_lists = w1_bags["spectra"].to_list()
    w1_tkeys = w1_bags["truth_key"].to_list()
    n_w1 = w1_bags.height
    perm_lists = [w1_spec_lists[(i + 137) % n_w1] for i in range(n_w1)]
    qr_flat, qb_flat = [], []
    for i, sl in enumerate(perm_lists):
        for r in sl:
            qr_flat.append(int(r))
            qb_flat.append(i)
    zq_s, gq_s = _encode_store_rows(se_model, corp_store, np.asarray(qr_flat, dtype=np.int64), add_off_lut, add_pol_lut, device)
    zq_perm = pool_bag_embeddings(zq_s.to(device, dtype=torch.float32), gq_s.to(device), torch.tensor(qb_flat, device=device, dtype=torch.long), n_bags=n_w1).to(torch.float16)
    sw_idx, _ = search_specembed_ann(zq_perm, open_idx["z"], top_k=25)
    sw_c1_hits = sum(1 for i in range(n_w1) if w1_tkeys[i] in {open_idx["keys"][j] for j in sw_idx[i].tolist()})
    swapguard_c1_fp_pct = round(100.0 * sw_c1_hits / max(1, n_w1), 4)

    # Latency benchmark: 400q vs library_open_v2
    z_bench = zq_perm[:400].contiguous()
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = search_specembed_ann(z_bench, open_idx["z"], top_k=32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    latency = {
        "median_ms": round(float(np.median(times_ms[5:])), 3),
        "p95_ms": round(float(np.percentile(times_ms[5:], 95)), 3),
        "n_keys": len(open_idx["keys"]),
    }

    swap_t85 = swap_analog["specembed"]["all"]["t85_r25"]
    swap_t70 = swap_analog["specembed"]["all"]["t70_r25"]
    # Free open_idx before building strict masked W1 legal C1 indices
    del open_idx, h1_flash, np500_flash, w1_flash, swap_analog, zq_perm, z_bench
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Strict cross-lib legal C1 on W1 for both libraries
    w1_legal_c1 = {
        "library_gnps": _eval_w1_legal_c1_for_lib(w1_bags, corp_store, gnps_store, gnps_struct, se_model, device),
        "library_open_v2": _eval_w1_legal_c1_for_lib(w1_bags, corp_store, open_store, open_struct, se_model, device),
    }

    report = {
        "compliance": {k: v for k, v in compliance.items() if k != "provenance_audit"},
        "c1_panels": c1_panels,
        "competition_test": test_results,
        "analog_pure": analog_results,
        "w1_legal_c1": w1_legal_c1,
        "swapguard": {
            "c1_fp_hits": sw_c1_hits,
            "c1_fp_pct": swapguard_c1_fp_pct,
            "specembed_t85_r25": swap_t85,
            "specembed_t70_r25": swap_t70,
        },
        "latency_400q": latency,
        "wall_s": round(time.monotonic() - t_all, 2),
    }
    out_path = out_dir / "eval_library_open_v2.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== Summary saved to {out_path} in {report['wall_s']}s ===", flush=True)
    print(json.dumps({
        "delta_hr_keys": compliance["delta_hr_keys"],
        "delta_hr_spectra": compliance["delta_hr_spectra"],
        "w1_legal_c1": w1_legal_c1,
        "swapguard": report["swapguard"],
        "latency_400q": latency,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
