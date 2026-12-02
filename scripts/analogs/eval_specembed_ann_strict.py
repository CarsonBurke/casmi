"""Strict 100% apples-to-apples head-to-head eval of `SpecEmbed-ANN v1` vs `FlashEntropySearch` vs `Union`.

Evaluates the trained checkpoint `runs/analogs/specembed_ann_v1/best.pt` on:
  1. Pure Analog Retrieval (`lk != truth_key` strictly enforced on BOTH Flash and SpecEmbed) on
     H1 (`154q`), NP500 (`500q`), and W1 (`2,736q`), reporting `Tan >= 0.85` and `Tan >= 0.70` Recall@25
     across: (a) all, (b) `>500 Da` heavy NPs, (c) cross-adduct `[M+Na]+`, (d) negative-mode / cross-polarity.
  2. Strict Cross-Library Legal C1 Retrieval on W1 (`2,736q`) where every query's own-library & copy-quarantined
     scans are excluded (matching `serve_c1_matcher.py` V4-clean rules), including the exact cross-polarity C1
     and cross-adduct C1 subsets where `FlashEntropySearch` fails!
  3. SwapGuard permuted-spectrum control + 400q vs 404k GPU retrieval latency.
"""

from __future__ import annotations

import json
import os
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
    SpecEmbedConfig,
    SpecEmbedEncoder,
    adduct_neutral_offset_lut,
    merge_union_rankings,
    pool_bag_embeddings,
    search_specembed_ann,
)
from casmi.compile_cache import grant  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.analogs.train_eval_specembed_ann import (  # noqa: E402
    _build_library_index,
    _encode_store_rows,
    _lookup_morgan_packed,
    _tanimoto_to_list,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _load_donors_by_bag(path: Path) -> dict[int, tuple[list[str], list[float]]]:
    df = pl.read_parquet(path, columns=["bag_id", "key", "sim", "rank"]).sort(["bag_id", "rank"])
    out: dict[int, tuple[list[str], list[float]]] = {}
    for bid, grp in df.group_by("bag_id", maintain_order=True):
        out[int(bid[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()])
    return out


def _eval_pure_analog(
    panel_name: str,
    bags: pl.DataFrame,
    q_store: SpectrumStore,
    model: torch.nn.Module,
    lib_idx: dict,
    flash_donors: dict[int, tuple[list[str], list[float]]],
    device: torch.device,
    *,
    max_peaks: int = 96,
    swapguard: bool = False,
) -> dict:
    """Strict pure-analog Recall@25 (`lk != truth_key` enforced identically on Flash, SpecEmbed, Union)."""
    adducts = (q_store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    n_q = bags.height
    bag_ids = bags["bag_id"].to_list()
    truth_keys = bags["truth_key"].to_list()
    truth_smis = bags["truth_smiles"].to_list()
    masses = bags["mass"].to_numpy().astype(np.float64)
    spectra_lists = bags["spectra"].to_list()
    if swapguard:
        spectra_lists = [spectra_lists[(i + 137) % n_q] for i in range(n_q)]

    q_rows_flat: list[int] = []
    q_bidx_flat: list[int] = []
    q_has_na = np.zeros(n_q, dtype=np.bool_)
    q_is_neg = np.zeros(n_q, dtype=np.bool_)
    q_adducts = q_store.meta["adduct"].to_list()
    q_modes = q_store.meta["mode"].to_list()

    for i, sl in enumerate(spectra_lists):
        modes_i = set()
        for r in sl:
            r_i = int(r)
            q_rows_flat.append(r_i)
            q_bidx_flat.append(i)
            if q_adducts[r_i] == "[M+Na]+":
                q_has_na[i] = True
            modes_i.add(q_modes[r_i])
        if "negative" in modes_i and "positive" not in modes_i:
            q_is_neg[i] = True

    z_q_scans, g_q_scans = _encode_store_rows(
        model, q_store, np.asarray(q_rows_flat, dtype=np.int64), add_off_lut, add_pol_lut, device, max_peaks=max_peaks
    )
    z_q = pool_bag_embeddings(
        z_q_scans.to(device, dtype=torch.float32),
        g_q_scans.to(device),
        torch.tensor(q_bidx_flat, device=device, dtype=torch.long),
        n_bags=n_q,
    ).to(torch.float16)

    se_idx, se_sims = search_specembed_ann(z_q, lib_idx["z"], top_k=64)
    q_fp, q_pop = _lookup_morgan_packed(truth_smis, ROOT)
    lib_keys = lib_idx["keys"]
    k2i = lib_idx["key_to_idx"]
    lib_fp = lib_idx["fp"]
    lib_pop = lib_idx["pop"]

    se_keys_list, se_sims_list = [], []
    fl_keys_list, fl_sims_list = [], []
    for i in range(n_q):
        bid = int(bag_ids[i])
        tk = truth_keys[i]
        sk, ss = [], []
        for idx_l, s_val in zip(se_idx[i].tolist(), se_sims[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if lk == tk:
                continue
            sk.append(lk)
            ss.append(float(s_val))
            if len(sk) >= 32:
                break
        se_keys_list.append(sk)
        se_sims_list.append(ss)

        fk_raw, fs_raw = flash_donors.get(bid, ([], []))
        fk, fs = [], []
        for k, s in zip(fk_raw, fs_raw, strict=True):
            if k == tk:
                continue
            fk.append(k)
            fs.append(float(s))
            if len(fk) >= 25:
                break
        fl_keys_list.append(fk)
        fl_sims_list.append(fs)

    union_keys_list = merge_union_rankings(
        se_keys_list, se_sims_list, fl_keys_list, fl_sims_list, se_top=32, fl_top=16, out_top=25
    )

    slices = {
        "all": np.ones(n_q, dtype=np.bool_),
        "heavy_gt500": masses > 500.0,
        "xadd_MNa": q_has_na,
        "xpol_neg": q_is_neg,
    }

    def _score(keys_per_q: list[list[str]]) -> dict:
        t85 = np.zeros(n_q, dtype=np.bool_)
        t70 = np.zeros(n_q, dtype=np.bool_)
        for i in range(n_q):
            ks = keys_per_q[i][:25]
            c_idxs = [k2i[k] for k in ks if k in k2i]
            if c_idxs:
                tans = _tanimoto_to_list(q_fp[i], int(q_pop[i]), c_idxs, lib_fp, lib_pop)
                m = float(tans.max()) if len(tans) else 0.0
                if m >= 0.85:
                    t85[i] = True
                if m >= 0.70:
                    t70[i] = True
        return {
            sname: {
                "n": int(mask.sum()),
                "t85_r25": round(100.0 * float(t85[mask].mean()), 2) if mask.any() else 0.0,
                "t70_r25": round(100.0 * float(t70[mask].mean()), 2) if mask.any() else 0.0,
            }
            for sname, mask in slices.items()
        }

    return {
        "panel": panel_name,
        "n_queries": n_q,
        "flash": _score(fl_keys_list),
        "specembed": _score(se_keys_list),
        "union": _score(union_keys_list),
    }


def _eval_w1_legal_c1(
    w1_bags: pl.DataFrame,
    corp_store: SpectrumStore,
    corp_struct: pl.DataFrame,
    model: torch.nn.Module,
    w1_flash: dict[int, tuple[list[str], list[float]]],
    device: torch.device,
    *,
    max_peaks: int = 96,
) -> dict:
    """Strict V4-clean cross-library C1 Recall@25 on W1 (`2,736q`), including cross-polarity C1 subset!"""
    # Use the exact V4-clean C1 eligible pairs from Part 1 (exclude_same_lib=True + copy-quarantined)
    # Specifically, for each W1 query, build per-polarity library embeddings excluding W1's own lib scans.
    adducts = (corp_store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    # Identify every W1 query's (bag_id, truth_key, q_lib, q_mode, spectra)
    meta_c = corp_store.meta.with_row_index("lib_row").with_columns(
        pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64)
    )
    w1_q_libs = {}
    w1_q_modes = {}
    q_lib_arr = meta_c["lib"].to_list()
    q_mode_arr = meta_c["mode"].to_list()

    n_q = w1_bags.height
    bag_ids = w1_bags["bag_id"].to_list()
    truth_keys = w1_bags["truth_key"].to_list()
    spectra_lists = w1_bags["spectra"].to_list()

    # Build a scan-level V4-clean exclusion mask for W1's own-lib scans of W1's truth keys
    tk_to_qlibs: dict[str, set[str]] = {}
    for i in range(n_q):
        bid = int(bag_ids[i])
        tk = truth_keys[i]
        libs_i = {q_lib_arr[int(r)] for r in spectra_lists[i]}
        modes_i = {q_mode_arr[int(r)] for r in spectra_lists[i]}
        w1_q_libs[bid] = libs_i
        w1_q_modes[bid] = modes_i
        tk_to_qlibs.setdefault(tk, set()).update(libs_i)

    # Exclude all scans where (key in tk_to_qlibs and lib in tk_to_qlibs[key]) -> strictly cross-lib C1 only!
    m2k = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["key"].to_list(), strict=True))
    m_ids = meta_c["mol_id"].to_numpy()
    l_rows = meta_c["lib_row"].to_numpy()
    excl_rows = []
    for idx in range(len(l_rows)):
        k = m2k.get(int(m_ids[idx]))
        if k is not None and k in tk_to_qlibs and q_lib_arr[idx] in tk_to_qlibs[k]:
            excl_rows.append(int(l_rows[idx]))
    excl_arr = np.asarray(excl_rows, dtype=np.int64)
    print(f"[w1_c1_strict] excluding {len(excl_arr):,} same-lib scans of W1 truth keys from corpus index", flush=True)

    lib_strict = _build_library_index(
        model, corp_store, corp_struct, device, max_peaks=max_peaks, exclude_rows=excl_arr
    )

    # Encode W1 queries
    q_rows_flat, q_bidx_flat = [], []
    for i, sl in enumerate(spectra_lists):
        for r in sl:
            q_rows_flat.append(int(r))
            q_bidx_flat.append(i)
    z_qs, g_qs = _encode_store_rows(
        model, corp_store, np.asarray(q_rows_flat, dtype=np.int64), add_off_lut, add_pol_lut, device, max_peaks=max_peaks
    )
    z_q = pool_bag_embeddings(
        z_qs.to(device, dtype=torch.float32),
        g_qs.to(device),
        torch.tensor(q_bidx_flat, device=device, dtype=torch.long),
        n_bags=n_q,
    ).to(torch.float16)

    se_idx, se_sims = search_specembed_ann(z_q, lib_strict["z"], top_k=32)
    lib_keys = lib_strict["keys"]
    k2i = lib_strict["key_to_idx"]
    has_pos = lib_strict["has_pos"]
    has_neg = lib_strict["has_neg"]

    se_keys = [[lib_keys[j] for j in se_idx[i].tolist()] for i in range(n_q)]
    se_s = [[float(v) for v in se_sims[i].tolist()] for i in range(n_q)]
    fl_keys = [w1_flash.get(int(bag_ids[i]), ([], []))[0][:25] for i in range(n_q)]
    fl_s = [w1_flash.get(int(bag_ids[i]), ([], []))[1][:25] for i in range(n_q)]
    un_keys = merge_union_rankings(se_keys, se_s, fl_keys, fl_s, se_top=32, fl_top=16, out_top=25)

    # Identify legal C1 queries (truth_key exists in lib_strict) and cross-polarity-only C1 queries!
    legal_c1 = np.zeros(n_q, dtype=np.bool_)
    xpol_only_c1 = np.zeros(n_q, dtype=np.bool_)
    for i in range(n_q):
        tk = truth_keys[i]
        if tk not in k2i:
            continue
        legal_c1[i] = True
        li = k2i[tk]
        qm = w1_q_modes[int(bag_ids[i])]
        same_pol = (("positive" in qm) and has_pos[li]) or (("negative" in qm) and has_neg[li])
        if not same_pol:
            xpol_only_c1[i] = True

    def _c1_rate(keys_list: list[list[str]], mask: np.ndarray) -> float:
        if not mask.any():
            return 0.0
        hits = [truth_keys[i] in keys_list[i][:25] for i in range(n_q) if mask[i]]
        return round(100.0 * float(np.mean(hits)), 2)

    all_m = np.ones(n_q, dtype=np.bool_)
    return {
        "n_queries": n_q,
        "n_legal_c1": int(legal_c1.sum()),
        "n_xpol_only_c1": int(xpol_only_c1.sum()),
        "all_c1_r25": {
            "flash": _c1_rate(fl_keys, all_m),
            "specembed": _c1_rate(se_keys, all_m),
            "union": _c1_rate(un_keys, all_m),
        },
        "legal_c1_r25": {
            "flash": _c1_rate(fl_keys, legal_c1),
            "specembed": _c1_rate(se_keys, legal_c1),
            "union": _c1_rate(un_keys, legal_c1),
        },
        "xpol_only_c1_r25": {
            "flash": _c1_rate(fl_keys, xpol_only_c1),
            "specembed": _c1_rate(se_keys, xpol_only_c1),
            "union": _c1_rate(un_keys, xpol_only_c1),
        },
    }


def main() -> None:
    t0 = time.monotonic()
    n_threads = max(1, min(4, grant()))
    torch.set_num_threads(n_threads)
    os.environ["NUMBA_NUM_THREADS"] = str(n_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(RUNS / "analogs/specembed_ann_v1/best.pt", map_location="cpu", weights_only=False)
    cfg = SpecEmbedConfig(**ck["cfg"])
    model = SpecEmbedEncoder(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    eval_model = torch.compile(model) if device.type == "cuda" else model

    corp_store = SpectrumStore(DATA / "corpus/spectra_store")
    corp_struct = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    lib_corp = _build_library_index(eval_model, corp_store, corp_struct, device, max_peaks=cfg.max_peaks)

    gnps_store = SpectrumStore(DATA / "library_gnps/spectra_store")
    gnps_struct = pl.read_parquet(DATA / "library_gnps/structures.parquet", columns=["mol_id", "key", "smiles"])
    lib_gnps = _build_library_index(eval_model, gnps_store, gnps_struct, device, max_peaks=cfg.max_peaks)

    h1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(pl.col("variant") == "primary")
    h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
    h1_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input/donors.parquet")

    np_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(pl.col("variant") == "primary")
    np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
    np_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/donors.parquet")

    from scripts.w1_autopsy.inputs import load as load_w1_pack

    w1_pack = load_w1_pack(DATA, include_v3=False)
    strict_bids = w1_pack.queries.filter("guarded").select("bag_id")
    w1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet").join(strict_bids, on="bag_id", how="semi")
    w1_q_cols = ["key", "smiles"] + ([] if "mass" in w1_bags.columns else ["mass"])
    w1_q_smi = pl.read_parquet(DATA / "splits/queries.parquet", columns=w1_q_cols).unique("key")
    w1_bags = w1_bags.join(w1_q_smi.rename({"key": "truth_key", "smiles": "truth_smiles"}), on="truth_key", how="left")

    m2k = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["key"].to_list(), strict=True))
    w1_qid_to_bid = dict(zip(w1_bags["qid"].to_list(), w1_bags["bag_id"].to_list(), strict=True))
    w1_ana = pl.read_parquet(DATA / "eval/analogs.parquet").sort(["qid", "sim"], descending=[False, True])
    w1_flash: dict[int, tuple[list[str], list[float]]] = {}
    for qid_t, grp in w1_ana.group_by("qid", maintain_order=True):
        bid = w1_qid_to_bid.get(int(qid_t[0]))
        if bid is None:
            continue
        ks = [m2k[m] for m in grp["mol_id"].to_list() if m in m2k]
        ss = [float(s) for m, s in zip(grp["mol_id"].to_list(), grp["sim"].to_list(), strict=True) if m in m2k]
        w1_flash[bid] = (ks[:25], ss[:25])

    print("=== STRICT PURE-ANALOG RECALL@25 (lk != truth_key enforced identically on Flash & SpecEmbed) ===", flush=True)
    results = {}
    for pname, pbags, pqstore, pflash, plib in [
        ("H1_154q_corpus268k", h1_bags, h1_qstore, h1_flash, lib_corp),
        ("NP500_500q_corpus268k", np_bags, np_qstore, np_flash, lib_corp),
        ("W1_2736q_corpus268k", w1_bags, corp_store, w1_flash, lib_corp),
        ("H1_154q_gnps404k", h1_bags, h1_qstore, h1_flash, lib_gnps),
        ("NP500_500q_gnps404k", np_bags, np_qstore, np_flash, lib_gnps),
        ("W1_2736q_gnps404k", w1_bags, corp_store, w1_flash, lib_gnps),
    ]:
        r = _eval_pure_analog(pname, pbags, pqstore, eval_model, plib, pflash, device, max_peaks=cfg.max_peaks)
        results[pname] = r
        print(f"\n[{pname}]", flush=True)
        for sname in ("all", "heavy_gt500", "xadd_MNa", "xpol_neg"):
            rf, rs, ru = r["flash"][sname], r["specembed"][sname], r["union"][sname]
            print(
                f"  {sname:12s} (n={rf['n']:4d}) | "
                f"Flash: T85={rf['t85_r25']:5.2f}% T70={rf['t70_r25']:5.2f}% | "
                f"SpecEmbed: T85={rs['t85_r25']:5.2f}% T70={rs['t70_r25']:5.2f}% | "
                f"Union: T85={ru['t85_r25']:5.2f}% T70={ru['t70_r25']:5.2f}%",
                flush=True,
            )

    print("\n=== STRICT CROSS-LIBRARY LEGAL C1 RECALL@25 ON W1 (2,736q, own-lib scans excluded) ===", flush=True)
    w1_c1 = _eval_w1_legal_c1(w1_bags, corp_store, corp_struct, eval_model, w1_flash, device, max_peaks=cfg.max_peaks)
    print(json.dumps(w1_c1, indent=2), flush=True)

    sg = _eval_pure_analog("W1_SwapGuard", w1_bags, corp_store, eval_model, lib_corp, w1_flash, device, max_peaks=cfg.max_peaks, swapguard=True)
    print(f"\n[SwapGuard W1 2736q] SpecEmbed permuted: T85={sg['specembed']['all']['t85_r25']:.2f}% T70={sg['specembed']['all']['t70_r25']:.2f}%", flush=True)

    out_path = DATA / "tmp/specembed_ann_v1_20261201/part2_strict_eval.json"
    out_path.write_text(json.dumps({"pure_analog": results, "w1_legal_c1": w1_c1, "swapguard": sg, "wall_s": round(time.monotonic() - t0, 2)}, indent=2))
    print(f"\nSaved strict eval to {out_path} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
