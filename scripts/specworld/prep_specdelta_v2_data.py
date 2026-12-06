"""Prepack Full-Corpus (`~250k-302.5k` clean library_open_v2 owners, M=8 analogs, F=44 features)
and Eval Panels (H1-k128, NP500-k128, NP500-perm closed-Kuhn, NP500-perm registered table_perm,
W1 Strict) for SpecDelta v2-FullCorpus.

Preserves 100% of SpecDelta v1's hardened invariants:
  - Strict V4 + SHA-256-verified opaque-H2 embargo (`casmi.chem.metric_keys()` bytes-decoded,
    72,866 keys including `train_ik14s`).
  - `store_row` HR scan lists (`<= 8` scans/owner) + exact-scan `SpecEmbed-v3` retrieval.
  - `resolve_first_valid_precursor_and_carrier` (`[M+Na]+` exact carrier mass).
  - Query-only top-`M=8` selection + per-candidate canonical `metric_key(A) == metric_key(C)` masking.
  - Closed-Kuhn 1-to-1 SwapGuard derangement (`np500_perm`) AND exact 500/500 registered
    `table_perm/queries.parquet` donor scan lists (`np500_perm_registered`) for Issuer v2.1 parity.
  - Disk-backed `open_memmap` FP16 tensors + precomputed unique analog WL/peaks for low RSS & speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import RDLogger

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    adduct_neutral_offset_lut,
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.chem import metric_keys  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.molstore import mol_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.specdelta import (  # noqa: E402
    N_PAIR_FEATURES_V2,
    _decode_mkey,
    build_consensus_from_packed,
    build_matched_swapguard_perm,
    canonical_keys_for_candidates,
    encode_packed_spectra_specembed,
    filter_embargoed_mc_rows,
    load_owner_scan_lists,
    load_v4_h2_embargo_keys,
    merge_peaks_sorted,
    prepare_sorted_cand_formulas,
    resolve_first_valid_precursor_and_carrier,
    score_candidate_against_analogs_v2,
    select_query_only_top_m_analogs,
    wl_atom_hashes,
)
from scripts.specworld.specdelta_phase1_diag import (  # noqa: E402
    LibraryAnalogBank,
    _topk_cpu,
)

RDLogger.DisableLog("rdApp.*")

DATA = _DATA_ROOT / "data"
SE3_CKPT = _DATA_ROOT / "runs/analogs/specembed_ann_v3/best.pt"
LIB_SE3_DIR = DATA / "cache/specembed_ann_v3_library_open_v2"
HARD_DIR = DATA / "cache/specuni_libopen2_tanimoto_hard_v4h2_k24"
REGISTERED_PERM_QUERIES = DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"


def _formula_is_val(formula: str) -> bool:
    h = int(hashlib.blake2b(formula.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (h % 20) == 0


def _bank_analog_pmz(bank: LibraryAnalogBank, lib_idx: int, is_neg: bool) -> float:
    r = int(bank.neg_row[lib_idx] if is_neg else bank.pos_row[lib_idx])
    if r < 0:
        r = int(bank.rep_row[lib_idx])
    if 0 <= r < len(bank.lib_store):
        p = float(bank.lib_store.precursor_mz[r])
        if np.isfinite(p) and p > 0.0:
            return p
    return 0.0


def build_registered_table_perm_map(
    cands_df: pl.DataFrame,
    perm_queries_path: Path = REGISTERED_PERM_QUERIES,
) -> dict[int, list[int]]:
    """Map exact 500/500 registered `table_perm/queries.parquet` donor scan lists onto `bag_id`."""
    q_perm = pl.read_parquet(check_unsealed(perm_queries_path)).select("qid", "spectra")
    qb = cands_df.select("bag_id", "qid").unique()
    j = qb.join(
        q_perm.with_columns(pl.col("qid").cast(qb["qid"].dtype)),
        on="qid",
        how="inner",
    )
    out: dict[int, list[int]] = {}
    for bid, sp in j.select("bag_id", "spectra").iter_rows():
        scans = [int(s) for s in (sp or ())]
        if scans:
            out[int(bid)] = scans
    return out


def prepack_sg_perm_issuer_v2(
    se_model: torch.nn.Module,
    bank: LibraryAnalogBank,
    sg_perm_slate_path: Path,
    perm_queries_path: Path,
    spectra_dir: Path,
    out_dir: Path,
    *,
    top_m: int = 8,
    n_threads: int = 4,
) -> dict:
    """Prepack 100% of actual `sg_perm.parquet` candidate rows (24,787 rows, 500 qids) directly
    from `mol_cache` against exact registered `table_perm/queries.parquet` donor scan lists."""
    t0 = time.monotonic()
    sgp = pl.read_parquet(check_unsealed(sg_perm_slate_path)).select("qid", "ik14", "metric_key", "smiles")
    q_perm = pl.read_parquet(check_unsealed(perm_queries_path)).select("qid", "spectra")
    spectra = PackedSpectra.load(check_unsealed(spectra_dir))

    mc = mol_cache(DATA / "cache")
    cols = mc.columns()
    mc_status = cols["status"]
    mc_atom_feat = cols["atom_feat"]
    mc_atom_off = cols["atom_off"]
    mc_bonds = cols["bonds"]
    mc_bond_feat = cols["bond_feat"]
    mc_bond_off = cols["bond_off"]
    mc_frag_lo = cols["frag_lo"]
    mc_frag_hi = cols["frag_hi"]
    mc_frag_cuts = cols["frag_cuts"]
    mc_frag_formula = cols["frag_formula"]
    mc_frag_off = cols["frag_off"]
    mc_formula_mass = cols["formula_mass"]
    mc_formula_off = cols["formula_off"]

    uniq_smis = sgp["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    smi_to_mc: dict[str, int] = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))

    q_scans_map: dict[int, list[int]] = {
        int(q): [int(s) for s in (sp or ())]
        for q, sp in q_perm.iter_rows()
        if sp
    }
    cand_groups: dict[int, tuple[list[int], list[str], list[str]]] = {}
    for (qv,), grp in sgp.group_by("qid", maintain_order=False):
        qid = int(qv)
        if qid not in q_scans_map:
            continue
        mrows = [smi_to_mc.get(str(s or ""), -1) for s in grp["smiles"].to_list()]
        iks = [str(x) for x in grp["ik14"].to_list()]
        mkeys = [str(x)[:14] for x in grp["metric_key"].to_list()]
        cand_groups[qid] = (mrows, iks, mkeys)

    active_qids = sorted(cand_groups.keys())
    scan_lists = [q_scans_map[q] for q in active_qids]

    z_q_t, q_is_neg = encode_packed_spectra_specembed(
        se_model, scan_lists, spectra, torch.device("cpu"), batch_size=2048, use_fp16=False
    )
    top_v, top_i = _topk_cpu(z_q_t.numpy(), bank.emb, bank.blocked, top_n=max(24, top_m * 3))

    q_analogs: list[list[tuple[int, float, str]]] = []
    uniq_analogs: set[tuple[int, bool]] = set()
    for qi in range(len(active_qids)):
        is_neg = bool(q_is_neg[qi])
        sel_a: list[tuple[int, float, str]] = []
        seen_k: set[str] = set()
        for j in range(top_i.shape[1]):
            li = int(top_i[qi, j])
            sim = float(top_v[qi, j])
            if sim < -1e5:
                continue
            ak = bank.keys[li]
            if ak in seen_k:
                continue
            r_pol = int(bank.neg_row[li] if is_neg else bank.pos_row[li])
            if r_pol < 0:
                continue
            seen_k.add(ak)
            sel_a.append((li, sim, ak))
            uniq_analogs.add((li, is_neg))
            if len(sel_a) >= top_m:
                break
        q_analogs.append(sel_a)

    for li, is_neg in uniq_analogs:
        bank.get_wl(li)
        bank.get_peaks(li, is_neg)

    total_rows = sum(len(cand_groups[q][0]) for q in active_qids)
    p_dir = out_dir / "eval" / "sg_perm_issuer"
    p_dir.mkdir(parents=True, exist_ok=True)
    x_all = np.lib.format.open_memmap(
        p_dir / "x.npy", mode="w+", dtype=np.float16, shape=(total_rows, top_m, N_PAIR_FEATURES_V2)
    )
    v_all = np.lib.format.open_memmap(p_dir / "valid.npy", mode="w+", dtype=np.bool_, shape=(total_rows, top_m))
    x_all[:] = 0
    v_all[:] = False

    q_offsets = np.zeros(len(active_qids) + 1, dtype=np.int64)
    for qi, qid in enumerate(active_qids):
        q_offsets[qi + 1] = q_offsets[qi] + len(cand_groups[qid][0])

    meta_bid = np.empty(total_rows, dtype=np.int64)
    meta_qid = np.empty(total_rows, dtype=np.int64)
    meta_ik: list[str] = [""] * total_rows

    def _work(qi: int) -> None:
        qid = active_qids[qi]
        mrows, iks, mkeys = cand_groups[qid]
        mz_q, w_q, pmz_q, c_mass, _ = build_consensus_from_packed(spectra, scan_lists[qi], max_peaks=64)
        is_neg = bool(q_is_neg[qi])
        analogs = q_analogs[qi]
        m_cnt = len(analogs)

        ana_sim = np.zeros(m_cnt, dtype=np.float32)
        ana_mass = np.zeros(m_cnt, dtype=np.float64)
        ana_pmz = np.zeros(m_cnt, dtype=np.float64)
        ana_keys: list[str] = []
        p_mzs, p_ws, a_hs = [], [], []
        p_off = np.zeros(m_cnt + 1, dtype=np.int32)
        a_off = np.zeros(m_cnt + 1, dtype=np.int32)
        for m, (li, sim, ak) in enumerate(analogs):
            ana_sim[m] = np.float32(sim)
            ana_keys.append(ak)
            wl = bank.get_wl(li)
            pmz_a_arr, pw_a = bank.get_peaks(li, is_neg)
            ana_pmz[m] = _bank_analog_pmz(bank, li, is_neg)
            if wl is not None:
                h_a, mass_a = wl
                ana_mass[m] = mass_a
                a_hs.append(h_a)
                a_off[m + 1] = a_off[m] + h_a.shape[0]
            else:
                ana_mass[m] = bank.masses[li]
                a_off[m + 1] = a_off[m]
            p_mzs.append(pmz_a_arr)
            p_ws.append(pw_a)
            p_off[m + 1] = p_off[m] + pmz_a_arr.shape[0]

        ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
        ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
        ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)

        o0 = int(q_offsets[qi])
        for ci in range(len(mrows)):
            idx = o0 + ci
            meta_bid[idx] = qid
            meta_qid[idx] = qid
            meta_ik[idx] = iks[ci]
            mr = mrows[ci]
            ckey = mkeys[ci]
            if mr < 0 or mr >= len(mc_status) or mc_status[mr] == 2 or m_cnt == 0:
                continue
            ana_valid = np.array([0 if ana_keys[m] == ckey else 1 for m in range(m_cnt)], dtype=np.uint8)
            a0, a1 = int(mc_atom_off[mr]), int(mc_atom_off[mr + 1])
            b0, b1 = int(mc_bond_off[mr]), int(mc_bond_off[mr + 1])
            f0, f1 = int(mc_frag_off[mr]), int(mc_frag_off[mr + 1])
            u0, u1 = int(mc_formula_off[mr]), int(mc_formula_off[mr + 1])
            f_form, f_mass, cand_mass = prepare_sorted_cand_formulas(
                mc_frag_formula[f0:f1], mc_formula_mass[u0:u1]
            )
            if f_mass.shape[0] == 0:
                continue
            hashes_c = wl_atom_hashes(mc_atom_feat[a0:a1], mc_bonds[b0:b1], mc_bond_feat[b0:b1])
            feats = score_candidate_against_analogs_v2(
                mz_q, w_q, pmz_q, c_mass, cand_mass,
                hashes_c,
                mc_frag_lo[f0:f1], mc_frag_hi[f0:f1], mc_frag_cuts[f0:f1],
                f_form, f_mass,
                ana_valid, ana_sim, ana_mass, ana_pmz, ana_mz_cat, ana_w_cat, p_off, ana_h_cat, a_off,
                False, 0,
            )
            x_all[idx, :m_cnt] = feats.astype(np.float16)
            v_all[idx, :m_cnt] = ana_valid.astype(np.bool_)

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_work, range(len(active_qids))))

    x_all.flush()
    v_all.flush()
    pl.DataFrame(
        {
            "bag_id": meta_bid,
            "qid": meta_qid,
            "ik14": meta_ik,
            "formula": [""] * total_rows,
            "is_true": np.zeros(total_rows, dtype=np.bool_),
        }
    ).write_parquet(p_dir / "meta.parquet")
    return {
        "panel": "sg_perm_issuer",
        "n_bags": len(active_qids),
        "n_rows": total_rows,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def prepack_eval_panel_v2(
    panel_name: str,
    se_model: torch.nn.Module,
    bank: LibraryAnalogBank,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    out_dir: Path,
    *,
    top_m: int = 8,
    perm_spectra_map: dict[int, list[int]] | None = None,
    n_threads: int = 8,
) -> dict:
    t0 = time.monotonic()
    mol_store = PackedStore(check_unsealed(packed_dir), sort_formulas=True)
    spectra = PackedSpectra.load(check_unsealed(spectra_dir))

    row_col = "mol_row" if "mol_row" in cands_df.columns else "row"
    cands_with_mkey = cands_df.with_columns(pl.Series("_mkey", canonical_keys_for_candidates(cands_df)))
    has_true = "is_true" in cands_with_mkey.columns
    has_qid = "qid" in cands_with_mkey.columns
    has_form = "formula" in cands_with_mkey.columns
    sel = list(
        dict.fromkeys(
            ["bag_id", row_col, "ik14", "_mkey"]
            + (["is_true"] if has_true else [])
            + (["qid"] if has_qid else [])
            + (["formula"] if has_form else [])
        )
    )

    cand_groups: dict[int, tuple[list[int], list[str], list[str], list[bool], list[int], list[str]]] = {}
    for kt, grp in cands_with_mkey.select(sel).group_by("bag_id", maintain_order=False):
        bid = int(kt[0])
        mrows = [int(x) for x in grp[row_col].to_list()]
        iks = [str(x) for x in grp["ik14"].to_list()]
        keys = [str(x)[:14] for x in grp["_mkey"].to_list()]
        trs = [bool(x) for x in grp["is_true"].to_list()] if has_true else [False] * len(mrows)
        qids = [int(x) for x in grp["qid"].to_list()] if has_qid else [bid] * len(mrows)
        forms = [str(x) for x in grp["formula"].to_list()] if has_form else [""] * len(mrows)
        cand_groups[bid] = (mrows, iks, keys, trs, qids, forms)

    active_bids: list[int] = []
    scan_lists: list[list[int]] = []
    for row in bags_df.select("bag_id", "spectra").iter_rows():
        bid = int(row[0])
        if bid not in cand_groups:
            continue
        if perm_spectra_map is not None:
            if bid not in perm_spectra_map:
                continue
            scans = list(perm_spectra_map[bid])
        else:
            scans = [int(s) for s in row[1]]
        if not scans:
            continue
        active_bids.append(bid)
        scan_lists.append(scans)

    z_q_t, q_is_neg = encode_packed_spectra_specembed(
        se_model, scan_lists, spectra, torch.device("cpu"), batch_size=2048, use_fp16=False
    )
    top_v, top_i = _topk_cpu(z_q_t.numpy(), bank.emb, bank.blocked, top_n=max(24, top_m * 3))

    q_analogs: list[list[tuple[int, float, str]]] = []
    uniq_analogs: set[tuple[int, bool]] = set()
    for qi in range(len(active_bids)):
        is_neg = bool(q_is_neg[qi])
        sel_a: list[tuple[int, float, str]] = []
        seen_k: set[str] = set()
        for j in range(top_i.shape[1]):
            li = int(top_i[qi, j])
            sim = float(top_v[qi, j])
            if sim < -1e5:
                continue
            ak = bank.keys[li]
            if ak in seen_k:
                continue
            r_pol = int(bank.neg_row[li] if is_neg else bank.pos_row[li])
            if r_pol < 0:
                continue
            seen_k.add(ak)
            sel_a.append((li, sim, ak))
            uniq_analogs.add((li, is_neg))
            if len(sel_a) >= top_m:
                break
        q_analogs.append(sel_a)

    for li, is_neg in uniq_analogs:
        bank.get_wl(li)
        bank.get_peaks(li, is_neg)

    total_rows = sum(len(cand_groups[b][0]) for b in active_bids)
    p_dir = out_dir / "eval" / panel_name
    p_dir.mkdir(parents=True, exist_ok=True)
    x_all = np.lib.format.open_memmap(
        p_dir / "x.npy", mode="w+", dtype=np.float16, shape=(total_rows, top_m, N_PAIR_FEATURES_V2)
    )
    v_all = np.lib.format.open_memmap(p_dir / "valid.npy", mode="w+", dtype=np.bool_, shape=(total_rows, top_m))
    x_all[:] = 0
    v_all[:] = False

    bag_offsets = np.zeros(len(active_bids) + 1, dtype=np.int64)
    for qi, bid in enumerate(active_bids):
        bag_offsets[qi + 1] = bag_offsets[qi] + len(cand_groups[bid][0])

    meta_bid = np.empty(total_rows, dtype=np.int64)
    meta_qid = np.empty(total_rows, dtype=np.int64)
    meta_true = np.empty(total_rows, dtype=np.bool_)
    meta_ik: list[str] = [""] * total_rows
    meta_form: list[str] = [""] * total_rows

    def _work(qi: int) -> None:
        bid = active_bids[qi]
        mrows, iks, keys, trs, qids, forms = cand_groups[bid]
        mz_q, w_q, pmz_q, c_mass, _ = build_consensus_from_packed(spectra, scan_lists[qi], max_peaks=64)
        is_neg = bool(q_is_neg[qi])
        analogs = q_analogs[qi]
        m_cnt = len(analogs)

        ana_sim = np.zeros(m_cnt, dtype=np.float32)
        ana_mass = np.zeros(m_cnt, dtype=np.float64)
        ana_pmz = np.zeros(m_cnt, dtype=np.float64)
        ana_keys: list[str] = []
        p_mzs, p_ws, a_hs = [], [], []
        p_off = np.zeros(m_cnt + 1, dtype=np.int32)
        a_off = np.zeros(m_cnt + 1, dtype=np.int32)
        for m, (li, sim, ak) in enumerate(analogs):
            ana_sim[m] = np.float32(sim)
            ana_keys.append(ak)
            wl = bank.get_wl(li)
            pmz_a_arr, pw_a = bank.get_peaks(li, is_neg)
            ana_pmz[m] = _bank_analog_pmz(bank, li, is_neg)
            if wl is not None:
                h_a, mass_a = wl
                ana_mass[m] = mass_a
                a_hs.append(h_a)
                a_off[m + 1] = a_off[m] + h_a.shape[0]
            else:
                ana_mass[m] = bank.masses[li]
                a_off[m + 1] = a_off[m]
            p_mzs.append(pmz_a_arr)
            p_ws.append(pw_a)
            p_off[m + 1] = p_off[m] + pmz_a_arr.shape[0]

        ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
        ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
        ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)

        o0 = int(bag_offsets[qi])
        for ci in range(len(mrows)):
            idx = o0 + ci
            meta_bid[idx] = bid
            meta_qid[idx] = qids[ci]
            meta_true[idx] = trs[ci]
            meta_ik[idx] = iks[ci]
            meta_form[idx] = forms[ci]

            mr = mrows[ci]
            ckey = keys[ci]
            if mr < 0 or mr >= len(mol_store.status) or mol_store.status[mr] == 2 or m_cnt == 0:
                continue
            ana_valid = np.array([0 if ana_keys[m] == ckey else 1 for m in range(m_cnt)], dtype=np.uint8)
            a0, a1 = int(mol_store.atom_off[mr]), int(mol_store.atom_off[mr + 1])
            b0, b1 = int(mol_store.bond_off[mr]), int(mol_store.bond_off[mr + 1])
            f0, f1 = int(mol_store.frag_off[mr]), int(mol_store.frag_off[mr + 1])
            u0, u1 = int(mol_store.formula_off[mr]), int(mol_store.formula_off[mr + 1])
            f_mass = mol_store.formula_mass[u0:u1]
            cand_mass = float(f_mass[-1]) if len(f_mass) > 0 else 0.0
            hashes_c = wl_atom_hashes(mol_store.atom_feat[a0:a1], mol_store.bonds[b0:b1], mol_store.bond_feat[b0:b1])

            feats = score_candidate_against_analogs_v2(
                mz_q, w_q, pmz_q, c_mass, cand_mass,
                hashes_c,
                mol_store.frag_lo[f0:f1], mol_store.frag_hi[f0:f1], mol_store.frag_cuts[f0:f1],
                mol_store.frag_formula[f0:f1], f_mass,
                ana_valid, ana_sim, ana_mass, ana_pmz, ana_mz_cat, ana_w_cat, p_off, ana_h_cat, a_off,
                False, 0,
            )
            x_all[idx, :m_cnt] = feats.astype(np.float16)
            v_all[idx, :m_cnt] = ana_valid.astype(np.bool_)

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(_work, range(len(active_bids))))

    x_all.flush()
    v_all.flush()
    pl.DataFrame(
        {"bag_id": meta_bid, "qid": meta_qid, "ik14": meta_ik, "formula": meta_form, "is_true": meta_true}
    ).write_parquet(p_dir / "meta.parquet")
    return {"panel": panel_name, "n_bags": len(active_bids), "n_rows": total_rows, "wall_s": round(time.monotonic() - t0, 2)}


def prepack_training_corpus_v2(
    out_dir: Path,
    *,
    n_owners: int = 302_541,
    k_cands: int = 10,
    top_m: int = 8,
    n_threads: int = 8,
) -> dict:
    """Prepack full V4+H2-clean `library_open_v2` corpus with precomputed analog caches & memmap outputs."""
    t0 = time.monotonic()
    forbid, sha_info = load_v4_h2_embargo_keys(DATA, verify_sha256=True)
    validate_specembed_index_compatibility(check_unsealed(LIB_SE3_DIR), se_ckpt_path=check_unsealed(SE3_CKPT))

    hard_owners = np.load(check_unsealed(HARD_DIR / "owner_mol_id.npy"))
    hard_mc = np.load(check_unsealed(HARD_DIR / "hard_mc_rows.npy"), mmap_mode="r")

    se_keys = pl.read_parquet(check_unsealed(LIB_SE3_DIR / "keys.parquet"))
    lib_struct = pl.read_parquet(
        check_unsealed(DATA / "library_open_v2/structures.parquet"),
        columns=["mol_id", "smiles", "key", "formula", "mass"],
    )
    se_df = se_keys.join(
        lib_struct.select("mol_id", "smiles", "formula", "mass"), on="mol_id", how="left", maintain_order="left"
    )
    se_keys_list = [str(k)[:14] for k in se_df["key"].to_list()]
    se_smiles = [str(s or "") for s in se_df["smiles"].to_list()]
    se_mol_ids = se_df["mol_id"].to_numpy().astype(np.int64)
    se_masses = se_df["mass"].fill_null(0.0).to_numpy().astype(np.float64)
    se_pos_row = se_df["pos_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    se_neg_row = se_df["neg_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    se_rep_row = se_df["rep_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    se_blocked = np.array(
        [(k in forbid) or (not s) or (m <= 0.0) for k, s, m in zip(se_keys_list, se_smiles, se_masses, strict=True)],
        dtype=np.bool_,
    )
    assert not bool(np.any(~se_blocked & np.array([k in forbid for k in se_keys_list], dtype=np.bool_)))
    mol_to_se: dict[int, int] = {int(mid): i for i, mid in enumerate(se_mol_ids)}

    mc = mol_cache(DATA / "cache")
    cols = mc.columns()
    mc_status = cols["status"]
    mc_atom_feat = cols["atom_feat"]
    mc_atom_off = cols["atom_off"]
    mc_bonds = cols["bonds"]
    mc_bond_feat = cols["bond_feat"]
    mc_bond_off = cols["bond_off"]
    mc_frag_lo = cols["frag_lo"]
    mc_frag_hi = cols["frag_hi"]
    mc_frag_cuts = cols["frag_cuts"]
    mc_frag_formula = cols["frag_formula"]
    mc_frag_off = cols["frag_off"]
    mc_formula_mass = cols["formula_mass"]
    mc_formula_off = cols["formula_off"]

    cand_owner_indices: list[int] = []
    for oi, mid in enumerate(hard_owners):
        se_i = mol_to_se.get(int(mid), -1)
        if se_i < 0 or se_blocked[se_i]:
            continue
        if se_pos_row[se_i] < 0 and se_neg_row[se_i] < 0:
            continue
        if int((hard_mc[oi, : k_cands - 1] >= 0).sum()) < 4:
            continue
        cand_owner_indices.append(oi)

    rng = np.random.default_rng(20261205)
    if len(cand_owner_indices) > n_owners:
        sel_pos = rng.choice(len(cand_owner_indices), size=n_owners, replace=False)
        sel_pos.sort()
        cand_owner_indices = [cand_owner_indices[p] for p in sel_pos]

    n_sel = len(cand_owner_indices)
    sel_se_idx = np.array([mol_to_se[int(hard_owners[oi])] for oi in cand_owner_indices], dtype=np.int64)
    sel_smiles = [se_smiles[i] for i in sel_se_idx]
    sel_formulas = [str(se_df["formula"][int(i)] or "") for i in sel_se_idx]
    sel_keys = [se_keys_list[i] for i in sel_se_idx]
    sel_is_val = np.array([_formula_is_val(f) for f in sel_formulas], dtype=np.bool_)

    found_own = mc.found(pl.Series("smiles", list(set(sel_smiles)), dtype=pl.String))
    smi_to_mc: dict[str, int] = dict(zip(found_own["smiles"].to_list(), found_own["row"].to_list(), strict=True))
    sel_owner_mc = np.array([smi_to_mc.get(s, -1) for s in sel_smiles], dtype=np.int64)

    keep = np.array(
        [i for i in range(n_sel) if sel_owner_mc[i] >= 0 and mc_status[sel_owner_mc[i]] != 2], dtype=np.int64
    )
    cand_owner_indices = [cand_owner_indices[i] for i in keep]
    sel_se_idx = sel_se_idx[keep]
    sel_formulas = [sel_formulas[i] for i in keep]
    sel_keys = [sel_keys[i] for i in keep]
    sel_is_val = sel_is_val[keep]
    sel_owner_mc = sel_owner_mc[keep]
    n_sel = len(keep)
    print(f"[Prep v2 Train] Selected {n_sel:,} clean owners (val={int(sel_is_val.sum()):,})", flush=True)

    # Exact same-polarity HR scan lists (`store_row`) per owner
    owner_is_neg = np.array([se_pos_row[i] < 0 for i in sel_se_idx], dtype=np.bool_)
    owner_fallback = np.where(owner_is_neg, se_neg_row[sel_se_idx], se_pos_row[sel_se_idx])
    owner_fallback = np.where(owner_fallback >= 0, owner_fallback, se_rep_row[sel_se_idx])
    owner_scan_lists = load_owner_scan_lists(
        check_unsealed(DATA / "library_open_v2/spectra.parquet"),
        se_mol_ids[sel_se_idx],
        owner_is_neg,
        owner_fallback,
        max_scans=8,
    )

    lib_store = SpectrumStore(check_unsealed(DATA / "library_open_v2/spectra_store"))
    se_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    se_model_tr, _ = load_specembed_checkpoint(check_unsealed(SE3_CKPT), se_dev)
    se_model_tr.eval()
    pack_q = pl.DataFrame({"qid": np.arange(n_sel, dtype=np.int64), "spectra": owner_scan_lists})
    z_owners_t, _, _ = encode_query_bags_specembed(
        se_model_tr, pack_q, lib_store, se_dev, use_fp16=(se_dev.type == "cuda")
    )
    z_owners = z_owners_t.float().cpu().numpy()
    del se_model_tr, z_owners_t, pack_q
    print(f"[Prep v2 Train] SpecEmbed-v3 exact-scan encoding done in {time.monotonic()-t0:.1f}s", flush=True)

    # Query-only top-(M*3) retrieval
    emb = np.load(check_unsealed(LIB_SE3_DIR / "embeddings.npy"), mmap_mode="r")
    top_n = max(24, top_m * 3)
    top_v = np.empty((n_sel, top_n), dtype=np.float32)
    top_i = np.empty((n_sel, top_n), dtype=np.int64)
    for b0 in range(0, n_sel, 4096):
        b1 = min(b0 + 4096, n_sel)
        bv, bi = _topk_cpu(z_owners[b0:b1], emb, se_blocked, top_n=top_n, chunk=65536)
        top_v[b0:b1] = bv
        top_i[b0:b1] = bi
    del z_owners
    print(f"[Prep v2 Train] SpecEmbed-v3 top-{top_n} retrieval done in {time.monotonic()-t0:.1f}s", flush=True)

    owner_analogs: list[list[tuple[int, float]]] = []
    uniq_ana_se: set[int] = set()
    uniq_ana_pol: set[tuple[int, bool]] = set()
    for qi in range(n_sel):
        is_neg = bool(owner_is_neg[qi])
        pol_rows = se_neg_row if is_neg else se_pos_row
        sel_a = select_query_only_top_m_analogs(top_i[qi], top_v[qi], se_keys_list, pol_rows, top_m)
        for li, _ in sel_a:
            uniq_ana_se.add(li)
            uniq_ana_pol.add((li, is_neg))
        owner_analogs.append(sel_a)
    del top_v, top_i

    # Resolve unique analogs to mol_cache rows (ZERO RDKit!)
    uniq_ana_smis = list({se_smiles[li] for li in uniq_ana_se if se_smiles[li]})
    found_ana = mc.found(pl.Series("smiles", uniq_ana_smis, dtype=pl.String))
    ana_smi_to_mc: dict[str, int] = dict(zip(found_ana["smiles"].to_list(), found_ana["row"].to_list(), strict=True))
    ana_se_to_mc: dict[int, int] = {li: ana_smi_to_mc.get(se_smiles[li], -1) for li in uniq_ana_se}
    print(
        f"[Prep v2 Train] Resolved {sum(v >= 0 for v in ana_se_to_mc.values()):,}/{len(uniq_ana_se):,} unique analogs in mol_cache",
        flush=True,
    )

    # Precompute WL hashes ONCE per unique analog mc_row (huge speedup: avoids ~10-20x recompute!)
    uniq_ana_mcs = sorted({amr for amr in ana_se_to_mc.values() if amr >= 0 and mc_status[amr] != 2})
    ana_wl_cache: dict[int, np.ndarray] = {}

    def _comp_wl_batch(mc_chunk: list[int]) -> list[tuple[int, np.ndarray]]:
        res = []
        for amr in mc_chunk:
            aa0, aa1 = int(mc_atom_off[amr]), int(mc_atom_off[amr + 1])
            ab0, ab1 = int(mc_bond_off[amr]), int(mc_bond_off[amr + 1])
            res.append((amr, wl_atom_hashes(mc_atom_feat[aa0:aa1], mc_bonds[ab0:ab1], mc_bond_feat[ab0:ab1])))
        return res

    wl_chunks = [uniq_ana_mcs[i : i + 2048] for i in range(0, len(uniq_ana_mcs), 2048)]
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for batch_res in ex.map(_comp_wl_batch, wl_chunks):
            for amr, ha in batch_res:
                ana_wl_cache[amr] = ha
    print(f"[Prep v2 Train] Precomputed {len(ana_wl_cache):,} unique analog WL hashes in {time.monotonic()-t0:.1f}s", flush=True)

    # Live canonical metric_keys embargo verification on ALL selected hard rivals
    raw_rival_mc = np.asarray(hard_mc[cand_owner_indices, : k_cands - 1], dtype=np.int64)
    uniq_rival_rows = np.unique(raw_rival_mc[raw_rival_mc >= 0])
    mc_idx_df = (
        mc.index()
        .filter(pl.col("row").is_in(uniq_rival_rows.tolist()))
        .select("row", "smiles")
        .collect()
    )
    rival_smis = mc_idx_df["smiles"].to_list()
    rival_mkeys = metric_keys(rival_smis, workers=n_threads)
    rival_mc_to_mkey: dict[int, str] = {
        int(r): _decode_mkey(mk)
        for r, mk in zip(mc_idx_df["row"].to_list(), rival_mkeys.tolist(), strict=True)
    }
    clean_rival_mc, n_embargo_dropped = filter_embargoed_mc_rows(raw_rival_mc, rival_mc_to_mkey, forbid)
    for r_row in np.unique(clean_rival_mc[clean_rival_mc >= 0]):
        assert rival_mc_to_mkey.get(int(r_row), "") not in forbid
    del raw_rival_mc, mc_idx_df, rival_smis, rival_mkeys
    print(
        f"[Prep v2 Train] Verified {len(uniq_rival_rows):,} hard rivals via canonical metric_keys (embargo_dropped={n_embargo_dropped}) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    # Strict within-split acquisition-matched SwapGuard permutation (ZERO train<->val crossover)
    perm_idx = np.full(n_sel, -1, dtype=np.int64)
    for split_flag in (False, True):
        split_pos = np.flatnonzero(sel_is_val == split_flag)
        m_sp = len(split_pos)
        for p_i, qi in enumerate(split_pos):
            fi = sel_formulas[qi]
            ni = owner_is_neg[qi]
            chosen = int(split_pos[(p_i + 1) % m_sp]) if m_sp > 1 else int(qi)
            for off in range(1, min(m_sp, 512)):
                j = int(split_pos[(p_i + off) % m_sp])
                if owner_is_neg[j] == ni and sel_formulas[j] != fi:
                    chosen = j
                    break
            perm_idx[qi] = chosen
    assert not bool(np.any(sel_is_val[perm_idx] != sel_is_val)), "Cross-split permutation donor detected!"

    lib_add_off_lut, _ = adduct_neutral_offset_lut(list(lib_store.adducts.names))
    lib_add_ids = lib_store.meta["adduct_id"].to_numpy().astype(np.int64)

    def _get_peaks_from_rows(rows_s: list[int], is_neg: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
        mzs_l, ws_l = [], []
        valid_pmzs: list[float] = []
        valid_aids: list[int] = []
        for r in rows_s:
            if r < 0 or r >= len(lib_store):
                continue
            lo = int(lib_store.peak_off[r])
            hi = int(lib_store.peak_off[r + 1])
            if hi <= lo:
                continue
            mzs_l.append(np.asarray(lib_store.mz[lo:hi], dtype=np.float64))
            w_s = np.sqrt(np.maximum(np.asarray(lib_store.intensity[lo:hi], dtype=np.float32), 0.0))
            ws_sum = float(w_s.sum())
            if ws_sum > 0:
                w_s = w_s / ws_sum
            ws_l.append(w_s)
            valid_pmzs.append(float(lib_store.precursor_mz[r]))
            valid_aids.append(int(lib_add_ids[r]))
        pmz, c_mass = resolve_first_valid_precursor_and_carrier(valid_pmzs, valid_aids, lib_add_off_lut, is_neg)
        if not mzs_l:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32), pmz, c_mass
        mz_c, w_c = merge_peaks_sorted(np.concatenate(mzs_l), np.concatenate(ws_l), max_peaks=64)
        return mz_c, w_c, pmz, c_mass

    # Precompute unique analog peak lists ONCE
    uniq_pol_list = list(uniq_ana_pol)
    ana_peak_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray, float]] = {}

    def _comp_pk_batch(pk_chunk: list[tuple[int, bool]]) -> list[tuple[tuple[int, bool], tuple[np.ndarray, np.ndarray, float]]]:
        res = []
        for li, is_neg in pk_chunk:
            r = int(se_neg_row[li] if is_neg else se_pos_row[li])
            if r < 0:
                r = int(se_rep_row[li])
            mz_a, w_a, pmz_a, _ = _get_peaks_from_rows([r] if r >= 0 else [], is_neg)
            res.append(((li, is_neg), (mz_a, w_a, pmz_a)))
        return res

    pk_chunks = [uniq_pol_list[i : i + 2048] for i in range(0, len(uniq_pol_list), 2048)]
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for batch_res in ex.map(_comp_pk_batch, pk_chunks):
            for ck, val in batch_res:
                ana_peak_cache[ck] = val
    print(f"[Prep v2 Train] Precomputed {len(ana_peak_cache):,} unique analog peak lists in {time.monotonic()-t0:.1f}s", flush=True)

    # Disk-backed memmap outputs (keeps peak host RSS low!)
    t_dir = out_dir / "train"
    t_dir.mkdir(parents=True, exist_ok=True)
    x_real = np.lib.format.open_memmap(
        t_dir / "x_real.npy", mode="w+", dtype=np.float16, shape=(n_sel, k_cands, top_m, N_PAIR_FEATURES_V2)
    )
    v_real = np.lib.format.open_memmap(t_dir / "v_real.npy", mode="w+", dtype=np.bool_, shape=(n_sel, k_cands, top_m))
    x_perm = np.lib.format.open_memmap(
        t_dir / "x_perm.npy", mode="w+", dtype=np.float16, shape=(n_sel, k_cands, top_m, N_PAIR_FEATURES_V2)
    )
    v_perm = np.lib.format.open_memmap(t_dir / "v_perm.npy", mode="w+", dtype=np.bool_, shape=(n_sel, k_cands, top_m))
    cand_valid = np.zeros((n_sel, k_cands), dtype=np.bool_)

    def _pack_analogs_for(src_qi: int):
        is_neg = bool(owner_is_neg[src_qi])
        analogs = owner_analogs[src_qi]
        m_cnt = len(analogs)
        ana_sim = np.zeros(m_cnt, dtype=np.float32)
        ana_mass = np.zeros(m_cnt, dtype=np.float64)
        ana_pmz = np.zeros(m_cnt, dtype=np.float64)
        ana_mc_rows = np.full(m_cnt, -1, dtype=np.int64)
        ana_mkeys: list[str] = []
        p_mzs, p_ws, a_hs = [], [], []
        p_off = np.zeros(m_cnt + 1, dtype=np.int32)
        a_off = np.zeros(m_cnt + 1, dtype=np.int32)
        for m, (li, sim) in enumerate(analogs):
            ana_sim[m] = np.float32(sim)
            ana_mass[m] = se_masses[li]
            ana_mkeys.append(se_keys_list[li])
            amr = ana_se_to_mc.get(li, -1)
            ana_mc_rows[m] = amr
            ha = ana_wl_cache.get(amr)
            if ha is not None:
                a_hs.append(ha)
                a_off[m + 1] = a_off[m] + ha.shape[0]
            else:
                a_off[m + 1] = a_off[m]
            mz_a, w_a, pmz_a = ana_peak_cache[(li, is_neg)]
            ana_pmz[m] = pmz_a
            p_mzs.append(mz_a)
            p_ws.append(w_a)
            p_off[m + 1] = p_off[m] + mz_a.shape[0]
        ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
        ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
        ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)
        return m_cnt, ana_sim, ana_mass, ana_pmz, ana_mc_rows, ana_mkeys, ana_mz_cat, ana_w_cat, p_off, ana_h_cat, a_off

    def _work_chunk(q_range: range) -> None:
        for qi in q_range:
            c_mcs: list[int] = [int(sel_owner_mc[qi])]
            c_mkeys: list[str] = [sel_keys[qi]]
            for rj in range(k_cands - 1):
                rmr = int(clean_rival_mc[qi, rj])
                if rmr >= 0 and rmr < len(mc_status) and mc_status[rmr] != 2:
                    c_mcs.append(rmr)
                    c_mkeys.append(rival_mc_to_mkey.get(rmr, ""))

            # Load real & perm query spectra + analog packs once per owner
            mz_qr, w_qr, pmz_qr, cm_r = _get_peaks_from_rows(owner_scan_lists[qi], bool(owner_is_neg[qi]))
            p_qi = int(perm_idx[qi])
            mz_qp, w_qp, pmz_qp, cm_p = _get_peaks_from_rows(owner_scan_lists[p_qi], bool(owner_is_neg[p_qi]))

            pack_r = _pack_analogs_for(qi) if mz_qr.shape[0] > 0 else None
            pack_p = _pack_analogs_for(p_qi) if mz_qp.shape[0] > 0 else None

            x_real[qi] = 0
            v_real[qi] = False
            x_perm[qi] = 0
            v_perm[qi] = False

            for ci, (cmr, cmk) in enumerate(zip(c_mcs, c_mkeys, strict=True)):
                cand_valid[qi, ci] = True
                a0, a1 = int(mc_atom_off[cmr]), int(mc_atom_off[cmr + 1])
                b0, b1 = int(mc_bond_off[cmr]), int(mc_bond_off[cmr + 1])
                f0, f1 = int(mc_frag_off[cmr]), int(mc_frag_off[cmr + 1])
                u0, u1 = int(mc_formula_off[cmr]), int(mc_formula_off[cmr + 1])
                # Compute candidate WL hashes & sorted formulas ONCE for BOTH real and perm!
                f_form, f_mass, cand_mass = prepare_sorted_cand_formulas(
                    mc_frag_formula[f0:f1], mc_formula_mass[u0:u1]
                )
                if f_mass.shape[0] == 0:
                    continue
                hashes_c = wl_atom_hashes(mc_atom_feat[a0:a1], mc_bonds[b0:b1], mc_bond_feat[b0:b1])
                flo, fhi, fcuts = mc_frag_lo[f0:f1], mc_frag_hi[f0:f1], mc_frag_cuts[f0:f1]

                if pack_r is not None and pack_r[0] > 0:
                    m_cnt, a_sim, a_mass, a_pmz, a_mcs, a_mks, a_mz, a_w, p_off, a_h, a_off = pack_r
                    av = np.array(
                        [0 if (a_mcs[m] == cmr or a_mcs[m] < 0 or (cmk and a_mks[m] == cmk)) else 1 for m in range(m_cnt)],
                        dtype=np.uint8,
                    )
                    feats_r = score_candidate_against_analogs_v2(
                        mz_qr, w_qr, pmz_qr, cm_r, cand_mass,
                        hashes_c, flo, fhi, fcuts, f_form, f_mass,
                        av, a_sim, a_mass, a_pmz, a_mz, a_w, p_off, a_h, a_off,
                        False, 0,
                    )
                    x_real[qi, ci, :m_cnt] = feats_r.astype(np.float16)
                    v_real[qi, ci, :m_cnt] = av.astype(np.bool_)

                if pack_p is not None and pack_p[0] > 0:
                    m_cnt, a_sim, a_mass, a_pmz, a_mcs, a_mks, a_mz, a_w, p_off, a_h, a_off = pack_p
                    av = np.array(
                        [0 if (a_mcs[m] == cmr or a_mcs[m] < 0 or (cmk and a_mks[m] == cmk)) else 1 for m in range(m_cnt)],
                        dtype=np.uint8,
                    )
                    feats_p = score_candidate_against_analogs_v2(
                        mz_qp, w_qp, pmz_qp, cm_p, cand_mass,
                        hashes_c, flo, fhi, fcuts, f_form, f_mass,
                        av, a_sim, a_mass, a_pmz, a_mz, a_w, p_off, a_h, a_off,
                        False, 0,
                    )
                    x_perm[qi, ci, :m_cnt] = feats_p.astype(np.float16)
                    v_perm[qi, ci, :m_cnt] = av.astype(np.bool_)

    # Process in 16,384-owner waves with progress logging and periodic memmap flush
    wave = 16_384
    sub_chunk = 512
    for w0 in range(0, n_sel, wave):
        w1 = min(w0 + wave, n_sel)
        ranges = [range(i, min(i + sub_chunk, w1)) for i in range(w0, w1, sub_chunk)]
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(_work_chunk, ranges))
        x_real.flush()
        v_real.flush()
        x_perm.flush()
        v_perm.flush()
        print(f"  [Prep v2 Train] {w1:,}/{n_sel:,} owners scored ({time.monotonic()-t0:.1f}s)", flush=True)

    np.save(t_dir / "cand_valid.npy", cand_valid)
    np.save(t_dir / "is_val.npy", sel_is_val)
    return {
        "n_owners": n_sel,
        "n_val": int(sel_is_val.sum()),
        "k_cands": k_cands,
        "top_m": top_m,
        "n_features": N_PAIR_FEATURES_V2,
        "n_embargo_dropped": int(n_embargo_dropped),
        "embargo_sha": sha_info,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/specdelta_v2_20261205/packed")
    ap.add_argument("--n-owners", type=int, default=302_541)
    ap.add_argument("--k-cands", type=int, default=10)
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument(
        "--only-panel",
        type=str,
        default=None,
        choices=["h1", "np500", "np500_perm", "np500_perm_registered", "sg_perm_issuer", "w1"],
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = max(1, min(8, grant()))
    torch.set_num_threads(n_threads)
    print(
        f"[SpecDelta v2 Prep] threads={n_threads}, n_owners={args.n_owners:,}, k={args.k_cands}, m={args.top_m}, f={N_PAIR_FEATURES_V2}",
        flush=True,
    )

    summary: dict = {}
    with usage.Scope() as sc:
        if not args.skip_train:
            summary["train"] = prepack_training_corpus_v2(
                args.out_dir, n_owners=args.n_owners, k_cands=args.k_cands, top_m=args.top_m, n_threads=n_threads
            )
            print("[Prep v2 Train DONE]", json.dumps(summary["train"]), flush=True)

        if not args.skip_eval:
            se_model, _ = load_specembed_checkpoint(check_unsealed(SE3_CKPT), torch.device("cpu"))
            se_model.eval()
            bank = LibraryAnalogBank(DATA)
            summary["eval"] = {}

            if args.only_panel in (None, "h1"):
                h1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
                h1_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/h1-k128")
                h1_b = pl.read_parquet(h1_in / "bags.parquet")
                h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
                h1_lbl = pl.read_parquet(h1_ev / "bags.parquet")
                if "is_true" not in h1_c.columns and "truth_key" in h1_lbl.columns:
                    h1_c = h1_c.join(h1_lbl.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
                        (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
                    )
                summary["eval"]["h1"] = prepack_eval_panel_v2(
                    "h1", se_model, bank, h1_b, h1_c,
                    h1_in / "read-table/spectra", h1_in / "read-table/packed",
                    args.out_dir, top_m=args.top_m, n_threads=n_threads,
                )

            if args.only_panel in (None, "np500", "np500_perm", "np500_perm_registered"):
                np_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
                np_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/np500-k128")
                np_b = pl.read_parquet(np_in / "bags.parquet")
                np_c = pl.read_parquet(np_in / "lists_s3.parquet")
                np_lbl = pl.read_parquet(np_ev / "bags.parquet")
                if "is_true" not in np_c.columns and "truth_key" in np_lbl.columns:
                    np_c = np_c.join(np_lbl.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
                        (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
                    )
                if args.only_panel in (None, "np500"):
                    summary["eval"]["np500"] = prepack_eval_panel_v2(
                        "np500", se_model, bank, np_b, np_c,
                        np_in / "read-table/spectra", np_in / "read-table/packed",
                        args.out_dir, top_m=args.top_m, n_threads=n_threads,
                    )
                if args.only_panel in (None, "np500_perm"):
                    # Filter strictly to primary unmasked bags (`variant == "primary"`, 500 queries) BEFORE
                    # closed-Kuhn matching so all retained primary targets receive distinct primary donors!
                    np_lbl_prim = (
                        np_lbl.filter(pl.col("variant") == "primary")
                        if "variant" in np_lbl.columns
                        else np_lbl
                    )
                    perm_map = build_matched_swapguard_perm(np_lbl_prim if "truth_formula" in np_lbl_prim.columns else np_b)
                    summary["eval"]["np500_perm"] = prepack_eval_panel_v2(
                        "np500_perm", se_model, bank, np_b, np_c,
                        np_in / "read-table/spectra", np_in / "read-table/packed",
                        args.out_dir, top_m=args.top_m, perm_spectra_map=perm_map, n_threads=n_threads,
                    )
                if args.only_panel in (None, "np500_perm_registered"):
                    reg_perm_map = build_registered_table_perm_map(np_c)
                    summary["eval"]["np500_perm_registered"] = prepack_eval_panel_v2(
                        "np500_perm_registered", se_model, bank, np_b, np_c,
                        np_in / "read-table/spectra", np_in / "read-table/packed",
                        args.out_dir, top_m=args.top_m, perm_spectra_map=reg_perm_map, n_threads=n_threads,
                    )

            if args.only_panel in (None, "sg_perm_issuer"):
                np_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
                summary["eval"]["sg_perm_issuer"] = prepack_sg_perm_issuer_v2(
                    se_model,
                    bank,
                    DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates/sg_perm.parquet",
                    REGISTERED_PERM_QUERIES,
                    np_in / "read-table/spectra",
                    args.out_dir,
                    top_m=args.top_m,
                    n_threads=n_threads,
                )

            if args.only_panel in (None, "w1"):
                w1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input")
                w1_pk = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
                w1_b = pl.read_parquet(w1_in / "bags.parquet")
                w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
                from scripts.w1_autopsy.inputs import load as w1_load

                pack = w1_load(DATA, include_v3=True)
                truth_keys = pack.rows.filter(pl.col("is_true")).select("bag_id", "ik14").unique().with_columns(pl.lit(True).alias("is_true"))
                w1_c = w1_c.join(truth_keys, on=["bag_id", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
                summary["eval"]["w1"] = prepack_eval_panel_v2(
                    "w1", se_model, bank, w1_b, w1_c,
                    w1_pk / "spectra", w1_pk / "packed",
                    args.out_dir, top_m=args.top_m, n_threads=n_threads,
                )
            print("[Prep v2 Eval DONE]", json.dumps(summary["eval"]), flush=True)

    summary["scope"] = sc.report()
    (args.out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[SpecDelta v2 Prep ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
