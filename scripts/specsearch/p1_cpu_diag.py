"""Phase 1 CPU Diagnostic (Q1: Admitted Catalogue Scaffold Ceiling + Q3A: Writer V5 512-Draw Anatomy)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdMolDescriptors

from casmi import usage
from casmi.chem import metric_keys, morgan_cache, pack_morgan
from casmi.denovo.tokens import Vocab
from casmi.e2s.isomers import IsomerStore
from casmi.fingerprint_bits import _bits, _popcount
from casmi.specworld.data import check_unsealed

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
OUT = DATA / "tmp/specsearch_20261129"
PACK = DATA / "tmp/writer_v5_v4_20261128/roles-fit/pack"
ANALOG = DATA / "tmp/writer_v5_v4_20261128/roles-fit/analog"
RAW = DATA / "tmp/np_denovo_20261128/clean-decode-grouped/z_np"
ISSUE = DATA / "tmp/np_denovo_20261128/issue-clean-grouped/z_np"


@njit(parallel=True)
def topk_tanimoto(query: np.ndarray, bank: np.ndarray, bank_bits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_q = len(query)
    idx = np.full((n_q, k), -1, np.int64)
    sim = np.full((n_q, k), -1.0, np.float32)
    for i in prange(n_q):
        a = query[i]
        ab = _bits(a)
        ranks = sim[i]
        rows = idx[i]
        for j in range(len(bank)):
            inter = 0
            for w in range(bank.shape[1]):
                inter += _popcount(a[w] & bank[j, w])
            union = ab + bank_bits[j] - inter
            s = inter / max(1, union)
            if s <= ranks[k - 1]:
                continue
            p = k - 1
            while p > 0 and s > ranks[p - 1]:
                ranks[p] = ranks[p - 1]
                rows[p] = rows[p - 1]
                p -= 1
            ranks[p] = s
            rows[p] = j
    return idx, sim


def tanimoto_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto between query fp a (32,) and bank fps b (M, 32)."""
    if len(b) == 0:
        return np.empty(0, dtype=np.float32)
    ab = int(np.bitwise_count(a).sum())
    bb = np.bitwise_count(b).sum(axis=1, dtype=np.int32)
    inter = np.bitwise_count(b & a[None, :]).sum(axis=1, dtype=np.int32)
    union = np.maximum(1, ab + bb - inter)
    return (inter / union).astype(np.float32)


def mcs_fraction(smi_truth: str, smi_cand: str | None) -> tuple[float, int, int]:
    """Return (mcs_atoms / truth_heavy, mcs_atoms, truth_heavy)."""
    if not smi_cand:
        return 0.0, 0, 0
    m1 = Chem.MolFromSmiles(smi_truth)
    m2 = Chem.MolFromSmiles(smi_cand)
    if m1 is None or m2 is None:
        return 0.0, 0, 0
    n1 = m1.GetNumHeavyAtoms()
    if n1 == 0:
        return 0.0, 0, 0
    res = rdFMCS.FindMCS(
        [m1, m2],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        matchValences=False,
    )
    nm = int(res.numAtoms) if not res.canceled else int(res.numAtoms)
    return nm / n1, nm, n1


def decode_pack_smiles(mol_ids: np.ndarray, vocab: Vocab, m_sp: np.ndarray, sp_off: np.ndarray, sp_tok: np.ndarray) -> list[str]:
    out = []
    for mid in mol_ids:
        s = int(m_sp[int(mid)])
        out.append(vocab.decode(sp_tok[int(sp_off[s]) : int(sp_off[s + 1])]))
    return out


def pack_smiles_fps(smiles_list: list[str], mc) -> np.ndarray:
    """Look up / compute packed uint64 (N, 32) Morgan-2 2048-bit fingerprints via shared cache."""
    if not smiles_list:
        return np.zeros((0, 32), dtype=np.uint64)
    uniq = sorted(set(smiles_list))
    rows = mc.rows(pl.Series("smiles", uniq), workers=1)
    cols = mc.columns()
    packed_uniq = pack_morgan(cols["idx"], cols["off"], rows)
    lut = {s: i for i, s in enumerate(uniq)}
    order = np.fromiter((lut[s] for s in smiles_list), dtype=np.int64, count=len(smiles_list))
    return packed_uniq[order]


def summary_stats(vals: np.ndarray, name: str) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    return {
        "name": name,
        "n": int(len(v)),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p75": float(np.quantile(v, 0.75)),
        "p90": float(np.quantile(v, 0.90)),
        "ge_050": int(np.sum(v >= 0.50)),
        "ge_065": int(np.sum(v >= 0.65)),
        "ge_080": int(np.sum(v >= 0.80)),
        "ge_050_pct": float(100.0 * np.mean(v >= 0.50)),
        "ge_065_pct": float(100.0 * np.mean(v >= 0.65)),
        "ge_080_pct": float(100.0 * np.mean(v >= 0.80)),
    }


def run_q3a(truths: pl.DataFrame, vocab: Vocab) -> dict:
    """Mutually exclusive anatomy of all 103,936 raw draws on z_np."""
    t0 = perf_counter()
    plans = pl.read_parquet(check_unsealed(RAW / "prompts.parquet"))
    truth_map = {int(r["qid"]): (r["formula"], r["mkey"]) for r in truths.iter_rows(named=True)}

    # Gather all draws across routes 0, 1, 2 (320, 128, 64)
    draws_per_route = (320, 128, 64)
    raw_records = []
    uniq_tokens: dict[bytes, str] = {}
    total_slots = 0
    incomplete_or_nan = 0

    for route, count in enumerate(draws_per_route):
        sub_p = plans.filter(pl.col("route") == route)
        with np.load(check_unsealed(RAW / f"formula-{route + 1}_w0p00.npz"), allow_pickle=False) as tape:
            qids = tape["qids"]
            ids = tape["ids"]
            done = tape["done"]
            score = tape["score_cond"]
        assert np.array_equal(qids, sub_p["qid"].to_numpy())
        formulas = sub_p["formula"].to_list()
        total_slots += len(qids) * count
        usable = done & np.isfinite(score)
        incomplete_or_nan += int(usable.size - int(usable.sum()))
        for i in range(len(qids)):
            qid = int(qids[i])
            p_form = formulas[i]
            for d_idx in np.flatnonzero(usable[i]):
                tok = ids[i, d_idx]
                tb = tok.tobytes()
                smi = uniq_tokens.get(tb)
                if smi is None:
                    smi = vocab.decode(tok)
                    uniq_tokens[tb] = smi
                raw_records.append((qid, route, int(d_idx), p_form, smi, float(score[i, d_idx])))

    # Parse every distinct SMILES once with RDKit
    uniq_smiles = sorted(set(uniq_tokens.values()))
    smi_info: dict[str, tuple[bool, str | None]] = {}
    valid_smiles_list = []
    for s in uniq_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            smi_info[s] = (False, None)
        else:
            f = rdMolDescriptors.CalcMolFormula(mol)
            smi_info[s] = (True, f)
            valid_smiles_list.append(s)

    # Metric keys for all valid SMILES (only those that match prompt formula to save CPU)
    prompt_valid_smiles = sorted({
        smi for (qid, _, _, p_form, smi, _) in raw_records
        if smi_info[smi][0] and smi_info[smi][1] == p_form
    })
    mkey_vals = metric_keys(prompt_valid_smiles, workers=4)
    smi_to_mkey = {
        s: (k.decode() if isinstance(k, bytes) else str(k))
        for s, k in zip(prompt_valid_smiles, mkey_vals, strict=True)
        if k
    }

    # Mutually exclusive classification
    counts = Counter()
    counts["total_slots"] = total_slots
    counts["incomplete_or_nonfinite"] = incomplete_or_nan
    seen_truth_keys: dict[int, set[str]] = {q: set() for q in truth_map}
    seen_any_prompt_keys: dict[int, set[str]] = {q: set() for q in truth_map}
    q_truth_prompt = set()
    q_truth_hit_raw = set()
    per_q_unique_right_form: dict[int, int] = {q: 0 for q in truth_map}

    # Sort by (qid, -score) or draw order? Use draw order (route, d_idx) to track unique vs duplicate
    for qid, route, d_idx, p_form, smi, sc in raw_records:
        t_form, t_key = truth_map[qid]
        if p_form == t_form:
            q_truth_prompt.add(qid)
        ok, calc_f = smi_info[smi]
        if not ok:
            counts["invalid_smiles"] += 1
            continue
        if calc_f != p_form:
            counts["valid_wrong_prompt_formula"] += 1
            continue
        mk = smi_to_mkey.get(smi)
        if not mk:
            counts["mkey_failed"] += 1
            continue
        if p_form != t_form:
            if mk in seen_any_prompt_keys[qid]:
                counts["wrong_prompt_route_dup"] += 1
            else:
                seen_any_prompt_keys[qid].add(mk)
                counts["wrong_prompt_route_unique"] += 1
            continue
        # Matches TRUTH formula!
        if mk in seen_truth_keys[qid]:
            counts["right_formula_dup_key"] += 1
        else:
            seen_truth_keys[qid].add(mk)
            per_q_unique_right_form[qid] += 1
            if mk == t_key:
                counts["right_formula_exact_truth_hit"] += 1
                q_truth_hit_raw.add(qid)
            else:
                counts["right_formula_unique_miss"] += 1

    completed = len(raw_records)
    pct = {k: round(100.0 * v / max(1, completed), 2) for k, v in counts.items() if k not in ("total_slots", "incomplete_or_nonfinite")}
    right_form_total = (
        counts["right_formula_dup_key"]
        + counts["right_formula_unique_miss"]
        + counts["right_formula_exact_truth_hit"]
    )
    rf_counts_arr = np.array([per_q_unique_right_form[q] for q in sorted(q_truth_prompt)], dtype=np.int32)
    return {
        "elapsed_s": round(perf_counter() - t0, 2),
        "completed_draws": completed,
        "distinct_decoded_smiles": len(uniq_smiles),
        "counts": dict(counts),
        "pct_of_completed": pct,
        "queries_with_truth_formula_in_prompts": len(q_truth_prompt),
        "queries_with_raw_exact_truth_hit": len(q_truth_hit_raw),
        "right_formula_valid_draws": right_form_total,
        "unique_right_formula_keys_on_routed_q": {
            "median": float(np.median(rf_counts_arr)) if len(rf_counts_arr) else 0.0,
            "mean": float(np.mean(rf_counts_arr)) if len(rf_counts_arr) else 0.0,
            "p25": float(np.quantile(rf_counts_arr, 0.25)) if len(rf_counts_arr) else 0.0,
            "p75": float(np.quantile(rf_counts_arr, 0.75)) if len(rf_counts_arr) else 0.0,
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        t0 = perf_counter()
        truths = (
            pl.read_parquet(check_unsealed(DATA / "tmp/c3_search_20261124/inputs/truths.parquet"))
            .filter(pl.col("pool") == "z_np")
            .sort("qid")
        )
        assert truths.height == 204
        offers = pl.read_parquet(check_unsealed(ISSUE / "offers-512.parquet"))
        donors_df = pl.read_parquet(check_unsealed(ISSUE / "donors.parquet")).sort("qid")
        assert donors_df["qid"].equals(truths["qid"])

        # Identify K48 hits vs 193 misses
        hit_qids = set(
            offers.join(truths.select("qid", "mkey"), on="qid", how="inner")
            .filter(pl.col("metric_key") == pl.col("mkey"))["qid"]
            .to_list()
        )
        k16_hit_qids = set(
            offers.filter(pl.col("source_rank") <= 16)
            .join(truths.select("qid", "mkey"), on="qid", how="inner")
            .filter(pl.col("metric_key") == pl.col("mkey"))["qid"]
            .to_list()
        )
        print(f"z_np clean V5 hits: K16={len(k16_hit_qids)}/204, K48={len(hit_qids)}/204, misses={204 - len(hit_qids)}", flush=True)

        # Build strict zero-exposure forbidden key set (V4 forbidden_keys + all outer truth keys)
        fk_arr = np.load(check_unsealed(DATA / "tmp/writer_v5_v4_20261128/roles-fit/forbidden_keys.npy"), allow_pickle=False)
        forbidden = {k.decode() if isinstance(k, bytes) else str(k) for k in fk_arr}
        all_c3_truths = pl.read_parquet(check_unsealed(DATA / "tmp/c3_search_20261124/inputs/truths.parquet"))
        forbidden.update(all_c3_truths["mkey"].to_list())
        forbidden_bytes = np.array(sorted(k.encode("ascii") for k in forbidden if len(k) == 14), dtype="|S14")
        print(f"Strict forbidden keys: {len(forbidden_bytes)}", flush=True)

        vocab = Vocab(tuple(json.loads((PACK / "vocab.json").read_text())["tokens"]))
        m_sp = np.load(PACK / "m_sp.npy", mmap_mode="r")
        sp_off = np.load(PACK / "sp_off.npy", mmap_mode="r")
        sp_tok = np.load(PACK / "sp_tok.npy", mmap_mode="r")
        mc = morgan_cache()

        # Truth FPs (204, 32)
        truth_smiles = truths["smiles"].to_list()
        truth_fps = pack_smiles_fps(truth_smiles, mc)
        truth_qids = truths["qid"].to_list()
        truth_mkeys = truths["mkey"].to_list()
        truth_formulas = truths["formula"].to_list()

        # 1. Writer V5's 4 spectral donors & 16 spectral donors
        print("Scoring Writer V5 4-donor and 16-donor spectral analogs...", flush=True)
        donor_lists = donors_df["donor_owner"].to_list()
        all_donor_ids = sorted({int(x) for lst in donor_lists for x in lst if int(x) >= 0})
        donor_smi_map = dict(zip(all_donor_ids, decode_pack_smiles(np.array(all_donor_ids), vocab, m_sp, sp_off, sp_tok), strict=True))
        donor_fp_arr = pack_smiles_fps([donor_smi_map[i] for i in all_donor_ids], mc)
        donor_fp_map = {i: donor_fp_arr[idx] for idx, i in enumerate(all_donor_ids)}

        w4_max_tan = np.zeros(204, dtype=np.float32)
        w4_best_smi: list[str | None] = [None] * 204
        w16_max_tan = np.zeros(204, dtype=np.float32)
        w16_best_smi: list[str | None] = [None] * 204
        for i, lst in enumerate(donor_lists):
            valid_ids = [int(x) for x in lst if int(x) >= 0]
            if valid_ids:
                fps_16 = np.stack([donor_fp_map[x] for x in valid_ids], axis=0)
                tans_16 = tanimoto_pairs(truth_fps[i], fps_16)
                j16 = int(np.argmax(tans_16))
                w16_max_tan[i] = tans_16[j16]
                w16_best_smi[i] = donor_smi_map[valid_ids[j16]]
                tans_4 = tans_16[: min(4, len(tans_16))]
                j4 = int(np.argmax(tans_4))
                w4_max_tan[i] = tans_4[j4]
                w4_best_smi[i] = donor_smi_map[valid_ids[j4]]

        # 2. Writer V5's own K48 offers
        print("Scoring Writer V5 K48 offers...", flush=True)
        offer_smiles_all = offers["smiles"].to_list()
        offer_fps_all = pack_smiles_fps(offer_smiles_all, mc)
        offer_qids_arr = offers["qid"].to_numpy()
        offer_ranks_arr = offers["source_rank"].to_numpy()
        qid_to_idx = {q: i for i, q in enumerate(truth_qids)}
        wk48_max_tan = np.zeros(204, dtype=np.float32)
        wk16_max_tan = np.zeros(204, dtype=np.float32)
        wk48_best_smi: list[str | None] = [None] * 204
        for i, q in enumerate(truth_qids):
            mask = offer_qids_arr == q
            if not np.any(mask):
                continue
            rows_q = np.flatnonzero(mask)
            tans = tanimoto_pairs(truth_fps[i], offer_fps_all[rows_q])
            j = int(np.argmax(tans))
            wk48_max_tan[i] = tans[j]
            wk48_best_smi[i] = offer_smiles_all[rows_q[j]]
            m16 = offer_ranks_arr[rows_q] <= 16
            if np.any(m16):
                wk16_max_tan[i] = float(tans[m16].max())

        # 3. Full admitted COCONUT+LOTUS (469k in IsomerStore, excluding forbidden_keys)
        print("Scanning full admitted COCONUT+LOTUS bank in IsomerStore...", flush=True)
        store = IsomerStore(check_unsealed(DATA / "e2s/isomers"), unmasked=True)
        np_rows = np.flatnonzero((store.flags & 6) != 0)
        # Filter out forbidden keys using ik14/key
        np_ik14 = store.ik14[np_rows]
        keep_np = ~np.isin(np_ik14, forbidden_bytes)
        np_rows = np_rows[keep_np]
        print(f"Admitted COCONUT+LOTUS rows (after strict embargo): {len(np_rows)}", flush=True)
        np_bank_fp = np.ascontiguousarray(store.fp[np_rows])
        np_bank_bits = np.bitwise_count(np_bank_fp).sum(axis=1, dtype=np.int32)
        cl_idx, cl_sim = topk_tanimoto(truth_fps, np_bank_fp, np_bank_bits, 4)
        del np_bank_fp, np_bank_bits
        cl_max_tan = cl_sim[:, 0]
        cl_best_rows = np_rows[cl_idx[:, 0]]
        cl_best_smi = store.smiles(cl_best_rows)
        cl_best_keys = [store.ik14[int(r)].decode("ascii") for r in cl_best_rows]
        assert not (set(cl_best_keys) & forbidden), "LEAK DETECTED in COCONUT/LOTUS bank!"

        # 4. Full clean measured library (236,187 donors in roles-fit/analog)
        print("Scanning full 236k clean measured spectral library...", flush=True)
        clean_lib = np.load(check_unsealed(ANALOG / "clean_lib.npy"))
        m_key_pack = np.load(check_unsealed(PACK / "m_key.npy"), allow_pickle=False)
        clean_mids = np.flatnonzero(clean_lib)
        # Double-check zero forbidden keys
        clean_keys_b = np.asarray(m_key_pack[clean_mids], dtype="|S14")
        keep_cl = ~np.isin(clean_keys_b, forbidden_bytes)
        clean_mids = clean_mids[keep_cl]
        print(f"Admitted clean measured library donors: {len(clean_mids)}", flush=True)
        lib_smiles = decode_pack_smiles(clean_mids, vocab, m_sp, sp_off, sp_tok)
        lib_fps = np.ascontiguousarray(pack_smiles_fps(lib_smiles, mc))
        lib_bits = np.bitwise_count(lib_fps).sum(axis=1, dtype=np.int32)
        lib_idx, lib_sim = topk_tanimoto(truth_fps, lib_fps, lib_bits, 4)
        del lib_fps, lib_bits
        lib_max_tan = lib_sim[:, 0]
        lib_best_smi = [lib_smiles[int(j)] for j in lib_idx[:, 0]]

        # 5. Admitted PubChem same-formula isomers (from IsomerStore)
        print("Scanning admitted PubChem/DB same-formula isomers...", flush=True)
        sf_max_tan = np.zeros(204, dtype=np.float32)
        sf_n_isomers = np.zeros(204, dtype=np.int32)
        sf_best_smi: list[str | None] = [None] * 204
        for i, form in enumerate(truth_formulas):
            try:
                g = store.group(form)
            except KeyError:
                continue
            rows = np.arange(g.start, g.start + g.reps, dtype=np.int64)
            if len(rows) == 0:
                continue
            iks = store.ik14[rows]
            rows = rows[~np.isin(iks, forbidden_bytes)]
            sf_n_isomers[i] = len(rows)
            if len(rows) == 0:
                continue
            fps = store.fp[rows]
            tans = tanimoto_pairs(truth_fps[i], fps)
            j = int(np.argmax(tans))
            sf_max_tan[i] = tans[j]
            sf_best_smi[i] = store.smiles([int(rows[j])])[0]

        # 6. Compute exact RDKit MCS fractions on best candidates for each bank
        print("Computing exact RDKit MCS fractions...", flush=True)
        w4_mcs = np.zeros(204, dtype=np.float32)
        cl_mcs = np.zeros(204, dtype=np.float32)
        cl_rem = np.zeros(204, dtype=np.int32)
        lib_mcs = np.zeros(204, dtype=np.float32)
        wk48_mcs = np.zeros(204, dtype=np.float32)
        truth_heavy = np.zeros(204, dtype=np.int32)
        for i, smi_t in enumerate(truth_smiles):
            f_cl, nm_cl, n1 = mcs_fraction(smi_t, cl_best_smi[i])
            truth_heavy[i] = n1
            cl_mcs[i] = f_cl
            cl_rem[i] = n1 - nm_cl
            w4_mcs[i] = mcs_fraction(smi_t, w4_best_smi[i])[0]
            lib_mcs[i] = mcs_fraction(smi_t, lib_best_smi[i])[0]
            wk48_mcs[i] = mcs_fraction(smi_t, wk48_best_smi[i])[0]

        # 7. Run Q3A: exact 512-draw anatomy
        print("Running Q3A: exact 512-draw anatomy...", flush=True)
        q3a = run_q3a(truths, vocab)

        # Save per-query table
        is_miss = np.array([q not in hit_qids for q in truth_qids], dtype=bool)
        df_out = pl.DataFrame({
            "qid": truth_qids,
            "truth_key": truth_mkeys,
            "truth_formula": truth_formulas,
            "truth_heavy": truth_heavy,
            "v5_k16_hit": [q in k16_hit_qids for q in truth_qids],
            "v5_k48_hit": [q in hit_qids for q in truth_qids],
            "w4_max_tan": w4_max_tan,
            "w4_mcs": w4_mcs,
            "w16_max_tan": w16_max_tan,
            "lib236k_max_tan": lib_max_tan,
            "lib236k_mcs": lib_mcs,
            "coconut_lotus_max_tan": cl_max_tan,
            "coconut_lotus_mcs": cl_mcs,
            "coconut_lotus_rem_atoms": cl_rem,
            "coconut_lotus_best_row": cl_best_rows.astype(np.int64),
            "pubchem_sf_n": sf_n_isomers,
            "pubchem_sf_max_tan": sf_max_tan,
            "union_cl_sf_max_tan": np.maximum(cl_max_tan, sf_max_tan),
            "union_all_cat_max_tan": np.maximum(np.maximum(cl_max_tan, sf_max_tan), lib_max_tan),
            "wk16_max_tan": wk16_max_tan,
            "wk48_max_tan": wk48_max_tan,
            "wk48_mcs": wk48_mcs,
        })
        df_out.write_parquet(OUT / "p1_q1_per_query.parquet")

        def mcs_stats(arr: np.ndarray, name: str) -> dict:
            a = np.asarray(arr, dtype=np.float64)
            return {
                "name": name,
                "median": float(np.median(a)),
                "mean": float(np.mean(a)),
                "ge_060": int(np.sum(a >= 0.60)),
                "ge_070": int(np.sum(a >= 0.70)),
                "ge_080": int(np.sum(a >= 0.80)),
                "ge_070_pct": float(100.0 * np.mean(a >= 0.70)),
            }

        # Summarize for BOTH all 204 and 193 misses
        report = {
            "elapsed_s": round(perf_counter() - t0, 2),
            "n_total": 204,
            "n_k16_hits": len(k16_hit_qids),
            "n_k48_hits": len(hit_qids),
            "n_k48_misses": int(is_miss.sum()),
            "q1_misses_193_tanimoto": {
                "writer_4_donors": summary_stats(w4_max_tan[is_miss], "writer_4_donors"),
                "spectral_16_donors": summary_stats(w16_max_tan[is_miss], "spectral_16_donors"),
                "measured_lib_236k": summary_stats(lib_max_tan[is_miss], "measured_lib_236k"),
                "coconut_lotus_469k": summary_stats(cl_max_tan[is_miss], "coconut_lotus_469k"),
                "pubchem_same_formula": summary_stats(sf_max_tan[is_miss], "pubchem_same_formula"),
                "union_all_admitted_cat": summary_stats(np.maximum(np.maximum(cl_max_tan, sf_max_tan), lib_max_tan)[is_miss], "union_all_admitted_cat"),
                "writer_k16_offers": summary_stats(wk16_max_tan[is_miss], "writer_k16_offers"),
                "writer_k48_offers": summary_stats(wk48_max_tan[is_miss], "writer_k48_offers"),
            },
            "q1_misses_193_mcs": {
                "writer_4_donors": mcs_stats(w4_mcs[is_miss], "writer_4_donors"),
                "measured_lib_236k": mcs_stats(lib_mcs[is_miss], "measured_lib_236k"),
                "coconut_lotus_469k": mcs_stats(cl_mcs[is_miss], "coconut_lotus_469k"),
                "writer_k48_offers": mcs_stats(wk48_mcs[is_miss], "writer_k48_offers"),
            },
            "q1_retrieval_gap_on_misses": {
                "cl_ge065_but_w4_lt050": int(np.sum((cl_max_tan[is_miss] >= 0.65) & (w4_max_tan[is_miss] < 0.50))),
                "cl_ge050_but_w4_lt050": int(np.sum((cl_max_tan[is_miss] >= 0.50) & (w4_max_tan[is_miss] < 0.50))),
                "cat_ge065_but_w4_lt065": int(np.sum((np.maximum(np.maximum(cl_max_tan, sf_max_tan), lib_max_tan)[is_miss] >= 0.65) & (w4_max_tan[is_miss] < 0.65))),
                "cl_rem_le_6": int(np.sum(cl_rem[is_miss] <= 6)),
                "cl_rem_le_10": int(np.sum(cl_rem[is_miss] <= 10)),
                "cl_rem_median": float(np.median(cl_rem[is_miss])),
            },
            "q3a_512_draw_anatomy": q3a,
        }
    report["scope"] = scope.report()
    (OUT / "p1_q1_q3a.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
