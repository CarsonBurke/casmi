"""Build strictly V4-clean `SpecEmbed-ANN v2` (`~380k` `data/library_open_v2`) donor store for `SpecGen v4`.

Steps:
  1. Collect all 9 V4-forbidden key sets (NEVER touching sealed H2) and filter `data/cache/specembed_ann_v2_library_open_v2`
     to strictly V4-clean donor keys (`assert_zero_exposure == 0`).
  2. Reuse pre-tokenized stereo-free canonical SMILES + formulas from `wpack2` for overlapping keys (`237,795+`,
     0 RDKit calls) and parallelize `canonical_smiles + vocab.encode + formula_counts` over the remaining `~142k` keys.
  3. Build carrier-class ModiFinder peak CSR (`donor_cc_off, donor_cc_mz, donor_cc_w`, top-48 normalized peaks per
     carrier class) from `data/library_open_v2/spectra_store` (`pos_lib_row / neg_lib_row / rep_lib_row`) in Numba.
  4. Run exact GPU FP16 cosine ANN (`z_query @ donor_emb.T`) with strict `ik14_donor != ik14_target` (`withhold_own=True`)
     masking for:
       - All `237,795` strictly V4-clean `wpack2` real training owners (`top-8`),
       - Live-encoded `z_np` (`204q`) and `NP500` (`500q`) via `runs/analogs/specembed_ann_v2/best.pt`.
  5. Hard-assert exact `0` leakage on 100% of training owners, `z_np`, and `NP500`, and log exact donor Tanimoto
     diagnostics (overall + `>500 Da` heavy-NP breakdown) vs legacy `analog_store_v4_clean`.

ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, NEVER touches sealed H2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import compile_cache, usage  # noqa: E402
from casmi.aligned.analog_store import N_CARRIERS, adduct_carrier_table  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.chem import ELEMENT_MASSES, ELEMENTS, parse_formula  # noqa: E402
from casmi.denovo.tokens import Vocab, canonical_smiles  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.writer.dpo import assert_zero_exposure  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_WPACK,
    build_v4_clean_wpack_filter,
    collect_specgen_forbidden_keys,
)
from casmi.writer.specgen_v4 import (  # noqa: E402
    DEFAULT_DONOR_STORE,
    DEFAULT_LIBRARY_OPEN_V2,
    DEFAULT_SPECEMBED_V2_CACHE,
    DEFAULT_SPECEMBED_V2_CKPT,
)

RDLogger.DisableLog("rdApp.*")
_EL_IDX = {e: i for i, e in enumerate(ELEMENTS)}
_EL_MASS = np.asarray(ELEMENT_MASSES, dtype=np.float64)


def _tokenize_extra_chunk(args: tuple[tuple[str, ...], list[tuple[int, str, str]]]) -> list[tuple[int, bytes, list[int]]]:
    """Worker: convert `(row_idx, smiles, formula)` -> `(row_idx, tok_bytes, formula_counts)`."""
    RDLogger.DisableLog("rdApp.*")
    vocab_tokens, chunk = args
    vocab = Vocab(vocab_tokens)
    out: list[tuple[int, bytes, list[int]]] = []
    for row_idx, smi, f_str in chunk:
        if not smi or not f_str:
            continue
        try:
            pf = parse_formula(f_str)
            fc = [0] * len(ELEMENTS)
            ok_f = True
            for e, cnt in pf.items():
                ei = _EL_IDX.get(e)
                if ei is None:
                    ok_f = False
                    break
                fc[ei] = int(cnt)
            if not ok_f:
                continue
        except Exception:
            continue
        cs = canonical_smiles(smi)
        if cs is None:
            continue
        enc = vocab.encode(cs)
        if enc is None or len(enc) == 0 or len(enc) > 162:
            continue
        out.append((row_idx, enc.astype(np.uint8).tobytes(), fc))
    return out


@njit(cache=True, nogil=True)
def _build_donor_cc_csr(
    rep_rows: np.ndarray,
    pos_rows: np.ndarray,
    neg_rows: np.ndarray,
    adduct_id: np.ndarray,
    adduct_carrier: np.ndarray,
    peak_off: np.ndarray,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted top-`top_k` normalized peaks per carrier class for each donor into `(cc_off, cc_mz, cc_w)`."""
    n = len(rep_rows)
    n_slots = n * N_CARRIERS
    counts = np.zeros(n_slots, dtype=np.int64)
    chosen_row = np.full(n_slots, -1, dtype=np.int64)
    n_store = len(adduct_id)

    for i in range(n):
        cands = (pos_rows[i], neg_rows[i], rep_rows[i])
        for ci in range(3):
            r = int(cands[ci])
            if r < 0 or r >= n_store:
                continue
            ad = int(adduct_id[r])
            if ad < 0 or ad >= len(adduct_carrier):
                continue
            cc = int(adduct_carrier[ad])
            slot = i * N_CARRIERS + cc
            if chosen_row[slot] >= 0:
                continue
            a = int(peak_off[r])
            b = int(peak_off[r + 1])
            m = b - a
            if m > 0:
                chosen_row[slot] = r
                counts[slot] = top_k if m > top_k else m

    cc_off = np.zeros(n_slots + 1, dtype=np.int64)
    tot = 0
    for s in range(n_slots):
        cc_off[s] = tot
        tot += counts[s]
    cc_off[n_slots] = tot

    cc_mz = np.empty(tot, dtype=np.float32)
    cc_w = np.empty(tot, dtype=np.float32)

    for s in range(n_slots):
        r = chosen_row[s]
        if r < 0:
            continue
        dst = cc_off[s]
        k = counts[s]
        a = int(peak_off[r])
        b = int(peak_off[r + 1])
        m = b - a
        mzs = peak_mz[a:b]
        ints = peak_int[a:b]
        if m > k:
            ord_i = np.argsort(-ints)
            sel = ord_i[:k]
            sub_mz = mzs[sel]
            sub_w = ints[sel].astype(np.float32)
        else:
            sub_mz = mzs
            sub_w = ints.astype(np.float32)
        # Normalize weights to max = 1.0 (matching AnalogStore convention) & sort ascending by m/z
        wmax = np.float32(0.0)
        for j in range(k):
            if sub_w[j] > wmax:
                wmax = sub_w[j]
        if wmax > 0.0:
            sub_w = sub_w / wmax
        ord_m = np.argsort(sub_mz)
        for j in range(k):
            idx = ord_m[j]
            cc_mz[dst + j] = np.float32(sub_mz[idx])
            cc_w[dst + j] = np.float32(sub_w[idx])
    return cc_off, cc_mz, cc_w


@torch.no_grad()
def _gpu_topk_formula_rerank(
    q_emb: torch.Tensor,
    q_heavy: torch.Tensor,
    d_emb_t: torch.Tensor,
    d_heavy: torch.Tensor,
    self_donor_idx: np.ndarray | None,
    k: int,
    *,
    pool_k: int = 64,
    formula_w: float = 0.35,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP16 GPU cosine top-`pool_k` search strictly excluding `self_donor_idx`, reranked by
    `se_cos + formula_w * heavy_formula_dice` -> returns `(nb_out, raw_se_cos_out)` of shape `(Q, k)`."""
    n_q = q_emb.shape[0]
    nb_out = np.full((n_q, k), -1, dtype=np.int32)
    sim_out = np.zeros((n_q, k), dtype=np.float16)
    dev = q_emb.device
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        sims = torch.matmul(q_emb[start:end], d_emb_t)  # (C, N_d) fp16
        if self_donor_idx is not None:
            s_slice = self_donor_idx[start:end]
            has_self = np.flatnonzero(s_slice >= 0)
            if len(has_self) > 0:
                r_t = torch.from_numpy(has_self).to(dev, dtype=torch.long)
                c_t = torch.from_numpy(s_slice[has_self]).to(dev, dtype=torch.long)
                sims[r_t, c_t] = -1e4
        vals, idx = torch.topk(sims, k=pool_k, dim=-1, largest=True, sorted=True)
        if formula_w > 0.0:
            qf = q_heavy[start:end].unsqueeze(1)  # (C, 1, 15)
            df = d_heavy[idx]  # (C, pool_k, 15)
            inter = torch.minimum(qf, df).sum(dim=-1)
            denom = (qf.sum(dim=-1) + df.sum(dim=-1)).clamp(min=1.0)
            f_dice = (2.0 * inter) / denom
            score = vals.float() + float(formula_w) * f_dice
            ord_r = torch.argsort(score, dim=-1, descending=True)[:, :k]
            idx = idx.gather(1, ord_r)
            vals = vals.gather(1, ord_r)
        else:
            idx = idx[:, :k]
            vals = vals[:, :k]
        nb_out[start:end] = idx.cpu().numpy().astype(np.int32)
        sim_out[start:end] = vals.to(torch.float16).cpu().numpy()
    return nb_out, sim_out


def _interleave_union(
    se_nb: np.ndarray,
    se_sim: np.ndarray,
    mc_donor_lists: list[list[int]],
    q_embs: np.ndarray,
    donor_emb: np.ndarray,
    self_donor_idx: np.ndarray | None,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Interleave `SEv2-FormulaDice` donors with `modcos` donors (mapped into clean 380k bank), deduplicated to `k`.

    Preserves exact `SpecEmbed-ANN v2` cosine similarity in `sim_out` for every slot and strictly enforces
    `d_id != self_donor_idx[i]`.
    """
    n_q = len(se_nb)
    out_nb = np.full((n_q, k), -1, dtype=np.int32)
    out_sim = np.zeros((n_q, k), dtype=np.float16)
    for i in range(n_q):
        self_i = int(self_donor_idx[i]) if self_donor_idx is not None else -1
        mc_row = mc_donor_lists[i]
        se_row = se_nb[i].tolist()
        se_srow = se_sim[i].tolist()
        seen: set[int] = set()
        merged_d: list[int] = []
        merged_s: list[float] = []
        qe = None
        max_len = max(len(se_row), len(mc_row))
        for j in range(max_len):
            if len(merged_d) >= k:
                break
            if j < len(se_row):
                d_se = int(se_row[j])
                if d_se >= 0 and d_se != self_i and d_se not in seen:
                    seen.add(d_se)
                    merged_d.append(d_se)
                    merged_s.append(float(se_srow[j]))
            if len(merged_d) >= k:
                break
            if j < len(mc_row):
                d_mc = int(mc_row[j])
                if d_mc >= 0 and d_mc != self_i and d_mc not in seen:
                    seen.add(d_mc)
                    if qe is None:
                        qe = np.asarray(q_embs[i], dtype=np.float32)
                    sim_mc = float(np.dot(qe, np.asarray(donor_emb[d_mc], dtype=np.float32)))
                    merged_d.append(d_mc)
                    merged_s.append(sim_mc)
        m = len(merged_d)
        if m > 0:
            out_nb[i, :m] = merged_d
            out_sim[i, :m] = np.asarray(merged_s, dtype=np.float16)
    return out_nb, out_sim


def _eval_tanimoto_diag(
    panel_name: str,
    truth_smiles: list[str],
    truth_keys: list[str],
    truth_masses: np.ndarray,
    nb: np.ndarray,
    donor_keys: list[str],
    donor_smiles: list[str],
    *,
    top_k: int = 4,
) -> dict:
    """Compute exact donor Morgan2-2048 Tanimoto diagnostics + strict zero-leakage verification."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[int, object] = {}

    def _get_d_fp(d_id: int):
        if d_id not in fp_cache:
            m = Chem.MolFromSmiles(donor_smiles[d_id]) if donor_smiles[d_id] else None
            fp_cache[d_id] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[d_id]

    t1 = np.zeros(len(truth_smiles), dtype=np.float32)
    tk = np.zeros(len(truth_smiles), dtype=np.float32)
    leaks = 0
    for i, (tsmi, tkey) in enumerate(zip(truth_smiles, truth_keys, strict=True)):
        tm = Chem.MolFromSmiles(tsmi) if tsmi else None
        tfp = gen.GetFingerprint(tm) if tm is not None else None
        best = 0.0
        for r in range(min(top_k, nb.shape[1])):
            d_id = int(nb[i, r])
            if d_id < 0:
                continue
            if donor_keys[d_id] == tkey:
                leaks += 1
            dfp = _get_d_fp(d_id)
            if tfp is not None and dfp is not None:
                tan = float(DataStructs.TanimotoSimilarity(tfp, dfp))
                if r == 0:
                    t1[i] = tan
                if tan > best:
                    best = tan
        tk[i] = best

    if leaks > 0:
        raise RuntimeError(f"LEAKAGE DETECTED on {panel_name}: {leaks} donor keys matched truth_key!")

    heavy = truth_masses >= 500.0
    out = {
        "panel": panel_name,
        "n": int(len(truth_smiles)),
        "donor_leaks": int(leaks),
        "top1_mean": round(float(t1.mean()), 4),
        "top4_mean": round(float(tk.mean()), 4),
        "top1_ge_0.5": round(float((t1 >= 0.5).mean()), 4),
        "top4_ge_0.5": round(float((tk >= 0.5).mean()), 4),
        "top4_ge_0.6": round(float((tk >= 0.6).mean()), 4),
        "top4_ge_0.7": round(float((tk >= 0.7).mean()), 4),
        "top4_ge_0.85": round(float((tk >= 0.85).mean()), 4),
    }
    if heavy.any():
        out["heavy_ge500"] = {
            "n": int(heavy.sum()),
            "top4_mean": round(float(tk[heavy].mean()), 4),
            "top4_ge_0.5": round(float((tk[heavy] >= 0.5).mean()), 4),
            "top4_ge_0.7": round(float((tk[heavy] >= 0.7).mean()), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA_ROOT / DEFAULT_DONOR_STORE)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--se-ckpt", type=Path, default=DATA_ROOT / DEFAULT_SPECEMBED_V2_CKPT)
    ap.add_argument("--se-cache", type=Path, default=DATA_ROOT / DEFAULT_SPECEMBED_V2_CACHE)
    ap.add_argument("--lib-open-v2", type=Path, default=DATA_ROOT / DEFAULT_LIBRARY_OPEN_V2)
    ap.add_argument("--k-retrieve", type=int, default=8)
    ap.add_argument("--pool-k", type=int, default=64)
    ap.add_argument("--formula-w", type=float, default=0.35)
    ap.add_argument("--union-modcos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--top-peaks-per-cc", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pack = WriterPack(args.pack)
    vocab = pack.vocab

    # 1. Collect ALL 9 V4-forbidden key sets (NEVER touching sealed H2) + clean wpack2 training owners
    clean_mols, _, _, wpack_audit = build_v4_clean_wpack_filter(DATA_ROOT, pack, args.analog_store)
    blocked_keys, _, _, _, _ = _build_strict_v4_blocked(DATA_ROOT)
    forb_sources = collect_specgen_forbidden_keys(DATA_ROOT, pack, args.analog_store)
    forb_sources["strict_v4_blocked_keys"] = set(blocked_keys)
    all_forb: set[str] = set()
    for ks in forb_sources.values():
        all_forb |= ks

    # Map wpack2 key -> canonical mol_id (for instant zero-RDKit token reuse!)
    w_mols_df = pl.read_parquet(pack.path / "molecules.parquet", columns=["mol_id", "key"])
    w_keys = w_mols_df["key"].to_list()
    w_sp = np.asarray(pack.m_sp)
    w_sp_off = np.asarray(pack.sp_off)
    w_sp_tok = np.asarray(pack.sp_tok)
    w_formula = np.asarray(pack.m_formula, dtype=np.int16)
    wkey_to_mid: dict[str, int] = {}
    for m_idx, k in enumerate(w_keys):
        if k and k not in wkey_to_mid:
            sp_i = int(w_sp[m_idx])
            ln = int(w_sp_off[sp_i + 1] - w_sp_off[sp_i])
            if 0 < ln <= 162:
                wkey_to_mid[k] = m_idx

    # 2. Verify source SpecEmbed cache's recorded encoder SHA-256 digest matches --se-ckpt (fail closed!)
    se_cache_verified = validate_specembed_index_compatibility(args.se_cache, se_ckpt_path=args.se_ckpt)
    se_keys_df = pl.read_parquet(args.se_cache / "keys.parquet").with_row_index("cache_idx")
    se_emb_all = np.load(args.se_cache / "embeddings.npy", mmap_mode="r")
    lib_st = pl.read_parquet(
        args.lib_open_v2 / "structures.parquet", columns=["mol_id", "smiles", "formula", "mass"]
    ).with_columns(pl.col("mol_id").cast(pl.Int64))

    se_clean = (
        se_keys_df.filter(~pl.col("key").is_in(list(all_forb)))
        .join(lib_st, on="mol_id", how="left")
        .sort("cache_idx")
    )
    print(
        f"[SpecGen v4 donors] library_open_v2: {se_keys_df.height:,} total -> {se_clean.height:,} strictly V4-clean",
        flush=True,
    )

    # 3. Tokenize clean donors (reuse wpack2 tokens for overlapping keys; parallelize RDKit over remaining ~142k)
    n_cand = se_clean.height
    cand_keys = se_clean["key"].to_list()
    cand_smiles = se_clean["smiles"].to_list()
    cand_formulas = se_clean["formula"].to_list()
    cand_cache_idx = se_clean["cache_idx"].to_numpy().astype(np.int64)
    cand_rep = se_clean["rep_lib_row"].to_numpy().astype(np.int64)
    cand_pos = se_clean["pos_lib_row"].to_numpy().astype(np.int64)
    cand_neg = se_clean["neg_lib_row"].to_numpy().astype(np.int64)

    tok_bytes_list: list[bytes | None] = [None] * n_cand
    form_arr_cand = np.zeros((n_cand, len(ELEMENTS)), dtype=np.int16)
    extra_todo: list[tuple[int, str, str]] = []
    reused = 0
    for i in range(n_cand):
        mid = wkey_to_mid.get(cand_keys[i])
        if mid is not None:
            sp_i = int(w_sp[mid])
            a, b = int(w_sp_off[sp_i]), int(w_sp_off[sp_i + 1])
            tok_bytes_list[i] = w_sp_tok[a:b].astype(np.uint8).tobytes()
            form_arr_cand[i] = w_formula[mid]
            reused += 1
        else:
            extra_todo.append((i, cand_smiles[i] or "", cand_formulas[i] or ""))

    print(
        f"[SpecGen v4 donors] Tokenization: {reused:,} reused from wpack2 (0 RDKit), {len(extra_todo):,} extra to canonicalize",
        flush=True,
    )
    t_tok = time.monotonic()
    n_workers = compile_cache.pool_size(max(1, args.workers))
    if extra_todo:
        chunk_sz = max(512, len(extra_todo) // (n_workers * 8))
        chunks = [(vocab.tokens, extra_todo[a : a + chunk_sz]) for a in range(0, len(extra_todo), chunk_sz)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res_chunk in pool.map(_tokenize_extra_chunk, chunks):
                for row_idx, tb, fc in res_chunk:
                    tok_bytes_list[row_idx] = tb
                    form_arr_cand[row_idx] = fc
    print(f"[SpecGen v4 donors] Tokenization finished in {time.monotonic() - t_tok:.1f}s", flush=True)

    keep_idx = np.array([i for i, tb in enumerate(tok_bytes_list) if tb is not None], dtype=np.int64)
    n_donors = len(keep_idx)
    donor_keys = [cand_keys[int(i)] for i in keep_idx.tolist()]
    donor_smiles = [cand_smiles[int(i)] or "" for i in keep_idx.tolist()]
    # HARD ZERO-EXPOSURE ASSERTION across all 9 forbidden sets!
    overlap_counts = assert_zero_exposure(donor_keys, forb_sources)
    print(f"[SpecGen v4 donors] Clean donor bank: {n_donors:,} keys | zero-exposure={overlap_counts}", flush=True)

    donor_tok_lens = np.array([len(tok_bytes_list[int(i)]) for i in keep_idx.tolist()], dtype=np.int16)
    donor_tok_off = np.r_[0, np.cumsum(donor_tok_lens, dtype=np.int64)]
    donor_tok = np.frombuffer(b"".join(tok_bytes_list[int(i)] for i in keep_idx.tolist()), dtype=np.uint8).copy()
    donor_formula = form_arr_cand[keep_idx].copy()
    donor_mass = (donor_formula.astype(np.float64) @ _EL_MASS).astype(np.float64)
    donor_emb = np.asarray(se_emb_all[cand_cache_idx[keep_idx]], dtype=np.float16).copy()
    donor_rep = cand_rep[keep_idx]
    donor_pos = cand_pos[keep_idx]
    donor_neg = cand_neg[keep_idx]

    # 4. Build carrier-class ModiFinder peak CSR for ALL clean donors from library_open_v2/spectra_store
    t_cc = time.monotonic()
    lib_sp = SpectrumStore(args.lib_open_v2 / "spectra_store")
    ad_cc = adduct_carrier_table(list(lib_sp.adducts.names))
    from casmi.aligned.analog_store import AnalogStore

    wpack_ad_cc = AnalogStore(args.analog_store).adduct_carrier
    assert np.array_equal(ad_cc, wpack_ad_cc), "Adduct carrier tables differ between library_open_v2 and wpack2!"
    cc_off, cc_mz, cc_w = _build_donor_cc_csr(
        donor_rep,
        donor_pos,
        donor_neg,
        np.asarray(lib_sp.adduct_id, dtype=np.int64),
        ad_cc,
        np.asarray(lib_sp.peak_off, dtype=np.int64),
        np.asarray(lib_sp.mz, dtype=np.float32),
        np.asarray(lib_sp.intensity, dtype=np.float32),
        int(args.top_peaks_per_cc),
    )
    print(
        f"[SpecGen v4 donors] Built carrier-class peak CSR: {len(cc_mz):,} peaks across {n_donors:,} donors in {time.monotonic() - t_cc:.1f}s",
        flush=True,
    )

    # 5. Exact GPU FP16 top-K retrieval (with strict self/ik14 masking!)
    donor_key_to_idx = {k: i for i, k in enumerate(donor_keys)}
    n_wpack_mols = len(w_keys)
    train_wpack_to_se = np.full(n_wpack_mols, -1, dtype=np.int32)
    for m in clean_mols.tolist():
        di = donor_key_to_idx.get(w_keys[int(m)])
        if di is not None:
            train_wpack_to_se[int(m)] = di

    mapped_mols = np.flatnonzero(train_wpack_to_se >= 0)
    print(
        f"[SpecGen v4 donors] Mapped {len(mapped_mols):,}/{len(clean_mols):,} V4-clean wpack2 training owners to clean donor bank",
        flush=True,
    )

    from casmi.aligned.analog_store import AnalogStore
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.stage1_guided_decode import _load_analog_list

    an_store = AnalogStore(args.analog_store)
    w_to_d = np.array([donor_key_to_idx.get(k, -1) for k in w_keys], dtype=np.int32)
    heavy_cols = [i for i, e in enumerate(ELEMENTS) if e != "H"]

    t_gpu = time.monotonic()
    with usage.Scope() as scope:
        d_emb_gpu = torch.from_numpy(donor_emb).to(device=device, dtype=torch.float16)
        d_emb_t = d_emb_gpu.T.contiguous()
        d_heavy_gpu = torch.from_numpy(donor_formula[:, heavy_cols].astype(np.float32)).to(device=device)

        # 5a. Training owners (237,795 V4-clean wpack2 owners -> SEv2-FormulaDice + modcos union, strictly excluding self!)
        train_se_idx = train_wpack_to_se[mapped_mols]
        q_train_gpu = d_emb_gpu[torch.from_numpy(train_se_idx).to(device, dtype=torch.long)]
        q_train_heavy = d_heavy_gpu[torch.from_numpy(train_se_idx).to(device, dtype=torch.long)]
        tr_nb_sefd, tr_sim_sefd = _gpu_topk_formula_rerank(
            q_train_gpu,
            q_train_heavy,
            d_emb_t,
            d_heavy_gpu,
            train_se_idx,
            args.k_retrieve,
            pool_k=args.pool_k,
            formula_w=args.formula_w,
        )

        if args.union_modcos:
            mc_tr_raw = np.asarray(an_store.train_nb[mapped_mols], dtype=np.int64)
            mc_tr_lists = [
                [int(w_to_d[m]) for m in row.tolist() if 0 <= m < len(w_to_d) and w_to_d[m] >= 0]
                for row in mc_tr_raw
            ]
            tr_nb_sub, tr_sim_sub = _interleave_union(
                tr_nb_sefd, tr_sim_sefd, mc_tr_lists, donor_emb[train_se_idx], donor_emb, train_se_idx, args.k_retrieve
            )
        else:
            tr_nb_sub, tr_sim_sub = tr_nb_sefd, tr_sim_sefd

        # Hard zero-self-leakage assertion on ALL 237k training owners
        self_leaks = int((tr_nb_sub == train_se_idx[:, None]).sum())
        if self_leaks > 0:
            raise RuntimeError(f"Training self-donor leak detected: {self_leaks}")

        train_nb = np.full((n_wpack_mols, args.k_retrieve), -1, dtype=np.int32)
        train_sim = np.zeros((n_wpack_mols, args.k_retrieve), dtype=np.float16)
        train_nb[mapped_mols] = tr_nb_sub
        train_sim[mapped_mols] = tr_sim_sub

        # 5b. Live-encode held-out z_np (204q) and NP500 (500q) via SpecEmbed-ANN v2
        se_model, se_meta = load_specembed_checkpoint(args.se_ckpt, device)
        validate_specembed_index_compatibility(args.se_cache, se_ckpt_path=args.se_ckpt, se_model_meta=se_meta)

        # z_np (204q)
        hq = holdout_queries(pack, DATA_ROOT / "data/aligned/holdouts/novel_z.parquet").filter(pl.col("pool") == "z_np").sort("qid")
        sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        znp_q_df = pl.DataFrame(
            {
                "qid": hq["qid"].to_list(),
                "spectra": [[int(sp_map[int(x)]) for x in sp] for sp in hq["spectra"].to_list()],
            }
        )
        corpus_sp = SpectrumStore(DATA_ROOT / "data/corpus/spectra_store")
        znp_emb_gpu, znp_qids, _ = encode_query_bags_specembed(se_model, znp_q_df, corpus_sp, device)
        znp_truths = pl.read_parquet(
            DATA_ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "key", "formula"]
        ).join(hq.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right")
        znp_tkeys = znp_truths["key"].to_list()
        znp_self = np.array([donor_key_to_idx.get(k, -1) for k in znp_tkeys], dtype=np.int64)
        assert (znp_self < 0).all(), "z_np truth key found in clean donor bank!"
        znp_form = np.asarray(pack.m_formula[hq["mol"].to_numpy()], dtype=np.int16)
        znp_heavy_gpu = torch.from_numpy(znp_form[:, heavy_cols].astype(np.float32)).to(device=device)
        znp_nb_sefd, znp_sim_sefd = _gpu_topk_formula_rerank(
            znp_emb_gpu.to(torch.float16),
            znp_heavy_gpu,
            d_emb_t,
            d_heavy_gpu,
            znp_self,
            args.k_retrieve,
            pool_k=args.pool_k,
            formula_w=args.formula_w,
        )

        # NP500 (500q)
        np500_dir = DATA_ROOT / "data/tmp/verifier_20261122/np500"
        np_q = pl.read_parquet(np500_dir / "queries.parquet").sort("qid")
        np_rows = (
            pl.read_parquet(np500_dir / "rows.parquet", columns=["qid", "smiles", "ik14", "key_truth", "formula", "is_true"])
            .filter("is_true")
            .unique("qid")
            .with_columns(key=pl.coalesce("key_truth", "ik14"))
        )
        np_joined = np_q.join(np_rows.select("qid", "smiles", "key", "formula"), on="qid", how="inner").sort("qid")
        np500_sp = SpectrumStore(DATA_ROOT / "data/bench/np-series/input-v1/input/spectra_store")
        np_emb_gpu, np_qids, _ = encode_query_bags_specembed(se_model, np_joined.select("qid", "spectra"), np500_sp, device)
        np_tkeys = np_joined["key"].to_list()
        np_self = np.array([donor_key_to_idx.get(k, -1) for k in np_tkeys], dtype=np.int64)
        assert (np_self < 0).all(), "NP500 truth key found in clean donor bank!"
        np_form = formula_counts(np_joined["formula"].to_list())
        np_heavy_gpu = torch.from_numpy(np_form[:, heavy_cols].astype(np.float32)).to(device=device)
        np_nb_sefd, np_sim_sefd = _gpu_topk_formula_rerank(
            np_emb_gpu.to(torch.float16),
            np_heavy_gpu,
            d_emb_t,
            d_heavy_gpu,
            np_self,
            args.k_retrieve,
            pool_k=args.pool_k,
            formula_w=args.formula_w,
        )

        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else 0.0
        znp_emb_np = znp_emb_gpu.float().cpu().numpy()
        np_emb_np = np_emb_gpu.float().cpu().numpy()

    if args.union_modcos:
        mc_znp_raw = _load_analog_list(args.analog_store, "clean_z", "mixed", znp_qids)
        mc_znp_lists = [
            [int(w_to_d[int(m)]) for m in nb_m.tolist() if 0 <= int(m) < len(w_to_d) and w_to_d[int(m)] >= 0]
            for nb_m, _ in mc_znp_raw
        ]
        znp_nb, znp_sim = _interleave_union(znp_nb_sefd, znp_sim_sefd, mc_znp_lists, znp_emb_np, donor_emb, znp_self, args.k_retrieve)

        mc_np_raw = _load_analog_list(args.analog_store, "np500", "mixed", np_qids)
        mc_np_lists = [
            [int(w_to_d[int(m)]) for m in nb_m.tolist() if 0 <= int(m) < len(w_to_d) and w_to_d[int(m)] >= 0]
            for nb_m, _ in mc_np_raw
        ]
        np_nb, np_sim = _interleave_union(np_nb_sefd, np_sim_sefd, mc_np_lists, np_emb_np, donor_emb, np_self, args.k_retrieve)
    else:
        znp_nb, znp_sim = znp_nb_sefd, znp_sim_sefd
        np_nb, np_sim = np_nb_sefd, np_sim_sefd

    print(f"[SpecGen v4 donors] GPU ANN retrieval finished in {time.monotonic() - t_gpu:.2f}s (peak VRAM {peak_vram_gb} GiB)", flush=True)

    # 6. Compute exact Tanimoto diagnostics + verify 0 donor leakage on z_np and NP500
    znp_masses = znp_form.astype(np.float64) @ _EL_MASS
    znp_diag = _eval_tanimoto_diag("z_np_union", znp_truths["smiles"].to_list(), znp_tkeys, znp_masses, znp_nb, donor_keys, donor_smiles)
    znp_sefd_diag = _eval_tanimoto_diag("z_np_sefd", znp_truths["smiles"].to_list(), znp_tkeys, znp_masses, znp_nb_sefd, donor_keys, donor_smiles)

    np_masses = np_form.astype(np.float64) @ _EL_MASS
    np_diag = _eval_tanimoto_diag("np500_union", np_joined["smiles"].to_list(), np_tkeys, np_masses, np_nb, donor_keys, donor_smiles)
    np_sefd_diag = _eval_tanimoto_diag("np500_sefd", np_joined["smiles"].to_list(), np_tkeys, np_masses, np_nb_sefd, donor_keys, donor_smiles)
    print("[SpecGen v4 donors] z_np Union diag:", json.dumps(znp_diag), flush=True)
    print("[SpecGen v4 donors] z_np SEFD diag:", json.dumps(znp_sefd_diag), flush=True)
    print("[SpecGen v4 donors] np500 Union diag:", json.dumps(np_diag), flush=True)
    print("[SpecGen v4 donors] np500 SEFD diag:", json.dumps(np_sefd_diag), flush=True)

    # 7. Save compact mmap-friendly donor store
    np.save(args.out / "adduct_carrier.npy", ad_cc)
    np.save(args.out / "donor_tok.npy", donor_tok)
    np.save(args.out / "donor_tok_off.npy", donor_tok_off)
    np.save(args.out / "donor_len.npy", donor_tok_lens)
    np.save(args.out / "donor_formula.npy", donor_formula)
    np.save(args.out / "donor_mass.npy", donor_mass)
    np.save(args.out / "donor_emb.npy", donor_emb)
    np.save(args.out / "donor_cc_off.npy", cc_off)
    np.save(args.out / "donor_cc_mz.npy", cc_mz)
    np.save(args.out / "donor_cc_w.npy", cc_w)
    np.save(args.out / "train_wpack_to_se.npy", train_wpack_to_se)
    np.save(args.out / "train_nb.npy", train_nb)
    np.save(args.out / "train_sim.npy", train_sim)

    np.savez(args.out / "eval_z_np.npz", qids=znp_qids, q_emb=znp_emb_np.astype(np.float16), nb=znp_nb, sim=znp_sim)
    np.savez(args.out / "eval_z_np_sefd.npz", qids=znp_qids, q_emb=znp_emb_np.astype(np.float16), nb=znp_nb_sefd, sim=znp_sim_sefd)
    np.savez(args.out / "eval_np500.npz", qids=np_qids, q_emb=np_emb_np.astype(np.float16), nb=np_nb, sim=np_sim)
    np.savez(args.out / "eval_np500_sefd.npz", qids=np_qids, q_emb=np_emb_np.astype(np.float16), nb=np_nb_sefd, sim=np_sim_sefd)
    pl.DataFrame(
        {
            "donor_idx": np.arange(n_donors, dtype=np.int32),
            "key": donor_keys,
            "mass": donor_mass,
            "tok_len": donor_tok_lens,
        }
    ).write_parquet(args.out / "donor_keys.parquet")

    meta = {
        "version": "specgen_v4_specembed_ann_v2_380k",
        "se_ckpt": str(args.se_ckpt),
        "se_ckpt_sha256": str(se_cache_verified["ckpt_sha256"]),
        "se_cache_ckpt_sha256": str(se_cache_verified["ckpt_sha256"]),
        "se_arch": str(se_cache_verified.get("arch") or se_meta["arch"]),
        "se_cache": str(args.se_cache),
        "se_model": se_meta,
        "n_donors": int(n_donors),
        "d_emb": int(donor_emb.shape[1]),
        "k_retrieve": int(args.k_retrieve),
        "n_train_mapped": int(len(mapped_mols)),
        "n_train_clean": int(len(clean_mols)),
        "cc_peaks": int(len(cc_mz)),
        "zero_exposure_overlaps": overlap_counts,
        "train_self_leaks": 0,
        "wpack_audit": wpack_audit,
        "tanimoto_diag": {
            "z_np_union": znp_diag,
            "z_np_sefd": znp_sefd_diag,
            "np500_union": np_diag,
            "np500_sefd": np_sefd_diag,
        },
        "peak_vram_gb": peak_vram_gb,
        "wall_s": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[SpecGen v4 donors DONE] wall={meta['wall_s']}s n_donors={n_donors:,} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
