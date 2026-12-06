"""Phase 1 CPU Signal, Coverage & Causal-Control Diagnostic for SpecDelta v1.

Measures on H1-k128, NP500-k128, W1 Strict (2,736q), and SwapGuard (k64 & k128):
  1. Analog witness coverage (all queries AND specifically on Fwd6b errors where rank > 1):
     - Narrow ModiFinder (`|Delta_m| >= 0.5`, `>=2` conserved & `>=1` shifted peaks)
     - Broad multi-donor (`M=6`: conserved + shifted + novel + vanished-ion witnesses)
  2. Zero-parameter physical consistency score (`sdelta_raw`, `sdelta_with_expl`):
     - Standalone MRR@25 & within-formula isomer AUC
     - Orthogonal blend gain on top of `Fwd6b` (`fwd6_lce_bilat`)
  3. Causal controls on H1 & NP500:
     - `mirror_shift` (`Delta_m -> -Delta_m`)
     - `shuffle_atoms` (random permutation of candidate `atom_cons`)
  4. Strict SwapGuard (`k64 & k128` right vs matched different-formula/mass `perm`):
     - `right_mrr`, `perm_mrr`, `med_rho`, `z_perm_true`

STRICT COMPLIANCE: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `in_library`,
strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_embargo_mask_library_open_v2.npy`),
NEVER touching sealed H2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import RDLogger
from scipy.stats import spearmanr

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.compile_cache import grant  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.specdelta import (  # noqa: E402
    N_PAIR_FEATURES,
    build_consensus_from_packed,
    encode_packed_spectra_specembed,
    load_v4_h2_embargo_keys,
    merge_peaks_sorted,
    score_candidate_against_analogs,
    wl_hashes_from_smiles,
)

RDLogger.DisableLog("rdApp.*")

DATA = _DATA_ROOT / "data"
SE3_CKPT = _DATA_ROOT / "runs/analogs/specembed_ann_v3/best.pt"
LIB_SE3_DIR = DATA / "cache/specembed_ann_v3_library_open_v2"
FWD6_DIR = DATA / "tmp/forward_v6_20261204/eval_scores_v6b"


def expected_rr25_canonical(
    df: pl.DataFrame,
    q_col: str,
    t_col: str,
    sc_col: str,
    denom: int,
    *,
    key_col: str = "ik14",
) -> float:
    agg = df.group_by([q_col, key_col]).agg(
        pl.col(sc_col).max().alias("_sc"),
        pl.col(t_col).any().alias("_t"),
    )
    tot_rr = 0.0
    for _, grp in agg.group_by(q_col, maintain_order=False):
        tr = grp["_t"].to_numpy()
        if not tr.any():
            continue
        sc = grp["_sc"].to_numpy().astype(np.float64)
        t_sc = float(sc[tr].max())
        gt = int((sc > t_sc).sum())
        eq = int((sc == t_sc).sum())
        ranks = np.arange(gt + 1, gt + eq + 1, dtype=np.float64)
        tot_rr += float(np.where(ranks <= 25.0, 1.0 / ranks, 0.0).mean())
    return tot_rr / float(max(1, denom))


def within_formula_auc(
    df: pl.DataFrame,
    q_col: str,
    t_col: str,
    sc_col: str,
    *,
    formula_col: str = "formula",
    key_col: str = "ik14",
) -> tuple[float, int]:
    """Mean per-query pairwise AUC of truth vs same-formula rivals (ties = 0.5)."""
    agg = df.group_by([q_col, key_col]).agg(
        pl.col(sc_col).max().alias("_sc"),
        pl.col(t_col).any().alias("_t"),
        pl.col(formula_col).first().alias("_f"),
    )
    aucs: list[float] = []
    for _, grp in agg.group_by(q_col, maintain_order=False):
        tr = grp["_t"].to_numpy()
        if not tr.any():
            continue
        forms = grp["_f"].to_numpy()
        tf = forms[tr][0]
        sf = forms == tf
        rivals = (~tr) & sf
        if not rivals.any():
            continue
        sc = grp["_sc"].to_numpy().astype(np.float64)
        t_sc = float(sc[tr].max())
        r_sc = sc[rivals]
        auc = float(((t_sc > r_sc).sum() + 0.5 * (t_sc == r_sc).sum()) / len(r_sc))
        aucs.append(auc)
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def _swapguard_metrics(right_df: pl.DataFrame, perm_df: pl.DataFrame, col: str, id_col: str = "bag_id") -> dict:
    r_mrr = expected_rr25_canonical(right_df, id_col, "is_true", col, right_df[id_col].n_unique())
    p_mrr = expected_rr25_canonical(perm_df, id_col, "is_true", col, perm_df[id_col].n_unique())
    j = right_df.select(id_col, "ik14", "is_true", r=pl.col(col)).join(
        perm_df.select(id_col, "ik14", p=pl.col(col)), on=[id_col, "ik14"], how="inner"
    )
    rhos: list[float] = []
    z_trues: list[float] = []
    for _, grp in j.group_by(id_col, maintain_order=False):
        rv = grp["r"].to_numpy()
        pv = grp["p"].to_numpy()
        if len(rv) >= 3 and np.std(rv) > 1e-8 and np.std(pv) > 1e-8:
            rho = float(spearmanr(rv, pv).statistic)
            if np.isfinite(rho):
                rhos.append(rho)
        tr = grp["is_true"].to_numpy()
        if tr.any() and np.std(pv) > 1e-8:
            z = float((pv[tr].max() - pv.mean()) / pv.std())
            if np.isfinite(z):
                z_trues.append(z)
    med_rho = float(np.median(rhos)) if rhos else 0.0
    z_perm_true = float(np.mean(z_trues)) if z_trues else 0.0
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "med_rho": round(med_rho, 5),
        "z_perm_true": round(z_perm_true, 5),
        "pass_strict": bool(p_mrr <= 0.095 and med_rho <= 0.100 and z_perm_true <= 0.020),
    }


def _build_matched_swapguard_perm(bags_df: pl.DataFrame) -> dict[int, list[int]]:
    bids = bags_df["bag_id"].to_list()
    scans = bags_df["spectra"].to_list()
    forms = bags_df["truth_formula"].to_list() if "truth_formula" in bags_df.columns else [""] * len(bids)
    pmzs = bags_df["precursor_mz"].to_list() if "precursor_mz" in bags_df.columns else [0.0] * len(bids)
    n = len(bids)
    perm_map: dict[int, list[int]] = {}
    for i in range(n):
        fi = str(forms[i])
        mi = float(pmzs[i])
        chosen = (i + 1) % n
        for off in range(1, n):
            j = (i + off) % n
            fj = str(forms[j])
            mj = float(pmzs[j])
            if (fi and fj and fi != fj) or abs(mi - mj) > 1.0:
                chosen = j
                break
        perm_map[int(bids[i])] = [int(s) for s in scans[chosen]]
    return perm_map


def _topk_cpu(z_q: np.ndarray, emb_mmap: np.ndarray, blocked: np.ndarray, top_n: int = 24, chunk: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Chunked exact cosine top-K on CPU (float32 matmul)."""
    n_q = z_q.shape[0]
    best_v = np.full((n_q, top_n), -1e9, dtype=np.float32)
    best_i = np.zeros((n_q, top_n), dtype=np.int64)
    zq = np.asarray(z_q, dtype=np.float32)
    n_lib = emb_mmap.shape[0]
    for c0 in range(0, n_lib, chunk):
        c1 = min(c0 + chunk, n_lib)
        eb = np.asarray(emb_mmap[c0:c1], dtype=np.float32)
        sims = zq @ eb.T
        blk = blocked[c0:c1]
        if blk.any():
            sims[:, blk] = -1e9
        kc = min(top_n, c1 - c0)
        part = np.argpartition(-sims, kc - 1, axis=1)[:, :kc]
        vals = np.take_along_axis(sims, part, axis=1)
        idxs = part + c0
        cv = np.concatenate([best_v, vals], axis=1)
        ci = np.concatenate([best_i, idxs], axis=1)
        top_p = np.argpartition(-cv, top_n - 1, axis=1)[:, :top_n]
        tv = np.take_along_axis(cv, top_p, axis=1)
        ti = np.take_along_axis(ci, top_p, axis=1)
        ord_p = np.argsort(-tv, axis=1)
        best_v = np.take_along_axis(tv, ord_p, axis=1)
        best_i = np.take_along_axis(ti, ord_p, axis=1)
    return best_v, best_i


class LibraryAnalogBank:
    """Strictly V4+H2-embargoed library_open_v2 analog bank with lazy WL-hash + peak caching."""

    def __init__(self, data_root: Path) -> None:
        self.forbid, self.sha_info = load_v4_h2_embargo_keys(data_root, verify_sha256=True)
        validate_specembed_index_compatibility(check_unsealed(LIB_SE3_DIR), se_ckpt_path=check_unsealed(SE3_CKPT))

        se_keys = pl.read_parquet(check_unsealed(LIB_SE3_DIR / "keys.parquet"))
        lib_struct = pl.read_parquet(
            check_unsealed(data_root / "library_open_v2/structures.parquet"),
            columns=["mol_id", "smiles", "mass", "key"],
        )
        df = se_keys.join(lib_struct.select("mol_id", "smiles", "mass"), on="mol_id", how="left", maintain_order="left")
        self.keys = [str(k)[:14] for k in df["key"].to_list()]
        self.smiles = [str(s or "") for s in df["smiles"].to_list()]
        self.masses = df["mass"].fill_null(0.0).to_numpy().astype(np.float64)
        self.pos_row = df["pos_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
        self.neg_row = df["neg_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
        self.rep_row = df["rep_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
        self.blocked = np.array(
            [(k in self.forbid) or (not s) or (m <= 0.0) for k, s, m in zip(self.keys, self.smiles, self.masses, strict=True)],
            dtype=np.bool_,
        )
        # Hard invariant: 0 forbidden keys unblocked
        assert not bool(np.any(~self.blocked & np.array([k in self.forbid for k in self.keys], dtype=np.bool_)))
        self.emb = np.load(check_unsealed(LIB_SE3_DIR / "embeddings.npy"), mmap_mode="r")
        self.lib_store = SpectrumStore(check_unsealed(data_root / "library_open_v2/spectra_store"))

        self._wl_cache: dict[int, tuple[np.ndarray, float] | None] = {}
        self._peak_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}

    def get_wl(self, lib_idx: int) -> tuple[np.ndarray, float] | None:
        if lib_idx not in self._wl_cache:
            res = wl_hashes_from_smiles(self.smiles[lib_idx])
            self._wl_cache[lib_idx] = res
        return self._wl_cache[lib_idx]

    def get_peaks(self, lib_idx: int, is_neg: bool, max_peaks: int = 64) -> tuple[np.ndarray, np.ndarray]:
        ck = (lib_idx, is_neg)
        if ck not in self._peak_cache:
            r = int(self.neg_row[lib_idx] if is_neg else self.pos_row[lib_idx])
            if r < 0:
                r = int(self.rep_row[lib_idx])
            if r < 0 or r >= len(self.lib_store):
                self._peak_cache[ck] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32))
            else:
                lo = int(self.lib_store.peak_off[r])
                hi = int(self.lib_store.peak_off[r + 1])
                mz = np.asarray(self.lib_store.mz[lo:hi], dtype=np.float64)
                inten = np.asarray(self.lib_store.intensity[lo:hi], dtype=np.float32)
                w = np.sqrt(np.maximum(inten, 0.0))
                self._peak_cache[ck] = merge_peaks_sorted(mz, w, max_peaks=max_peaks)
        return self._peak_cache[ck]


def score_panel_phase1(
    panel_name: str,
    se_model: torch.nn.Module,
    bank: LibraryAnalogBank,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    *,
    top_m: int = 6,
    perm_spectra_map: dict[int, list[int]] | None = None,
    mirror_shift: bool = False,
    shuffle_atoms_seed: int = 0,
    n_threads: int = 8,
) -> tuple[pl.DataFrame, dict]:
    t0 = time.monotonic()
    mol_store = PackedStore(check_unsealed(packed_dir), sort_formulas=True)
    spectra = PackedSpectra.load(check_unsealed(spectra_dir))

    # Group candidates by bag_id
    row_col = "mol_row" if "mol_row" in cands_df.columns else "row"
    key_col = "key" if "key" in cands_df.columns else "ik14"
    has_true = "is_true" in cands_df.columns
    has_qid = "qid" in cands_df.columns
    has_form = "formula" in cands_df.columns
    sel = (
        ["bag_id", row_col, "ik14", key_col]
        + (["is_true"] if has_true else [])
        + (["qid"] if has_qid else [])
        + (["formula"] if has_form else [])
    )
    sel = list(dict.fromkeys(sel))

    cand_groups: dict[int, tuple[list[int], list[str], list[str], list[bool], list[int], list[str]]] = {}
    for kt, grp in cands_df.select(sel).group_by("bag_id", maintain_order=False):
        bid = int(kt[0])
        mrows = [int(x) for x in grp[row_col].to_list()]
        iks = [str(x) for x in grp["ik14"].to_list()]
        keys = [str(x)[:14] for x in grp[key_col].to_list()]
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
        scans = list(perm_spectra_map[bid]) if (perm_spectra_map is not None and bid in perm_spectra_map) else [int(s) for s in row[1]]
        if not scans:
            continue
        active_bids.append(bid)
        scan_lists.append(scans)

    # 1. Encode query bags with SpecEmbed-v3 (query spectrum ONLY!)
    z_q_t, q_is_neg = encode_packed_spectra_specembed(
        se_model, scan_lists, spectra, torch.device("cpu"), batch_size=2048, use_fp16=False
    )
    z_q = z_q_t.numpy()

    # 2. Retrieve top-24 V4+H2-clean library_open_v2 analogs (query spectrum ONLY!)
    top_v, top_i = _topk_cpu(z_q, bank.emb, bank.blocked, top_n=max(16, top_m * 3))

    # 3. Pre-warm WL hashes & peaks for all unique retrieved analogs (single-threaded RDKit once per unique analog)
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
            # Prefer polarity-matched analog when available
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

    # 4. Score every bag's candidates against its top-M analogs in parallel (Numba nogil)
    def _process_bag(qi: int) -> tuple[list, dict]:
        bid = active_bids[qi]
        mrows, iks, keys, trs, qids, forms = cand_groups[bid]
        mz_q, w_q, pmz_q, c_mass, _ = build_consensus_from_packed(spectra, scan_lists[qi], max_peaks=64)
        is_neg = bool(q_is_neg[qi])
        analogs = q_analogs[qi]
        m_cnt = len(analogs)

        # Pack the M analogs once per bag
        ana_sim = np.zeros(m_cnt, dtype=np.float32)
        ana_mass = np.zeros(m_cnt, dtype=np.float64)
        ana_keys: list[str] = []
        p_mzs: list[np.ndarray] = []
        p_ws: list[np.ndarray] = []
        p_off = np.zeros(m_cnt + 1, dtype=np.int32)
        a_hs: list[np.ndarray] = []
        a_off = np.zeros(m_cnt + 1, dtype=np.int32)

        for m, (li, sim, ak) in enumerate(analogs):
            ana_sim[m] = np.float32(sim)
            ana_keys.append(ak)
            wl = bank.get_wl(li)
            pmz_a, pw_a = bank.get_peaks(li, is_neg)
            if wl is not None:
                h_a, mass_a = wl
                ana_mass[m] = mass_a
                a_hs.append(h_a)
                a_off[m + 1] = a_off[m] + h_a.shape[0]
            else:
                ana_mass[m] = bank.masses[li]
                a_off[m + 1] = a_off[m]
            p_mzs.append(pmz_a)
            p_ws.append(pw_a)
            p_off[m + 1] = p_off[m] + pmz_a.shape[0]

        ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
        ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
        ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)

        rows_out = []
        # Bag-level coverage stats on truth (or top candidate if no truth)
        bag_cov = {"has_narrow": False, "has_broad": False, "max_sim": float(ana_sim[0]) if m_cnt > 0 else 0.0}

        for ci in range(len(mrows)):
            mr = mrows[ci]
            ckey = keys[ci]
            # STRICT exact-match masking: NEVER allow metric_key(A) == metric_key(C)!
            ana_valid = np.array([0 if ana_keys[m] == ckey else 1 for m in range(m_cnt)], dtype=np.uint8)

            if mr < 0 or mr >= len(mol_store.status) or mol_store.status[mr] == 2 or m_cnt == 0:
                s_raw = 0.0
                s_expl = 0.0
                s_cons = 0.0
                s_shift = 0.0
                s_van = 0.0
                s_mu = 0.0
                has_narrow = False
                has_broad = False
            else:
                a0, a1 = int(mol_store.atom_off[mr]), int(mol_store.atom_off[mr + 1])
                b0, b1 = int(mol_store.bond_off[mr]), int(mol_store.bond_off[mr + 1])
                f0, f1 = int(mol_store.frag_off[mr]), int(mol_store.frag_off[mr + 1])
                u0, u1 = int(mol_store.formula_off[mr]), int(mol_store.formula_off[mr + 1])
                f_mass = mol_store.formula_mass[u0:u1]
                cand_mass = float(f_mass[-1]) if len(f_mass) > 0 else 0.0

                feats = score_candidate_against_analogs(
                    mz_q,
                    w_q,
                    pmz_q,
                    c_mass,
                    cand_mass,
                    mol_store.atom_feat[a0:a1],
                    mol_store.bonds[b0:b1],
                    mol_store.bond_feat[b0:b1],
                    mol_store.frag_lo[f0:f1],
                    mol_store.frag_hi[f0:f1],
                    mol_store.frag_cuts[f0:f1],
                    mol_store.frag_formula[f0:f1],
                    f_mass,
                    ana_valid,
                    ana_sim,
                    ana_mass,
                    ana_mz_cat,
                    ana_w_cat,
                    p_off,
                    ana_h_cat,
                    a_off,
                    mirror_shift,
                    shuffle_atoms_seed,
                )
                # Similarity-weighted aggregation across valid non-exact analogs (softmax-like weights)
                w_m = np.maximum(feats[:, 0], 0.0) * ana_valid.astype(np.float32)
                w_m = w_m * w_m  # emphasize closer spectral analogs
                w_sum = float(w_m.sum()) + 1e-6
                s_raw = float((w_m * feats[:, 25]).sum() / w_sum)
                s_expl = float((w_m * (feats[:, 25] + 0.15 * (feats[:, 8] + feats[:, 9]))).sum() / w_sum)
                s_cons = float((w_m * feats[:, 13]).sum() / w_sum)
                s_shift = float((w_m * feats[:, 14]).sum() / w_sum)
                s_van = float((w_m * (-feats[:, 24])).sum() / w_sum)
                s_mu = float((w_m * feats[:, 3]).sum() / w_sum)

                # Coverage checks
                valid_b = ana_valid.astype(np.bool_)
                has_narrow = bool(np.any(valid_b & (feats[:, 2] > 0.5) & (feats[:, 4] >= 2.0) & (feats[:, 5] >= 1.0)))
                has_broad = bool(np.any(valid_b & ((feats[:, 8] + feats[:, 9] + feats[:, 23]) >= 0.02)))

            if trs[ci]:
                bag_cov["has_narrow"] = bag_cov["has_narrow"] or has_narrow
                bag_cov["has_broad"] = bag_cov["has_broad"] or has_broad

            rows_out.append((bid, qids[ci], iks[ci], forms[ci], trs[ci], s_raw, s_expl, s_cons, s_shift, s_van, s_mu, has_narrow, has_broad))
        return rows_out, bag_cov

    all_rows = []
    cov_list = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for r_out, b_cov in ex.map(_process_bag, range(len(active_bids))):
            all_rows.extend(r_out)
            cov_list.append(b_cov)

    df = pl.DataFrame(
        all_rows,
        schema=[
            "bag_id",
            "qid",
            "ik14",
            "formula",
            "is_true",
            "sdelta_raw",
            "sdelta_with_expl",
            "sdelta_cons",
            "sdelta_shift",
            "sdelta_vanish",
            "sdelta_mu_cons",
            "has_narrow",
            "has_broad",
        ],
        orient="row",
    )
    wall_s = time.monotonic() - t0
    stats = {
        "panel": panel_name,
        "n_bags": len(active_bids),
        "n_rows": df.height,
        "wall_s": round(wall_s, 2),
        "n_uniq_analogs": len(uniq_analogs),
        "cov_narrow_all": round(float(np.mean([c["has_narrow"] for c in cov_list])), 4) if cov_list else 0.0,
        "cov_broad_all": round(float(np.mean([c["has_broad"] for c in cov_list])), 4) if cov_list else 0.0,
        "mean_top1_sim": round(float(np.mean([c["max_sim"] for c in cov_list])), 4) if cov_list else 0.0,
    }
    return df, stats


def eval_orthogonal_vs_fwd6(
    sd_df: pl.DataFrame,
    fwd6_path: Path,
    *,
    denom: int,
    id_col: str = "bag_id",
) -> dict:
    """Measure orthogonal lift on top of Fwd6b (`fwd5_lce_bilat`) and coverage on Fwd6b errors."""
    f6 = pl.read_parquet(check_unsealed(fwd6_path)).select("qid", "ik14", fwd6=pl.col("fwd5_lce_bilat"))
    f6 = f6.group_by(["qid", "ik14"]).agg(pl.col("fwd6").max())
    j = sd_df.join(f6, on=["qid", "ik14"], how="inner")
    if j.height == 0:
        return {"joined_rows": 0}

    # Z-score both scores per bag_id
    j = j.with_columns(
        ((pl.col("fwd6") - pl.col("fwd6").mean().over(id_col)) / pl.col("fwd6").std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zf6"),
        ((pl.col("sdelta_raw") - pl.col("sdelta_raw").mean().over(id_col)) / pl.col("sdelta_raw").std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zsd"),
        ((pl.col("sdelta_with_expl") - pl.col("sdelta_with_expl").mean().over(id_col)) / pl.col("sdelta_with_expl").std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)).alias("_zsde"),
    )

    # Identify Fwd6b errors (truth present in joined bag AND fwd6 rank > 1)
    agg = j.group_by([id_col, "ik14"]).agg(
        pl.col("fwd6").max().alias("fwd6"),
        pl.col("sdelta_raw").max().alias("sdelta_raw"),
        pl.col("is_true").any().alias("is_true"),
        pl.col("has_narrow").any().alias("has_narrow"),
        pl.col("has_broad").any().alias("has_broad"),
    )
    err_bags: set[int] = set()
    err_narrow = 0
    err_broad = 0
    for kt, grp in agg.group_by(id_col, maintain_order=False):
        tr = grp["is_true"].to_numpy()
        if not tr.any():
            continue
        f_sc = grp["fwd6"].to_numpy()
        t_sc = float(f_sc[tr].max())
        gt = int((f_sc > t_sc).sum())
        if gt >= 1:
            bid = int(kt[0])
            err_bags.add(bid)
            if bool(grp["has_narrow"].to_numpy()[tr].any()):
                err_narrow += 1
            if bool(grp["has_broad"].to_numpy()[tr].any()):
                err_broad += 1

    base_mrr = expected_rr25_canonical(j, id_col, "is_true", "fwd6", denom)
    sd_mrr = expected_rr25_canonical(j, id_col, "is_true", "sdelta_raw", denom)
    sde_mrr = expected_rr25_canonical(j, id_col, "is_true", "sdelta_with_expl", denom)
    blends_raw = {}
    blends_expl = {}
    for alpha in (0.05, 0.10, 0.20, 0.35):
        jb = j.with_columns(
            (pl.col("_zf6") + alpha * pl.col("_zsd")).alias("_b_raw"),
            (pl.col("_zf6") + alpha * pl.col("_zsde")).alias("_b_expl"),
        )
        m_r = expected_rr25_canonical(jb, id_col, "is_true", "_b_raw", denom)
        m_e = expected_rr25_canonical(jb, id_col, "is_true", "_b_expl", denom)
        blends_raw[f"a={alpha}"] = {"mrr": round(m_r, 5), "delta": round(m_r - base_mrr, 5)}
        blends_expl[f"a={alpha}"] = {"mrr": round(m_e, 5), "delta": round(m_e - base_mrr, 5)}

    err_df = j.filter(pl.col(id_col).is_in(list(err_bags)))
    err_auc_raw, err_n_auc = within_formula_auc(err_df, id_col, "is_true", "sdelta_raw") if err_df.height > 0 else (float("nan"), 0)

    return {
        "joined_bags": int(j[id_col].n_unique()),
        "joined_rows": int(j.height),
        "fwd6_mrr": round(base_mrr, 5),
        "sdelta_raw_mrr": round(sd_mrr, 5),
        "sdelta_expl_mrr": round(sde_mrr, 5),
        "blends_raw": blends_raw,
        "blends_expl": blends_expl,
        "n_fwd6_errors": len(err_bags),
        "cov_narrow_on_fwd6_errors": round(err_narrow / max(1, len(err_bags)), 4),
        "cov_broad_on_fwd6_errors": round(err_broad / max(1, len(err_bags)), 4),
        "within_formula_auc_on_fwd6_errors": round(err_auc_raw, 4) if np.isfinite(err_auc_raw) else None,
        "n_auc_fwd6_errors": err_n_auc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/specdelta_v1_20261205/phase1")
    ap.add_argument("--top-m", type=int, default=6)
    ap.add_argument("--skip-w1", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = max(1, min(8, grant()))
    print(f"[SpecDelta Phase 1] threads={n_threads}, top_m={args.top_m}, out={args.out_dir}", flush=True)

    with usage.Scope() as scope:
        se_model, _ = load_specembed_checkpoint(check_unsealed(SE3_CKPT), torch.device("cpu"))
        se_model.eval()
        bank = LibraryAnalogBank(DATA)
        report: dict = {"top_m": args.top_m, "embargo_sha": bank.sha_info}

        # 1. H1-k128 + causal controls (mirror_shift, shuffle_atoms)
        h1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
        h1_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/h1-k128")
        h1_b = pl.read_parquet(h1_in / "bags.parquet")
        h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
        h1_lbl = pl.read_parquet(h1_ev / "bags.parquet")
        if "is_true" not in h1_c.columns and "truth_key" in h1_lbl.columns:
            h1_c = h1_c.join(h1_lbl.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
                (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
            )

        h1_df, h1_st = score_panel_phase1(
            "h1_k128", se_model, bank, h1_b, h1_c,
            h1_in / "read-table/spectra", h1_in / "read-table/packed",
            top_m=args.top_m, n_threads=n_threads,
        )
        h1_mir, _ = score_panel_phase1(
            "h1_mirror", se_model, bank, h1_b, h1_c,
            h1_in / "read-table/spectra", h1_in / "read-table/packed",
            top_m=args.top_m, mirror_shift=True, n_threads=n_threads,
        )
        h1_shf, _ = score_panel_phase1(
            "h1_shuffle", se_model, bank, h1_b, h1_c,
            h1_in / "read-table/spectra", h1_in / "read-table/packed",
            top_m=args.top_m, shuffle_atoms_seed=42, n_threads=n_threads,
        )
        h1_df.write_parquet(args.out_dir / "h1_phase1.parquet")
        h1_auc, h1_nauc = within_formula_auc(h1_df, "bag_id", "is_true", "sdelta_raw")
        h1_auc_e, _ = within_formula_auc(h1_df, "bag_id", "is_true", "sdelta_with_expl")
        h1_auc_m, _ = within_formula_auc(h1_mir, "bag_id", "is_true", "sdelta_raw")
        h1_auc_s, _ = within_formula_auc(h1_shf, "bag_id", "is_true", "sdelta_raw")
        report["h1_k128"] = {
            "stats": h1_st,
            "mrr_raw": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "sdelta_raw", h1_lbl.height), 5),
            "mrr_expl": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "sdelta_with_expl", h1_lbl.height), 5),
            "mrr_mirror_ctrl": round(expected_rr25_canonical(h1_mir, "bag_id", "is_true", "sdelta_raw", h1_lbl.height), 5),
            "mrr_shuffle_ctrl": round(expected_rr25_canonical(h1_shf, "bag_id", "is_true", "sdelta_raw", h1_lbl.height), 5),
            "sf_auc_raw": round(h1_auc, 4),
            "sf_auc_expl": round(h1_auc_e, 4),
            "sf_auc_mirror_ctrl": round(h1_auc_m, 4),
            "sf_auc_shuffle_ctrl": round(h1_auc_s, 4),
            "sf_auc_n": h1_nauc,
            "vs_fwd6": eval_orthogonal_vs_fwd6(h1_df, FWD6_DIR / "fwd6_lce_h1.parquet", denom=h1_lbl.height),
        }
        print("[H1]", json.dumps(report["h1_k128"], indent=2), flush=True)

        # 2. NP500-k128 + SwapGuard k128 & k64 + causal controls
        np_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
        np_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/np500-k128")
        np_b = pl.read_parquet(np_in / "bags.parquet")
        np_c = pl.read_parquet(np_in / "lists_s3.parquet")
        np_lbl = pl.read_parquet(np_ev / "bags.parquet")
        if "is_true" not in np_c.columns and "truth_key" in np_lbl.columns:
            np_c = np_c.join(np_lbl.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
                (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
            )

        np_df, np_st = score_panel_phase1(
            "np500_k128", se_model, bank, np_b, np_c,
            np_in / "read-table/spectra", np_in / "read-table/packed",
            top_m=args.top_m, n_threads=n_threads,
        )
        np_mir, _ = score_panel_phase1(
            "np500_mirror", se_model, bank, np_b, np_c,
            np_in / "read-table/spectra", np_in / "read-table/packed",
            top_m=args.top_m, mirror_shift=True, n_threads=n_threads,
        )
        np_shf, _ = score_panel_phase1(
            "np500_shuffle", se_model, bank, np_b, np_c,
            np_in / "read-table/spectra", np_in / "read-table/packed",
            top_m=args.top_m, shuffle_atoms_seed=42, n_threads=n_threads,
        )
        perm_map = _build_matched_swapguard_perm(np_lbl if "truth_formula" in np_lbl.columns else np_b)
        np_perm, _ = score_panel_phase1(
            "np500_perm", se_model, bank, np_b, np_c,
            np_in / "read-table/spectra", np_in / "read-table/packed",
            top_m=args.top_m, perm_spectra_map=perm_map, n_threads=n_threads,
        )
        np_df.write_parquet(args.out_dir / "np500_phase1.parquet")

        np_auc, np_nauc = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_raw")
        np_auc_e, _ = within_formula_auc(np_df, "bag_id", "is_true", "sdelta_with_expl")
        np_auc_m, _ = within_formula_auc(np_mir, "bag_id", "is_true", "sdelta_raw")
        np_auc_s, _ = within_formula_auc(np_shf, "bag_id", "is_true", "sdelta_raw")

        # k64 slice for SwapGuard
        np_c64 = np_c.group_by("bag_id", maintain_order=True).head(64)
        k64_keys = np_c64.select("bag_id", "ik14").unique()
        sg64_r = np_df.join(k64_keys, on=["bag_id", "ik14"], how="semi")
        sg64_p = np_perm.join(k64_keys, on=["bag_id", "ik14"], how="semi")

        report["np500_k128"] = {
            "stats": np_st,
            "mrr_raw": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "sdelta_raw", np_lbl.height), 5),
            "mrr_expl": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "sdelta_with_expl", np_lbl.height), 5),
            "mrr_mirror_ctrl": round(expected_rr25_canonical(np_mir, "bag_id", "is_true", "sdelta_raw", np_lbl.height), 5),
            "mrr_shuffle_ctrl": round(expected_rr25_canonical(np_shf, "bag_id", "is_true", "sdelta_raw", np_lbl.height), 5),
            "sf_auc_raw": round(np_auc, 4),
            "sf_auc_expl": round(np_auc_e, 4),
            "sf_auc_mirror_ctrl": round(np_auc_m, 4),
            "sf_auc_shuffle_ctrl": round(np_auc_s, 4),
            "sf_auc_n": np_nauc,
            "swapguard_k128_raw": _swapguard_metrics(np_df, np_perm, "sdelta_raw"),
            "swapguard_k128_expl": _swapguard_metrics(np_df, np_perm, "sdelta_with_expl"),
            "swapguard_k64_raw": _swapguard_metrics(sg64_r, sg64_p, "sdelta_raw"),
            "swapguard_k64_expl": _swapguard_metrics(sg64_r, sg64_p, "sdelta_with_expl"),
            "vs_fwd6": eval_orthogonal_vs_fwd6(np_df, FWD6_DIR / "fwd6_lce_np500.parquet", denom=np_lbl.height),
        }
        print("[NP500]", json.dumps(report["np500_k128"], indent=2), flush=True)

        # 3. W1 Strict (2,736q)
        if not args.skip_w1:
            w1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input")
            w1_pk = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
            w1_b = pl.read_parquet(w1_in / "bags.parquet")
            w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")

            from scripts.w1_autopsy.inputs import load as w1_load
            from scripts.w1_autopsy.report import rank as w1_rank

            pack = w1_load(DATA, include_v3=True)
            # Attach truth flags for coverage & AUC diagnostics
            truth_keys = pack.rows.filter(pl.col("is_true")).select("bag_id", "ik14").unique().with_columns(pl.lit(True).alias("is_true"))
            w1_c = w1_c.join(truth_keys, on=["bag_id", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))

            w1_df, w1_st = score_panel_phase1(
                "w1_strict", se_model, bank, w1_b, w1_c,
                w1_pk / "spectra", w1_pk / "packed",
                top_m=args.top_m, n_threads=n_threads,
            )
            w1_df.write_parquet(args.out_dir / "w1_phase1.parquet")

            w1_res: dict = {"stats": w1_st}
            w1_auc, w1_nauc = within_formula_auc(w1_df, "bag_id", "is_true", "sdelta_raw")
            w1_res["sf_auc_raw"] = round(w1_auc, 4)
            w1_res["sf_auc_n"] = w1_nauc

            for col in ("sdelta_raw", "sdelta_with_expl"):
                agg = w1_df.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
                df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
                per = w1_rank(pack.queries, df_j, ("_sc",))
                strict = per.filter("guarded")
                disj = strict.filter(~pl.col("any_candidate_identity_donor"))
                w1_res[col] = {
                    "strict_2736": round(float(strict["_sc"].mean()), 5),
                    "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                    "C2": round(float(strict.filter(pl.col("cls") == "C2")["_sc"].mean()), 5),
                    "C3": round(float(strict.filter(pl.col("cls") == "C3")["_sc"].mean()), 5),
                    "w1_pool_np": round(float(strict.filter(pl.col("pool") == "np")["_sc"].mean()), 5),
                }
            w1_res["vs_fwd6"] = eval_orthogonal_vs_fwd6(w1_df, FWD6_DIR / "fwd6_lce_w1_k96.parquet", denom=2736)
            report["w1"] = w1_res
            print("[W1]", json.dumps(report["w1"], indent=2), flush=True)

    report["usage"] = scope.result() if hasattr(scope, "result") else {}
    (args.out_dir / "phase1_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[SpecDelta Phase 1 DONE]", json.dumps(report["usage"]), flush=True)


if __name__ == "__main__":
    main()
