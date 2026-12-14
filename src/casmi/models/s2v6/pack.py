from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.core._rdkit_workers import (
    desc_chunk_with_formula as _desc_chunk_with_formula,
)
from casmi.core._rdkit_workers import (
    get_rdkit_pool as _get_desc_pool,
)
from casmi.core.chem import parse_formula

from .model import (
    D_AN_EDGE,
    D_AN_REF,
    D_BAG_REGIME,
    D_BIO_PRIOR,
    D_CAND_IN,
    D_EDGE_PAIR,
    D_MISS,
    D_PEAK_BAG,
    D_PEAK_CAND,
    D_SCAN,
    D_TMPL,
    S2V6_SCHEMA,
    S2V6_SHARD_SCHEMA,
)

WORD_BANKS7: tuple[tuple[int, int], ...] = (
    (0, 32),
    (32, 96),
    (96, 128),
    (128, 144),
    (144, 208),
    (208, 240),
    (240, 256),
)

_BIO_PRIOR_COLS: tuple[int, ...] = (8, 9, 11, 13, 12, 10)
K_BUCKETS: tuple[int, ...] = (16, 32, 64)
P_BUCKETS: tuple[int, ...] = (0, 16, 32, 64)

_DESC_CACHE: dict[str, tuple[np.ndarray, str]] = {}
_DESC_CACHE_MAX = 500_000


def compute_intrinsic_mol_desc_and_formulas(smiles: list[str], *, workers: int = 4) -> tuple[np.ndarray, list[str]]:
    n = len(smiles)
    if n == 0:
        return np.zeros((0, 12), dtype=np.float32), []
    uniq: list[str] = []
    idx_map: dict[str, int] = {}
    inv = np.empty(n, dtype=np.int64)
    for i, s in enumerate(smiles):
        j = idx_map.get(s)
        if j is None:
            j = len(uniq)
            idx_map[s] = j
            uniq.append(s)
        inv[i] = j

    n_u = len(uniq)
    u_arr = np.zeros((n_u, 12), dtype=np.float32)
    u_forms: list[str] = [""] * n_u
    miss_pos: list[int] = []
    miss_smi: list[str] = []
    for j, s in enumerate(uniq):
        hit = _DESC_CACHE.get(s)
        if hit is not None:
            u_arr[j] = hit[0]
            u_forms[j] = hit[1]
        else:
            miss_pos.append(j)
            miss_smi.append(s)

    n_m = len(miss_smi)
    if n_m > 0:
        eff_w = max(1, min(int(workers), 12))
        if eff_w == 1 or n_m < 512:
            m_arr, m_forms = _desc_chunk_with_formula(miss_smi)
        else:
            step = max(256, (n_m + eff_w * 4 - 1) // (eff_w * 4))
            chunks = [miss_smi[a : a + step] for a in range(0, n_m, step)]
            pool = _get_desc_pool(eff_w)
            parts = list(pool.map(_desc_chunk_with_formula, chunks))
            m_arr = np.concatenate([p[0] for p in parts], axis=0)
            m_forms = [f for p in parts for f in p[1]]
        if len(_DESC_CACHE) + n_m > _DESC_CACHE_MAX:
            _DESC_CACHE.clear()
        for loc, j in enumerate(miss_pos):
            row = m_arr[loc].copy()
            fm = m_forms[loc]
            u_arr[j] = row
            u_forms[j] = fm
            _DESC_CACHE[miss_smi[loc]] = (row, fm)

    return u_arr[inv], [u_forms[int(k)] for k in inv.tolist()]


def compute_intrinsic_mol_desc(smiles: list[str], *, workers: int = 4) -> np.ndarray:
    return compute_intrinsic_mol_desc_and_formulas(smiles, workers=workers)[0]


def extract_bio_prior(
    cat_prior_rows: np.ndarray | None,
    has_cat: np.ndarray,
    mol_desc: np.ndarray,
) -> np.ndarray:
    k_n = len(has_cat)
    out = np.zeros((k_n, D_BIO_PRIOR), dtype=np.float32)
    if k_n == 0:
        return out
    hc = np.asarray(has_cat, dtype=bool)
    if cat_prior_rows is not None and cat_prior_rows.shape[0] == k_n and cat_prior_rows.shape[1] >= 14:
        for dst, src in enumerate(_BIO_PRIOR_COLS):
            v = np.asarray(cat_prior_rows[:, src], dtype=np.float32)
            out[:, dst] = np.where(hc & np.isfinite(v) & (v > 0.5), 1.0, 0.0)
        out[:, 6] = (out[:, :6].max(axis=1) > 0.5).astype(np.float32)
        v_pc = np.asarray(cat_prior_rows[:, 7], dtype=np.float32)
        out[:, 7] = np.where(hc & np.isfinite(v_pc) & (v_pc > 0.5), 1.0, 0.0)
        v_co = np.asarray(cat_prior_rows[:, 4], dtype=np.float32)
        out[:, 8] = np.where(hc & np.isfinite(v_co), np.clip(v_co / 4.0, 0.0, 2.0), 0.0)
        v_lo = np.asarray(cat_prior_rows[:, 6], dtype=np.float32)
        out[:, 9] = np.where(hc & np.isfinite(v_lo), np.clip(v_lo / 4.0, 0.0, 2.0), 0.0)
    out[:, 10] = np.clip(mol_desc[:, 0], -2.0, 2.0)
    out[:, 11] = np.clip(-mol_desc[:, 1], -2.0, 0.0)
    return out


def seven_bank_tanimoto_np(words_u64: np.ndarray) -> np.ndarray:
    k_n = int(words_u64.shape[0])
    out = np.zeros((k_n, k_n, 7), dtype=np.float16)
    if k_n == 0:
        return out
    n_w = int(words_u64.shape[1]) if words_u64.ndim == 2 else 0
    if n_w == 0:
        idx = np.arange(k_n)
        out[idx, idx, :] = 1.0
        return out
    w = np.ascontiguousarray(words_u64, dtype=np.uint64)
    iu, ju = np.triu_indices(k_n)
    for bi, (wa, we) in enumerate(WORD_BANKS7):
        if we > n_w:
            continue
        wb = w[:, wa:we]
        cnt = np.bitwise_count(wb).sum(axis=1, dtype=np.int32)
        inter = np.bitwise_count(wb[iu] & wb[ju]).sum(axis=1, dtype=np.int32)
        union = np.maximum(cnt[iu] + cnt[ju] - inter, 1)
        vals = (inter.astype(np.float32) / union.astype(np.float32)).astype(np.float16)
        out[iu, ju, bi] = vals
        out[ju, iu, bi] = vals
    return out


@torch.inference_mode()
def seven_bank_tanimoto_gpu_batch(
    words_list: list[np.ndarray],
    device: torch.device,
    *,
    chunk_bags: int = 128,
) -> list[np.ndarray]:
    nb = len(words_list)
    if nb == 0:
        return []
    if device.type != "cuda":
        return [seven_bank_tanimoto_np(w) for w in words_list]

    out_list: list[np.ndarray] = [np.zeros((0, 0, 7), dtype=np.float16) for _ in range(nb)]
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    for lo in range(0, nb, chunk_bags):
        hi = min(lo + chunk_bags, nb)
        sub = words_list[lo:hi]
        ks = [int(w.shape[0]) for w in sub]
        nws = [int(w.shape[1]) if w.ndim == 2 else 0 for w in sub]
        k_max = max(ks, default=0)
        nw_max = max(nws, default=0)
        if k_max == 0 or nw_max == 0:
            for loc, w in enumerate(sub):
                out_list[lo + loc] = seven_bank_tanimoto_np(w)
            continue
        b_n = len(sub)
        buf_u8 = np.zeros((b_n, k_max, nw_max * 8), dtype=np.uint8)
        for loc, (w, k_i, nw_i) in enumerate(zip(sub, ks, nws, strict=True)):
            if k_i > 0 and nw_i > 0:
                buf_u8[loc, :k_i, : nw_i * 8] = np.ascontiguousarray(w, dtype=np.uint64).view(np.uint8)
        t_u8 = torch.from_numpy(buf_u8).to(device, non_blocking=True)
        res = torch.zeros((b_n, k_max, k_max, 7), device=device, dtype=torch.float16)
        for bi, (wa, we) in enumerate(WORD_BANKS7):
            if we > nw_max:
                continue
            b_u8 = t_u8[:, :, wa * 8 : we * 8]
            bits = ((b_u8[..., None] >> shifts) & 1).reshape(b_n, k_max, -1).to(torch.float16)
            n_bits = bits.shape[-1]
            if n_bits <= 2048:
                inter = torch.bmm(bits, bits.transpose(1, 2)).float()
            else:
                half = n_bits // 2
                b0 = bits[:, :, :half]
                b1 = bits[:, :, half:]
                inter = torch.bmm(b0, b0.transpose(1, 2)).float() + torch.bmm(b1, b1.transpose(1, 2)).float()
            cnt = inter.diagonal(dim1=1, dim2=2)
            union = (cnt[:, :, None] + cnt[:, None, :] - inter).clamp(min=1.0)
            res[:, :, :, bi] = (inter / union).to(torch.float16)
        res_np = res.cpu().numpy()
        for loc, (k_i, nw_i) in enumerate(zip(ks, nws, strict=True)):
            if k_i == 0:
                out_list[lo + loc] = np.zeros((0, 0, 7), dtype=np.float16)
            elif nw_i == 0:
                arr = np.zeros((k_i, k_i, 7), dtype=np.float16)
                idx = np.arange(k_i)
                arr[idx, idx, :] = 1.0
                out_list[lo + loc] = arr
            else:
                arr = res_np[loc, :k_i, :k_i].copy()
                for bi, (_, we) in enumerate(WORD_BANKS7):
                    if we > nw_i:
                        arr[:, :, bi] = 0.0
                out_list[lo + loc] = arr
    return out_list


def _safe_clip(x: np.ndarray, lo: float = -30.0, hi: float = 30.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    return np.clip(np.where(np.isfinite(a), a, 0.0), lo, hi)


def _compact_formula_ids(fids: np.ndarray) -> np.ndarray:
    if fids.size == 0:
        return np.zeros(0, dtype=np.int16)
    _, inv = np.unique(fids, return_inverse=True)
    return inv.astype(np.int16)


_ELEM_ORDER: tuple[str, ...] = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
_HET_FLAGS: tuple[str, ...] = ("F", "Cl", "Br", "I", "P", "S")


def _formula_elem_features(formulas: list[str] | None, k_n: int) -> np.ndarray:
    out = np.zeros((k_n, 16), dtype=np.float32)
    if not formulas or len(formulas) != k_n:
        return out
    for i, fs in enumerate(formulas):
        if not fs:
            continue
        cnt = parse_formula(fs)
        for j, el in enumerate(_ELEM_ORDER):
            c = cnt.get(el, 0)
            if c > 0:
                out[i, j] = np.clip(np.log1p(float(c)) / 3.0, 0.0, 2.0)
        for j, el in enumerate(_HET_FLAGS):
            if cnt.get(el, 0) > 0:
                out[i, 10 + j] = 1.0
    return out


def pack_bag_s2v6(
    *,
    cand_keys: list[str],
    formula_ids: np.ndarray,
    bag_s1: np.ndarray,
    bag_cross: np.ndarray,
    bag_rich: dict[str, np.ndarray] | None,
    iso_res: dict[str, np.ndarray] | None,
    analog_prop: dict[str, np.ndarray] | None,
    analog_refs: list[dict] | None,
    analog_t_m2: np.ndarray | None,
    analog_t_multi: np.ndarray | None,
    analog_f_cons: np.ndarray | None,
    mol_desc: np.ndarray,
    bio_prior: np.ndarray,
    withhold_own_analog: bool = True,
    max_refs: int = 32,
    max_peaks: int = 64,
    tan7_precomputed: np.ndarray | None = None,
    query_mass: float = 0.0,
    n_cands_raw: int = 0,
    formulas: list[str] | None = None,
) -> dict[str, np.ndarray]:
    k_n = len(cand_keys)
    fids = _compact_formula_ids(np.asarray(formula_ids, dtype=np.int64))
    same_f = (fids[:, None] == fids[None, :]) if k_n > 0 else np.zeros((0, 0), dtype=np.bool_)
    n_same = same_f.sum(axis=1).astype(np.float32) if k_n > 0 else np.zeros(0, dtype=np.float32)

    cand_x = np.zeros((k_n, D_CAND_IN), dtype=np.float32)
    s1_f = _safe_clip(bag_s1, -50.0, 50.0)
    cr_f = _safe_clip(bag_cross, -50.0, 50.0)
    has_bag = (np.isfinite(bag_s1) & (bag_s1 > -1e8)).astype(np.float32)
    s1_m = s1_f * has_bag
    cr_m = cr_f * has_bag
    cand_x[:, 0] = s1_m / 10.0
    cand_x[:, 1] = cr_m / 10.0
    if bag_rich is not None:
        cand_x[:, 2] = _safe_clip(bag_rich.get("s1_std", np.zeros(k_n)), 0.0, 20.0) / 5.0
        cand_x[:, 3] = _safe_clip(bag_rich.get("x_std", np.zeros(k_n)), 0.0, 20.0) / 5.0
        cand_x[:, 4:9] = _safe_clip(bag_rich.get("s1_terms", np.zeros((k_n, 5))), -50.0, 50.0) / 10.0
        ppm = _safe_clip(bag_rich.get("ppm", np.zeros(k_n)), -60.0, 60.0) / 15.0
        cand_x[:, 9] = ppm
        cand_x[:, 10] = np.abs(ppm)
        cand_x[:, 11] = np.clip(ppm * ppm, 0.0, 16.0)
        cand_x[:, 12] = _safe_clip(bag_rich.get("iso_ll", np.zeros(k_n)), -20.0, 20.0) / 5.0
        cand_x[:, 13] = has_bag
        cand_x[:, 14:21] = _safe_clip(bag_rich.get("s_bit_bank", np.zeros((k_n, 7))), -5.0, 5.0)
        cand_x[:, 21:35] = _safe_clip(bag_rich.get("pair_f", np.zeros((k_n, 14))), -5.0, 5.0)
        cand_x[:, 35:71] = _safe_clip(bag_rich.get("atom_f_stats", np.zeros((k_n, 36))), -5.0, 5.0)
    else:
        cand_x[:, 13] = has_bag

    o_iso = 71
    bag_regime = np.zeros(D_BAG_REGIME, dtype=np.float32)
    scan_x = np.zeros((k_n, 1, D_SCAN), dtype=np.float16)
    peak_bag = np.zeros((0, D_PEAK_BAG), dtype=np.float16)
    peak_cand = np.zeros((k_n, 0, D_PEAK_CAND), dtype=np.float16)
    miss_x = np.zeros((k_n, 16, D_MISS), dtype=np.float16)
    miss_valid = np.zeros((k_n, 16), dtype=np.bool_)
    tmpl_x = np.zeros((k_n, 8, D_TMPL), dtype=np.float16)
    tmpl_valid = np.zeros((k_n, 8), dtype=np.bool_)
    iso_score_ref = np.zeros(k_n, dtype=np.float32)

    if iso_res is not None and k_n > 0:
        iv = np.asarray(iso_res.get("valid", np.zeros(k_n, dtype=bool)), dtype=bool)
        iv_f = iv.astype(np.float32)
        cand_x[:, o_iso + 0] = iv_f
        cand_x[:, o_iso + 1] = _safe_clip(iso_res.get("ll_gen", np.zeros(k_n)), -30.0, 30.0) * iv_f / 5.0
        cand_x[:, o_iso + 2] = _safe_clip(iso_res.get("ll_obs", np.zeros(k_n)), -30.0, 30.0) * iv_f / 5.0
        cand_x[:, o_iso + 3] = _safe_clip(iso_res.get("ll_miss", np.zeros(k_n)), -30.0, 30.0) * iv_f / 5.0
        cand_x[:, o_iso + 4] = _safe_clip(iso_res.get("r_bilat", np.zeros(k_n)), -20.0, 20.0) * iv_f / 5.0
        cand_x[:, o_iso + 6] = _safe_clip(iso_res.get("r_slate", np.zeros(k_n)), -20.0, 20.0) * iv_f / 5.0
        cand_x[:, o_iso + 7] = _safe_clip(iso_res.get("w_matched_frag", np.zeros(k_n)), 0.0, 2.0) * iv_f
        cand_x[:, o_iso + 8] = _safe_clip(iso_res.get("explained", np.zeros(k_n)), 0.0, 2.0) * iv_f
        iso_score_ref = _safe_clip(iso_res.get("score", np.zeros(k_n)), -30.0, 30.0) * iv_f
        ir = iso_res.get("rich")
        if isinstance(ir, dict):
            cand_x[:, o_iso + 5] = _safe_clip(ir.get("r_bilat_raw", np.zeros(k_n)), -20.0, 20.0) * iv_f / 5.0
            if "iso_models_score" in ir and ir["iso_models_score"].shape[0] > 1:
                cand_x[:, o_iso + 9] = _safe_clip(np.std(ir["iso_models_score"], axis=0), 0.0, 10.0) * iv_f / 3.0
            if "iso_models_ll_gen" in ir and ir["iso_models_ll_gen"].shape[0] > 1:
                cand_x[:, o_iso + 10] = _safe_clip(np.std(ir["iso_models_ll_gen"], axis=0), 0.0, 10.0) * iv_f / 3.0
            if "summary" in ir and ir["summary"].shape == (k_n, 8):
                cand_x[:, o_iso + 11 : o_iso + 19] = _safe_clip(ir["summary"], -10.0, 10.0) * iv_f[:, None]
            if "bag_regime" in ir and ir["bag_regime"].shape == (k_n, 4) and iv.any():
                bag_regime[:4] = _safe_clip(ir["bag_regime"][iv][0], -2.0, 2.0)
            if "scan" in ir and ir["scan"].shape[0] == k_n:
                sc_arr = _safe_clip(ir["scan"], -30.0, 30.0)
                sc_arr[:, :, :3] /= 5.0
                if sc_arr.shape[2] > 6:
                    iw = np.maximum(sc_arr[:, :, 6:7], 0.0)
                    iw_sum = iw.sum(axis=1, keepdims=True)
                    sc_arr[:, :, 6:7] = np.where(iw_sum > 1e-6, iw / np.maximum(iw_sum, 1e-6), iw)
                sc_arr *= iv_f[:, None, None]
                scan_x = sc_arr.astype(np.float16)
            if "peak_bag" in ir and "peak_cand" in ir:
                pb_r = ir["peak_bag"][:max_peaks]
                pc_r = ir["peak_cand"][:, :max_peaks, :]
                peak_bag = _safe_clip(pb_r, -10.0, 10.0).astype(np.float16)
                peak_cand = (_safe_clip(pc_r, -10.0, 10.0) * iv_f[:, None, None]).astype(np.float16)
            if "miss" in ir and "miss_valid" in ir:
                m_c = min(ir["miss"].shape[1], 16)
                miss_x[:, :m_c, :] = _safe_clip(ir["miss"][:, :m_c, :], -10.0, 10.0).astype(np.float16)
                miss_valid[:, :m_c] = np.asarray(ir["miss_valid"][:, :m_c], dtype=bool) & iv[:, None]
            if "tmpl" in ir and "tmpl_valid" in ir:
                t_c = min(ir["tmpl"].shape[1], 8)
                tmpl_x[:, :t_c, :] = _safe_clip(ir["tmpl"][:, :t_c, :], -10.0, 10.0).astype(np.float16)
                tmpl_valid[:, :t_c] = np.asarray(ir["tmpl_valid"][:, :t_c], dtype=bool) & iv[:, None]
    cand_x[:, o_iso + 19] = np.log1p(n_same) / 4.0

    o_an = o_iso + 20
    an_score_ref = np.zeros(k_n, dtype=np.float32)
    if analog_prop is not None and k_n > 0:
        for j, k_nm in enumerate(("classic_max", "joint_m2", "joint_multi", "joint_chem", "top1_tanimoto")):
            if k_nm in analog_prop:
                cand_x[:, o_an + j] = _safe_clip(analog_prop[k_nm], -5.0, 5.0)
        an_score_ref = cand_x[:, o_an + 3].copy()

    o_md = o_an + 5
    if k_n > 0 and mol_desc.shape == (k_n, 12):
        cand_x[:, o_md : o_md + 10] = _safe_clip(mol_desc[:, 2:12], -5.0, 5.0)
    if k_n > 0 and formulas is not None:
        cand_x[:, o_md + 10 : o_md + 26] = _formula_elem_features(formulas, k_n)
    n_forms_u = int(len(np.unique(fids))) if k_n > 0 else 0
    bag_regime[4] = float(np.clip(np.log1p(max(int(n_cands_raw) if n_cands_raw > 0 else k_n, 0)) / 5.0, 0.0, 2.0))
    bag_regime[5] = float(np.clip(np.log1p(n_forms_u) / 4.0, 0.0, 2.0))
    bag_regime[6] = float(np.clip(np.log1p(int(peak_bag.shape[0])) / 5.0, 0.0, 2.0))
    bag_regime[7] = float(np.clip(np.log1p(max(float(query_mass), 0.0)) / 7.0, 0.0, 2.0))

    r_n = min(len(analog_refs), max_refs) if analog_refs else 0
    an_ref = np.zeros((r_n, D_AN_REF), dtype=np.float16)
    an_edge = np.zeros((k_n, r_n, D_AN_EDGE), dtype=np.float16)
    an_mask = np.zeros((k_n, r_n), dtype=np.bool_)
    if r_n > 0 and analog_refs is not None:
        r_key_to_ris: dict[str, list[int]] = {}
        r_sim_j = np.zeros(r_n, dtype=np.float32)
        r_sim_s = np.zeros(r_n, dtype=np.float32)
        for ri, rd in enumerate(analog_refs[:r_n]):
            rk = str(rd.get("ref_metric_key") or rd.get("ref_key") or rd.get("ref_ik14") or "")
            if rk:
                r_key_to_ris.setdefault(rk, []).append(ri)
            raw_sj = float(rd.get("sim_joint", 0.0))
            sj = raw_sj if np.isfinite(raw_sj) else 0.0
            raw_su = float(rd.get("sim_unshifted", 0.0))
            su = raw_su if np.isfinite(raw_su) else 0.0
            raw_ss = float(rd.get("sim_shifted", 0.0))
            ss = raw_ss if np.isfinite(raw_ss) else 0.0
            raw_nu = float(rd.get("n_unshifted", 0.0))
            nu = raw_nu if np.isfinite(raw_nu) else 0.0
            raw_ns = float(rd.get("n_shifted", 0.0))
            ns = raw_ns if np.isfinite(raw_ns) else 0.0
            raw_nh = float(rd.get("n_spec_hits", 1.0))
            nh = raw_nh if np.isfinite(raw_nh) else 1.0
            raw_dm = float(rd.get("delta_mass", 0.0))
            dm = raw_dm if np.isfinite(raw_dm) else 0.0
            raw_sjr = float(rd.get("sim_joint_raw", sj))
            sjr = raw_sjr if np.isfinite(raw_sjr) else sj
            sj_c = float(np.clip(sj, 0.0, 2.0))
            ss_c = float(np.clip(ss, 0.0, 2.0))
            r_sim_j[ri] = sj_c
            r_sim_s[ri] = ss_c
            an_ref[ri, 0] = sj_c
            an_ref[ri, 1] = np.clip(su, 0.0, 2.0)
            an_ref[ri, 2] = ss_c
            an_ref[ri, 3] = np.log1p(max(nu, 0.0)) / 4.0
            an_ref[ri, 4] = np.log1p(max(ns, 0.0)) / 4.0
            an_ref[ri, 5] = np.log1p(max(nh, 0.0)) / 4.0
            an_ref[ri, 6] = np.clip(dm / 100.0, -5.0, 5.0)
            an_ref[ri, 7] = 1.0 if rd.get("is_plausible_edit", False) else 0.0
            an_ref[ri, 8] = 1.0 if rd.get("same_adduct", False) else 0.0
            an_ref[ri, 9] = np.clip(sjr, 0.0, 2.0)
        if k_n > 0:
            tm2 = _safe_clip(analog_t_m2[:, :r_n], 0.0, 1.0) if (analog_t_m2 is not None and analog_t_m2.shape[0] == k_n) else np.zeros((k_n, r_n), dtype=np.float32)
            tmu = _safe_clip(analog_t_multi[:, :r_n], 0.0, 1.0) if (analog_t_multi is not None and analog_t_multi.shape[0] == k_n) else np.zeros((k_n, r_n), dtype=np.float32)
            fco = _safe_clip(analog_f_cons[:, :r_n], 0.0, 1.0) if (analog_f_cons is not None and analog_f_cons.shape[0] == k_n) else np.zeros((k_n, r_n), dtype=np.float32)
            an_mask[:, :] = True
            if withhold_own_analog and r_key_to_ris:
                for ci, ck in enumerate(cand_keys):
                    ris = r_key_to_ris.get(ck)
                    if ris is not None:
                        for ri in ris:
                            an_mask[ci, ri] = False
            mf = an_mask.astype(np.float32)
            an_edge[:, :, 0] = (tm2 * mf).astype(np.float16)
            an_edge[:, :, 1] = (tmu * mf).astype(np.float16)
            an_edge[:, :, 2] = (fco * mf).astype(np.float16)
            an_edge[:, :, 3] = (tmu * r_sim_j[None, :] * mf).astype(np.float16)
            an_edge[:, :, 4] = (tmu * r_sim_s[None, :] * mf).astype(np.float16)

    if tan7_precomputed is not None and tan7_precomputed.shape == (k_n, k_n, 7):
        tan7 = tan7_precomputed.astype(np.float16, copy=False)
    else:
        words_u64 = bag_rich["words"] if (bag_rich is not None and "words" in bag_rich) else np.zeros((k_n, 0), dtype=np.uint64)
        tan7 = seven_bank_tanimoto_np(words_u64)
    edge_pair = np.zeros((k_n, k_n, D_EDGE_PAIR), dtype=np.float16)
    if k_n > 0:
        edge_pair[:, :, 0:7] = tan7
        edge_pair[:, :, 7] = same_f.astype(np.float16)
        edge_pair[:, :, 8] = np.tanh((s1_m[:, None] - s1_m[None, :]) / 5.0).astype(np.float16)
        edge_pair[:, :, 9] = np.tanh((cr_m[:, None] - cr_m[None, :]) / 5.0).astype(np.float16)
        edge_pair[:, :, 10] = np.tanh((iso_score_ref[:, None] - iso_score_ref[None, :]) / 3.0).astype(np.float16)
        edge_pair[:, :, 11] = np.tanh((an_score_ref[:, None] - an_score_ref[None, :]) / 0.5).astype(np.float16)
        edge_pair[:, :, 12] = np.eye(k_n, dtype=np.float16)

    return {
        "cand_x": cand_x.astype(np.float16),
        "bio_prior": _safe_clip(bio_prior, -5.0, 5.0).astype(np.float16),
        "bag_regime": bag_regime.astype(np.float32),
        "formula_id": fids,
        "iso_score_ref": iso_score_ref.astype(np.float16),
        "same_f": same_f,
        "edge_pair": edge_pair,
        "scan_x": scan_x,
        "peak_bag": peak_bag,
        "peak_cand": peak_cand,
        "miss_x": miss_x,
        "miss_valid": miss_valid,
        "tmpl_x": tmpl_x,
        "tmpl_valid": tmpl_valid,
        "an_ref": an_ref,
        "an_edge": an_edge,
        "an_mask": an_mask,
    }


def _round_up_mult(n: int, mult: int) -> int:
    if n <= 0 or mult <= 1:
        return n
    return ((n + mult - 1) // mult) * mult


def collate_s2v6_bags(
    packs: list[dict[str, np.ndarray]],
    device: torch.device | None = None,
    *,
    pad_k_to: int | None = None,
    pad_p_to: int | None = None,
    dtype: np.dtype | type = np.float32,
    pin: bool = False,
    pad_mult: int = 1,
) -> dict[str, torch.Tensor]:
    b_n = len(packs)
    k_max = max((int(p["cand_x"].shape[0]) for p in packs), default=1)
    k_max = max(k_max, 1)
    if pad_k_to is not None:
        k_max = max(k_max, int(pad_k_to))
    k_max = _round_up_mult(k_max, pad_mult)
    s_max = max((int(p["scan_x"].shape[1]) for p in packs), default=1)
    s_max = max(s_max, 1)
    p_max = max((int(p["peak_bag"].shape[0]) for p in packs), default=0)
    if pad_p_to is not None and p_max > 0:
        p_max = max(p_max, int(pad_p_to))
    if p_max > 0:
        p_max = _round_up_mult(p_max, pad_mult)
    r_max = max((int(p["an_ref"].shape[0]) for p in packs), default=0)
    if r_max > 0 and pad_mult > 1:
        r_max = _round_up_mult(r_max, pad_mult)

    dt = np.dtype(dtype)
    cand_x = np.zeros((b_n, k_max, D_CAND_IN), dtype=dt)
    bio_prior = np.zeros((b_n, k_max, D_BIO_PRIOR), dtype=dt)
    cand_valid = np.zeros((b_n, k_max), dtype=np.bool_)
    bag_regime = np.zeros((b_n, D_BAG_REGIME), dtype=dt)
    iso_score_ref = np.zeros((b_n, k_max), dtype=dt)
    same_f = np.zeros((b_n, k_max, k_max), dtype=np.bool_)
    edge_pair = np.zeros((b_n, k_max, k_max, D_EDGE_PAIR), dtype=dt)
    scan_x = np.zeros((b_n, k_max, s_max, D_SCAN), dtype=dt)
    peak_bag = np.zeros((b_n, p_max, D_PEAK_BAG), dtype=dt)
    peak_cand = np.zeros((b_n, k_max, p_max, D_PEAK_CAND), dtype=dt)
    peak_valid = np.zeros((b_n, p_max), dtype=np.bool_)
    miss_x = np.zeros((b_n, k_max, 16, D_MISS), dtype=dt)
    miss_valid = np.zeros((b_n, k_max, 16), dtype=np.bool_)
    tmpl_x = np.zeros((b_n, k_max, 8, D_TMPL), dtype=dt)
    tmpl_valid = np.zeros((b_n, k_max, 8), dtype=np.bool_)
    an_ref = np.zeros((b_n, r_max, D_AN_REF), dtype=dt)
    an_edge = np.zeros((b_n, k_max, r_max, D_AN_EDGE), dtype=dt)
    an_mask = np.zeros((b_n, k_max, r_max), dtype=np.bool_)

    for i, pk in enumerate(packs):
        k_i = int(pk["cand_x"].shape[0])
        if k_i == 0:
            continue
        cand_x[i, :k_i] = pk["cand_x"]
        bio_prior[i, :k_i] = pk["bio_prior"]
        cand_valid[i, :k_i] = True
        bag_regime[i] = pk["bag_regime"]
        if "iso_score_ref" in pk:
            iso_score_ref[i, :k_i] = pk["iso_score_ref"]
        else:
            iso_score_ref[i, :k_i] = (
                pk["cand_x"][:, 72].astype(np.float32)
                + pk["cand_x"][:, 75].astype(np.float32)
                + pk["cand_x"][:, 77].astype(np.float32)
            ) * 5.0
        same_f[i, :k_i, :k_i] = pk["same_f"]
        edge_pair[i, :k_i, :k_i] = pk["edge_pair"]
        s_i = int(pk["scan_x"].shape[1])
        scan_x[i, :k_i, :s_i] = pk["scan_x"]
        p_i = int(pk["peak_bag"].shape[0])
        if p_i > 0:
            peak_bag[i, :p_i] = pk["peak_bag"]
            peak_cand[i, :k_i, :p_i] = pk["peak_cand"]
            peak_valid[i, :p_i] = True
        miss_x[i, :k_i] = pk["miss_x"]
        miss_valid[i, :k_i] = pk["miss_valid"]
        tmpl_x[i, :k_i] = pk["tmpl_x"]
        tmpl_valid[i, :k_i] = pk["tmpl_valid"]
        r_i = int(pk["an_ref"].shape[0])
        if r_i > 0:
            an_ref[i, :r_i] = pk["an_ref"]
            an_edge[i, :k_i, :r_i] = pk["an_edge"]
            an_mask[i, :k_i, :r_i] = pk["an_mask"]

    out = {
        "cand_x": torch.from_numpy(cand_x),
        "bio_prior": torch.from_numpy(bio_prior),
        "cand_valid": torch.from_numpy(cand_valid),
        "bag_regime": torch.from_numpy(bag_regime),
        "iso_score_ref": torch.from_numpy(iso_score_ref),
        "same_f": torch.from_numpy(same_f),
        "edge_pair": torch.from_numpy(edge_pair),
        "scan_x": torch.from_numpy(scan_x),
        "peak_bag": torch.from_numpy(peak_bag),
        "peak_cand": torch.from_numpy(peak_cand),
        "peak_valid": torch.from_numpy(peak_valid),
        "miss_x": torch.from_numpy(miss_x),
        "miss_valid": torch.from_numpy(miss_valid),
        "tmpl_x": torch.from_numpy(tmpl_x),
        "tmpl_valid": torch.from_numpy(tmpl_valid),
        "an_ref": torch.from_numpy(an_ref),
        "an_edge": torch.from_numpy(an_edge),
        "an_mask": torch.from_numpy(an_mask),
    }
    if device is not None:
        if pin and device.type == "cuda":
            out = {k: t.pin_memory().to(device, non_blocking=True) for k, t in out.items()}
        else:
            out = {k: t.to(device, non_blocking=True) for k, t in out.items()}
    return out


def _derive_formula_ids_from_same_f(same_f: np.ndarray) -> np.ndarray:
    k_n = int(same_f.shape[0])
    fids = np.full(k_n, -1, dtype=np.int16)
    nxt = 0
    for i in range(k_n):
        if fids[i] >= 0:
            continue
        fids[same_f[i]] = nxt
        nxt += 1
    return fids


def save_s2v6_shard(
    path: Path,
    packs: list[dict[str, np.ndarray]],
    meta: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(packs)
    k_len = np.array([int(p["cand_x"].shape[0]) for p in packs], dtype=np.int32)
    s_len = np.array([int(p["scan_x"].shape[1]) for p in packs], dtype=np.int16)
    p_len = np.array([int(p["peak_bag"].shape[0]) for p in packs], dtype=np.int32)
    r_len = np.array([int(p["an_ref"].shape[0]) for p in packs], dtype=np.int32)

    k_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(k_len, out=k_off[1:])
    p_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(p_len, out=p_off[1:])
    r_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(r_len, out=r_off[1:])
    kk_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(k_len.astype(np.int64) * k_len.astype(np.int64), out=kk_off[1:])
    ks_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(k_len.astype(np.int64) * s_len.astype(np.int64), out=ks_off[1:])
    kp_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(k_len.astype(np.int64) * p_len.astype(np.int64), out=kp_off[1:])
    kr_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(k_len.astype(np.int64) * r_len.astype(np.int64), out=kr_off[1:])

    tot_k = int(k_off[-1])
    tot_p = int(p_off[-1])
    tot_r = int(r_off[-1])
    tot_kk = int(kk_off[-1])
    tot_ks = int(ks_off[-1])
    tot_kp = int(kp_off[-1])
    tot_kr = int(kr_off[-1])

    cand_x = np.zeros((tot_k, D_CAND_IN), dtype=np.float16)
    bio_prior = np.zeros((tot_k, D_BIO_PRIOR), dtype=np.float16)
    bag_regime = np.zeros((n, D_BAG_REGIME), dtype=np.float16)
    formula_id = np.zeros(tot_k, dtype=np.int16)
    iso_score_ref = np.zeros(tot_k, dtype=np.float16)
    tan7_u8 = np.zeros((tot_kk, 7), dtype=np.uint8)
    scan_x = np.zeros((tot_ks, D_SCAN), dtype=np.float16)
    peak_bag = np.zeros((tot_p, D_PEAK_BAG), dtype=np.float16)
    peak_cand = np.zeros((tot_kp, D_PEAK_CAND), dtype=np.float16)
    miss_x = np.zeros((tot_k, 16, D_MISS), dtype=np.float16)
    miss_valid = np.zeros((tot_k, 16), dtype=np.bool_)
    tmpl_x = np.zeros((tot_k, 8, D_TMPL), dtype=np.float16)
    tmpl_valid = np.zeros((tot_k, 8), dtype=np.bool_)
    an_ref = np.zeros((tot_r, D_AN_REF), dtype=np.float16)
    an_edge_u8 = np.zeros((tot_kr, 3), dtype=np.uint8)
    an_mask = np.zeros(tot_kr, dtype=np.bool_)

    for i, pk in enumerate(packs):
        ka, kb = int(k_off[i]), int(k_off[i + 1])
        pa, pb = int(p_off[i]), int(p_off[i + 1])
        ra, rb = int(r_off[i]), int(r_off[i + 1])
        kka, kkb = int(kk_off[i]), int(kk_off[i + 1])
        ksa, ksb = int(ks_off[i]), int(ks_off[i + 1])
        kpa, kpb = int(kp_off[i]), int(kp_off[i + 1])
        kra, krb = int(kr_off[i]), int(kr_off[i + 1])
        bag_regime[i] = np.asarray(pk["bag_regime"], dtype=np.float16)
        if kb > ka:
            cand_x[ka:kb] = pk["cand_x"]
            bio_prior[ka:kb] = pk["bio_prior"]
            if "formula_id" in pk:
                formula_id[ka:kb] = pk["formula_id"]
            else:
                formula_id[ka:kb] = _derive_formula_ids_from_same_f(pk["same_f"])
            if "iso_score_ref" in pk:
                iso_score_ref[ka:kb] = pk["iso_score_ref"]
            else:
                iso_score_ref[ka:kb] = (
                    (
                        pk["cand_x"][:, 72].astype(np.float32)
                        + pk["cand_x"][:, 75].astype(np.float32)
                        + pk["cand_x"][:, 77].astype(np.float32)
                    )
                    * 5.0
                ).astype(np.float16)
            tan7_f = np.clip(pk["edge_pair"][:, :, 0:7].astype(np.float32), 0.0, 1.0)
            tan7_u8[kka:kkb] = np.rint(tan7_f * 255.0).astype(np.uint8).reshape(-1, 7)
            scan_x[ksa:ksb] = pk["scan_x"].reshape(-1, D_SCAN)
            miss_x[ka:kb] = pk["miss_x"]
            miss_valid[ka:kb] = pk["miss_valid"]
            tmpl_x[ka:kb] = pk["tmpl_x"]
            tmpl_valid[ka:kb] = pk["tmpl_valid"]
        if pb > pa:
            peak_bag[pa:pb] = pk["peak_bag"]
            if kpb > kpa:
                peak_cand[kpa:kpb] = pk["peak_cand"].reshape(-1, D_PEAK_CAND)
        if rb > ra:
            an_ref[ra:rb] = pk["an_ref"]
            if krb > kra:
                ae3 = np.clip(pk["an_edge"][:, :, 0:3].astype(np.float32), 0.0, 1.0)
                an_edge_u8[kra:krb] = np.rint(ae3 * 255.0).astype(np.uint8).reshape(-1, 3)
                an_mask[kra:krb] = pk["an_mask"].reshape(-1)

    payload = {
        "schema": S2V6_SHARD_SCHEMA,
        "n_bags": n,
        "k_off": torch.from_numpy(k_off),
        "s_len": torch.from_numpy(s_len),
        "p_off": torch.from_numpy(p_off),
        "r_off": torch.from_numpy(r_off),
        "kk_off": torch.from_numpy(kk_off),
        "ks_off": torch.from_numpy(ks_off),
        "kp_off": torch.from_numpy(kp_off),
        "kr_off": torch.from_numpy(kr_off),
        "cand_x": torch.from_numpy(cand_x),
        "bio_prior": torch.from_numpy(bio_prior),
        "bag_regime": torch.from_numpy(bag_regime),
        "formula_id": torch.from_numpy(formula_id),
        "iso_score_ref": torch.from_numpy(iso_score_ref),
        "tan7_u8": torch.from_numpy(tan7_u8),
        "scan_x": torch.from_numpy(scan_x),
        "peak_bag": torch.from_numpy(peak_bag),
        "peak_cand": torch.from_numpy(peak_cand),
        "miss_x": torch.from_numpy(miss_x),
        "miss_valid": torch.from_numpy(miss_valid),
        "tmpl_x": torch.from_numpy(tmpl_x),
        "tmpl_valid": torch.from_numpy(tmpl_valid),
        "an_ref": torch.from_numpy(an_ref),
        "an_edge_u8": torch.from_numpy(an_edge_u8),
        "an_mask": torch.from_numpy(an_mask),
        "meta": meta,
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def _unpack_csr_shard(d: dict) -> list[dict[str, np.ndarray]]:
    n = int(d["n_bags"])
    k_off = d["k_off"].numpy()
    s_len = d["s_len"].numpy()
    p_off = d["p_off"].numpy()
    r_off = d["r_off"].numpy()
    kk_off = d["kk_off"].numpy()
    ks_off = d["ks_off"].numpy()
    kp_off = d["kp_off"].numpy()
    kr_off = d["kr_off"].numpy()
    cand_x = d["cand_x"].numpy()
    bio_prior = d["bio_prior"].numpy()
    bag_regime = d["bag_regime"].numpy()
    formula_id = d["formula_id"].numpy()
    iso_score_ref = d["iso_score_ref"].numpy()
    tan7_u8 = d["tan7_u8"].numpy()
    scan_x = d["scan_x"].numpy()
    peak_bag = d["peak_bag"].numpy()
    peak_cand = d["peak_cand"].numpy()
    miss_x = d["miss_x"].numpy()
    miss_valid = d["miss_valid"].numpy()
    tmpl_x = d["tmpl_x"].numpy()
    tmpl_valid = d["tmpl_valid"].numpy()
    an_ref = d["an_ref"].numpy()
    an_edge_u8 = d["an_edge_u8"].numpy()
    an_mask = d["an_mask"].numpy()

    packs: list[dict[str, np.ndarray]] = []
    for i in range(n):
        ka, kb = int(k_off[i]), int(k_off[i + 1])
        pa, pb = int(p_off[i]), int(p_off[i + 1])
        ra, rb = int(r_off[i]), int(r_off[i + 1])
        k_i = kb - ka
        s_i = int(s_len[i])
        p_i = pb - pa
        r_i = rb - ra
        cx = cand_x[ka:kb].copy()
        fid = formula_id[ka:kb].copy()
        isr = iso_score_ref[ka:kb].copy()
        same_f = (fid[:, None] == fid[None, :]) if k_i > 0 else np.zeros((0, 0), dtype=np.bool_)
        edge_pair = np.zeros((k_i, k_i, D_EDGE_PAIR), dtype=np.float16)
        if k_i > 0:
            tan7 = (tan7_u8[int(kk_off[i]) : int(kk_off[i + 1])].reshape(k_i, k_i, 7).astype(np.float32) / 255.0).astype(np.float16)
            s1_f = cx[:, 0].astype(np.float32) * 10.0
            cr_f = cx[:, 1].astype(np.float32) * 10.0
            iso_f = isr.astype(np.float32)
            an_f = cx[:, 94].astype(np.float32)
            edge_pair[:, :, 0:7] = tan7
            edge_pair[:, :, 7] = same_f.astype(np.float16)
            edge_pair[:, :, 8] = np.tanh((s1_f[:, None] - s1_f[None, :]) / 5.0).astype(np.float16)
            edge_pair[:, :, 9] = np.tanh((cr_f[:, None] - cr_f[None, :]) / 5.0).astype(np.float16)
            edge_pair[:, :, 10] = np.tanh((iso_f[:, None] - iso_f[None, :]) / 3.0).astype(np.float16)
            edge_pair[:, :, 11] = np.tanh((an_f[:, None] - an_f[None, :]) / 0.5).astype(np.float16)
            edge_pair[:, :, 12] = np.eye(k_i, dtype=np.float16)
        ar = an_ref[ra:rb].copy()
        am = an_mask[int(kr_off[i]) : int(kr_off[i + 1])].reshape(k_i, r_i).copy() if (k_i > 0 and r_i > 0) else np.zeros((k_i, r_i), dtype=np.bool_)
        ae = np.zeros((k_i, r_i, D_AN_EDGE), dtype=np.float16)
        if k_i > 0 and r_i > 0:
            e3 = an_edge_u8[int(kr_off[i]) : int(kr_off[i + 1])].reshape(k_i, r_i, 3).astype(np.float32) / 255.0
            mf = am.astype(np.float32)
            ae[:, :, 0:3] = (e3 * mf[:, :, None]).astype(np.float16)
            ae[:, :, 3] = (e3[:, :, 1] * ar[None, :, 0].astype(np.float32) * mf).astype(np.float16)
            ae[:, :, 4] = (e3[:, :, 1] * ar[None, :, 2].astype(np.float32) * mf).astype(np.float16)
        packs.append(
            {
                "cand_x": cx,
                "bio_prior": bio_prior[ka:kb].copy(),
                "bag_regime": bag_regime[i].astype(np.float32),
                "formula_id": fid,
                "iso_score_ref": isr,
                "same_f": same_f,
                "edge_pair": edge_pair,
                "scan_x": scan_x[int(ks_off[i]) : int(ks_off[i + 1])].reshape(k_i, s_i, D_SCAN).copy(),
                "peak_bag": peak_bag[pa:pb].copy(),
                "peak_cand": peak_cand[int(kp_off[i]) : int(kp_off[i + 1])].reshape(k_i, p_i, D_PEAK_CAND).copy(),
                "miss_x": miss_x[ka:kb].copy(),
                "miss_valid": miss_valid[ka:kb].copy(),
                "tmpl_x": tmpl_x[ka:kb].copy(),
                "tmpl_valid": tmpl_valid[ka:kb].copy(),
                "an_ref": ar,
                "an_edge": ae,
                "an_mask": am,
            }
        )
    return packs


def load_s2v6_shards(paths: list[Path]) -> tuple[list[dict[str, np.ndarray]], list[dict]]:
    packs: list[dict[str, np.ndarray]] = []
    meta: list[dict] = []
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=False)
        sc = d.get("schema")
        if sc == S2V6_SHARD_SCHEMA:
            packs.extend(_unpack_csr_shard(d))
            meta.extend(d["meta"])
        elif sc in (S2V6_SCHEMA, "casmi.s2v6.v3", "casmi.s2v6.v1"):
            packs.extend(d["packs"])
            meta.extend(d["meta"])
        else:
            raise AssertionError(f"unexpected shard schema {sc} in {p}")
    return packs, meta


@dataclass
class S2V6BucketSlab:
    kb: int
    pb: int
    sb: int
    rb: int
    n: int
    on_gpu: bool
    cand_x: torch.Tensor
    bio_prior: torch.Tensor
    cand_valid: torch.Tensor
    bag_regime: torch.Tensor
    formula_id: torch.Tensor
    iso_score_ref: torch.Tensor
    tan7_u8: torch.Tensor
    scan_x: torch.Tensor
    peak_bag: torch.Tensor
    peak_cand: torch.Tensor
    peak_valid: torch.Tensor
    miss_x: torch.Tensor
    miss_valid: torch.Tensor
    tmpl_x: torch.Tensor
    tmpl_valid: torch.Tensor
    an_ref: torch.Tensor
    an_edge_u8: torch.Tensor
    an_mask: torch.Tensor
    target: torch.Tensor
    is_absent: torch.Tensor
    weight: torch.Tensor
    weight_b: torch.Tensor
    cluster: torch.Tensor
    cell_id: torch.Tensor

    def nbytes(self) -> int:
        return sum(
            int(getattr(self, nm).numel()) * int(getattr(self, nm).element_size())
            for nm in (
                "cand_x",
                "bio_prior",
                "cand_valid",
                "bag_regime",
                "formula_id",
                "iso_score_ref",
                "tan7_u8",
                "scan_x",
                "peak_bag",
                "peak_cand",
                "peak_valid",
                "miss_x",
                "miss_valid",
                "tmpl_x",
                "tmpl_valid",
                "an_ref",
                "an_edge_u8",
                "an_mask",
                "target",
                "is_absent",
                "weight",
                "weight_b",
                "cluster",
                "cell_id",
            )
        )

    def move_to_gpu(self, device: torch.device) -> None:
        if self.on_gpu or device.type != "cuda":
            return
        for nm in (
            "cand_x",
            "bio_prior",
            "cand_valid",
            "bag_regime",
            "formula_id",
            "iso_score_ref",
            "tan7_u8",
            "scan_x",
            "peak_bag",
            "peak_cand",
            "peak_valid",
            "miss_x",
            "miss_valid",
            "tmpl_x",
            "tmpl_valid",
            "an_ref",
            "an_edge_u8",
            "an_mask",
            "target",
            "is_absent",
            "weight",
            "weight_b",
            "cluster",
            "cell_id",
        ):
            setattr(self, nm, getattr(self, nm).to(device, non_blocking=True))
        self.on_gpu = True

    def pin_host(self) -> None:
        if self.on_gpu:
            return
        for nm in (
            "cand_x",
            "bio_prior",
            "cand_valid",
            "bag_regime",
            "formula_id",
            "iso_score_ref",
            "tan7_u8",
            "scan_x",
            "peak_bag",
            "peak_cand",
            "peak_valid",
            "miss_x",
            "miss_valid",
            "tmpl_x",
            "tmpl_valid",
            "an_ref",
            "an_edge_u8",
            "an_mask",
            "target",
            "is_absent",
            "weight",
            "weight_b",
            "cluster",
            "cell_id",
        ):
            setattr(self, nm, getattr(self, nm).pin_memory())

    def gather(self, idx: torch.Tensor, device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.on_gpu:
            batch = {
                "cand_x": self.cand_x.index_select(0, idx),
                "bio_prior": self.bio_prior.index_select(0, idx),
                "cand_valid": self.cand_valid.index_select(0, idx),
                "bag_regime": self.bag_regime.index_select(0, idx),
                "formula_id": self.formula_id.index_select(0, idx),
                "iso_score_ref": self.iso_score_ref.index_select(0, idx),
                "tan7_u8": self.tan7_u8.index_select(0, idx),
                "scan_x": self.scan_x.index_select(0, idx),
                "peak_bag": self.peak_bag.index_select(0, idx),
                "peak_cand": self.peak_cand.index_select(0, idx),
                "peak_valid": self.peak_valid.index_select(0, idx),
                "miss_x": self.miss_x.index_select(0, idx),
                "miss_valid": self.miss_valid.index_select(0, idx),
                "tmpl_x": self.tmpl_x.index_select(0, idx),
                "tmpl_valid": self.tmpl_valid.index_select(0, idx),
                "an_ref": self.an_ref.index_select(0, idx),
                "an_edge_u8": self.an_edge_u8.index_select(0, idx),
                "an_mask": self.an_mask.index_select(0, idx),
            }
            return (
                batch,
                self.target.index_select(0, idx),
                self.is_absent.index_select(0, idx),
                self.weight.index_select(0, idx),
                self.weight_b.index_select(0, idx),
            )
        icpu = idx.cpu() if idx.device.type != "cpu" else idx
        nb = device.type == "cuda"
        batch = {
            "cand_x": self.cand_x.index_select(0, icpu).to(device, non_blocking=nb),
            "bio_prior": self.bio_prior.index_select(0, icpu).to(device, non_blocking=nb),
            "cand_valid": self.cand_valid.index_select(0, icpu).to(device, non_blocking=nb),
            "bag_regime": self.bag_regime.index_select(0, icpu).to(device, non_blocking=nb),
            "formula_id": self.formula_id.index_select(0, icpu).to(device, non_blocking=nb),
            "iso_score_ref": self.iso_score_ref.index_select(0, icpu).to(device, non_blocking=nb),
            "tan7_u8": self.tan7_u8.index_select(0, icpu).to(device, non_blocking=nb),
            "scan_x": self.scan_x.index_select(0, icpu).to(device, non_blocking=nb),
            "peak_bag": self.peak_bag.index_select(0, icpu).to(device, non_blocking=nb),
            "peak_cand": self.peak_cand.index_select(0, icpu).to(device, non_blocking=nb),
            "peak_valid": self.peak_valid.index_select(0, icpu).to(device, non_blocking=nb),
            "miss_x": self.miss_x.index_select(0, icpu).to(device, non_blocking=nb),
            "miss_valid": self.miss_valid.index_select(0, icpu).to(device, non_blocking=nb),
            "tmpl_x": self.tmpl_x.index_select(0, icpu).to(device, non_blocking=nb),
            "tmpl_valid": self.tmpl_valid.index_select(0, icpu).to(device, non_blocking=nb),
            "an_ref": self.an_ref.index_select(0, icpu).to(device, non_blocking=nb),
            "an_edge_u8": self.an_edge_u8.index_select(0, icpu).to(device, non_blocking=nb),
            "an_mask": self.an_mask.index_select(0, icpu).to(device, non_blocking=nb),
        }
        return (
            batch,
            self.target.index_select(0, icpu).to(device, non_blocking=nb),
            self.is_absent.index_select(0, icpu).to(device, non_blocking=nb),
            self.weight.index_select(0, icpu).to(device, non_blocking=nb),
            self.weight_b.index_select(0, icpu).to(device, non_blocking=nb),
        )


def _bucket_dim(val: int, buckets: tuple[int, ...], mult: int = 16) -> int:
    for b in buckets:
        if val <= b:
            return b
    return _round_up_mult(val, mult)


def build_bucket_slabs_from_shards(
    paths: list[Path],
    val_frac: float,
    seed: int,
    device: torch.device,
    amp_dt: torch.dtype,
    *,
    max_gpu_bytes: int = 16 * 1024**3,
) -> tuple[list[S2V6BucketSlab], list[S2V6BucketSlab], list[dict], np.ndarray, np.ndarray]:
    raw_shards: list[dict] = []
    meta: list[dict] = []
    bag_dims: list[tuple[int, int, int, int, int, int]] = []
    seen_bags: set[int] = set()
    for si, p in enumerate(paths):
        d = torch.load(p, map_location="cpu", weights_only=False)
        sc = d.get("schema")
        raw_shards.append(d)
        m_list = d["meta"]
        if sc == S2V6_SHARD_SCHEMA:
            n_s = int(d["n_bags"])
            k_off = d["k_off"].numpy()
            s_len = d["s_len"].numpy()
            p_off = d["p_off"].numpy()
            r_off = d["r_off"].numpy()
            for bi in range(n_s):
                m_row = m_list[bi]
                bid = m_row.get("bag")
                if bid is not None:
                    bid_i = int(bid)
                    if bid_i in seen_bags:
                        continue
                    seen_bags.add(bid_i)
                meta.append(m_row)
                bag_dims.append(
                    (
                        si,
                        bi,
                        int(k_off[bi + 1] - k_off[bi]),
                        int(s_len[bi]),
                        int(p_off[bi + 1] - p_off[bi]),
                        int(r_off[bi + 1] - r_off[bi]),
                    )
                )
        elif sc in (S2V6_SCHEMA, "casmi.s2v6.v3", "casmi.s2v6.v1"):
            for bi, pk in enumerate(d["packs"]):
                m_row = m_list[bi]
                bid = m_row.get("bag")
                if bid is not None:
                    bid_i = int(bid)
                    if bid_i in seen_bags:
                        continue
                    seen_bags.add(bid_i)
                meta.append(m_row)
                bag_dims.append(
                    (
                        si,
                        bi,
                        int(pk["cand_x"].shape[0]),
                        int(pk["scan_x"].shape[1]),
                        int(pk["peak_bag"].shape[0]),
                        int(pk["an_ref"].shape[0]),
                    )
                )
        else:
            raise AssertionError(f"unexpected shard schema {sc} in {p}")

    n_tot = len(meta)
    rng = np.random.default_rng(seed)
    clusters = np.array([int(m.get("cluster", i)) for i, m in enumerate(meta)], dtype=np.int64)
    uniq_c = np.unique(clusters)
    rng.shuffle(uniq_c)
    n_val_c = max(1, int(round(len(uniq_c) * val_frac)))
    val_set = set(uniq_c[:n_val_c].tolist())
    val_mask = np.array([int(c) in val_set for c in clusters.tolist()], dtype=bool)
    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)

    is_np = np.array([bool(m.get("is_np", False)) for m in meta], dtype=bool)
    is_pres = np.array(
        [(not bool(m.get("is_absent", False))) and int(m.get("target_idx", -1)) >= 0 for m in meta],
        dtype=bool,
    )
    dom_map = {"orbitrap": 0, "qtof": 1, "timstof": 2}
    dom_ids = np.array([dom_map.get(str(m.get("domain", "")).lower(), 3) for m in meta], dtype=np.int64)
    cell_ids = dom_ids * 2 + is_np.astype(np.int64)

    tr_mask = ~val_mask
    w_bal_all = np.ones(n_tot, dtype=np.float32)
    pres_tr = is_pres & tr_mask
    if pres_tr.any():
        u_cells = np.unique(cell_ids[pres_tr])
        n_cells = max(len(u_cells), 1)
        tot_p = float(pres_tr.sum())
        for cid in u_cells.tolist():
            cnt_c = float(((cell_ids == cid) & pres_tr).sum())
            if cnt_c > 0.0:
                w_c = float(np.clip(tot_p / (float(n_cells) * cnt_c), 0.35, 3.0))
                w_bal_all[(cell_ids == cid) & is_pres] = w_c
        mean_w = float(w_bal_all[pres_tr].mean())
        if mean_w > 0.0:
            w_bal_all[is_pres] = w_bal_all[is_pres] / mean_w

    store_dt = amp_dt if (device.type == "cuda" and amp_dt in (torch.float16, torch.bfloat16)) else torch.float32

    def _build_split(idxs: np.ndarray, shards_ref: list[dict]) -> list[S2V6BucketSlab]:
        groups: dict[tuple[int, int], list[int]] = {}
        for gi in idxs.tolist():
            _, _, k_i, _, p_i, _ = bag_dims[gi]
            kb = _bucket_dim(max(k_i, 1), K_BUCKETS, 16)
            pb = _bucket_dim(p_i, P_BUCKETS, 16) if p_i > 0 else 0
            groups.setdefault((kb, pb), []).append(gi)
        slabs: list[S2V6BucketSlab] = []
        for (kb, pb), g_list in sorted(groups.items()):
            n_g = len(g_list)
            sb = max(max(bag_dims[gi][3] for gi in g_list), 1)
            r_max = max(bag_dims[gi][5] for gi in g_list)
            rb = _round_up_mult(r_max, 8) if r_max > 0 else 0

            cand_x = torch.zeros((n_g, kb, D_CAND_IN), dtype=store_dt)
            bio_prior = torch.zeros((n_g, kb, D_BIO_PRIOR), dtype=store_dt)
            cand_valid = torch.zeros((n_g, kb), dtype=torch.bool)
            bag_regime = torch.zeros((n_g, D_BAG_REGIME), dtype=store_dt)
            formula_id = torch.zeros((n_g, kb), dtype=torch.int16)
            iso_score_ref = torch.zeros((n_g, kb), dtype=store_dt)
            tan7_u8 = torch.zeros((n_g, kb, kb, 7), dtype=torch.uint8)
            scan_x = torch.zeros((n_g, kb, sb, D_SCAN), dtype=store_dt)
            peak_bag = torch.zeros((n_g, pb, D_PEAK_BAG), dtype=store_dt)
            peak_cand = torch.zeros((n_g, kb, pb, D_PEAK_CAND), dtype=store_dt)
            peak_valid = torch.zeros((n_g, pb), dtype=torch.bool)
            miss_x = torch.zeros((n_g, kb, 16, D_MISS), dtype=store_dt)
            miss_valid = torch.zeros((n_g, kb, 16), dtype=torch.bool)
            tmpl_x = torch.zeros((n_g, kb, 8, D_TMPL), dtype=store_dt)
            tmpl_valid = torch.zeros((n_g, kb, 8), dtype=torch.bool)
            an_ref = torch.zeros((n_g, rb, D_AN_REF), dtype=store_dt)
            an_edge_u8 = torch.zeros((n_g, kb, rb, 3), dtype=torch.uint8)
            an_mask = torch.zeros((n_g, kb, rb), dtype=torch.bool)
            target = torch.full((n_g,), -1, dtype=torch.long)
            is_absent = torch.zeros((n_g,), dtype=torch.bool)
            weight = torch.ones((n_g,), dtype=torch.float32)
            weight_b = torch.ones((n_g,), dtype=torch.float32)
            cluster_t = torch.zeros((n_g,), dtype=torch.long)
            cell_t = torch.zeros((n_g,), dtype=torch.long)

            for loc, gi in enumerate(g_list):
                si, bi, k_i, s_i, p_i, r_i = bag_dims[gi]
                d = shards_ref[si]
                m = meta[gi]
                target[loc] = int(m.get("target_idx", -1))
                is_absent[loc] = bool(m.get("is_absent", False))
                weight[loc] = float(m.get("weight", 1.0))
                weight_b[loc] = float(w_bal_all[gi])
                cluster_t[loc] = int(clusters[gi])
                cell_t[loc] = int(cell_ids[gi])
                if d.get("schema") == S2V6_SHARD_SCHEMA:
                    ka = int(d["k_off"][bi])
                    kb_i = ka + k_i
                    pa = int(d["p_off"][bi])
                    pb_i = pa + p_i
                    ra = int(d["r_off"][bi])
                    rb_i = ra + r_i
                    kka = int(d["kk_off"][bi])
                    ksa = int(d["ks_off"][bi])
                    kpa = int(d["kp_off"][bi])
                    kra = int(d["kr_off"][bi])
                    bag_regime[loc] = d["bag_regime"][bi].to(store_dt)
                    if k_i > 0:
                        cand_x[loc, :k_i] = d["cand_x"][ka:kb_i].to(store_dt)
                        bio_prior[loc, :k_i] = d["bio_prior"][ka:kb_i].to(store_dt)
                        cand_valid[loc, :k_i] = True
                        formula_id[loc, :k_i] = d["formula_id"][ka:kb_i]
                        iso_score_ref[loc, :k_i] = d["iso_score_ref"][ka:kb_i].to(store_dt)
                        tan7_u8[loc, :k_i, :k_i] = d["tan7_u8"][kka : kka + k_i * k_i].view(k_i, k_i, 7)
                        scan_x[loc, :k_i, :s_i] = d["scan_x"][ksa : ksa + k_i * s_i].view(k_i, s_i, D_SCAN).to(store_dt)
                        miss_x[loc, :k_i] = d["miss_x"][ka:kb_i].to(store_dt)
                        miss_valid[loc, :k_i] = d["miss_valid"][ka:kb_i]
                        tmpl_x[loc, :k_i] = d["tmpl_x"][ka:kb_i].to(store_dt)
                        tmpl_valid[loc, :k_i] = d["tmpl_valid"][ka:kb_i]
                    if p_i > 0:
                        peak_bag[loc, :p_i] = d["peak_bag"][pa:pb_i].to(store_dt)
                        peak_valid[loc, :p_i] = True
                        if k_i > 0:
                            peak_cand[loc, :k_i, :p_i] = d["peak_cand"][kpa : kpa + k_i * p_i].view(k_i, p_i, D_PEAK_CAND).to(store_dt)
                    if r_i > 0:
                        an_ref[loc, :r_i] = d["an_ref"][ra:rb_i].to(store_dt)
                        if k_i > 0:
                            an_edge_u8[loc, :k_i, :r_i] = d["an_edge_u8"][kra : kra + k_i * r_i].view(k_i, r_i, 3)
                            an_mask[loc, :k_i, :r_i] = d["an_mask"][kra : kra + k_i * r_i].view(k_i, r_i)
                else:
                    pk = d["packs"][bi]
                    bag_regime[loc] = torch.from_numpy(np.asarray(pk["bag_regime"], dtype=np.float32)).to(store_dt)
                    if k_i > 0:
                        cand_x[loc, :k_i] = torch.from_numpy(pk["cand_x"]).to(store_dt)
                        bio_prior[loc, :k_i] = torch.from_numpy(pk["bio_prior"]).to(store_dt)
                        cand_valid[loc, :k_i] = True
                        fid = pk["formula_id"] if "formula_id" in pk else _derive_formula_ids_from_same_f(pk["same_f"])
                        formula_id[loc, :k_i] = torch.from_numpy(fid.astype(np.int16, copy=False))
                        if "iso_score_ref" in pk:
                            iso_score_ref[loc, :k_i] = torch.from_numpy(pk["iso_score_ref"]).to(store_dt)
                        else:
                            isr = (
                                pk["cand_x"][:, 72].astype(np.float32)
                                + pk["cand_x"][:, 75].astype(np.float32)
                                + pk["cand_x"][:, 77].astype(np.float32)
                            ) * 5.0
                            iso_score_ref[loc, :k_i] = torch.from_numpy(isr).to(store_dt)
                        t7 = np.rint(np.clip(pk["edge_pair"][:, :, 0:7].astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
                        tan7_u8[loc, :k_i, :k_i] = torch.from_numpy(t7)
                        scan_x[loc, :k_i, :s_i] = torch.from_numpy(pk["scan_x"]).to(store_dt)
                        miss_x[loc, :k_i] = torch.from_numpy(pk["miss_x"]).to(store_dt)
                        miss_valid[loc, :k_i] = torch.from_numpy(pk["miss_valid"])
                        tmpl_x[loc, :k_i] = torch.from_numpy(pk["tmpl_x"]).to(store_dt)
                        tmpl_valid[loc, :k_i] = torch.from_numpy(pk["tmpl_valid"])
                    if p_i > 0:
                        peak_bag[loc, :p_i] = torch.from_numpy(pk["peak_bag"]).to(store_dt)
                        peak_valid[loc, :p_i] = True
                        if k_i > 0:
                            peak_cand[loc, :k_i, :p_i] = torch.from_numpy(pk["peak_cand"]).to(store_dt)
                    if r_i > 0:
                        an_ref[loc, :r_i] = torch.from_numpy(pk["an_ref"]).to(store_dt)
                        if k_i > 0:
                            ae3 = np.rint(np.clip(pk["an_edge"][:, :, 0:3].astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
                            an_edge_u8[loc, :k_i, :r_i] = torch.from_numpy(ae3)
                            an_mask[loc, :k_i, :r_i] = torch.from_numpy(pk["an_mask"])

            slabs.append(
                S2V6BucketSlab(
                    kb=kb,
                    pb=pb,
                    sb=sb,
                    rb=rb,
                    n=n_g,
                    on_gpu=False,
                    cand_x=cand_x,
                    bio_prior=bio_prior,
                    cand_valid=cand_valid,
                    bag_regime=bag_regime,
                    formula_id=formula_id,
                    iso_score_ref=iso_score_ref,
                    tan7_u8=tan7_u8,
                    scan_x=scan_x,
                    peak_bag=peak_bag,
                    peak_cand=peak_cand,
                    peak_valid=peak_valid,
                    miss_x=miss_x,
                    miss_valid=miss_valid,
                    tmpl_x=tmpl_x,
                    tmpl_valid=tmpl_valid,
                    an_ref=an_ref,
                    an_edge_u8=an_edge_u8,
                    an_mask=an_mask,
                    target=target,
                    is_absent=is_absent,
                    weight=weight,
                    weight_b=weight_b,
                    cluster=cluster_t,
                    cell_id=cell_t,
                )
            )
        return slabs

    tr_slabs = _build_split(tr_idx, raw_shards)
    va_slabs = _build_split(va_idx, raw_shards)
    del raw_shards

    if device.type == "cuda":
        tot_bytes = sum(s.nbytes() for s in tr_slabs) + sum(s.nbytes() for s in va_slabs)
        dev_total = int(torch.cuda.get_device_properties(device).total_memory)
        eff_cap = min(int(max_gpu_bytes), int(dev_total * 0.4))
        if tot_bytes <= eff_cap:
            for s in tr_slabs:
                s.move_to_gpu(device)
            for s in va_slabs:
                s.move_to_gpu(device)
        else:
            for s in tr_slabs:
                s.pin_host()
            for s in va_slabs:
                s.pin_host()
    return tr_slabs, va_slabs, meta, tr_idx, va_idx
