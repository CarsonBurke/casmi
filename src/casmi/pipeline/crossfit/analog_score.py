from __future__ import annotations

import numpy as np
import torch
from numba import njit

from casmi.core._rdkit_workers import (
    FP_NBITS_AP,
    FP_NBITS_M2,
    FP_NBITS_M3,
    FP_NBITS_MACCS,
    FP_NBITS_RDK,
)
from casmi.core._rdkit_workers import (
    featurize_multi_fp_chunk as _featurize_chunk,
)
from casmi.core._rdkit_workers import (
    get_rdkit_pool as _get_multi_fp_pool,
)
from casmi.core.chem import ELEMENT_MASSES, formula_vector, parse_formula
from casmi.models.generate import edits as gen_edits
from casmi.pipeline.crossfit import analog_edits

FP_LEGACY_BYTES = (FP_NBITS_M2 + FP_NBITS_M3 + FP_NBITS_RDK) // 8 + (FP_NBITS_MACCS + 7) // 8
FP_TOTAL_BYTES = FP_LEGACY_BYTES + FP_NBITS_AP // 8

EDIT_FORMULA_DELTAS: np.ndarray = np.unique(
    np.vstack(
        [np.zeros((1, 16), dtype=np.int16)]
        + [
            np.asarray(formula_vector(e.delta_counts), dtype=np.int16)[None, :]
            for e in gen_edits.EDITS
            if e.delta
        ]
        + [
            np.asarray(formula_vector(analog_edits.edit_delta_counts(e)), dtype=np.int16)[None, :]
            for e in analog_edits.ALL_EDITS
            if analog_edits.edit_delta_counts(e)
        ]
        + [
            np.asarray(formula_vector(parse_formula(f)), dtype=np.int16)[None, :] * s
            for f in ("H2", "O", "H2O", "CO", "C2H4", "O2", "CO2", "SO3", "HPO3", "CH3")
            for s in (1, -1)
        ]
    ),
    axis=0,
)

_EDIT_LO = EDIT_FORMULA_DELTAS.min(axis=0).astype(np.int16)
_EDIT_HI = EDIT_FORMULA_DELTAS.max(axis=0).astype(np.int16)
_EDIT_ACTIVE = np.flatnonzero(_EDIT_HI > _EDIT_LO).astype(np.int64)
_EDIT_LO_ACTIVE = _EDIT_LO[_EDIT_ACTIVE].astype(np.int64)
_EDIT_SPANS = _EDIT_HI[_EDIT_ACTIVE].astype(np.int64) - _EDIT_LO_ACTIVE + 1
_EDIT_STRIDES_ACTIVE = np.ones(len(_EDIT_ACTIVE), dtype=np.int64)
for _k in range(len(_EDIT_ACTIVE) - 2, -1, -1):
    _EDIT_STRIDES_ACTIVE[_k] = _EDIT_STRIDES_ACTIVE[_k + 1] * _EDIT_SPANS[_k + 1]
_EDIT_FULL_STRIDES = np.zeros(EDIT_FORMULA_DELTAS.shape[1], dtype=np.int64)
for _ia, _col in enumerate(_EDIT_ACTIVE):
    _EDIT_FULL_STRIDES[_col] = _EDIT_STRIDES_ACTIVE[_ia]
_EDIT_CODES = np.sort(
    (EDIT_FORMULA_DELTAS[:, _EDIT_ACTIVE].astype(np.int64) - _EDIT_LO_ACTIVE) @ _EDIT_STRIDES_ACTIVE
)
_ELEM_MASSES_F64 = np.asarray(ELEMENT_MASSES, dtype=np.float64)
_L1_LUT_N = 2048
_L1_LUT_IDX = np.arange(_L1_LUT_N, dtype=np.float32)
_LUT_DM_HET = (np.exp(-_L1_LUT_IDX / 20.0) * 0.82).astype(np.float32)
_LUT_DM_OTH = (np.exp(-_L1_LUT_IDX / 14.0) * 0.65).astype(np.float32)
_LUT_DM_BAD = (np.exp(-_L1_LUT_IDX / 10.0) * 0.25).astype(np.float32)
_LUT_NO_HET = (np.exp(-_L1_LUT_IDX / 18.0) * 0.72).astype(np.float32)
_LUT_NO_OTH = (np.exp(-_L1_LUT_IDX / 10.0) * 0.35).astype(np.float32)
PK_SHRINK_K = 2.5
SPEC_HIT_BOOST = 0.08
SPEC_HIT_MAX_EXTRA = 3
JOINT_SCALE_CAL = 1.55


_MULTI_FP_CACHE: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
_MULTI_FP_CACHE_MAX = 500_000


def compute_multi_fp(smiles_list: list[str], *, workers: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(smiles_list)
    if n == 0:
        return (
            np.zeros((0, FP_TOTAL_BYTES), dtype=np.uint8),
            np.zeros((0, 16), dtype=np.int16),
            np.zeros(0, dtype=np.bool_),
        )
    packed = np.zeros((n, FP_TOTAL_BYTES), dtype=np.uint8)
    forms = np.zeros((n, 16), dtype=np.int16)
    valid = np.zeros(n, dtype=np.bool_)
    miss_smis: list[str] = []
    miss_idx: dict[str, list[int]] = {}
    for i, s in enumerate(smiles_list):
        hit = _MULTI_FP_CACHE.get(s)
        if hit is not None:
            packed[i] = hit[0]
            forms[i] = hit[1]
            valid[i] = hit[2]
        else:
            lst = miss_idx.get(s)
            if lst is None:
                miss_idx[s] = [i]
                miss_smis.append(s)
            else:
                lst.append(i)
    n_m = len(miss_smis)
    if n_m > 0:
        if n_m < 128 or workers <= 1:
            m_pk, m_fm, m_va = _featurize_chunk(miss_smis)
        else:
            eff_w = max(1, min(int(workers), 12))
            chunk_size = max(64, (n_m + eff_w * 4 - 1) // (eff_w * 4))
            chunks = [miss_smis[i : i + chunk_size] for i in range(0, n_m, chunk_size)]
            pool = _get_multi_fp_pool(eff_w)
            results = list(pool.map(_featurize_chunk, chunks))
            m_pk = np.vstack([r[0] for r in results])
            m_fm = np.vstack([r[1] for r in results])
            m_va = np.concatenate([r[2] for r in results])
        if len(_MULTI_FP_CACHE) + n_m > _MULTI_FP_CACHE_MAX:
            _MULTI_FP_CACHE.clear()
        for loc, s in enumerate(miss_smis):
            pk_r = m_pk[loc].copy()
            fm_r = m_fm[loc].copy()
            va_r = bool(m_va[loc])
            _MULTI_FP_CACHE[s] = (pk_r, fm_r, va_r)
            for pos in miss_idx[s]:
                packed[pos] = pk_r
                forms[pos] = fm_r
                valid[pos] = va_r
    return packed, forms, valid


_UNPACK_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32)
_GPU_BIT_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _gpu_bit_mask(device: torch.device) -> torch.Tensor:
    m = _GPU_BIT_MASK_CACHE.get(device)
    if m is None:
        m = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=device)
        _GPU_BIT_MASK_CACHE[device] = m
    return m


def unpack_fp_slice(
    packed: np.ndarray | torch.Tensor,
    byte_lo: int,
    byte_hi: int,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    eff_dtype = torch.float32 if dtype is None else dtype
    if device.type == "cuda":
        if isinstance(packed, torch.Tensor):
            sub_t = packed[:, byte_lo:byte_hi]
            if sub_t.device != device or sub_t.dtype != torch.uint8:
                sub_t = sub_t.to(device=device, dtype=torch.uint8)
        else:
            sub_t = torch.from_numpy(np.ascontiguousarray(packed[:, byte_lo:byte_hi], dtype=np.uint8)).to(device)
        return ((sub_t.unsqueeze(-1) & _gpu_bit_mask(device)) != 0).to(eff_dtype).reshape(sub_t.shape[0], -1)
    if isinstance(packed, torch.Tensor):
        sub = packed.detach().cpu().numpy()[:, byte_lo:byte_hi]
    else:
        sub = packed[:, byte_lo:byte_hi]
    bits = _UNPACK_LUT[sub].reshape(sub.shape[0], -1)
    t = torch.from_numpy(bits)
    if eff_dtype != torch.float32:
        t = t.to(eff_dtype)
    return t.to(device) if device.type != "cpu" else t


@torch.no_grad()
def tanimoto_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.dtype != b.dtype:
        b = b.to(a.dtype)
    inter = a @ b.T
    if inter.dtype != torch.float32:
        inter = inter.float()
    na = a.sum(dim=1, keepdim=True, dtype=torch.float32)
    nb = b.sum(dim=1, keepdim=True, dtype=torch.float32).T
    denom = (na + nb - inter).clamp_min(1e-6)
    return inter / denom


@torch.no_grad()
def multi_fp_tanimoto(
    packed_cand: np.ndarray | torch.Tensor,
    packed_ref: np.ndarray | torch.Tensor,
    *,
    weights: tuple[float, ...] = (0.40, 0.22, 0.16, 0.07, 0.15),
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if len(packed_cand) == 0 or len(packed_ref) == 0:
        z = np.zeros((len(packed_cand), len(packed_ref)), dtype=np.float32)
        return z, z
    has_ap = packed_cand.shape[1] >= FP_TOTAL_BYTES and packed_ref.shape[1] >= FP_TOTAL_BYTES and len(weights) >= 5
    if has_ap:
        slices = ((0, 256), (256, 512), (512, 768), (768, 789), (789, 1045))
        eff_w = tuple(float(x) for x in weights[:5])
    else:
        slices = ((0, 256), (256, 512), (512, 768), (768, 789))
        raw_w = tuple(float(x) for x in weights[:4])
        w_sum = sum(raw_w)
        eff_w = tuple(x / w_sum for x in raw_w) if w_sum > 0.0 else (0.45, 0.25, 0.20, 0.10)
    if device.type == "cuda":
        if isinstance(packed_cand, torch.Tensor):
            pc_dev = (
                packed_cand
                if (packed_cand.device == device and packed_cand.dtype == torch.uint8)
                else packed_cand.to(device=device, dtype=torch.uint8)
            )
        else:
            pc_dev = torch.from_numpy(np.ascontiguousarray(packed_cand, dtype=np.uint8)).to(device)
        if isinstance(packed_ref, torch.Tensor):
            pr_dev = (
                packed_ref
                if (packed_ref.device == device and packed_ref.dtype == torch.uint8)
                else packed_ref.to(device=device, dtype=torch.uint8)
            )
        else:
            pr_dev = torch.from_numpy(np.ascontiguousarray(packed_ref, dtype=np.uint8)).to(device)
        unpack_dtype = torch.float16
    else:
        pc_dev = packed_cand
        pr_dev = packed_ref
        unpack_dtype = torch.float32
    t_m2 = tanimoto_matrix(
        unpack_fp_slice(pc_dev, 0, 256, device, dtype=unpack_dtype),
        unpack_fp_slice(pr_dev, 0, 256, device, dtype=unpack_dtype),
    )
    total = eff_w[0] * t_m2
    for (lo, hi), w in zip(slices[1:], eff_w[1:], strict=True):
        if w > 0.0:
            total = total + w * tanimoto_matrix(
                unpack_fp_slice(pc_dev, lo, hi, device, dtype=unpack_dtype),
                unpack_fp_slice(pr_dev, lo, hi, device, dtype=unpack_dtype),
            )
    if device.type == "cuda":
        stacked = torch.stack((t_m2, total), dim=0).cpu().numpy().astype(np.float32, copy=False)
        return stacked[0], stacked[1]
    return t_m2.numpy().astype(np.float32, copy=False), total.numpy().astype(np.float32, copy=False)


@torch.no_grad()
def multi_fp_tanimoto_batch(
    packed_all: np.ndarray | torch.Tensor,
    c_idx_list: list[np.ndarray],
    r_idx_list: list[np.ndarray],
    *,
    weights: tuple[float, ...] = (0.40, 0.22, 0.16, 0.07, 0.15),
    device: torch.device,
    chunk_bags: int = 64,
) -> list[tuple[np.ndarray, np.ndarray]]:
    nb = len(c_idx_list)
    if nb == 0:
        return []
    if device.type != "cuda":
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for ci, ri in zip(c_idx_list, r_idx_list, strict=True):
            out.append(multi_fp_tanimoto(packed_all[ci], packed_all[ri], weights=weights, device=device))
        return out

    if isinstance(packed_all, torch.Tensor):
        p_dev = (
            packed_all
            if (packed_all.device.type == device.type and packed_all.dtype == torch.uint8 and (device.index is None or packed_all.device.index == device.index))
            else packed_all.to(device=device, dtype=torch.uint8)
        )
    else:
        p_dev = torch.from_numpy(np.ascontiguousarray(packed_all, dtype=np.uint8)).to(device)
    has_ap = p_dev.shape[1] >= FP_TOTAL_BYTES and len(weights) >= 5
    if has_ap:
        slices = ((0, 256), (256, 512), (512, 768), (768, 789), (789, 1045))
        eff_w = tuple(float(x) for x in weights[:5])
    else:
        slices = ((0, 256), (256, 512), (512, 768), (768, 789))
        raw_w = tuple(float(x) for x in weights[:4])
        w_sum = sum(raw_w)
        eff_w = tuple(x / w_sum for x in raw_w) if w_sum > 0.0 else (0.45, 0.25, 0.20, 0.10)

    mask_u8 = _gpu_bit_mask(device)
    out_res: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)) for _ in range(nb)
    ]
    for lo in range(0, nb, chunk_bags):
        hi = min(lo + chunk_bags, nb)
        sub_c = c_idx_list[lo:hi]
        sub_r = r_idx_list[lo:hi]
        kc = [len(x) for x in sub_c]
        kr = [len(x) for x in sub_r]
        k_max = max(kc, default=0)
        r_max = max(kr, default=0)
        if k_max == 0 or r_max == 0:
            continue
        b_n = hi - lo
        ci_pad = np.zeros((b_n, k_max), dtype=np.int64)
        ri_pad = np.zeros((b_n, r_max), dtype=np.int64)
        for j, (cx, rx) in enumerate(zip(sub_c, sub_r, strict=True)):
            if len(cx) > 0:
                ci_pad[j, : len(cx)] = cx
            if len(rx) > 0:
                ri_pad[j, : len(rx)] = rx
        ci_t = torch.from_numpy(ci_pad).to(device, non_blocking=True)
        ri_t = torch.from_numpy(ri_pad).to(device, non_blocking=True)

        t_m2_b: torch.Tensor | None = None
        tot_b: torch.Tensor | None = None
        for s_i, ((b_lo, b_hi), w_s) in enumerate(zip(slices, eff_w, strict=True)):
            if s_i > 0 and w_s <= 0.0:
                continue
            pc_sub = p_dev[:, b_lo:b_hi][ci_t]
            pr_sub = p_dev[:, b_lo:b_hi][ri_t]
            a_f = ((pc_sub.unsqueeze(-1) & mask_u8) != 0).to(torch.float16).reshape(b_n, k_max, -1)
            b_f = ((pr_sub.unsqueeze(-1) & mask_u8) != 0).to(torch.float16).reshape(b_n, r_max, -1)
            inter = torch.bmm(a_f, b_f.transpose(1, 2)).float()
            na = a_f.sum(dim=2, keepdim=True, dtype=torch.float32)
            nb_s = b_f.sum(dim=2, keepdim=True, dtype=torch.float32).transpose(1, 2)
            tm = inter / (na + nb_s - inter).clamp_min(1e-6)
            if s_i == 0:
                t_m2_b = tm
                tot_b = w_s * tm
            else:
                assert tot_b is not None
                tot_b = tot_b + w_s * tm
        assert t_m2_b is not None and tot_b is not None
        stacked = torch.stack((t_m2_b, tot_b), dim=0).cpu().numpy().astype(np.float32, copy=False)
        for j, (k_j, r_j) in enumerate(zip(kc, kr, strict=True)):
            out_res[lo + j] = (stacked[0, j, :k_j, :r_j].copy(), stacked[1, j, :k_j, :r_j].copy())
    return out_res


@njit(cache=True)
def _formula_consistency_kernel(
    fc: np.ndarray,
    fr: np.ndarray,
    lo_v: np.ndarray,
    hi_v: np.ndarray,
    f_strides: np.ndarray,
    e_codes: np.ndarray,
    e_masses: np.ndarray,
    exp_dm: np.ndarray,
    use_dm: bool,
    lut_dm_het: np.ndarray,
    lut_dm_oth: np.ndarray,
    lut_dm_bad: np.ndarray,
    lut_no_het: np.ndarray,
    lut_no_oth: np.ndarray,
) -> np.ndarray:
    nc = fc.shape[0]
    nr = fr.shape[0]
    n_el = fc.shape[1]
    out = np.zeros((nc, nr), dtype=np.float32)
    cand_ok = np.zeros(nc, dtype=np.bool_)
    cand_m = np.zeros(nc, dtype=np.float64)
    for i in range(nc):
        s = 0
        ms = 0.0
        for k in range(n_el):
            v = int(fc[i, k])
            s += v
            if use_dm:
                ms += float(v) * e_masses[k]
        cand_ok[i] = s > 0
        cand_m[i] = ms
    ref_ok = np.zeros(nr, dtype=np.bool_)
    ref_m = np.zeros(nr, dtype=np.float64)
    ref_tol = np.zeros(nr, dtype=np.float64)
    ref_has_dm = np.zeros(nr, dtype=np.bool_)
    for j in range(nr):
        s = 0
        ms = 0.0
        for k in range(n_el):
            v = int(fr[j, k])
            s += v
            if use_dm:
                ms += float(v) * e_masses[k]
        ref_ok[j] = s > 0
        ref_m[j] = ms
        if use_dm:
            edm = exp_dm[j]
            if np.isfinite(edm):
                ref_has_dm[j] = True
                ab = -edm if edm < 0.0 else edm
                if ab < 200.0:
                    ab = 200.0
                tol = 25e-6 * ab
                if tol < 0.025:
                    tol = 0.025
                ref_tol[j] = tol
    n_ec = len(e_codes)
    lut_n = len(lut_dm_het)
    for i in range(nc):
        if not cand_ok[i]:
            continue
        cm = cand_m[i]
        for j in range(nr):
            if not ref_ok[j]:
                continue
            l1 = 0
            same_het = True
            in_box = True
            code = np.int64(0)
            for k in range(n_el):
                d = int(fc[i, k]) - int(fr[j, k])
                l1 += -d if d < 0 else d
                if (k == 2 or k >= 4) and d != 0:
                    same_het = False
                if in_box:
                    if d < lo_v[k] or d > hi_v[k]:
                        in_box = False
                    elif f_strides[k] != 0:
                        code += (d - lo_v[k]) * f_strides[k]
            is_exact = False
            if in_box and l1 > 0:
                l_idx = 0
                r_idx = n_ec - 1
                while l_idx <= r_idx:
                    mid = (l_idx + r_idx) >> 1
                    v = e_codes[mid]
                    if v == code:
                        is_exact = True
                        break
                    if v < code:
                        l_idx = mid + 1
                    else:
                        r_idx = mid - 1
            if use_dm:
                if ref_has_dm[j]:
                    raw_diff = (cm - ref_m[j]) - exp_dm[j]
                    diff_m = raw_diff if raw_diff >= 0.0 else -raw_diff
                    ref_scale = cm if cm > ref_m[j] else ref_m[j]
                    if ref_scale < 200.0:
                        ref_scale = 200.0
                    eff_tol = 25e-6 * ref_scale
                    if eff_tol < ref_tol[j]:
                        eff_tol = ref_tol[j]
                    if diff_m <= eff_tol:
                        mass_w = 1.0
                    else:
                        z = (diff_m - eff_tol) / eff_tol
                        mass_w = np.exp(-0.5 * z * z)
                        dp = raw_diff - 1.007276466621
                        if dp < 0.0:
                            dp = -dp
                        dm_p = raw_diff + 1.007276466621
                        if dm_p < 0.0:
                            dm_p = -dm_p
                        diff_pm = dp if dp < dm_p else dm_p
                        if diff_pm <= eff_tol:
                            mw_pm = 0.95
                        else:
                            zp = (diff_pm - eff_tol) / eff_tol
                            mw_pm = 0.95 * np.exp(-0.5 * zp * zp)
                        if mw_pm > mass_w:
                            mass_w = mw_pm
                else:
                    mass_w = 1.0
                if l1 == 0:
                    good_v = 1.0
                elif is_exact:
                    good_v = 0.95
                elif same_het:
                    good_v = float(lut_dm_het[l1]) if l1 < lut_n else 0.0
                else:
                    good_v = float(lut_dm_oth[l1]) if l1 < lut_n else 0.0
                bad_v = float(lut_dm_bad[l1]) if l1 < lut_n else 0.0
                out[i, j] = np.float32(bad_v + mass_w * (good_v - bad_v))
            else:
                if l1 == 0:
                    out[i, j] = np.float32(1.0)
                elif is_exact:
                    out[i, j] = np.float32(0.92)
                elif same_het:
                    out[i, j] = lut_no_het[l1] if l1 < lut_n else np.float32(0.0)
                else:
                    out[i, j] = lut_no_oth[l1] if l1 < lut_n else np.float32(0.0)
    return out


def formula_consistency_matrix(
    forms_cand: np.ndarray,
    forms_ref: np.ndarray,
    expected_delta_mass: np.ndarray | None = None,
) -> np.ndarray:
    fc = np.ascontiguousarray(forms_cand, dtype=np.int16)
    fr = np.ascontiguousarray(forms_ref, dtype=np.int16)
    n_el = int(_EDIT_LO.shape[0])
    if fc.ndim != 2 or fr.ndim != 2 or fc.shape[1] != n_el or fr.shape[1] != n_el:
        raise ValueError(
            f"forms_cand and forms_ref must be 2D arrays with {n_el} columns, got {fc.shape} and {fr.shape}"
        )
    if len(fc) == 0 or len(fr) == 0:
        return np.zeros((len(fc), len(fr)), dtype=np.float32)
    use_dm = expected_delta_mass is not None and len(expected_delta_mass) == len(fr)
    exp_dm = np.ascontiguousarray(expected_delta_mass, dtype=np.float64) if use_dm else np.empty(0, dtype=np.float64)
    return _formula_consistency_kernel(
        fc,
        fr,
        _EDIT_LO,
        _EDIT_HI,
        _EDIT_FULL_STRIDES,
        _EDIT_CODES,
        _ELEM_MASSES_F64,
        exp_dm,
        bool(use_dm),
        _LUT_DM_HET,
        _LUT_DM_OTH,
        _LUT_DM_BAD,
        _LUT_NO_HET,
        _LUT_NO_OTH,
    )


def neighbor_propagation_scores(
    t_m2: np.ndarray,
    t_multi: np.ndarray,
    f_cons: np.ndarray,
    cand_keys: list[str],
    ref_keys: list[str],
    sim_joint: np.ndarray,
    sim_unsh: np.ndarray,
    sim_sh: np.ndarray,
    n_unsh: np.ndarray,
    n_sh: np.ndarray,
    is_plaus: np.ndarray,
    n_spec_hits: np.ndarray,
    *,
    power: float = 3.0,
    top_m: int = 5,
    withhold_own: bool = False,
    sim_joint_raw: np.ndarray | None = None,
    delta_mass: np.ndarray | None = None,
    is_neural: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n_c = len(cand_keys)
    if n_c == 0 or len(ref_keys) == 0:
        z = np.zeros(n_c, dtype=np.float32)
        return {
            "classic_max": z,
            "joint_m2": z,
            "joint_multi": z,
            "joint_chem": z,
            "joint_chem_c1": z,
            "top1_tanimoto": z,
            "exact_lib_sim": z,
        }

    n_tot = np.maximum(np.asarray(n_unsh, dtype=np.float32) + np.asarray(n_sh, dtype=np.float32), 0.0)
    pk_shrink = (n_tot / (n_tot + PK_SHRINK_K)).astype(np.float32)
    spec_mult = (
        1.0
        + SPEC_HIT_BOOST
        * np.minimum(np.maximum(np.asarray(n_spec_hits, dtype=np.float32) - 1.0, 0.0), float(SPEC_HIT_MAX_EXTRA))
    ).astype(np.float32)
    max_cal = np.minimum(1.0, pk_shrink * spec_mult).astype(np.float32)
    sj_clipped = np.clip(np.asarray(sim_joint, dtype=np.float32), 0.0, 1.0).astype(np.float32)
    if sim_joint_raw is not None:
        sj_eff = np.minimum(
            1.0,
            np.clip(np.asarray(sim_joint_raw, dtype=np.float32), 0.0, 1.0) * pk_shrink * spec_mult,
        ).astype(np.float32)
    else:
        sj_eff = np.minimum(sj_clipped, max_cal).astype(np.float32)
    if is_neural is not None and len(is_neural) == len(n_unsh):
        is_nn = np.asarray(is_neural, dtype=np.bool_)
        sj_eff = np.where(is_nn, sj_clipped, sj_eff).astype(np.float32)

    scale_cal = np.float32(JOINT_SCALE_CAL ** (float(power) - 2.0))
    sim_classic = np.minimum(1.0, np.clip(np.maximum(sim_unsh, sim_sh).astype(np.float32), 0.0, 1.0) * pk_shrink)
    w_classic = (np.power(sim_classic, power) * scale_cal).astype(np.float32)
    w_joint = (np.power(sj_eff, power) * scale_cal).astype(np.float32)

    if delta_mass is not None and len(delta_mass) == len(n_unsh):
        is_iso = np.abs(np.asarray(delta_mass, dtype=np.float64)) <= 0.02
        dual_bonus = np.where(((n_unsh >= 1) & (n_sh >= 1)) | (is_iso & (n_unsh >= 3)), 1.15, 1.0).astype(np.float32)
        dual_strong = np.where(((n_unsh >= 2) & (n_sh >= 2)) | (is_iso & (n_unsh >= 6)), 1.10, 1.0).astype(np.float32)
    else:
        dual_bonus = np.where((n_unsh >= 1) & (n_sh >= 1), 1.15, 1.0).astype(np.float32)
        dual_strong = np.where((n_unsh >= 2) & (n_sh >= 2), 1.10, 1.0).astype(np.float32)
    edit_bonus = np.where(is_plaus, 1.08, 1.0).astype(np.float32)
    w_rich = (w_joint * dual_bonus * dual_strong * edit_bonus).astype(np.float32)

    m_classic = t_m2 * w_classic[None, :]
    m_joint_m2 = t_m2 * w_joint[None, :]
    m_joint_multi = t_multi * w_joint[None, :]
    m_chem = (t_multi * (0.65 + 0.35 * f_cons)) * w_rich[None, :]

    if withhold_own:
        n_r = len(ref_keys)
        ref_id_map: dict[str, int] = {}
        r_ids = np.empty(n_r, dtype=np.int32)
        for j, rk in enumerate(ref_keys):
            rid = ref_id_map.get(rk)
            if rid is None:
                rid = len(ref_id_map)
                ref_id_map[rk] = rid
            r_ids[j] = rid
        c_ids = np.fromiter((ref_id_map.get(ck, -1) for ck in cand_keys), dtype=np.int32, count=n_c)
        same = c_ids[:, None] == r_ids[None, :]
        m_classic = np.where(same, 0.0, m_classic)
        m_joint_m2 = np.where(same, 0.0, m_joint_m2)
        m_joint_multi = np.where(same, 0.0, m_joint_multi)
        m_chem = np.where(same, 0.0, m_chem)

    def _agg(mat: np.ndarray) -> np.ndarray:
        mx = mat.max(axis=1)
        if mat.shape[1] <= 1:
            return mx.astype(np.float32)
        k_eff = min(top_m, mat.shape[1])
        part = np.partition(mat, -k_eff, axis=1)[:, -k_eff:]
        return (mx + 0.30 * part.mean(axis=1)).astype(np.float32)

    s_classic = m_classic.max(axis=1).astype(np.float32)
    s_joint_m2 = m_joint_m2.max(axis=1).astype(np.float32)
    s_joint_multi = _agg(m_joint_multi)
    s_joint_chem = _agg(m_chem)

    if withhold_own:
        exact_sim = np.zeros(n_c, dtype=np.float32)
    else:
        pk_exact = np.where(n_tot < 3.0, pk_shrink, 1.0).astype(np.float32)
        ref_key_to_best: dict[str, float] = {}
        for rk, su, sj, pk_e in zip(ref_keys, sim_unsh.tolist(), sj_eff.tolist(), pk_exact.tolist(), strict=True):
            val = max(su * pk_e, sj)
            if val > ref_key_to_best.get(rk, 0.0):
                ref_key_to_best[rk] = val
        exact_sim = np.array([ref_key_to_best.get(ck, 0.0) for ck in cand_keys], dtype=np.float32)
    s_joint_chem_c1 = np.where(exact_sim >= 0.35, s_joint_chem + 2.0 * exact_sim, s_joint_chem).astype(np.float32)

    if withhold_own:
        non_self = ~same
        has_non_self = non_self.any(axis=1)
        first_j = np.argmax(non_self, axis=1)
        top1_tan = np.where(has_non_self, t_multi[np.arange(n_c), first_j], 0.0).astype(np.float32)
    else:
        top1_tan = t_multi[:, 0].astype(np.float32)

    return {
        "classic_max": s_classic,
        "joint_m2": s_joint_m2,
        "joint_multi": s_joint_multi,
        "joint_chem": s_joint_chem,
        "joint_chem_c1": s_joint_chem_c1,
        "top1_tanimoto": top1_tan,
        "exact_lib_sim": exact_sim,
    }
