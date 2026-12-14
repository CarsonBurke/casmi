from __future__ import annotations

import contextlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import ELEMENT_MASSES, formula_vector, parse_formula
from casmi.models.generate import edits as gen_edits
from casmi.pipeline.crossfit import analog_edits

RDLogger.DisableLog("rdApp.*")

FP_NBITS_M2 = 2048
FP_NBITS_M3 = 2048
FP_NBITS_RDK = 2048
FP_NBITS_MACCS = 167
FP_TOTAL_BYTES = (FP_NBITS_M2 + FP_NBITS_M3 + FP_NBITS_RDK) // 8 + (FP_NBITS_MACCS + 7) // 8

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
            for f in ("H2", "O", "H2O", "CO", "C2H4", "O2", "CO2", "SO3", "HPO3")
            for s in (1, -1)
        ]
    ),
    axis=0,
)


def _featurize_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_NBITS_M2)
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_NBITS_M3)
    g_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=FP_NBITS_RDK)
    n = len(smiles_list)
    b_m2 = np.zeros((n, FP_NBITS_M2 // 8), dtype=np.uint8)
    b_m3 = np.zeros((n, FP_NBITS_M3 // 8), dtype=np.uint8)
    b_rdk = np.zeros((n, FP_NBITS_RDK // 8), dtype=np.uint8)
    b_maccs = np.zeros((n, (FP_NBITS_MACCS + 7) // 8), dtype=np.uint8)
    forms = np.zeros((n, 16), dtype=np.int16)
    valid = np.zeros(n, dtype=np.bool_)

    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid[i] = True
        b_m2[i] = np.packbits(g_m2.GetFingerprintAsNumPy(mol).astype(np.uint8))
        b_m3[i] = np.packbits(g_m3.GetFingerprintAsNumPy(mol).astype(np.uint8))
        b_rdk[i] = np.packbits(g_rdk.GetFingerprintAsNumPy(mol).astype(np.uint8))
        mac = np.zeros(FP_NBITS_MACCS + 1, dtype=np.uint8)
        for bit in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            if bit < len(mac):
                mac[bit] = 1
        b_maccs[i] = np.packbits(mac[:168])
        with contextlib.suppress(Exception):
            forms[i] = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))

    packed = np.concatenate([b_m2, b_m3, b_rdk, b_maccs], axis=1)
    return packed, forms, valid


def compute_multi_fp(smiles_list: list[str], *, workers: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(smiles_list)
    if n == 0:
        return (
            np.zeros((0, FP_TOTAL_BYTES), dtype=np.uint8),
            np.zeros((0, 16), dtype=np.int16),
            np.zeros(0, dtype=np.bool_),
        )
    if n < 512 or workers <= 1:
        return _featurize_chunk(smiles_list)
    chunk_size = max(256, (n + workers * 4 - 1) // (workers * 4))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        results = list(ex.map(_featurize_chunk, chunks))
    packed = np.vstack([r[0] for r in results])
    forms = np.vstack([r[1] for r in results])
    valid = np.concatenate([r[2] for r in results])
    return packed, forms, valid


_UNPACK_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32)


def unpack_fp_slice(packed: np.ndarray, byte_lo: int, byte_hi: int, device: torch.device) -> torch.Tensor:
    sub = packed[:, byte_lo:byte_hi]
    bits = _UNPACK_LUT[sub].reshape(sub.shape[0], -1)
    return torch.from_numpy(bits).to(device)


@torch.no_grad()
def tanimoto_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter = a @ b.T
    na = a.sum(dim=1, keepdim=True)
    nb = b.sum(dim=1, keepdim=True).T
    denom = (na + nb - inter).clamp_min(1e-6)
    return inter / denom


@torch.no_grad()
def multi_fp_tanimoto(
    packed_cand: np.ndarray,
    packed_ref: np.ndarray,
    *,
    weights: tuple[float, float, float, float] = (0.45, 0.25, 0.20, 0.10),
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if len(packed_cand) == 0 or len(packed_ref) == 0:
        z = np.zeros((len(packed_cand), len(packed_ref)), dtype=np.float32)
        return z, z
    slices = ((0, 256), (256, 512), (512, 768), (768, 789))
    t_m2 = tanimoto_matrix(
        unpack_fp_slice(packed_cand, 0, 256, device),
        unpack_fp_slice(packed_ref, 0, 256, device),
    )
    total = weights[0] * t_m2
    for (lo, hi), w in zip(slices[1:], weights[1:], strict=True):
        if w > 0.0:
            total = total + w * tanimoto_matrix(
                unpack_fp_slice(packed_cand, lo, hi, device),
                unpack_fp_slice(packed_ref, lo, hi, device),
            )
    return t_m2.cpu().numpy().astype(np.float32), total.cpu().numpy().astype(np.float32)


def formula_consistency_matrix(
    forms_cand: np.ndarray,
    forms_ref: np.ndarray,
    expected_delta_mass: np.ndarray | None = None,
) -> np.ndarray:
    if len(forms_cand) == 0 or len(forms_ref) == 0:
        return np.zeros((len(forms_cand), len(forms_ref)), dtype=np.float32)
    cand_ok = forms_cand.sum(axis=1) > 0
    ref_ok = forms_ref.sum(axis=1) > 0
    both_ok = cand_ok[:, None] & ref_ok[None, :]
    diff = forms_cand[:, None, :] - forms_ref[None, :, :]
    l1 = np.abs(diff).sum(axis=2).astype(np.float32)
    same_het = (diff[:, :, 2] == 0) & np.all(diff[:, :, 4:] == 0, axis=2)
    is_exact_edit = np.zeros(l1.shape, dtype=np.bool_)
    for d in EDIT_FORMULA_DELTAS:
        is_exact_edit |= np.all(diff == d[None, None, :], axis=2)
    if expected_delta_mass is not None and len(expected_delta_mass) == len(forms_ref):
        exp_dm = np.asarray(expected_delta_mass, dtype=np.float64)[None, :]
        has_dm = np.isfinite(exp_dm)
        dm_cand = np.tensordot(diff.astype(np.float64), ELEMENT_MASSES, axes=([2], [0]))
        tol = np.maximum(0.025, 25e-6 * np.maximum(np.abs(exp_dm), 200.0))
        mass_ok = (~has_dm) | (np.abs(dm_cand - exp_dm) <= tol)
        score = np.where(
            ~both_ok,
            0.0,
            np.where(
                (l1 == 0) & mass_ok,
                1.0,
                np.where(
                    is_exact_edit & mass_ok,
                    0.95,
                    np.where(
                        mass_ok & same_het,
                        np.exp(-l1 / 20.0) * 0.82,
                        np.where(
                            mass_ok,
                            np.exp(-l1 / 14.0) * 0.65,
                            np.exp(-l1 / 10.0) * 0.25,
                        ),
                    ),
                ),
            ),
        )
        return score.astype(np.float32)
    score = np.where(
        ~both_ok,
        0.0,
        np.where(
            l1 == 0,
            1.0,
            np.where(
                is_exact_edit,
                0.92,
                np.where(same_het, np.exp(-l1 / 18.0) * 0.72, np.exp(-l1 / 10.0) * 0.35),
            ),
        ),
    )
    return score.astype(np.float32)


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
    power: float = 2.0,
    top_m: int = 5,
    withhold_own: bool = False,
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

    sim_classic = np.maximum(sim_unsh, sim_sh).astype(np.float32)
    w_classic = np.power(np.clip(sim_classic, 0.0, 1.0), power)
    w_joint = np.power(np.clip(sim_joint, 0.0, 1.0), power)

    dual_bonus = np.where((n_unsh >= 1) & (n_sh >= 1), 1.15, 1.0).astype(np.float32)
    dual_strong = np.where((n_unsh >= 2) & (n_sh >= 2), 1.10, 1.0).astype(np.float32)
    edit_bonus = np.where(is_plaus, 1.15, 0.90).astype(np.float32)
    spec_bonus = (1.0 + 0.12 * np.log1p(np.maximum(n_spec_hits - 1, 0))).astype(np.float32)
    w_rich = w_joint * dual_bonus * dual_strong * edit_bonus * spec_bonus

    m_classic = t_m2 * w_classic[None, :]
    m_joint_m2 = t_m2 * w_joint[None, :]
    m_joint_multi = t_multi * w_joint[None, :]
    m_chem = (t_multi * (0.65 + 0.35 * f_cons)) * w_rich[None, :]

    if withhold_own:
        same = np.array([[ck == rk for rk in ref_keys] for ck in cand_keys], dtype=np.bool_)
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
        ref_key_to_best: dict[str, float] = {}
        for rk, su, sj in zip(ref_keys, sim_unsh.tolist(), sim_joint.tolist(), strict=True):
            val = max(su, sj)
            if val > ref_key_to_best.get(rk, 0.0):
                ref_key_to_best[rk] = val
        exact_sim = np.array([ref_key_to_best.get(ck, 0.0) for ck in cand_keys], dtype=np.float32)
    s_joint_chem_c1 = np.where(exact_sim >= 0.35, s_joint_chem + 2.0 * exact_sim, s_joint_chem).astype(np.float32)

    return {
        "classic_max": s_classic,
        "joint_m2": s_joint_m2,
        "joint_multi": s_joint_multi,
        "joint_chem": s_joint_chem,
        "joint_chem_c1": s_joint_chem_c1,
        "top1_tanimoto": t_multi[:, 0].astype(np.float32),
        "exact_lib_sim": exact_sim,
    }
