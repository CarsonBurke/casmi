from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, RDConfig, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.core.chem import formula_vector, parse_formula

RDLogger.DisableLog("rdApp.*")

FP_NBITS_M2 = 2048
FP_NBITS_M3 = 2048
FP_NBITS_RDK = 2048
FP_NBITS_MACCS = 167
FP_NBITS_AP = 2048

_NP_FSCORE = None
_NP_MOD = None
_SA_MOD = None
_TAUT_ENUM = None
_TAUT_ENUM_16 = None

_RDKIT_POOL: ProcessPoolExecutor | None = None
_RDKIT_POOL_WORKERS: int = 0


def _get_tautomer_enumerator():
    global _TAUT_ENUM
    if _TAUT_ENUM is None:
        _TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
    return _TAUT_ENUM


def _get_tautomer_enumerator_16():
    global _TAUT_ENUM_16
    if _TAUT_ENUM_16 is None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(16)
        te.SetMaxTransforms(1000)
        _TAUT_ENUM_16 = te
    return _TAUT_ENUM_16


def metric_keys_worker_chunk(smiles_list: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    te = _get_tautomer_enumerator()
    out: list[str] = []
    for smi in smiles_list:
        if not smi:
            out.append("")
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append(smi)
                continue
            Chem.RemoveStereochemistry(mol)
            canon = te.Canonicalize(mol)
            ik = Chem.MolToInchiKey(canon)
            out.append(ik[:14] if ik else smi)
        except Exception:
            out.append(smi)
    return out


def canon_ik_worker_chunk(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    RDLogger.DisableLog("rdApp.*")
    te = _get_tautomer_enumerator_16()
    out: list[tuple[str, str]] = []
    for ik, smi in pairs:
        if not smi:
            out.append((ik, ik))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((ik, ik))
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            ck = Chem.MolToInchiKey(te.Canonicalize(mol))[:14] or ik
        except (ValueError, RuntimeError):
            ck = ik
        out.append((ik, ck))
    return out


def _ensure_rdkit_contrib() -> None:
    global _NP_FSCORE, _NP_MOD, _SA_MOD
    if _NP_MOD is not None and _SA_MOD is not None:
        return
    np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if np_dir not in sys.path:
        sys.path.append(np_dir)
    if sa_dir not in sys.path:
        sys.path.append(sa_dir)
    import npscorer
    import sascorer

    _NP_MOD = npscorer
    _SA_MOD = sascorer
    _NP_FSCORE = npscorer.readNPModel()


def shutdown_rdkit_pool() -> None:
    global _RDKIT_POOL, _RDKIT_POOL_WORKERS
    if _RDKIT_POOL is not None:
        with contextlib.suppress(Exception):
            _RDKIT_POOL.shutdown(wait=False, cancel_futures=True)
        _RDKIT_POOL = None
        _RDKIT_POOL_WORKERS = 0


atexit.register(shutdown_rdkit_pool)


def _cap_workers(workers: int) -> int:
    cap = int(workers)
    for env_k in ("CASMI_SHARD_WORKERS", "MLQ_CPUS", "PYTHON_CPU_COUNT"):
        env_v = os.environ.get(env_k)
        if env_v:
            with contextlib.suppress(ValueError):
                cap = min(cap, max(1, int(env_v)))
    cpu_cnt = os.cpu_count()
    if cpu_cnt:
        cap = min(cap, cpu_cnt)
    return max(1, min(cap, 8))


def get_rdkit_pool(workers: int) -> ProcessPoolExecutor:
    global _RDKIT_POOL, _RDKIT_POOL_WORKERS
    eff = _cap_workers(workers)
    if _RDKIT_POOL is not None and eff <= _RDKIT_POOL_WORKERS:
        return _RDKIT_POOL
    shutdown_rdkit_pool()
    if "forkserver" in mp.get_all_start_methods():
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload([])
    else:
        ctx = mp.get_context("spawn")
    _RDKIT_POOL = ProcessPoolExecutor(max_workers=eff, mp_context=ctx)
    _RDKIT_POOL_WORKERS = eff
    return _RDKIT_POOL


def featurize_multi_fp_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_NBITS_M2)
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_NBITS_M3)
    g_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=FP_NBITS_RDK)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FP_NBITS_AP, countSimulation=False)
    n = len(smiles_list)
    b_m2 = np.zeros((n, FP_NBITS_M2 // 8), dtype=np.uint8)
    b_m3 = np.zeros((n, FP_NBITS_M3 // 8), dtype=np.uint8)
    b_rdk = np.zeros((n, FP_NBITS_RDK // 8), dtype=np.uint8)
    b_maccs = np.zeros((n, (FP_NBITS_MACCS + 7) // 8), dtype=np.uint8)
    b_ap = np.zeros((n, FP_NBITS_AP // 8), dtype=np.uint8)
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
        b_ap[i] = np.packbits(g_ap.GetFingerprintAsNumPy(mol).astype(np.uint8))
        with contextlib.suppress(Exception):
            forms[i] = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))

    packed = np.concatenate([b_m2, b_m3, b_rdk, b_maccs, b_ap], axis=1)
    return packed, forms, valid


def desc_chunk_with_formula(smis: list[str]) -> tuple[np.ndarray, list[str]]:
    RDLogger.DisableLog("rdApp.*")
    _ensure_rdkit_contrib()
    out = np.zeros((len(smis), 12), dtype=np.float32)
    forms: list[str] = [""] * len(smis)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        forms[i] = str(rdMolDescriptors.CalcMolFormula(m))
        n_heavy = max(m.GetNumHeavyAtoms(), 1)
        try:
            np_s = float(_NP_MOD.scoreMol(m, _NP_FSCORE))
        except Exception:
            np_s = 0.0
        try:
            sa_s = float(_SA_MOD.calculateScore(m))
        except Exception:
            sa_s = 5.0
        mw = float(Descriptors.ExactMolWt(m))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
        tpsa = float(rdMolDescriptors.CalcTPSA(m))
        hbd = float(rdMolDescriptors.CalcNumHBD(m))
        hba = float(rdMolDescriptors.CalcNumHBA(m))
        rotb = float(rdMolDescriptors.CalcNumRotatableBonds(m))
        n_rings = float(rdMolDescriptors.CalcNumRings(m))
        n_arom = float(rdMolDescriptors.CalcNumAromaticRings(m))
        n_het = float(rdMolDescriptors.CalcNumHeteroatoms(m))
        chg = float(abs(Chem.GetFormalCharge(m)))
        out[i, 0] = np.clip(np_s / 5.0, -2.0, 2.0)
        out[i, 1] = np.clip(sa_s / 10.0, 0.0, 2.0)
        out[i, 2] = np.clip(np.log1p(max(mw, 0.0)) / 7.0, 0.0, 2.0)
        out[i, 3] = np.clip(fsp3, 0.0, 1.0)
        out[i, 4] = np.clip(tpsa / 200.0, 0.0, 4.0)
        out[i, 5] = np.clip(hbd / 10.0, 0.0, 4.0)
        out[i, 6] = np.clip(hba / 15.0, 0.0, 4.0)
        out[i, 7] = np.clip(rotb / 15.0, 0.0, 4.0)
        out[i, 8] = np.clip(n_rings / 8.0, 0.0, 4.0)
        out[i, 9] = np.clip(n_arom / 6.0, 0.0, 4.0)
        out[i, 10] = np.clip(n_het / float(n_heavy), 0.0, 1.0)
        out[i, 11] = np.clip(chg, 0.0, 4.0)
    return out, forms
