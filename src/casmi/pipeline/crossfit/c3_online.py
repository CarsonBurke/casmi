from __future__ import annotations

import contextlib
import gc
import importlib
import inspect
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.core import isotopes
from casmi.core.chem import ELEMENT_MASSES, MONOISOTOPIC, formula_vector, metric_keys_chunk, parse_formula
from casmi.core.runtime import deadline_exceeded, mp_context_clean, shard_workers
from casmi.pipeline.crossfit import (
    analog_edits,
    analog_score,
    c3_guided,
    c3_prior,
    c3_pseudo_ms3,
    c3_pubchem_guided,
    c3_site_score,
)

ONLINE_C3_SCHEMA = "casmi.c3_online.v1"
RGROUP_VOCAB_FILENAMES: tuple[str, ...] = ("rgroup_vocab.parquet", "rgroup_vocab_f0clean_v2.parquet")
PARTNER_BANK_FILENAMES: tuple[str, ...] = ("partner_bank.parquet", "couple_partner_bank_f0clean_v2.parquet")
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FAST_TAUT = rdMolStandardize.TautomerEnumerator()
_FAST_TAUT.SetMaxTautomers(64)
_FAST_TAUT.SetMaxTransforms(64)
_FAST_TAUT.SetReassignStereo(False)


@lru_cache(maxsize=65536)
def _fast_ik14(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    try:
        return str(Chem.MolToInchiKey(mol))[:14]
    except (ValueError, RuntimeError):
        return ""


_CANON_MK_CACHE_MAX = 262_144
_CANON_MK_CACHE: dict[str, str] = {}


def _canon_metric_key(smi: str) -> str:
    if not smi:
        return ""
    cached = _CANON_MK_CACHE.get(smi)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        res = smi
    else:
        Chem.RemoveStereochemistry(mol)
        try:
            can = _FAST_TAUT.Canonicalize(mol)
            mk = str(Chem.MolToInchiKey(can))[:14]
            res = mk or _fast_ik14(smi) or smi
        except (ValueError, RuntimeError):
            res = _fast_ik14(smi) or smi
    if len(_CANON_MK_CACHE) >= _CANON_MK_CACHE_MAX:
        _CANON_MK_CACHE.clear()
    _CANON_MK_CACHE[smi] = res
    return res


def _resolve_canon_metric_keys(
    smiles_list: Sequence[str],
    *,
    workers: int = 1,
    cache: dict[str, str] | None = None,
) -> dict[str, str]:
    eff_cache = _CANON_MK_CACHE if cache is None else cache
    if cache is None and len(eff_cache) >= _CANON_MK_CACHE_MAX:
        eff_cache.clear()
    missing: list[str] = []
    seen_miss: set[str] = set()
    for smi in smiles_list:
        if not smi or smi in eff_cache or smi in seen_miss:
            continue
        seen_miss.add(smi)
        missing.append(smi)
    if not missing:
        return eff_cache
    if workers > 1 and len(missing) >= 256:
        n_w = min(int(workers), max(1, len(missing) // 64))
        chunk_sz = max(64, (len(missing) + n_w * 4 - 1) // (n_w * 4))
        chunks = [missing[i : i + chunk_sz] for i in range(0, len(missing), chunk_sz)]
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp_context_clean()) as ex:
            resolved_parts = list(ex.map(metric_keys_chunk, chunks))
        keys_out = [k for part in resolved_parts for k in part]
    else:
        keys_out = [_canon_metric_key(s) for s in missing]
    for smi, mk in zip(missing, keys_out, strict=True):
        eff_cache[smi] = mk
    return eff_cache


def _pack_m2_u64(smiles_list: list[str]) -> np.ndarray:
    out = np.zeros((len(smiles_list), 32), dtype=np.uint64)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.GetNumAtoms() > 0:
            out[i] = np.packbits(_M2_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
    return out


def load_rgroup_vocab_parquet(
    path: Path,
    *,
    max_per_formula: int = 12,
) -> dict[str, list[tuple[str, int, int]]]:
    df = pl.read_parquet(path)
    vocab: dict[str, list[tuple[str, int, int]]] = {}
    for f, sub, n_sub, cnt in df.select("formula", "sub", "n_sub", "count").iter_rows():
        lst = vocab.setdefault(str(f), [])
        if len(lst) < max_per_formula:
            lst.append((str(sub), int(n_sub), int(cnt)))
    return vocab


def load_partner_bank_parquet(
    path: Path,
    *,
    max_per_formula: int = 16,
) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    df = pl.read_parquet(path)
    bank: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    for role, fstr, fsmi, site, cnt in df.select("role", "formula", "smiles", "site", "count").iter_rows():
        lst = bank.setdefault((str(role), str(fstr)), [])
        if len(lst) < max_per_formula:
            lst.append((str(fsmi), int(site), int(cnt)))
    return bank


def resolve_c3_vocab_paths(
    search_dirs: list[Path],
    vocab_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    candidates: list[Path] = []
    if vocab_dir is not None and str(vocab_dir):
        vp = Path(vocab_dir)
        if vp.is_absolute():
            candidates.append(vp)
        else:
            for base in search_dirs:
                candidates.append(base / vp)
            candidates.append(vp)
    for base in search_dirs:
        candidates.append(base / "c3_vocab")
        candidates.append(base)
    seen: set[Path] = set()
    uniq_dirs: list[Path] = []
    for d in candidates:
        if d.is_dir():
            rd = d.resolve()
            if rd not in seen:
                seen.add(rd)
                uniq_dirs.append(d)
    vocab_p: Path | None = None
    bank_p: Path | None = None
    for d in uniq_dirs:
        if vocab_p is None:
            for name in RGROUP_VOCAB_FILENAMES:
                p = d / name
                if p.is_file():
                    vocab_p = p
                    break
        if bank_p is None:
            for name in PARTNER_BANK_FILENAMES:
                p = d / name
                if p.is_file():
                    bank_p = p
                    break
        if vocab_p is not None and bank_p is not None:
            break
    return vocab_p, bank_p


def resolve_c3_coco_dir(search_dirs: list[Path]) -> Path | None:
    candidates: list[Path] = []
    for base in search_dirs:
        candidates.append(base / "coco9216")
        candidates.append(base / "c3_coco9216")
        candidates.append(base)
    candidates.append(c3_guided.DEFAULT_COCO9216_CACHE)
    seen: set[Path] = set()
    for d in candidates:
        if not d.is_dir():
            continue
        rd = d.resolve()
        if rd in seen:
            continue
        seen.add(rd)
        if _coco_index_ready(d):
            return d
    return None


def should_run_c3(
    c1_s1: float,
    cat_top1_iso: float | None,
    *,
    cat_top1_ll_gen: float | None = None,
    s2_absent_logit: float | None = None,
    gate_c1_max: float = 0.75,
    gate_iso_max: float = 2.0,
    gate_ll_gen_max: float = 0.75,
    gate_iso_metric: str = "ll_gen",
    gate_s2_absent_min: float | None = None,
) -> bool:
    if math.isfinite(float(c1_s1)) and float(c1_s1) >= float(gate_c1_max):
        return False
    if gate_s2_absent_min is not None and s2_absent_logit is not None and math.isfinite(float(s2_absent_logit)):
        return float(s2_absent_logit) >= float(gate_s2_absent_min)
    if (
        gate_iso_metric == "ll_gen"
        and cat_top1_ll_gen is not None
        and math.isfinite(float(cat_top1_ll_gen))
    ):
        return float(cat_top1_ll_gen) < float(gate_ll_gen_max)
    return not (
        cat_top1_iso is not None
        and math.isfinite(float(cat_top1_iso))
        and float(cat_top1_iso) >= float(gate_iso_max)
    )


def _normalize_extra_candidates(raw_items: object) -> list[tuple[str, str, float, float | None, int]]:
    if not raw_items:
        return []
    out: list[tuple[str, str, float, float | None, int]] = []
    for item in raw_items:
        if isinstance(item, str):
            if item:
                out.append((item, "extra", 0.0, None, 0))
        elif isinstance(item, dict):
            smi = str(item.get("smiles") or "")
            if smi:
                route = str(item.get("route") or "extra")
                pms3_raw = item.get("pms3")
                pms3 = float(pms3_raw) if pms3_raw is not None else 0.0
                wlp_raw = item.get("writer_logp")
                if wlp_raw is None:
                    wlp_raw = item.get("logp")
                wlp: float | None = None
                if wlp_raw is not None:
                    wlp_f = float(wlp_raw)
                    if math.isfinite(wlp_f):
                        wlp = wlp_f
                wc_raw = item.get("writer_count")
                if wc_raw is None:
                    wc_raw = item.get("count")
                wc = max(0, int(wc_raw)) if wc_raw is not None else 0
                out.append((smi, route, pms3 if math.isfinite(pms3) else 0.0, wlp, wc))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            smi = str(item[0] or "")
            if smi:
                route = str(item[1]) if len(item) >= 2 and item[1] else "extra"
                pms3 = float(item[2]) if len(item) >= 3 and item[2] is not None else 0.0
                wlp = None
                if len(item) >= 4 and item[3] is not None:
                    wlp_f = float(item[3])
                    if math.isfinite(wlp_f):
                        wlp = wlp_f
                wc = max(0, int(item[4])) if len(item) >= 5 and item[4] is not None else 0
                out.append((smi, route, pms3 if math.isfinite(pms3) else 0.0, wlp, wc))
    return out


def _model_device(model: object | None, fallback: torch.device) -> torch.device:
    if model is None:
        return fallback
    mw = getattr(model, "mass_weight", None)
    if torch.is_tensor(mw):
        return mw.device
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        p = next(params_fn(), None)
        if p is not None and torch.is_tensor(p):
            return p.device
    return fallback


def _best_query_precursor_isotopes(q_scans: list[dict] | None) -> tuple[np.ndarray | None, str | None]:
    if not q_scans:
        return None, None
    best_obs: np.ndarray | None = None
    best_adduct: str | None = None
    best_m0 = -1.0
    for sc in q_scans:
        pmz_raw = sc.get("precursor_mz")
        mzs = sc.get("mz")
        intens = sc.get("intensity")
        if pmz_raw is None or mzs is None or intens is None:
            continue
        pmz = float(pmz_raw)
        if not math.isfinite(pmz) or pmz <= 0.0 or len(mzs) == 0 or len(mzs) != len(intens):
            continue
        adduct = str(sc.get("adduct") or "") or None
        with contextlib.suppress(Exception):
            obs = isotopes.extract_precursor_isotopes(pmz, mzs, intens, adduct=adduct)
            if (
                float(obs[5]) > 0.5
                and float(obs[0]) >= isotopes.MIN_M0_REL
                and float(obs[1]) > 0.0
                and float(obs[0]) > best_m0
            ):
                best_m0 = float(obs[0])
                best_obs = obs
                best_adduct = adduct
    return best_obs, best_adduct


def _has_mass_term(mass_model: object | None) -> bool:
    if mass_model is None or not callable(getattr(mass_model, "mass_term", None)):
        return False
    if hasattr(mass_model, "cfg"):
        return bool(getattr(mass_model.cfg, "formula", True)) and hasattr(mass_model, "mass_weight")
    return True


def _average_prob_arrays(arrs: list[np.ndarray]) -> np.ndarray:
    if len(arrs) == 1:
        return arrs[0].astype(np.float32, copy=False)
    dims = [int(a.shape[-1]) for a in arrs]
    if len(set(dims)) == 1:
        return np.mean(np.stack(arrs, axis=0), axis=0, dtype=np.float64).astype(np.float32)
    n_rows = int(arrs[0].shape[0])
    max_d = max(dims)
    acc = np.zeros((n_rows, max_d), dtype=np.float64)
    cnt = np.zeros((1, max_d), dtype=np.float64)
    for a in arrs:
        d_m = int(a.shape[-1])
        acc[:, :d_m] += a
        cnt[:, :d_m] += 1.0
    return (acc / np.maximum(cnt, 1.0)).astype(np.float32)


def _average_logit_probs(arrs: list[np.ndarray]) -> np.ndarray:
    if len(arrs) == 1:
        x = np.clip(np.asarray(arrs[0], dtype=np.float64), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
    mean_logits = _average_prob_arrays(arrs)
    x = np.clip(mean_logits.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _average_l2_normalized(arrs: list[np.ndarray]) -> np.ndarray:
    normed: list[np.ndarray] = []
    for a in arrs:
        af = np.asarray(a, dtype=np.float64)
        norms = np.linalg.norm(af, axis=-1, keepdims=True)
        normed.append(af / np.maximum(norms, 1e-8))
    return _average_prob_arrays(normed)


def _score_formula_candidates(
    qm: float,
    f_arr: np.ndarray,
    f_masses: np.ndarray,
    *,
    formula_u: torch.Tensor | None = None,
    formula_mod: object | None = None,
    formula_w: float = 0.0,
    mass_model: object | None = None,
    formula_scorers: list[tuple[torch.Tensor, object, float]] | None = None,
    mass_models: list[object] | None = None,
    bag_iso_scorers: list[tuple[torch.Tensor, object]] | None = None,
    f_sizes: np.ndarray | None = None,
    obs_iso: np.ndarray | None = None,
    adduct: str | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    eff_device = device if device is not None else torch.device("cpu")
    scores = np.zeros(len(f_arr), dtype=np.float64)
    if len(f_arr) == 0:
        return scores
    if formula_scorers:
        ll_sum = np.zeros(len(f_arr), dtype=np.float64)
        n_f = 0
        with torch.no_grad():
            for fu_m, fmod_m, fw_m in formula_scorers:
                if fu_m is None or fmod_m is None or fw_m == 0.0:
                    continue
                f_dev = _model_device(fmod_m, eff_device)
                f_t = torch.from_numpy(f_arr).to(f_dev)
                u_t = fu_m.to(f_dev)
                ll_m = (fw_m * fmod_m.loglik(u_t[None, None], f_t[None]).squeeze(0).float()).cpu().numpy()
                ll_sum += np.nan_to_num(ll_m.astype(np.float64), nan=-1e6, posinf=0.0, neginf=-1e6)
                n_f += 1
        if n_f > 0:
            scores += ll_sum / n_f
    elif formula_u is not None and formula_mod is not None and formula_w != 0.0:
        with torch.no_grad():
            f_dev = _model_device(formula_mod, eff_device)
            f_t = torch.from_numpy(f_arr).to(f_dev)
            u_t = formula_u.to(f_dev)
            ll = (formula_w * formula_mod.loglik(u_t[None, None], f_t[None]).squeeze(0).float()).cpu().numpy()
        scores += np.nan_to_num(ll.astype(np.float64), nan=-1e6, posinf=0.0, neginf=-1e6)
    if mass_models and np.isfinite(qm) and qm > 0.0:
        ppm = (qm - f_masses) / np.maximum(f_masses, 1.0) * 1e6
        mt_sum = np.zeros(len(f_arr), dtype=np.float64)
        n_m = 0
        with torch.no_grad():
            for mm in mass_models:
                if not _has_mass_term(mm):
                    continue
                m_dev = _model_device(mm, eff_device)
                mt_m = mm.mass_term(torch.from_numpy(ppm.astype(np.float32)).to(m_dev)).float().cpu().numpy()
                mt_sum += np.nan_to_num(mt_m.astype(np.float64), nan=-1e6, posinf=0.0, neginf=-1e6)
                n_m += 1
        if n_m > 0:
            scores += mt_sum / n_m
    elif _has_mass_term(mass_model) and np.isfinite(qm) and qm > 0.0:
        ppm = (qm - f_masses) / np.maximum(f_masses, 1.0) * 1e6
        with torch.no_grad():
            m_dev = _model_device(mass_model, eff_device)
            mt = mass_model.mass_term(torch.from_numpy(ppm.astype(np.float32)).to(m_dev)).float().cpu().numpy()
        scores += np.nan_to_num(mt.astype(np.float64), nan=-1e6, posinf=0.0, neginf=-1e6)
    if f_sizes is not None:
        scores += 0.10 * np.log1p(np.minimum(np.maximum(f_sizes, 0.0), 500.0))
    used_bag_iso = False
    if bag_iso_scorers:
        bi_sum = np.zeros(len(f_arr), dtype=np.float64)
        n_bi = 0
        with torch.no_grad():
            for obs_t, bm in bag_iso_scorers:
                if obs_t is None or bm is None or not hasattr(bm, "iso_loglik"):
                    continue
                with contextlib.suppress(Exception):
                    b_dev = _model_device(bm, eff_device)
                    f_t = torch.from_numpy(f_arr).to(b_dev)
                    o_t = obs_t.to(b_dev)
                    iso_w_fn = getattr(bm, "iso_w", None)
                    w_iso_m = float(iso_w_fn().float().item()) if callable(iso_w_fn) else 1.0
                    il_m = (w_iso_m * bm.iso_loglik(o_t[None, None], f_t[None]).squeeze(0).float()).cpu().numpy()
                    bi_sum += np.nan_to_num(il_m.astype(np.float64), nan=0.0, posinf=0.0, neginf=-12.0)
                    n_bi += 1
        if n_bi > 0:
            scores += bi_sum / n_bi
            used_bag_iso = True
    if not used_bag_iso and obs_iso is not None and float(obs_iso[1]) > 0.0:
        with contextlib.suppress(Exception):
            iso_ll = isotopes.score_candidate_isotopes(obs_iso, f_arr, adduct=adduct)[..., -1]
            iso_clean = np.nan_to_num(iso_ll.astype(np.float64), nan=0.0, posinf=0.0, neginf=-12.0)
            scores += 0.25 * np.clip(iso_clean, -12.0, 0.0)
    return scores


def _halogen_tuples(
    qm: float,
    formula_u: torch.Tensor | None,
    formula_mod: object | None,
    formula_scorers: list[tuple[torch.Tensor, object, float]] | None,
) -> list[tuple[int, int, int, int]]:
    tuples: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
    active = {6: False, 7: False, 8: False, 9: False}
    scorers: list[tuple[torch.Tensor, object]] = []
    if formula_scorers:
        for fu_m, fmod_m, fw_m in formula_scorers:
            if fu_m is not None and fmod_m is not None and fw_m != 0.0:
                scorers.append((fu_m, fmod_m))
    elif formula_u is not None and formula_mod is not None:
        scorers.append((formula_u, formula_mod))
    if scorers:
        for fu_m, fmod_m in scorers:
            h_idx = getattr(fmod_m, "hetero_idx", None)
            if not h_idx:
                continue
            fu_cpu = fu_m.detach().float().cpu().reshape(-1)
            for pos, el_i in enumerate(h_idx):
                if el_i in active and pos < len(fu_cpu) and float(fu_cpu[pos].item()) > -3.5:
                    active[el_i] = True
    elif qm <= 750.0:
        active = {6: True, 7: True, 8: True, 9: True}
    if active[6]:
        for k in range(1, 7):
            tuples.append((k, 0, 0, 0))
    if active[7]:
        for k in range(1, 5):
            tuples.append((0, k, 0, 0))
    if active[8]:
        for k in range(1, 4):
            tuples.append((0, 0, k, 0))
    if active[9]:
        for k in range(1, 3):
            tuples.append((0, 0, 0, k))
    if active[6] and active[7]:
        for kf in (1, 2, 3):
            for kcl in (1, 2):
                tuples.append((kf, kcl, 0, 0))
    if active[6] and active[8]:
        tuples.append((1, 0, 1, 0))
        tuples.append((3, 0, 1, 0))
    if active[7] and active[8]:
        tuples.append((0, 1, 1, 0))
    return tuples


def decompose_mass_chnops(
    qm: float,
    tol_da: float,
    *,
    max_out: int = 32,
    max_raw: int = 50_000,
    allow_halogens: bool = True,
    formula_u: torch.Tensor | None = None,
    formula_mod: object | None = None,
    formula_w: float = 0.0,
    mass_model: object | None = None,
    formula_scorers: list[tuple[torch.Tensor, object, float]] | None = None,
    mass_models: list[object] | None = None,
    obs_iso: np.ndarray | None = None,
    adduct: str | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    if not np.isfinite(qm) or qm < 50.0 or qm > 2500.0 or tol_da <= 0.0 or max_out <= 0:
        return np.zeros((0, 16), dtype=np.int16)
    m_c = MONOISOTOPIC["C"]
    m_h = MONOISOTOPIC["H"]
    m_n = MONOISOTOPIC["N"]
    m_o = MONOISOTOPIC["O"]
    m_p = MONOISOTOPIC["P"]
    m_s = MONOISOTOPIC["S"]
    m_f = MONOISOTOPIC["F"]
    m_cl = MONOISOTOPIC["Cl"]
    m_br = MONOISOTOPIC["Br"]
    m_i = MONOISOTOPIC["I"]
    hal_list = (
        _halogen_tuples(qm, formula_u, formula_mod, formula_scorers)
        if allow_halogens
        else [(0, 0, 0, 0)]
    )
    parts_out: list[np.ndarray] = []
    parts_err: list[np.ndarray] = []
    for nf, ncl, nbr, ni in hal_list:
        hal_mass = nf * m_f + ncl * m_cl + nbr * m_br + ni * m_i
        qm_eff = qm - hal_mass
        if qm_eff < 24.0:
            continue
        x_hal = nf + ncl + nbr + ni
        max_n = min(int(qm_eff / 40.0) + 4, 28)
        max_o = min(int(qm_eff / 24.0) + 4, 48)
        max_p = 4 if qm_eff >= 250.0 else (3 if qm_eff >= 150.0 else 1)
        max_s = 4 if qm_eff >= 250.0 else (2 if qm_eff >= 150.0 else 1)
        g_n, g_o, g_p, g_s = np.meshgrid(
            np.arange(0, max_n + 1, dtype=np.int32),
            np.arange(0, max_o + 1, dtype=np.int32),
            np.arange(0, max_p + 1, dtype=np.int32),
            np.arange(0, max_s + 1, dtype=np.int32),
            indexing="ij",
        )
        fn = g_n.ravel()
        fo = g_o.ravel()
        fp = g_p.ravel()
        fs = g_s.ravel()
        rem = qm_eff - (fn * m_n + fo * m_o + fp * m_p + fs * m_s)
        keep = rem >= 24.0
        if not keep.any():
            continue
        fn, fo, fp, fs, rem = fn[keep], fo[keep], fp[keep], fs[keep], rem[keep]
        c_lo = np.maximum(
            1, np.ceil((rem - m_h * np.maximum(fn + fp + 2 - x_hal, 0) - tol_da) / (m_c + 2.0 * m_h)).astype(np.int32)
        )
        c_hi = np.floor((rem + tol_da) / (m_c + (0.0 if x_hal > 0 else 0.2 * m_h))).astype(np.int32)
        c_lo = np.maximum(c_lo, np.ceil(fn / 1.5).astype(np.int32))
        c_lo = np.maximum(c_lo, np.ceil(fo / 1.8).astype(np.int32))
        c_lo = np.maximum(c_lo, np.ceil(fs / 0.6).astype(np.int32))
        c_lo = np.maximum(c_lo, np.ceil(fp / 0.6).astype(np.int32))
        if x_hal > 0:
            c_lo = np.maximum(c_lo, np.int32(max(1, (x_hal + 1) // 3)))
        valid_c = c_hi >= c_lo
        if not valid_c.any():
            continue
        fn = fn[valid_c]
        fo = fo[valid_c]
        fp = fp[valid_c]
        fs = fs[valid_c]
        rem = rem[valid_c]
        c_lo = c_lo[valid_c]
        c_hi = c_hi[valid_c]
        max_span = min(int((c_hi - c_lo).max()) + 1, 96)
        offs = np.arange(max_span, dtype=np.int32)
        c_mat = c_lo[:, None] + offs[None, :]
        in_rng = c_mat <= c_hi[:, None]
        h_int = np.rint((rem[:, None] - c_mat * m_c) / m_h).astype(np.int32)
        err = np.abs(c_mat * m_c + h_int * m_h - rem[:, None])
        hx = h_int + x_hal
        parity_ok = ((hx - fn[:, None] - fp[:, None]) & 1) == 0
        rdb2 = 2 * c_mat + 2 + fn[:, None] + fp[:, None] - hx
        hc_ok = (h_int >= 0) & (hx >= 0.2 * c_mat) & (hx <= 2.4 * c_mat + 2) & (rdb2 >= 0)
        hit = in_rng & (err <= tol_da) & parity_ok & hc_ok
        ii, jj = np.nonzero(hit)
        if len(ii) == 0:
            continue
        e_hit = err[ii, jj]
        part = np.zeros((len(ii), 16), dtype=np.int16)
        part[:, 0] = c_mat[ii, jj]
        part[:, 1] = h_int[ii, jj]
        part[:, 2] = fn[ii]
        part[:, 3] = fo[ii]
        part[:, 4] = fp[ii]
        part[:, 5] = fs[ii]
        part[:, 6] = nf
        part[:, 7] = ncl
        part[:, 8] = nbr
        part[:, 9] = ni
        parts_out.append(part)
        parts_err.append(e_hit)
    if not parts_out:
        return np.zeros((0, 16), dtype=np.int16)
    out = np.concatenate(parts_out, axis=0) if len(parts_out) > 1 else parts_out[0]
    e_hit = np.concatenate(parts_err, axis=0) if len(parts_err) > 1 else parts_err[0]
    if len(out) > max_raw:
        keep_r = np.argsort(e_hit, kind="mergesort")[:max_raw]
        out, e_hit = out[keep_r], e_hit[keep_r]
    has_model = (
        bool(formula_scorers and any(fu is not None and fm is not None and fw != 0.0 for fu, fm, fw in formula_scorers))
        or (formula_u is not None and formula_mod is not None and formula_w != 0.0)
        or bool(mass_models and any(_has_mass_term(mm) for mm in mass_models))
        or _has_mass_term(mass_model)
        or (obs_iso is not None and float(obs_iso[1]) > 0.0)
    )
    if has_model:
        f_masses = out.astype(np.float64) @ ELEMENT_MASSES
        sc = _score_formula_candidates(
            qm,
            out,
            f_masses,
            formula_u=formula_u,
            formula_mod=formula_mod,
            formula_w=formula_w,
            mass_model=mass_model,
            formula_scorers=formula_scorers,
            mass_models=mass_models,
            obs_iso=obs_iso,
            adduct=adduct,
            device=device,
        )
        ord_s = np.argsort(-sc, kind="stable")[:max_out]
        return out[ord_s]
    ord_e = np.argsort(e_hit, kind="mergesort")[:max_out]
    return out[ord_e]


def _coco_index_ready(cache_dir: Path, *, max_ram_bytes: int = 200 * 1024 * 1024) -> bool:
    req = ("meta.json", "seeds.parquet", "words.npy", "forms.npy", "m2.npy", "mass.npy")
    if not all((cache_dir / f).is_file() for f in req):
        return False
    try:
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("schema") != c3_guided.COCO9216_SCHEMA:
            return False
        ram_bytes = sum((cache_dir / f).stat().st_size for f in ("seeds.parquet", "mass.npy", "forms.npy"))
        return ram_bytes <= max_ram_bytes
    except (OSError, ValueError, TypeError):
        return False


def _writer_move_applicable(edit_name: str, atoms_present: frozenset[str]) -> bool:
    return c3_guided._move_applicable(edit_name, atoms_present)


def _unit_q_m2(q_m2: np.ndarray | None) -> np.ndarray | None:
    if q_m2 is None or len(q_m2) < 2048:
        return None
    raw_q = np.asarray(q_m2[:2048], dtype=np.float32)
    q_norm = float(np.linalg.norm(raw_q))
    if not (math.isfinite(q_norm) and q_norm > 1e-8):
        return None
    return raw_q / q_norm


def _m2_bag_bits(mol: Chem.Mol) -> np.ndarray:
    return _M2_GEN.GetFingerprintAsNumPy(mol).reshape(256, 8)[:, ::-1].reshape(2048).astype(np.float32, copy=False)


def _rank_regioisomers(
    cands: Sequence[str] | set[str],
    q_m2_unit: np.ndarray | None,
    limit: int,
) -> list[str]:
    ordered = sorted(cands)
    if limit <= 0 or len(ordered) <= limit or q_m2_unit is None:
        return ordered[:limit]
    scored: list[tuple[float, str]] = []
    for gs in ordered:
        mol = Chem.MolFromSmiles(gs)
        if mol is None:
            continue
        bits = _m2_bag_bits(mol)
        bnorm = math.sqrt(max(float(bits.sum()), 1.0))
        scored.append((float(np.dot(bits, q_m2_unit) / bnorm), gs))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [gs for _, gs in scored[:limit]]


def _pick_diverse_round1_seeds(
    rec: dict,
    *,
    max_seeds: int = 4,
    max_tan: float = 0.85,
) -> list[str]:
    smis = rec.get("smiles") or ()
    if not smis or max_seeds <= 0:
        return []
    s1 = rec.get("s1") or ()
    cross = rec.get("cross") or ()
    iso = rec.get("iso") or ()
    iso_v = rec.get("iso_valid") or ()
    prior = rec.get("prior") or ()
    n = len(smis)
    ranked: list[tuple[float, str]] = []
    for i in range(n):
        sv = float(s1[i]) if i < len(s1) and math.isfinite(float(s1[i])) else 0.0
        cv = float(cross[i]) if i < len(cross) and math.isfinite(float(cross[i])) else 0.0
        iv = float(iso[i]) if (i < len(iso) and i < len(iso_v) and bool(iso_v[i]) and math.isfinite(float(iso[i]))) else 0.0
        pv = float(prior[i]) if i < len(prior) and math.isfinite(float(prior[i])) else 0.0
        ranked.append((sv + 0.5 * cv + iv + 0.15 * pv, str(smis[i])))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    picked: list[str] = []
    picked_fps: list[np.ndarray] = []
    picked_pops: list[float] = []
    for _, smi in ranked:
        if not smi or smi in picked:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 4:
            continue
        fp = _M2_GEN.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)
        pop = float(fp.sum())
        if pop <= 0.0:
            continue
        too_close = False
        for pfp, ppop in zip(picked_fps, picked_pops, strict=True):
            inter = float(np.dot(fp, pfp))
            denom = pop + ppop - inter
            if denom > 0.0 and (inter / denom) >= max_tan:
                too_close = True
                break
        if too_close:
            continue
        picked.append(smi)
        picked_fps.append(fp)
        picked_pops.append(pop)
        if len(picked) >= max_seeds:
            break
    return picked


def _collect_raw_writer_refinements(
    extra_items: list[tuple[str, str, float, float | None, int]],
    q_m2: np.ndarray | None,
    target_formulas: list[str],
    existing_smis: set[str],
    sw_refs: list[str],
    *,
    max_ref_seeds: int = 12,
    max_ref_cands: int = 48,
    time_budget_s: float = 0.15,
) -> tuple[list[list[tuple[str, str]]], list[tuple[str, str]]]:
    del time_budget_s
    if not extra_items or max_ref_seeds <= 0 or max_ref_cands <= 0:
        return [], []
    tf_set = set(target_formulas)
    uniq: dict[str, tuple[Chem.Mol, float | None, int, str]] = {}
    for smi, _rt, _ps, wlp, wc in extra_items:
        if not smi or len(smi) > 320 or smi in uniq:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < 6 or n_heavy > 128:
            continue
        f_str = ""
        with contextlib.suppress(Exception):
            f_str = rdMolDescriptors.CalcMolFormula(mol)
        if tf_set and f_str not in tf_set:
            continue
        uniq[smi] = (mol, wlp, wc, f_str)
    if not uniq:
        return [], []

    cand_list = list(uniq.items())
    wlps = [v[1] for _, v in cand_list if v[1] is not None and math.isfinite(float(v[1]))]
    wlp_mean = float(np.mean(wlps)) if len(wlps) >= 2 else 0.0
    wlp_std = float(np.std(wlps)) if len(wlps) >= 2 else 0.0
    q_m2_f = _unit_q_m2(q_m2)

    scored_seeds: list[tuple[float, str, Chem.Mol]] = []
    for smi, (mol, wlp, wc, _f_str) in cand_list:
        wlp_norm = (
            float(np.clip((float(wlp) - wlp_mean) / wlp_std, -4.0, 4.0))
            if (wlp is not None and math.isfinite(float(wlp)) and wlp_std > 1e-6)
            else 0.0
        )
        fast_s1 = 0.0
        if q_m2_f is not None:
            bits = _m2_bag_bits(mol)
            bnorm = math.sqrt(max(float(bits.sum()), 1.0))
            fast_s1 = float(np.dot(bits, q_m2_f) / bnorm)
        rank_v = 0.8 * math.log1p(max(wc, 0)) + 0.35 * wlp_norm + 0.35 * fast_s1
        scored_seeds.append((rank_v, smi, mol))
    scored_seeds.sort(key=lambda x: (-x[0], x[1]))
    top_seeds = scored_seeds[:max_ref_seeds]

    seen_raw: set[str] = set(existing_smis)
    raw_move_cap = max_ref_cands * 2
    total_move_raw = 0
    move_groups: list[list[tuple[str, str]]] = []
    for _sc, smi, mol in top_seeds:
        if total_move_raw >= raw_move_cap:
            break
        atoms_present = frozenset(a.GetSymbol() for a in mol.GetAtoms())
        seed_raw: list[tuple[str, str]] = []
        for e in c3_guided.MOVE_EDITS:
            if not _writer_move_applicable(e.name, atoms_present):
                continue
            for gs in _rank_regioisomers(analog_edits.apply_extended_edit(smi, e), q_m2_f, 6):
                if gs in seen_raw:
                    continue
                if tf_set:
                    gm = Chem.MolFromSmiles(gs)
                    if gm is None:
                        continue
                    gf = ""
                    with contextlib.suppress(Exception):
                        gf = rdMolDescriptors.CalcMolFormula(gm)
                    if gf not in tf_set:
                        continue
                seen_raw.add(gs)
                seed_raw.append((gs, f"wref:{e.name}"))
                total_move_raw += 1
                if len(seed_raw) >= 16 or total_move_raw >= raw_move_cap:
                    break
            if len(seed_raw) >= 16 or total_move_raw >= raw_move_cap:
                break
        if seed_raw:
            move_groups.append(seed_raw)

    sw_cands: list[tuple[str, str]] = []
    if total_move_raw < raw_move_cap:
        sw_seeds = [smi for _, smi, _ in top_seeds[:4]]
        refs = list(dict.fromkeys(sw_seeds + list(sw_refs[:8])))
        for gs, tag in c3_site_score.expand_graph_switches(
            sw_seeds, refs, max_per_seed=4, max_out=min(16, max_ref_cands)
        ):
            if gs in seen_raw:
                continue
            if tf_set:
                gm = Chem.MolFromSmiles(gs)
                if gm is None:
                    continue
                gf = ""
                with contextlib.suppress(Exception):
                    gf = rdMolDescriptors.CalcMolFormula(gm)
                if gf not in tf_set:
                    continue
            seen_raw.add(gs)
            sw_cands.append((gs, f"wref:{tag}"))
    return move_groups, sw_cands


def _finalize_writer_refinements(
    move_groups: list[list[tuple[str, str]]],
    sw_cands: list[tuple[str, str]],
    existing_smis: set[str],
    skip_keys: set[str],
    mk_cache: dict[str, str],
    *,
    max_ref_cands: int = 48,
) -> list[tuple[str, str]]:
    seen_smis: set[str] = set(existing_smis)
    seen_keys: set[str] = set(skip_keys)
    out: list[tuple[str, str]] = []
    for seed_raw in move_groups:
        if len(out) >= max_ref_cands:
            break
        emitted_seed = 0
        for gs, route in seed_raw:
            if gs in seen_smis:
                continue
            ck = mk_cache.get(gs) or _canon_metric_key(gs)
            if not ck or ck in seen_keys:
                continue
            seen_smis.add(gs)
            seen_keys.add(ck)
            out.append((gs, route))
            emitted_seed += 1
            if emitted_seed >= 8 or len(out) >= max_ref_cands:
                break
    if len(out) < max_ref_cands and sw_cands:
        sw_limit = min(16, max_ref_cands - len(out))
        sw_added = 0
        for gs, route in sw_cands:
            if gs in seen_smis:
                continue
            ck = mk_cache.get(gs) or _canon_metric_key(gs)
            if not ck or ck in seen_keys:
                continue
            seen_smis.add(gs)
            seen_keys.add(ck)
            out.append((gs, route))
            sw_added += 1
            if sw_added >= sw_limit or len(out) >= max_ref_cands:
                break
    return out


def _refine_writer_candidates(
    extra_items: list[tuple[str, str, float, float | None, int]],
    q_m2: np.ndarray | None,
    target_formulas: list[str],
    existing_smis: set[str],
    skip_keys: set[str],
    sw_refs: list[str],
    *,
    max_ref_seeds: int = 12,
    max_ref_cands: int = 48,
    time_budget_s: float = 0.15,
    workers: int = 1,
    pre_raw: tuple[list[list[tuple[str, str]]], list[tuple[str, str]]] | None = None,
    mk_cache: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    if not extra_items or max_ref_seeds <= 0 or max_ref_cands <= 0:
        return []
    if pre_raw is None:
        move_groups, sw_cands = _collect_raw_writer_refinements(
            extra_items,
            q_m2,
            target_formulas,
            existing_smis,
            sw_refs,
            max_ref_seeds=max_ref_seeds,
            max_ref_cands=max_ref_cands,
            time_budget_s=time_budget_s,
        )
    else:
        move_groups, sw_cands = pre_raw
    if not move_groups and not sw_cands:
        return []
    raw_smis = [gs for grp in move_groups for gs, _ in grp] + [gs for gs, _ in sw_cands]
    eff_cache = _resolve_canon_metric_keys(raw_smis, workers=workers, cache=mk_cache)
    return _finalize_writer_refinements(
        move_groups,
        sw_cands,
        existing_smis,
        skip_keys,
        eff_cache,
        max_ref_cands=max_ref_cands,
    )


def _clear_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _is_cuda_graph_error(exc: BaseException) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    return "cuda" in msg or "graph" in msg or "captur" in msg


LOW_VRAM_RETAIN_MIN_BYTES = 18 * (1024**3)


def _is_t4_sim_env() -> bool:
    return os.environ.get("CASMI_SIMULATE_T4") == "1" or os.environ.get("CASMI_FORCE_STAGE_GPU") == "1"


def _is_low_vram_device(device: torch.device) -> bool:
    if _is_t4_sim_env():
        return True
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        _, total_b = torch.cuda.mem_get_info(device)
    except (RuntimeError, AttributeError):
        return False
    return 0 < int(total_b) <= LOW_VRAM_RETAIN_MIN_BYTES


def _cuda_can_retain_writer_ws(
    device: torch.device,
    *,
    max_retained_bytes: int = 5 * (1024**3),
    min_free_bytes: int = 7 * (1024**3),
) -> bool:
    if _is_t4_sim_env():
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_b, total_b = torch.cuda.mem_get_info(device)
        resv_b = int(torch.cuda.memory_reserved(device))
    except (RuntimeError, AttributeError):
        return False
    return (resv_b <= max_retained_bytes) and (free_b >= min_free_bytes) and (total_b > LOW_VRAM_RETAIN_MIN_BYTES)


def _writer_cands_to_dicts(cands: object) -> list[dict]:
    if not cands:
        return []
    out: list[dict] = []
    for c in cands:
        if isinstance(c, dict):
            out.append(c)
        else:
            src = str(getattr(c, "source", "c3_writer") or "c3_writer")
            out.append(
                {
                    "smiles": str(c.smiles),
                    "key": str(getattr(c, "key", "")),
                    "formula": str(getattr(c, "formula", "")),
                    "route": src,
                    "source": src,
                    "pms3": 0.0,
                    "writer_logp": float(c.logp),
                    "writer_count": int(c.count),
                }
            )
    return out


def _unwrap_writer_extra_fn(
    fn: object,
) -> tuple[object, Callable[[dict, dict], tuple[list, list]], int, int | None, bool] | None:
    if not callable(fn):
        return None
    cur = fn
    cuda_graph_fallback = False
    mod = getattr(cur, "__module__", "")
    name = getattr(cur, "__name__", "")
    if mod == "casmi.pipeline.crossfit.inference" and name == "_safe_extra_fn":
        try:
            cv = inspect.getclosurevars(cur).nonlocals
        except TypeError:
            return None
        inner = cv.get("extra_fn")
        if not callable(inner):
            return None
        cur = inner
        cuda_graph_fallback = True
        mod = getattr(cur, "__module__", "")
        name = getattr(cur, "__name__", "")
    if mod == "casmi.models.writer.decode" and name == "_extra_candidates_fn":
        try:
            cv = inspect.getclosurevars(cur).nonlocals
        except TypeError:
            return None
        provider = cv.get("provider")
        seeds_fn = cv.get("_seeds_from_ctx")
        max_formulas = cv.get("max_formulas", 2)
        max_candidates = cv.get("max_candidates", None)
        if (
            provider is not None
            and callable(getattr(provider, "generate_for_queries", None))
            and callable(seeds_fn)
        ):
            return provider, seeds_fn, int(max_formulas), max_candidates, cuda_graph_fallback
    return None


def _run_provider_generate_for_queries(
    provider: object,
    queries: list[dict],
    *,
    batch_q: int,
    device: torch.device,
    cuda_graph_fallback: bool = False,
) -> list[list[dict]]:
    if not queries:
        return []
    cur_bq = max(1, int(batch_q))
    clear_ws = getattr(provider, "clear_workspaces", None)
    while True:
        try:
            raw_out = provider.generate_for_queries(queries, batch_q=cur_bq)
            break
        except RuntimeError as exc:
            if _is_cuda_oom(exc) and cur_bq > 1:
                if callable(clear_ws):
                    clear_ws()
                gc.collect()
                _clear_cuda_cache(device)
                cur_bq = max(1, cur_bq // 2)
                continue
            if cuda_graph_fallback and getattr(provider, "use_cuda_graph", False) and _is_cuda_graph_error(exc):
                if callable(clear_ws):
                    clear_ws()
                provider.use_cuda_graph = False
                gc.collect()
                _clear_cuda_cache(device)
                continue
            raise
    return [_writer_cands_to_dicts(cands) for cands in raw_out]


def _resolve_extra_batch_runner(
    eff_extra_fn: object | None,
    eff_extra_provider: object | None,
    eff_extra_batch_fn: Callable | None,
    *,
    batch_q: int,
    device: torch.device,
) -> Callable[[list[dict], list[dict]], list[list[dict]]] | None:
    explicit_batch = (
        eff_extra_batch_fn
        if callable(eff_extra_batch_fn)
        else (
            getattr(eff_extra_fn, "generate_batch", None)
            or getattr(eff_extra_fn, "batch_fn", None)
            or getattr(eff_extra_fn, "call_batch", None)
        )
    )
    if callable(explicit_batch):
        b_sig = inspect.signature(explicit_batch).parameters

        def _run_explicit(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
            if "batch_q" in b_sig:
                return [_writer_cands_to_dicts(x) for x in explicit_batch(bag_ctxs, seeds_ctxs, batch_q=batch_q)]
            return [_writer_cands_to_dicts(x) for x in explicit_batch(bag_ctxs, seeds_ctxs)]

        return _run_explicit

    unwrapped = _unwrap_writer_extra_fn(eff_extra_fn)
    if unwrapped is not None:
        provider, seeds_fn, max_formulas, max_candidates, cg_fallback = unwrapped

        def _run_unwrapped(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
            out: list[list[dict]] = [[] for _ in range(len(bag_ctxs))]
            active_pos: list[int] = []
            writer_queries: list[dict] = []
            for idx, (b_ctx, s_ctx) in enumerate(zip(bag_ctxs, seeds_ctxs, strict=True)):
                scans = list(b_ctx.get("scans") or ())
                raw_f = b_ctx.get("top_formula_vecs") or b_ctx.get("top_formulas") or ()
                target_formulas = list(raw_f)[:max_formulas]
                if not scans or not target_formulas:
                    continue
                spec_seeds, db_seeds = seeds_fn(b_ctx, s_ctx)
                excl = set(s_ctx.get("exclude_keys") or ())
                q_fp = b_ctx.get("query_fp_probs")
                if q_fp is None:
                    q_fp = s_ctx.get("query_fp_probs")
                f_lls = b_ctx.get("top_formula_lls")
                q_dict: dict[str, object] = {
                    "scans": scans,
                    "target_formulas": target_formulas,
                    "spectral_analogs": spec_seeds or None,
                    "db_seeds": db_seeds or None,
                    "exclude_keys": excl or None,
                    "max_candidates": max_candidates,
                }
                if q_fp is not None:
                    q_dict["query_fp_probs"] = q_fp
                if f_lls is not None:
                    q_dict["formula_logliks"] = f_lls[: len(target_formulas)]
                if b_ctx.get("writer_preset") is not None:
                    q_dict["preset"] = str(b_ctx["writer_preset"])
                if b_ctx.get("writer_draws_per_slice") is not None:
                    q_dict["draws_per_slice"] = int(b_ctx["writer_draws_per_slice"])
                if b_ctx.get("writer_max_candidates") is not None:
                    q_dict["max_candidates"] = int(b_ctx["writer_max_candidates"])
                active_pos.append(idx)
                writer_queries.append(q_dict)
            if not writer_queries:
                return out
            decoded = _run_provider_generate_for_queries(
                provider,
                writer_queries,
                batch_q=batch_q,
                device=device,
                cuda_graph_fallback=cg_fallback,
            )
            for pos, items in zip(active_pos, decoded, strict=True):
                out[pos] = items
            return out

        return _run_unwrapped

    provider = None
    if eff_extra_fn is not None and callable(getattr(eff_extra_fn, "generate_for_queries", None)):
        provider = eff_extra_fn
    elif eff_extra_provider is not None and callable(getattr(eff_extra_provider, "generate_for_queries", None)):
        provider = eff_extra_provider
    else:
        cand_p = getattr(eff_extra_fn, "provider", None) if eff_extra_fn is not None else None
        if cand_p is not None and callable(getattr(cand_p, "generate_for_queries", None)):
            provider = cand_p
    if provider is None:
        return None

    prep_fn = getattr(eff_extra_fn, "prepare_query", None) or getattr(eff_extra_fn, "build_query", None)
    max_formulas = int(getattr(eff_extra_fn, "max_formulas", 2))
    max_candidates = getattr(eff_extra_fn, "max_candidates", None)

    def _run_provider(bag_ctxs: list[dict], seeds_ctxs: list[dict]) -> list[list[dict]]:
        out: list[list[dict]] = [[] for _ in range(len(bag_ctxs))]
        active_pos: list[int] = []
        writer_queries: list[dict] = []
        for idx, (b_ctx, s_ctx) in enumerate(zip(bag_ctxs, seeds_ctxs, strict=True)):
            if callable(prep_fn):
                q_dict = prep_fn(b_ctx, s_ctx)
                if not q_dict:
                    continue
            else:
                scans = list(b_ctx.get("scans") or ())
                raw_f = b_ctx.get("top_formula_vecs") or b_ctx.get("top_formulas") or ()
                target_formulas = list(raw_f)[:max_formulas]
                if not scans or not target_formulas:
                    continue
                excl = set(s_ctx.get("exclude_keys") or ())
                q_fp = b_ctx.get("query_fp_probs")
                if q_fp is None:
                    q_fp = s_ctx.get("query_fp_probs")
                f_lls = b_ctx.get("top_formula_lls")
                q_dict = {
                    "scans": scans,
                    "target_formulas": target_formulas,
                    "exclude_keys": excl or None,
                    "max_candidates": max_candidates,
                }
                if q_fp is not None:
                    q_dict["query_fp_probs"] = q_fp
                if f_lls is not None:
                    q_dict["formula_logliks"] = f_lls[: len(target_formulas)]
                if b_ctx.get("writer_preset") is not None:
                    q_dict["preset"] = str(b_ctx["writer_preset"])
                if b_ctx.get("writer_draws_per_slice") is not None:
                    q_dict["draws_per_slice"] = int(b_ctx["writer_draws_per_slice"])
                if b_ctx.get("writer_max_candidates") is not None:
                    q_dict["max_candidates"] = int(b_ctx["writer_max_candidates"])
            active_pos.append(idx)
            writer_queries.append(q_dict)
        if not writer_queries:
            return out
        decoded = _run_provider_generate_for_queries(
            provider,
            writer_queries,
            batch_q=batch_q,
            device=device,
            cuda_graph_fallback=bool(getattr(provider, "use_cuda_graph", False)),
        )
        for pos, items in zip(active_pos, decoded, strict=True):
            out[pos] = items
        return out

    return _run_provider


def _slice_u_dict(
    u_dict: dict[str, torch.Tensor],
    idxs: np.ndarray,
    n_valid: int,
) -> dict[str, torch.Tensor]:
    idx_t = torch.as_tensor(idxs, dtype=torch.long)
    out: dict[str, torch.Tensor] = {}
    for k, v in u_dict.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == n_valid:
            out[k] = v[idx_t.to(v.device)] if v.device.type != "cpu" else v[idx_t]
    return out


@contextlib.contextmanager
def _staged_model(model: object | None, device: torch.device, stage_gpu: bool):
    if model is None or not stage_gpu or device.type != "cuda":
        yield model
        return
    to_fn = getattr(model, "to", None)
    if callable(to_fn):
        to_fn(device)
    try:
        yield model
    finally:
        if callable(to_fn):
            to_fn(torch.device("cpu"))
        _clear_cuda_cache(device)


def _select_candidate_formulas(
    qm: float,
    formula_u: torch.Tensor | None,
    formula_mod: object | None,
    formula_w: float,
    group_mass_sorted: np.ndarray | None,
    group_mass_ord: np.ndarray | None,
    group_formula: np.ndarray | None,
    guided_smis: list[str],
    device: torch.device,
    *,
    top_k: int = 6,
    mass_model: object | None = None,
    formula_scorers: list[tuple[torch.Tensor, object, float]] | None = None,
    mass_models: list[object] | None = None,
    bag_iso_scorers: list[tuple[torch.Tensor, object]] | None = None,
    group_size: np.ndarray | None = None,
    q_scans: list[dict] | None = None,
    ppm: float = 15.0,
    allow_decomp: bool = True,
    max_decomp: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    f_map: dict[tuple[int, ...], tuple[np.ndarray, float, float]] = {}
    eff_ppm = max(15.0, float(ppm))
    tol = max(0.015, eff_ppm * 1e-6 * max(abs(qm), 200.0)) if (np.isfinite(qm) and qm > 0.0) else 0.015
    if np.isfinite(qm) and qm > 0.0 and group_mass_sorted is not None and group_formula is not None and len(group_mass_sorted) > 0:
        lo = int(np.searchsorted(group_mass_sorted, qm - tol, "left"))
        hi = int(np.searchsorted(group_mass_sorted, qm + tol, "right"))
        if hi > lo:
            masses_win = group_mass_sorted[lo:hi]
            gids = (
                group_mass_ord[lo:hi]
                if group_mass_ord is not None
                else np.arange(lo, hi, dtype=np.int64)
            )
            if len(gids) > 1024:
                closest = np.argsort(np.abs(masses_win - qm), kind="mergesort")[:1024]
                gids = gids[closest]
                masses_win = masses_win[closest]
            for pos_i, gid in enumerate(gids.tolist()):
                fv = group_formula[gid]
                if int(fv[0]) > 0 and int(fv.sum()) > int(fv[1]):
                    fk = tuple(fv.tolist())
                    gsz = (
                        float(group_size[gid])
                        if (group_size is not None and 0 <= gid < len(group_size))
                        else 0.0
                    )
                    gmass = float(masses_win[pos_i])
                    prev = f_map.get(fk)
                    if prev is None or gsz > prev[2]:
                        f_map[fk] = (np.asarray(fv, dtype=np.int16), gmass, gsz)
    for smi in guided_smis[:12]:
        with contextlib.suppress(Exception):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fv = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))
                if int(fv[0]) > 0:
                    fk = tuple(fv.tolist())
                    if fk not in f_map:
                        fmass = float(fv.astype(np.float64) @ ELEMENT_MASSES)
                        f_map[fk] = (np.asarray(fv, dtype=np.int16), fmass, 0.0)
    best_obs, best_adduct = _best_query_precursor_isotopes(q_scans)
    if allow_decomp and np.isfinite(qm) and 50.0 <= qm <= 2500.0:
        tol_decomp = max(0.015, max(20.0, eff_ppm) * 1e-6 * max(abs(qm), 200.0))
        decomp_f = decompose_mass_chnops(
            qm,
            tol_decomp,
            max_out=max_decomp,
            formula_u=formula_u,
            formula_mod=formula_mod,
            formula_w=formula_w,
            mass_model=mass_model,
            formula_scorers=formula_scorers,
            mass_models=mass_models,
            obs_iso=best_obs,
            adduct=best_adduct,
            device=device,
        )
        for fv in decomp_f:
            fk = tuple(fv.tolist())
            if fk not in f_map:
                fmass = float(fv.astype(np.float64) @ ELEMENT_MASSES)
                f_map[fk] = (np.asarray(fv, dtype=np.int16), fmass, 0.0)
    if not f_map:
        return np.zeros((0, 16), dtype=np.int16), np.zeros(0, dtype=np.float32)
    vals = list(f_map.values())
    f_arr = np.vstack([v[0] for v in vals]).astype(np.int16)
    f_masses = np.array([v[1] for v in vals], dtype=np.float64)
    f_sizes = np.array([v[2] for v in vals], dtype=np.float64) if group_size is not None else None
    has_scorer = (
        bool(formula_scorers and any(fu is not None and fm is not None and fw != 0.0 for fu, fm, fw in formula_scorers))
        or (formula_u is not None and formula_mod is not None and formula_w != 0.0)
        or bool(mass_models and any(_has_mass_term(mm) for mm in mass_models))
        or _has_mass_term(mass_model)
        or bool(bag_iso_scorers)
        or (group_size is not None)
        or (best_obs is not None and float(best_obs[1]) > 0.0)
    )
    if has_scorer:
        ll = _score_formula_candidates(
            qm,
            f_arr,
            f_masses,
            formula_u=formula_u,
            formula_mod=formula_mod,
            formula_w=formula_w,
            mass_model=mass_model,
            formula_scorers=formula_scorers,
            mass_models=mass_models,
            bag_iso_scorers=bag_iso_scorers,
            f_sizes=f_sizes,
            obs_iso=best_obs,
            adduct=best_adduct,
            device=device,
        )
        ord_f = np.argsort(-ll, kind="stable")[:top_k]
        return f_arr[ord_f], ll[ord_f].astype(np.float32)
    if np.isfinite(qm) and qm > 0.0:
        ord_m = np.argsort(np.abs(f_masses - qm), kind="stable")[:top_k]
        return f_arr[ord_m], np.zeros(len(ord_m), dtype=np.float32)
    return f_arr[:top_k], np.zeros(min(len(f_arr), top_k), dtype=np.float32)


class OnlineC3Engine:
    def __init__(
        self,
        assets: object,
        *,
        vocab: dict[str, list[tuple[str, int, int]]] | None = None,
        bank: dict[tuple[str, str], list[tuple[str, int, int]]] | None = None,
        vocab_path: Path | None = None,
        bank_path: Path | None = None,
        pubchem_index: c3_pubchem_guided.PubChemFormulaIndex | None = None,
        use_pubchem: bool = True,
        use_pubchem_2edit: bool = True,
        pubchem_large_group_limit: int = c3_pubchem_guided.DEFAULT_ONLINE_LARGE_GROUP_LIMIT,
        coco_index: c3_guided.Coco9216Index | None = None,
        coco_cache_dir: Path | None = None,
        use_coco: bool = True,
        ppm: float = 15.0,
        gate_c1_max: float = 0.75,
        gate_iso_max: float = 2.0,
        gate_ll_gen_max: float = 0.75,
        gate_iso_metric: str = "ll_gen",
        gate_trigger_min: float = 0.0,
        gate_s2_absent_min: float | None = None,
        max_iso_cands: int = 96,
        batch_size: int = 256,
        workers: int | None = None,
        extra_candidates_fn: Callable[[dict, dict], list] | None = None,
        extra_candidates_model: object | None = None,
        extra_provider: object | None = None,
        extra_batch_fn: Callable[[list[dict], list[dict]], list[list]] | None = None,
        writer_batch_q: int = 16,
        round2_refine: bool = False,
        round2_draws: int = 64,
        round2_max_cands: int = 48,
    ) -> None:
        if gate_iso_metric not in ("ll_gen", "score"):
            raise ValueError(f"gate_iso_metric must be 'll_gen' or 'score', got {gate_iso_metric!r}")
        self.assets = assets
        self.device: torch.device = getattr(assets, "device", torch.device("cpu"))
        self.ppm = max(15.0, float(ppm))
        self.gate_c1_max = float(gate_c1_max)
        self.gate_iso_max = float(gate_iso_max)
        self.gate_ll_gen_max = float(gate_ll_gen_max)
        self.gate_iso_metric = str(gate_iso_metric)
        self.gate_trigger_min = float(gate_trigger_min)
        self.gate_s2_absent_min = None if gate_s2_absent_min is None else float(gate_s2_absent_min)
        self.max_iso_cands = int(max_iso_cands)
        self.batch_size = max(int(batch_size), 1)
        self.workers = shard_workers(4) if workers is None else max(int(workers), 1)
        self.use_pubchem_2edit = bool(use_pubchem_2edit)
        self.pubchem_large_group_limit = int(pubchem_large_group_limit)
        self.extra_candidates_fn = extra_candidates_fn
        self.extra_provider = extra_provider
        self.extra_batch_fn = extra_batch_fn
        self.writer_batch_q = max(int(writer_batch_q), 1)
        self.round2_refine = bool(round2_refine)
        self.round2_draws = max(int(round2_draws), 16)
        self.round2_max_cands = max(int(round2_max_cands), 8)
        self.extra_candidates_model = (
            extra_candidates_model
            if extra_candidates_model is not None
            else (getattr(extra_provider, "model", None) if extra_provider is not None else None)
        )
        self._chunk_pre_wref: dict[str, tuple[list[list[tuple[str, str]]], list[tuple[str, str]]]] | None = None

        if vocab is not None:
            self.vocab = vocab
        elif vocab_path is not None and Path(vocab_path).is_file():
            self.vocab = load_rgroup_vocab_parquet(Path(vocab_path))
        else:
            self.vocab = {}

        if bank is not None:
            self.bank = bank
        elif bank_path is not None and Path(bank_path).is_file():
            self.bank = load_partner_bank_parquet(Path(bank_path))
        else:
            self.bank = {}

        self._pms3_specs = (
            (
                c3_pseudo_ms3.clean_partner_specs(self.bank)
                + c3_pseudo_ms3.composite_partner_specs(self.bank)
                + c3_pseudo_ms3.edit_conjugate_specs()
            )
            if self.bank
            else c3_pseudo_ms3.edit_conjugate_specs()
        )
        self._pc_partner_specs = c3_guided.top_partner_specs(self.bank) if self.bank else []
        self._edit_by_name = {e.name: e for e in analog_edits.ALL_EDITS}

        analog_index = getattr(assets, "analog_index", None)
        self._pms3_index: c3_pseudo_ms3.AnalogPseudoMS3Index | None = (
            c3_pseudo_ms3.AnalogPseudoMS3Index(analog_index)
            if (analog_index is not None and hasattr(analog_index, "by_pol"))
            else None
        )
        self._ref_smiles: dict[str, str] = (
            dict(getattr(analog_index, "ref_smiles", {})) if analog_index is not None else {}
        )

        cat = getattr(assets, "cat", None)
        store_smi = getattr(assets, "store_smi", None)
        self._group_formula: np.ndarray | None = None
        self._group_mass_sorted: np.ndarray | None = None
        self._group_mass_ord: np.ndarray | None = None
        self._group_size: np.ndarray | None = None
        if cat is not None and getattr(cat, "group_formula", None) is not None and getattr(cat, "group_mass", None) is not None:
            self._group_formula = np.asarray(cat.group_formula, dtype=np.int16)
            gm = np.asarray(cat.group_mass, dtype=np.float64)
            if len(gm) <= 1 or bool(np.all(gm[:-1] <= gm[1:])):
                self._group_mass_sorted = gm
                self._group_mass_ord = None
            else:
                ord_m = np.argsort(gm, kind="mergesort")
                self._group_mass_sorted = gm[ord_m]
                self._group_mass_ord = ord_m
            raw_gs = getattr(cat, "group_size", None)
            if raw_gs is not None and len(raw_gs) == len(gm):
                self._group_size = np.asarray(raw_gs, dtype=np.float64)
            else:
                raw_goff = getattr(cat, "group_off", None)
                if raw_goff is not None and len(raw_goff) == len(gm) + 1:
                    self._group_size = np.diff(np.asarray(raw_goff, dtype=np.int64)).astype(np.float64)

        if pubchem_index is not None:
            self.pubchem_index: c3_pubchem_guided.PubChemFormulaIndex | None = pubchem_index
        elif (
            use_pubchem
            and cat is not None
            and store_smi is not None
            and getattr(cat, "fp", None) is not None
            and getattr(cat, "group_formula", None) is not None
            and getattr(cat, "group_off", None) is not None
        ):
            self.pubchem_index = c3_pubchem_guided.PubChemFormulaIndex.from_catalogue(
                cat,
                store_smi=store_smi,
                default_large_group_limit=self.pubchem_large_group_limit,
            )
        else:
            self.pubchem_index = None

        if coco_index is not None:
            self.coco_index: c3_guided.Coco9216Index | None = coco_index
        elif use_coco:
            eff_coco_dir = Path(coco_cache_dir) if coco_cache_dir is not None else c3_guided.DEFAULT_COCO9216_CACHE
            if _coco_index_ready(eff_coco_dir):
                self.coco_index = c3_guided.Coco9216Index(cache_dir=eff_coco_dir, workers=1, force_rebuild=False)
            else:
                self.coco_index = None
        else:
            self.coco_index = None

    def should_run(
        self,
        c1_s1: float,
        cat_top1_iso: float | None,
        *,
        cat_top1_ll_gen: float | None = None,
    ) -> bool:
        return should_run_c3(
            c1_s1,
            cat_top1_iso,
            cat_top1_ll_gen=cat_top1_ll_gen,
            gate_c1_max=self.gate_c1_max,
            gate_iso_max=self.gate_iso_max,
            gate_ll_gen_max=self.gate_ll_gen_max,
            gate_iso_metric=self.gate_iso_metric,
        )

    def _expand_single(
        self,
        mid: str,
        qm: float,
        q_scans: list[dict],
        guided_smis: list[str],
        top_formulas: list[str],
        top_fvecs: list[np.ndarray],
        pms3_cores: list[tuple[str, str, str, float]],
        pc_seeds: list[tuple[str, str, analog_edits.Edit]],
        pc_seeds2: list[tuple[str, str, str, str]],
        pc_scafs: list[str],
        pc_cores: list[tuple[str, str, str, float]],
        spec_seeds: list[tuple[str, str, float, float]],
        rlist: list[dict],
        excl_m: set[str],
        q_m2: np.ndarray | None,
        formula_u_np: np.ndarray | None,
        extra_fn: Callable[[dict, dict], list] | None,
        *,
        query_fp_probs: np.ndarray | None = None,
        top_formula_lls: np.ndarray | None = None,
        coco_seeds: list[tuple[str, str, analog_edits.Edit]] | None = None,
        db_keys: set[str] | None = None,
    ) -> list[tuple[str, str, str, float, float | None, int]]:
        by_smi: dict[str, tuple[str, float, float | None, int]] = {}

        if pms3_cores:
            for gs, _csmi, tag, psim in c3_pseudo_ms3.couple_targeted_cores(
                pms3_cores, self.bank, max_out=128, max_per_core=16, max_partners=3
            ):
                prev = by_smi.get(gs)
                if prev is None or psim > prev[1]:
                    by_smi[gs] = (tag, float(psim), prev[2] if prev is not None else None, prev[3] if prev is not None else 0)

        if self.bank and pc_cores:
            for gs, _csmi, tag, _psim in c3_pseudo_ms3.couple_targeted_cores(
                pc_cores, self.bank, max_out=64, max_per_core=8, max_partners=3
            ):
                if gs not in by_smi:
                    by_smi[gs] = (f"dcouple:{tag}", 0.0, None, 0)

        q_m2_unit = _unit_q_m2(q_m2)
        n_pc = 0
        for smi, _p_ik, edit in pc_seeds:
            if n_pc >= 240:
                break
            for gs in _rank_regioisomers(analog_edits.apply_extended_edit(smi, edit), q_m2_unit, 12):
                if gs not in by_smi:
                    by_smi[gs] = (f"pc1:{edit.name}", 0.0, None, 0)
                    n_pc += 1
                    if n_pc >= 240:
                        break

        n_coco = 0
        for smi, _p_ik, edit in coco_seeds or ():
            if n_coco >= 64:
                break
            for gs in _rank_regioisomers(analog_edits.apply_extended_edit(smi, edit), q_m2_unit, 8):
                if gs not in by_smi:
                    by_smi[gs] = (f"coco:{edit.name}", 0.0, None, 0)
                    n_coco += 1
                    if n_coco >= 64:
                        break

        n_pc2 = 0
        for smi, _p_ik, e1, e2 in pc_seeds2:
            if n_pc2 >= 96 or not smi:
                break
            for gs in analog_edits.apply_named_2edit(smi, e1, e2, max_mid=8, max_out=12):
                if gs not in by_smi:
                    by_smi[gs] = (f"pc2:{e1}+{e2}", 0.0, None, 0)
                    n_pc2 += 1
                    if n_pc2 >= 96:
                        break

        tol = max(0.015, 15e-6 * max(abs(qm), 200.0)) if np.isfinite(qm) else 0.015
        n_spec = 0
        for s_idx, (_rk, smi, ref_nm, sim_j) in enumerate(spec_seeds):
            if not np.isfinite(qm) or n_spec >= 220:
                break
            dm = qm - ref_nm
            for e in analog_edits.ALL_EDITS:
                if abs(e.mass - dm) > tol:
                    continue
                if e.kind == "move" and len(smi) > 320:
                    continue
                for gs in _rank_regioisomers(analog_edits.apply_extended_edit(smi, e), q_m2_unit, 12):
                    if gs not in by_smi:
                        by_smi[gs] = (f"spec:{e.name}", 0.0, None, 0)
                        n_spec += 1
            if s_idx < 6 and sim_j >= 0.30:
                for gs, tag in analog_edits.apply_targeted_2edits(smi, dm, tol, max_mid=8, max_out=24):
                    if gs not in by_smi:
                        by_smi[gs] = (f"spec2:{tag}", 0.0, None, 0)

        iso_spec_seeds = [
            s[1] for s in spec_seeds[:6] if np.isfinite(qm) and abs(s[2] - qm) <= tol
        ]
        move_seeds = list(dict.fromkeys(pc_scafs[:16] + guided_smis[:8] + iso_spec_seeds))
        for gs, _, ename in c3_guided.expand_isomer_moves(
            move_seeds, max_per_seed=16, max_out=128, compute_keys=False, q_m2_unit=q_m2_unit
        ):
            if gs not in by_smi:
                by_smi[gs] = (f"gmove:{ename}", 0.0, None, 0)

        sw_seeds = list(dict.fromkeys(pc_scafs[:4] + guided_smis[:4]))
        sw_refs = list(dict.fromkeys(pc_scafs[:8] + guided_smis[:6]))
        if sw_seeds:
            for gs, tag in c3_site_score.expand_graph_switches(sw_seeds, sw_refs, max_per_seed=6, max_out=32):
                if gs not in by_smi:
                    by_smi[gs] = (f"pcswitch:{tag}", 0.0, None, 0)

        if self.vocab and top_formulas:
            ex_seeds = list(
                dict.fromkeys(
                    pc_scafs[:8]
                    + guided_smis[:6]
                    + [s[0] for s in pc_seeds[:10]]
                    + [s[1] for s in spec_seeds[:6]]
                )
            )
            for gs, _, tag in c3_guided.expand_rgroup_exchange(
                ex_seeds, top_formulas[:6], self.vocab, max_out=64, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0, None, 0)

        if self.bank and top_fvecs:
            cp_seeds = list(
                dict.fromkeys(
                    pc_scafs[:8]
                    + guided_smis[:6]
                    + [s[0] for s in pc_seeds[:10]]
                    + [s[1] for s in spec_seeds[:6]]
                )
            )
            for gs, _, tag in c3_guided.expand_retrosynthetic_couple(
                cp_seeds, top_fvecs[:6], self.bank, max_out=64, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0, None, 0)
            dc_seeds = list(dict.fromkeys([s[0] for s in pc_seeds[:16]] + [s[1] for s in spec_seeds[:6]]))
            for gs, _, tag in c3_guided.expand_direct_couple(
                dc_seeds, top_fvecs[:6], self.bank, max_out=64, max_per_seed=8, compute_keys=False
            ):
                if gs not in by_smi:
                    by_smi[gs] = (tag, 0.0, None, 0)

        if extra_fn is not None:
            bag_ctx = {
                "molecule_id": mid,
                "query_mass": qm,
                "scans": q_scans,
                "top_formulas": top_formulas,
                "top_formula_vecs": top_fvecs,
                "top_formula_lls": top_formula_lls,
                "cat_top_smiles": guided_smis,
                "bit_query": q_m2,
                "query_fp_probs": query_fp_probs,
                "formula_u": formula_u_np,
            }
            seeds_ctx = {
                "spec_seeds": spec_seeds,
                "pms3_cores": pms3_cores,
                "pc_seeds": pc_seeds,
                "pc_seeds2": pc_seeds2,
                "pc_scafs": pc_scafs,
                "pc_cores": pc_cores,
                "analog_neighbors": rlist,
                "exclude_keys": set(db_keys) if db_keys else set(),
                "ref_exclude_keys": set(excl_m) if excl_m else set(),
                "removed_rows": getattr(self, "_active_rem_row_set", None),
            }
            extra_items = _normalize_extra_candidates(extra_fn(bag_ctx, seeds_ctx))
            for gs, route, psim, wlp, wc in extra_items:
                prev = by_smi.get(gs)
                if prev is None:
                    by_smi[gs] = (route, psim, wlp, wc)
                else:
                    merged_wlp = wlp if prev[2] is None else (prev[2] if wlp is None else max(prev[2], wlp))
                    merged_wc = max(prev[3], wc)
                    if psim > prev[1] or (prev[1] <= 0.0 and route == "c3_writer" and prev[0] != "c3_writer"):
                        by_smi[gs] = (route, max(prev[1], psim), merged_wlp, merged_wc)
                    else:
                        by_smi[gs] = (prev[0], prev[1], merged_wlp, merged_wc)
            if extra_items:
                pre_raw_wref = self._chunk_pre_wref.pop(mid, None) if self._chunk_pre_wref is not None else None
                refined = _refine_writer_candidates(
                    extra_items,
                    q_m2,
                    top_formulas,
                    set(by_smi.keys()),
                    db_keys or set(),
                    sw_refs,
                    max_ref_seeds=12,
                    max_ref_cands=48,
                    time_budget_s=0.15,
                    workers=self.workers,
                    pre_raw=pre_raw_wref,
                )
                for gs, route in refined:
                    if gs not in by_smi:
                        by_smi[gs] = (route, 0.0, None, 0)

        by_key: dict[str, tuple[str, str, float, float | None, int]] = {}
        for gs, (route, psim, wlp, wc) in by_smi.items():
            ck = _fast_ik14(gs)
            if not ck:
                continue
            prev = by_key.get(ck)
            if prev is None:
                by_key[ck] = (gs, route, psim, wlp, wc)
            else:
                merged_wlp = wlp if prev[3] is None else (prev[3] if wlp is None else max(prev[3], wlp))
                merged_wc = max(prev[4], wc)
                if psim > prev[2] or (prev[2] <= 0.0 and wc > prev[4]):
                    by_key[ck] = (gs, route, max(prev[2], psim), merged_wlp, merged_wc)
                else:
                    by_key[ck] = (prev[0], prev[1], prev[2], merged_wlp, merged_wc)
        return [(ck, v[0], v[1], v[2], v[3], v[4]) for ck, v in by_key.items()]

    def _score_analog_chunk(
        self,
        chunk_mids: list[str],
        gen_raw_by_mid: dict[str, list[tuple[str, str, str, float, float | None, int]]],
        analog_neighbors_by_mid: dict[str, list[dict]],
        q_mass_by_mid: dict[str, float],
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {m: np.zeros(len(gen_raw_by_mid[m]), dtype=np.float32) for m in chunk_mids}
        uniq_set: dict[str, int] = {}
        for m in chunk_mids:
            nbs = analog_neighbors_by_mid.get(m)
            if not nbs or not gen_raw_by_mid[m]:
                continue
            for cand in gen_raw_by_mid[m]:
                smi = cand[1]
                if smi and smi not in uniq_set:
                    uniq_set[smi] = len(uniq_set)
            for nb in nbs:
                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(str(nb.get("ref_key") or ""), ""))
                if rs and rs not in uniq_set:
                    uniq_set[rs] = len(uniq_set)
        if not uniq_set:
            return out
        uniq_smis = list(uniq_set.keys())
        fp_workers = 1 if len(uniq_smis) < 512 else self.workers
        packed, forms, _ = analog_score.compute_multi_fp(uniq_smis, workers=fp_workers)
        miss_ref_smis: list[str] = []
        for m in chunk_mids:
            if not gen_raw_by_mid[m]:
                continue
            for nb in analog_neighbors_by_mid.get(m, ()):
                if nb.get("ref_metric_key"):
                    continue
                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(str(nb.get("ref_key") or ""), ""))
                if rs and rs in uniq_set:
                    miss_ref_smis.append(rs)
        ref_mk_cache = (
            _resolve_canon_metric_keys(miss_ref_smis, workers=self.workers)
            if miss_ref_smis
            else _CANON_MK_CACHE
        )
        for m in chunk_mids:
            g_list = gen_raw_by_mid[m]
            nbs_all = analog_neighbors_by_mid.get(m, [])
            if not g_list or not nbs_all:
                continue
            nbs = []
            r_idxs: list[int] = []
            r_smis: list[str] = []
            for nb in nbs_all:
                rs = str(nb.get("ref_smiles") or self._ref_smiles.get(str(nb.get("ref_key") or ""), ""))
                idx = uniq_set.get(rs)
                if idx is not None:
                    nbs.append(nb)
                    r_idxs.append(idx)
                    r_smis.append(rs)
            if not nbs:
                continue
            c_idxs = np.array([uniq_set[x[1]] for x in g_list], dtype=np.int64)
            r_arr = np.asarray(r_idxs, dtype=np.int64)
            t_m2, t_multi = analog_score.multi_fp_tanimoto(packed[c_idxs], packed[r_arr], device=self.device)
            qm_v = float(q_mass_by_mid.get(m, float("nan")))
            exp_dm = (
                np.array([float(nb.get("delta_mass", qm_v - float(nb.get("ref_nm", qm_v)))) for nb in nbs], dtype=np.float64)
                if np.isfinite(qm_v)
                else None
            )
            f_cons = analog_score.formula_consistency_matrix(forms[c_idxs], forms[r_arr], expected_delta_mass=exp_dm)
            an_res = analog_score.neighbor_propagation_scores(
                t_m2,
                t_multi,
                f_cons,
                [x[0] for x in g_list],
                [
                    str(nb.get("ref_metric_key") or "")
                    or (ref_mk_cache.get(rs) or _canon_metric_key(rs))
                    or str(nb.get("ref_key") or "")
                    for nb, rs in zip(nbs, r_smis, strict=True)
                ],
                np.array([float(nb["sim_joint"]) for nb in nbs], dtype=np.float32),
                np.array([float(nb["sim_unshifted"]) for nb in nbs], dtype=np.float32),
                np.array([float(nb["sim_shifted"]) for nb in nbs], dtype=np.float32),
                np.array([int(nb["n_unshifted"]) for nb in nbs], dtype=np.int32),
                np.array([int(nb["n_shifted"]) for nb in nbs], dtype=np.int32),
                np.array([bool(nb["is_plausible_edit"]) for nb in nbs], dtype=np.bool_),
                np.array([int(nb["n_spec_hits"]) for nb in nbs], dtype=np.int32),
                withhold_own=True,
                is_neural=np.array([bool(nb.get("is_neural", False)) for nb in nbs], dtype=np.bool_),
            )
            out[m] = an_res["joint_chem"].astype(np.float32)
        return out

    @torch.no_grad()
    def generate_and_score(
        self,
        mol_ids: list[str],
        q_scans_by_mid: dict[str, list[dict]],
        q_mass_by_mid: dict[str, float],
        *,
        c1_s1_by_mid: dict[str, float] | None = None,
        cat_top1_iso_by_mid: dict[str, float | None] | None = None,
        cat_top1_ll_gen_by_mid: dict[str, float | None] | None = None,
        trigger_prob_by_mid: dict[str, float] | None = None,
        s2_absent_logit_by_mid: dict[str, float] | None = None,
        cat_top_smis_by_mid: dict[str, list[str]] | None = None,
        cat_keys_by_mid: dict[str, set[str]] | None = None,
        analog_neighbors_by_mid: dict[str, list[dict]] | None = None,
        bag_spectra: object | None = None,
        bag_scans_by_mid: dict[str, np.ndarray] | None = None,
        removed_rows: np.ndarray | None = None,
        removed_keys: set[str] | None = None,
        per_mol_removed_keys: dict[str, set[str]] | None = None,
        strict: bool = False,
        extra_candidates_fn: Callable[[dict, dict], list] | None = None,
        iso_tta_ppm: tuple[float, ...] = (0.0,),
        iso_tta_ce: tuple[float, ...] = (0.0,),
        iso_pair_budget: int = 400_000,
        stage_gpu: bool = False,
        cat_smi_to_key: dict[str, str] | None = None,
    ) -> tuple[dict[str, list[dict]], dict]:
        t0 = time.perf_counter()
        c1_map = c1_s1_by_mid or {}
        iso_map_in = cat_top1_iso_by_mid or {}
        ll_gen_map_in = cat_top1_ll_gen_by_mid or {}
        trig_map_in = trigger_prob_by_mid or {}
        s2_abs_map_in = s2_absent_logit_by_mid or {}
        top_smis_map = cat_top_smis_by_mid or {}
        cat_keys_map = cat_keys_by_mid or {}
        an_map = analog_neighbors_by_mid or {}
        eff_extra_fn = extra_candidates_fn if extra_candidates_fn is not None else self.extra_candidates_fn
        use_self_extra = extra_candidates_fn is None
        eff_extra_provider = self.extra_provider if use_self_extra else None
        eff_extra_batch_fn = self.extra_batch_fn if use_self_extra else None

        gated_mids: list[str] = []
        overflow_mids: list[tuple[float, float, str]] = []
        n_skipped_c1 = 0
        n_skipped_iso = 0
        for mid in mol_ids:
            c1_v = float(c1_map.get(mid, 0.0))
            iso_v = iso_map_in.get(mid)
            lg_v = ll_gen_map_in.get(mid)
            if math.isfinite(c1_v) and c1_v >= self.gate_c1_max:
                n_skipped_c1 += 1
                continue
            tp_v = trig_map_in.get(mid)
            s2_ab_v = s2_abs_map_in.get(mid)
            has_s2_ab = s2_ab_v is not None and math.isfinite(float(s2_ab_v))
            if self.gate_trigger_min > 0.0 and tp_v is not None and math.isfinite(float(tp_v)):
                if float(tp_v) < self.gate_trigger_min:
                    n_skipped_iso += 1
                    continue
                if self.gate_s2_absent_min is not None and has_s2_ab and float(s2_ab_v) < self.gate_s2_absent_min:
                    n_skipped_iso += 1
                    continue
                gated_mids.append(mid)
                continue
            if self.gate_s2_absent_min is not None and has_s2_ab:
                if float(s2_ab_v) < self.gate_s2_absent_min:
                    n_skipped_iso += 1
                    continue
                gated_mids.append(mid)
                continue
            if not should_run_c3(
                0.0,
                iso_v,
                cat_top1_ll_gen=lg_v,
                gate_c1_max=1.0,
                gate_iso_max=self.gate_iso_max,
                gate_ll_gen_max=self.gate_ll_gen_max,
                gate_iso_metric=self.gate_iso_metric,
            ):
                n_skipped_iso += 1
                if self.gate_iso_metric == "ll_gen" and lg_v is not None and math.isfinite(float(lg_v)):
                    overflow_mids.append((float(lg_v), c1_v if math.isfinite(c1_v) else 0.0, mid))
                continue
            gated_mids.append(mid)
        if len(gated_mids) > 1:
            if trig_map_in:
                gated_mids.sort(
                    key=lambda m_id: (
                        -float(trig_map_in.get(m_id, 0.0)),
                        float(c1_map.get(m_id, 0.0)),
                        m_id,
                    )
                )
            elif s2_abs_map_in:
                def _s2_prio_key(m_id: str) -> tuple[float, float, str]:
                    ab_v = s2_abs_map_in.get(m_id)
                    p0 = -float(ab_v) if (ab_v is not None and math.isfinite(float(ab_v))) else 1e9
                    c1v = float(c1_map.get(m_id, 0.0))
                    return (p0, c1v if math.isfinite(c1v) else 0.0, m_id)

                gated_mids.sort(key=_s2_prio_key)
            else:
                def _prio_key(m_id: str) -> tuple[float, float, str]:
                    lg = ll_gen_map_in.get(m_id)
                    iso = iso_map_in.get(m_id)
                    p0 = float(lg) if (lg is not None and math.isfinite(float(lg))) else (
                        float(iso) if (iso is not None and math.isfinite(float(iso))) else -1e9
                    )
                    c1v = float(c1_map.get(m_id, 0.0))
                    return (p0, c1v if math.isfinite(c1v) else 0.0, m_id)
                gated_mids.sort(key=_prio_key)
        if overflow_mids and self.gate_ll_gen_max >= 1e8:
            overflow_mids.sort()
            gated_mids.extend(m_id for _, _, m_id in overflow_mids)

        stats: dict[str, object] = {
            "schema": ONLINE_C3_SCHEMA,
            "n_total": len(mol_ids),
            "n_gated": len(gated_mids),
            "n_skipped_c1": n_skipped_c1,
            "n_skipped_iso": n_skipped_iso,
            "n_generated_total": 0,
            "n_scored_total": 0,
            "n_round2_generated": 0,
            "n_round2_scored": 0,
            "failed_chunks": 0,
            "chunk_errors": [],
            "skipped_deadline": False,
            "has_pubchem": self.pubchem_index is not None,
            "has_coco": self.coco_index is not None,
            "has_vocab": bool(self.vocab),
            "has_partner_bank": bool(self.bank),
            "has_pms3": self._pms3_index is not None,
            "pubchem_fadvise_calls": 0,
            "elapsed_s": 0.0,
        }
        if not gated_mids or self.max_iso_cands <= 0:
            stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return {}, stats
        if not strict and deadline_exceeded(margin_s=300.0):
            stats["skipped_deadline"] = True
            stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return {}, stats

        eff_bag_fn = getattr(self.assets, "effective_bag_models", None)
        bag_models = (
            list(eff_bag_fn())
            if callable(eff_bag_fn)
            else ([getattr(self.assets, "bag_model", None)] if getattr(self.assets, "bag_model", None) is not None else [])
        )
        eff_iso_fn = getattr(self.assets, "effective_iso_models", None)
        iso_models = (
            list(eff_iso_fn())
            if callable(eff_iso_fn)
            else ([getattr(self.assets, "isophys_model", None)] if getattr(self.assets, "isophys_model", None) is not None else [])
        )
        bag_model = bag_models[0] if bag_models else None
        isophys_model = iso_models[0] if iso_models else None
        use_bag = bool(bag_models) and bag_spectra is not None and bag_scans_by_mid is not None
        bag_serve = importlib.import_module("casmi.models.inverse.bag.serve") if use_bag else None
        bag_smi_score = importlib.import_module("casmi.models.inverse.bag.smiles_score") if use_bag else None
        iso_score = importlib.import_module("casmi.models.isophys.score") if iso_models else None
        has_mask = (
            (removed_rows is not None and len(removed_rows) > 0)
            or bool(removed_keys)
            or bool(per_mol_removed_keys)
        )

        out_by_mid: dict[str, list[dict]] = {}
        n_gen_total = 0
        n_scored_total = 0
        n_r2_gen_total = 0
        n_r2_scored_total = 0
        fadvise_start = self.pubchem_index._fadvise_count if self.pubchem_index is not None else 0
        extra_clear_ws = getattr(eff_extra_fn, "clear_workspaces", None) if eff_extra_fn is not None else None
        if extra_clear_ws is None and eff_extra_provider is not None:
            extra_clear_ws = getattr(eff_extra_provider, "clear_workspaces", None)
        extra_batch_runner = _resolve_extra_batch_runner(
            eff_extra_fn,
            eff_extra_provider,
            eff_extra_batch_fn,
            batch_q=self.writer_batch_q,
            device=self.device,
        )
        extra_stage_model = (
            self.extra_candidates_model
            if (
                (eff_extra_fn is not None or eff_extra_provider is not None or eff_extra_batch_fn is not None)
                and use_self_extra
            )
            else None
        )
        bag_ens_fn = getattr(bag_smi_score, "score_smiles_candidates_ensemble", None) if bag_smi_score is not None else None
        bag_ens_has_u_pre = bool(
            callable(bag_ens_fn) and "u_precomputed" in inspect.signature(bag_ens_fn).parameters
        )
        prior_batch_fn = getattr(c3_prior, "score_chemical_priors_batch", None)
        writer_retained_on_gpu = False
        allow_retain_writer_ws = True

        def _release_retained_writer(clear_always: bool = False) -> None:
            nonlocal writer_retained_on_gpu
            if not writer_retained_on_gpu and not clear_always:
                return
            if callable(extra_clear_ws):
                extra_clear_ws()
            if extra_stage_model is not None and self.device.type == "cuda":
                to_fn = getattr(extra_stage_model, "to", None)
                if callable(to_fn):
                    to_fn(torch.device("cpu"))
            _clear_cuda_cache(self.device)
            writer_retained_on_gpu = False
        iso_fn = (
            (
                iso_score.score_raw_bags_candidates
                if len(iso_models) == 1
                else iso_score.score_raw_bags_candidates_ensemble
            )
            if (iso_models and iso_score is not None)
            else None
        )
        iso_sig_p = inspect.signature(iso_fn).parameters if iso_fn is not None else {}
        iso_resolver = (
            iso_score.SmilesRecordResolver(heavy_3cut=True, workers=self.workers, use_cache=False)
            if (iso_fn is not None and "resolver" in iso_sig_p and hasattr(iso_score, "SmilesRecordResolver"))
            else None
        )
        has_key_mask = bool(removed_keys) or bool(per_mol_removed_keys)
        row_only_mask = bool(removed_rows is not None and len(removed_rows) > 0 and not has_key_mask)
        rem_row_set: frozenset[int] | None = (
            frozenset(int(r) for r in np.asarray(removed_rows, dtype=np.int64).tolist())
            if (removed_rows is not None and len(removed_rows) > 0)
            else None
        )
        self._active_rem_row_set = rem_row_set
        iso_an = None
        if iso_fn is not None and "analog_index" in iso_sig_p and not row_only_mask:
            iso_an = getattr(self.assets, "isophys_analog_index", None)
            if iso_an is None:
                cand_an = getattr(self.assets, "analog_index", None)
                if cand_an is not None and hasattr(cand_an, "to_gpu_tables"):
                    iso_an = cand_an
        any_iso_analog = bool(
            iso_an is not None
            and any(bool(getattr(getattr(m, "cfg", None), "bilat_analog", False)) for m in iso_models)
        )
        shared_an_gpu_tbls = (
            iso_an.to_gpu_tables(self.device)
            if (
                not stage_gpu
                and any_iso_analog
                and "analog_gpu_tables" in iso_sig_p
                and (not has_mask or "excl_ik14_hashes" in iso_sig_p)
            )
            else None
        )

        def _select_top_for_chunk(
            c_mids: list[str],
            g_raw: dict[str, list[tuple[str, str, str, float, float | None, int]]],
            ga_map: dict[str, np.ndarray],
            s1_map: dict[str, np.ndarray],
            sel_out: dict[str, dict],
        ) -> tuple[list[str], int]:
            added = 0
            min_grp = max(4, min(28, self.max_iso_cands // 2))
            pre_entries: list[tuple[str, list, list[int], np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[float | None], np.ndarray, set[str]]] = []
            all_keep_smis: list[str] = []
            for m in c_mids:
                g_list = g_raw[m]
                if not g_list:
                    continue
                ga_full = ga_map[m].astype(np.float64)
                gp_full = np.array([x[3] for x in g_list], dtype=np.float64)
                s1_full = s1_map[m]
                db_keys = cat_keys_map.get(m, set())
                keep_idx = [
                    j
                    for j, x in enumerate(g_list)
                    if x[0]
                    and x[0] not in db_keys
                    and (not use_bag or (math.isfinite(float(s1_full[j])) and float(s1_full[j]) > -1e6))
                ]
                if not keep_idx:
                    continue
                keep_arr = np.asarray(keep_idx, dtype=np.int64)
                ga = ga_full[keep_arr]
                gp = gp_full[keep_arr]
                s1_arr = s1_full[keep_arr]
                routes = [g_list[j][2] for j in keep_idx]
                keep_smis = [g_list[j][1] for j in keep_idx]
                wlp_keep = [g_list[j][4] for j in keep_idx]
                wc_keep = np.array([g_list[j][5] for j in keep_idx], dtype=np.float64)
                all_keep_smis.extend(keep_smis)
                pre_entries.append((m, g_list, keep_idx, ga, gp, s1_arr, routes, keep_smis, wlp_keep, wc_keep, db_keys))

            if callable(prior_batch_fn) and all_keep_smis:
                prior_batch_fn(all_keep_smis, workers=self.workers)

            ranked_entries: list[tuple[str, list, list[int], np.ndarray, np.ndarray, np.ndarray, list[str], list[float | None], np.ndarray, np.ndarray, set[str], np.ndarray]] = []
            all_sel_smis: list[str] = []
            for m, g_list, keep_idx, ga, gp, s1_arr, routes, keep_smis, wlp_keep, wc_keep, db_keys in pre_entries:
                q_np_est = c3_prior.estimate_query_np(list(top_smis_map.get(m, ()))[:8])
                pr_all, _, hyg_all = c3_prior.score_chemical_prior(keep_smis, query_np_est=q_np_est)
                hyg_arr = hyg_all.astype(np.float64)

                wlp_vals = [float(v) for v in wlp_keep if v is not None and math.isfinite(float(v))]
                wlp_mean = float(np.mean(wlp_vals)) if len(wlp_vals) >= 2 else 0.0
                wlp_std = float(np.std(wlp_vals)) if len(wlp_vals) >= 2 else 0.0
                wlp_norm = np.array(
                    [
                        float(np.clip((float(v) - wlp_mean) / wlp_std, -4.0, 4.0))
                        if (v is not None and math.isfinite(float(v)) and wlp_std > 1e-6)
                        else 0.0
                        for v in wlp_keep
                    ],
                    dtype=np.float64,
                )

                s1_w_ok = (
                    np.isfinite(s1_arr)
                    & (s1_arr > -1e6)
                    & (np.array([r == "c3_writer" or r.startswith("wref:") for r in routes], dtype=bool))
                )
                if int(s1_w_ok.sum()) >= 2:
                    s1_wm = float(np.mean(s1_arr[s1_w_ok]))
                    s1_wsd = float(np.std(s1_arr[s1_w_ok]))
                    s1_wz = (
                        np.clip((s1_arr - s1_wm) / s1_wsd, -4.0, 4.0)
                        if s1_wsd > 1e-6
                        else np.zeros_like(s1_arr)
                    )
                else:
                    s1_wz = 0.10 * s1_arr
                pre_sc = s1_arr + 8.0 * ga + 12.0 * gp + hyg_arr
                pms_rank = 30.0 * gp + 0.25 * s1_arr + hyg_arr
                writer_rank = 1.0 * np.log1p(wc_keep) + 0.50 * wlp_norm + 0.75 * s1_wz + 2.5 * ga + hyg_arr
                ord_local = c3_site_score.select_stratified_topk(
                    pre_sc,
                    routes,
                    max_gen=max(self.max_iso_cands, int(self.max_iso_cands * 1.5)),
                    quota_gen=self.max_iso_cands,
                    min_per_group=min_grp,
                    group_scores={"pms3": pms_rank, "c3_writer": writer_rank},
                    sort_by_score=False,
                )
                for loc_j in ord_local.tolist():
                    all_sel_smis.append(g_list[keep_idx[loc_j]][1])
                ranked_entries.append(
                    (m, g_list, keep_idx, ga, gp, s1_arr, routes, wlp_keep, wc_keep, pr_all, db_keys, ord_local)
                )

            sel_mk_cache = _resolve_canon_metric_keys(all_sel_smis, workers=self.workers)

            for m, g_list, keep_idx, ga, gp, s1_arr, routes, wlp_keep, wc_keep, pr_all, db_keys, ord_local in ranked_entries:
                seen_ck: set[str] = set()
                k_sel: list[str] = []
                s_sel: list[str] = []
                a_sel: list[float] = []
                p_sel: list[float] = []
                pr_sel: list[float] = []
                r_sel: list[str] = []
                s1_sel: list[float] = []
                wlp_sel: list[float | None] = []
                wc_sel: list[int] = []
                for loc_j in ord_local.tolist():
                    orig_j = keep_idx[loc_j]
                    smi_j = g_list[orig_j][1]
                    ck = sel_mk_cache.get(smi_j) or _canon_metric_key(smi_j) or g_list[orig_j][0]
                    if not ck or ck in db_keys or ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    k_sel.append(ck)
                    s_sel.append(smi_j)
                    a_sel.append(float(ga[loc_j]))
                    p_sel.append(float(gp[loc_j]))
                    pr_sel.append(float(pr_all[loc_j]))
                    r_sel.append(routes[loc_j])
                    s1_sel.append(float(s1_arr[loc_j]))
                    wlp_sel.append(wlp_keep[loc_j])
                    wc_sel.append(int(wc_keep[loc_j]))
                    if len(s_sel) >= self.max_iso_cands:
                        break
                if not s_sel:
                    continue
                sel_out[m] = {
                    "keys": k_sel,
                    "smiles": s_sel,
                    "an": a_sel,
                    "pms3": p_sel,
                    "prior": pr_sel,
                    "routes": r_sel,
                    "s1": s1_sel,
                    "writer_logp": wlp_sel,
                    "writer_count": wc_sel,
                    "cross": [0.0] * len(s_sel),
                    "iso": [0.0] * len(s_sel),
                    "iso_valid": [False] * len(s_sel),
                    "ll_gen": [None] * len(s_sel),
                    "ll_obs": [None] * len(s_sel),
                    "ll_miss": [None] * len(s_sel),
                    "r_bilat": [None] * len(s_sel),
                    "r_slate": [None] * len(s_sel),
                    "explained": [None] * len(s_sel),
                }
                added += len(s_sel)
            return [m for m in c_mids if m in sel_out], added

        eff_batch_size = min(self.batch_size, 128) if _is_low_vram_device(self.device) else self.batch_size
        try:
            for start in range(0, len(gated_mids), eff_batch_size):
                if not strict and deadline_exceeded(margin_s=300.0):
                    stats["skipped_deadline"] = True
                    break
                chunk_mids = gated_mids[start : start + eff_batch_size]
                n_ch = len(chunk_mids)
                has_more_chunks = (start + eff_batch_size) < len(gated_mids)
                try:

                    u_chunk: dict[str, torch.Tensor] | None = None
                    u_chunk_ens: list[dict[str, torch.Tensor]] | None = None
                    bq_np: np.ndarray | None = None
                    bq_full_np: np.ndarray | None = None
                    fp_probs_np: np.ndarray | None = None
                    bit_scale_val = 1.0
                    formula_u_np_all: np.ndarray | None = None
                    scans_arr: np.ndarray | None = None
                    valid_bag_idx: dict[str, int] = {}
                    top_f_by_mid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    sel_by_mid: dict[str, dict] = {}
                    sc_mids: list[str] = []

                    if use_bag and bag_serve is not None and bag_smi_score is not None:
                        scans_rows = [bag_scans_by_mid[m] for m in chunk_mids if m in bag_scans_by_mid]
                        bag_mids = [m for m in chunk_mids if m in bag_scans_by_mid]
                        if len(bag_models) == 1:
                            for _attempt in range(2):
                                try:
                                    with _staged_model(bag_model, self.device, stage_gpu):
                                        formula_u_all: torch.Tensor | None = None
                                        formula_mod = None
                                        formula_w = 0.0
                                        if bag_mids:
                                            scans_arr = np.stack(scans_rows, axis=0).astype(np.int32, copy=False)
                                            bag_mass_arr = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_mids], dtype=np.float64)
                                            dummy_mem = bag_smi_score.InMemoryMolecules.from_smiles(["CCO"], workers=1, need_graphs=False)
                                            eng = bag_serve.ServeEngine(
                                                bag_model,
                                                dummy_mem,
                                                bag_spectra,
                                                self.device,
                                                eval_units=min(64, max(len(bag_mids), 1)),
                                                eval_rows=min(64, max(len(bag_mids), 4)),
                                            )
                                            try:
                                                u_chunk = eng.encode_units(scans_arr, bag_mass_arr)
                                            finally:
                                                eng.pool.shutdown(wait=True)
                                            bq_t = u_chunk.get("bit_query", u_chunk.get("bits"))
                                            if bq_t is not None:
                                                bq_full_np = bq_t.float().cpu().numpy().astype(np.float32, copy=False)
                                                if bq_t.shape[-1] >= 2048:
                                                    bq_np = bq_full_np[:, :2048]
                                            fp_logits_t = u_chunk.get("bits", bq_t)
                                            if fp_logits_t is not None:
                                                fp_probs_np = torch.sigmoid(fp_logits_t.float()).cpu().numpy().astype(np.float32, copy=False)
                                            bs_fn = getattr(bag_model, "bit_scale", None)
                                            if bq_t is not None and hasattr(bag_model, "log_bit_scale") and callable(bs_fn):
                                                bit_scale_val = float(bs_fn().float().item())
                                            if getattr(getattr(bag_model, "cfg", None), "formula", False):
                                                formula_u_all = u_chunk.get("formula")
                                                if formula_u_all is not None:
                                                    formula_u_np_all = formula_u_all.float().cpu().numpy()
                                                formula_mod = getattr(bag_model, "formula", None)
                                                formula_w = float(bag_model.formula_w().float().item())
                                            valid_bag_idx = {m: j for j, m in enumerate(bag_mids)}
                                        eff_mass_model = (
                                            bag_model
                                            if (
                                                getattr(getattr(bag_model, "cfg", None), "formula", False)
                                                and hasattr(bag_model, "mass_weight")
                                            )
                                            else None
                                        )
                                        obs_iso_all = u_chunk.get("obs_iso") if u_chunk is not None else None
                                        has_bag_iso = bool(
                                            obs_iso_all is not None and hasattr(bag_model, "iso_loglik")
                                        )
                                        for m in chunk_mids:
                                            qm = float(q_mass_by_mid.get(m, float("nan")))
                                            guided_smis = list(top_smis_map.get(m, ()))[:16]
                                            bi = valid_bag_idx.get(m)
                                            f_u = formula_u_all[bi] if (formula_u_all is not None and bi is not None) else None
                                            m_bag_iso = (
                                                [(obs_iso_all[bi], bag_model)]
                                                if (has_bag_iso and obs_iso_all is not None and bi is not None)
                                                else None
                                            )
                                            top_f_by_mid[m] = _select_candidate_formulas(
                                                qm,
                                                f_u,
                                                formula_mod,
                                                formula_w,
                                                self._group_mass_sorted,
                                                self._group_mass_ord,
                                                self._group_formula,
                                                guided_smis,
                                                self.device,
                                                top_k=6,
                                                mass_model=eff_mass_model,
                                                bag_iso_scorers=m_bag_iso,
                                                group_size=self._group_size,
                                                q_scans=q_scans_by_mid.get(m, []),
                                                ppm=self.ppm,
                                            )
                                        if u_chunk is not None and stage_gpu:
                                            u_chunk = {
                                                k: (v.cpu() if torch.is_tensor(v) else v) for k, v in u_chunk.items()
                                            }
                                        formula_u_all = None
                                    _clear_cuda_cache(self.device)
                                    break
                                except RuntimeError as exc:
                                    if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                        allow_retain_writer_ws = False
                                        _release_retained_writer()
                                        continue
                                    raise
                        else:
                            for _attempt in range(2):
                                try:
                                    bq_full_list: list[np.ndarray] = []
                                    bq_m2_list: list[np.ndarray] = []
                                    fp_bits_list: list[np.ndarray] = []
                                    fp_fallback_list: list[np.ndarray] = []
                                    bit_scales: list[float] = []
                                    formula_heads: list[tuple[torch.Tensor, object, float]] = []
                                    mass_head_models: list[object] = []
                                    bag_iso_heads: list[tuple[torch.Tensor, object]] = []
                                    ens_u_acc: list[dict[str, torch.Tensor]] = []
                                    if bag_mids:
                                        scans_arr = np.stack(scans_rows, axis=0).astype(np.int32, copy=False)
                                        bag_mass_arr = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_mids], dtype=np.float64)
                                        dummy_mem = bag_smi_score.InMemoryMolecules.from_smiles(["CCO"], workers=1, need_graphs=False)
                                        valid_bag_idx = {m: j for j, m in enumerate(bag_mids)}
                                        for bm in bag_models:
                                            with _staged_model(bm, self.device, stage_gpu):
                                                eng = bag_serve.ServeEngine(
                                                    bm,
                                                    dummy_mem,
                                                    bag_spectra,
                                                    self.device,
                                                    eval_units=min(64, max(len(bag_mids), 1)),
                                                    eval_rows=min(64, max(len(bag_mids), 4)),
                                                )
                                                try:
                                                    u_m = eng.encode_units(scans_arr, bag_mass_arr)
                                                finally:
                                                    eng.pool.shutdown(wait=True)
                                                bq_t = u_m.get("bit_query", u_m.get("bits"))
                                                if bq_t is not None:
                                                    bq_m = bq_t.float().cpu().numpy().astype(np.float32, copy=False)
                                                    bq_full_list.append(bq_m)
                                                    if bq_m.shape[-1] >= 2048:
                                                        bq_m2_list.append(bq_m[:, :2048])
                                                    bs_fn = getattr(bm, "bit_scale", None)
                                                    if hasattr(bm, "log_bit_scale") and callable(bs_fn):
                                                        bit_scales.append(float(bs_fn().float().item()))
                                                bits_t = u_m.get("bits")
                                                if bits_t is not None:
                                                    fp_bits_list.append(
                                                        bits_t.float().cpu().numpy().astype(np.float32, copy=False)
                                                    )
                                                elif bq_t is not None:
                                                    fp_fallback_list.append(
                                                        bq_t.float().cpu().numpy().astype(np.float32, copy=False)
                                                    )
                                                if getattr(getattr(bm, "cfg", None), "formula", False):
                                                    fu_t = u_m.get("formula")
                                                    fmod_m = getattr(bm, "formula", None)
                                                    fw_m = float(bm.formula_w().float().item())
                                                    if fu_t is not None and fmod_m is not None:
                                                        formula_heads.append((fu_t.float().cpu(), fmod_m, fw_m))
                                                    if hasattr(bm, "mass_weight"):
                                                        mass_head_models.append(bm)
                                                obs_iso_m = u_m.get("obs_iso")
                                                if obs_iso_m is not None and hasattr(bm, "iso_loglik"):
                                                    bag_iso_heads.append((obs_iso_m.detach().cpu(), bm))
                                                if bag_ens_has_u_pre:
                                                    ens_u_acc.append(
                                                        {
                                                            k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                                            for k, v in u_m.items()
                                                        }
                                                    )
                                                bq_t = bits_t = fu_t = u_m = None
                                            _clear_cuda_cache(self.device)
                                        if bq_full_list:
                                            bq_full_np = _average_l2_normalized(bq_full_list)
                                        if bq_m2_list:
                                            bq_np = _average_l2_normalized(bq_m2_list)
                                        fp_src = fp_bits_list if fp_bits_list else fp_fallback_list
                                        if fp_src:
                                            fp_probs_np = _average_logit_probs(fp_src)
                                        if bit_scales:
                                            bit_scale_val = float(np.mean(bit_scales))
                                        if formula_heads:
                                            f0_shape = formula_heads[0][0].shape
                                            same_f = [fu.numpy() for fu, _, _ in formula_heads if fu.shape == f0_shape]
                                            formula_u_np_all = np.mean(same_f, axis=0).astype(np.float32, copy=False)
                                        if bag_ens_has_u_pre and len(ens_u_acc) == len(bag_models):
                                            u_chunk_ens = ens_u_acc
                                    for m in chunk_mids:
                                        qm = float(q_mass_by_mid.get(m, float("nan")))
                                        guided_smis = list(top_smis_map.get(m, ()))[:16]
                                        bi = valid_bag_idx.get(m)
                                        m_f_scorers = (
                                            [(fu_m[bi], fmod_m, fw_m) for fu_m, fmod_m, fw_m in formula_heads]
                                            if (bi is not None and formula_heads)
                                            else None
                                        )
                                        m_bag_iso = (
                                            [(oi_m[bi], bm_m) for oi_m, bm_m in bag_iso_heads]
                                            if (bi is not None and bag_iso_heads)
                                            else None
                                        )
                                        top_f_by_mid[m] = _select_candidate_formulas(
                                            qm,
                                            None,
                                            None,
                                            0.0,
                                            self._group_mass_sorted,
                                            self._group_mass_ord,
                                            self._group_formula,
                                            guided_smis,
                                            self.device,
                                            top_k=6,
                                            formula_scorers=m_f_scorers,
                                            mass_models=mass_head_models or None,
                                            bag_iso_scorers=m_bag_iso,
                                            group_size=self._group_size,
                                            q_scans=q_scans_by_mid.get(m, []),
                                            ppm=self.ppm,
                                        )
                                    formula_heads = []
                                    bag_iso_heads = []
                                    _clear_cuda_cache(self.device)
                                    break
                                except RuntimeError as exc:
                                    if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                        allow_retain_writer_ws = False
                                        _release_retained_writer()
                                        continue
                                    raise
                    else:
                        for m in chunk_mids:
                            qm = float(q_mass_by_mid.get(m, float("nan")))
                            guided_smis = list(top_smis_map.get(m, ()))[:16]
                            top_f_by_mid[m] = _select_candidate_formulas(
                                qm,
                                None,
                                None,
                                0.0,
                                self._group_mass_sorted,
                                self._group_mass_ord,
                                self._group_formula,
                                guided_smis,
                                self.device,
                                top_k=6,
                                mass_model=None,
                                group_size=self._group_size,
                                q_scans=q_scans_by_mid.get(m, []),
                                ppm=self.ppm,
                            )

                    excl_by_mid: dict[str, set[str]] = {}
                    base_excl = set(removed_keys) if removed_keys else set()
                    for m in chunk_mids:
                        pm_excl = per_mol_removed_keys.get(m) if per_mol_removed_keys else None
                        excl_by_mid[m] = (base_excl | pm_excl) if pm_excl else base_excl

                    pms3_cores_by_mid: dict[str, list[tuple[str, str, str, float]]] = {m: [] for m in chunk_mids}
                    if self._pms3_index is not None:
                        chunk_scans = {m: q_scans_by_mid.get(m, []) for m in chunk_mids}
                        if self._pms3_specs:
                            pms3_det = {
                                m: c3_pseudo_ms3.detect_neutral_losses(chunk_scans[m], self._pms3_specs, min_inten=0.015, top_k=12)
                                for m in chunk_mids
                            }
                            if any(pms3_det.values()):
                                pms3_raw = c3_pseudo_ms3.search_pseudo_ms3_cores(
                                    chunk_scans,
                                    pms3_det,
                                    excl_by_mid,
                                    analog_index=self._pms3_index,
                                    removed_rows=removed_rows,
                                )
                                for m, lst in pms3_raw.items():
                                    if lst:
                                        pms3_cores_by_mid[m] = [(smi_c, pr, pf, sim_c) for _rk, smi_c, pr, pf, sim_c in lst]
                        blind_raw = c3_pseudo_ms3.search_blind_fragment_cores(
                            chunk_scans,
                            excl_by_mid,
                            analog_index=self._pms3_index,
                            removed_rows=removed_rows,
                        )
                        for m, blst in blind_raw.items():
                            if not blst:
                                continue
                            seen_pm = {x[0] for x in pms3_cores_by_mid[m]}
                            for _rk, smi_c, pr, pf, sim_c in blst:
                                if smi_c and smi_c not in seen_pm:
                                    seen_pm.add(smi_c)
                                    pms3_cores_by_mid[m].append((smi_c, pr, pf, sim_c))

                    gen_raw_by_mid: dict[str, list[tuple[str, str, str, float, float | None, int]]] = {}
                    prep_by_mid: dict[str, dict[str, object]] = {}
                    raw_coco_by_mid: dict[str, list[tuple[str, str, analog_edits.Edit]]] = {}
                    all_coco_smis: list[str] = []

                    for m in chunk_mids:
                        qm = float(q_mass_by_mid.get(m, float("nan")))
                        q_scans = q_scans_by_mid.get(m, [])
                        guided_smis = list(top_smis_map.get(m, ()))[:16]
                        rlist = an_map.get(m, [])
                        excl_m = excl_by_mid[m]
                        bi = valid_bag_idx.get(m)
                        q_m2 = bq_np[bi] if (bq_np is not None and bi is not None) else None
                        q_fp_probs = fp_probs_np[bi] if (fp_probs_np is not None and bi is not None) else None
                        f_u_np = formula_u_np_all[bi] if (formula_u_np_all is not None and bi is not None) else None

                        t_fvecs_arr, t_flls_arr = top_f_by_mid[m]
                        top_fvecs = [t_fvecs_arr[j] for j in range(len(t_fvecs_arr))]
                        top_formulas = [c3_guided.formula_vec_to_hill(fv) for fv in top_fvecs]

                        spec_seeds: list[tuple[str, str, float, float]] = []
                        for nb in rlist:
                            sim_j = float(nb.get("sim_joint", 0.0))
                            if sim_j < 0.12:
                                continue
                            rk = str(nb.get("ref_key") or "")
                            rs = str(nb.get("ref_smiles") or self._ref_smiles.get(rk, ""))
                            if not rs:
                                continue
                            ref_nm = float(nb.get("ref_nm", float("nan")))
                            if not np.isfinite(ref_nm) and np.isfinite(qm):
                                ref_nm = qm - float(nb.get("delta_mass", 0.0))
                            if np.isfinite(ref_nm):
                                spec_seeds.append((rk, rs, ref_nm, sim_j))

                        pc_seeds: list[tuple[str, str, analog_edits.Edit]] = []
                        pc_seeds2: list[tuple[str, str, str, str]] = []
                        pc_scafs: list[str] = []
                        pc_cores: list[tuple[str, str, str, float]] = []

                        g_m2_u64 = _pack_m2_u64(guided_smis[:12]) if guided_smis else None
                        a_smis = [s[1] for s in spec_seeds[:12]]
                        a_m2_u64 = _pack_m2_u64(a_smis) if a_smis else None
                        a_w = (
                            np.power(np.clip(np.array([s[3] for s in spec_seeds[:12]], dtype=np.float32), 0.0, 1.0), 2.0)
                            if a_smis
                            else None
                        )

                        if self.pubchem_index is not None and len(t_fvecs_arr) > 0:
                            p1_hits = self.pubchem_index.select_parents(
                                t_fvecs_arr,
                                t_flls_arr,
                                q_m2=q_m2,
                                guided_m2_u64=g_m2_u64,
                                analog_m2_u64=a_m2_u64,
                                analog_w=a_w,
                                exclude_ik14s=excl_m,
                                top_k=64,
                                large_group_limit=self.pubchem_large_group_limit,
                            )
                            for h in p1_hits:
                                e_obj = self._edit_by_name.get(str(h["edit_name"]))
                                if e_obj is not None and h["smiles"]:
                                    pc_seeds.append((str(h["smiles"]), str(h["ik14"]), e_obj))

                            if self.use_pubchem_2edit:
                                p2_hits = self.pubchem_index.select_parents_2edit(
                                    t_fvecs_arr[:3],
                                    t_flls_arr[:3],
                                    q_m2=q_m2,
                                    guided_m2_u64=g_m2_u64,
                                    analog_m2_u64=a_m2_u64,
                                    analog_w=a_w,
                                    exclude_ik14s=excl_m,
                                    top_k=16,
                                    large_group_limit=min(self.pubchem_large_group_limit, 2_000),
                                )
                                for h in p2_hits:
                                    if h["smiles"]:
                                        pc_seeds2.append((str(h["smiles"]), str(h["ik14"]), str(h["edit1"]), str(h["edit2"])))

                            sc_hits = self.pubchem_index.select_same_formula_scaffolds(
                                t_fvecs_arr[:4],
                                t_flls_arr[:4],
                                q_m2=q_m2,
                                guided_m2_u64=g_m2_u64,
                                analog_m2_u64=a_m2_u64,
                                analog_w=a_w,
                                exclude_ik14s=excl_m,
                                top_k=24,
                                large_group_limit=self.pubchem_large_group_limit,
                            )
                            pc_scafs = [str(h["smiles"]) for h in sc_hits if h["smiles"]]

                            if self._pc_partner_specs:
                                cr_hits = self.pubchem_index.select_retrosynthetic_cores(
                                    t_fvecs_arr[:4],
                                    t_flls_arr[:4],
                                    self._pc_partner_specs,
                                    q_m2=q_m2,
                                    guided_m2_u64=g_m2_u64,
                                    analog_m2_u64=a_m2_u64,
                                    analog_w=a_w,
                                    exclude_ik14s=excl_m,
                                    top_k=24,
                                    large_group_limit=self.pubchem_large_group_limit,
                                )
                                pc_cores = [
                                    (str(h["smiles"]), str(h["partner_role"]), str(h["partner_formula"]), 0.0)
                                    for h in cr_hits
                                    if h["smiles"]
                                ]

                        raw_coco_m: list[tuple[str, str, analog_edits.Edit]] = []
                        if self.coco_index is not None and bq_full_np is not None and bi is not None and np.isfinite(qm):
                            coco_bits = int(self.coco_index.words.shape[1]) * 64
                            if bq_full_np.shape[-1] >= coco_bits:
                                g_m2_u8 = g_m2_u64.view(np.uint8) if g_m2_u64 is not None else None
                                a_m2_u8 = a_m2_u64.view(np.uint8) if a_m2_u64 is not None else None
                                a_sim = (
                                    np.array([s[3] for s in spec_seeds[:12]], dtype=np.float32)
                                    if a_smis
                                    else None
                                )
                                coco_q = F.normalize(
                                    torch.from_numpy(bq_full_np[bi, :coco_bits]).float(), dim=-1
                                )
                                c_hits = self.coco_index.select_guided_parents(
                                    qm,
                                    coco_q,
                                    bit_scale_val,
                                    None,
                                    None,
                                    0.0,
                                    guided_m2=g_m2_u8,
                                    analog_m2=a_m2_u8,
                                    analog_sim=a_sim,
                                    exclude_ik14s=excl_m,
                                    top_k=24,
                                    device=self.device,
                                )
                                for c_smi, c_ik, c_edit, _, _, _ in c_hits:
                                    if not c_smi or c_ik in excl_m:
                                        continue
                                    raw_coco_m.append((c_smi, c_ik, c_edit))
                                    all_coco_smis.append(c_smi)
                        raw_coco_by_mid[m] = raw_coco_m

                        db_keys = set(cat_keys_map.get(m, set()))
                        prep_by_mid[m] = {
                            "qm": qm,
                            "q_scans": q_scans,
                            "guided_smis": guided_smis,
                            "rlist": rlist,
                            "excl_m": excl_m,
                            "q_m2": q_m2,
                            "q_fp_probs": q_fp_probs,
                            "f_u_np": f_u_np,
                            "top_fvecs": top_fvecs,
                            "top_formulas": top_formulas,
                            "top_formula_lls": t_flls_arr,
                            "spec_seeds": spec_seeds,
                            "pc_seeds": pc_seeds,
                            "pc_seeds2": pc_seeds2,
                            "pc_scafs": pc_scafs,
                            "pc_cores": pc_cores,
                            "db_keys": db_keys,
                        }

                    coco_mk_cache = (
                        _resolve_canon_metric_keys(all_coco_smis, workers=self.workers)
                        if all_coco_smis
                        else _CANON_MK_CACHE
                    )
                    coco_seeds_by_mid: dict[str, list[tuple[str, str, analog_edits.Edit]]] = {}
                    for m in chunk_mids:
                        excl_m = prep_by_mid[m]["excl_m"]
                        c_out: list[tuple[str, str, analog_edits.Edit]] = []
                        for c_smi, c_ik, c_edit in raw_coco_by_mid[m]:
                            c_mk = coco_mk_cache.get(c_smi) or _canon_metric_key(c_smi)
                            if c_mk and c_mk in excl_m:
                                continue
                            c_out.append((c_smi, c_ik, c_edit))
                        coco_seeds_by_mid[m] = c_out

                    retain_candidate = (
                        stage_gpu
                        and has_more_chunks
                        and allow_retain_writer_ws
                        and self.device.type == "cuda"
                        and _cuda_can_retain_writer_ws(self.device)
                    )
                    if not strict and deadline_exceeded(margin_s=300.0):
                        stats["skipped_deadline"] = True
                        break
                    if extra_batch_runner is not None:
                        bag_ctxs: list[dict] = []
                        seeds_ctxs: list[dict] = []
                        for m in chunk_mids:
                            pm = prep_by_mid[m]
                            bag_ctxs.append(
                                {
                                    "molecule_id": m,
                                    "query_mass": pm["qm"],
                                    "scans": pm["q_scans"],
                                    "top_formulas": pm["top_formulas"],
                                    "top_formula_vecs": pm["top_fvecs"],
                                    "top_formula_lls": pm["top_formula_lls"],
                                    "cat_top_smiles": pm["guided_smis"],
                                    "bit_query": pm["q_m2"],
                                    "query_fp_probs": pm["q_fp_probs"],
                                    "formula_u": pm["f_u_np"],
                                }
                            )
                            seeds_ctxs.append(
                                {
                                    "spec_seeds": pm["spec_seeds"],
                                    "pms3_cores": pms3_cores_by_mid.get(m, []),
                                    "pc_seeds": pm["pc_seeds"],
                                    "pc_seeds2": pm["pc_seeds2"],
                                    "pc_scafs": pm["pc_scafs"],
                                    "pc_cores": pm["pc_cores"],
                                    "analog_neighbors": pm["rlist"],
                                    "exclude_keys": pm["db_keys"],
                                    "ref_exclude_keys": pm["excl_m"],
                                    "removed_rows": rem_row_set,
                                }
                            )

                        writer_failed = False
                        if retain_candidate or writer_retained_on_gpu:
                            if (
                                not writer_retained_on_gpu
                                and stage_gpu
                                and self.device.type == "cuda"
                                and extra_stage_model is not None
                            ):
                                to_fn = getattr(extra_stage_model, "to", None)
                                if callable(to_fn):
                                    to_fn(self.device)
                            with _staged_model(extra_stage_model, self.device, False):
                                try:
                                    extra_out_list = extra_batch_runner(bag_ctxs, seeds_ctxs)
                                except Exception:
                                    writer_failed = True
                                    raise
                                finally:
                                    if (
                                        not writer_failed
                                        and retain_candidate
                                        and _cuda_can_retain_writer_ws(self.device)
                                    ):
                                        writer_retained_on_gpu = True
                                    else:
                                        _release_retained_writer(clear_always=stage_gpu)
                        else:
                            with _staged_model(extra_stage_model, self.device, stage_gpu):
                                try:
                                    extra_out_list = extra_batch_runner(bag_ctxs, seeds_ctxs)
                                finally:
                                    if stage_gpu and callable(extra_clear_ws):
                                        extra_clear_ws()
                                        if extra_stage_model is None:
                                            _clear_cuda_cache(self.device)

                        pre_wref_by_mid: dict[str, tuple[list[list[tuple[str, str]]], list[tuple[str, str]]]] = {}
                        all_wref_smis: list[str] = []
                        for m, raw_extra_m in zip(chunk_mids, extra_out_list, strict=True):
                            if not raw_extra_m:
                                continue
                            norm_items = _normalize_extra_candidates(raw_extra_m)
                            if not norm_items:
                                continue
                            pm = prep_by_mid[m]
                            sw_refs_m = list(dict.fromkeys(pm["pc_scafs"][:8] + pm["guided_smis"][:6]))
                            move_g, sw_c = _collect_raw_writer_refinements(
                                norm_items,
                                pm["q_m2"],
                                pm["top_formulas"],
                                {x[0] for x in norm_items},
                                sw_refs_m,
                                max_ref_seeds=12,
                                max_ref_cands=48,
                                time_budget_s=0.15,
                            )
                            pre_wref_by_mid[m] = (move_g, sw_c)
                            for grp in move_g:
                                for gs, _ in grp:
                                    all_wref_smis.append(gs)
                            for gs, _ in sw_c:
                                all_wref_smis.append(gs)
                        if all_wref_smis:
                            _resolve_canon_metric_keys(all_wref_smis, workers=self.workers)

                        self._chunk_pre_wref = pre_wref_by_mid
                        try:
                            for m, raw_extra_m in zip(chunk_mids, extra_out_list, strict=True):
                                pm = prep_by_mid[m]
                                db_keys = pm["db_keys"]
                                raw_cands = self._expand_single(
                                    m,
                                    pm["qm"],
                                    pm["q_scans"],
                                    pm["guided_smis"],
                                    pm["top_formulas"],
                                    pm["top_fvecs"],
                                    pms3_cores_by_mid.get(m, []),
                                    pm["pc_seeds"],
                                    pm["pc_seeds2"],
                                    pm["pc_scafs"],
                                    pm["pc_cores"],
                                    pm["spec_seeds"],
                                    pm["rlist"],
                                    pm["excl_m"],
                                    pm["q_m2"],
                                    pm["f_u_np"],
                                    (lambda _b, _s, _items=raw_extra_m: _items),
                                    query_fp_probs=pm["q_fp_probs"],
                                    top_formula_lls=pm["top_formula_lls"],
                                    coco_seeds=coco_seeds_by_mid[m],
                                    db_keys=db_keys,
                                )
                                filtered = [x for x in raw_cands if x[0] not in db_keys]
                                gen_raw_by_mid[m] = filtered
                                n_gen_total += len(filtered)
                        finally:
                            self._chunk_pre_wref = None
                    else:
                        writer_failed = False
                        if retain_candidate or writer_retained_on_gpu:
                            if (
                                not writer_retained_on_gpu
                                and stage_gpu
                                and self.device.type == "cuda"
                                and extra_stage_model is not None
                            ):
                                to_fn = getattr(extra_stage_model, "to", None)
                                if callable(to_fn):
                                    to_fn(self.device)
                            with _staged_model(extra_stage_model, self.device, False):
                                try:
                                    for m in chunk_mids:
                                        pm = prep_by_mid[m]
                                        db_keys = pm["db_keys"]
                                        raw_cands = self._expand_single(
                                            m,
                                            pm["qm"],
                                            pm["q_scans"],
                                            pm["guided_smis"],
                                            pm["top_formulas"],
                                            pm["top_fvecs"],
                                            pms3_cores_by_mid.get(m, []),
                                            pm["pc_seeds"],
                                            pm["pc_seeds2"],
                                            pm["pc_scafs"],
                                            pm["pc_cores"],
                                            pm["spec_seeds"],
                                            pm["rlist"],
                                            pm["excl_m"],
                                            pm["q_m2"],
                                            pm["f_u_np"],
                                            eff_extra_fn,
                                            query_fp_probs=pm["q_fp_probs"],
                                            top_formula_lls=pm["top_formula_lls"],
                                            coco_seeds=coco_seeds_by_mid[m],
                                            db_keys=db_keys,
                                        )
                                        filtered = [x for x in raw_cands if x[0] not in db_keys]
                                        gen_raw_by_mid[m] = filtered
                                        n_gen_total += len(filtered)
                                except Exception:
                                    writer_failed = True
                                    raise
                                finally:
                                    if (
                                        not writer_failed
                                        and retain_candidate
                                        and _cuda_can_retain_writer_ws(self.device)
                                    ):
                                        writer_retained_on_gpu = True
                                    else:
                                        _release_retained_writer(clear_always=stage_gpu)
                        else:
                            with _staged_model(extra_stage_model, self.device, stage_gpu):
                                try:
                                    for m in chunk_mids:
                                        pm = prep_by_mid[m]
                                        db_keys = pm["db_keys"]
                                        raw_cands = self._expand_single(
                                            m,
                                            pm["qm"],
                                            pm["q_scans"],
                                            pm["guided_smis"],
                                            pm["top_formulas"],
                                            pm["top_fvecs"],
                                            pms3_cores_by_mid.get(m, []),
                                            pm["pc_seeds"],
                                            pm["pc_seeds2"],
                                            pm["pc_scafs"],
                                            pm["pc_cores"],
                                            pm["spec_seeds"],
                                            pm["rlist"],
                                            pm["excl_m"],
                                            pm["q_m2"],
                                            pm["f_u_np"],
                                            eff_extra_fn,
                                            query_fp_probs=pm["q_fp_probs"],
                                            top_formula_lls=pm["top_formula_lls"],
                                            coco_seeds=coco_seeds_by_mid[m],
                                            db_keys=db_keys,
                                        )
                                        filtered = [x for x in raw_cands if x[0] not in db_keys]
                                        gen_raw_by_mid[m] = filtered
                                        n_gen_total += len(filtered)
                                finally:
                                    if stage_gpu and callable(extra_clear_ws):
                                        extra_clear_ws()
                                        if extra_stage_model is None:
                                            _clear_cuda_cache(self.device)

                    ga_by_mid = self._score_analog_chunk(chunk_mids, gen_raw_by_mid, an_map, q_mass_by_mid)

                    s1_pre_by_mid: dict[str, np.ndarray] = {
                        m: np.zeros(len(gen_raw_by_mid[m]), dtype=np.float64) for m in chunk_mids
                    }

                    if not strict and deadline_exceeded(margin_s=300.0):
                        stats["skipped_deadline"] = True
                        break
                    if use_bag and bag_smi_score is not None and scans_arr is not None:
                        pre_mids = [m for m in chunk_mids if gen_raw_by_mid[m] and m in valid_bag_idx]
                        if len(bag_models) == 1:
                            for _attempt in range(2):
                                try:
                                    with _staged_model(bag_model, self.device, stage_gpu):
                                        u_dev = (
                                            {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in u_chunk.items()}
                                            if u_chunk is not None
                                            else None
                                        )
                                        if pre_mids and u_dev is not None:
                                            pre_idxs = np.array([valid_bag_idx[m] for m in pre_mids], dtype=np.int64)
                                            pre_s_lists = [[x[1] for x in gen_raw_by_mid[m]] for m in pre_mids]
                                            u_pre = {
                                                k: v[pre_idxs]
                                                for k, v in u_dev.items()
                                                if torch.is_tensor(v) and v.shape[0] == len(valid_bag_idx)
                                            }
                                            pre_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in pre_mids], dtype=np.float64)
                                            bag_s1_pre, _ = bag_smi_score.score_smiles_candidates(
                                                bag_model,
                                                bag_spectra,
                                                scans_arr[pre_idxs],
                                                pre_masses,
                                                pre_s_lists,
                                                self.device,
                                                workers=1 if sum(len(s) for s in pre_s_lists) < 256 else self.workers,
                                                score_cross=False,
                                                u_precomputed=u_pre,
                                            )
                                            for m, sc_arr in zip(pre_mids, bag_s1_pre, strict=True):
                                                s1_pre_by_mid[m] = sc_arr
                                        sc_mids_loc, n_added_loc = _select_top_for_chunk(
                                            chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                                        )
                                        sc_mids = sc_mids_loc
                                        if sc_mids and u_dev is not None:
                                            bag_sc_mids = [m for m in sc_mids if m in valid_bag_idx]
                                            if bag_sc_mids:
                                                sc_idxs = np.array([valid_bag_idx[m] for m in bag_sc_mids], dtype=np.int64)
                                                sc_s_lists = [sel_by_mid[m]["smiles"] for m in bag_sc_mids]
                                                u_sc = {
                                                    k: v[sc_idxs]
                                                    for k, v in u_dev.items()
                                                    if torch.is_tensor(v) and v.shape[0] == len(valid_bag_idx)
                                                }
                                                sc_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_sc_mids], dtype=np.float64)
                                                bag_s1_top, bag_x_top = bag_smi_score.score_smiles_candidates(
                                                    bag_model,
                                                    bag_spectra,
                                                    scans_arr[sc_idxs],
                                                    sc_masses,
                                                    sc_s_lists,
                                                    self.device,
                                                    workers=1 if sum(len(s) for s in sc_s_lists) < 256 else self.workers,
                                                    score_cross=True,
                                                    u_precomputed=u_sc,
                                                )
                                                for m, s1_a, x_a in zip(bag_sc_mids, bag_s1_top, bag_x_top, strict=True):
                                                    sel_by_mid[m]["s1"] = [float(v) for v in s1_a.tolist()]
                                                    sel_by_mid[m]["cross"] = [float(v) for v in x_a.tolist()]
                                        n_scored_total += n_added_loc
                                        u_dev = None
                                    break
                                except RuntimeError as exc:
                                    if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                        allow_retain_writer_ws = False
                                        _release_retained_writer()
                                        continue
                                    raise
                        else:
                            if pre_mids:
                                pre_idxs = np.array([valid_bag_idx[m] for m in pre_mids], dtype=np.int64)
                                pre_s_lists = [[x[1] for x in gen_raw_by_mid[m]] for m in pre_mids]
                                pre_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in pre_mids], dtype=np.float64)
                                pre_ens_kw: dict[str, object] = {
                                    "workers": 1 if sum(len(s) for s in pre_s_lists) < 256 else self.workers,
                                    "score_cross": False,
                                    "stage_gpu": stage_gpu,
                                }
                                if bag_ens_has_u_pre and u_chunk_ens is not None and len(u_chunk_ens) == len(bag_models):
                                    pre_ens_kw["u_precomputed"] = [
                                        _slice_u_dict(u_m, pre_idxs, len(valid_bag_idx)) for u_m in u_chunk_ens
                                    ]
                                for _attempt in range(2):
                                    try:
                                        bag_s1_pre, _ = bag_smi_score.score_smiles_candidates_ensemble(
                                            bag_models,
                                            bag_spectra,
                                            scans_arr[pre_idxs],
                                            pre_masses,
                                            pre_s_lists,
                                            self.device,
                                            **pre_ens_kw,
                                        )
                                        break
                                    except RuntimeError as exc:
                                        if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                            allow_retain_writer_ws = False
                                            _release_retained_writer()
                                            continue
                                        raise
                                for m, sc_arr in zip(pre_mids, bag_s1_pre, strict=True):
                                    s1_pre_by_mid[m] = sc_arr
                            sc_mids, n_added = _select_top_for_chunk(
                                chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                            )
                            n_scored_total += n_added
                            if sc_mids:
                                bag_sc_mids = [m for m in sc_mids if m in valid_bag_idx]
                                if bag_sc_mids:
                                    sc_idxs = np.array([valid_bag_idx[m] for m in bag_sc_mids], dtype=np.int64)
                                    sc_s_lists = [sel_by_mid[m]["smiles"] for m in bag_sc_mids]
                                    sc_masses = np.array([float(q_mass_by_mid.get(m, 0.0)) for m in bag_sc_mids], dtype=np.float64)
                                    sc_ens_kw: dict[str, object] = {
                                        "workers": 1 if sum(len(s) for s in sc_s_lists) < 256 else self.workers,
                                        "score_cross": True,
                                        "stage_gpu": stage_gpu,
                                    }
                                    if bag_ens_has_u_pre and u_chunk_ens is not None and len(u_chunk_ens) == len(bag_models):
                                        sc_ens_kw["u_precomputed"] = [
                                            _slice_u_dict(u_m, sc_idxs, len(valid_bag_idx)) for u_m in u_chunk_ens
                                        ]
                                    for _attempt in range(2):
                                        try:
                                            bag_s1_top, bag_x_top = bag_smi_score.score_smiles_candidates_ensemble(
                                                bag_models,
                                                bag_spectra,
                                                scans_arr[sc_idxs],
                                                sc_masses,
                                                sc_s_lists,
                                                self.device,
                                                **sc_ens_kw,
                                            )
                                            break
                                        except RuntimeError as exc:
                                            if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                                allow_retain_writer_ws = False
                                                _release_retained_writer()
                                                continue
                                            raise
                                    for m, s1_a, x_a in zip(bag_sc_mids, bag_s1_top, bag_x_top, strict=True):
                                        sel_by_mid[m]["s1"] = [float(v) for v in s1_a.tolist()]
                                        sel_by_mid[m]["cross"] = [float(v) for v in x_a.tolist()]
                    else:
                        sc_mids, n_added = _select_top_for_chunk(
                            chunk_mids, gen_raw_by_mid, ga_by_mid, s1_pre_by_mid, sel_by_mid
                        )
                        n_scored_total += n_added

                    if not self.round2_refine:
                        u_chunk = None
                        u_chunk_ens = None
                    _clear_cuda_cache(self.device)

                    if not sc_mids:
                        u_chunk = None
                        u_chunk_ens = None
                        if self.pubchem_index is not None and n_ch > 0:
                            self.pubchem_index.release_page_cache()
                        continue

                    if iso_models and iso_score is not None and iso_fn is not None and (strict or not deadline_exceeded(margin_s=300.0)):
                        iso_bags = [q_scans_by_mid.get(m, []) for m in sc_mids]
                        iso_smis: list[list[str]] = []
                        iso_n_gen: list[int] = []
                        iso_has_rank1_anc: list[bool] = []
                        c3_cand_keys_map: dict[str, str] = {}
                        for m in sc_mids:
                            g_smis = sel_by_mid[m]["smiles"]
                            g_keys = sel_by_mid[m]["keys"]
                            for s_g, k_g in zip(g_smis, g_keys, strict=True):
                                if s_g and k_g and s_g not in c3_cand_keys_map:
                                    c3_cand_keys_map[s_g] = k_g
                            g_set = set(g_smis)
                            top_list = top_smis_map.get(m, ())[:16]
                            rank1_smi = next((s for s in top_list if s), "")
                            anchors = [s for s in top_list if s and s not in g_set]
                            if cat_smi_to_key:
                                for s_a in anchors:
                                    k_a = cat_smi_to_key.get(s_a)
                                    if k_a and s_a not in c3_cand_keys_map:
                                        c3_cand_keys_map[s_a] = k_a
                            iso_n_gen.append(len(g_smis))
                            iso_has_rank1_anc.append(bool(rank1_smi and anchors and anchors[0] == rank1_smi))
                            iso_smis.append(g_smis + anchors)
                        iso_kw: dict[str, object] = {
                            "use_cache": False,
                            "workers": self.workers,
                            "pair_budget": iso_pair_budget,
                            "use_bilateral": True,
                        }
                        sig_p = iso_sig_p
                        if iso_resolver is not None and "resolver" in sig_p:
                            iso_kw["resolver"] = iso_resolver
                        if c3_cand_keys_map and "cand_keys_map" in sig_p:
                            iso_kw["cand_keys_map"] = c3_cand_keys_map
                        if strict and "deadline_margin_s" in sig_p:
                            iso_kw["deadline_margin_s"] = -1e9
                        if "pre_denoise_abc_iso" in sig_p:
                            iso_kw["pre_denoise_abc_iso"] = bool(
                                getattr(getattr(isophys_model, "cfg", None), "pre_denoise_abc_iso", False)
                            )
                        if "tta_ppm_grid" in sig_p:
                            iso_kw["tta_ppm_grid"] = iso_tta_ppm
                        if "tta_ce_grid" in sig_p:
                            iso_kw["tta_ce_grid"] = iso_tta_ce
                        if "analog_index" in sig_p and not row_only_mask and iso_an is not None:
                            if not has_mask:
                                iso_kw["analog_index"] = iso_an
                                if shared_an_gpu_tbls is not None and "analog_gpu_tables" in sig_p:
                                    iso_kw["analog_gpu_tables"] = shared_an_gpu_tbls
                            elif "excl_ik14_hashes" in sig_p:
                                iso_an_mod = importlib.import_module("casmi.models.isophys.analog")
                                hash_fn = iso_an_mod.hash_ik14_bytes
                                excl_glob = (
                                    {
                                        int(hash_fn(str(k).encode("ascii", errors="ignore")))
                                        for k in removed_keys
                                        if k
                                    }
                                    if removed_keys
                                    else None
                                )
                                excl_per_bag: list[set[int] | None] | None = None
                                if per_mol_removed_keys:
                                    excl_per_bag = [
                                        (
                                            {
                                                int(hash_fn(str(k).encode("ascii", errors="ignore")))
                                                for k in per_mol_removed_keys.get(m, ())
                                                if k
                                            }
                                            or None
                                        )
                                        for m in sc_mids
                                    ]
                                iso_kw["analog_index"] = iso_an
                                iso_kw["excl_ik14_hashes"] = excl_glob or None
                                if "per_bag_excl_ik14_hashes" in sig_p and excl_per_bag is not None:
                                    iso_kw["per_bag_excl_ik14_hashes"] = excl_per_bag
                                if shared_an_gpu_tbls is not None and "analog_gpu_tables" in sig_p:
                                    iso_kw["analog_gpu_tables"] = shared_an_gpu_tbls
                        for _attempt in range(2):
                            try:
                                if len(iso_models) == 1:
                                    with _staged_model(iso_models[0], self.device, stage_gpu):
                                        iso_out = iso_score.score_raw_bags_candidates(
                                            iso_models[0],
                                            iso_bags,
                                            iso_smis,
                                            self.device,
                                            **iso_kw,
                                        )
                                else:
                                    iso_out = iso_score.score_raw_bags_candidates_ensemble(
                                        iso_models,
                                        iso_bags,
                                        iso_smis,
                                        self.device,
                                        stage_gpu=stage_gpu,
                                        **iso_kw,
                                    )
                                break
                            except RuntimeError as exc:
                                if _attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                    allow_retain_writer_ws = False
                                    _release_retained_writer()
                                    continue
                                raise
                        _clear_cuda_cache(self.device)
                        for m, n_g, has_r1, res in zip(sc_mids, iso_n_gen, iso_has_rank1_anc, iso_out, strict=True):
                            arr_all = np.asarray(res["score"], dtype=np.float64)
                            arr = arr_all[:n_g]
                            raw_valid = res.get("valid")
                            res_valid = (
                                np.asarray(raw_valid, dtype=np.bool_)[:n_g]
                                if raw_valid is not None
                                else np.ones(len(arr), dtype=np.bool_)
                            )
                            valid_i = res_valid & np.isfinite(arr) & (arr > -1e8)
                            if valid_i.any():
                                fill = float(np.min(arr[valid_i])) - 2.0
                                clean = np.where(valid_i, arr, fill)
                                sel_by_mid[m]["iso"] = [float(v) for v in clean.tolist()]
                                sel_by_mid[m]["iso_valid"] = [bool(v) for v in valid_i.tolist()]
                            raw_ll_gen = res.get("ll_gen")
                            if raw_ll_gen is not None:
                                lg_all = np.asarray(raw_ll_gen, dtype=np.float64)
                                lg_gen = lg_all[:n_g]
                                valid_lg = valid_i & np.isfinite(lg_gen) & (lg_gen > -1e8)
                                sel_by_mid[m]["ll_gen"] = [
                                    float(v) if bool(ok_v) else None
                                    for v, ok_v in zip(lg_gen.tolist(), valid_lg.tolist(), strict=True)
                                ]
                            for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained"):
                                raw_fk = res.get(fk_iso)
                                if raw_fk is not None:
                                    fk_all = np.asarray(raw_fk, dtype=np.float64)
                                    fk_gen = fk_all[:n_g]
                                    valid_fk = valid_i & np.isfinite(fk_gen) & (fk_gen > -1e8)
                                    sel_by_mid[m][fk_iso] = [
                                        float(v) if bool(ok_v) else None
                                        for v, ok_v in zip(fk_gen.tolist(), valid_fk.tolist(), strict=True)
                                    ]
                            arr_anc = arr_all[n_g:]
                            if has_r1 and len(arr_anc) > 0:
                                anc_valid = (
                                    np.asarray(raw_valid, dtype=np.bool_)[n_g:]
                                    if raw_valid is not None
                                    else np.ones(len(arr_anc), dtype=np.bool_)
                                )
                                valid_a = anc_valid & np.isfinite(arr_anc) & (arr_anc > -1e8)
                                if bool(valid_a[0]):
                                    sel_by_mid[m]["cat_anchor_iso_joint"] = float(arr_anc[0])
                                if raw_ll_gen is not None:
                                    lg_anc = np.asarray(raw_ll_gen, dtype=np.float64)[n_g:]
                                    if (
                                        len(lg_anc) > 0
                                        and bool(valid_a[0])
                                        and math.isfinite(float(lg_anc[0]))
                                        and float(lg_anc[0]) > -1e8
                                    ):
                                        sel_by_mid[m]["cat_anchor_ll_gen_joint"] = float(lg_anc[0])
                                for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained"):
                                    raw_fk = res.get(fk_iso)
                                    if raw_fk is not None:
                                        fk_anc = np.asarray(raw_fk, dtype=np.float64)[n_g:]
                                        if (
                                            len(fk_anc) > 0
                                            and bool(valid_a[0])
                                            and math.isfinite(float(fk_anc[0]))
                                            and float(fk_anc[0]) > -1e8
                                        ):
                                            sel_by_mid[m][f"cat_anchor_{fk_iso}_joint"] = float(fk_anc[0])

                    if self.round2_refine and sc_mids and (strict or not deadline_exceeded(margin_s=300.0)):
                        r2_seeds_by_mid: dict[str, list[str]] = {}
                        for m in sc_mids:
                            r2_seeds_by_mid[m] = _pick_diverse_round1_seeds(sel_by_mid[m], max_seeds=4, max_tan=0.85)
                        r2_active = [m for m in sc_mids if r2_seeds_by_mid[m]]
                        r2_extra_by_mid: dict[str, list] = {}
                        if r2_active and extra_batch_runner is not None:
                            r2_bag_ctxs: list[dict] = []
                            r2_seeds_ctxs: list[dict] = []
                            r2_dps = max(16, self.round2_draws // 2)
                            for m in r2_active:
                                pm = prep_by_mid[m]
                                r1_keys = set(sel_by_mid[m]["keys"])
                                r2_bag_ctxs.append(
                                    {
                                        "molecule_id": m,
                                        "query_mass": pm["qm"],
                                        "scans": pm["q_scans"],
                                        "top_formulas": pm["top_formulas"],
                                        "top_formula_vecs": pm["top_fvecs"],
                                        "top_formula_lls": pm["top_formula_lls"],
                                        "cat_top_smiles": r2_seeds_by_mid[m],
                                        "bit_query": pm["q_m2"],
                                        "query_fp_probs": pm["q_fp_probs"],
                                        "formula_u": pm["f_u_np"],
                                        "writer_preset": "refine_db",
                                        "writer_draws_per_slice": r2_dps,
                                        "writer_max_candidates": self.round2_max_cands,
                                        "is_round2_self_seed": True,
                                    }
                                )
                                r2_seeds_ctxs.append(
                                    {
                                        "spec_seeds": [],
                                        "pms3_cores": [],
                                        "pc_seeds": [],
                                        "pc_seeds2": [],
                                        "pc_scafs": [],
                                        "pc_cores": [],
                                        "analog_neighbors": [],
                                        "exclude_keys": pm["db_keys"] | r1_keys,
                                        "ref_exclude_keys": pm["excl_m"],
                                        "removed_rows": rem_row_set,
                                    }
                                )
                            r2_writer_failed = False
                            if retain_candidate or writer_retained_on_gpu:
                                if (
                                    not writer_retained_on_gpu
                                    and stage_gpu
                                    and self.device.type == "cuda"
                                    and extra_stage_model is not None
                                ):
                                    to_fn = getattr(extra_stage_model, "to", None)
                                    if callable(to_fn):
                                        to_fn(self.device)
                                with _staged_model(extra_stage_model, self.device, False):
                                    try:
                                        r2_out_list = extra_batch_runner(r2_bag_ctxs, r2_seeds_ctxs)
                                    except Exception:
                                        r2_writer_failed = True
                                        raise
                                    finally:
                                        if (
                                            not r2_writer_failed
                                            and retain_candidate
                                            and _cuda_can_retain_writer_ws(self.device)
                                        ):
                                            writer_retained_on_gpu = True
                                        else:
                                            _release_retained_writer(clear_always=stage_gpu)
                            else:
                                with _staged_model(extra_stage_model, self.device, stage_gpu):
                                    try:
                                        r2_out_list = extra_batch_runner(r2_bag_ctxs, r2_seeds_ctxs)
                                    finally:
                                        if stage_gpu and callable(extra_clear_ws):
                                            extra_clear_ws()
                                            if extra_stage_model is None:
                                                _clear_cuda_cache(self.device)
                            for m, rows_r2 in zip(r2_active, r2_out_list, strict=True):
                                if rows_r2:
                                    r2_extra_by_mid[m] = rows_r2

                        r2_raw_by_mid: dict[str, list[tuple[str, str, str, float, float | None, int]]] = {}
                        for m in r2_active:
                            pm = prep_by_mid[m]
                            excl_r2 = pm["db_keys"] | set(sel_by_mid[m]["keys"])
                            seen_smis = set(sel_by_mid[m]["smiles"])
                            tf_set = set(pm["top_formulas"])
                            by_k_r2: dict[str, tuple[str, str, float, float | None, int]] = {}
                            for smi_n, _rt, _ps, wlp, wc in _normalize_extra_candidates(r2_extra_by_mid.get(m, [])):
                                if not smi_n or smi_n in seen_smis:
                                    continue
                                ck = _canon_metric_key(smi_n)
                                if not ck or ck in excl_r2 or ck in by_k_r2:
                                    continue
                                seen_smis.add(smi_n)
                                by_k_r2[ck] = (smi_n, "c3_writer_r2", 0.0, wlp, wc)
                                if len(by_k_r2) >= self.round2_max_cands:
                                    break
                            q_m2_u = _unit_q_m2(pm["q_m2"])
                            move_cap = max(8, self.round2_max_cands // 2)
                            n_mv = 0
                            for seed_s in r2_seeds_by_mid[m][:2]:
                                if len(by_k_r2) >= self.round2_max_cands or n_mv >= move_cap:
                                    break
                                smol = Chem.MolFromSmiles(seed_s)
                                if smol is None:
                                    continue
                                atoms_p = frozenset(a.GetSymbol() for a in smol.GetAtoms())
                                for ed in c3_guided.MOVE_EDITS:
                                    if len(by_k_r2) >= self.round2_max_cands or n_mv >= move_cap:
                                        break
                                    if not _writer_move_applicable(ed.name, atoms_p):
                                        continue
                                    for gs in _rank_regioisomers(analog_edits.apply_extended_edit(seed_s, ed), q_m2_u, 4):
                                        if gs in seen_smis:
                                            continue
                                        if tf_set:
                                            gm = Chem.MolFromSmiles(gs)
                                            if gm is None:
                                                continue
                                            try:
                                                if rdMolDescriptors.CalcMolFormula(gm) not in tf_set:
                                                    continue
                                            except Exception:
                                                continue
                                        ck = _canon_metric_key(gs)
                                        if not ck or ck in excl_r2 or ck in by_k_r2:
                                            continue
                                        seen_smis.add(gs)
                                        by_k_r2[ck] = (gs, "c3_r2_move", 0.0, None, 0)
                                        n_mv += 1
                                        if len(by_k_r2) >= self.round2_max_cands or n_mv >= move_cap:
                                            break
                            if by_k_r2:
                                r2_list = [(ck, v[0], v[1], v[2], v[3], v[4]) for ck, v in by_k_r2.items()]
                                r2_raw_by_mid[m] = r2_list
                                n_r2_gen_total += len(r2_list)

                        r2_mids = [m for m in r2_active if r2_raw_by_mid.get(m)]
                        if r2_mids:
                            r2_an_by_mid = self._score_analog_chunk(r2_mids, r2_raw_by_mid, an_map, q_mass_by_mid)
                            r2_s1_by_mid: dict[str, list[float]] = {
                                m: [0.0] * len(r2_raw_by_mid[m]) for m in r2_mids
                            }
                            r2_cr_by_mid: dict[str, list[float]] = {
                                m: [0.0] * len(r2_raw_by_mid[m]) for m in r2_mids
                            }
                            if use_bag and bag_smi_score is not None and scans_arr is not None and (strict or not deadline_exceeded(margin_s=300.0)):
                                bag_r2_mids = [m for m in r2_mids if m in valid_bag_idx]
                                if bag_r2_mids:
                                    r2_idxs = np.array([valid_bag_idx[m] for m in bag_r2_mids], dtype=np.int64)
                                    r2_s_lists = [[x[1] for x in r2_raw_by_mid[m]] for m in bag_r2_mids]
                                    r2_masses = np.array(
                                        [float(q_mass_by_mid.get(m, 0.0)) for m in bag_r2_mids], dtype=np.float64
                                    )
                                    for _r2_bag_try in range(2):
                                        try:
                                            if len(bag_models) == 1 and u_chunk is not None:
                                                with _staged_model(bag_model, self.device, stage_gpu):
                                                    u_dev_r2 = {
                                                        k: (v.to(self.device) if torch.is_tensor(v) else v)
                                                        for k, v in u_chunk.items()
                                                    }
                                                    u_r2 = {
                                                        k: v[r2_idxs]
                                                        for k, v in u_dev_r2.items()
                                                        if torch.is_tensor(v) and v.shape[0] == len(valid_bag_idx)
                                                    }
                                                    b_s1_r2, b_x_r2 = bag_smi_score.score_smiles_candidates(
                                                        bag_model,
                                                        bag_spectra,
                                                        scans_arr[r2_idxs],
                                                        r2_masses,
                                                        r2_s_lists,
                                                        self.device,
                                                        workers=1 if sum(len(s) for s in r2_s_lists) < 256 else self.workers,
                                                        score_cross=True,
                                                        u_precomputed=u_r2,
                                                    )
                                                    for m, s1_a, x_a in zip(bag_r2_mids, b_s1_r2, b_x_r2, strict=True):
                                                        r2_s1_by_mid[m] = [float(v) for v in s1_a.tolist()]
                                                        r2_cr_by_mid[m] = [float(v) for v in x_a.tolist()]
                                            elif len(bag_models) > 1:
                                                r2_ens_kw: dict[str, object] = {
                                                    "workers": 1 if sum(len(s) for s in r2_s_lists) < 256 else self.workers,
                                                    "score_cross": True,
                                                    "stage_gpu": stage_gpu,
                                                }
                                                if bag_ens_has_u_pre and u_chunk_ens is not None and len(u_chunk_ens) == len(bag_models):
                                                    r2_ens_kw["u_precomputed"] = [
                                                        _slice_u_dict(u_m, r2_idxs, len(valid_bag_idx)) for u_m in u_chunk_ens
                                                    ]
                                                b_s1_r2, b_x_r2 = bag_smi_score.score_smiles_candidates_ensemble(
                                                    bag_models,
                                                    bag_spectra,
                                                    scans_arr[r2_idxs],
                                                    r2_masses,
                                                    r2_s_lists,
                                                    self.device,
                                                    **r2_ens_kw,
                                                )
                                                for m, s1_a, x_a in zip(bag_r2_mids, b_s1_r2, b_x_r2, strict=True):
                                                    r2_s1_by_mid[m] = [float(v) for v in s1_a.tolist()]
                                                    r2_cr_by_mid[m] = [float(v) for v in x_a.tolist()]
                                            break
                                        except RuntimeError as exc:
                                            if _r2_bag_try == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                                allow_retain_writer_ws = False
                                                _release_retained_writer()
                                                continue
                                            raise

                            r2_iso_by_mid: dict[str, list[float]] = {
                                m: [0.0] * len(r2_raw_by_mid[m]) for m in r2_mids
                            }
                            r2_isok_by_mid: dict[str, list[bool]] = {
                                m: [False] * len(r2_raw_by_mid[m]) for m in r2_mids
                            }
                            r2_lg_by_mid: dict[str, list[float | None]] = {
                                m: [None] * len(r2_raw_by_mid[m]) for m in r2_mids
                            }
                            r2_extra_iso: dict[str, dict[str, list[float | None]]] = {
                                fk_iso: {m: [None] * len(r2_raw_by_mid[m]) for m in r2_mids}
                                for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained")
                            }
                            if iso_models and iso_score is not None and iso_fn is not None and (strict or not deadline_exceeded(margin_s=300.0)):
                                r2_iso_bags = [q_scans_by_mid.get(m, []) for m in r2_mids]
                                r2_iso_smis: list[list[str]] = []
                                r2_n_gen: list[int] = []
                                r2_ck_map: dict[str, str] = {}
                                for m in r2_mids:
                                    g_smis = [x[1] for x in r2_raw_by_mid[m]]
                                    for ck, s_g, *_ in r2_raw_by_mid[m]:
                                        if s_g and ck and s_g not in r2_ck_map:
                                            r2_ck_map[s_g] = ck
                                    g_set = set(g_smis)
                                    anchors = [s for s in top_smis_map.get(m, ())[:16] if s and s not in g_set]
                                    if cat_smi_to_key:
                                        for s_a in anchors:
                                            k_a = cat_smi_to_key.get(s_a)
                                            if k_a and s_a not in r2_ck_map:
                                                r2_ck_map[s_a] = k_a
                                    r2_n_gen.append(len(g_smis))
                                    r2_iso_smis.append(g_smis + anchors)
                                r2_iso_kw = dict(iso_kw)
                                if r2_ck_map and "cand_keys_map" in iso_sig_p:
                                    r2_iso_kw["cand_keys_map"] = r2_ck_map
                                if "per_bag_excl_ik14_hashes" in r2_iso_kw and per_mol_removed_keys:
                                    iso_an_mod = importlib.import_module("casmi.models.isophys.analog")
                                    hash_fn = iso_an_mod.hash_ik14_bytes
                                    r2_iso_kw["per_bag_excl_ik14_hashes"] = [
                                        (
                                            {
                                                int(hash_fn(str(k).encode("ascii", errors="ignore")))
                                                for k in per_mol_removed_keys.get(m, ())
                                                if k
                                            }
                                            or None
                                        )
                                        for m in r2_mids
                                    ]
                                for _r2_attempt in range(2):
                                    try:
                                        if len(iso_models) == 1:
                                            with _staged_model(iso_models[0], self.device, stage_gpu):
                                                r2_iso_out = iso_score.score_raw_bags_candidates(
                                                    iso_models[0],
                                                    r2_iso_bags,
                                                    r2_iso_smis,
                                                    self.device,
                                                    **r2_iso_kw,
                                                )
                                        else:
                                            r2_iso_out = iso_score.score_raw_bags_candidates_ensemble(
                                                iso_models,
                                                r2_iso_bags,
                                                r2_iso_smis,
                                                self.device,
                                                stage_gpu=stage_gpu,
                                                **r2_iso_kw,
                                            )
                                        break
                                    except RuntimeError as exc:
                                        if _r2_attempt == 0 and writer_retained_on_gpu and _is_cuda_oom(exc):
                                            allow_retain_writer_ws = False
                                            _release_retained_writer()
                                            continue
                                        raise
                                _clear_cuda_cache(self.device)
                                for m, n_g, res in zip(r2_mids, r2_n_gen, r2_iso_out, strict=True):
                                    arr = np.asarray(res["score"], dtype=np.float64)[:n_g]
                                    raw_v = res.get("valid")
                                    rv = (
                                        np.asarray(raw_v, dtype=np.bool_)[:n_g]
                                        if raw_v is not None
                                        else np.ones(len(arr), dtype=np.bool_)
                                    )
                                    vi = rv & np.isfinite(arr) & (arr > -1e8)
                                    if vi.any():
                                        fill = float(np.min(arr[vi])) - 2.0
                                        clean = np.where(vi, arr, fill)
                                        r2_iso_by_mid[m] = [float(v) for v in clean.tolist()]
                                        r2_isok_by_mid[m] = [bool(v) for v in vi.tolist()]
                                    raw_lg = res.get("ll_gen")
                                    if raw_lg is not None:
                                        lg_g = np.asarray(raw_lg, dtype=np.float64)[:n_g]
                                        v_lg = vi & np.isfinite(lg_g) & (lg_g > -1e8)
                                        r2_lg_by_mid[m] = [
                                            float(v) if bool(ok_v) else None
                                            for v, ok_v in zip(lg_g.tolist(), v_lg.tolist(), strict=True)
                                        ]
                                    for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained"):
                                        raw_fk = res.get(fk_iso)
                                        if raw_fk is not None:
                                            fk_g = np.asarray(raw_fk, dtype=np.float64)[:n_g]
                                            v_fk = vi & np.isfinite(fk_g) & (fk_g > -1e8)
                                            r2_extra_iso[fk_iso][m] = [
                                                float(v) if bool(ok_v) else None
                                                for v, ok_v in zip(fk_g.tolist(), v_fk.tolist(), strict=True)
                                            ]

                            r2_all_smis = [x[1] for m in r2_mids for x in r2_raw_by_mid[m]]
                            if r2_all_smis:
                                c3_prior.score_chemical_priors_batch(r2_all_smis, workers=self.workers)
                            for m in r2_mids:
                                r2_items = r2_raw_by_mid[m]
                                q_np_est = c3_prior.estimate_query_np(list(top_smis_map.get(m, ()))[:8])
                                r2_pr, _, _ = c3_prior.score_chemical_prior([x[1] for x in r2_items], query_np_est=q_np_est)
                                an_r2 = r2_an_by_mid[m]
                                rec = sel_by_mid[m]
                                rec["keys"].extend(x[0] for x in r2_items)
                                rec["smiles"].extend(x[1] for x in r2_items)
                                rec["routes"].extend(x[2] for x in r2_items)
                                rec["pms3"].extend(float(x[3]) for x in r2_items)
                                rec["writer_logp"].extend(x[4] for x in r2_items)
                                rec["writer_count"].extend(int(x[5]) for x in r2_items)
                                rec["s1"].extend(r2_s1_by_mid[m])
                                rec["cross"].extend(r2_cr_by_mid[m])
                                rec["iso"].extend(r2_iso_by_mid[m])
                                rec["iso_valid"].extend(r2_isok_by_mid[m])
                                rec["ll_gen"].extend(r2_lg_by_mid[m])
                                for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained"):
                                    rec[fk_iso].extend(r2_extra_iso[fk_iso][m])
                                rec["an"].extend(float(v) for v in an_r2.tolist())
                                rec["prior"].extend(float(v) for v in r2_pr.tolist())
                                n_r2_scored_total += len(r2_items)
                                n_scored_total += len(r2_items)
                    u_chunk = None
                    u_chunk_ens = None

                    for m in sc_mids:
                        rec = sel_by_mid[m]
                        anc_joint = rec.get("cat_anchor_iso_joint")
                        anc_ll_gen_joint = rec.get("cat_anchor_ll_gen_joint")
                        anc_extra_joint = {
                            f"cat_anchor_{fk_iso}_joint": rec.get(f"cat_anchor_{fk_iso}_joint")
                            for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained")
                        }
                        cands_out: list[dict] = []
                        for idx_o, (ck, smi, s1v, crv, isov, isok, lgv, anv, pmv, prv, rt, wlpv, wcv) in enumerate(
                            zip(
                                rec["keys"],
                                rec["smiles"],
                                rec["s1"],
                                rec["cross"],
                                rec["iso"],
                                rec["iso_valid"],
                                rec["ll_gen"],
                                rec["an"],
                                rec["pms3"],
                                rec["prior"],
                                rec["routes"],
                                rec["writer_logp"],
                                rec["writer_count"],
                                strict=True,
                            )
                        ):
                            if not math.isfinite(s1v) or s1v <= -1e6:
                                continue
                            item = {
                                "smiles": smi,
                                "key": ck,
                                "s1": float(s1v),
                                "cross": float(crv) if math.isfinite(crv) else 0.0,
                                "iso": float(isov) if (isok and math.isfinite(isov)) else 0.0,
                                "iso_valid": bool(isok),
                                "ll_gen": float(lgv) if (lgv is not None and math.isfinite(float(lgv))) else None,
                                "an": float(anv) if math.isfinite(anv) else 0.0,
                                "pms3": float(pmv) if math.isfinite(pmv) else 0.0,
                                "prior": float(prv) if math.isfinite(prv) else 0.0,
                                "route": rt,
                                "writer_logp": float(wlpv) if (wlpv is not None and math.isfinite(float(wlpv))) else None,
                                "writer_count": int(wcv),
                            }
                            for fk_iso in ("ll_obs", "ll_miss", "r_bilat", "r_slate", "explained"):
                                fv_i = rec[fk_iso][idx_o]
                                if fv_i is not None and math.isfinite(float(fv_i)):
                                    item[fk_iso] = float(fv_i)
                            if anc_joint is not None and math.isfinite(float(anc_joint)):
                                item["cat_anchor_iso_joint"] = float(anc_joint)
                            if anc_ll_gen_joint is not None and math.isfinite(float(anc_ll_gen_joint)):
                                item["cat_anchor_ll_gen_joint"] = float(anc_ll_gen_joint)
                            for ak, av in anc_extra_joint.items():
                                if av is not None and math.isfinite(float(av)):
                                    item[ak] = float(av)
                            cands_out.append(item)
                        if cands_out:
                            out_by_mid[m] = cands_out

                    if self.pubchem_index is not None and n_ch > 0:
                        self.pubchem_index.release_page_cache()
                except Exception as exc:
                    if strict:
                        raise
                    stats["failed_chunks"] = int(stats["failed_chunks"]) + 1
                    stats["chunk_errors"].append(f"chunk@{start}: {exc}")
                    if writer_retained_on_gpu:
                        _release_retained_writer(clear_always=True)
                    else:
                        _clear_cuda_cache(self.device)
                    if self.pubchem_index is not None and n_ch > 0:
                        self.pubchem_index.release_page_cache()
                    continue
        finally:
            self._active_rem_row_set = None
            if shared_an_gpu_tbls is not None:
                shared_an_gpu_tbls = None
                _clear_cuda_cache(self.device)
            if iso_resolver is not None:
                iso_resolver._mem.clear()
            if self.coco_index is not None:
                self.coco_index.release_gpu()
            if writer_retained_on_gpu:
                _release_retained_writer()
            elif stage_gpu and callable(extra_clear_ws):
                extra_clear_ws()
                _clear_cuda_cache(self.device)
            shutdown_prior = getattr(c3_prior, "shutdown_prior_pool", None)
            if callable(shutdown_prior):
                shutdown_prior()

        stats["n_generated_total"] = n_gen_total
        stats["n_scored_total"] = n_scored_total
        stats["n_round2_generated"] = n_r2_gen_total
        stats["n_round2_scored"] = n_r2_scored_total
        stats["pubchem_fadvise_calls"] = (
            self.pubchem_index._fadvise_count - fadvise_start if self.pubchem_index is not None else 0
        )
        stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return out_by_mid, stats
