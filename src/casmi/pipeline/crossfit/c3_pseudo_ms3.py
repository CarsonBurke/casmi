from __future__ import annotations

import contextlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.core.chem import ELEMENT_MASSES, formula_vector, metric_key, normalize_adduct_alias, parse_formula
from casmi.models.generate import couple as gen_couple
from casmi.pipeline.crossfit import ROOT, analog_edits, analog_engine

M_H2O = float(gen_couple.M_H2O)
DEFAULT_GNPS_DIR = ROOT / "data/tmp/public_nb532_ds/casmi26-extlib-gnps-full"
DEFAULT_MASSBANK_PATH = ROOT / "data/tmp/public_nb532_ds/casmi-2026-spectral-library-massbankharmonized/spectra.parquet"

_CROSS_ADDUCT_SHIFTS: dict[str, tuple[tuple[str, float], ...]] = {
    "[M+NH4]+": (("[M+H]+", 17.026549),),
    "[M+Na]+": (("[M+H]+", 21.981943),),
    "[M+K]+": (("[M+H]+", 37.955882),),
    "[M-H2O+H]+": (("[M+H]+", -18.010565),),
    "[M+CH2O2-H]-": (("[M-H]-", 46.005479),),
    "[M+C2H4O2-H]-": (("[M-H]-", 60.021129),),
    "[M+Cl]-": (("[M-H]-", 35.976678),),
}
_DEHYDRATED_ADDUCT: dict[str, str] = {
    "[M+H]+": "[M-H2O+H]+",
    "[M-H]-": "[M-H2O-H]-",
}

_PARTNER_TO_SEED_ROLES: dict[str, tuple[tuple[str, str], ...]] = {
    "glycosyl": (("alcohol", "acetal"),),
    "acid": (("alcohol", "ester"), ("amine", "amide")),
    "alcohol": (("acid", "ester"), ("glycosyl", "acetal")),
    "amine": (("acid", "amide"),),
}

COMPOSITE_PARTNER_PAIRS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("glycosyl", "C5H10O5"), ("glycosyl", "C5H10O5")),
    (("glycosyl", "C6H12O6"), ("glycosyl", "C6H12O6")),
    (("glycosyl", "C6H12O6"), ("glycosyl", "C5H10O5")),
    (("glycosyl", "C6H12O6"), ("glycosyl", "C6H12O5")),
    (("glycosyl", "C6H12O6"), ("glycosyl", "C6H10O7")),
    (("glycosyl", "C6H12O5"), ("glycosyl", "C6H12O5")),
    (("glycosyl", "C6H12O5"), ("glycosyl", "C5H10O5")),
    (("glycosyl", "C5H10O5"), ("glycosyl", "C6H10O7")),
    (("glycosyl", "C6H12O6"), ("acid", "C2H4O2")),
    (("glycosyl", "C5H10O5"), ("acid", "C2H4O2")),
    (("glycosyl", "C6H12O6"), ("acid", "C9H8O3")),
    (("glycosyl", "C6H12O6"), ("acid", "C10H10O4")),
    (("glycosyl", "C6H12O6"), ("acid", "C9H8O4")),
    (("glycosyl", "C6H12O6"), ("acid", "C7H6O5")),
    (("glycosyl", "C6H12O6"), ("acid", "C7H6O2")),
    (("glycosyl", "C6H12O6"), ("acid", "C3H4O4")),
)

EDIT_CONJUGATE_NAMES: tuple[str, ...] = (
    "attach:phosphoethanolamine",
    "attach:phosphocholine",
    "attach:phosphate",
    "attach:sulfate",
    "attach:tiglyl",
    "attach:isovaleryl",
    "attach:benzoyl",
    "attach:feruloyl",
    "attach:sinapoyl",
    "attach:coumaroyl",
    "attach:caffeoyl",
    "attach:galloyl",
    "attach:glcnac",
    "attach:oleandrose",
    "attach:dideoxyhexose",
    "attach:malonyl",
)


def edit_conjugate_specs() -> list[tuple[str, str, np.ndarray, float]]:
    out: list[tuple[str, str, np.ndarray, float]] = []
    for ename in EDIT_CONJUGATE_NAMES:
        ed = analog_edits._EDIT_BY_NAME.get(ename)
        if ed is None or ed.mass < 40.0:
            continue
        cnts = analog_edits.edit_delta_counts(ed)
        if not cnts:
            continue
        fv = np.asarray(formula_vector(cnts), dtype=np.int16)
        out.append((f"edit:{ename}", ename, fv, float(ed.mass)))
    return out


def partner_nl_mass(p_role: str, p_form: str) -> float:
    if p_role.startswith("edit:"):
        ed = analog_edits._EDIT_BY_NAME.get(p_form)
        return float(ed.mass) if ed is not None else float("nan")
    if p_role.startswith("comp:") and "+" in p_form:
        f1, f2 = p_form.split("+", 1)
        try:
            v1 = np.asarray(formula_vector(parse_formula(f1)), dtype=np.float64)
            v2 = np.asarray(formula_vector(parse_formula(f2)), dtype=np.float64)
            return float(((v1 + v2) * ELEMENT_MASSES).sum()) - 2.0 * M_H2O
        except Exception:
            return float("nan")
    try:
        v = np.asarray(formula_vector(parse_formula(p_form)), dtype=np.float64)
        return float((v * ELEMENT_MASSES).sum()) - M_H2O
    except Exception:
        return float("nan")


def composite_partner_specs(
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
) -> list[tuple[str, str, np.ndarray, float]]:
    out: list[tuple[str, str, np.ndarray, float]] = []
    for (r1, f1), (r2, f2) in COMPOSITE_PARTNER_PAIRS:
        if (r1, f1) not in bank or (r2, f2) not in bank:
            continue
        try:
            v1 = np.asarray(formula_vector(parse_formula(f1)), dtype=np.int16)
            v2 = np.asarray(formula_vector(parse_formula(f2)), dtype=np.int16)
        except Exception:
            continue
        nl = float(((v1 + v2).astype(np.float64) * ELEMENT_MASSES).sum()) - 2.0 * M_H2O
        out.append((f"comp:{r1}+{r2}", f"{f1}+{f2}", v1 + v2, nl))
    return out


def clean_partner_specs(
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
    *,
    per_role: dict[str, int] | None = None,
) -> list[tuple[str, str, np.ndarray, float]]:
    limits = per_role or {"glycosyl": 24, "acid": 36, "alcohol": 16, "amine": 16}
    by_role: dict[str, list[tuple[int, str, np.ndarray, float]]] = {}
    for (role, fstr), entries in bank.items():
        if role not in limits:
            continue
        try:
            fv = np.asarray(formula_vector(parse_formula(fstr)), dtype=np.int16)
        except Exception:
            continue
        c_cnt = int(fv[0])
        n_cnt = int(fv[2])
        o_cnt = int(fv[3])
        if role == "glycosyl" and (c_cnt < 5 or o_cnt < 4):
            continue
        if role == "acid" and (c_cnt < 2 or o_cnt < 2):
            continue
        if role == "alcohol" and (c_cnt < 2 or o_cnt < 1):
            continue
        if role == "amine" and (c_cnt < 2 or n_cnt < 1):
            continue
        nl_mass = float((fv.astype(np.float64) * ELEMENT_MASSES).sum()) - M_H2O
        if nl_mass < 25.0:
            continue
        tot = sum(int(e[2]) for e in entries)
        by_role.setdefault(role, []).append((tot, fstr, fv, nl_mass))
    out: list[tuple[str, str, np.ndarray, float]] = []
    for role, lim in limits.items():
        items = sorted(by_role.get(role, ()), key=lambda x: (-x[0], x[1]))[:lim]
        for _tot, fstr, fv, nl_mass in items:
            out.append((role, fstr, fv, nl_mass))
    return out


def detect_neutral_losses(
    q_scans: list[dict],
    partner_specs: list[tuple[str, str, np.ndarray, float]],
    *,
    min_inten: float = 0.02,
    mz_tol: float = 0.02,
    min_sub_peaks: int = 2,
    top_k: int = 6,
) -> list[tuple[str, str, np.ndarray, float, float]]:
    if not q_scans or not partner_specs:
        return []
    nl_masses = np.array([p[3] for p in partner_specs], dtype=np.float64)
    best_i = np.zeros(len(partner_specs), dtype=np.float64)
    for sc in q_scans:
        pmz = float(sc.get("precursor_mz", float("nan")))
        mzs = sc.get("mz")
        ins = sc.get("intensity")
        if not np.isfinite(pmz) or mzs is None or ins is None or len(mzs) < min_sub_peaks + 1:
            continue
        mzs_a = np.asarray(mzs, dtype=np.float64)
        ins_a = np.asarray(ins, dtype=np.float64)
        if len(mzs_a) != len(ins_a):
            n_m = min(len(mzs_a), len(ins_a))
            mzs_a, ins_a = mzs_a[:n_m], ins_a[:n_m]
        add_raw = str(sc.get("adduct") or "")
        add = normalize_adduct_alias(add_raw) or add_raw
        extra_shifts = [0.0, M_H2O]
        for _ra, sh in _CROSS_ADDUCT_SHIFTS.get(add, ()):
            extra_shifts.append(sh)
            extra_shifts.append(sh + M_H2O)
        for sh_i, sh_val in enumerate(extra_shifts):
            w_sh = 1.0 if sh_i == 0 else (0.70 if sh_val == M_H2O else 0.85)
            targets = pmz - sh_val - nl_masses
            ok_t = targets >= 70.0
            for idx in np.flatnonzero(ok_t).tolist():
                t_mz = targets[idx]
                eff_tol = max(mz_tol, 20e-6 * t_mz)
                d = np.abs(mzs_a - t_mz)
                j = int(d.argmin())
                sc_i = float(ins_a[j]) * w_sh
                if (
                    d[j] <= eff_tol
                    and ins_a[j] >= min_inten
                    and int((mzs_a <= t_mz - 0.5).sum()) >= min_sub_peaks
                    and sc_i > best_i[idx]
                ):
                    best_i[idx] = sc_i
    hits = np.flatnonzero(best_i >= min_inten)
    if len(hits) == 0:
        return []
    ord_h = hits[np.argsort(-best_i[hits])]
    out: list[tuple[str, str, np.ndarray, float, float]] = []
    for idx in ord_h[:top_k].tolist():
        role, fstr, fv, nl_m = partner_specs[idx]
        out.append((role, fstr, fv, nl_m, float(best_i[idx])))
    return out


@njit(cache=True, nogil=True)
def _sqrt_cosine(q_mz: np.ndarray, q_in: np.ndarray, r_mz: np.ndarray, r_in: np.ndarray, tol: float) -> float:
    nq = len(q_mz)
    nr = len(r_mz)
    if nq < 2 or nr < 2:
        return 0.0
    j = 0
    dot = 0.0
    for i in range(nq):
        mz = q_mz[i]
        eff_tol = tol if tol >= 20e-6 * mz else 20e-6 * mz
        while j < nr and r_mz[j] < mz - eff_tol:
            j += 1
        k = j
        best = 0.0
        while k < nr and r_mz[k] <= mz + eff_tol:
            if r_in[k] > best:
                best = r_in[k]
            k += 1
        dot += q_in[i] * best
    return dot


def _prep_subspec(
    mzs: np.ndarray,
    ins: np.ndarray,
    cutoff: float,
    *,
    max_peaks: int = 128,
) -> tuple[np.ndarray, np.ndarray] | None:
    keep = mzs <= cutoff
    if int(keep.sum()) < 2:
        return None
    km = np.asarray(mzs[keep], dtype=np.float64)
    raw_i = np.maximum(np.asarray(ins[keep], dtype=np.float64), 0.0)
    if max_peaks > 0 and len(km) > max_peaks:
        top_k = np.argpartition(-raw_i, max_peaks)[:max_peaks]
        km = km[top_k]
        raw_i = raw_i[top_k]
    ki = np.sqrt(raw_i)
    nrm = float(np.linalg.norm(ki))
    if nrm <= 1e-12:
        return None
    ki = ki / nrm
    ord_k = np.argsort(km)
    return np.ascontiguousarray(km[ord_k]), np.ascontiguousarray(ki[ord_k])


@lru_cache(maxsize=65536)
def _cached_metric_key(smi: str) -> str:
    if not smi:
        return ""
    mk = metric_key(smi)
    if isinstance(mk, bytes):
        return mk.decode("utf-8")
    return mk or ""


class AnalogPseudoMS3Index:
    def __init__(self, analog_index: object) -> None:
        self.ref_smiles: dict[str, str] = dict(getattr(analog_index, "ref_smiles", {}))
        self.by_pol: dict[int, object] = dict(getattr(analog_index, "by_pol", {}))
        self.by_add: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        norm_cache: dict[str, str] = {}
        parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for pol, pidx in self.by_pol.items():
            pmz_arr = np.asarray(pidx.pmz, dtype=np.float64)
            add_arr = pidx.adducts
            n_rep = len(pmz_arr)
            if n_rep == 0:
                continue
            by_a_local: dict[str, list[int]] = {}
            for j in range(n_rep):
                if not np.isfinite(pmz_arr[j]):
                    continue
                a_raw = add_arr[j]
                if not a_raw:
                    continue
                a_s = str(a_raw)
                a_n = norm_cache.get(a_s)
                if a_n is None:
                    a_n = normalize_adduct_alias(a_s) or a_s
                    norm_cache[a_s] = a_n
                by_a_local.setdefault(a_n, []).append(j)
            for a_n, j_list in by_a_local.items():
                idx_a = np.asarray(j_list, dtype=np.int64)
                pol_a = np.full(len(idx_a), int(pol), dtype=np.int8)
                parts.setdefault(a_n, []).append((pmz_arr[idx_a], pol_a, idx_a))
        for a_n, plist in parts.items():
            pmz_c = np.concatenate([p[0] for p in plist])
            pol_c = np.concatenate([p[1] for p in plist])
            idx_c = np.concatenate([p[2] for p in plist])
            order = np.argsort(pmz_c, kind="mergesort")
            self.by_add[a_n] = (pmz_c[order], pol_c[order], idx_c[order])


def search_pseudo_ms3_cores(
    q_scans_by_mid: dict[str, list[dict]],
    detected_by_mid: dict[str, list[tuple[str, str, np.ndarray, float, float]]],
    exclude_by_mid: dict[str, set[str]],
    *,
    train_path: Path = ROOT / "data/raw/competition/train.parquet",
    use_extlib: bool = True,
    analog_index: object | None = None,
    removed_rows: np.ndarray | None = None,
    pmz_tol: float = 0.02,
    peak_tol: float = 0.015,
    min_sim: float = 0.20,
    top_k_per_nl: int = 12,
    top_k_total: int = 24,
) -> dict[str, list[tuple[str, str, str, str, float]]]:
    out: dict[str, list[tuple[str, str, str, str, float]]] = {m: [] for m in detected_by_mid}
    if analog_index is None and not train_path.is_file():
        return out

    queries: list[tuple[str, str, str, str, float, np.ndarray, np.ndarray]] = []
    target_windows: dict[str, list[float]] = {}
    for mid, nls in detected_by_mid.items():
        if not nls:
            continue
        scans = q_scans_by_mid.get(mid, [])
        if not scans:
            continue
        for p_role, p_form, _fv, nl_m, _ni in nls:
            by_add_scans: dict[str, list[tuple[int, float, np.ndarray, np.ndarray]]] = {}
            for sc in scans:
                pmz = float(sc.get("precursor_mz", float("nan")))
                add_raw = str(sc.get("adduct") or "")
                mzs = sc.get("mz")
                ins = sc.get("intensity")
                if not add_raw or not np.isfinite(pmz) or mzs is None or ins is None:
                    continue
                add = normalize_adduct_alias(add_raw) or add_raw
                mzs_np = np.asarray(mzs, dtype=np.float64)
                ins_np = np.asarray(ins, dtype=np.float64)
                cand_adds: list[tuple[str, float]] = [(add, 0.0)]
                dehyd_add = _DEHYDRATED_ADDUCT.get(add)
                if dehyd_add is not None:
                    cand_adds.append((dehyd_add, M_H2O))
                for ra, sh in _CROSS_ADDUCT_SHIFTS.get(add, ()):
                    cand_adds.append((ra, sh))
                    dehyd_ra = _DEHYDRATED_ADDUCT.get(ra)
                    if dehyd_ra is not None and dehyd_ra != add:
                        cand_adds.append((dehyd_ra, sh + M_H2O))
                for ref_add, add_sh in cand_adds:
                    ag_pmz = pmz - add_sh - nl_m
                    if ag_pmz < 70.0:
                        continue
                    prep = _prep_subspec(mzs_np, ins_np, ag_pmz - 0.5)
                    if prep is None:
                        continue
                    by_add_scans.setdefault(ref_add, []).append((len(prep[0]), ag_pmz, prep[0], prep[1]))
            for add, slist in by_add_scans.items():
                slist.sort(key=lambda x: -x[0])
                for _npk, ag_pmz, qm, qi in slist[:6]:
                    queries.append((mid, p_role, p_form, add, ag_pmz, qm, qi))
                    target_windows.setdefault(add, []).append(ag_pmz)

    if not queries:
        return out

    if analog_index is not None:
        pms3_idx = analog_index if isinstance(analog_index, AnalogPseudoMS3Index) else AnalogPseudoMS3Index(analog_index)
        rem_row_set = (
            {int(r) for r in np.asarray(removed_rows, dtype=np.int64).tolist()}
            if (removed_rows is not None and len(removed_rows) > 0)
            else None
        )
        prep_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray] | None] = {}
        hits_by_mid_mem: dict[str, dict[tuple[str, str, str], tuple[str, float]]] = {}
        for mid, p_role, p_form, add, ag_pmz, qm, qi in queries:
            add_n = normalize_adduct_alias(add) or add
            bucket = pms3_idx.by_add.get(add_n)
            if bucket is None:
                continue
            ref_pmzs, ref_pols, ref_idxs = bucket
            eff_pmz_tol = max(pmz_tol, 20e-6 * ag_pmz)
            lo = int(np.searchsorted(ref_pmzs, ag_pmz - eff_pmz_tol, "left"))
            hi = int(np.searchsorted(ref_pmzs, ag_pmz + eff_pmz_tol, "right"))
            if hi <= lo:
                continue
            excl = exclude_by_mid.get(mid, set())
            per_nl: dict[str, tuple[str, float]] = {}
            for j in range(lo, hi):
                pol_j = int(ref_pols[j])
                rj = int(ref_idxs[j])
                pidx = pms3_idx.by_pol[pol_j]
                if rem_row_set is not None and int(pidx.row_ids[rj]) in rem_row_set:
                    continue
                rk = str(pidx.keys[rj])
                ik = str(pidx.ik14s[rj])
                if rk in excl or ik in excl:
                    continue
                smi = pms3_idx.ref_smiles.get(rk) or pms3_idx.ref_smiles.get(ik, "")
                if not smi:
                    continue
                ck = (pol_j, rj)
                if ck in prep_cache:
                    prep = prep_cache[ck]
                else:
                    a = int(pidx.off[rj])
                    b = int(pidx.off[rj + 1])
                    prep = _prep_subspec(
                        np.asarray(pidx.mz[a:b], dtype=np.float64),
                        np.asarray(pidx.inten[a:b], dtype=np.float64),
                        float(ref_pmzs[j]) - 0.5,
                    )
                    prep_cache[ck] = prep
                if prep is None:
                    continue
                sim = float(_sqrt_cosine(qm, qi, prep[0], prep[1], peak_tol))
                if sim < min_sim:
                    continue
                if excl and _cached_metric_key(smi) in excl:
                    continue
                prev = per_nl.get(rk)
                if prev is None or sim > prev[1]:
                    per_nl[rk] = (smi, sim)
            if not per_nl:
                continue
            ranked_nl = sorted(per_nl.items(), key=lambda kv: -kv[1][1])[:top_k_per_nl]
            dm = hits_by_mid_mem.setdefault(mid, {})
            for rk, (smi, sim) in ranked_nl:
                pk = (rk, p_role, p_form)
                prev = dm.get(pk)
                if prev is None or sim > prev[1]:
                    dm[pk] = (smi, sim)
        for mid, dm in hits_by_mid_mem.items():
            ranked = sorted(dm.items(), key=lambda kv: -kv[1][1])[:top_k_total]
            out[mid] = [(rk, smi, p_role, p_form, sim) for (rk, p_role, p_form), (smi, sim) in ranked]
        return out

    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "train_ik14s"])
    ik_to_key: dict[str, str] = {}
    smi_by_key: dict[str, str] = {}
    for k, s, tiks in zip(struct["key"].to_list(), struct["smiles"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        ks = str(k)
        smi_by_key[ks] = str(s)
        ik_to_key[ks] = ks
        for t in tiks or []:
            if t:
                ik_to_key[str(t)] = ks

    adds_needed = list(target_windows.keys())
    lo_all = min(min(vs) for vs in target_windows.values()) - pmz_tol - 0.01
    hi_all = max(max(vs) for vs in target_windows.values()) + pmz_tol + 0.01
    tr_df = (
        pl.scan_parquet(train_path)
        .select(["inchikey", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        .filter(
            pl.col("adduct").is_in(adds_needed)
            & (pl.col("precursor_mz") >= lo_all)
            & (pl.col("precursor_mz") <= hi_all)
        )
        .collect()
    )

    ref_lists_by_add: dict[str, list[tuple[float, str, str, str, np.ndarray, np.ndarray]]] = {}
    for add in adds_needed:
        win_arr = np.sort(np.asarray(target_windows[add], dtype=np.float64))
        sub = tr_df.filter(pl.col("adduct") == add)
        if sub.height == 0:
            continue
        pmzs = sub["precursor_mz"].to_numpy().astype(np.float64)
        idx_l = np.searchsorted(win_arr, pmzs - pmz_tol, "left")
        idx_r = np.searchsorted(win_arr, pmzs + pmz_tol, "right")
        keep_rows = np.flatnonzero(idx_r > idx_l)
        if len(keep_rows) == 0:
            continue
        sub = sub[keep_rows.tolist()]
        rlist = ref_lists_by_add.setdefault(add, [])
        for r in sub.iter_rows(named=True):
            ik = str(r["inchikey"] or "")[:14]
            if not ik:
                continue
            rk = ik_to_key.get(ik, ik)
            smi = smi_by_key.get(rk, "")
            if not smi:
                continue
            rpmz = float(r["precursor_mz"])
            prep = _prep_subspec(
                np.asarray(r["ms2_mzs"] or [], dtype=np.float64),
                np.asarray(r["ms2_normalized_intensities"] or [], dtype=np.float64),
                rpmz - 0.5,
            )
            if prep is None:
                continue
            rlist.append((rpmz, rk, ik, smi, prep[0], prep[1]))

    if use_extlib:
        canon_cache: dict[str, str] = {}
        if analog_engine.EXTLIB_CANON_CACHE.is_file():
            cdf = pl.read_parquet(analog_engine.EXTLIB_CANON_CACHE)
            canon_cache = dict(zip(cdf["raw_ik14"].to_list(), cdf["canon_key"].to_list(), strict=True))
        gnps_dir = DEFAULT_GNPS_DIR
        if (gnps_dir / "ext_meta.parquet").is_file():
            gmeta = pl.read_parquet(
                gnps_dir / "ext_meta.parquet",
                columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz"],
            )
            gmz = np.load(gnps_dir / "ext_mz.npy", mmap_mode="r")
            gin = np.load(gnps_dir / "ext_in.npy", mmap_mode="r")
            g_adds = gmeta["adduct"].fill_null("").to_list()
            g_pmzs = gmeta["precursor_mz"].to_numpy().astype(np.float64)
            g_iks = gmeta["inchikey14"].fill_null("").to_list()
            g_smis = gmeta["normalized_smiles"].fill_null("").to_list()
            for add in adds_needed:
                win_arr = np.sort(np.asarray(target_windows[add], dtype=np.float64))
                add_mask = np.array([a == add for a in g_adds], dtype=np.bool_)
                cand_idx = np.flatnonzero(add_mask & (g_pmzs >= lo_all) & (g_pmzs <= hi_all))
                if len(cand_idx) == 0:
                    continue
                cp = g_pmzs[cand_idx]
                il = np.searchsorted(win_arr, cp - pmz_tol, "left")
                ir = np.searchsorted(win_arr, cp + pmz_tol, "right")
                keep_idx = cand_idx[ir > il]
                if len(keep_idx) == 0:
                    continue
                rlist = ref_lists_by_add.setdefault(add, [])
                for row_i in keep_idx.tolist():
                    ik = g_iks[row_i]
                    smi = g_smis[row_i]
                    if not ik or not smi:
                        continue
                    rk = ik_to_key.get(ik) or canon_cache.get(ik, ik)
                    rpmz = float(g_pmzs[row_i])
                    m_row = np.asarray(gmz[row_i], dtype=np.float64)
                    i_row = np.asarray(gin[row_i], dtype=np.float64)
                    nz = (m_row > 0.0) & (i_row > 0.0)
                    if int(nz.sum()) < 2:
                        continue
                    prep = _prep_subspec(m_row[nz], i_row[nz], rpmz - 0.5)
                    if prep is None:
                        continue
                    rlist.append((rpmz, rk, ik, smi_by_key.get(rk, smi), prep[0], prep[1]))
        mb_path = DEFAULT_MASSBANK_PATH
        if mb_path.is_file():
            mb_df = (
                pl.scan_parquet(mb_path)
                .select(["inchikey", "smiles", "adduct", "ms_type", "precursor_mz", "mzs", "intensities"])
                .filter(
                    (pl.col("ms_type") == "MS2")
                    & pl.col("adduct").is_in(adds_needed)
                    & (pl.col("precursor_mz") >= lo_all)
                    & (pl.col("precursor_mz") <= hi_all)
                )
                .collect()
            )
            for add in adds_needed:
                win_arr = np.sort(np.asarray(target_windows[add], dtype=np.float64))
                sub = mb_df.filter(pl.col("adduct") == add)
                if sub.height == 0:
                    continue
                pmzs = sub["precursor_mz"].to_numpy().astype(np.float64)
                il = np.searchsorted(win_arr, pmzs - pmz_tol, "left")
                ir = np.searchsorted(win_arr, pmzs + pmz_tol, "right")
                keep_rows = np.flatnonzero(ir > il)
                if len(keep_rows) == 0:
                    continue
                sub = sub[keep_rows.tolist()]
                rlist = ref_lists_by_add.setdefault(add, [])
                for r in sub.iter_rows(named=True):
                    ik = str(r["inchikey"] or "")[:14]
                    smi = str(r["smiles"] or "")
                    if not ik or not smi:
                        continue
                    rk = ik_to_key.get(ik) or canon_cache.get(ik, ik)
                    rpmz = float(r["precursor_mz"])
                    prep = _prep_subspec(
                        np.asarray(r["mzs"] or [], dtype=np.float64),
                        np.asarray(r["intensities"] or [], dtype=np.float64),
                        rpmz - 0.5,
                    )
                    if prep is None:
                        continue
                    rlist.append((rpmz, rk, ik, smi_by_key.get(rk, smi), prep[0], prep[1]))

    by_add_ref: dict[str, tuple[np.ndarray, list[tuple[str, str, str, np.ndarray, np.ndarray]]]] = {}
    for add, ref_list in ref_lists_by_add.items():
        if ref_list:
            ref_list.sort(key=lambda x: x[0])
            by_add_ref[add] = (
                np.array([x[0] for x in ref_list], dtype=np.float64),
                [(x[1], x[2], x[3], x[4], x[5]) for x in ref_list],
            )

    hits_by_mid: dict[str, dict[tuple[str, str, str], tuple[str, float]]] = {}
    for mid, p_role, p_form, add, ag_pmz, qm, qi in queries:
        bucket = by_add_ref.get(add)
        if bucket is None:
            continue
        ref_pmzs, ref_items = bucket
        eff_pmz_tol = max(pmz_tol, 20e-6 * ag_pmz)
        lo = int(np.searchsorted(ref_pmzs, ag_pmz - eff_pmz_tol, "left"))
        hi = int(np.searchsorted(ref_pmzs, ag_pmz + eff_pmz_tol, "right"))
        if hi <= lo:
            continue
        excl = exclude_by_mid.get(mid, set())
        per_nl: dict[str, tuple[str, float]] = {}
        for j in range(lo, hi):
            rk, ik, smi, rm, ri = ref_items[j]
            if rk in excl or ik in excl:
                continue
            sim = float(_sqrt_cosine(qm, qi, rm, ri, peak_tol))
            if sim < min_sim:
                continue
            prev = per_nl.get(rk)
            if prev is None or sim > prev[1]:
                per_nl[rk] = (smi, sim)
        if not per_nl:
            continue
        ranked_nl = sorted(per_nl.items(), key=lambda kv: -kv[1][1])[:top_k_per_nl]
        dm = hits_by_mid.setdefault(mid, {})
        for rk, (smi, sim) in ranked_nl:
            pk = (rk, p_role, p_form)
            prev = dm.get(pk)
            if prev is None or sim > prev[1]:
                dm[pk] = (smi, sim)

    for mid, dm in hits_by_mid.items():
        ranked = sorted(dm.items(), key=lambda kv: -kv[1][1])[:top_k_total]
        out[mid] = [(rk, smi, p_role, p_form, sim) for (rk, p_role, p_form), (smi, sim) in ranked]
    return out


def search_blind_fragment_cores(
    q_scans_by_mid: dict[str, list[dict]],
    exclude_by_mid: dict[str, set[str]],
    *,
    analog_index: object,
    removed_rows: np.ndarray | None = None,
    min_inten: float = 0.05,
    pmz_tol: float = 0.02,
    peak_tol: float = 0.015,
    min_sim: float = 0.30,
    top_k_peaks: int = 10,
    top_k_total: int = 8,
) -> dict[str, list[tuple[str, str, str, str, float]]]:
    out: dict[str, list[tuple[str, str, str, str, float]]] = {m: [] for m in q_scans_by_mid}
    if analog_index is None:
        return out
    pms3_idx = analog_index if isinstance(analog_index, AnalogPseudoMS3Index) else AnalogPseudoMS3Index(analog_index)
    rem_row_set = (
        {int(r) for r in np.asarray(removed_rows, dtype=np.int64).tolist()}
        if (removed_rows is not None and len(removed_rows) > 0)
        else None
    )
    prep_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray] | None] = {}
    for mid, scans in q_scans_by_mid.items():
        if not scans:
            continue
        peaks_by_add: dict[str, list[tuple[float, float, np.ndarray, np.ndarray]]] = {}
        for sc in scans:
            pmz = float(sc.get("precursor_mz", float("nan")))
            add_raw = str(sc.get("adduct") or "")
            mzs_raw = sc.get("mz")
            ins_raw = sc.get("intensity")
            if not add_raw or not np.isfinite(pmz) or mzs_raw is None or ins_raw is None:
                continue
            mzs = np.asarray(mzs_raw, dtype=np.float64)
            ins = np.asarray(ins_raw, dtype=np.float64)
            if len(mzs) != len(ins):
                nm = min(len(mzs), len(ins))
                mzs, ins = mzs[:nm], ins[:nm]
            if len(mzs) < 3:
                continue
            cand_p = np.flatnonzero((mzs >= 90.0) & (mzs <= pmz - 25.0) & (ins >= min_inten))
            if len(cand_p) == 0:
                continue
            ord_p = cand_p[np.argsort(-ins[cand_p])][:top_k_peaks]
            add = normalize_adduct_alias(add_raw) or add_raw
            cand_adds = [(add, 0.0), *_CROSS_ADDUCT_SHIFTS.get(add, ())]
            for pi in ord_p.tolist():
                fmz = float(mzs[pi])
                if int((mzs <= fmz - 0.5).sum()) < 2:
                    continue
                prep = _prep_subspec(mzs, ins, fmz - 0.5)
                if prep is None:
                    continue
                for ref_add, add_sh in cand_adds:
                    ag_pmz = fmz - add_sh
                    if ag_pmz < 90.0:
                        continue
                    peaks_by_add.setdefault(ref_add, []).append((float(ins[pi]), ag_pmz, prep[0], prep[1]))
        if not peaks_by_add:
            continue
        excl = exclude_by_mid.get(mid, set())
        per_rk: dict[str, tuple[str, float]] = {}
        for ref_add, plist in peaks_by_add.items():
            bucket = pms3_idx.by_add.get(ref_add)
            if bucket is None:
                continue
            ref_pmzs, ref_pols, ref_idxs = bucket
            plist.sort(key=lambda x: -x[0])
            used_mz: list[float] = []
            for _inten, ag_pmz, qm, qi in plist:
                if any(abs(ag_pmz - u) < 0.02 for u in used_mz):
                    continue
                used_mz.append(ag_pmz)
                if len(used_mz) > 12:
                    break
                eff_tol = max(pmz_tol, 20e-6 * ag_pmz)
                lo = int(np.searchsorted(ref_pmzs, ag_pmz - eff_tol, "left"))
                hi = int(np.searchsorted(ref_pmzs, ag_pmz + eff_tol, "right"))
                for j in range(lo, hi):
                    pol_j = int(ref_pols[j])
                    rj = int(ref_idxs[j])
                    pidx = pms3_idx.by_pol[pol_j]
                    if rem_row_set is not None and int(pidx.row_ids[rj]) in rem_row_set:
                        continue
                    rk = str(pidx.keys[rj])
                    ik = str(pidx.ik14s[rj])
                    if rk in excl or ik in excl:
                        continue
                    smi = pms3_idx.ref_smiles.get(rk) or pms3_idx.ref_smiles.get(ik, "")
                    if not smi:
                        continue
                    ck = (pol_j, rj)
                    if ck in prep_cache:
                        prep_r = prep_cache[ck]
                    else:
                        a = int(pidx.off[rj])
                        b = int(pidx.off[rj + 1])
                        prep_r = _prep_subspec(
                            np.asarray(pidx.mz[a:b], dtype=np.float64),
                            np.asarray(pidx.inten[a:b], dtype=np.float64),
                            float(ref_pmzs[j]) - 0.5,
                        )
                        prep_cache[ck] = prep_r
                    if prep_r is None:
                        continue
                    sim = float(_sqrt_cosine(qm, qi, prep_r[0], prep_r[1], peak_tol))
                    if sim < min_sim:
                        continue
                    if excl and _cached_metric_key(smi) in excl:
                        continue
                    prev = per_rk.get(rk)
                    if prev is None or sim > prev[1]:
                        per_rk[rk] = (smi, sim)
        if per_rk:
            ranked = sorted(per_rk.items(), key=lambda kv: -kv[1][1])[:top_k_total]
            out[mid] = [(rk, smi, "blind_frag", "", sim) for rk, (smi, sim) in ranked]
    return out


def couple_targeted_cores(
    core_tuples: list[tuple[str, str, str, float]],
    bank: dict[tuple[str, str], list[tuple[str, int, int]]],
    *,
    max_out: int = 128,
    max_per_core: int = 8,
    max_partners: int = 3,
    max_sites: int = 6,
) -> list[tuple[str, str, str, float]]:
    seen_smi: set[str] = set()
    out: list[tuple[str, str, str, float]] = []
    for core_smi, p_role, p_form, p_sim in core_tuples:
        if not core_smi or len(core_smi) > 320 or p_role == "blind_frag":
            continue
        if p_role.startswith("edit:"):
            ed = analog_edits._EDIT_BY_NAME.get(p_form)
            if ed is None:
                continue
            emitted_e = 0
            for prod in sorted(analog_edits.apply_extended_edit(core_smi, ed)):
                if prod and prod not in seen_smi:
                    seen_smi.add(prod)
                    out.append((prod, core_smi, f"pms3:{p_form}", float(p_sim)))
                    emitted_e += 1
                    if emitted_e >= max_per_core or len(out) >= max_out:
                        break
            if len(out) >= max_out:
                break
            continue
        if p_role.startswith("comp:") and "+" in p_form:
            r_pair = p_role[5:].split("+", 1)
            f_pair = p_form.split("+", 1)
            if len(r_pair) != 2 or len(f_pair) != 2:
                continue
            r1, r2 = r_pair
            f1, f2 = f_pair
            step1 = couple_targeted_cores(
                [(core_smi, r1, f1, p_sim)],
                bank,
                max_out=8,
                max_per_core=8,
                max_partners=2,
                max_sites=5,
            )
            emitted_c = 0
            for mid_smi, _cs, _tg, _ps in step1:
                step2 = couple_targeted_cores(
                    [(mid_smi, r2, f2, p_sim)],
                    bank,
                    max_out=8,
                    max_per_core=8,
                    max_partners=2,
                    max_sites=6,
                )
                for prod, _ms, _t2, _p2 in step2:
                    if prod and prod not in seen_smi:
                        seen_smi.add(prod)
                        out.append((prod, core_smi, f"pms3:comp:{p_form}", float(p_sim)))
                        emitted_c += 1
                        if emitted_c >= max_per_core or len(out) >= max_out:
                            break
                if emitted_c >= max_per_core or len(out) >= max_out:
                    break
            if len(out) >= max_out:
                break
            continue
        partners = bank.get((p_role, p_form), ())[:max_partners]
        if not partners:
            continue
        role_pairs = _PARTNER_TO_SEED_ROLES.get(p_role, ())
        if not role_pairs:
            continue
        emitted = 0
        for seed_role, kind in role_pairs:
            sites = gen_couple.role_sites(core_smi, seed_role)
            if not sites:
                continue
            for p_smi, p_site, _ in partners:
                for s_site in sites[:max_sites]:
                    if seed_role in ("acid", "glycosyl"):
                        prod = gen_couple.couple(core_smi, s_site, p_smi, p_site)
                    else:
                        prod = gen_couple.couple(p_smi, p_site, core_smi, s_site)
                    if prod and prod not in seen_smi:
                        seen_smi.add(prod)
                        out.append((prod, core_smi, f"pms3:{kind}:{p_form}", float(p_sim)))
                        emitted += 1
                        if emitted >= max_per_core or len(out) >= max_out:
                            break
                if emitted >= max_per_core or len(out) >= max_out:
                    break
            if emitted >= max_per_core or len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    return out


def build_pseudo_ms3_query_df(
    q_df: pl.DataFrame,
    nl_by_mid: dict[str, tuple[str, str, float]],
) -> pl.DataFrame:
    rows: list[dict] = []
    for row in q_df.iter_rows(named=True):
        mid = str(row["molecule_id"])
        info = nl_by_mid.get(mid)
        if info is None:
            continue
        _p_role, _p_form, nl_m = info
        pmz = float(row["precursor_mz"]) if row["precursor_mz"] is not None else float("nan")
        if not np.isfinite(pmz):
            continue
        ag_pmz = pmz - nl_m
        if ag_pmz < 70.0:
            continue
        mzs = row["ms2_mzs"] or []
        ins = row["ms2_normalized_intensities"] or []
        km: list[float] = []
        ki: list[float] = []
        for m_v, i_v in zip(mzs, ins, strict=False):
            mf = float(m_v)
            if mf <= ag_pmz + 0.5:
                km.append(mf)
                ki.append(float(i_v))
        if not km:
            continue
        mx = max(ki)
        if mx > 0.0:
            ki = [v / mx for v in ki]
        r2 = dict(row)
        r2["precursor_mz"] = ag_pmz
        r2["ms2_mzs"] = km
        r2["ms2_normalized_intensities"] = ki
        rows.append(r2)
    if not rows:
        return q_df.head(0)
    return pl.DataFrame(rows, schema=q_df.schema)


def partner_formula_vec(fstr: str) -> np.ndarray | None:
    with contextlib.suppress(Exception):
        fv = np.asarray(formula_vector(parse_formula(fstr)), dtype=np.int16)
        if int(fv[0]) > 0:
            return fv
    return None


def smiles_formula_str(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return ""
    with contextlib.suppress(Exception):
        return str(rdMolDescriptors.CalcMolFormula(m))
    return ""
