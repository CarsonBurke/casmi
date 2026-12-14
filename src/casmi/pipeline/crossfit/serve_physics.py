from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.core.chem import (
    CANONICAL_ADDUCTS,
    ELECTRON,
    MONOISOTOPIC,
    PROTON,
    normalize_adduct_alias,
    parse_adduct,
)

_H_MASS = float(MONOISOTOPIC["H"])

DIMER_RE = re.compile(r"^\[[2-9]M")
PRIMARY_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))
CANONICAL_ADDUCT_SET = frozenset(CANONICAL_ADDUCTS)
POS_ALT_ADDUCTS = ("[M+H]+", "[M-H2O+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+")
NEG_ALT_ADDUCTS = ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+C2H4O2-H]-")
_POS_ALT_PARSED = tuple((a, parse_adduct(a)) for a in POS_ALT_ADDUCTS)
_NEG_ALT_PARSED = tuple((a, parse_adduct(a)) for a in NEG_ALT_ADDUCTS)
ISO_M2_BR_DA = 1.997953
ISO_M2_CL_DA = 1.997050
ISO_M2_HAL_DA = 1.99750
ISO_M1_C13_DA = 1.003355
SALT_HCL_DA = 35.976678
SALT_CL_DA = 34.968853


def is_multimer_adduct(adduct: str | None, parsed=None) -> bool:
    if parsed is not None and int(getattr(parsed, "n_mol", 1)) > 1:
        return True
    if not adduct:
        return False
    norm = normalize_adduct_alias(str(adduct))
    if DIMER_RE.match(norm):
        return True
    pa = parse_adduct(norm)
    return bool(pa is not None and int(pa.n_mol) > 1)


def weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(v) == 0:
        return float("nan")
    if len(v) == 1:
        return float(v[0])
    ord_i = np.argsort(v, kind="mergesort")
    vs = v[ord_i]
    ws = np.maximum(w[ord_i], 0.0)
    tot = float(ws.sum())
    if tot <= 0.0:
        return float(np.median(vs))
    cs = np.cumsum(ws)
    half = 0.5 * tot
    idx = int(np.searchsorted(cs, half, side="left"))
    if idx >= len(vs):
        return float(vs[-1])
    if abs(cs[idx] - half) <= 1e-12 and idx + 1 < len(vs):
        return 0.5 * (float(vs[idx]) + float(vs[idx + 1]))
    return float(vs[idx])


def _scan_polarity(mode_val, add_val, parsed=None) -> int:
    if mode_val is not None:
        low = str(mode_val).strip().lower()
        if low.startswith("pos") or low == "+":
            return 1
        if low.startswith("neg") or low == "-":
            return -1
    if parsed is not None and int(parsed.charge) != 0:
        return 1 if int(parsed.charge) > 0 else -1
    if add_val:
        s = normalize_adduct_alias(str(add_val))
        if s.endswith("+"):
            return 1
        if s.endswith("-"):
            return -1
    return 0


def _adduct_weight(norm_add: str, parsed, n_peaks: int) -> float:
    if norm_add in PRIMARY_ADDUCTS:
        base = 2.0
    elif norm_add in CANONICAL_ADDUCT_SET:
        base = 1.5
    elif parsed is not None and int(parsed.n_mol) > 1:
        base = 1.0
    elif parsed is not None:
        base = 1.25
    else:
        base = 0.5
    pk_bonus = 1.0 + 0.1 * min(max(int(n_peaks), 0), 50) / 50.0
    return base * pk_bonus


def _charged_alt_masses(
    base_mass: float,
    norm_adds: list[str],
    *,
    max_alt: int,
    existing: list[float] | None = None,
    cluster_ppm: float = 15.0,
) -> list[float]:
    if max_alt <= 0 or not math.isfinite(base_mass):
        return []
    out: list[float] = []
    cur = list(existing) if existing else []
    cands: list[float] = []
    if any(na == "[M]+" for na in norm_adds) and base_mass > _H_MASS:
        cands.append(float(base_mass - _H_MASS))
    if any(na == "[M]-" for na in norm_adds):
        cands.append(float(base_mass + _H_MASS))
    for cm in cands:
        if len(cur) + len(out) >= max_alt:
            break
        if abs(cm - base_mass) / max(base_mass, 1.0) * 1.0e6 <= cluster_ppm:
            continue
        if any(abs(cm - am) / max(am, 1.0) * 1.0e6 <= cluster_ppm for am in cur + out):
            continue
        out.append(cm)
    return out


def reconcile_bag_neutral_mass(
    pmzs: list[float | None],
    adducts: list[str | None],
    modes: list[str | None],
    n_peaks: list[int] | None = None,
    *,
    cluster_ppm: float = 15.0,
    max_alt: int = 2,
) -> tuple[float, list[float], list[str | None]]:
    n = len(pmzs)
    reconciled_adds: list[str | None] = [None] * n
    valid_idx: list[int] = []
    nms: list[float] = []
    wts: list[float] = []
    pols: list[int] = []
    mults: list[bool] = []
    pvals: list[float] = []
    norm_adds: list[str] = []

    for i in range(n):
        p_raw = pmzs[i]
        if p_raw is None:
            continue
        try:
            pf = float(p_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pf) or pf <= 0.0:
            continue
        add_raw = adducts[i]
        mode_raw = modes[i]
        pol_meta = _scan_polarity(mode_raw, add_raw)
        default_add = "[M-H]-" if pol_meta < 0 else "[M+H]+"
        add_str = str(add_raw or default_add)
        norm_add = normalize_adduct_alias(add_str) or default_add
        pa = parse_adduct(norm_add)
        pol = _scan_polarity(mode_raw, norm_add, pa)
        is_m = is_multimer_adduct(norm_add, pa)
        nm = float(pa.neutral_mass(pf)) if pa is not None else (pf + PROTON if pol < 0 else pf - PROTON)
        if not math.isfinite(nm) or nm <= 0.0:
            continue
        npk = int(n_peaks[i]) if (n_peaks is not None and i < len(n_peaks)) else 0
        valid_idx.append(i)
        nms.append(nm)
        wts.append(_adduct_weight(norm_add, pa, npk))
        pols.append(pol)
        mults.append(is_m)
        pvals.append(pf)
        norm_adds.append(norm_add)

    if not valid_idx:
        return float("nan"), [], reconciled_adds
    if len(valid_idx) == 1:
        m0_single = float(nms[0])
        alts_s = _charged_alt_masses(m0_single, norm_adds, max_alt=max_alt, cluster_ppm=cluster_ppm)
        return m0_single, alts_s, reconciled_adds

    nm_arr = np.asarray(nms, dtype=np.float64)
    wt_arr = np.asarray(wts, dtype=np.float64)
    med0 = weighted_median(nm_arr, wt_arr)
    spread_ppm = (float(nm_arr.max()) - float(nm_arr.min())) / max(med0, 1.0) * 1.0e6
    if spread_ppm <= cluster_ppm:
        alts_u = _charged_alt_masses(med0, norm_adds, max_alt=max_alt, cluster_ppm=cluster_ppm)
        return med0, alts_u, reconciled_adds

    unassigned = list(range(len(valid_idx)))
    clusters: list[tuple[float, float, list[int]]] = []
    while unassigned:
        best_seed = unassigned[0]
        best_score = -1.0
        for u in unassigned:
            mu = float(nm_arr[u])
            tol_da = max(mu, 1.0) * cluster_ppm * 1.0e-6
            sc = sum(float(wt_arr[v]) for v in unassigned if abs(float(nm_arr[v]) - mu) <= tol_da)
            if sc > best_score:
                best_score = sc
                best_seed = u
        seed_m = float(nm_arr[best_seed])
        tol_da = max(seed_m, 1.0) * cluster_ppm * 1.0e-6
        members = [v for v in unassigned if abs(float(nm_arr[v]) - seed_m) <= tol_da]
        c_mass = weighted_median(nm_arr[members], wt_arr[members])
        tol_c = max(c_mass, 1.0) * cluster_ppm * 1.0e-6
        members = [v for v in unassigned if abs(float(nm_arr[v]) - c_mass) <= tol_c]
        c_mass = weighted_median(nm_arr[members], wt_arr[members])
        c_wt = float(wt_arr[members].sum())
        clusters.append((c_mass, c_wt, members))
        m_set = set(members)
        unassigned = [v for v in unassigned if v not in m_set]

    n_cl = len(clusters)
    eff_scores = [c[1] for c in clusters]
    cl_reconcile: list[dict[int, str]] = [{} for _ in range(n_cl)]
    for ci, (c_mass, _c_wt, members) in enumerate(clusters):
        m_set = set(members)
        tol_c = max(c_mass, 1.0) * cluster_ppm * 1.0e-6
        for v in range(len(valid_idx)):
            if v in m_set or mults[v]:
                continue
            alts = _POS_ALT_PARSED if pols[v] > 0 else (_NEG_ALT_PARSED if pols[v] < 0 else ())
            best_alt_name: str | None = None
            best_alt_err = tol_c + 1.0
            for alt_name, alt_pa in alts:
                if alt_pa is None:
                    continue
                alt_nm = float(alt_pa.neutral_mass(pvals[v]))
                err = abs(alt_nm - c_mass)
                if err <= tol_c and err < best_alt_err:
                    best_alt_err = err
                    best_alt_name = alt_name
            if best_alt_name is not None:
                eff_scores[ci] += 0.75 * float(wt_arr[v])
                cl_reconcile[ci][v] = best_alt_name

    order_cl = sorted(
        range(n_cl),
        key=lambda ci: (-eff_scores[ci], -clusters[ci][1], abs(clusters[ci][0] - med0)),
    )
    win_ci = order_cl[0]
    primary_mass = float(clusters[win_ci][0])
    primary_direct_wt = float(clusters[win_ci][1])
    for v, alt_name in cl_reconcile[win_ci].items():
        reconciled_adds[valid_idx[v]] = alt_name

    alt_masses: list[float] = []
    if max_alt > 0:
        for ci in order_cl[1:]:
            if len(alt_masses) >= max_alt:
                break
            cm, cwt, members = clusters[ci]
            if abs(cm - primary_mass) / max(primary_mass, 1.0) * 1.0e6 <= cluster_ppm:
                continue
            if any(abs(cm - am) / max(am, 1.0) * 1.0e6 <= cluster_ppm for am in alt_masses):
                continue
            has_unreconciled = any(v not in cl_reconcile[win_ci] for v in members)
            if has_unreconciled and cwt >= 0.4 * primary_direct_wt:
                alt_masses.append(float(cm))
        win_adds = [norm_adds[v] for v in clusters[win_ci][2]]
        alt_masses.extend(
            _charged_alt_masses(
                primary_mass,
                win_adds,
                max_alt=max_alt,
                existing=alt_masses,
                cluster_ppm=cluster_ppm,
            )
        )

    return primary_mass, alt_masses, reconciled_adds


def can_reconcile_scan_to_mass(
    pmz: float,
    adduct: str | None,
    mode: str | None,
    target_mass: float,
    *,
    tol_ppm: float = 50.0,
) -> bool:
    if not (math.isfinite(pmz) and pmz > 0.0 and math.isfinite(target_mass) and target_mass > 0.0):
        return False
    pol_meta = _scan_polarity(mode, adduct)
    default_add = "[M-H]-" if pol_meta < 0 else "[M+H]+"
    norm_add = normalize_adduct_alias(str(adduct or default_add)) or default_add
    pa = parse_adduct(norm_add)
    pol = _scan_polarity(mode, norm_add, pa)
    nm = float(pa.neutral_mass(pmz)) if pa is not None else (pmz + PROTON if pol < 0 else pmz - PROTON)
    tol_da = max(target_mass, 1.0) * tol_ppm * 1.0e-6
    if math.isfinite(nm) and abs(nm - target_mass) <= tol_da:
        return True
    if not is_multimer_adduct(norm_add, pa):
        alts = _POS_ALT_PARSED if pol > 0 else (_NEG_ALT_PARSED if pol < 0 else ())
        for _alt_name, alt_pa in alts:
            if alt_pa is None:
                continue
            alt_nm = float(alt_pa.neutral_mass(pmz))
            if math.isfinite(alt_nm) and abs(alt_nm - target_mass) <= tol_da:
                return True
    return False


@dataclass(frozen=True)
class InstrumentCalibration:
    e_shift_pos_da: float = 0.0
    e_shift_neg_da: float = 0.0
    prec_ppm: float = 0.0
    ms2_ppm: float = 0.0
    prec_ppm_pos: float | None = None
    prec_ppm_neg: float | None = None
    ms2_ppm_pos: float | None = None
    ms2_ppm_neg: float | None = None
    support_c1: int = 0
    support_c1_pos: int = 0
    support_c1_neg: int = 0
    support_dualpol: int = 0
    support_pmz_ms2: int = 0
    source: str = "none"

    def eff_prec_ppm(self, pol: int) -> float:
        if pol > 0 and self.prec_ppm_pos is not None:
            return float(self.prec_ppm_pos)
        if pol < 0 and self.prec_ppm_neg is not None:
            return float(self.prec_ppm_neg)
        return float(self.prec_ppm)

    def eff_ms2_ppm(self, pol: int) -> float:
        if pol > 0 and self.ms2_ppm_pos is not None:
            return float(self.ms2_ppm_pos)
        if pol < 0 and self.ms2_ppm_neg is not None:
            return float(self.ms2_ppm_neg)
        return float(self.ms2_ppm)

    def is_noop(self) -> bool:
        return (
            self.e_shift_pos_da == 0.0
            and self.e_shift_neg_da == 0.0
            and self.prec_ppm == 0.0
            and self.ms2_ppm == 0.0
            and (self.prec_ppm_pos is None or self.prec_ppm_pos == 0.0)
            and (self.prec_ppm_neg is None or self.prec_ppm_neg == 0.0)
            and (self.ms2_ppm_pos is None or self.ms2_ppm_pos == 0.0)
            and (self.ms2_ppm_neg is None or self.ms2_ppm_neg == 0.0)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "e_shift_pos_da": round(float(self.e_shift_pos_da), 7),
            "e_shift_neg_da": round(float(self.e_shift_neg_da), 7),
            "prec_ppm": round(float(self.prec_ppm), 4),
            "prec_ppm_pos": round(self.eff_prec_ppm(1), 4),
            "prec_ppm_neg": round(self.eff_prec_ppm(-1), 4),
            "ms2_ppm": round(float(self.ms2_ppm), 4),
            "ms2_ppm_pos": round(self.eff_ms2_ppm(1), 4),
            "ms2_ppm_neg": round(self.eff_ms2_ppm(-1), 4),
            "support_c1": int(self.support_c1),
            "support_c1_pos": int(self.support_c1_pos),
            "support_c1_neg": int(self.support_c1_neg),
            "support_dualpol": int(self.support_dualpol),
            "support_pmz_ms2": int(self.support_pmz_ms2),
            "source": str(self.source),
        }


def _neutral_from_pmz(pmz: float, add_str: str | None, pol: int) -> float:
    default_add = "[M-H]-" if pol < 0 else "[M+H]+"
    norm = normalize_adduct_alias(str(add_str or default_add)) or default_add
    pa = parse_adduct(norm)
    if pa is not None:
        return float(pa.neutral_mass(pmz))
    return pmz + PROTON if pol < 0 else pmz - PROTON


def ion_mz_from_neutral(nm: float, add_str: str | None, pol: int) -> float:
    default_add = "[M-H]-" if pol < 0 else "[M+H]+"
    norm = normalize_adduct_alias(str(add_str or default_add)) or default_add
    pa = parse_adduct(norm)
    if pa is not None:
        return float(pa.ion_mz(nm))
    return nm - PROTON if pol < 0 else nm + PROTON


_ion_mz_from_neutral = ion_mz_from_neutral


def collect_self_calibration_signals(
    df: pl.DataFrame,
    row_insts: list[str],
    scan_groups: list[list[int]],
) -> tuple[dict[str, list[float]], dict[str, list[float]], list[float], list[float]]:
    if df.height == 0:
        return {}, {}, [], []
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    mode_col = df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * df.height
    mzs_col = df["ms2_mzs"].to_list() if "ms2_mzs" in df.columns else [None] * df.height
    its_col = df["ms2_normalized_intensities"].to_list() if "ms2_normalized_intensities" in df.columns else [None] * df.height

    dp_by_inst: dict[str, list[float]] = {}
    dp_all: list[float] = []
    pm_by_inst: dict[str, list[float]] = {}
    pm_all: list[float] = []

    for grp in scan_groups:
        pos_by_i: dict[str, list[float]] = {}
        neg_by_i: dict[str, list[float]] = {}
        pm_mol_by_i: dict[str, list[float]] = {}
        for r in grp:
            p_raw = pmz_col[r]
            if p_raw is None:
                continue
            try:
                pf = float(p_raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(pf) or pf <= 0.0:
                continue
            g = row_insts[r]
            m_raw = mzs_col[r]
            i_raw = its_col[r]
            if m_raw is not None and i_raw is not None:
                ma = np.asarray(m_raw, dtype=np.float64).reshape(-1)
                ia = np.asarray(i_raw, dtype=np.float64).reshape(-1)
                k = min(len(ma), len(ia))
                if k > 0:
                    ma, ia = ma[:k], ia[:k]
                    tol = max(0.015, 30.0e-6 * pf)
                    ok = np.isfinite(ma) & np.isfinite(ia) & (ia >= 0.02) & (np.abs(ma - pf) <= tol)
                    if ok.any():
                        idx = np.flatnonzero(ok)
                        best = idx[int(np.argmax(ia[idx]))]
                        d_ppm = (pf - float(ma[best])) / pf * 1.0e6
                        if math.isfinite(d_ppm) and abs(d_ppm) <= 35.0:
                            pm_mol_by_i.setdefault(g, []).append(d_ppm)
            norm = normalize_adduct_alias(str(add_col[r] or ""))
            pa = parse_adduct(norm) if norm else None
            if pa is None or is_multimer_adduct(norm, pa) or abs(int(pa.charge)) != 1:
                continue
            pol = _scan_polarity(mode_col[r], norm, pa)
            if pol == 0 or (1 if int(pa.charge) > 0 else -1) != pol:
                continue
            nm = float(pa.neutral_mass(pf))
            if not math.isfinite(nm) or nm <= 0.0:
                continue
            if pol > 0:
                pos_by_i.setdefault(g, []).append(nm)
            else:
                neg_by_i.setdefault(g, []).append(nm)
        for g, vals in pm_mol_by_i.items():
            med_pm = float(np.median(vals))
            pm_all.append(med_pm)
            pm_by_inst.setdefault(g, []).append(med_pm)
        for g in set(pos_by_i.keys()) & set(neg_by_i.keys()):
            diff = float(np.median(pos_by_i[g])) - float(np.median(neg_by_i[g]))
            if math.isfinite(diff) and abs(diff) <= 0.005:
                dp_all.append(diff)
                dp_by_inst.setdefault(g, []).append(diff)

    return dp_by_inst, pm_by_inst, dp_all, pm_all


def _robust_ppm_line(
    mzs: np.ndarray,
    res_da: np.ndarray,
    mol_ids: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, int]:
    n = len(mzs)
    if n < 4:
        return 0.0, 1e9, 0.0, 1e9, 1e9, 0
    inv_m = 1.0e6 / mzs
    y_ppm = res_da / mzs * 1.0e6
    if mol_ids is None:
        mol_ids = np.arange(n, dtype=np.int64)
    uniq_m = np.unique(mol_ids)
    n_mol = len(uniq_m)
    if n_mol < 4 or float(np.std(inv_m)) < 150.0:
        return 0.0, 1e9, float(np.median(y_ppm)), 1e9, 1e9, n_mol

    keep = np.ones(n, dtype=np.bool_)
    for _ in range(3):
        xi = inv_m[keep]
        yi = y_ppm[keep]
        mi = mol_ids[keep]
        if len(np.unique(mi)) < 4 or float(np.std(xi)) < 150.0:
            return 0.0, 1e9, float(np.median(y_ppm)), 1e9, 1e9, len(np.unique(mi))
        _, inv_idx, counts = np.unique(mi, return_inverse=True, return_counts=True)
        w = 1.0 / counts[inv_idx].astype(np.float64)
        x_mat = np.column_stack([np.ones(len(xi), dtype=np.float64), xi])
        xw = x_mat * w[:, None]
        xtx = xw.T @ x_mat
        if abs(float(np.linalg.det(xtx))) < 1e-18:
            return 0.0, 1e9, float(np.median(yi)), 1e9, 1e9, len(np.unique(mi))
        coef = np.linalg.solve(xtx, xw.T @ yi)
        res = y_ppm - (coef[0] + coef[1] * inv_m)
        r_med = float(np.median(res))
        sig = max(1.4826 * float(np.median(np.abs(res - r_med))), 0.15)
        new_keep = np.abs(res - r_med) <= max(3.2 * sig, 1.5)
        if int(new_keep.sum()) >= 4 and len(np.unique(mol_ids[new_keep])) >= 4:
            keep = new_keep
        else:
            break

    xi = inv_m[keep]
    yi = y_ppm[keep]
    mi = mol_ids[keep]
    u_m, inv_idx, counts = np.unique(mi, return_inverse=True, return_counts=True)
    n_mol_in = len(u_m)
    if n_mol_in < 4 or float(np.std(xi)) < 150.0:
        return 0.0, 1e9, float(np.median(y_ppm)), 1e9, 1e9, n_mol_in
    w = 1.0 / counts[inv_idx].astype(np.float64)
    x_mat = np.column_stack([np.ones(len(xi), dtype=np.float64), xi])
    xw = x_mat * w[:, None]
    xtx = xw.T @ x_mat
    if abs(float(np.linalg.det(xtx))) < 1e-18:
        return 0.0, 1e9, float(np.median(yi)), 1e9, 1e9, n_mol_in
    coef = np.linalg.solve(xtx, xw.T @ yi)
    res = yi - x_mat @ coef
    xtx_inv = np.linalg.inv(xtx)
    dof = max(n_mol_in - 2, 1)
    rss_w = float(np.sum(w * res * res))
    sig_ols = math.sqrt(rss_w / dof)
    sig_mad = 1.4826 * float(np.median(np.abs(res - float(np.median(res)))))
    sig_eff = max(sig_ols, sig_mad, 0.12)
    cov_hom = xtx_inv * (sig_eff * sig_eff)
    meat = np.zeros((2, 2), dtype=np.float64)
    for j in range(n_mol_in):
        mask_j = inv_idx == j
        s_j = xw[mask_j].T @ res[mask_j]
        meat += np.outer(s_j, s_j)
    corr = float(n_mol_in) / float(max(n_mol_in - 2, 1))
    cov_cl = corr * (xtx_inv @ meat @ xtx_inv)
    se_b = math.sqrt(max(float(cov_hom[0, 0]), float(cov_cl[0, 0]), 1e-18))
    se_a = math.sqrt(max(float(cov_hom[1, 1]), float(cov_cl[1, 1]), 1e-18))
    return float(coef[1]), se_a, float(coef[0]), se_b, sig_eff, n_mol_in


def _t_crit_e_shift(dof: int) -> float:
    if dof <= 2:
        return 9.5
    if dof <= 4:
        return 6.8
    if dof <= 6:
        return 5.6
    if dof <= 10:
        return 4.8
    if dof <= 18:
        return 4.2
    if dof <= 30:
        return 3.9
    return 3.7


def _t_crit_ppm(dof: int) -> float:
    if dof <= 3:
        return 6.8
    if dof <= 5:
        return 5.0
    if dof <= 8:
        return 4.0
    if dof <= 14:
        return 3.4
    return 3.0


def _test_significant_ppm(vals: np.ndarray, *, ppm_deadzone: float, max_ppm: float, max_mad: float | None = None) -> float:
    n = len(vals)
    if n < 4:
        return 0.0
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    if max_mad is not None and mad > max_mad:
        return 0.0
    sd = float(np.std(vals, ddof=1)) if n <= 12 else 0.0
    spread = max(mad, sd, 0.25)
    se = 1.253 * spread / math.sqrt(float(n))
    if abs(med) >= ppm_deadzone and abs(med) / se >= _t_crit_ppm(n - 1):
        return float(np.clip(med, -max_ppm, max_ppm))
    return 0.0


def _fit_polarity_calibration(
    pol_matches: list[tuple[int, float, str | None, float, list[tuple[float, float]]]],
    *,
    e_policy: str,
    explicit_s: int,
    allow_ppm: bool,
    ppm_deadzone: float,
    max_ppm: float,
    pmz_ms2_diffs_ppm: list[float],
) -> tuple[int, float, float]:
    obs_l: list[float] = []
    exp_l: list[float] = []
    frags_l: list[list[tuple[float, float]]] = []
    for pol, pmz, add_s, rm, frags in pol_matches:
        exp_pmz = ion_mz_from_neutral(rm, add_s, pol)
        if not (math.isfinite(pmz) and pmz > 0.0 and math.isfinite(exp_pmz) and exp_pmz > 0.0):
            continue
        obs_l.append(pmz)
        exp_l.append(exp_pmz)
        frags_l.append(frags)

    n = len(obs_l)
    if n < 4:
        return explicit_s if e_policy == "true" else 0, 0.0, 0.0

    m = np.asarray(exp_l, dtype=np.float64)
    r = np.asarray(obs_l, dtype=np.float64) - m

    if e_policy == "true":
        s_win = explicit_s
    elif e_policy == "false":
        s_win = 0
    else:
        a_p, se_a_p, _b_p, _se_b_p, _sig_p, ni_p = _robust_ppm_line(m, r)
        fm_l: list[float] = []
        fr_l: list[float] = []
        fmid_l: list[int] = []
        for mid_i, fp in enumerate(frags_l):
            if len(fp) >= 2:
                for qmz, rmz in fp:
                    if rmz > 20.0 and math.isfinite(qmz) and math.isfinite(rmz) and abs(qmz - rmz) <= 0.02:
                        fm_l.append(rmz)
                        fr_l.append(qmz - rmz)
                        fmid_l.append(mid_i)
        has_ms2 = len(set(fmid_l)) >= 4
        if has_ms2:
            a_f, se_a_f, _b_f, _se_b_f, _sig_f, ni_f = _robust_ppm_line(
                np.asarray(fm_l, dtype=np.float64),
                np.asarray(fr_l, dtype=np.float64),
                np.asarray(fmid_l, dtype=np.int64),
            )
        else:
            a_f, se_a_f, ni_f = 0.0, 1e9, 0

        if has_ms2 and se_a_f < 1e8 and se_a_p < 1e8 and abs(a_p - a_f) <= 2.5 * math.hypot(se_a_p, se_a_f):
            w_p = 1.0 / (se_a_p * se_a_p)
            w_f = 1.0 / (se_a_f * se_a_f)
            a_hat = (w_p * a_p + w_f * a_f) / (w_p + w_f)
            se_a = 1.0 / math.sqrt(w_p + w_f)
            dof_eff = max(min(ni_p, ni_f) - 2, 1)
        elif se_a_p < 1e8:
            a_hat, se_a, dof_eff = a_p, se_a_p, max(ni_p - 2, 1)
        elif has_ms2 and se_a_f < 1e8:
            a_hat, se_a, dof_eff = a_f, se_a_f, max(ni_f - 2, 1)
        else:
            a_hat, se_a, dof_eff = 0.0, 1e9, 1

        s_win = 0
        z_crit = _t_crit_e_shift(dof_eff)
        if se_a < 1e8 and abs(a_hat) >= 0.34e-3 and abs(a_hat) / se_a >= z_crit:
            s_cand = 1 if a_hat > 0.0 else -1
            if abs(a_hat - float(s_cand) * ELECTRON) <= max(0.22e-3, 2.0 * se_a):
                ms2_veto = (
                    has_ms2
                    and se_a_f < 0.15e-3
                    and abs(a_f - float(s_cand) * ELECTRON) > max(0.30e-3, 3.0 * se_a_f)
                )
                if not ms2_veto:
                    s_win = s_cand

    prec_ppm = 0.0
    if allow_ppm:
        r_adj = r - float(s_win) * ELECTRON
        ppm_arr = r_adj / m * 1.0e6
        prec_ppm = _test_significant_ppm(ppm_arr, ppm_deadzone=ppm_deadzone, max_ppm=max_ppm)

    ms2_ppm = 0.0
    if allow_ppm:
        s_da = float(s_win) * ELECTRON
        mol_frag_ppms: list[float] = []
        for fp in frags_l:
            f_m: list[float] = []
            for qmz, rmz in fp:
                if rmz > 20.0:
                    ep_f = ((qmz - s_da) - rmz) / rmz * 1.0e6
                    if math.isfinite(ep_f) and abs(ep_f) <= 35.0:
                        f_m.append(ep_f)
            if len(f_m) >= 2:
                mol_frag_ppms.append(float(np.median(f_m)))
        if len(mol_frag_ppms) >= 5:
            ms2_ppm = _test_significant_ppm(
                np.asarray(mol_frag_ppms, dtype=np.float64),
                ppm_deadzone=ppm_deadzone,
                max_ppm=max_ppm,
                max_mad=7.5,
            )
        elif prec_ppm != 0.0 and len(pmz_ms2_diffs_ppm) >= 10:
            pm_med = float(np.median(pmz_ms2_diffs_ppm))
            est_ms2 = prec_ppm - pm_med
            if abs(est_ms2) >= ppm_deadzone:
                ms2_ppm = float(np.clip(est_ms2, -max_ppm, max_ppm))

    return s_win, prec_ppm, ms2_ppm


def fit_instrument_calibration(
    c1_matches: list[tuple[int, float, str | None, float, list[tuple[float, float]]]],
    dualpol_diffs_da: list[float],
    pmz_ms2_diffs_ppm: list[float],
    *,
    e_policy: str = "auto",
    ppm_policy: str = "auto",
    ppm_deadzone: float = 1.2,
    max_ppm: float = 30.0,
) -> InstrumentCalibration:
    n_c1 = len(c1_matches)
    pos_matches = [m for m in c1_matches if m[0] > 0]
    neg_matches = [m for m in c1_matches if m[0] < 0]
    n_pos = len(pos_matches)
    n_neg = len(neg_matches)
    n_dp = len(dualpol_diffs_da)
    n_pm = len(pmz_ms2_diffs_ppm)
    allow_ppm = ppm_policy == "auto"

    if n_c1 >= 5:
        sp, pp_pos, mp_pos = _fit_polarity_calibration(
            pos_matches,
            e_policy=e_policy,
            explicit_s=1,
            allow_ppm=allow_ppm,
            ppm_deadzone=ppm_deadzone,
            max_ppm=max_ppm,
            pmz_ms2_diffs_ppm=pmz_ms2_diffs_ppm,
        )
        sn, pp_neg, mp_neg = _fit_polarity_calibration(
            neg_matches,
            e_policy=e_policy,
            explicit_s=0,
            allow_ppm=allow_ppm,
            ppm_deadzone=ppm_deadzone,
            max_ppm=max_ppm,
            pmz_ms2_diffs_ppm=pmz_ms2_diffs_ppm,
        )

        if allow_ppm and n_pos < 4 and n_neg < 4:
            pooled_ppms: list[float] = []
            for pol, pmz, add_s, rm, _frags in c1_matches:
                exp_pmz = ion_mz_from_neutral(rm, add_s, pol)
                if math.isfinite(pmz) and pmz > 0.0 and math.isfinite(exp_pmz) and exp_pmz > 0.0:
                    s_da = (float(sp) * ELECTRON) if pol > 0 else ((float(sn) * ELECTRON) if pol < 0 else 0.0)
                    pooled_ppms.append(((pmz - s_da) - exp_pmz) / exp_pmz * 1.0e6)
            if len(pooled_ppms) >= 5:
                shared_pp = _test_significant_ppm(
                    np.asarray(pooled_ppms, dtype=np.float64),
                    ppm_deadzone=ppm_deadzone,
                    max_ppm=max_ppm,
                )
                if shared_pp != 0.0:
                    if n_pos > 0:
                        pp_pos = shared_pp
                    if n_neg > 0:
                        pp_neg = shared_pp

        if allow_ppm and mp_pos == 0.0 and mp_neg == 0.0:
            mol_frag_all: list[float] = []
            for pol, _pmz, _add_s, _rm, frags in c1_matches:
                s_da = (float(sp) * ELECTRON) if pol > 0 else ((float(sn) * ELECTRON) if pol < 0 else 0.0)
                f_m: list[float] = []
                for qmz, rmz in frags:
                    if rmz > 20.0:
                        ep_f = ((qmz - s_da) - rmz) / rmz * 1.0e6
                        if math.isfinite(ep_f) and abs(ep_f) <= 35.0:
                            f_m.append(ep_f)
                if len(f_m) >= 2:
                    mol_frag_all.append(float(np.median(f_m)))
            if len(mol_frag_all) >= 5:
                shared_ms2 = _test_significant_ppm(
                    np.asarray(mol_frag_all, dtype=np.float64),
                    ppm_deadzone=ppm_deadzone,
                    max_ppm=max_ppm,
                    max_mad=7.5,
                )
                if shared_ms2 != 0.0:
                    if n_pos > 0:
                        mp_pos = shared_ms2
                    if n_neg > 0:
                        mp_neg = shared_ms2

        active_pp = [v for v, c in ((pp_pos, n_pos), (pp_neg, n_neg)) if c >= 4 or (n_pos < 4 and n_neg < 4 and c > 0)]
        summary_pp = float(np.mean(active_pp)) if active_pp else 0.0
        active_mp = [v for v, c in ((mp_pos, n_pos), (mp_neg, n_neg)) if c >= 4 or (n_pos < 4 and n_neg < 4 and c > 0)]
        summary_mp = float(np.mean(active_mp)) if active_mp else 0.0

        has_e = (sp != 0) or (sn != 0)
        has_p = (pp_pos != 0.0) or (pp_neg != 0.0) or (mp_pos != 0.0) or (mp_neg != 0.0)
        if e_policy == "true":
            src = "c1_explicit_e"
        elif has_e and has_p:
            src = "c1_e_ppm"
        elif has_e:
            src = "c1_e"
        elif has_p:
            src = "c1_ppm"
        else:
            src = "c1_clean"

        return InstrumentCalibration(
            e_shift_pos_da=float(sp) * ELECTRON,
            e_shift_neg_da=float(sn) * ELECTRON,
            prec_ppm=summary_pp,
            ms2_ppm=summary_mp,
            prec_ppm_pos=float(pp_pos),
            prec_ppm_neg=float(pp_neg),
            ms2_ppm_pos=float(mp_pos),
            ms2_ppm_neg=float(mp_neg),
            support_c1=n_c1,
            support_c1_pos=n_pos,
            support_c1_neg=n_neg,
            support_dualpol=n_dp,
            support_pmz_ms2=n_pm,
            source=src,
        )

    win_sp = 1 if e_policy == "true" else 0
    win_sn = 0
    src_parts: list[str] = []

    if e_policy == "auto" and n_dp >= 5:
        dp_arr = np.asarray(dualpol_diffs_da, dtype=np.float64)
        dp_med = float(np.median(dp_arr))
        dp_mad = 1.4826 * float(np.median(np.abs(dp_arr - dp_med)))
        se_dp = 1.253 * max(dp_mad, 5e-5) / math.sqrt(float(n_dp))
        if dp_mad <= 2.2e-4 and abs(dp_med) / se_dp >= 5.0:
            if abs(dp_med - 2.0 * ELECTRON) <= 1.8e-4:
                win_sp, win_sn = 1, -1
                src_parts.append("dualpol_e")
            elif abs(dp_med + 2.0 * ELECTRON) <= 1.8e-4:
                win_sp, win_sn = -1, 1
                src_parts.append("dualpol_e")

    return InstrumentCalibration(
        e_shift_pos_da=float(win_sp) * ELECTRON,
        e_shift_neg_da=float(win_sn) * ELECTRON,
        prec_ppm=0.0,
        ms2_ppm=0.0,
        prec_ppm_pos=0.0,
        prec_ppm_neg=0.0,
        ms2_ppm_pos=0.0,
        ms2_ppm_neg=0.0,
        support_c1=n_c1,
        support_c1_pos=n_pos,
        support_c1_neg=n_neg,
        support_dualpol=n_dp,
        support_pmz_ms2=n_pm,
        source="+".join(src_parts) if src_parts else ("explicit_e" if e_policy == "true" else "none"),
    )


def estimate_stage1_mode_ppm(
    residuals_ppm: list[float],
    *,
    min_bags: int = 15,
    min_ppm: float = 2.0,
    max_ppm: float = 14.0,
    band_ppm: float = 2.0,
    min_inlier_frac: float = 0.40,
) -> float:
    arr = np.asarray([x for x in residuals_ppm if math.isfinite(x) and abs(x) <= 20.0], dtype=np.float64)
    if len(arr) < min_bags:
        return 0.0
    best_center = 0.0
    best_cnt = 0
    for x in arr.tolist():
        cnt = int(np.count_nonzero(np.abs(arr - x) <= band_ppm))
        if cnt > best_cnt:
            best_cnt = cnt
            best_center = x
    if best_cnt < max(min_bags // 2, int(math.ceil(min_inlier_frac * len(arr)))):
        return 0.0
    inliers = arr[np.abs(arr - best_center) <= band_ppm]
    med = float(np.median(inliers))
    if abs(med) < min_ppm or abs(med) > max_ppm:
        return 0.0
    return med


def apply_calibration_to_dataframe(
    df: pl.DataFrame,
    row_insts: list[str],
    cal_by_inst: dict[str, InstrumentCalibration],
) -> pl.DataFrame:
    if df.is_empty() or all(c.is_noop() for c in cal_by_inst.values()):
        return df
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    mode_col = df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * df.height
    has_ms2 = "ms2_mzs" in df.columns
    ms2_col = df["ms2_mzs"].to_list() if has_ms2 else None

    new_pmz: list[float | None] = []
    new_ms2: list[list[float] | None] = []

    for i in range(df.height):
        cal = cal_by_inst.get(row_insts[i])
        p_raw = pmz_col[i]
        m_raw = ms2_col[i] if (has_ms2 and ms2_col is not None) else None
        if cal is None or cal.is_noop():
            new_pmz.append(None if p_raw is None else float(p_raw))
            if has_ms2:
                new_ms2.append(None if m_raw is None else list(m_raw))
            continue
        pol = _scan_polarity(mode_col[i], add_col[i])
        e_da = cal.e_shift_pos_da if pol > 0 else (cal.e_shift_neg_da if pol < 0 else 0.0)
        p_ppm = cal.eff_prec_ppm(pol)
        m_ppm = cal.eff_ms2_ppm(pol)
        p_scale = 1.0 + p_ppm * 1.0e-6
        m_scale = 1.0 + m_ppm * 1.0e-6
        if p_raw is None:
            new_pmz.append(None)
        else:
            pf = float(p_raw)
            if math.isfinite(pf) and pf > 0.0:
                pv = (pf - e_da) / p_scale
                new_pmz.append(pv if pv > 0.0 else pf)
            else:
                new_pmz.append(pf)
        if has_ms2:
            if m_raw is None:
                new_ms2.append(None)
            elif e_da == 0.0 and m_ppm == 0.0:
                new_ms2.append(list(m_raw))
            else:
                out_m: list[float] = []
                for x in m_raw:
                    if x is None:
                        out_m.append(float("nan"))
                    else:
                        xf = float(x)
                        if math.isfinite(xf) and xf > 0.0:
                            xv = (xf - e_da) / m_scale
                            out_m.append(xv if xv > 0.0 else xf)
                        else:
                            out_m.append(xf)
                new_ms2.append(out_m)

    cols = [pl.Series("precursor_mz", new_pmz, dtype=pl.Float64)]
    if has_ms2:
        cols.append(pl.Series("ms2_mzs", new_ms2, dtype=pl.List(pl.Float64)))
    return df.with_columns(cols)


def detect_isotope_precursor_hints(
    pmzs: list[float | None],
    mzs_list: list,
    its_list: list,
    primary_mass: float,
) -> tuple[bool, bool]:
    has_m2 = False
    has_m1 = False
    check_m1 = math.isfinite(primary_mass) and primary_mass >= 600.0
    for p_raw, m_raw, i_raw in zip(pmzs, mzs_list, its_list, strict=True):
        if p_raw is None or m_raw is None or i_raw is None:
            continue
        try:
            pf = float(p_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pf) or pf <= 0.0:
            continue
        ma = np.asarray(m_raw, dtype=np.float64).reshape(-1)
        ia = np.asarray(i_raw, dtype=np.float64).reshape(-1)
        k = min(len(ma), len(ia))
        if k == 0:
            continue
        ma, ia = ma[:k], ia[:k]
        ok = np.isfinite(ma) & np.isfinite(ia) & (ia > 0.0)
        if not ok.any():
            continue
        ma, ia = ma[ok], ia[ok]
        dm = ma - pf
        p_mask = np.abs(dm) <= 0.02
        p_it = float(ia[p_mask].max()) if p_mask.any() else 0.0
        ref_it = max(p_it, 0.1)
        m2_mask = np.abs(dm + ISO_M2_HAL_DA) <= 0.015
        if m2_mask.any() and float(ia[m2_mask].max()) >= 0.15 * ref_it:
            has_m2 = True
        if check_m1:
            m1_mask = np.abs(dm + ISO_M1_C13_DA) <= 0.012
            if m1_mask.any() and float(ia[m1_mask].max()) >= 0.20 * ref_it:
                has_m1 = True
        if has_m2 and (has_m1 or not check_m1):
            break
    return has_m2, has_m1


def build_fallback_hypotheses(
    primary_mass: float,
    adducts: list[str | None],
    *,
    has_m2_hint: bool,
    has_m1_hint: bool,
    poor_mono_fit: bool,
) -> list[tuple[str, float, str, str | None, bool]]:
    if not (math.isfinite(primary_mass) and primary_mass > 50.0):
        return []
    out: list[tuple[str, float, str, str | None, bool]] = []
    norm_adds = [normalize_adduct_alias(str(a or "")) for a in adducts]
    has_pos_mh = any(a == "[M+H]+" for a in norm_adds)
    has_pos = any(a.endswith("+") for a in norm_adds)
    if (has_m2_hint or poor_mono_fit) and primary_mass > ISO_M2_HAL_DA + 30.0:
        out.append(("m2_hal", -ISO_M2_HAL_DA, "hal", None, has_m2_hint))
    if (has_m1_hint or (poor_mono_fit and primary_mass >= 650.0)) and primary_mass > ISO_M1_C13_DA + 30.0:
        out.append(("m1_c13", -ISO_M1_C13_DA, "c35", None, has_m1_hint))
    if poor_mono_fit and has_pos and primary_mass > SALT_HCL_DA + 50.0:
        out.append(("salt_hcl", -SALT_HCL_DA, "none", None, False))
    if poor_mono_fit and has_pos_mh:
        out.append(("cat_as_m_plus", 0.0, "cation", "[M]+", False))
    return out


def filter_fallback_candidate_rows(
    rows: np.ndarray,
    cat,
    mols,
    store_smi,
    ext_smi,
    filter_kind: str,
) -> np.ndarray:
    if len(rows) == 0 or filter_kind == "none":
        return rows
    if filter_kind == "hal":
        forms = mols.formula(rows)
        keep = (forms[:, 8] >= 1) | (forms[:, 7] >= 2)
        return rows[keep]
    if filter_kind == "c35":
        forms = mols.formula(rows)
        keep = forms[:, 0] >= 35
        return rows[keep]
    if filter_kind == "cation":
        from rdkit import Chem

        n_cat = int(cat.n)
        is_ext = rows >= n_cat
        loc = np.where(is_ext, rows - n_cat, rows)
        keep_mask = np.zeros(len(rows), dtype=np.bool_)
        heap, off = store_smi if store_smi is not None else (None, None)
        for j, (r_l, ex_j) in enumerate(zip(loc.tolist(), is_ext.tolist(), strict=True)):
            if ex_j:
                s = ext_smi[r_l] if (ext_smi is not None and 0 <= r_l < len(ext_smi)) else ""
            elif heap is not None and off is not None and 0 <= r_l + 1 < len(off):
                s = bytes(heap[int(off[r_l]) : int(off[r_l + 1])]).decode("ascii", errors="ignore")
            else:
                s = ""
            if s and ("+" in s):
                mol = Chem.MolFromSmiles(s)
                if mol is not None and Chem.GetFormalCharge(mol) > 0:
                    keep_mask[j] = True
        return rows[keep_mask]
    return rows
