from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

from casmi.core.chem import ELECTRON, PROTON, metric_key, normalize_adduct_alias, parse_adduct
from casmi.pipeline.crossfit import entropy

MONO = {
    "C": 12.0, "H": 1.00782503207, "D": 2.01410177812, "N": 14.0030740048, "O": 15.99491461956,
    "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371,
    "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668, "Si": 27.9769265325, "B": 11.0093054,
    "Se": 79.9165213, "As": 74.9215965, "Fe": 55.9349375, "Co": 58.933195, "Cu": 62.9295975,
    "Zn": 63.9291422, "Mg": 23.9850417, "Ca": 39.9625909, "Li": 7.01600455, "Al": 26.98153863,
    "Sn": 119.9021947, "Hg": 201.970643, "Pt": 194.9647911, "Gd": 157.9241039, "Ge": 73.9211778,
    "Sb": 120.9038157, "Te": 129.9062244, "Ti": 47.9479463, "Cr": 51.9405075, "Mn": 54.9380451,
    "Ni": 57.9353429, "Ag": 106.905097, "Au": 196.9665687, "Bi": 208.9803987, "Pb": 207.9766521,
    "W": 183.9509312, "Mo": 97.9054082, "Ru": 101.9043493, "Rh": 102.905504, "Pd": 105.903486,
    "Zr": 89.9047044, "Ba": 137.9052472, "Cs": 132.905451933, "Rb": 84.911789738, "Sr": 87.9056121,
    "Tl": 204.9744275, "V": 50.9439595, "Ga": 68.9255736, "In": 114.903878,
}
TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
DIMER_RE = re.compile(r"^\[[2-9]M")
WINDOW_DA = 0.01
TOL_V2 = entropy.TOL_V2
TOL_PPM_V2 = 15.0
C1_GATE_SCHEMA_V1 = "c1_gate_v1"
C1_GATE_SCHEMA_V3 = "c1_gate_v3"
FEATURE_NAMES = (
    "s1",
    "margin",
    "s_noprec",
    "log1p_n_frag",
    "same_adduct",
    "pmz_err_ppm_scaled",
    "log1p_n_comp_ge70",
)
FEATURE_NAMES_V3 = (
    "s1",
    "margin",
    "s_noprec",
    "s_noprec_mean",
    "modcos_nl",
    "modcos_nl_mean",
    "frac_scans_ge50",
    "log1p_n_frag",
    "same_adduct",
    "pmz_err_ppm_excess",
    "log1p_n_comp_ge70",
    "gap_to_best",
    "best_sim_hinge80",
    "best_sim_hinge90",
)


def formula_mass(formula: str | None) -> float:
    if not formula:
        return float("nan")
    text = str(formula).strip().rstrip("+-")
    if not text or TOKEN_RE.sub("", text):
        return float("nan")
    total = 0.0
    for element, count in TOKEN_RE.findall(text):
        mass = MONO.get(element)
        if mass is None:
            return float("nan")
        total += mass * (int(count) if count else 1)
    return total


def smiles_exact_mass(smiles: str | None, *, ref_mass: float = float("nan")) -> float:
    if not smiles:
        return float("nan")
    s = str(smiles).strip()
    if not s:
        return float("nan")
    if "." in s:
        frags = [p for p in s.split(".") if p]
        cand_masses: list[tuple[int, float]] = []
        for frag in frags:
            mol = Chem.MolFromSmiles(frag)
            if mol is not None:
                m_val = float(Descriptors.ExactMolWt(mol))
                if np.isfinite(m_val) and m_val > 0.0:
                    cand_masses.append((mol.GetNumHeavyAtoms(), m_val))
        if cand_masses:
            if np.isfinite(ref_mass) and ref_mass > 0.0:
                return min(cand_masses, key=lambda t: abs(t[1] - ref_mass))[1]
            return max(cand_masses, key=lambda t: (t[0], t[1]))[1]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return float("nan")
    m_val = float(Descriptors.ExactMolWt(mol))
    return m_val if (np.isfinite(m_val) and m_val > 0.0) else float("nan")


def is_dimer_adduct(adduct: str | None) -> bool:
    if not adduct:
        return False
    return bool(DIMER_RE.match(normalize_adduct_alias(str(adduct))))


def polarity_code(ionization_mode: str | None, adduct: str | None = None) -> int:
    if ionization_mode:
        low = str(ionization_mode).strip().lower()
        if low.startswith("pos") or low == "+":
            return 1
        if low.startswith("neg") or low == "-":
            return -1
    if adduct:
        s = normalize_adduct_alias(str(adduct))
        if s.endswith("+"):
            return 1
        if s.endswith("-"):
            return -1
        pa = parse_adduct(s)
        if pa is not None:
            return 1 if pa.charge > 0 else (-1 if pa.charge < 0 else 0)
    return 0


def query_neutral_mass(precursor_mz: float | None, adduct: str | None, *, hidden_electron_shift: bool = False, pol: int = 0) -> float:
    if precursor_mz is None:
        return float("nan")
    pmz = float(precursor_mz)
    if not np.isfinite(pmz):
        return float("nan")
    if hidden_electron_shift and pol > 0:
        pmz -= ELECTRON
    default_add = "[M-H]-" if pol < 0 else "[M+H]+"
    pa = parse_adduct(normalize_adduct_alias(str(adduct or default_add)))
    if pa is not None:
        return float(pa.neutral_mass(pmz))
    if pol < 0:
        return pmz + PROTON
    return pmz - PROTON


def _noprec_stats(
    m1: np.ndarray,
    i1: np.ndarray,
    p1: float,
    m2: np.ndarray,
    i2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int]:
    return entropy.noprec_stats(m1, i1, p1, m2, i2, p2, tol, tol_ppm)


def _read_parquet_rows(
    path: Path,
    pq_rows: np.ndarray,
    target_indices: np.ndarray,
    mz_col: str,
    int_col: str,
    peaks: dict[int, tuple[np.ndarray, np.ndarray]],
) -> None:
    if not len(pq_rows):
        return
    ord_r = np.argsort(pq_rows, kind="stable")
    pq_sorted = pq_rows[ord_r]
    idx_sorted = target_indices[ord_r]
    raw = pq.ParquetFile(path)
    base = 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        mask_g = (pq_sorted >= base) & (pq_sorted < base + n)
        if mask_g.any():
            sel_pq = pq_sorted[mask_g]
            sel_idx = idx_sorted[mask_g]
            got = pl.from_arrow(raw.read_row_group(g, columns=[mz_col, int_col]))[sel_pq - base]
            for r, a, b in zip(sel_idx.tolist(), got[mz_col].to_list(), got[int_col].to_list(), strict=True):
                ma = np.asarray(a if a is not None else (), dtype=np.float32)
                ib = np.asarray(b if b is not None else (), dtype=np.float32)
                k = min(len(ma), len(ib))
                peaks[r] = (ma[:k], ib[:k])
        base += n


class LibraryIndex:
    def __init__(
        self,
        train_path: Path,
        *,
        ext_lib_dir: Path | None = None,
        extra_ms2_parquets: Sequence[Path] | None = None,
    ) -> None:
        self.train_path = Path(train_path)
        cols = ["inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "ionization_mode", "adduct"]
        meta = pl.scan_parquet(self.train_path).select(cols).collect()
        formulas = meta["molecular_formula"].unique().to_list()
        f_mass = {f: formula_mass(f) for f in formulas}
        self.n_train = meta.height
        self.n_ext = 0
        self.n_extra = 0
        self.ext_spectra_path: Path | None = None
        self.ext_parquet_rows = np.zeros(0, dtype=np.int64)
        self._extra_sources: list[tuple[int, int, Path, np.ndarray, str, str]] = []
        self.alt_ik14s: dict[int, tuple[str, ...]] = {}

        tr_mass = np.array([f_mass.get(f, np.nan) for f in meta["molecular_formula"].to_list()], dtype=np.float64)
        tr_prec = meta["precursor_mz"].fill_null(np.nan).to_numpy().astype(np.float64)
        tr_ik14 = meta["inchikey14"].fill_null("").to_list()
        tr_key = [""] * self.n_train
        tr_smiles = meta["normalized_smiles"].fill_null("").to_list()
        tr_adducts = meta["adduct"].fill_null("").to_list()
        tr_modes = meta["ionization_mode"].fill_null("").to_list()
        tr_pol = np.array([polarity_code(m, a) for m, a in zip(tr_modes, tr_adducts, strict=True)], dtype=np.int8)
        tr_dimer = np.array([is_dimer_adduct(a) for a in tr_adducts], dtype=np.bool_)

        if ext_lib_dir is not None:
            ext_dir = Path(ext_lib_dir)
            sp_path = ext_dir / "spectra.parquet"
            st_path = ext_dir / "structures.parquet"
            if not sp_path.is_file():
                raise FileNotFoundError(f"missing external C1 spectra parquet: {sp_path}")
            if not st_path.is_file():
                raise FileNotFoundError(f"missing external C1 structures parquet: {st_path}")
            self.ext_spectra_path = sp_path
            sp_schema = set(pq.read_schema(sp_path).names)
            st_schema = set(pq.read_schema(st_path).names)
            sp_cols = ["mol_id", "adduct", "precursor_mz"]
            if "high_res" in sp_schema:
                sp_cols.append("high_res")
            if "mode" in sp_schema:
                sp_cols.append("mode")
            st_cols = ["mol_id", "key", "smiles"]
            if "mass" in st_schema:
                st_cols.append("mass")
            if "formula" in st_schema:
                st_cols.append("formula")
            if "train_ik14s" in st_schema:
                st_cols.append("train_ik14s")

            sp_df = pl.scan_parquet(sp_path).select(sp_cols).with_row_index("_ext_row")
            if "high_res" in sp_schema:
                sp_df = sp_df.filter(pl.col("high_res").fill_null(False))
            st_df = pl.scan_parquet(st_path).select(st_cols)
            joined = (
                sp_df.join(st_df, on="mol_id", how="inner")
                .filter(
                    pl.col("smiles").is_not_null()
                    & (pl.col("smiles").cast(pl.String).str.len_chars() > 0)
                    & pl.col("key").is_not_null()
                    & (pl.col("key").cast(pl.String).str.len_chars() > 0)
                    & pl.col("adduct").is_not_null()
                    & (pl.col("adduct").cast(pl.String).str.len_chars() > 0)
                    & pl.col("precursor_mz").is_not_null()
                    & pl.col("precursor_mz").cast(pl.Float64).is_finite()
                    & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
                )
                .collect()
            )
            if joined.height > 0:
                ext_adds = joined["adduct"].cast(pl.String).to_list()
                ext_modes = joined["mode"].cast(pl.String).fill_null("").to_list() if "mode" in joined.columns else [""] * joined.height
                ext_pol = np.array([polarity_code(m, a) for m, a in zip(ext_modes, ext_adds, strict=True)], dtype=np.int8)
                ext_prec = joined["precursor_mz"].cast(pl.Float64).to_numpy()
                if "mass" in joined.columns:
                    ext_mass = joined["mass"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
                else:
                    ext_mass = np.full(joined.height, np.nan, dtype=np.float64)
                bad_m = (~np.isfinite(ext_mass)) | (ext_mass <= 0.0)
                if bad_m.any() and "formula" in joined.columns:
                    ext_forms = joined["formula"].cast(pl.String).fill_null("").to_list()
                    ext_f_cache = {f: formula_mass(f) for f in set(ext_forms[i] for i in np.flatnonzero(bad_m).tolist())}
                    for idx_b in np.flatnonzero(bad_m).tolist():
                        ext_mass[idx_b] = ext_f_cache.get(ext_forms[idx_b], np.nan)
                    bad_m = (~np.isfinite(ext_mass)) | (ext_mass <= 0.0)
                if bad_m.any():
                    for idx_b in np.flatnonzero(bad_m).tolist():
                        ext_mass[idx_b] = query_neutral_mass(float(ext_prec[idx_b]), ext_adds[idx_b], pol=int(ext_pol[idx_b]))
                valid_m = np.isfinite(ext_mass) & (ext_mass > 0.0)
                if not valid_m.all():
                    keep_idx = np.flatnonzero(valid_m).tolist()
                    joined = joined[keep_idx]
                    ext_adds = [ext_adds[i] for i in keep_idx]
                    ext_pol = ext_pol[valid_m]
                    ext_prec = ext_prec[valid_m]
                    ext_mass = ext_mass[valid_m]
                if joined.height > 0:
                    self.n_ext = joined.height
                    self.ext_parquet_rows = joined["_ext_row"].to_numpy().astype(np.int64)
                    ext_keys = joined["key"].cast(pl.String).to_list()
                    ext_smis = joined["smiles"].cast(pl.String).to_list()
                    ext_dimer = np.array([is_dimer_adduct(a) for a in ext_adds], dtype=np.bool_)
                    if "train_ik14s" in joined.columns:
                        for j, (ek, iks_j) in enumerate(zip(ext_keys, joined["train_ik14s"].to_list(), strict=True)):
                            if iks_j:
                                extras = tuple(str(x) for x in iks_j if x and str(x) != ek)
                                if extras:
                                    self.alt_ik14s[self.n_train + j] = extras
                    tr_mass = np.concatenate([tr_mass, ext_mass])
                    tr_prec = np.concatenate([tr_prec, ext_prec])
                    tr_ik14.extend(ext_keys)
                    tr_key.extend(ext_keys)
                    tr_smiles.extend(ext_smis)
                    tr_adducts.extend(ext_adds)
                    tr_pol = np.concatenate([tr_pol, ext_pol])
                    tr_dimer = np.concatenate([tr_dimer, ext_dimer])

        smi_mass_cache: dict[str, float] = {}
        for extra_p in extra_ms2_parquets or ():
            p = Path(extra_p)
            if not p.is_file():
                raise FileNotFoundError(f"missing extra C1 ms2 parquet: {p}")
            schema = set(pq.read_schema(p).names)
            if "ms2_mzs" in schema and "ms2_normalized_intensities" in schema:
                mz_col, int_col = "ms2_mzs", "ms2_normalized_intensities"
            elif "mz" in schema and "intensity" in schema:
                mz_col, int_col = "mz", "intensity"
            else:
                raise ValueError(f"extra C1 ms2 parquet missing peak columns: {p}")
            smi_col = "normalized_smiles" if "normalized_smiles" in schema else ("smiles" if "smiles" in schema else None)
            key_col = "metric_key" if "metric_key" in schema else ("key" if "key" in schema else ("inchikey14" if "inchikey14" in schema else None))
            if smi_col is None or key_col is None or "precursor_mz" not in schema:
                raise ValueError(f"extra C1 ms2 parquet missing required metadata columns: {p}")
            sel_cols = [smi_col, key_col, "precursor_mz"]
            opt_cols = [
                "inchikey14",
                "raw_ik14",
                "train_ik14s",
                "molecular_formula",
                "formula",
                "mass",
                "ionization_mode",
                "mode",
                "adduct",
                "high_res",
                "admissible",
            ]
            for oc in opt_cols:
                if oc in schema and oc not in sel_cols:
                    sel_cols.append(oc)
            ex_lf = pl.scan_parquet(p).select(sel_cols).with_row_index("_src_row")
            if "high_res" in schema:
                ex_lf = ex_lf.filter(pl.col("high_res").fill_null(False))
            if "admissible" in schema:
                ex_lf = ex_lf.filter(pl.col("admissible").fill_null(False))
            ex_df = ex_lf.filter(
                pl.col(smi_col).is_not_null()
                & (pl.col(smi_col).cast(pl.String).str.len_chars() > 0)
                & pl.col(key_col).is_not_null()
                & (pl.col(key_col).cast(pl.String).str.len_chars() > 0)
                & pl.col("precursor_mz").is_not_null()
                & pl.col("precursor_mz").cast(pl.Float64).is_finite()
                & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
            ).collect()
            if ex_df.height == 0:
                continue
            ex_adds = ex_df["adduct"].cast(pl.String).fill_null("").to_list() if "adduct" in ex_df.columns else [""] * ex_df.height
            mode_c = "ionization_mode" if "ionization_mode" in ex_df.columns else ("mode" if "mode" in ex_df.columns else None)
            ex_modes = ex_df[mode_c].cast(pl.String).fill_null("").to_list() if mode_c is not None else [""] * ex_df.height
            ex_pol = np.array([polarity_code(m, a) for m, a in zip(ex_modes, ex_adds, strict=True)], dtype=np.int8)
            ex_prec = ex_df["precursor_mz"].cast(pl.Float64).to_numpy()
            ex_smis_all = ex_df[smi_col].cast(pl.String).to_list()
            if "mass" in ex_df.columns:
                ex_mass = ex_df["mass"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
            else:
                ex_mass = np.full(ex_df.height, np.nan, dtype=np.float64)
            bad_m = (~np.isfinite(ex_mass)) | (ex_mass <= 0.0)
            form_c = "molecular_formula" if "molecular_formula" in ex_df.columns else ("formula" if "formula" in ex_df.columns else None)
            if bad_m.any() and form_c is not None:
                ex_forms = ex_df[form_c].cast(pl.String).fill_null("").to_list()
                ex_f_cache = {f: formula_mass(f) for f in set(ex_forms[i] for i in np.flatnonzero(bad_m).tolist()) if f}
                for idx_b in np.flatnonzero(bad_m).tolist():
                    fv = ex_forms[idx_b]
                    if fv:
                        ex_mass[idx_b] = ex_f_cache.get(fv, np.nan)
                bad_m = (~np.isfinite(ex_mass)) | (ex_mass <= 0.0)
            if bad_m.any():
                for idx_b in np.flatnonzero(bad_m).tolist():
                    smi_b = ex_smis_all[idx_b]
                    q_est = query_neutral_mass(float(ex_prec[idx_b]), ex_adds[idx_b] or None, pol=int(ex_pol[idx_b]))
                    if "." in smi_b:
                        em = smiles_exact_mass(smi_b, ref_mass=q_est)
                    else:
                        em = smi_mass_cache.get(smi_b)
                        if em is None:
                            em = smiles_exact_mass(smi_b)
                            smi_mass_cache[smi_b] = em
                    ex_mass[idx_b] = em if (np.isfinite(em) and em > 0.0) else q_est
            valid_m = np.isfinite(ex_mass) & (ex_mass > 0.0)
            if not valid_m.all():
                keep_idx = np.flatnonzero(valid_m).tolist()
                ex_df = ex_df[keep_idx]
                ex_adds = [ex_adds[i] for i in keep_idx]
                ex_smis_all = [ex_smis_all[i] for i in keep_idx]
                ex_pol = ex_pol[valid_m]
                ex_prec = ex_prec[valid_m]
                ex_mass = ex_mass[valid_m]
            if ex_df.height == 0:
                continue
            start_idx = self.n_train + self.n_ext + self.n_extra
            end_idx = start_idx + ex_df.height
            src_rows = ex_df["_src_row"].to_numpy().astype(np.int64)
            self._extra_sources.append((start_idx, end_idx, p, src_rows, mz_col, int_col))
            self.n_extra += ex_df.height
            ex_keys = ex_df[key_col].cast(pl.String).to_list()
            ex_dimer = np.array([is_dimer_adduct(a) for a in ex_adds], dtype=np.bool_)
            ex_ik = ex_df["inchikey14"].cast(pl.String).fill_null("").to_list() if "inchikey14" in ex_df.columns else [""] * ex_df.height
            ex_raw_ik = ex_df["raw_ik14"].cast(pl.String).fill_null("").to_list() if "raw_ik14" in ex_df.columns else [""] * ex_df.height
            ex_train_iks = ex_df["train_ik14s"].to_list() if "train_ik14s" in ex_df.columns else [None] * ex_df.height
            for j in range(ex_df.height):
                ek = ex_keys[j]
                alts: list[str] = []
                for cand_a in (ex_ik[j], ex_raw_ik[j]):
                    if cand_a and cand_a != ek and cand_a not in alts:
                        alts.append(cand_a)
                t_iks = ex_train_iks[j]
                if t_iks:
                    for x in t_iks:
                        sx = str(x)
                        if sx and sx != ek and sx not in alts:
                            alts.append(sx)
                if alts:
                    self.alt_ik14s[start_idx + j] = tuple(alts)
            tr_mass = np.concatenate([tr_mass, ex_mass])
            tr_prec = np.concatenate([tr_prec, ex_prec])
            tr_ik14.extend(ex_keys)
            tr_key.extend(ex_keys)
            tr_smiles.extend(ex_smis_all)
            tr_adducts.extend(ex_adds)
            tr_pol = np.concatenate([tr_pol, ex_pol])
            tr_dimer = np.concatenate([tr_dimer, ex_dimer])

        self.n = self.n_train + self.n_ext + self.n_extra
        n_non_train = self.n - self.n_train
        self.row_ids = (
            np.concatenate([np.arange(self.n_train, dtype=np.int64), -np.arange(1, n_non_train + 1, dtype=np.int64)])
            if n_non_train > 0
            else np.arange(self.n_train, dtype=np.int64)
        )
        self.mass = tr_mass
        self.precursor = tr_prec
        self.ik14 = tr_ik14
        self.key = tr_key
        self.smiles = tr_smiles
        self.adduct = tr_adducts
        self.pol = tr_pol
        self.dimer = tr_dimer
        known = np.flatnonzero(np.isfinite(self.mass))
        self.order = known[np.argsort(self.mass[known], kind="stable")]
        self.mass_sorted = self.mass[self.order]

    def row_matches_keys(self, r: int, keys: set[str]) -> bool:
        ik = self.ik14[r]
        if ik and ik in keys:
            return True
        k = self.key[r]
        if k and k in keys:
            return True
        alts = self.alt_ik14s.get(r)
        return bool(alts and any(a in keys for a in alts))

    def indices_for_keys(self, keys: set[str]) -> np.ndarray:
        if not keys:
            return np.zeros(0, dtype=np.int64)
        hits = [
            i
            for i in range(self.n)
            if (self.ik14[i] and self.ik14[i] in keys)
            or (self.key[i] and self.key[i] in keys)
        ]
        if self.alt_ik14s:
            for r, alts in self.alt_ik14s.items():
                if any(a in keys for a in alts):
                    hits.append(r)
        if not hits:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.asarray(hits, dtype=np.int64))

    def load_peaks(self, need: set[int] | np.ndarray, peaks: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        missing = np.array(
            sorted(int(r) for r in need if 0 <= int(r) < self.n and int(r) not in peaks),
            dtype=np.int64,
        )
        if not len(missing):
            return
        miss_train = missing[missing < self.n_train]
        if len(miss_train):
            _read_parquet_rows(
                self.train_path,
                miss_train,
                miss_train,
                "ms2_mzs",
                "ms2_normalized_intensities",
                peaks,
            )
        ext_end = self.n_train + self.n_ext
        miss_ext = missing[(missing >= self.n_train) & (missing < ext_end)]
        if len(miss_ext) and self.ext_spectra_path is not None:
            pq_rows = self.ext_parquet_rows[miss_ext - self.n_train]
            _read_parquet_rows(
                self.ext_spectra_path,
                pq_rows,
                miss_ext,
                "mz",
                "intensity",
                peaks,
            )
        for start_idx, end_idx, src_path, src_rows, mz_col, int_col in self._extra_sources:
            miss_s = missing[(missing >= start_idx) & (missing < end_idx)]
            if len(miss_s):
                pq_rows = src_rows[miss_s - start_idx]
                _read_parquet_rows(src_path, pq_rows, miss_s, mz_col, int_col, peaks)

    def candidates(self, neutral_mass: float, pol: int, dimer: bool, window_da: float = WINDOW_DA, ok: np.ndarray | None = None) -> np.ndarray:
        if not np.isfinite(neutral_mass):
            return np.zeros(0, dtype=np.int64)
        lo = int(np.searchsorted(self.mass_sorted, neutral_mass - window_da, "left"))
        hi = int(np.searchsorted(self.mass_sorted, neutral_mass + window_da, "right"))
        refs = self.order[lo:hi]
        if not len(refs):
            return refs
        keep = np.ones(len(refs), dtype=np.bool_)
        if ok is not None:
            keep &= ok[refs]
        if pol != 0:
            rpol = self.pol[refs]
            keep &= (rpol == pol) | (rpol == 0)
        if not dimer:
            keep &= ~self.dimer[refs]
        return refs[keep]


def _score_bag_hits(
    q_row_idx: list[int],
    r_row_idx: list[int],
    s_all: np.ndarray,
    s_noprec: np.ndarray,
    n_frag_direct: np.ndarray,
    s_modcos: np.ndarray,
    n_frag_nl: np.ndarray,
    q_informative: dict[int, bool],
    mids_col: list[str],
    add_col: list,
    q_neutral: np.ndarray,
    lib: LibraryIndex,
    own_map: dict[str, str] | None,
) -> dict[str, dict[str, dict]]:
    per_mol_cand: dict[str, dict[str, dict]] = {}
    q_add_norm_cache: dict[int, str] = {}
    r_add_norm_cache: dict[int, str] = {}

    def _same_add(qi: int, ri: int) -> float:
        qa = q_add_norm_cache.get(qi)
        if qa is None:
            qa = normalize_adduct_alias(str(add_col[qi] or ""))
            q_add_norm_cache[qi] = qa
        ra = r_add_norm_cache.get(ri)
        if ra is None:
            ra = normalize_adduct_alias(str(lib.adduct[ri] or ""))
            r_add_norm_cache[ri] = ra
        return 1.0 if (qa == ra and qa) else 0.0

    for qi, ri, sa, sn, nfd, mc, nfnl in zip(
        q_row_idx,
        r_row_idx,
        s_all.tolist(),
        s_noprec.tolist(),
        n_frag_direct.tolist(),
        s_modcos.tolist(),
        n_frag_nl.tolist(),
        strict=True,
    ):
        ik = lib.ik14[ri]
        if not ik:
            continue
        mid = mids_col[qi]
        k = own_map.get(ik, ik) if own_map is not None else (lib.key[ri] or ik)
        bucket = per_mol_cand.setdefault(mid, {})
        st = bucket.get(k)
        nf = nfd if nfd >= nfnl else nfnl
        best_f = sn if sn >= mc else mc
        base_rep = 0.55 * sn + 0.45 * mc
        nl_rep = 0.90 * mc
        rep_key = (1 if best_f > 0.0 else 0, base_rep if base_rep >= nl_rep else nl_rep, best_f, sa)
        frag_key = (best_f, nf, sn, mc, sa)
        if st is None:
            bucket[k] = {
                "per_scan": {qi: [sa, sn, mc]},
                "rep_key": rep_key,
                "rep_qi": qi,
                "rep_ri": ri,
                "frag_key": frag_key,
                "n_frag": int(nf),
            }
        else:
            ps = st["per_scan"]
            sc_v = ps.get(qi)
            if sc_v is None:
                ps[qi] = [sa, sn, mc]
            else:
                if sa > sc_v[0]:
                    sc_v[0] = sa
                if sn > sc_v[1]:
                    sc_v[1] = sn
                if mc > sc_v[2]:
                    sc_v[2] = mc
            if rep_key > st["rep_key"]:
                st["rep_key"] = rep_key
                st["rep_qi"] = qi
                st["rep_ri"] = ri
            if frag_key > st["frag_key"]:
                st["frag_key"] = frag_key
                st["n_frag"] = int(nf)

    agg: dict[str, dict[str, dict]] = {}
    for mid, bucket in per_mol_cand.items():
        mol_out: dict[str, dict] = {}
        for k, st in bucket.items():
            ps = st["per_scan"]
            all_vals = list(ps.values())
            info_vals = [v for qi_s, v in ps.items() if q_informative.get(qi_s, False)]
            agg_vals = info_vals if info_vals else all_vals
            n_agg = len(agg_vals)
            s1 = max(v[0] for v in all_vals)
            s1_mean = sum(v[0] for v in agg_vals) / n_agg
            sn_max = max(v[1] for v in all_vals)
            sn_mean = sum(v[1] for v in agg_vals) / n_agg
            mc_max = max(v[2] for v in all_vals)
            mc_mean = sum(v[2] for v in agg_vals) / n_agg
            frac50 = sum(1 for v in agg_vals if max(v[1], v[2]) >= 0.50) / n_agg
            qi = st["rep_qi"]
            ri = st["rep_ri"]
            qn = float(q_neutral[qi])
            rm = float(lib.mass[ri])
            ppm_err = float(abs(qn - rm) / max(qn, 1.0) * 1e6) if (np.isfinite(qn) and np.isfinite(rm)) else 50.0
            same_add = _same_add(qi, ri)
            base_rk = 0.45 * sn_max + 0.25 * sn_mean + 0.30 * mc_max
            nl_rk = 0.70 * mc_max + 0.30 * mc_mean
            rank_score = float((base_rk if base_rk >= nl_rk else nl_rk) + 0.03 * same_add)
            mol_out[k] = {
                "qi": qi,
                "ri": ri,
                "s1": float(s1),
                "s1_mean": float(s1_mean),
                "s_noprec": float(sn_max),
                "s_noprec_mean": float(sn_mean),
                "modcos_nl": float(mc_max),
                "modcos_nl_mean": float(mc_mean),
                "frac_scans_ge50": float(frac50),
                "n_frag": int(st["n_frag"]),
                "same_adduct": float(same_add),
                "pmz_err_ppm": float(ppm_err),
                "rank_score": rank_score,
            }
        agg[mid] = mol_out
    return agg


def search_library(
    test_df: pl.DataFrame,
    lib: LibraryIndex,
    *,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
    per_mol_removed_keys: dict[str, set[str]] | None = None,
    own_map: dict[str, str] | None = None,
    window_da: float = WINDOW_DA,
    top_k: int = 25,
    hidden_electron_shift: bool | str = "auto",
    peaks_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    tol: float | None = None,
    tol_ppm: float | None = None,
    centroid_da: float = 0.0,
    rank_mode: str = "v1",
) -> dict[str, list[dict]]:
    if rank_mode not in ("v1", "v2"):
        raise ValueError(f"unsupported rank_mode: {rank_mode!r}")
    eff_tol = (TOL_V2 if rank_mode == "v2" else entropy.TOL) if tol is None else float(tol)
    eff_tol_ppm = (TOL_PPM_V2 if rank_mode == "v2" else 0.0) if tol_ppm is None else float(tol_ppm)

    ok: np.ndarray | None = None
    rem_parts: list[np.ndarray] = []
    if removed_rows is not None and len(removed_rows):
        arr = np.asarray(removed_rows, dtype=np.int64).reshape(-1)
        arr = arr[(arr >= 0) & (arr < lib.n_train)]
        if len(arr):
            rem_parts.append(arr)
    if removed_keys:
        key_idx = lib.indices_for_keys(removed_keys)
        if len(key_idx):
            rem_parts.append(key_idx)
    if rem_parts:
        ok = np.ones(lib.n, dtype=np.bool_)
        ok[np.unique(np.concatenate(rem_parts))] = False

    has_mode = "ionization_mode" in test_df.columns
    mids_col = test_df["molecule_id"].cast(pl.String).to_list()
    pmz_col = test_df["precursor_mz"].to_list()
    add_col = test_df["adduct"].to_list()
    mode_col = test_df["ionization_mode"].to_list() if has_mode else [None] * test_df.height
    mzs_col = test_df["ms2_mzs"].to_list()
    its_col = test_df["ms2_normalized_intensities"].to_list()

    auto_shift = hidden_electron_shift == "auto"
    init_shift = bool(hidden_electron_shift) if not auto_shift else False
    q_pol = np.array([polarity_code(m, a) for m, a in zip(mode_col, add_col, strict=True)], dtype=np.int8)
    q_dimer = np.array([is_dimer_adduct(a) for a in add_col], dtype=np.bool_)
    q_neutral = np.array(
        [query_neutral_mass(p, a, hidden_electron_shift=init_shift, pol=int(pl_)) for p, a, pl_ in zip(pmz_col, add_col, q_pol.tolist(), strict=True)],
        dtype=np.float64,
    )

    fetch_window = window_da + ELECTRON if auto_shift else window_da
    q_refs: list[np.ndarray] = []
    need: set[int] = set()
    for i in range(test_df.height):
        refs = lib.candidates(float(q_neutral[i]), int(q_pol[i]), bool(q_dimer[i]), window_da=fetch_window, ok=ok)
        q_refs.append(refs)
        if len(refs):
            need.update(refs.tolist())

    if not need:
        return {}

    peaks = peaks_cache if peaks_cache is not None else {}
    lib.load_peaks(need, peaks)

    mk_cache: dict[str, str | None] = {}

    def _smi_mk(smi: str) -> str | None:
        if not smi:
            return None
        if smi not in mk_cache:
            mk = metric_key(smi)
            mk_cache[smi] = mk.decode() if isinstance(mk, bytes) else mk
        return mk_cache[smi]

    def _is_banned(ri: int, mid: str) -> bool:
        mol_ban = per_mol_removed_keys.get(mid) if per_mol_removed_keys else None
        if not removed_keys and not mol_ban:
            return False
        if removed_keys and lib.row_matches_keys(ri, removed_keys):
            return True
        if mol_ban and lib.row_matches_keys(ri, mol_ban):
            return True
        smi_r = lib.smiles[ri]
        if smi_r:
            mk_r = _smi_mk(smi_r)
            if mk_r:
                if removed_keys and mk_r in removed_keys:
                    return True
                if mol_ban and mk_r in mol_ban:
                    return True
        return False

    def _collect_pairs(shift_pos: bool, neutral_arr: np.ndarray, strict_window: float):
        mzs_l: list[np.ndarray] = []
        its_l: list[np.ndarray] = []
        lens_l: list[int] = []
        pmz_l: list[float] = []
        where: dict[tuple[str, int], int] = {}
        q_informative: dict[int, bool] = {}

        def slot(tag: tuple[str, int], mz_a: np.ndarray, it_a: np.ndarray, pmz_val: float) -> int:
            got = where.get(tag)
            if got is not None:
                return got
            a, b = entropy.clean(mz_a, it_a, pmz_val, centroid_da=centroid_da)
            idx = len(lens_l)
            where[tag] = idx
            mzs_l.append(a)
            its_l.append(b)
            lens_l.append(len(a))
            pmz_l.append(float(pmz_val))
            if tag[0] == "q":
                cut = pmz_val - 0.5 if np.isfinite(pmz_val) else 1e9
                q_informative[tag[1]] = int(np.sum((a < cut) & (a > 0.0) & (b > 0.0))) >= 2
            return idx

        qs: list[int] = []
        rs: list[int] = []
        q_row_idx: list[int] = []
        r_row_idx: list[int] = []
        for i, refs in enumerate(q_refs):
            if not len(refs):
                continue
            pmz_raw = pmz_col[i]
            if pmz_raw is None or not np.isfinite(float(pmz_raw)):
                continue
            qn_i = float(neutral_arr[i])
            if not np.isfinite(qn_i):
                continue
            refs_use = refs[np.abs(lib.mass[refs] - qn_i) <= strict_window]
            if not len(refs_use):
                continue
            mid_i = mids_col[i]
            e_shift = ELECTRON if (shift_pos and q_pol[i] > 0) else 0.0
            pmz_f = float(pmz_raw) - e_shift
            mz_q = np.asarray(mzs_col[i] or [], dtype=np.float64) - e_shift
            it_q = np.asarray(its_col[i] or [], dtype=np.float64)
            q_s: int | None = None
            for r in refs_use.tolist():
                if _is_banned(r, mid_i):
                    continue
                if q_s is None:
                    q_s = slot(("q", i), mz_q, it_q, pmz_f)
                r_s = slot(("r", r), *peaks[r], float(lib.precursor[r]))
                qs.append(q_s)
                rs.append(r_s)
                q_row_idx.append(i)
                r_row_idx.append(r)

        if not qs:
            return None
        off_a = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
        mz_a = np.concatenate(mzs_l) if mzs_l else np.zeros(0, dtype=np.float32)
        it_a = np.concatenate(its_l) if its_l else np.zeros(0, dtype=np.float32)
        pmz_a = np.asarray(pmz_l, dtype=np.float64)
        qs_a = np.asarray(qs, dtype=np.int64)
        rs_a = np.asarray(rs, dtype=np.int64)
        return qs_a, rs_a, q_row_idx, r_row_idx, off_a, mz_a, it_a, pmz_a, q_informative

    eff_shift = init_shift
    if auto_shift:
        probe = _collect_pairs(init_shift, q_neutral, fetch_window)
        if probe is None:
            return {}
        qs_p, rs_p, q_idx_p, r_idx_p, off_p, mz_p, it_p, _, _ = probe
        sims_p = entropy.score_pairs(qs_p, rs_p, mz_p, it_p, off_p, eff_tol, eff_tol_ppm)
        best_probe: dict[str, tuple[float, int, int]] = {}
        for qi, ri, sim in zip(q_idx_p, r_idx_p, sims_p.tolist(), strict=True):
            mid = mids_col[qi]
            prev = best_probe.get(mid)
            if prev is None or sim > prev[0]:
                best_probe[mid] = (float(sim), qi, ri)
        err_raw: list[float] = []
        err_sh: list[float] = []
        for sim_b, qi_b, ri_b in best_probe.values():
            if sim_b < 0.80 or q_pol[qi_b] <= 0:
                continue
            qn_b = float(q_neutral[qi_b])
            qn_sh_b = query_neutral_mass(pmz_col[qi_b], add_col[qi_b], hidden_electron_shift=True, pol=int(q_pol[qi_b]))
            rm_b = float(lib.mass[ri_b])
            if np.isfinite(qn_b) and np.isfinite(qn_sh_b) and np.isfinite(rm_b):
                err_raw.append(abs(qn_b - rm_b))
                err_sh.append(abs(qn_sh_b - rm_b))
        if len(err_raw) >= 5 and float(np.median(err_sh)) < float(np.median(err_raw)) - 1.5e-4:
            eff_shift = True
            q_neutral = np.array(
                [query_neutral_mass(p, a, hidden_electron_shift=True, pol=int(pl_)) for p, a, pl_ in zip(pmz_col, add_col, q_pol.tolist(), strict=True)],
                dtype=np.float64,
            )

    collected = _collect_pairs(eff_shift, q_neutral, window_da)
    if collected is None:
        return {}
    qs_a, rs_a, q_row_idx, r_row_idx, off_a, mz_a, it_a, pmz_a, q_informative = collected

    if rank_mode == "v1":
        sims_a = entropy.score_pairs(qs_a, rs_a, mz_a, it_a, off_a, eff_tol, eff_tol_ppm)
        best_v1: dict[str, dict[str, tuple[float, int, int, int, int]]] = {}
        for qi, ri, q_s, r_s, sim in zip(q_row_idx, r_row_idx, qs_a.tolist(), rs_a.tolist(), sims_a.tolist(), strict=True):
            ik = lib.ik14[ri]
            if not ik:
                continue
            mid = mids_col[qi]
            k = own_map.get(ik, ik) if own_map is not None else ik
            bucket = best_v1.setdefault(mid, {})
            prev = bucket.get(k)
            if prev is None or sim > prev[0]:
                bucket[k] = (float(sim), qi, ri, q_s, r_s)
        out_v1: dict[str, list[dict]] = {}
        for mid, bucket in best_v1.items():
            ranked = sorted(bucket.items(), key=lambda kv: -kv[1][0])
            if own_map is None:
                dedup_v1: dict[str, tuple[str, tuple[float, int, int, int, int]]] = {}
                for ik_key, rec in ranked[: max(top_k * 3, 64)]:
                    smi = lib.smiles[rec[2]]
                    mk = _smi_mk(smi) if smi else None
                    key_s = mk or lib.key[rec[2]] or ik_key
                    if key_s not in dedup_v1:
                        dedup_v1[key_s] = (ik_key, rec)
                    if len(dedup_v1) >= top_k:
                        break
                items_v1 = [(key_s, ik_key, rec) for key_s, (ik_key, rec) in dedup_v1.items()]
            else:
                items_v1 = [(k, lib.ik14[rec[2]], rec) for k, rec in ranked[:top_k]]
            if not items_v1:
                continue
            scores = [rec[0] for _, _, rec in items_v1]
            n_ge50 = sum(1 for s in scores if s >= 0.50)
            n_ge70 = sum(1 for s in scores if s >= 0.70)
            n_ge80 = sum(1 for s in scores if s >= 0.80)
            best_overall = scores[0]
            second_overall = scores[1] if len(scores) > 1 else 0.0
            hits_out_v1: list[dict] = []
            for idx_h, (key_s, ik_s, (sim, qi, ri, q_s, r_s)) in enumerate(items_v1):
                other_best = second_overall if idx_h == 0 else best_overall
                margin = float(sim - other_best)
                if sim >= 0.30:
                    s_noprec_v, n_frag_v = _noprec_stats(
                        mz_a[off_a[q_s] : off_a[q_s + 1]],
                        it_a[off_a[q_s] : off_a[q_s + 1]],
                        float(pmz_a[q_s]),
                        mz_a[off_a[r_s] : off_a[r_s + 1]],
                        it_a[off_a[r_s] : off_a[r_s + 1]],
                        float(pmz_a[r_s]),
                        eff_tol,
                        eff_tol_ppm,
                    )
                    mc_v = float(
                        entropy.modcos_nl_noprec(
                            mz_a[off_a[q_s] : off_a[q_s + 1]],
                            it_a[off_a[q_s] : off_a[q_s + 1]],
                            float(pmz_a[q_s]),
                            mz_a[off_a[r_s] : off_a[r_s + 1]],
                            it_a[off_a[r_s] : off_a[r_s + 1]],
                            float(pmz_a[r_s]),
                            eff_tol,
                            eff_tol_ppm,
                        )
                    )
                else:
                    s_noprec_v, n_frag_v, mc_v = 0.0, 0, 0.0
                qn = float(q_neutral[qi])
                rm = float(lib.mass[ri])
                ppm_err = float(abs(qn - rm) / max(qn, 1.0) * 1e6) if (np.isfinite(qn) and np.isfinite(rm)) else 50.0
                q_add_norm = normalize_adduct_alias(str(add_col[qi] or ""))
                r_add_norm = normalize_adduct_alias(str(lib.adduct[ri] or ""))
                same_add = 1.0 if (q_add_norm == r_add_norm and q_add_norm) else 0.0
                hits_out_v1.append({
                    "key": key_s,
                    "ik14": ik_s,
                    "smiles": str(lib.smiles[ri] or ""),
                    "s1": float(sim),
                    "s1_mean": float(sim),
                    "s2": float(other_best),
                    "margin": margin,
                    "s_noprec": float(s_noprec_v),
                    "s_noprec_mean": float(s_noprec_v),
                    "s_noprec_margin": margin,
                    "modcos_nl": mc_v,
                    "modcos_nl_mean": mc_v,
                    "frac_scans_ge50": 1.0 if max(s_noprec_v, mc_v) >= 0.50 else 0.0,
                    "n_matched_frag": int(n_frag_v),
                    "n_frag": int(n_frag_v),
                    "same_adduct": same_add,
                    "pmz_err_ppm": ppm_err,
                    "n_ge50": int(n_ge50),
                    "n_ge70": int(n_ge70),
                    "n_ge80": int(n_ge80),
                    "gap_to_best": float(max(0.0, best_overall - sim)),
                })
            out_v1[mid] = hits_out_v1
        return out_v1

    s_all, s_noprec, n_frag_d, s_modcos, n_frag_nl = entropy.score_pairs_v2(
        qs_a,
        rs_a,
        mz_a,
        it_a,
        off_a,
        pmz_a,
        eff_tol,
        eff_tol_ppm,
    )
    agg_by_mol = _score_bag_hits(
        q_row_idx,
        r_row_idx,
        s_all,
        s_noprec,
        n_frag_d,
        s_modcos,
        n_frag_nl,
        q_informative,
        mids_col,
        add_col,
        q_neutral,
        lib,
        own_map,
    )
    if not agg_by_mol:
        return {}

    out: dict[str, list[dict]] = {}
    for mid, bucket in agg_by_mol.items():
        ranked = sorted(bucket.items(), key=lambda kv: (-kv[1]["rank_score"], -max(kv[1]["s_noprec"], kv[1]["modcos_nl"]), -kv[1]["s1"]))

        if own_map is None:
            dedup: dict[str, tuple[str, dict]] = {}
            for ik_key, rec in ranked[: max(top_k * 3, 64)]:
                ri = rec["ri"]
                smi = lib.smiles[ri]
                mk = _smi_mk(smi) if smi else None
                key_s = mk or lib.key[ri] or ik_key
                if key_s not in dedup:
                    dedup[key_s] = (lib.ik14[ri] or ik_key, rec)
                if len(dedup) >= top_k:
                    break
            items = [(key_s, ik_key, rec) for key_s, (ik_key, rec) in dedup.items()]
        else:
            items = [(k, lib.ik14[rec["ri"]], rec) for k, rec in ranked[:top_k]]

        if not items:
            continue
        eff_sims = [max(rec["s_noprec"], rec["modcos_nl"]) for _, _, rec in items]
        rk_scores = [rec["rank_score"] for _, _, rec in items]
        n_ge50 = sum(1 for s in eff_sims if s >= 0.50)
        n_ge70 = sum(1 for s in eff_sims if s >= 0.70)
        n_ge80 = sum(1 for s in eff_sims if s >= 0.80)
        best_rk = rk_scores[0]
        second_rk = rk_scores[1] if len(rk_scores) > 1 else 0.0
        best_eff_idx = int(np.argmax(eff_sims))
        best_eff = eff_sims[best_eff_idx]
        second_eff = max((s for j, s in enumerate(eff_sims) if j != best_eff_idx), default=0.0)

        hits_out: list[dict] = []
        for idx_h, (key_s, ik_s, rec) in enumerate(items):
            other_rk = second_rk if idx_h == 0 else best_rk
            margin = float(rec["rank_score"] - other_rk)
            other_eff = second_eff if idx_h == best_eff_idx else best_eff
            sn_margin = float(max(rec["s_noprec"], rec["modcos_nl"]) - other_eff)
            gap_to_best = float(max(0.0, best_rk - rec["rank_score"]))
            ri = rec["ri"]
            hits_out.append({
                "key": key_s,
                "ik14": ik_s,
                "smiles": str(lib.smiles[ri] or ""),
                "s1": float(rec["s1"]),
                "s1_mean": float(rec["s1_mean"]),
                "s2": float(other_rk),
                "margin": margin,
                "s_noprec": float(rec["s_noprec"]),
                "s_noprec_mean": float(rec["s_noprec_mean"]),
                "s_noprec_margin": sn_margin,
                "modcos_nl": float(rec["modcos_nl"]),
                "modcos_nl_mean": float(rec["modcos_nl_mean"]),
                "frac_scans_ge50": float(rec["frac_scans_ge50"]),
                "n_matched_frag": int(rec["n_frag"]),
                "n_frag": int(rec["n_frag"]),
                "same_adduct": float(rec["same_adduct"]),
                "pmz_err_ppm": float(rec["pmz_err_ppm"]),
                "n_ge50": int(n_ge50),
                "n_ge70": int(n_ge70),
                "n_ge80": int(n_ge80),
                "gap_to_best": gap_to_best,
                "rank_score": float(rec["rank_score"]),
            })
        out[mid] = hits_out
    return out


def _feature_map(hit: dict, *, is_v3: bool | None = None) -> dict[str, float]:
    s1 = float(np.clip(float(hit["s1"]), 0.0, 1.0))
    s1_mean = float(np.clip(float(hit.get("s1_mean", s1)), 0.0, 1.0))
    sn = float(np.clip(float(hit["s_noprec"]), 0.0, 1.0))
    sn_mean = float(np.clip(float(hit.get("s_noprec_mean", sn)), 0.0, 1.0))
    mc = float(np.clip(float(hit.get("modcos_nl", 0.0)), 0.0, 1.0))
    mc_mean = float(np.clip(float(hit.get("modcos_nl_mean", mc)), 0.0, 1.0))
    best_frag = max(sn, mc)
    frac50 = float(np.clip(float(hit.get("frac_scans_ge50", 1.0 if best_frag >= 0.50 else 0.0)), 0.0, 1.0))
    n_frag = max(0, int(hit.get("n_matched_frag", hit.get("n_frag", 0))))
    log_nf = float(np.log1p(n_frag))
    raw_ppm = float(hit["pmz_err_ppm"])
    ppm = min(max(raw_ppm, 0.0), 50.0) if np.isfinite(raw_ppm) else 50.0
    ppm_excess = (min(max(ppm - 5.0, 0.0), 45.0) / 10.0) ** 1.5
    n_ge70 = max(0, int(hit["n_ge70"]))
    use_v3 = ("rank_score" in hit) if is_v3 is None else bool(is_v3)
    self_ge70 = (best_frag >= 0.70) if use_v3 else (s1 >= 0.70)
    n_comp = max(0, n_ge70 - (1 if self_ge70 else 0))
    margin = float(hit["margin"])
    sn_margin = float(hit.get("s_noprec_margin", margin))
    gap = max(0.0, float(hit.get("gap_to_best", max(0.0, -margin))))
    return {
        "s1": s1,
        "s1_mean": s1_mean,
        "s1_logodds": float(np.log((s1 + 0.02) / (1.02 - s1))),
        "margin": margin,
        "s_noprec": sn,
        "s_noprec_mean": sn_mean,
        "s_noprec_margin": sn_margin,
        "s_noprec_logodds": float(np.log((sn + 0.02) / (1.02 - sn))),
        "modcos_nl": mc,
        "modcos_nl_mean": mc_mean,
        "modcos_nl_logodds": float(np.log((mc + 0.02) / (1.02 - mc))),
        "frac_scans_ge50": frac50,
        "log1p_n_frag": log_nf,
        "same_adduct": float(hit["same_adduct"]),
        "pmz_err_ppm_scaled": float(ppm / 10.0),
        "pmz_err_ppm_excess": float(ppm_excess),
        "log1p_pmz_err_ppm": float(np.log1p(ppm)),
        "log1p_n_ge70": float(np.log1p(n_ge70)),
        "log1p_n_comp_ge70": float(np.log1p(n_comp)),
        "gap_to_best": gap,
        "best_sim_hinge80": max(0.0, best_frag - 0.80),
        "best_sim_hinge90": max(0.0, best_frag - 0.90),
        "best_sim_x_lognf": best_frag * log_nf,
        "sn_hinge70": max(0.0, sn - 0.70),
        "sn_hinge85": max(0.0, sn - 0.85),
        "mc_hinge70": max(0.0, mc - 0.70),
        "mc_hinge85": max(0.0, mc - 0.85),
        "gap_near_tie": max(0.0, 0.05 - gap),
    }


def hit_features(
    hit: dict,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    *,
    is_v3: bool | None = None,
) -> np.ndarray:
    fm = _feature_map(hit, is_v3=is_v3)
    return np.array([fm[name] for name in feature_names], dtype=np.float64)


@dataclass(frozen=True)
class C1Gate:
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    spread: tuple[float, ...]
    weight: tuple[float, ...]
    bias: float
    fold_generation: str = "s2"
    held_fold: int = 0
    min_s1: float = 0.45
    neural_temp: float = 1.0
    prior_odds_scale: float = 1.0
    max_lib_prob: float = 0.98
    absent_floor: float = 0.15
    schema_version: str = C1_GATE_SCHEMA_V1
    rank_aware: bool = False
    cal_scale: float = 1.0
    cal_bias: float = 0.0
    mlp_w1: tuple[tuple[float, ...], ...] = ()
    mlp_b1: tuple[float, ...] = ()
    mlp_w2: tuple[float, ...] = ()

    @property
    def is_v3(self) -> bool:
        return self.schema_version == C1_GATE_SCHEMA_V3 or self.rank_aware

    def raw_logit_from_vec(self, x: np.ndarray) -> float:
        mean = np.asarray(self.mean, dtype=np.float64)
        spread = np.asarray(self.spread, dtype=np.float64)
        w = np.asarray(self.weight, dtype=np.float64)
        z = (x - mean) / spread
        logit = float(z @ w + self.bias)
        if self.mlp_w1 and self.mlp_b1 and self.mlp_w2:
            w1 = np.asarray(self.mlp_w1, dtype=np.float64)
            b1 = np.asarray(self.mlp_b1, dtype=np.float64)
            w2 = np.asarray(self.mlp_w2, dtype=np.float64)
            logit += float(np.tanh(w1 @ z + b1) @ w2)
        return logit

    def raw_logit(self, hit: dict) -> float:
        return self.raw_logit_from_vec(hit_features(hit, self.feature_names, is_v3=self.is_v3))

    def predict_prob(self, hit: dict) -> float:
        if self.is_v3:
            gate_sim = max(
                float(hit["s1"]),
                float(hit.get("s_noprec", 0.0)),
                float(hit.get("modcos_nl", 0.0)),
            )
            if gate_sim < self.min_s1:
                return 0.0
        elif float(hit["s1"]) < self.min_s1:
            return 0.0
        logit = self.cal_scale * self.raw_logit(hit) + self.cal_bias
        if self.prior_odds_scale != 1.0:
            logit += float(np.log(max(self.prior_odds_scale, 1e-6)))
        p = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
        return float(min(p, self.max_lib_prob))

    def to_dict(self) -> dict:
        d = {
            "feature_names": list(self.feature_names),
            "mean": list(self.mean),
            "spread": list(self.spread),
            "weight": list(self.weight),
            "bias": float(self.bias),
            "fold_generation": self.fold_generation,
            "held_fold": int(self.held_fold),
            "min_s1": float(self.min_s1),
            "neural_temp": float(self.neural_temp),
            "prior_odds_scale": float(self.prior_odds_scale),
            "max_lib_prob": float(self.max_lib_prob),
            "absent_floor": float(self.absent_floor),
        }
        if self.is_v3 or self.cal_scale != 1.0 or self.cal_bias != 0.0 or self.mlp_w1:
            d["schema_version"] = self.schema_version
            d["rank_aware"] = bool(self.rank_aware)
            d["cal_scale"] = float(self.cal_scale)
            d["cal_bias"] = float(self.cal_bias)
            if self.mlp_w1 and self.mlp_b1 and self.mlp_w2:
                d["mlp_w1"] = [list(row) for row in self.mlp_w1]
                d["mlp_b1"] = list(self.mlp_b1)
                d["mlp_w2"] = list(self.mlp_w2)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> C1Gate:
        mlp_w1 = tuple(tuple(float(v) for v in row) for row in d.get("mlp_w1", ()))
        mlp_b1 = tuple(float(v) for v in d.get("mlp_b1", ()))
        mlp_w2 = tuple(float(v) for v in d.get("mlp_w2", ()))
        schema_version = str(d.get("schema_version", C1_GATE_SCHEMA_V1))
        rank_aware = bool(d.get("rank_aware", schema_version == C1_GATE_SCHEMA_V3))
        return cls(
            feature_names=tuple(d["feature_names"]),
            mean=tuple(float(v) for v in d["mean"]),
            spread=tuple(float(v) for v in d["spread"]),
            weight=tuple(float(v) for v in d["weight"]),
            bias=float(d["bias"]),
            fold_generation=str(d.get("fold_generation", "s2")),
            held_fold=int(d.get("held_fold", 0)),
            min_s1=float(d.get("min_s1", 0.45)),
            neural_temp=float(d.get("neural_temp", 1.0)),
            prior_odds_scale=float(d.get("prior_odds_scale", 1.0)),
            max_lib_prob=float(d.get("max_lib_prob", 0.98)),
            absent_floor=float(d.get("absent_floor", 0.15)),
            schema_version=schema_version,
            rank_aware=rank_aware,
            cal_scale=float(d.get("cal_scale", 1.0)),
            cal_bias=float(d.get("cal_bias", 0.0)),
            mlp_w1=mlp_w1,
            mlp_b1=mlp_b1,
            mlp_w2=mlp_w2,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> C1Gate:
        return cls.from_dict(json.loads(path.read_text()))


def _fit_platt_calibration(logits: np.ndarray, y: np.ndarray, sw: np.ndarray) -> tuple[float, float]:
    lg = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    wv = np.asarray(sw, dtype=np.float64)
    wv = wv / max(float(wv.sum()), 1e-12) * len(yv)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        z = np.clip(a * lg + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = float(np.sum(wv * (np.logaddexp(0.0, z) - yv * z)) / len(yv))
        reg = 1e-4 * ((a - 1.0) ** 2 + b * b)
        diff = wv * (p - yv) / len(yv)
        ga = float(np.sum(diff * lg)) + 2e-4 * (a - 1.0)
        gb = float(np.sum(diff)) + 2e-4 * b
        return nll + reg, np.array([ga, gb], dtype=np.float64)

    res = minimize(
        loss_and_grad,
        np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.1, 10.0), (-5.0, 5.0)],
    )
    return float(res.x[0]), float(res.x[1])


def _fit_base_params(
    z: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    l2: float,
    nonneg_features: tuple[str, ...],
    nonpos_features: tuple[str, ...],
    hidden_dim: int,
    seed: int,
) -> tuple[np.ndarray, float, tuple[tuple[float, ...], ...], tuple[float, ...], tuple[float, ...]]:
    n, d = z.shape
    nonneg_set = set(nonneg_features)
    nonpos_set = set(nonpos_features)
    lin_bounds: list[tuple[float | None, float | None]] = []
    for name in feature_names:
        if name in nonneg_set:
            lin_bounds.append((0.0, None))
        elif name in nonpos_set:
            lin_bounds.append((None, 0.0))
        else:
            lin_bounds.append((None, None))
    lin_bounds.append((None, None))

    pos_rate = float(np.clip(np.sum(sw * y) / max(float(sw.sum()), 1e-12), 1e-4, 1.0 - 1e-4))
    init_b = float(np.log(pos_rate / (1.0 - pos_rate)))

    def lin_loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = np.clip(z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / n)
        reg = float(0.5 * l2 * np.sum(w * w) / n)
        diff = sw * (p - y) / n
        gw = z.T @ diff + (l2 / n) * w
        gb = float(diff.sum())
        return nll + reg, np.concatenate([gw, [gb]])

    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[d] = init_b
    res_lin = minimize(lin_loss_grad, x0, jac=True, method="L-BFGS-B", bounds=lin_bounds)
    w_lin = res_lin.x[:d].copy()
    b_lin = float(res_lin.x[d])

    if hidden_dim <= 0:
        return w_lin, b_lin, (), (), ()

    h = int(hidden_dim)
    constrained_mask = np.array([name in nonneg_set or name in nonpos_set for name in feature_names], dtype=np.bool_)
    col_mask = (~constrained_mask).astype(np.float64)
    if int(col_mask.sum()) <= 1:
        raise ValueError(f"hidden_dim={h} requires at least 2 unconstrained features, got {int(col_mask.sum())}")
    rng = np.random.default_rng(seed)
    best_res = None
    n_w1 = h * d
    bounds_mlp = list(lin_bounds) + [(None, None)] * (n_w1 + h + h)

    def mlp_loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        w1 = params[d + 1 : d + 1 + n_w1].reshape(h, d) * col_mask[None, :]
        b1 = params[d + 1 + n_w1 : d + 1 + n_w1 + h]
        w2 = params[d + 1 + n_w1 + h :]
        pre = z @ w1.T + b1[None, :]
        act = np.tanh(pre)
        logits = np.clip(z @ w + b + act @ w2, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / n)
        reg = float(0.5 * l2 * (np.sum(w * w) + np.sum(w1 * w1) + np.sum(w2 * w2)) / n)
        diff = sw * (p - y) / n
        gw = z.T @ diff + (l2 / n) * w
        gb = float(diff.sum())
        gw2 = act.T @ diff + (l2 / n) * w2
        d_pre = (diff[:, None] * w2[None, :]) * (1.0 - act * act)
        gw1 = (d_pre.T @ z) * col_mask[None, :] + (l2 / n) * w1
        gb1 = d_pre.sum(axis=0)
        return nll + reg, np.concatenate([gw, [gb], gw1.reshape(-1), gb1, gw2])

    for _ in range(3):
        p0 = np.zeros(d + 1 + n_w1 + h + h, dtype=np.float64)
        p0[:d] = w_lin
        p0[d] = b_lin
        w1_init = rng.normal(0.0, 0.25 / np.sqrt(max(d, 1)), size=(h, d)) * col_mask[None, :]
        b1_init = rng.normal(0.0, 0.1, size=h)
        w2_init = rng.normal(0.0, 0.1 / np.sqrt(max(h, 1)), size=h)
        p0[d + 1 : d + 1 + n_w1] = w1_init.reshape(-1)
        p0[d + 1 + n_w1 : d + 1 + n_w1 + h] = b1_init
        p0[d + 1 + n_w1 + h :] = w2_init
        r = minimize(mlp_loss_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds_mlp, options={"maxiter": 400})
        if best_res is None or r.fun < best_res.fun:
            best_res = r

    px = best_res.x
    w_f = px[:d]
    b_f = float(px[d])
    w1_f = px[d + 1 : d + 1 + n_w1].reshape(h, d) * col_mask[None, :]
    b1_f = px[d + 1 + n_w1 : d + 1 + n_w1 + h]
    w2_f = px[d + 1 + n_w1 + h :]
    return (
        w_f,
        b_f,
        tuple(tuple(float(v) for v in row) for row in w1_f.tolist()),
        tuple(float(v) for v in b1_f.tolist()),
        tuple(float(v) for v in w2_f.tolist()),
    )


def fit_c1_gate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    l2: float = 1.0,
    held_fold: int = 0,
    fold_generation: str = "s2",
    min_s1: float = 0.45,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    schema_version: str = C1_GATE_SCHEMA_V1,
    rank_aware: bool = False,
    nonneg_features: tuple[str, ...] = ("same_adduct",),
    nonpos_features: tuple[str, ...] = (),
    hidden_dim: int = 0,
    calibrate: bool = False,
    cv_groups: np.ndarray | None = None,
    seed: int = 0,
) -> C1Gate:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[1] != len(feature_names):
        raise ValueError(f"x has {x.shape[1]} columns but feature_names has {len(feature_names)}")
    sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12) * len(y)
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / spread

    w_f, b_f, mlp_w1, mlp_b1, mlp_w2 = _fit_base_params(
        z,
        y,
        sw,
        feature_names,
        l2=l2,
        nonneg_features=nonneg_features,
        nonpos_features=nonpos_features,
        hidden_dim=hidden_dim,
        seed=seed,
    )
    gate = C1Gate(
        feature_names=tuple(feature_names),
        mean=tuple(float(v) for v in mean),
        spread=tuple(float(v) for v in spread),
        weight=tuple(float(v) for v in w_f),
        bias=float(b_f),
        fold_generation=fold_generation,
        held_fold=held_fold,
        min_s1=min_s1,
        schema_version=schema_version,
        rank_aware=rank_aware,
        mlp_w1=mlp_w1,
        mlp_b1=mlp_b1,
        mlp_w2=mlp_w2,
    )

    if calibrate:
        oof_logits = np.empty(len(y), dtype=np.float64)
        uniq_g = np.unique(cv_groups) if cv_groups is not None else np.array([], dtype=np.int64)
        if len(uniq_g) >= 2:
            for g in uniq_g.tolist():
                val_m = cv_groups == g
                tr_m = ~val_m
                if tr_m.sum() < 10 or y[tr_m].sum() < 1 or (1.0 - y[tr_m]).sum() < 1:
                    oof_logits[val_m] = np.array([gate.raw_logit_from_vec(row) for row in x[val_m]], dtype=np.float64)
                    continue
                m_tr = x[tr_m].mean(axis=0)
                s_tr = np.maximum(x[tr_m].std(axis=0), 1e-6)
                z_tr = (x[tr_m] - m_tr) / s_tr
                sw_tr = sw[tr_m]
                sw_tr = sw_tr / max(float(sw_tr.sum()), 1e-12) * len(sw_tr)
                wf_g, bf_g, mw1_g, mb1_g, mw2_g = _fit_base_params(
                    z_tr,
                    y[tr_m],
                    sw_tr,
                    feature_names,
                    l2=l2,
                    nonneg_features=nonneg_features,
                    nonpos_features=nonpos_features,
                    hidden_dim=hidden_dim,
                    seed=seed,
                )
                sub_g = C1Gate(
                    feature_names=tuple(feature_names),
                    mean=tuple(float(v) for v in m_tr),
                    spread=tuple(float(v) for v in s_tr),
                    weight=tuple(float(v) for v in wf_g),
                    bias=float(bf_g),
                    mlp_w1=mw1_g,
                    mlp_b1=mb1_g,
                    mlp_w2=mw2_g,
                )
                oof_logits[val_m] = np.array([sub_g.raw_logit_from_vec(row) for row in x[val_m]], dtype=np.float64)
        else:
            oof_logits = np.array([gate.raw_logit_from_vec(row) for row in x], dtype=np.float64)
        cal_scale, cal_bias = _fit_platt_calibration(oof_logits, y, sw)
        gate = replace(gate, cal_scale=cal_scale, cal_bias=cal_bias)

    return gate


def fuse_bayes(
    cat_keys: list[str],
    cat_scores: np.ndarray,
    lib_hits: list[dict] | None,
    gate: C1Gate,
    *,
    max_rank: int = 25,
    cat_smiles: list[str] | None = None,
    top_lib_hits: int | None = None,
    mode: str = "mixture",
    eps_cat: float = 1.0,
    scored_in_slate: bool = False,
) -> list[tuple[str, str | None, float]]:
    eff_top_lib = (8 if gate.is_v3 else 3) if top_lib_hits is None else int(top_lib_hits)
    best_cat: dict[str, tuple[float, str | None]] = {}
    for i, (k, sc) in enumerate(zip(cat_keys, np.asarray(cat_scores, dtype=np.float64).tolist(), strict=True)):
        if not k:
            continue
        smi = cat_smiles[i] if cat_smiles is not None else None
        prev = best_cat.get(k)
        if prev is None or sc > prev[0]:
            best_cat[k] = (sc, smi)

    q_probs: dict[str, float] = {}
    if best_cat:
        ks = list(best_cat.keys())
        vals = np.array([best_cat[k][0] for k in ks], dtype=np.float64) * gate.neural_temp
        vals = vals - float(vals.max())
        ex = np.exp(np.clip(vals, -60.0, 0.0))
        ex = ex / max(float(ex.sum()), 1e-12)
        for k, p in zip(ks, ex.tolist(), strict=True):
            q_probs[k] = p

    u = 1.0 / max(len(q_probs), 1)
    lib_p: dict[str, tuple[float, str | None]] = {}
    if lib_hits and eff_top_lib > 0:
        raw_best: dict[str, tuple[float, str | None]] = {}
        for idx_h, h in enumerate(lib_hits[:eff_top_lib]):
            p = gate.predict_prob(h)
            if p <= 0.0:
                continue
            if not gate.is_v3 and idx_h > 0:
                p *= 0.5
            k = str(h["key"])
            if not scored_in_slate and k not in best_cat and p < gate.absent_floor:
                continue
            if mode == "bayes_odds" and k in q_probs:
                p *= (q_probs[k] + eps_cat * u) / (q_probs[k] + u)
            prev_l = raw_best.get(k)
            smi_h = h.get("smiles") or None
            if prev_l is None or p > prev_l[0]:
                raw_best[k] = (p, smi_h or (prev_l[1] if prev_l else None))
        if raw_best:
            max_p = max(p for p, _ in raw_best.values())
            p_bag = min(gate.max_lib_prob, max_p)
            odds = {k: p / max(1.0 - min(p, 1.0 - 1e-6), 1e-6) for k, (p, _) in raw_best.items()}
            tot_odds = sum(odds.values())
            if tot_odds > 0.0:
                for k, (_, smi) in raw_best.items():
                    lib_p[k] = (p_bag * (odds[k] / tot_odds), smi)

    p_lib_tot = sum(p for p, _ in lib_p.values())
    rem = max(0.0, 1.0 - p_lib_tot)

    combined: dict[str, tuple[float, str | None]] = {}
    for k, q in q_probs.items():
        smi = best_cat[k][1]
        if k in lib_p:
            pl_k, smi_l = lib_p[k]
            if not smi and smi_l:
                smi = smi_l
            score = pl_k * max(q, 1e-3) + rem * q if mode == "bayes_product" else pl_k + rem * q
        else:
            score = rem * q
        combined[k] = (score, smi)

    for k, (pl_k, smi) in lib_p.items():
        if k not in combined:
            combined[k] = (pl_k, smi)

    ordered = sorted(combined.items(), key=lambda kv: -kv[1][0])[:max_rank]
    return [(k, smi, float(sc)) for k, (sc, smi) in ordered]
