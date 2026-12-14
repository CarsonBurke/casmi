from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from numba import njit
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
FEATURE_NAMES = (
    "s1",
    "margin",
    "s_noprec",
    "log1p_n_frag",
    "same_adduct",
    "pmz_err_ppm_scaled",
    "log1p_n_comp_ge70",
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


@njit(cache=True)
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
    cut1 = p1 - 0.5 if np.isfinite(p1) else 1e9
    cut2 = p2 - 0.5 if np.isfinite(p2) else 1e9
    k1 = m1 < cut1
    k2 = m2 < cut2
    a_m, a_i = m1[k1], i1[k1]
    b_m, b_i = m2[k2], i2[k2]
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    sim = entropy.similarity(a_m, a_i, b_m, b_i, tol, tol_ppm)
    ppm_frac = tol_ppm * 1e-6 if tol_ppm > 0.0 else 0.0
    if ppm_frac >= 0.5:
        ppm_frac = 0.5
    matched = 0
    start = 0
    for x in range(n1):
        mx = a_m[x]
        if ppm_frac > 0.0:
            pm_tol = mx * ppm_frac
            lo_tol = tol if tol >= pm_tol else pm_tol
            hi_ppm = mx / (1.0 - ppm_frac)
            hi_da = mx + tol
            hi_mz = hi_da if hi_da >= hi_ppm else hi_ppm
        else:
            lo_tol = tol
            hi_mz = mx + tol
        while start < n2 and b_m[start] < mx - lo_tol:
            start += 1
        if start < n2 and b_m[start] <= hi_mz:
            matched += 1
            start += 1
    return sim, matched


class LibraryIndex:
    def __init__(self, train_path: Path, *, ext_lib_dir: Path | None = None) -> None:
        self.train_path = Path(train_path)
        cols = ["inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "ionization_mode", "adduct"]
        meta = pl.scan_parquet(self.train_path).select(cols).collect()
        formulas = meta["molecular_formula"].unique().to_list()
        f_mass = {f: formula_mass(f) for f in formulas}
        self.n_train = meta.height
        self.n_ext = 0
        self.ext_spectra_path: Path | None = None
        self.ext_parquet_rows = np.zeros(0, dtype=np.int64)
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

        self.n = self.n_train + self.n_ext
        self.row_ids = (
            np.concatenate([np.arange(self.n_train, dtype=np.int64), -np.arange(1, self.n_ext + 1, dtype=np.int64)])
            if self.n_ext > 0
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
            raw = pq.ParquetFile(self.train_path)
            base = 0
            for g in range(raw.num_row_groups):
                n = raw.metadata.row_group(g).num_rows
                sel = miss_train[(miss_train >= base) & (miss_train < base + n)]
                if len(sel):
                    got = pl.from_arrow(raw.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"]))[sel - base]
                    for r, a, b in zip(sel.tolist(), got["ms2_mzs"].to_list(), got["ms2_normalized_intensities"].to_list(), strict=True):
                        ma = np.asarray(a if a is not None else (), dtype=np.float32)
                        ib = np.asarray(b if b is not None else (), dtype=np.float32)
                        k = min(len(ma), len(ib))
                        peaks[r] = (ma[:k], ib[:k])
                base += n
        miss_ext = missing[missing >= self.n_train]
        if len(miss_ext) and self.ext_spectra_path is not None:
            pq_rows = self.ext_parquet_rows[miss_ext - self.n_train]
            ord_e = np.argsort(pq_rows, kind="stable")
            pq_sorted = pq_rows[ord_e]
            idx_sorted = miss_ext[ord_e]
            raw_ext = pq.ParquetFile(self.ext_spectra_path)
            base = 0
            for g in range(raw_ext.num_row_groups):
                n = raw_ext.metadata.row_group(g).num_rows
                mask_g = (pq_sorted >= base) & (pq_sorted < base + n)
                if mask_g.any():
                    sel_pq = pq_sorted[mask_g]
                    sel_idx = idx_sorted[mask_g]
                    got = pl.from_arrow(raw_ext.read_row_group(g, columns=["mz", "intensity"]))[sel_pq - base]
                    for r, a, b in zip(sel_idx.tolist(), got["mz"].to_list(), got["intensity"].to_list(), strict=True):
                        ma = np.asarray(a if a is not None else (), dtype=np.float32)
                        ib = np.asarray(b if b is not None else (), dtype=np.float32)
                        k = min(len(ma), len(ib))
                        peaks[r] = (ma[:k], ib[:k])
                base += n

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
    tol: float = entropy.TOL,
    tol_ppm: float = 0.0,
    centroid_da: float = 0.0,
) -> dict[str, list[dict]]:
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

    def _score_all(shift_pos: bool, neutral_arr: np.ndarray, strict_window: float) -> tuple[dict[str, dict[str, tuple[float, int, int, int, int]]], np.ndarray, np.ndarray, np.ndarray]:
        mzs_l: list[np.ndarray] = []
        its_l: list[np.ndarray] = []
        lens_l: list[int] = []
        where: dict[tuple[str, int], int] = {}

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
            pmz_f = float(pmz_raw) - (ELECTRON if (shift_pos and q_pol[i] > 0) else 0.0)
            mz_q = np.asarray(mzs_col[i] or [], dtype=np.float64) - (ELECTRON if (shift_pos and q_pol[i] > 0) else 0.0)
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
            return {}, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        off_a = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
        mz_a = np.concatenate(mzs_l) if mzs_l else np.zeros(0, dtype=np.float32)
        it_a = np.concatenate(its_l) if its_l else np.zeros(0, dtype=np.float32)
        sims_a = entropy.score_pairs(
            np.array(qs, dtype=np.int64),
            np.array(rs, dtype=np.int64),
            mz_a,
            it_a,
            off_a,
            tol,
            tol_ppm,
        )
        best: dict[str, dict[str, tuple[float, int, int, int, int]]] = {}
        for qi, ri, q_s, r_s, sim in zip(q_row_idx, r_row_idx, qs, rs, sims_a.tolist(), strict=True):
            ik = lib.ik14[ri]
            if not ik:
                continue
            mid = mids_col[qi]
            k = own_map.get(ik, ik) if own_map is not None else ik
            bucket = best.setdefault(mid, {})
            prev = bucket.get(k)
            if prev is None or sim > prev[0]:
                bucket[k] = (float(sim), qi, ri, q_s, r_s)
        return best, off_a, mz_a, it_a

    best_by_mol, off, mz_cat, it_cat = _score_all(init_shift, q_neutral, fetch_window)
    if not best_by_mol:
        return {}

    eff_shift = init_shift
    if auto_shift:
        err_raw: list[float] = []
        err_sh: list[float] = []
        for bucket in best_by_mol.values():
            best_rec = max(bucket.values(), key=lambda x: x[0])
            sim_b, qi_b, ri_b, _, _ = best_rec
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
        best_by_mol, off, mz_cat, it_cat = _score_all(eff_shift, q_neutral, window_da)
        if not best_by_mol:
            return {}

    out: dict[str, list[dict]] = {}
    for mid, bucket in best_by_mol.items():
        ranked = sorted(bucket.items(), key=lambda kv: -kv[1][0])
        if own_map is None:
            dedup: dict[str, tuple[str, tuple[float, int, int, int, int]]] = {}
            for ik_key, rec in ranked[: max(top_k * 3, 64)]:
                smi = lib.smiles[rec[2]]
                mk = _smi_mk(smi) if smi else None
                key_s = mk or lib.key[rec[2]] or ik_key
                if key_s not in dedup:
                    dedup[key_s] = (ik_key, rec)
                if len(dedup) >= top_k:
                    break
            items = [(key_s, ik_key, rec) for key_s, (ik_key, rec) in dedup.items()]
        else:
            items = [(k, lib.ik14[rec[2]], rec) for k, rec in ranked[:top_k]]

        scores = [rec[0] for _, _, rec in items]
        n_ge50 = sum(1 for s in scores if s >= 0.50)
        n_ge70 = sum(1 for s in scores if s >= 0.70)
        n_ge80 = sum(1 for s in scores if s >= 0.80)
        best_overall = scores[0] if scores else 0.0
        second_overall = scores[1] if len(scores) > 1 else 0.0

        hits_out: list[dict] = []
        for idx_h, (key_s, ik_s, (sim, qi, ri, q_s, r_s)) in enumerate(items):
            other_best = second_overall if idx_h == 0 else best_overall
            margin = float(sim - other_best)
            if sim >= 0.30:
                pmz_q = float(pmz_col[qi]) - (ELECTRON if (eff_shift and q_pol[qi] > 0) else 0.0)
                pmz_r = float(lib.precursor[ri])
                s_noprec, n_frag = _noprec_stats(
                    mz_cat[off[q_s] : off[q_s + 1]],
                    it_cat[off[q_s] : off[q_s + 1]],
                    pmz_q,
                    mz_cat[off[r_s] : off[r_s + 1]],
                    it_cat[off[r_s] : off[r_s + 1]],
                    pmz_r,
                    tol,
                    tol_ppm,
                )
            else:
                s_noprec, n_frag = 0.0, 0
            qn = float(q_neutral[qi])
            rm = float(lib.mass[ri])
            ppm_err = float(abs(qn - rm) / max(qn, 1.0) * 1e6) if (np.isfinite(qn) and np.isfinite(rm)) else 50.0
            q_add_norm = normalize_adduct_alias(str(add_col[qi] or ""))
            r_add_norm = normalize_adduct_alias(str(lib.adduct[ri] or ""))
            same_add = 1.0 if (q_add_norm == r_add_norm and q_add_norm) else 0.0
            hits_out.append({
                "key": key_s,
                "ik14": ik_s,
                "smiles": lib.smiles[ri],
                "s1": float(sim),
                "s2": float(other_best),
                "margin": margin,
                "s_noprec": float(s_noprec),
                "n_matched_frag": int(n_frag),
                "same_adduct": same_add,
                "pmz_err_ppm": ppm_err,
                "n_ge50": int(n_ge50),
                "n_ge70": int(n_ge70),
                "n_ge80": int(n_ge80),
            })
        out[mid] = hits_out
    return out


def _feature_map(hit: dict) -> dict[str, float]:
    s1 = float(np.clip(float(hit["s1"]), 0.0, 1.0))
    sn = float(np.clip(float(hit["s_noprec"]), 0.0, 1.0))
    ppm = min(max(float(hit["pmz_err_ppm"]), 0.0), 50.0)
    n_ge70 = max(0, int(hit["n_ge70"]))
    n_comp = max(0, n_ge70 - (1 if s1 >= 0.70 else 0))
    return {
        "s1": s1,
        "s1_logodds": float(np.log((s1 + 0.02) / (1.02 - s1))),
        "margin": float(hit["margin"]),
        "s_noprec": sn,
        "s_noprec_logodds": float(np.log((sn + 0.02) / (1.02 - sn))),
        "log1p_n_frag": float(np.log1p(max(0, int(hit["n_matched_frag"])))),
        "same_adduct": float(hit["same_adduct"]),
        "pmz_err_ppm_scaled": float(ppm / 10.0),
        "log1p_pmz_err_ppm": float(np.log1p(ppm)),
        "log1p_n_ge70": float(np.log1p(n_ge70)),
        "log1p_n_comp_ge70": float(np.log1p(n_comp)),
    }


def hit_features(hit: dict, feature_names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    fm = _feature_map(hit)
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

    def predict_prob(self, hit: dict) -> float:
        if float(hit["s1"]) < self.min_s1:
            return 0.0
        x = hit_features(hit, self.feature_names)
        mean = np.asarray(self.mean, dtype=np.float64)
        spread = np.asarray(self.spread, dtype=np.float64)
        w = np.asarray(self.weight, dtype=np.float64)
        logit = float(((x - mean) / spread) @ w + self.bias)
        if self.prior_odds_scale != 1.0:
            logit += float(np.log(max(self.prior_odds_scale, 1e-6)))
        p = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
        return float(min(p, self.max_lib_prob))

    def to_dict(self) -> dict:
        return {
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

    @classmethod
    def from_dict(cls, d: dict) -> C1Gate:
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
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> C1Gate:
        return cls.from_dict(json.loads(path.read_text()))


def fit_c1_gate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    l2: float = 1.0,
    held_fold: int = 0,
    fold_generation: str = "s2",
    min_s1: float = 0.45,
) -> C1Gate:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sw = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = sw / max(float(sw.sum()), 1e-12) * len(y)
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / spread
    d = z.shape[1]

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = np.clip(z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = float(np.sum(sw * (np.logaddexp(0.0, logits) - y * logits)) / len(y))
        reg = float(0.5 * l2 * np.sum(w * w) / len(y))
        diff = sw * (p - y) / len(y)
        gw = z.T @ diff + (l2 / len(y)) * w
        gb = float(diff.sum())
        return nll + reg, np.concatenate([gw, [gb]])

    x0 = np.zeros(d + 1, dtype=np.float64)
    pos_rate = float(np.clip(np.sum(sw * y) / max(float(sw.sum()), 1e-12), 1e-4, 1.0 - 1e-4))
    x0[d] = float(np.log(pos_rate / (1.0 - pos_rate)))
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B")
    return C1Gate(
        feature_names=FEATURE_NAMES,
        mean=tuple(float(v) for v in mean),
        spread=tuple(float(v) for v in spread),
        weight=tuple(float(v) for v in res.x[:d]),
        bias=float(res.x[d]),
        fold_generation=fold_generation,
        held_fold=held_fold,
        min_s1=min_s1,
    )


def fuse_bayes(
    cat_keys: list[str],
    cat_scores: np.ndarray,
    lib_hits: list[dict] | None,
    gate: C1Gate,
    *,
    max_rank: int = 25,
    cat_smiles: list[str] | None = None,
    top_lib_hits: int = 3,
    mode: str = "mixture",
    eps_cat: float = 1.0,
) -> list[tuple[str, str | None, float]]:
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
    if lib_hits:
        raw_p: list[tuple[str, float, str | None]] = []
        for idx_h, h in enumerate(lib_hits[:top_lib_hits]):
            p = gate.predict_prob(h)
            if p <= 0.0:
                continue
            if idx_h > 0:
                p *= 0.5
            k = str(h["key"])
            if k not in best_cat and p < gate.absent_floor:
                continue
            if mode == "bayes_odds" and k in q_probs:
                p *= (q_probs[k] + eps_cat * u) / (q_probs[k] + u)
            raw_p.append((k, p, h.get("smiles")))
        tot_p = sum(p for _, p, _ in raw_p)
        scale = min(1.0, gate.max_lib_prob / tot_p) if tot_p > 0.0 else 1.0
        for k, p, smi in raw_p:
            lib_p[k] = (p * scale, smi)

    p_lib_tot = sum(p for p, _ in lib_p.values())
    rem = max(0.0, 1.0 - p_lib_tot)

    combined: dict[str, tuple[float, str | None]] = {}
    for k, q in q_probs.items():
        smi = best_cat[k][1]
        if k in lib_p:
            pl_k = lib_p[k][0]
            score = pl_k * max(q, 1e-3) + rem * q if mode == "bayes_product" else pl_k + rem * q
        else:
            score = rem * q
        combined[k] = (score, smi)

    for k, (pl_k, smi) in lib_p.items():
        if k not in combined:
            combined[k] = (pl_k, smi)

    ordered = sorted(combined.items(), key=lambda kv: -kv[1][0])[:max_rank]
    return [(k, smi, float(sc)) for k, (sc, smi) in ordered]
