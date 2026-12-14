from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from numba import njit

from casmi.core.cache import random_access
from casmi.core.chem import ELEMENTS
from casmi.models.forward.isotopes import ISOTOPES, NUCLIDES

SIDECAR_SCHEMA = "precursor-iso-v1"
FEATURE_NAMES = ("i_m0", "i_m1", "i_m2_heavy", "i_m2_c13", "i_m3", "has_prec_iso")
SCORE_NAMES = ("res_m1", "res_m2_c13", "res_m2_heavy", "ll_m1", "ll_m2_c13", "ll_m2_heavy", "ll_total")

DEFAULT_TOL_DA = 0.015
DM_C13 = NUCLIDES["C"][1][0] - NUCLIDES["C"][0][0]
DM_S34 = NUCLIDES["S"][2][0] - NUCLIDES["S"][0][0]
DM_CL37 = NUCLIDES["Cl"][1][0] - NUCLIDES["Cl"][0][0]
DM_BR81 = NUCLIDES["Br"][1][0] - NUCLIDES["Br"][0][0]
DM_O18 = NUCLIDES["O"][2][0] - NUCLIDES["O"][0][0]
DM_C13_2 = 2.0 * DM_C13
M2_HEAVY_LO = 1.985
M2_SPLIT = 2.001
M2_C13_HI = 2.015
DM_M3_CENTER = 3.005
MAX_ISO_RATIO = 100.0

ISO_EPS = 0.02
SIGMA_M1 = 0.50
SIGMA_M2_C13 = 0.60
SIGMA_M2_HEAVY = 0.45
M2_UNOBSERVED_WEIGHT = 0.25


def _data_root() -> Path:
    root = Path(__file__).resolve().parents[3]
    data_dir = root / "data"
    if data_dir.exists():
        return data_dir
    git_marker = root / ".git"
    if git_marker.is_file():
        try:
            line = git_marker.read_text(encoding="utf-8").strip()
            if line.startswith("gitdir:"):
                gd = Path(line.split(":", 1)[1].strip())
                gd = (root / gd).resolve() if not gd.is_absolute() else gd.resolve()
                if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                    main_data = gd.parent.parent.parent / "data"
                    if main_data.is_dir():
                        return main_data
        except OSError:
            pass
    return data_dir


SIDECAR_PATH = _data_root() / "corpus/precursor_iso_sidecar_v1.npy"


def _build_r2_split() -> tuple[np.ndarray, np.ndarray]:
    heavy = np.zeros(len(ELEMENTS), dtype=np.float64)
    light = np.zeros(len(ELEMENTS), dtype=np.float64)
    for i, elem in enumerate(ELEMENTS):
        nuc = NUCLIDES.get(elem, ())
        if not nuc:
            continue
        (m0, a0), rest = nuc[0], nuc[1:]
        for m, a in rest:
            if round(m - m0) == 2:
                ratio = a / a0
                if (m - m0) < M2_SPLIT:
                    heavy[i] += ratio
                else:
                    light[i] += ratio
    assert np.allclose(heavy + light, ISOTOPES[:, 4], atol=1e-12)
    return heavy, light


R1_VEC = ISOTOPES[:, 0].astype(np.float64, copy=True)
R1SQ_VEC = ISOTOPES[:, 2].astype(np.float64, copy=True)
R2_HEAVY_VEC, R2_LIGHT_VEC = _build_r2_split()


@njit(cache=True)
def _extract_scan(
    pmz: float,
    mzs: np.ndarray,
    intens: np.ndarray,
    start: int,
    stop: int,
    tol_da: float,
) -> tuple[float, float, float, float, float, float]:
    if not np.isfinite(pmz) or pmz <= 0.0 or stop <= start:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    base = 0.0
    s0 = 0.0
    s1 = 0.0
    s2h = 0.0
    s2c = 0.0
    s3 = 0.0
    m1_lo = DM_C13 - tol_da
    m1_hi = DM_C13 + tol_da
    m3_lo = DM_M3_CENTER - tol_da
    m3_hi = DM_M3_CENTER + tol_da
    for j in range(start, stop):
        mz = mzs[j]
        iv = intens[j]
        if iv <= 0.0 or mz <= 0.0 or not np.isfinite(mz) or not np.isfinite(iv):
            continue
        if iv > base:
            base = iv
        dm = mz - pmz
        if -tol_da <= dm <= tol_da:
            s0 += iv
        elif m1_lo <= dm <= m1_hi:
            s1 += iv
        elif M2_HEAVY_LO <= dm < M2_SPLIT:
            s2h += iv
        elif M2_SPLIT <= dm <= M2_C13_HI:
            s2c += iv
        elif m3_lo <= dm <= m3_hi:
            s3 += iv
    if base <= 0.0 or s0 <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    i_m0 = s0 / base
    if i_m0 > MAX_ISO_RATIO:
        i_m0 = MAX_ISO_RATIO
    i_m1 = s1 / s0
    if i_m1 > MAX_ISO_RATIO:
        i_m1 = MAX_ISO_RATIO
    i_m2h = s2h / s0
    if i_m2h > MAX_ISO_RATIO:
        i_m2h = MAX_ISO_RATIO
    i_m2c = s2c / s0
    if i_m2c > MAX_ISO_RATIO:
        i_m2c = MAX_ISO_RATIO
    i_m3 = s3 / s0
    if i_m3 > MAX_ISO_RATIO:
        i_m3 = MAX_ISO_RATIO
    has_iso = 1.0 if (s1 > 0.0 or s2h > 0.0 or s2c > 0.0 or s3 > 0.0) else 0.0
    return i_m0, i_m1, i_m2h, i_m2c, i_m3, has_iso


@njit(cache=True)
def _extract_one(pmz: float, mzs: np.ndarray, intens: np.ndarray, tol_da: float) -> np.ndarray:
    out = np.empty(6, dtype=np.float32)
    a, b, c, d, e, f = _extract_scan(pmz, mzs, intens, 0, len(mzs), tol_da)
    out[0] = a
    out[1] = b
    out[2] = c
    out[3] = d
    out[4] = e
    out[5] = f
    return out


@njit(cache=True)
def _extract_csr_selected(
    pmzs: np.ndarray,
    offsets: np.ndarray,
    mzs: np.ndarray,
    intens: np.ndarray,
    selected: np.ndarray,
    tol_da: float,
) -> np.ndarray:
    n = len(selected)
    out = np.empty((n, 6), dtype=np.float32)
    for k in range(n):
        idx = selected[k]
        a, b, c, d, e, f = _extract_scan(pmzs[idx], mzs, intens, offsets[idx], offsets[idx + 1], tol_da)
        out[k, 0] = a
        out[k, 1] = b
        out[k, 2] = c
        out[k, 3] = d
        out[k, 4] = e
        out[k, 5] = f
    return out


def extract_precursor_isotopes(
    pmz: float,
    mzs: np.ndarray,
    intens: np.ndarray,
    tol_da: float = DEFAULT_TOL_DA,
) -> np.ndarray:
    mz_arr = np.ascontiguousarray(mzs, dtype=np.float64)
    in_arr = np.ascontiguousarray(intens, dtype=np.float64)
    if len(mz_arr) != len(in_arr):
        raise ValueError(f"mzs length {len(mz_arr)} != intens length {len(in_arr)}")
    return _extract_one(float(pmz), mz_arr, in_arr, float(tol_da))


def extract_precursor_isotopes_batch(
    pmzs: np.ndarray,
    offsets: np.ndarray,
    mzs: np.ndarray,
    intens: np.ndarray,
    tol_da: float = DEFAULT_TOL_DA,
    selected: np.ndarray | None = None,
) -> np.ndarray:
    pmz_arr = np.ascontiguousarray(pmzs, dtype=np.float64)
    off_arr = np.ascontiguousarray(offsets, dtype=np.int64)
    mz_arr = np.ascontiguousarray(mzs, dtype=np.float64)
    in_arr = np.ascontiguousarray(intens, dtype=np.float64)
    sel_arr = (
        np.arange(len(pmz_arr), dtype=np.int64)
        if selected is None
        else np.ascontiguousarray(selected, dtype=np.int64)
    )
    return _extract_csr_selected(pmz_arr, off_arr, mz_arr, in_arr, sel_arr, float(tol_da))


def extract_from_parquet(parquet_path: Path, tol_da: float = DEFAULT_TOL_DA) -> np.ndarray:
    pf = pq.ParquetFile(parquet_path)
    parts: list[np.ndarray] = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        mzl = t.column("ms2_mzs").combine_chunks()
        inl = t.column("ms2_normalized_intensities").combine_chunks()
        off = mzl.offsets.to_numpy().astype(np.int64)
        assert np.array_equal(off, inl.offsets.to_numpy().astype(np.int64))
        off = off - off[0]
        mzv = mzl.values.to_numpy(zero_copy_only=False)
        inv = inl.values.to_numpy(zero_copy_only=False)
        pmz = t.column("precursor_mz").to_numpy(zero_copy_only=False)
        parts.append(extract_precursor_isotopes_batch(pmz, off, mzv, inv, tol_da=tol_da))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)


def theoretical_precursor_isotopes(elem_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = np.asarray(elem_counts, dtype=np.float64)
    if counts.shape[-1] != len(ELEMENTS):
        raise ValueError(f"expected elem_counts last dim {len(ELEMENTS)}, got {counts.shape[-1]}")
    r1 = counts @ R1_VEC
    r1sq = counts @ R1SQ_VEC
    pairs = 0.5 * (r1 * r1 - r1sq)
    pairs = np.where(np.abs(pairs) <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
    pairs = np.maximum(pairs, 0.0)
    r2_heavy = counts @ R2_HEAVY_VEC
    r2_light = counts @ R2_LIGHT_VEC
    return r1, pairs + r2_light, r2_heavy


def score_candidate_isotopes(obs_iso: np.ndarray, elem_counts: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs_iso, dtype=np.float64)
    if obs.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"expected obs_iso last dim {len(FEATURE_NAMES)}, got {obs.shape[-1]}")
    theo_m1, theo_m2_c13, theo_m2_heavy = theoretical_precursor_isotopes(elem_counts)
    i_m0, obs_m1, obs_m2_heavy, obs_m2_c13, _, has_iso = (obs[..., k] for k in range(6))
    obs_m1, obs_m2_c13, obs_m2_heavy, theo_m1, theo_m2_c13, theo_m2_heavy, i_m0, has_iso = np.broadcast_arrays(
        obs_m1, obs_m2_c13, obs_m2_heavy, theo_m1, theo_m2_c13, theo_m2_heavy, i_m0, has_iso
    )
    active = (has_iso > 0.5) & (i_m0 > 0.0)
    has_m2 = (obs_m2_heavy > 0.0) | (obs_m2_c13 > 0.0)
    m2_weight = np.where(has_m2, 1.0, M2_UNOBSERVED_WEIGHT)

    res_m1 = np.where(active, np.log((np.maximum(obs_m1, 0.0) + ISO_EPS) / (theo_m1 + ISO_EPS)), 0.0)
    res_m2_c13 = np.where(active, np.log((np.maximum(obs_m2_c13, 0.0) + ISO_EPS) / (theo_m2_c13 + ISO_EPS)), 0.0)
    res_m2_heavy = np.where(active, np.log((np.maximum(obs_m2_heavy, 0.0) + ISO_EPS) / (theo_m2_heavy + ISO_EPS)), 0.0)

    ll_m1 = np.where(active, -0.5 * (res_m1 / SIGMA_M1) ** 2, 0.0)
    ll_m2_c13 = np.where(active, -0.5 * m2_weight * (res_m2_c13 / SIGMA_M2_C13) ** 2, 0.0)
    ll_m2_heavy = np.where(active, -0.5 * m2_weight * (res_m2_heavy / SIGMA_M2_HEAVY) ** 2, 0.0)
    ll_total = ll_m1 + ll_m2_c13 + ll_m2_heavy
    return np.stack([res_m1, res_m2_c13, res_m2_heavy, ll_m1, ll_m2_c13, ll_m2_heavy, ll_total], axis=-1).astype(
        np.float32
    )


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_sidecar(
    raw_train_parquet: Path,
    corpus_meta_parquet: Path,
    out_path: Path = SIDECAR_PATH,
    tol_da: float = DEFAULT_TOL_DA,
) -> dict:
    meta = pl.read_parquet(corpus_meta_parquet, columns=["spec_id", "precursor_mz"])
    spec_ids = meta["spec_id"].to_numpy().astype(np.int64, copy=False)
    corpus_pmz = meta["precursor_mz"].to_numpy().astype(np.float64, copy=False)
    n_corpus = len(spec_ids)

    pf = pq.ParquetFile(raw_train_parquet)
    total_raw = pf.metadata.num_rows
    if n_corpus and (int(spec_ids.min()) < 0 or int(spec_ids.max()) >= total_raw):
        raise ValueError(f"spec_id out of raw parquet bounds [0, {total_raw})")

    order = np.argsort(spec_ids, kind="stable")
    sorted_ids = spec_ids[order]
    out = np.zeros((n_corpus, len(FEATURE_NAMES)), dtype=np.float16)

    rg_start = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_end = rg_start + n_rg
        lo = int(np.searchsorted(sorted_ids, rg_start, side="left"))
        hi = int(np.searchsorted(sorted_ids, rg_end, side="left"))
        if hi > lo:
            t = pf.read_row_group(rg, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            raw_pmz = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            c_idx = order[lo:hi]
            local_idx = sorted_ids[lo:hi] - rg_start
            if not np.allclose(corpus_pmz[c_idx], raw_pmz[local_idx], rtol=0.0, atol=1e-9, equal_nan=True):
                raise ValueError(f"row group {rg}: precursor_mz mismatch between corpus meta and raw train parquet")
            mzl = t.column("ms2_mzs").combine_chunks()
            inl = t.column("ms2_normalized_intensities").combine_chunks()
            off = mzl.offsets.to_numpy().astype(np.int64)
            assert np.array_equal(off, inl.offsets.to_numpy().astype(np.int64))
            off = off - off[0]
            mzv = mzl.values.to_numpy(zero_copy_only=False)
            inv = inl.values.to_numpy(zero_copy_only=False)
            feats = extract_precursor_isotopes_batch(raw_pmz, off, mzv, inv, tol_da=tol_da, selected=local_idx)
            out[c_idx] = feats.astype(np.float16)
        rg_start = rg_end

    out_path = Path(out_path)
    _atomic_save_npy(out_path, out)
    denom = max(n_corpus, 1)
    return {
        "schema": SIDECAR_SCHEMA,
        "path": str(out_path),
        "rows": n_corpus,
        "tol_da": float(tol_da),
        "frac_m0": float((out[:, 0] > 0).sum() / denom),
        "frac_m1": float((out[:, 1] > 0).sum() / denom),
        "frac_m2_heavy": float((out[:, 2] > 0).sum() / denom),
        "frac_m2_c13": float((out[:, 3] > 0).sum() / denom),
        "frac_m3": float((out[:, 4] > 0).sum() / denom),
        "frac_has_iso": float((out[:, 5] > 0.5).sum() / denom),
    }


def load_sidecar(path: Path | None = None) -> np.ndarray:
    target = SIDECAR_PATH if path is None else Path(path)
    arr = np.load(target, mmap_mode="r")
    if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"unexpected sidecar shape {arr.shape} at {target}")
    random_access(arr)
    return arr
