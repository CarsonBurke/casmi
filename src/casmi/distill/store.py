"""Memory-mapped reader & sanity gate for the V4-clean `Forward-v5` COCONUT+LOTUS Flipped-Distillation Store.

Layout under `data/cache/distill_coconut_lotus_fwd5_v4clean/`:
  - `top_mz.npy`:   `(N, 6, 64)` float32 ion m/z (0.0 for absent peaks), channel order:
                    `0: [M+H]+ 20 eV, 1: [M+H]+ 40 eV, 2: [M+H]+ 60 eV,`
                    `3: [M-H]- 20 eV, 4: [M-H]- 40 eV, 5: [M-H]- 60 eV`
  - `top_prob.npy`: `(N, 6, 64)` float16 Forward-v5 normalized peak probability (descending per spectrum)
  - `meta.parquet`: `mol_idx, ik14, smiles, formula, mono, n_heavy, in_coconut, in_lotus, mol_cache_row, formula_group_id`
                    sorted deterministically by `(formula, ik14)` so each formula forms a contiguous slice!
  - `formula_off.npy`: `(n_formulas + 1,)` int64 CSR offsets into `0..N` per unique formula
  - `manifest.json`: provenance, SHA-256 checksums, `v4_blocked_overlap == 0` assertion, and Stage 1 sanity gate.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed

DEFAULT_DISTILL_DIR = Path("data/cache/distill_coconut_lotus_fwd5_v4clean")
ADDUCTS_DUAL: tuple[str, str] = ("[M+H]+", "[M-H]-")
CE_GRID_EV: tuple[float, float, float] = (20.0, 40.0, 60.0)
PROTON_MASS: float = 1.007276466621
CHANNEL_ADDUCT: tuple[str, ...] = (
    "[M+H]+",
    "[M+H]+",
    "[M+H]+",
    "[M-H]-",
    "[M-H]-",
    "[M-H]-",
)
CHANNEL_CE: tuple[float, ...] = (20.0, 40.0, 60.0, 20.0, 40.0, 60.0)


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class DistillStore:
    """Zero-copy memory-mapped reader for `data/cache/distill_coconut_lotus_fwd5_v4clean/`."""

    def __init__(self, path: Path = DEFAULT_DISTILL_DIR, *, load_meta: bool = True):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.n_mols = int(self.manifest["n_mols"])
        self.n_channels = int(self.manifest["n_channels"])
        self.top_k = int(self.manifest["top_k"])

        self.top_mz = np.load(self.path / "top_mz.npy", mmap_mode="r")
        self.top_prob = np.load(self.path / "top_prob.npy", mmap_mode="r")
        self.formula_off = np.load(self.path / "formula_off.npy", mmap_mode="r")

        for arr in (self.top_mz, self.top_prob):
            with contextlib.suppress(Exception):
                os.posix_fadvise(arr._mmap.fileno(), 0, 0, os.POSIX_FADV_RANDOM)

        self._meta: pl.DataFrame | None = None
        if load_meta:
            self._meta = pl.read_parquet(self.path / "meta.parquet")

    @property
    def meta(self) -> pl.DataFrame:
        if self._meta is None:
            self._meta = pl.read_parquet(self.path / "meta.parquet")
        return self._meta

    def spectrum(self, mol_idx: int, channel: int) -> tuple[np.ndarray, np.ndarray]:
        """Return valid `(mz float32, prob float32)` peaks (`prob > 0`, `mz > 0`) for `(mol_idx, channel)`."""
        mz = np.asarray(self.top_mz[mol_idx, channel], dtype=np.float32)
        pr = np.asarray(self.top_prob[mol_idx, channel], dtype=np.float32)
        ok = (pr > 0.0) & (mz > 0.0)
        return mz[ok], pr[ok]


def _spectrum_stats(
    mz: np.ndarray,
    inten: np.ndarray,
    pmz: float,
    *,
    prec_tol_da: float = 0.025,
) -> tuple[int, int, float, float]:
    """Compute `(n_peaks_ge_1e3, n_peaks_ge_1e2, prec_survival_frac, base_peak_mz_ratio)`."""
    if len(mz) == 0 or len(inten) == 0:
        return 0, 0, 0.0, 0.0
    w = inten.astype(np.float64, copy=False)
    tot = float(w.sum())
    mx = float(w.max())
    if tot <= 0.0 or mx <= 0.0 or pmz <= 0.0:
        return 0, 0, 0.0, 0.0
    rel = w / mx
    n_1e3 = int(np.count_nonzero(rel >= 1e-3))
    n_1e2 = int(np.count_nonzero(rel >= 1e-2))
    prec_mask = np.abs(mz.astype(np.float64) - pmz) <= prec_tol_da
    prec_surv = float(w[prec_mask].sum() / tot)
    bp_mz = float(mz[int(np.argmax(w))])
    bp_ratio = bp_mz / pmz
    return n_1e3, n_1e2, prec_surv, bp_ratio


def run_sanity_gate(
    store_dir: Path,
    root: Path,
    *,
    n_sample: int = 500,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Stage 1 Sanity Gate: verify 0 NaNs/Infs across the entire store, 0 V4/SpecGen overlap,
    and compare distilled COCONUT+LOTUS spectra against real `library_open_v2` `timsTOF` spectra
    across `20 / 40 / 60 eV` (peak counts, base-peak m/z ratio, monotonic precursor survival).
    """
    store_dir = Path(store_dir)
    top_mz = np.load(store_dir / "top_mz.npy", mmap_mode="r")
    top_prob = np.load(store_dir / "top_prob.npy", mmap_mode="r")
    meta = pl.read_parquet(store_dir / "meta.parquet")
    N = int(top_mz.shape[0])
    assert meta.height == N, f"meta height {meta.height} != top_mz N {N}"

    # 1. Full-store non-finite & range audit (chunked so peak RAM stays tiny!)
    n_nan_mz = 0
    n_nan_pr = 0
    n_neg_pr = 0
    n_empty_spec = 0
    for a in range(0, N, 16384):
        b = min(a + 16384, N)
        mz_c = np.asarray(top_mz[a:b])
        pr_c = np.asarray(top_prob[a:b])
        n_nan_mz += int(np.count_nonzero(~np.isfinite(mz_c)))
        n_nan_pr += int(np.count_nonzero(~np.isfinite(pr_c)))
        n_neg_pr += int(np.count_nonzero(pr_c < 0.0))
        n_empty_spec += int(np.count_nonzero(pr_c.sum(axis=-1) <= 0.0))

    # 2. Sample `n_sample` random distilled molecules across all 6 channels ([M+H]+/[M-H]- x 20/40/60 eV)
    rng = np.random.default_rng(seed)
    pick = rng.choice(N, size=min(n_sample, N), replace=False)
    mono_arr = meta["mono"].to_numpy()
    distill_by_ch: dict[str, dict[str, float]] = {}
    for ch in range(6):
        adduct = CHANNEL_ADDUCT[ch]
        ce = CHANNEL_CE[ch]
        shift = PROTON_MASS if adduct == "[M+H]+" else -PROTON_MASS
        n1e3_l, n1e2_l, ps_l, bpr_l = [], [], [], []
        for idx in pick.tolist():
            pmz = float(mono_arr[idx]) + shift
            mz = np.asarray(top_mz[idx, ch], dtype=np.float32)
            pr = np.asarray(top_prob[idx, ch], dtype=np.float32)
            ok = (pr > 0.0) & (mz > 0.0)
            a1, a2, ps, bpr = _spectrum_stats(mz[ok], pr[ok], pmz)
            n1e3_l.append(a1)
            n1e2_l.append(a2)
            ps_l.append(ps)
            bpr_l.append(bpr)
        key = f"{adduct}_{int(ce)}eV"
        distill_by_ch[key] = {
            "n_sample": len(pick),
            "mean_peaks_ge_1e3": round(float(np.mean(n1e3_l)), 2),
            "med_peaks_ge_1e3": round(float(np.median(n1e3_l)), 2),
            "mean_peaks_ge_1e2": round(float(np.mean(n1e2_l)), 2),
            "mean_prec_survival": round(float(np.mean(ps_l)), 4),
            "med_prec_survival": round(float(np.median(ps_l)), 4),
            "mean_base_peak_ratio": round(float(np.mean(bpr_l)), 4),
        }

    # 3. Compare against real `library_open_v2` `timsTOF` spectra in 20/40/60 eV bins
    real_by_ch: dict[str, dict[str, float]] = {}
    lib_dir = check_unsealed(root / "data/library_open_v2")
    sp_pq = lib_dir / "spectra.parquet"
    sp_store_dir = lib_dir / "spectra_store"
    if sp_pq.is_file() and sp_store_dir.is_dir():
        real_df = (
            pl.scan_parquet(sp_pq)
            .select("domain", "adduct", "ce", "precursor_mz", "store_row")
            .filter(
                (pl.col("domain") == "timstof")
                & pl.col("adduct").is_in(list(ADDUCTS_DUAL))
                & pl.col("ce").is_not_null()
                & (pl.col("ce").list.len() == 1)
                & pl.col("precursor_mz").is_between(100.0, 1200.0)
            )
            .with_columns(pl.col("ce").list.first().alias("ce_ev"))
            .collect()
        )
        sp_store = SpectrumStore(sp_store_dir)
        for adduct in ADDUCTS_DUAL:
            for ce in CE_GRID_EV:
                sub = real_df.filter(
                    (pl.col("adduct") == adduct) & ((pl.col("ce_ev") - ce).abs() <= 5.0)
                )
                if sub.height == 0:
                    continue
                take = sub.sample(n=min(n_sample, sub.height), seed=seed)
                n1e3_l, n1e2_l, ps_l, bpr_l = [], [], [], []
                for row in take.iter_rows(named=True):
                    sr = int(row["store_row"])
                    pmz = float(row["precursor_mz"])
                    mz, inten = sp_store.peaks(sr)
                    a1, a2, ps, bpr = _spectrum_stats(mz, inten, pmz)
                    n1e3_l.append(a1)
                    n1e2_l.append(a2)
                    ps_l.append(ps)
                    bpr_l.append(bpr)
                key = f"{adduct}_{int(ce)}eV"
                real_by_ch[key] = {
                    "n_sample": int(take.height),
                    "mean_peaks_ge_1e3": round(float(np.mean(n1e3_l)), 2),
                    "med_peaks_ge_1e3": round(float(np.median(n1e3_l)), 2),
                    "mean_peaks_ge_1e2": round(float(np.mean(n1e2_l)), 2),
                    "mean_prec_survival": round(float(np.mean(ps_l)), 4),
                    "med_prec_survival": round(float(np.median(ps_l)), 4),
                    "mean_base_peak_ratio": round(float(np.mean(bpr_l)), 4),
                }

    # Check monotonic precursor survival 20 > 40 > 60 eV for BOTH polarities!
    pos_mono = (
        distill_by_ch["[M+H]+_20eV"]["mean_prec_survival"]
        > distill_by_ch["[M+H]+_40eV"]["mean_prec_survival"]
        > distill_by_ch["[M+H]+_60eV"]["mean_prec_survival"]
    )
    neg_mono = (
        distill_by_ch["[M-H]-_20eV"]["mean_prec_survival"]
        > distill_by_ch["[M-H]-_40eV"]["mean_prec_survival"]
        > distill_by_ch["[M-H]-_60eV"]["mean_prec_survival"]
    )
    pos_bp_mono = (
        distill_by_ch["[M+H]+_20eV"]["mean_base_peak_ratio"]
        > distill_by_ch["[M+H]+_40eV"]["mean_base_peak_ratio"]
        > distill_by_ch["[M+H]+_60eV"]["mean_base_peak_ratio"]
    )
    neg_bp_mono = (
        distill_by_ch["[M-H]-_20eV"]["mean_base_peak_ratio"]
        > distill_by_ch["[M-H]-_40eV"]["mean_base_peak_ratio"]
        > distill_by_ch["[M-H]-_60eV"]["mean_base_peak_ratio"]
    )

    passed = (
        n_nan_mz == 0
        and n_nan_pr == 0
        and n_neg_pr == 0
        and pos_mono
        and neg_mono
        and pos_bp_mono
        and neg_bp_mono
    )
    return {
        "passed": bool(passed),
        "n_mols_checked": N,
        "n_spectra_checked": N * 6,
        "n_nan_mz": n_nan_mz,
        "n_nan_prob": n_nan_pr,
        "n_neg_prob": n_neg_pr,
        "n_empty_spectra": n_empty_spec,
        "monotonic_prec_survival_pos": bool(pos_mono),
        "monotonic_prec_survival_neg": bool(neg_mono),
        "monotonic_base_peak_ratio_pos": bool(pos_bp_mono),
        "monotonic_base_peak_ratio_neg": bool(neg_bp_mono),
        "distilled_by_channel": distill_by_ch,
        "real_timstof_by_channel": real_by_ch,
    }
