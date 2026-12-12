"""Unit tests for E2E-v2-10xData-ZeroCE (SpecDenoise ABC parity, CE<=0.0, LibrarySidecar alignment, FP symmetry)."""

from __future__ import annotations

import numpy as np
import torch

from casmi.e2s.kpack import PackedSpectra
from casmi.isoformer.data import (
    PrecomputedBagCPU,
    denoise_packed_spectra_with_raw_peaks,
    denoise_subset_spectra,
)
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import LibrarySidecar
from casmi.isoformer.model import IsoFormerConfig
from casmi.isoformer.train_10x import _ladder, filter_v4_source_by_fp_coverage
from casmi.specuni.denoise import DenoiseConfig
from casmi.specuni.expanded_data import V4ExpandedBagSource


def _tiny_spectra() -> tuple[PackedSpectra, np.ndarray]:
    mz = np.array([100.05, 199.75, 150.08, 201.00, 200.00, 80.04, 120.06], dtype=np.float64)
    w = np.array([0.30, 0.15, 0.25, 0.10, 0.20, 0.60, 0.40], dtype=np.float32)
    off = np.array([0, 5, 7], dtype=np.int64)
    sp = PackedSpectra(
        mz=mz,
        w=w,
        off=off,
        kept=np.array([True, True], dtype=bool),
        adduct_id=np.array([0, 0], dtype=np.int32),
        charge=np.array([1, 1], dtype=np.int8),
        ce=np.array([[30.0, np.nan, np.nan], [0.0, -5.0, np.nan]], dtype=np.float32),
        carrier_mass=np.array([np.nan, np.nan], dtype=np.float64),
        carrier_h=np.array([1, 1], dtype=np.int8),
        precursor_mz=np.array([200.0, 150.0], dtype=np.float64),
        lib_id=np.array([0, 0], dtype=np.int32),
        domain_id=np.array([0, 0], dtype=np.int32),
        feat=None,
    )
    raw_peaks = np.array([5, 10], dtype=np.int32)
    return sp, raw_peaks


def test_isoformer_config_denoise_default():
    cfg = IsoFormerConfig()
    assert cfg.denoise_mode == "raw"
    cfg_abc = IsoFormerConfig(denoise_mode="ABC")
    assert cfg_abc.denoise_mode == "ABC"


def test_denoise_full_and_subset_parity_and_ce_sanitization():
    sp, raw = _tiny_spectra()
    sp_dn, orig_loc, raw_dn, _stats = denoise_packed_spectra_with_raw_peaks(sp, raw, "ABC")
    assert orig_loc is not None
    assert np.diff(sp_dn.off).tolist() == [3, 2]
    assert orig_loc[:3].tolist() == [0, 2, 4]
    assert orig_loc[3:5].tolist() == [0, 1]
    assert raw_dn.tolist() == [3, 10]
    assert np.isclose(sp_dn.ce[0, 0], 30.0)
    assert np.isnan(sp_dn.ce[1, 0]) and np.isnan(sp_dn.ce[1, 1])
    assert np.isclose(sp_dn.w[:3].sum(), 1.0, atol=1e-6)
    assert np.isclose(sp_dn.w[3:5].sum(), 1.0, atol=1e-6)

    mini, mini_loc, mini_raw = denoise_subset_spectra(sp, raw, np.array([1, 0], dtype=np.int64), DenoiseConfig.from_mode("ABC"))
    assert np.diff(mini.off).tolist() == [2, 3]
    assert np.allclose(mini.mz[2:5], sp_dn.mz[:3])
    assert np.allclose(mini.w[2:5], sp_dn.w[:3])
    assert mini_loc[2:5].tolist() == [0, 2, 4]
    assert mini_raw.tolist() == [10, 3]
    assert np.isnan(mini.ce[0, 0]) and np.isclose(mini.ce[1, 0], 30.0)


def test_library_sidecar_orig_local_idx_alignment_after_denoise():
    sp, raw = _tiny_spectra()
    sp_dn, orig_loc, _raw_dn, _ = denoise_packed_spectra_with_raw_peaks(sp, raw, "ABC")
    assert orig_loc is not None

    W = 2
    sidecar = LibrarySidecar(
        bag_ids=np.array([7], dtype=np.int64),
        donor=np.zeros((1, W, DONOR_FEATURES), dtype=np.float32),
        candidate_keys=np.array([[7, 10]], dtype=np.int64),
        pair=np.zeros((1, W, PAIR_FEATURES), dtype=np.float32),
        same_key=np.zeros((1, W), dtype=bool),
        scan_keys=np.array([[7, 0]], dtype=np.int64),
        scan_sizes=np.array([5], dtype=np.int32),
        peak_keys=np.array([[7, 0, 2], [7, 0, 4]], dtype=np.int64),
        peak=np.array([[[1.0] * PEAK_FEATURES, [0.0] * PEAK_FEATURES],
                       [[2.0] * PEAK_FEATURES, [0.0] * PEAK_FEATURES]], dtype=np.float32),
        peak_valid=np.array([[True, False], [True, False]], dtype=bool),
        direct=np.array([[True, False], [False, False]], dtype=bool),
    )
    pre = PrecomputedBagCPU(
        bag_up=torch.tensor([[0, 1, 2]], dtype=torch.int64),
        bag_valid=torch.tensor([[True, True, True]], dtype=torch.bool),
        bag_scan_idx=torch.tensor([[0, 0, 0]], dtype=torch.int64),
        bag_local_pos=torch.tensor([[0, 1, 2]], dtype=torch.int64),
        bag_rank_frac=torch.zeros((1, 3), dtype=torch.float32),
        bag_log_rank=torch.zeros((1, 3), dtype=torch.float32),
        scan_slot=torch.tensor([[0]], dtype=torch.int64),
        scan_valid=torch.tensor([[True]], dtype=torch.bool),
        all_slot=torch.tensor([[0]], dtype=torch.int64),
        all_valid=torch.tensor([[True]], dtype=torch.bool),
        n_scans_total=torch.tensor([1], dtype=torch.int64),
        n_inst=1,
        max_atoms=5,
    )
    ev = sidecar.assemble(
        bag_ids=np.array([7], dtype=np.int64),
        candidate_rows=np.array([[10]], dtype=np.int64),
        slot_spec=np.array([0], dtype=np.int64),
        pre=pre,
        orig_local_idx=orig_loc,
        spectra_off=sp_dn.off,
    )
    assert not bool(ev.peak_valid[0, 0, 0])
    assert bool(ev.peak_valid[0, 1, 0]) and np.isclose(float(ev.peak[0, 1, 0, 0]), 1.0) and bool(ev.direct[0, 1, 0])
    assert bool(ev.peak_valid[0, 2, 0]) and np.isclose(float(ev.peak[0, 2, 0, 0]), 2.0) and not bool(ev.direct[0, 2, 0])


def test_filter_v4_source_eliminates_fp_asymmetry():
    src = V4ExpandedBagSource(
        owner_row=np.array([0, 1], dtype=np.int32),
        owner_group=np.array([10, 10], dtype=np.int32),
        owner_mass=np.array([200.0, 200.0], dtype=np.float64),
        owner_kh=np.array([100, 101], dtype=np.int64),
        owner_mol_id=np.array([1, 2], dtype=np.int64),
        owner_scan_off=np.array([0, 1, 2], dtype=np.int64),
        owner_scans=np.array([0, 1], dtype=np.int32),
        owner_scan_add=np.array([0, 0], dtype=np.int32),
        owner_weights=np.array([1.0, 1.0], dtype=np.float64),
        corp_grp_map={10: 0},
        corp_grp_off=np.array([0, 2], dtype=np.int64),
        corp_grp_rows=np.array([0, 1], dtype=np.int32),
        corp_grp_kh=np.array([100, 101], dtype=np.int64),
        univ_grp_map={10: 0},
        univ_grp_off=np.array([0, 3], dtype=np.int64),
        univ_grp_rows=np.array([2, 3, 4], dtype=np.int32),
        univ_grp_kh=np.array([102, 103, 104], dtype=np.int64),
        mass_sorted_mass=np.array([200.0, 200.0, 200.0, 200.0, 200.0], dtype=np.float64),
        mass_sorted_row=np.array([0, 1, 2, 3, 4], dtype=np.int32),
        mass_sorted_grp=np.array([10, 10, 10, 10, 10], dtype=np.int32),
        mass_sorted_kh=np.array([100, 101, 102, 103, 104], dtype=np.int64),
        hard_rows=np.array([[2, 3], [3, 4]], dtype=np.int32),
        hard_kh=np.array([[102, 103], [103, 104]], dtype=np.int64),
    )
    row_to_cache = np.array([10, 20, 30, -1, 40], dtype=np.int64)
    filt, stats = filter_v4_source_by_fp_coverage(src, row_to_cache)
    assert stats["owners_dropped_no_fp"] == 0
    assert filt.univ_grp_rows.tolist() == [2, 4]
    assert 3 not in filt.mass_sorted_row.tolist()
    assert filt.hard_rows is not None and filt.hard_rows.tolist() == [[2, -1], [-1, 4]]


def test_ladder_quantization():
    assert _ladder(1, 64) == 64
    assert _ladder(64, 64) == 64
    assert _ladder(65, 64) == 96
    assert _ladder(97, 64) == 128
    assert _ladder(129, 64) == 192
    assert _ladder(193, 64) == 256
