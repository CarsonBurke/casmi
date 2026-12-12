from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.chem import ELEMENTS, formula_vector
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.specworld.fragment_reader import annotation_moments
from casmi.specworld.lattice_geometry import LatticeGeometry
from scripts.forward_v3.peak_features import PeakFeatureSidecar, scan_features
from scripts.specworld import prepare_fragment_reader_acquisitions as acquisitions
from scripts.specworld.prepare_fragment_reader_acquisitions import (
    N_ANNOTATIONS,
    _annotation_features,
    _layout,
    _write_bank,
)
from scripts.specworld.union_spectrum_views import _pack_slots


def test_native_annotation_projection_preserves_exact_matches():
    formula = formula_vector({"C": 6, "H": 12, "O": 6})
    mz = np.asarray([19.018, 31.018, 91.039, 96.123, 181.0707])
    matches = LatticeGeometry().match(formula, "[M+H]+", mz, 181.0707)
    expected = annotation_moments(
        torch.from_numpy(matches.counts[matches.node]),
        torch.from_numpy(matches.peak),
        torch.from_numpy((mz[matches.peak] - matches.mz)
                         / np.maximum(MATCH_ABS, MATCH_PPM * 1e-6 * mz[matches.peak])),
        torch.ones(len(matches.peak), dtype=torch.bool), len(mz),
    )
    actual = np.empty((len(mz), N_ANNOTATIONS), dtype=np.float32)
    _annotation_features(actual, matches.counts, matches.node, matches.peak, matches.mz, mz)
    torch.testing.assert_close(torch.from_numpy(actual), expected)
    assert actual[3, -1] == 0 and actual[-1, -1] > 0
    assert actual.shape[1] == len(ELEMENTS) * 2 + 1


def test_streamed_bank_retains_all_rights_and_conditioned_donor_peaks(tmp_path, monkeypatch):
    members = pl.DataFrame({
        "mol_id": [10, 20, 30],
        "spectra": [[2, 0], [3], [1]],
        "key": ["A" * 14, "B" * 14, "C" * 14],
    })
    swaps = pl.DataFrame({
        "qid": [20, 10], "swap_qid": [10, 20],
        "slot": [0, 0], "condition_scan": [3, 2], "peak_scan": [2, 3],
    })
    rows, donor, condition, owner = _layout(members, swaps)
    assert rows["right_offsets"].tolist() == [0, 2, 3, 4]
    assert rows["right_scans"].tolist() == [2, 0, 3, 1]
    assert rows["wrong_offsets"].tolist() == [0, 1, 2, 2]
    assert rows["wrong_scans"].tolist() == [4, 5]
    assert rows["donor_keys"].tolist() == ["B" * 14, "A" * 14, ""]
    assert rows["donor_qids"].tolist() == [20, 10, -1]
    assert owner.tolist() == [0, 2, 0, 1, 0, 1]
    raw = SimpleNamespace(
        adducts=SimpleNamespace(names=["[M+H]+"], charge=[1], carrier_mass=[np.nan]),
        adduct_id=np.zeros(4, dtype=np.int64),
        lib_id=np.full(4, 10, dtype=np.int64),
        domain_id=np.full(4, 20, dtype=np.int64),
        ce=np.array([[20.], [35.], [10.], [15.]], dtype=np.float32),
        precursor_mz=np.array([100., 82., 99., 101.]),
        peak_off=np.array([0, 2, 3, 5, 8], dtype=np.int64),
        mz=np.array([30., 40., 42., 39., 99., 28., 39., 49.]),
        intensity=np.array([4., 2., 2., 1., 10., 12., 7., 1.], dtype=np.float32),
    )
    raw.peaks = lambda scan: (raw.mz[raw.peak_off[scan]:raw.peak_off[scan+1]],
                              raw.intensity[raw.peak_off[scan]:raw.peak_off[scan+1]])
    base = PackedSpectra.build(raw, max_peaks=512)
    features = np.concatenate([scan_features(raw, base, scan) for scan in range(4)])
    bank = _write_bank(tmp_path, base, raw, donor, condition, 4, 1)
    expected = _pack_slots(base, PeakFeatureSidecar(base.off, features, {}), swaps.sort("qid", "slot"),
                           paired=True)
    off = bank.off[4]
    np.testing.assert_array_equal(bank.off[4:] - off, expected.spectra.off)
    np.testing.assert_array_equal(bank.mz[off:], expected.spectra.mz)
    np.testing.assert_array_equal(bank.w[off:], expected.spectra.w)
    np.testing.assert_array_equal(bank.feat[off:], expected.sidecar.features)
    np.testing.assert_array_equal(bank.ce[4:], expected.spectra.ce)
    np.testing.assert_array_equal(bank.mz[:off], base.mz)
    np.testing.assert_array_equal(bank.feat[:off], features)
    assert (bank.lib_id == 0).all() and (bank.domain_id == 0).all()

    for name, values in rows.items():
        np.save(tmp_path / f"{name}.npy", values, allow_pickle=False)
    np.save(tmp_path / "annotations.npy", np.zeros((bank.off[-1], N_ANNOTATIONS), dtype=np.float32))
    files = {str(p.relative_to(tmp_path)): receipt.file_identity(p) for p in tmp_path.rglob("*.npy")}
    stamp = tmp_path / "manifest.json"
    manifest = dict(owners=3, right_scans=4, wrong_scans=2, right_peaks=int(off),
                    wrong_peaks=int(bank.off[-1] - off), files=files)
    monkeypatch.setattr(acquisitions, "FOLD_OWNERS", (3, 3, 3, 3))

    receipt.write(stamp, manifest | {"format": acquisitions.FORMAT, "fold": 2, "swaps": {"fold": 2}})
    assert acquisitions.open_acquisitions(tmp_path).fold == 2
    with pytest.raises(ValueError, match="requested fold"):
        acquisitions.open_acquisitions(tmp_path, fold=1)

    receipt.write(stamp, manifest | {"format": acquisitions.QUARTER_FORMAT, "fold": 0, "swaps": {"fold": 0}})
    assert acquisitions.open_acquisitions(tmp_path, fold=0).fold == 0
    receipt.write(stamp, manifest | {"format": acquisitions.QUARTER_FORMAT, "fold": 2, "swaps": {"fold": 2}})
    with pytest.raises(ValueError, match="requested fold"):
        acquisitions.open_acquisitions(tmp_path)
