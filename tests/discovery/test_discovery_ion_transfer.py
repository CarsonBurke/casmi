from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import ion_transfer as measured
from scripts.discovery import mass_grid, refit_spectra_features
from scripts.discovery.panel_spectra import TrainingBatch


def fixture():
    return TrainingBatch(
        scan=np.arange(2, dtype="u4"),
        mol_id=np.ones(2, dtype="u4"),
        owner_offsets=np.array([0, 2]),
        precursor_mz=np.array([221.0, 221.0]),
        adduct_id=np.zeros(2, dtype="i2"),
        lib_id=np.ones(2, dtype="i1"),
        domain_id=np.ones(2, dtype="i1"),
        high_res=np.ones(2, bool),
        ce=np.array([[20.0, 0, 0, 0, 0, 0], [40.0, 0, 0, 0, 0, 0]], np.float32),
        peak_off=np.array([0, 2, 4]),
        mz=np.array([80.001, 120.999, 80.0011, 120.9991]),
        intensity=np.array([16, 1, 1, 16], np.float32),
        _vocab=("[M+H]+",),
    )


@pytest.mark.slow(reason="First compilation of the original and replacement feature issuers")
def test_exchange_retains_all_channels():
    b = fixture()
    swapped = replace(b, ce=b.ce[::-1].copy())
    assert (
        b.ce[0, 0] != swapped.ce[0, 0] and b.intensity[0] > b.intensity[1] and b.intensity[2] < b.intensity[3]
    )
    for encode in (
        refit_spectra_features.encode,
        lambda x: mass_grid.encode(x, np.arange(1.0, 32768.0) / 100),
    ):
        for a, c in zip(encode(b), encode(swapped), strict=True):
            assert a.tobytes() == c.tobytes()


@pytest.mark.slow(reason="First compilation of a streaming nearest-ion match")
def test_asymmetric_near_matches_and_weighting():
    b = fixture()

    def compute():
        hist = np.zeros((2, 3, 32768, 32))
        out = measured._accumulate(
            np.arange(1.0, 32768.0) / 100,
            np.array([True]),
            b.owner_offsets,
            b.precursor_mz,
            b.adduct_id,
            np.ones(2),
            b.ce,
            b.peak_off,
            b.mz,
            b.intensity,
            hist,
        )
        return out, hist

    out, hist = compute()
    assert out.tolist() == [1, 4, 1, 2, 1, 1, 1]
    np.testing.assert_allclose(hist.sum(axis=(2, 3)), np.tile([1.0, 1.0, 4 / 17], (2, 1)))
    b.mz[3] = 80.0012
    assert compute()[0][3] == 0
    b.precursor_mz[0] = 220.0
    assert compute()[0][2] == 0


def test_stem_normalized_distance():
    hist = np.array([[3.0, 1.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert measured.stats(hist, np.eye(3)) == dict(weight=6.0, moved=0.5, cosine_changed=0.0, cost=0.5)


def test_joint_loss_cannot_be_recovered_from_exact_marginals():
    from casmi.chem import parse_adduct

    vocab = ("[M+H]+", "[M+Na]+", "[M+K]+")
    p = np.array([parse_adduct(k).ion_mz(300.0) for k in vocab])
    x = 100.015 + np.array([0.0, p[2] - p[0], p[2] - p[1]])
    a = TrainingBatch(
        scan=np.arange(3, dtype="u4"),
        mol_id=np.ones(3, dtype="u4"),
        owner_offsets=np.array([0, 3]),
        precursor_mz=p,
        adduct_id=np.arange(3, dtype="i2"),
        lib_id=np.ones(3, dtype="i1"),
        domain_id=np.ones(3, dtype="i1"),
        high_res=np.ones(3, bool),
        ce=np.ones((3, 6), np.float32) * 20,
        peak_off=np.arange(4),
        mz=x,
        intensity=np.ones(3, np.float32),
        _vocab=vocab,
    )
    b = replace(a, mz=np.roll(a.mz, 1))
    np.testing.assert_allclose(np.sort(p - a.mz), np.sort(p - b.mz), rtol=0, atol=1e-12)
    assert (a.mz != b.mz).all()
    for encoder in (
        refit_spectra_features.encode,
        lambda z: mass_grid.encode(z, np.arange(1.0, 32768.0) / 100),
    ):
        for left, right in zip(encoder(a), encoder(b), strict=True):
            assert left.tobytes() == right.tobytes()
