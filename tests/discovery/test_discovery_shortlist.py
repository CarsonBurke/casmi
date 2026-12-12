"""Independent checks on frozen Direct tail screening and expected RR at ties."""

import numpy as np
import pytest
from scipy.special import expit

from casmi.metric import MAX_RANK, TIE_RTOL, grouped_rr
from scripts.discovery import shortlist as sl


@pytest.mark.parametrize(
    "logits",
    [
        [-40, 40, 20, 0.2, -0.5, -3, -5, 0],
        [-1, -8, -7, -6, -5, -4, -2, -3],
        [0.2, 0.4, 1, 1, 1, 3, 8, 0.5],
        [0] * 8,
    ],
)
def test_sharp_upper_matches_all_binary_subsets(logits):
    x = np.array(logits, dtype=float)
    packed = np.arange(1, 256, dtype=np.uint8)[:, None]
    dense = np.unpackbits(packed, axis=1, bitorder="big").astype(float)
    p = expit(x.clip(-20, 20))
    bit = dense @ x
    overlap = dense @ p
    tani = overlap / (p.sum() + dense.sum(axis=1) - overlap)
    a, b = sl.subset_limits(x[None])
    assert a[0] == pytest.approx(max(0, bit.max()))
    assert b[0] == pytest.approx(tani.max())

    center = np.array([0.27, 19.2, 0.45])
    beta = np.array([-0.41, 0.7, 0.31])
    tau, slope = 1.6, 0.09
    sret = np.array([-2.5, 0.0, 0.8, 9.2])
    upper = sl.sharp_upper(sret, x, center, beta, tau, slope)
    for s, cap in zip(sret, upper, strict=True):
        exact = np.column_stack(((s - slope * bit) / tau, bit, tani))
        observed = sl.inverse_evidence(np.full(len(packed), s), packed, x, tau, slope)
        np.testing.assert_allclose(observed, exact, atol=1e-12)
        scores = 0.5 * np.arcsinh((exact - center) / sl.SCALE[sl.LATENT]) @ beta
        assert 0 <= cap - scores.max() <= 1.1e-10


def test_unsupported_encoder_or_weights_fail_closed():
    x, center, beta = np.ones(8), np.ones(3), np.array([-1.0, 0.5, 0.25])
    with pytest.raises(ValueError, match="encoder slopes"):
        sl.sharp_upper(np.zeros(1), x, center, beta, 0, 0.5)
    with pytest.raises(ValueError, match="nonmonotone coefficients"):
        sl.sharp_upper(np.zeros(1), x, center, -beta, 0.75, 0.5)
    with pytest.raises(ValueError, match="empty fingerprint"):
        sl.inverse_evidence(np.zeros(1), np.zeros((1, 1), np.uint8), x, 0.75, 0.5)


def test_twice_widened_band_accounts_for_entrant_tied_to_25th_place_tie():
    scores = np.r_[np.full(MAX_RANK - 1, 2.0), 0, -0.9 * TIE_RTOL, -1.8 * TIE_RTOL]
    truth = np.arange(len(scores)) == MAX_RANK
    starts = np.array([0])
    threshold = sl.cutoff(starts, scores[:-1])[0]
    assert threshold <= scores[-1] < -TIE_RTOL
    assert grouped_rr(starts, truth, scores)[0] == pytest.approx(1 / (3 * MAX_RANK))
    assert grouped_rr(starts, truth[:-1], scores[:-1])[0] == pytest.approx(1 / (2 * MAX_RANK))
    assert np.isneginf(sl.cutoff(starts, np.zeros(MAX_RANK - 1, int))[0])
    assert sl.cutoff(starts, np.zeros(MAX_RANK, int))[0] < -TIE_RTOL


@pytest.mark.parametrize("anchor", [-70.0, 0.0, 40.0])
def test_screen_preserves_rr_for_every_possible_answer(anchor):
    step = TIE_RTOL * max(1, abs(anchor))
    old = np.r_[np.full(MAX_RANK - 1, anchor + 1), anchor, anchor - step, anchor - 4 * step]
    extra = anchor + step * np.array([-10.0, -3.0, -2.1, -1.91, -1.2, -1, -0.91, -0.2])
    limit = sl.cutoff(np.array([0]), old)[0]
    full = np.r_[old, extra]
    screened = np.r_[old, np.where(extra >= limit, extra, np.nan)]
    n = len(full)
    starts = np.arange(n) * n
    truth = np.eye(n, dtype=bool).ravel()
    expected = grouped_rr(starts, truth, np.tile(full, n))
    observed = grouped_rr(starts, truth, np.tile(screened, n))
    np.testing.assert_array_equal(observed, expected)
    assert np.isnan(screened).any()


def test_nomination_preserves_ties_despite_interleaved_owners():
    owner = np.array([1, 0, 1, 0, 1, 1, 2])
    values = np.array([6, 1, 7, 1, 6, -3, 15])
    np.testing.assert_array_equal(sl.rank_candidates(owner, values), [2, 1, 1, 1, 2, 4, 1])
    assert not len(sl.rank_candidates(owner[:0], values[:0]))
    with pytest.raises(ValueError, match="nonfinite nominations"):
        sl.rank_candidates(owner[:1], np.array([np.nan]))
