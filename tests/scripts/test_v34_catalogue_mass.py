import numpy as np
import pytest

from scripts.v34.catalogue_mass import peak_mass


def pooled(catalogue, generated):
    flags = np.repeat([False, True], [len(catalogue), len(generated)])
    scores = np.r_[catalogue, generated]
    mass, slots = peak_mass([0], flags, scores)
    recovered = [np.logaddexp.reduce(slots[flags == g]) for g in (False, True)]
    np.testing.assert_allclose(recovered, mass[0], atol=1e-12)
    return mass[0], slots


def test_partial_duplication_changes_logsumexp_but_not_source_odds():
    catalogue = [2.0, 0.0]
    generated = [2.5]
    copies = catalogue + [2.0] * 3
    assert np.logaddexp.reduce(catalogue) < generated[0] < np.logaddexp.reduce(copies)
    original, _ = pooled(catalogue, generated)
    for repeated in (copies, catalogue + [0.0] * 7):
        mass, slots = pooled(repeated, generated)
        np.testing.assert_array_equal(mass, original)
        assert slots[0] - slots[1] == pytest.approx(2.0)


def test_deletion_changes_mass_only_when_last_leader_disappears():
    assert np.logaddexp.reduce([4, 4, 1]) > np.logaddexp.reduce([4, 1])
    for catalogue, expected in [
        ([4, 4, 1, 0], 4),
        ([4, 4, 1], 4),
        ([4, 1], 4),
        ([1], 1),
        ([], -np.inf),
    ]:
        mass, _ = pooled(catalogue, [3])
        np.testing.assert_array_equal(mass, [expected, 3])


def test_interleaved_sources_empty_owners_and_large_offsets():
    mass, slots = peak_mass(
        [0, 4, 4, 5], [True, False, True, False, True], [1000, -1000, 1000, -1001, -2]
    )
    absent = [-np.inf, -np.inf]
    np.testing.assert_array_equal(mass, [[-1000, 1000], absent, [-np.inf, -2], absent])
    np.testing.assert_allclose(slots[[0, 2]], 1000 - np.log(2))
    np.testing.assert_allclose(np.logaddexp(*slots[[1, 3]]), -1000)
    assert slots[4] == -2


@pytest.mark.parametrize("start", [[1], [0, 2], [0, 1, 0], [0.5]])
def test_invalid_starts(start):
    with pytest.raises(ValueError, match="starts"):
        peak_mass(start, [False], [1])


def test_reject_ambiguous_source_or_missing_score():
    with pytest.raises(ValueError, match="boolean"):
        peak_mass([0], [2], [1])
    with pytest.raises(ValueError, match="finite"):
        peak_mass([0], [True], [np.nan])
