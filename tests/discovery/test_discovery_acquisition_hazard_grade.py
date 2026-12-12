"""Use the exact represented ions for acquisition diagnostics."""

import numpy as np
import pytest
import torch

from scripts.discovery import acquisition_hazard_grade as audit


def inputs():
    x = np.zeros((6, 5, 16), np.float32)

    def peak(i, j, sid, energy, loss, carrier=0, polarity=1, scans=2):
        x[i, j, :10] = [200 - loss, loss, 200, 0.4, 40, sid, carrier, polarity, energy is not None, scans]
        if energy is not None:
            x[i, j, 10] = energy

    peak(0, 0, 0, 20, 50, scans=1)
    peak(1, 0, 1, 45, 70)
    peak(1, 1, 0, 0, 0.02)
    peak(1, 2, 1, 45, 90)
    peak(2, 0, 0, 10, 0)
    peak(2, 1, 1, 25, 0)
    peak(3, 0, 0, None, 0)
    peak(3, 1, 1, 10, 10)
    peak(4, 0, 0, None, 10)
    peak(4, 1, 1, None, 20, 3, -1)
    peak(5, 0, 0, 40, 15)
    peak(5, 1, 1, 40, 25)
    return x


def test_missing_distinct_from_zero_and_weights_exclude_padding():
    x = inputs()
    frame = audit.conditions(x)
    for key, expected in dict(
        single=[0],
        energy_missing=[4],
        energy_partial=[3],
        energy_change=[1, 2],
        energy_same=[5],
        precursor_depleted=[1],
        precursor_retained=[2],
        polarity_change=[4],
        carrier_change=[4],
    ).items():
        np.testing.assert_array_equal(np.flatnonzero(frame.masks[key]), expected)
    assert frame.weight[:3].tolist() == [1, 1, 2]
    assert frame.owner[frame.next_scan].tolist() == frame.owner.tolist()
    changed = audit.conditions(x[:, ::-1])
    for name in frame.masks:
        np.testing.assert_array_equal(frame.masks[name], changed.masks[name])


@pytest.mark.parametrize("field", [2, 6, 7, 8, 9, 10])
def test_reject_incompatible_conditions_within_acquisition(field):
    x = inputs()
    x[1, 2, field] += 1
    with pytest.raises(ValueError):
        audit.conditions(x)


def test_energy_only_selector_changes_only_for_swapped_energy():
    x = inputs()

    def energy(features):
        return torch.stack((features[:, 26], 1 - features[:, 26]), dim=1)

    pooled, z = audit.sensitivity(x, audit.conditions(x), energy, block=2)
    assert pooled.sum() == pytest.approx(1)
    for name in ("carrier", "precursor", "ions"):
        assert not z[name].any()
    np.testing.assert_array_equal(z["next_scan"], z["energy"])
    # At 25/50 the two channels tie and argmax selects the first.
    assert z["switch"].tolist() == [False, True, True, False, False, False]
    assert z["within"][1] == pytest.approx(z["next_scan"][1] * 4 / 9, abs=1e-7)
    assert z["within"][0] == 0


def test_matched_bootstrap_recomputes_group_denominators():
    family = np.repeat(np.arange(25), np.arange(25) % 3 + 2)
    left = np.r_[True, np.diff(family) != 0]
    masks = {k: mask for a, b in audit.INTERACTIONS for k, mask in ((a, left), (b, ~left))}
    response = np.where(left[:, None], [2, 3], [-1, 4])
    result = audit.interactions(family, masks, response, 128)
    assert len(result) == len(audit.INTERACTIONS)
    for matrix in result.values():
        np.testing.assert_allclose(matrix, [[3, 3, 3], [-1, -1, -1]])
    assert not audit.interactions(family, masks, response, 128, minimum=26)
