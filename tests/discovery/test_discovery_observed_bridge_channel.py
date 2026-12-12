from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel


def _raw(pmz, mz, adduct=6):
    # C2H6 + C3H8 are distinct physical candidates. Include a padded owner
    # and a measured owner whose known candidates have no bridge support.
    index = np.array([[2, 1, 0], [0, 0, 0], [1, 0, 0]], np.int32)
    whole = np.zeros((3, 24), np.uint8)
    whole[1, 5:10] = (2, 128, 0, 2, 6)
    whole[2, 5:10] = (3, 128, 0, 3, 8)
    cuts = np.zeros((2, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    off = np.array([0, 0, 1, 2], np.int32)
    values = np.zeros((3, 96, 16), np.float32)
    for p, x in enumerate(mz):
        values[0, p, :8] = x, pmz - x, pmz, 0.1, 0.5, 0, adduct, 1
    values[2, 0, :8] = 3, pmz - 3, pmz, 1, 1, 0, adduct, 1
    return SimpleNamespace(index=index, values=values, whole=whole, cuts=cuts, cut_off=off)


def _events(obj, pos=1):
    flat = np.flatnonzero(obj.position.ravel() == pos)
    assert len(flat) == 1
    first, last = obj.hit_off[flat[0] : flat[0] + 2]
    return obj.hits[first:last], obj.isotope[first:last]


@pytest.mark.slow(reason="JIT for modal precursor and isotope feasibility on first call")
def test_reassigned_carrier_and_virtual_inverse():
    mass = chem.formula_mass({"C": 2, "H": 6})
    pmz = chem.parse_adduct("[M+Na]+").ion_mz(mass)
    mz = chem.parse_adduct("[M+Na]+").ion_mz(chem.formula_mass({"C": 1, "H": 3}))
    raw = _raw(pmz, [mz, mz])
    model = channel.condition(raw)
    assert model.position.shape == (4, 3)
    changed = np.flatnonzero((model.position == 1).any(1))[0]
    assert model.values[changed, 0, 6] == model.values[changed, 1, 6] == 9
    assert raw.values[0, 0, 6] == 6 and model.values[changed, 0, 0] == raw.values[0, 0, 0]
    hit, retained = _events(model)
    assert len(hit) == 4 and not retained.any()
    assert np.all(hit[:, 3] == 12)
    assert _events(model, 6)[0].size == 0
    delta = np.arange(model.position.size).reshape(model.position.shape).astype(np.float32) + 1
    expected = np.zeros_like(raw.index)
    expected.ravel()[model.position[model.position >= 0]] = delta[model.position >= 0]
    np.testing.assert_array_equal(model.restore(delta), expected)
    np.testing.assert_array_equal(model.restore(np.stack([delta, delta])), np.stack([expected, expected]))
    with pytest.raises(ValueError, match="wrong virtual"):
        model.restore(delta[:1])
    with pytest.raises(ValueError, match="nonfinite"):
        model.restore(np.full_like(delta, np.nan))


def test_isotope_both_sides():
    parent = chem.formula_mass({"C": 2, "H": 6}) + chem.PROTON
    peak = chem.formula_mass({"C": 1, "H": 3}) + chem.PROTON
    raw = _raw(parent + isotope.DM_C13, [peak, peak + isotope.DM_C13])
    model = channel.condition(raw)
    hits, k = _events(model)
    exact = hits[:, 3] == 4
    assert len(hits[exact]) == 4
    np.testing.assert_array_equal(k[exact], hits[exact, 0])
    assert np.max(np.abs(hits[exact, 4:].copy().view("<i2"))) < 3
    assert np.all(model.heavy[model.owner == 0] <= 1)


def test_c13_two_requires_split():
    parent = chem.formula_mass({"C": 2, "H": 6}) + chem.PROTON
    peak = chem.formula_mass({"C": 1, "H": 3}) + chem.PROTON
    model = channel.condition(
        _raw(parent + isotope.DM_C13_2, [peak, peak + isotope.DM_C13, peak + isotope.DM_C13_2])
    )
    events, k = _events(model)
    assert len(events) > 0 and np.all(k == 1)
    exact = events[:, 3] == 4
    assert exact.sum() == 2 and np.all(events[exact, 0] == 1)


def test_empty_all():
    raw = _raw(1, [1])
    raw.index.fill(0)
    raw.values.fill(0)
    conditioned = channel.condition(raw)
    assert conditioned.index.shape == raw.index.shape and not len(conditioned.hits)
    assert np.array_equal(conditioned.restore(raw.index), raw.index)
    assert np.array_equal(channel.channels()[1][:, 7:], bridge.carriers()[channel.channels()[2], :16])
