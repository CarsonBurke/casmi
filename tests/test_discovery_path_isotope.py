"""Exact physical, common-H and asymmetric isotope ambiguity cases."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_fit_routes_table import fixture

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import fit_routes_calibration as cal
from scripts.discovery import observed_bridge
from scripts.discovery import path_isotope as alias


def decode(x, y, z):
    return np.array(
        [
            *((int(x) >> (9 * i)) & 511 for i in range(7)),
            *((int(y) >> (9 * i)) & 511 for i in range(7)),
            int(z) & 511,
            (int(z) >> 9) & 511,
        ]
    )


def test_signed_limb_inventory_exact_up_to_high_atoms():
    heavy = np.array([127, 253, 17, 150, 25, 119, 87, 92, 9, 3, 1, 2, 1, 17, 3, 6], np.uint8)
    a, b, c = alias.packed(heavy, 0)
    np.testing.assert_array_equal(heavy, decode(a, b, c))
    for carrier in observed_bridge.carriers():
        x, y, z = alias.packed(carrier, 0)
        np.testing.assert_array_equal(decode(a + x, b + y, c + z), heavy + carrier[:16])
    np.testing.assert_allclose(alias._mass(a, b, c, 0.0), heavy @ chem.ELEMENT_MASSES)


def test_all_modes_explicit_signed_composition():
    whole = np.zeros(24, np.uint8)
    whole[8:12] = [30, 98, 2, 5]
    pieces = np.zeros((2, 24), np.uint8)
    pieces[0, 8:12] = 4, 11, 0, 1
    pieces[1, 8:12] = 11, 29, 1, 3
    p, x, y = [row[8:].astype(int) for row in (whole, *pieces)]
    sites = alias.packed(whole, 8)
    for mode, declared, held in product(range(6), range(2), range(3)):
        carrier = observed_bridge.carriers()[8]
        # [M+NH4]+ competes against ordinary proton transfer.
        h = np.zeros(8, np.uint8)
        if mode >= 4:
            h[1:4] = 1, mode - 4, 2 + 8 * declared
        else:
            h[1:4] = 4 + 16 * declared + 32 * mode, 1, 0
        a, b, c, *_ = alias._key(mode >= 4, h, held, 1, carrier, sites, pieces, pieces)
        expected = (y - x, p - y - x, y - x, p - y + x, y, p - y)[mode].copy()
        expected[1] -= 2
        if declared:
            expected += carrier[:16]
        else:
            expected[1] += 1
        np.testing.assert_array_equal(expected, decode(a, b, c))
        assert c >> 18 == held


def test_gaussian_scalar_integral():
    # One carbon and H versus a 13C. Numerical quadrature of optimal
    # pointwise posterior prediction independently of the closed form.
    sigma = 0.0018
    keys = np.array([[513, 0, 0], [1, 0, 1 << 18]], np.int64)
    a, b, c, d = alias.integral(keys, 2, sigma, isotope.DM_C13, np.empty(2), np.empty(2, np.int32))
    assert b == d == 2
    for s, result in ((sigma, a), (sigma / 2, c)):
        x = np.linspace(0.97, 1.03, 100001)
        delta = x[:, None] - [chem.MONOISOTOPIC["H"], isotope.DM_C13]
        density = np.exp(-0.5 * (delta / s) ** 2) / (s * (2 * np.pi) ** 0.5)
        assert abs(np.trapezoid(density.max(1), x) - result) < 2e-8


@pytest.mark.slow(reason="first-call signed ion projection and packed census")
def test_assigned_support_and_exchange_alias():
    data = fixture(2)
    v, two = data.bridge, data.paths
    code, params = cal.profiles(v)
    x = alias.census(
        0,
        len(v.owner),
        v.owner,
        v.index,
        v.values,
        v.channel,
        code,
        params,
        observed_bridge.carriers(),
        (v.whole, v.cut_off, v.cuts, two.ring_off, two.ring),
        (v.hit_off, v.hits, v.isotope),
        (two.off, two.hits, two.isotope),
        128,
    )
    axis = x.sum(0)
    stats = SimpleNamespace(**dict(zip(alias.FIELDS, axis[0], strict=True)))
    assert stats.paths == len(v.hits) + len(two.hits)
    assert stats.pairs > stats.exchange > 0
    assert stats.pairs >= stats.perfect_formula >= stats.known_label > stats.finite
    assert stats.perfect_formula >= stats.half_noise_label >= stats.known_label
    assert stats.half_noise_label >= stats.half_noise >= stats.finite
    assert stats.class_label >= stats.class_finite
    np.testing.assert_allclose(
        axis[alias.STRATA.index("carbon_alias")], axis[alias.STRATA.index("hydrogen_alias")]
    )
    assert not stats.ambiguous_tick
