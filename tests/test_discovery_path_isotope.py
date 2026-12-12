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


@pytest.mark.slow(reason="Compile alternative K1/K2 isotope series")
def test_coherent_nonmodal_parent_exposure():
    from dataclasses import replace

    from test_discovery_observed_two_channel import _inputs

    from scripts.discovery import observed_bridge_channel as first
    from scripts.discovery import observed_two_channel as second
    from scripts.discovery import path_isotope_channels as channels

    ordinary, inv = _inputs()
    baseline = channels.audit(ordinary, second.assign(ordinary, inv))
    assert baseline["offers"] == 2 and baseline["ambiguous_offers"] == 0
    source = ordinary.source
    index = np.zeros_like(source.index)
    index[0, 0] = 1
    whole, cuts = source.whole.copy(), source.cuts.copy()
    whole[1, 8:10] = 30, 62
    cuts[0, 8:10] = 12, 25
    cuts[1, 8:10] = 10, 21
    values = np.zeros_like(source.values)
    proton = chem.parse_adduct("[M+H]+")
    mass = proton.ion_mz(chem.formula_mass({"C": 30, "H": 62}))
    product_mz = proton.ion_mz(chem.formula_mass({"C": 8, "H": 16}))
    # Alternate [M]+ 13C has comparable total mass but different product.
    assert observed_bridge.ADDUCTS[20] == "[M]+"
    delta = isotope.DM_C13 - chem.MONOISOTOPIC["H"]
    for p, (pmz, mz, declared) in enumerate(
        ((mass, product_mz, 20), (mass, product_mz + delta, 20), (mass, product_mz, 6))
    ):
        values[0, p, :8] = mz, pmz - mz, pmz, 0.1, 0.5, 0, declared, 1
    v = first.condition(replace(source, index=index, whole=whole, cuts=cuts, values=values))
    two = second.assign(v, inv)
    stats = channels.audit(v, two)
    assert stats["candidate_parents"] == 2
    assert stats["ambiguous_owners"] == stats["ambiguous_offers"] == 1
    assert stats["distinct_carriers"] == stats["changed_heavy_count"] == 1
    assert 0 < stats["excluded_mass"] < 0.5
    for prefix in ("official_", "core_"):
        assert stats[prefix + "per_peak"] >= stats[prefix + "coherent"] >= stats[prefix + "modal"]
    assert stats["core_displaced"] == 1


@pytest.mark.slow(reason="Compile readonly signed FIT path streams")
def test_allocation_statistics_across_virtual_rows():
    from scripts.discovery import path_isotope_issue as issue

    data = fixture(1)
    v, t = data.bridge, data.paths
    for x in (
        v.owner,
        v.index,
        v.values,
        v.channel,
        v.hit_off,
        v.hits,
        v.isotope,
        v.whole,
        v.cut_off,
        v.cuts,
        t.off,
        t.hits,
        t.isotope,
        t.ring_off,
        t.ring,
    ):
        x.flags.writeable = False
    result, stats = issue.reduce_stats(data, block=1)
    assert stats["first_events"] > 0
    assert result["all"]["owners"] == 2
    assert result["all"]["total"]["paths"] == len(v.hits) + len(t.hits)
    summary, _ = issue.reduce_stats(data, block=32)
    assert result == summary
