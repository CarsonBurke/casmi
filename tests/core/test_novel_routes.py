from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.inverse import novel_routes as routes


def formula(s):
    return chem.formula_vector(chem.parse_formula(s)).astype(np.int16)


def inventory():
    vectors = np.stack(
        [formula(s) for s in ("C4H8", "C4H10", "C5H10", "C4H12N2", "C5H12O", "C2H5Cl", "C2H5Br")]
    )
    vectors = vectors[np.argsort(vectors @ chem.ELEMENT_MASSES)]
    n = len(vectors)
    return routes.search.Inventory(
        vectors @ chem.ELEMENT_MASSES, vectors, np.arange(n + 1) * 3, np.full(n, 2)
    )


@pytest.mark.parametrize("carrier", ["[M+H]+", "[M-H]-", "[2M+H]+", "[M+2H]2+"])
@pytest.mark.parametrize("depth", [1, 128])
def test_complete_route_parity(carrier, depth):
    grid = inventory()
    parent = routes.law.inventory(grid, np.arange(grid.off[-1]), np.array([1, 4]))
    wanted = formula("C5H12")
    mz = chem.parse_adduct(carrier).ion_mz(wanted @ chem.ELEMENT_MASSES)
    batch = SimpleNamespace(
        _vocab=(carrier,),
        owner_offsets=np.array([0, 3]),
        adduct_id=np.zeros(3, int),
        precursor_mz=np.array([mz, mz, mz + 1e-4]),
    )
    _, ad, pmz = routes.search.measurements(batch)
    actual = routes.route(
        grid, routes.signature(grid.formula), np.diff(parent.off), ad, pmz, batch._vocab, depth
    )
    old = next(routes.law.routes(grid, parent, np.array([3]), batch, depth=depth))
    for k in ("owner", "formula", "parent", "shift", "branch", "costs"):
        np.testing.assert_array_equal(getattr(actual, k), getattr(old, k))
    np.testing.assert_allclose(actual.evidence, old.evidence, rtol=0, atol=1e-9)


def test_signed_filter_and_empty_index():
    grid = inventory()
    flags = np.full(grid.off[-1], 0, np.uint8)
    flags[[0, 1, 3]] = routes.isomers.RADICAL
    actual = routes.eligibility(grid.off, grid.reps, flags, np.array([0, 2, 4]))
    np.testing.assert_array_equal(actual, np.r_[0, 0, grid.reps[2:]])
    out = routes.route(
        grid,
        routes.signature(grid.formula),
        np.zeros_like(actual),
        np.array([0]),
        np.array([61.0]),
        ("[M-H]-",),
        1,
    )
    assert len(out.evidence) == len(out.parent) == 0


def test_legal_channel_weights_including_br_and_cl_isotopes():
    g = inventory()
    vocab = ("[M+H]+", "[M+Na]+")
    pmz = np.array([65.0, 100.0])
    ad = np.arange(2)
    _, _, ptr, params = routes.prepare(g.mass, ad, pmz, vocab)
    z = routes.evidence(g.formula, g.mass, pmz, ptr, params)
    old = routes.search.evidence(
        g, np.zeros(len(z), int), np.arange(len(z)), np.array([0, 0]), ad, pmz, vocab
    )[0]
    np.testing.assert_allclose(z, old, rtol=0, atol=1e-9)


def test_archive_keeps_distinct_equations_and_complete_target_addresses():
    grid = inventory()
    ad = np.array([0, 1])
    vocab = ("[M+H]+", "[M+Na]+")
    mass = formula("C5H12") @ chem.ELEMENT_MASSES
    pmz = np.array([chem.parse_adduct(v).ion_mz(mass) for v in vocab])
    # Deliberately collide every source composition. Full vector checks remain binding.
    rows, selected, first, score, volume, masks = routes.route(
        grid, np.zeros(len(grid.mass), np.uint64), grid.reps, ad, pmz, vocab, 128, archive=True
    )
    g, k = np.divmod(first[selected], len(routes.DELTA))
    np.testing.assert_array_equal(grid.formula[g] + routes.DELTA[k], rows.formula)
    np.testing.assert_array_equal(volume[selected], np.bincount(rows.branch, weights=rows.costs))
    np.testing.assert_allclose(score[selected], rows.evidence, rtol=1e-6)
    for i, branch in enumerate(selected):
        bitmask = int(masks[branch, 0]) | (int(masks[branch, 1]) << 64)
        expected = sum(1 << int(t) for t in rows.shift[rows.branch == i])
        assert bitmask == expected
