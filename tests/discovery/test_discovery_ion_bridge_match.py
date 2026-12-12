"""A small exhaustive oracle for every carrier, direction and H transfer."""

from __future__ import annotations

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import ion_bridge as bridge
from scripts.discovery import ion_bridge_match as match


def _molecule(kind=2):
    parent = np.zeros((2, 24), np.uint8)
    parent[1, 8:] = chem.formula_vector(chem.parse_formula("C9H17N3O6"))
    parent[1, 5] = 18
    side = np.zeros((1, 24), np.uint8)
    side[0, 8:] = chem.formula_vector(chem.parse_formula("C4H7N2O3"))
    side[0, 4:6] = kind, 9
    return bridge.graphs.Inventory(parent, np.array([0, 0, 1], np.int32), side, np.zeros((1, 2), np.uint64))


def _all(table, inv):
    # Example for every possible product, with one scan-specific m/z error.
    labels = dict()
    mass = chem.ELEMENT_MASSES
    for i, row in enumerate(table):
        z = int(row[16])
        d = row[:16].astype(int)
        for direction in (0, 1):
            whole = inv.whole[1, 8:].astype(int)
            side = inv.cuts[0, 8:].astype(int)
            if direction:
                side = whole - side
            used = set()
            for carrier in (0, 1):
                for h in range(-2, 3):
                    delta = d.copy() if carrier else chem.formula_vector({"H": z}).astype(int)
                    delta[1] += h
                    if tuple(delta) in used or min(side + delta) < 0 or min(whole - side + d - delta) < 0:
                        continue
                    used.add(tuple(delta))
                    key = (i, direction, 4 + h + 8 * carrier)
                    mz = (side + delta) @ mass - z * chem.ELECTRON
                    pmz = (whole + d) @ mass - z * chem.ELECTRON
                    labels[key] = (mz, pmz - mz, pmz)
    return labels


@pytest.mark.slow(reason="first-call JIT of indexed measured-product matching")
def test_dense_comparison_including_radical_aliases():
    inv = _molecule()
    table = match.carriers()
    expected = _all(table, inv)
    index = np.ones((len(expected), 2), np.int32)
    index[:, 1] = 0
    values = np.zeros((len(expected), 96, 16), np.float32)
    for i, ((code, _, _), m) in enumerate(expected.items()):
        values[i, 0, :3] = m
        values[i, 0, 6:8] = code, table[code, 16]
    match.validate(index, values, inv)
    off, hits = match.block(index, values, inv)
    assert np.all(np.diff(off).reshape(index.shape)[:, 1] == 0)
    for i, ((code, _, _), m) in enumerate(expected.items()):
        observed = hits[off[2 * i] : off[2 * i + 1]]
        want = {
            (d, channel)
            for (c, d, channel), mass in expected.items()
            if c == code and abs(mass[0] - m[0]) < 0.020
        }
        assert {(d, ch) for d, ch in observed[:, 2:4]} == want
        assert len(observed) == len(want)


def test_peak_growth_both_residuals_direct_or_loss():
    inv = _molecule()
    index = np.ones((1, 1), np.int32)
    table = match.carriers()
    code = 6
    mz, loss, pmz = _all(table, inv)[code, 0, 4]
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :, :3] = mz + 0.001, loss - 0.002, pmz - 0.001
    values[0, :, 6:8] = code, table[code, 16]
    values[0, 0, :3] = mz + 1, loss + 0.001, pmz + 1.001
    values[0, 1, :3] = mz - 0.001, loss - 1, pmz - 1.001
    off, hits = match._match(index, values, inv.cut_off, inv.cuts, inv.whole, table, 0)
    assert off.tolist() == [0, len(hits)]
    hits = hits[(hits[:, 2] == 0) & (hits[:, 3] == 4)]
    hits = hits[hits[:, 0].argsort()]
    np.testing.assert_array_equal(hits[:, 0], np.arange(96))
    words = hits[:, 4:].copy().view("<i2")
    assert words[0, 0] == 32767 and words[1, 1] == -32768
    np.testing.assert_allclose(words[2:, 0], 100, atol=2)
    np.testing.assert_allclose(words[2:, 1], -200, atol=2)


def test_crossed_polarity_fail_closed():
    inv = _molecule()
    index = np.ones((1, 1), np.int32)
    values = np.zeros((1, 96, 16), np.float32)
    values[0, 0, 0] = 100
    values[0, 0, 6:8] = 6, -1
    with pytest.raises(ValueError, match="charge"):
        match.block(index, values, inv)
