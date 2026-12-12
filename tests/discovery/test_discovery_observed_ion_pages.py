from dataclasses import replace

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as modal
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import panel_spectra, rel_ions_encode


def inputs(n):
    scans = np.arange(n)
    carrier = chem.parse_adduct("[M+Na]+")
    pmz = np.full(n, 210.0, np.float64)
    peak = np.full(n, 12.0, np.float64)
    pmz[96:] = carrier.ion_mz(chem.formula_mass({"C": 2, "H": 6}))
    peak[96:] = carrier.ion_mz(chem.formula_mass({"C": 1, "H": 3}))
    batch = panel_spectra.TrainingBatch(
        scans,
        np.zeros(n, np.uint32),
        pmz,
        np.zeros(n, np.int32),
        np.zeros(n),
        np.zeros(n),
        np.ones(n, bool),
        np.array([0, n]),
        np.full((n, 6), np.nan, np.float32),
        np.arange(n + 1),
        peak,
        np.ones(n, np.float32),
        ("[M+H]+",),
    )
    retained = rel_ions_encode.encode(batch)
    index = np.array([[1, 0, 2]], np.int32)
    whole = np.zeros((3, 24), np.uint8)
    whole[1, 5:10] = (2, 128, 0, 2, 6)
    whole[2, 5:10] = (3, 128, 0, 3, 8)
    cuts = np.zeros((3, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    cuts[-1, [0, 2]] = 2
    base = bridge.Inputs(
        np.array([-1, 3, 4], np.int32),
        np.zeros((3, 48, 8), np.uint8),
        retained.values,
        whole,
        np.array([0, 0, 1, 3], np.int32),
        cuts,
        np.array([[2, 0], [2, 0], [4, 0]], np.uint64),
        index,
        None,
        None,
    )
    inv = k2.Inventory(
        np.zeros(4, np.int32),
        np.empty((0, 24), np.uint8),
        np.empty(0, np.uint8),
        np.array([[0, 0], [0, 0], [1, 0]], np.int32),
    )
    return batch, tail.measure(batch, batch.owner_offsets, retained.values), modal.condition(base), inv


@pytest.mark.slow(reason="First modal resolution and both event matchers")
def test_unexposed_acquisitions_may_split_candidate_masks():
    b, x, v, inv = inputs(98)
    assert len(v.index) == 1
    axis = pages.plan(v, b, x)
    assert axis.origin.tolist() == [0, 0]
    assert axis.occurrences[0, :2].tolist() == [96, 97]
    assert np.array_equal(axis.index.sum(0), v.index[0])
    a, b = pages.events(v, inv, axis, slice(None))
    for j, row in enumerate(axis.index):
        direct = modal.condition(replace(v.source, index=row[None], values=axis.measured))
        k = pages.paired.assign(direct, inv)
        assert np.array_equal(axis.channel[j], direct.channel[0])
        for packed, expected in (
            (a, (direct.hit_off, direct.hits, direct.isotope)),
            (b, (k.off, k.hits, k.isotope)),
        ):
            spans = packed[0][j * 3 : j * 3 + 4]
            # The one-off direct call repacks live candidates to the left.
            # The incremental call preserves the parent's previous column.
            counts = direct.restore(np.diff(expected[0]).reshape(1, -1))
            np.testing.assert_array_equal(np.diff(spans), counts[0])
            np.testing.assert_array_equal(packed[1][spans[0] : spans[-1]], expected[1])
    assert len(a[1]) > 0


def test_empty_increment():
    batch, x, v, _ = inputs(20)
    a = pages.plan(v, batch, x)
    assert len(a.origin) == 0 and a.index.shape == (0, 3)
    with pytest.raises(ValueError, match="prefix"):
        pages.plan(v, batch, replace(x, retained=np.full_like(x.retained, -1)))
