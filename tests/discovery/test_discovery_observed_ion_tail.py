import numpy as np
import pytest

from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import panel_spectra, rel_ions_encode


def observations(shifts=(0.0, 0.00005, 0.00008), different=False):
    n = len(shifts)
    scans = np.arange(n)
    m = 76
    mz = np.linspace(10, 300, m)[None, :] + np.array(shifts)[:, None]
    mz[:, -1] = 500.0
    mz[:, 0] = mz[:, 1]  # exactly duplicated peak, distinct occurrence identities
    power = np.arange(m, 0, -1, dtype=np.float32)[None, :].repeat(n, 0)
    power[:, 1] = power[:, 0]
    return panel_spectra.TrainingBatch(
        scans,
        np.zeros(n, np.uint32),
        np.full(n, 500.0),
        (scans % 2 if different else np.zeros(n, np.int32)),
        np.zeros(n),
        np.zeros(n),
        np.ones(n, bool),
        np.array([0, n]),
        np.column_stack([scans * 10.0 + 10, np.full((n, 5), np.nan)]).astype(np.float32),
        np.arange(n + 1) * m,
        mz.ravel(),
        power.ravel(),
        ("[M+H]+", "[M+Na]+"),
    )


@pytest.mark.slow(reason="Compile the acquisition address and reciprocal recurrence kernels")
def test_omitted_and_kept_are_a_partition_with_physical_repeats():
    b = observations()
    original = rel_ions_encode.encode(b)
    x = tail.measure(b, b.owner_offsets, original.values)
    ids = x.retained[x.retained >= 0]
    np.testing.assert_array_equal(np.sort(np.r_[ids, x.extra]), np.arange(len(b.mz)))
    assert len(set(ids)) == 96 and np.all(x.partner[ids[:3]] < 0)
    assert not x.flags[75] & tail.FRAGMENT
    assert x.flags[42] & tail.CE_REPEAT and x.flags[42] & tail.MULTI and x.partner[42] == 118
    assert x.pairs[0, 1] == 3 * (76 - 3)
    owners, spots = tail.pages(x, repeats=True)
    assert np.all(x.flags[spots[spots >= 0]] & tail.REPEAT)
    owners, spots = tail.pages(x)
    np.testing.assert_array_equal(spots[spots >= 0], x.extra)
    y = tail.decode(b, x, spots, owners)
    np.testing.assert_array_equal(y[:, :, 0][spots >= 0], b.mz[x.extra].astype(np.float32))
    assert not np.any(y[spots < 0])


def test_different_adduct_nonempty_source_and_empty_roster_row():
    b = observations((0.0, 0.0), True)
    old = rel_ions_encode.encode(b)
    source = np.zeros((2, 96, 16), np.float32)
    source[1] = old.values[0]
    x = tail.measure(b, np.array([0, 0, 2]), source)
    assert not (x.flags & tail.REPEAT).any()
    assert not len(tail.pages(x, repeats=True)[0])
    with pytest.raises(ValueError, match="crossed occurrence"):
        tail.decode(b, x, x.retained[1:], np.array([0]))
    source[1, 0, 4] += 100
    with pytest.raises(ValueError, match="absent"):
        tail.measure(b, np.array([0, 0, 2]), source)
