import numpy as np
import pytest

from casmi.inverse import completion_placement as law
from casmi.inverse import local_transduction as lt
from casmi.structure.certify import csr_of
from scripts.discovery import rel_completion_placement_evidence as evidence


def chain():
    return (
        (np.array([3, 2, 2, 2, 3]) << 13) | lt.NEUTRAL | 6,
        np.array([[i, i + 1] for i in range(4)]),
        np.ones(4, np.int64),
    )


@pytest.mark.slow(reason="initial Numba compilation of both legal edit families")
def test_unique_products_are_path_invariant():
    z, e, o = chain()
    d, _, n, same, lost = law.alternatives(z, e, o, -1)
    assert n == 12 and same > 0 and not lost
    assert len(d) == len(np.unique(d)) == 1
    k = int(np.flatnonzero((lt.RULES[:, 0] == lt.ADD) & (lt.RULES[:, 2] == 8) & (lt.RULES[:, 3] == 1))[0])
    x, _, n, same, lost = law.alternatives(z, e, o, k)
    assert (len(x), n, same, lost) == (3, 5, 0, 0)
    r, _, _, _, _ = law.alternatives(z[::-1].copy(), 4 - e, o, k)
    np.testing.assert_array_equal(np.sort(x), np.sort(r))


@pytest.mark.slow(reason="initial Numba compilation of DFS cut inventory")
def test_one_and_two_cut_central_inventory():
    z, e, o = chain()
    f, cuts, enter, stop = evidence.tree(z, e, o, csr_of(len(z), e, np.arange(len(e))))
    assert tuple(f[0, 8:10]) == (5, 12) and len(cuts) == 4
    out = np.zeros(24, np.int16)
    seen = []
    for i, a in enumerate(cuts):
        for b in cuts[:i]:
            evidence.central(f, enter, stop, a, b, out)
            assert out[9] == 2 * out[8] and out[4] == 2
            seen.append(int(out[8]))
    assert sorted(seen) == [1, 1, 1, 2, 2, 3]
    # Two terminal cuts outside the root-containing component.
    e = np.array([[0, 1], [1, 2], [0, 3], [3, 4]])
    z[0], z[2] = z[2], z[0]
    f, cuts, enter, stop = evidence.tree(z, e, o, csr_of(len(z), e, np.arange(len(e))))
    evidence.central(f, enter, stop, 2, 4, out)
    assert tuple(out[8:10]) == (3, 6)


@pytest.mark.slow(reason="initial Numba compilation of observed product matching")
def test_exact_peak_and_complement_saturate_once():
    z, e, o = chain()
    f = evidence.tree(z, e, o, csr_of(len(z), e, np.arange(len(e))))
    x = evidence.match.MASSES
    measured = np.zeros((96, 16), np.float32)
    measured[0, 0] = x[0] + 4 * x[1] - evidence.match.ELECTRON
    measured[0, 1] = 4 * x[0] + 9 * x[1]
    measured[0, 2] = measured[0, 0] + measured[0, 1]
    measured[0, 3] = 1
    measured[0, 7] = 1
    table = np.zeros((1, 17), np.int16)
    table[0, 1] = table[0, 16] = 1
    ref = evidence.index(measured, table)
    out = np.zeros(evidence.WIDTH)
    evidence.measure(f, ref, measured, out)
    assert np.allclose(out[:4], 1.0, atol=1e-5)
