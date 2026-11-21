import numpy as np
import pytest

from casmi.prior2.families import FamilyIndex


@pytest.mark.parametrize("numerator,denominator", [(7, 10), (1, 3), (1, 1)])
def test_family_index_matches_exact_jaccard(numerator, denominator):
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 129, 96)
    bits = np.zeros((len(counts), 128), dtype=np.uint8)
    for row, count in zip(bits, counts, strict=True):
        row[rng.choice(len(row), count, replace=False)] = 1
    # Include a pair at Tanimoto exactly .7, a disjoint pair, and empty sets.
    bits[0] = 0
    bits[1, :10] = 1
    bits[1, 10:] = 0
    bits[2, :7] = 1
    bits[2, 7:] = 0
    bits[3] = 0
    bits[3, -10:] = 1
    bits[4] = 0
    packed = np.packbits(bits, axis=1, bitorder="little").view(np.uint64)
    reference = packed[1:2].copy()
    for ref, cand in ((reference, packed[:5]), (packed[::3], packed[1::2]), (packed[:0], packed[:5])):
        intersection = np.bitwise_count(cand[:, None, :] & ref[None, :, :]).sum(axis=-1)
        union = np.bitwise_count(cand[:, None, :] | ref[None, :, :]).sum(axis=-1)
        want = ((union > 0) & (intersection * denominator >= numerator * union)).any(axis=1)
        got = FamilyIndex.build(ref, numerator, denominator).excludes(cand, workers=2)
        np.testing.assert_array_equal(got, want)
