import numpy as np

from scripts.discovery import branch_mass_support as assay


def composition(c, h, o):
    row = np.zeros(24, np.uint8)
    row[5] = c + o
    row[6] = 128
    row[assay.C] = c
    row[assay.H] = h
    row[assay.OXYGEN] = o
    return row


def ester():
    full = composition(20, 40, 2)
    cuts = np.stack([composition(0, 0, 1), composition(16, 31, 1), composition(16, 31, 2)])
    cuts[:, 2:5] = [[6, 5, 2], [5, 7, 1], [7, 8, 1]]
    return full, cuts


def test_formula_and_directed_boundary_consistency():
    full, cuts = ester()
    flags, composition = assay.signatures(full, cuts)
    assert composition.tolist() == [16 * 256 + 31]
    assert flags.tolist() == [[0, 0], [1, 0], [2, 0]]
    # Reverse orientations of both outer cuts.
    cuts[:, 2:4] = cuts[:, 2:4][:, ::-1]
    cuts[:, 5] = full[5] - cuts[:, 5]
    cuts[:, 8:] = full[8:] - cuts[:, 8:]
    other, signature = assay.signatures(full, cuts)
    assert np.array_equal(signature, composition)
    assert np.array_equal(other[:, ::-1], flags)
    cuts[2, 3] = 9
    assert len(assay.signatures(full, cuts)[1]) == 0


def test_wrong_charge_or_missing_carbonyl_cannot_match():
    full, cuts = ester()
    cuts[0, 4] = 1
    assert not assay.signatures(full, cuts)[0].any()
    cuts[0, 4] = 2
    cuts[2, 6] += 1
    assert not assay.signatures(full, cuts)[0].any()


def test_charged_product_and_neutral_loss_explanations():
    flags, _ = assay.signatures(*ester())
    assert assay.peak_bits(flags[1], +1, 0, 3) == 1 | 2 | 4 | 8
    assert assay.peak_bits(flags[2], -1, 0, 5) == 1 | 2 | 4 | 8
    assert assay.peak_bits(flags[2], +1, 0, 3) == 1 | 2
    assert assay.peak_bits(flags[1], +1, 0, 3 + 8) == 1 | 2
    assert assay.peak_bits(flags[1], +1, 1, 5) == 1 | 2 | 4 | 16
    assert assay.peak_bits(flags[2], +1, 1, 3) == 1 | 2 | 4 | 16
    assert assay.peak_bits(flags[2], -1, 1, 11) == 1 | 2 | 4 | 16


def test_comparisons_count_peaks_once_and_detect_both_off_center_sides():
    full, cuts = ester()
    peaks = np.zeros((1, 5, 16), np.float32)
    peaks[0, :, 0] = [110, 111, 112, 113, 250]
    peaks[0, :, 2] = 250
    peaks[0, :, 3] = [1, 1, 1, 1, 5]
    peaks[0, :, 7] = 1
    hits = np.zeros((5, 8), np.uint8)
    hits[:, :4] = [[0, 2, 1, 3], [0, 1, 0, 3], [1, 2, 1, 3], [2, 2, 1, 3], [4, 1, 1, 5]]
    hits[2:4, 4:6] = np.array([-600, 600], dtype="<i2").view(np.uint8).reshape(2, 2)
    powers, signature, total = assay._contrast(
        np.array([0]),
        np.array([[1, 0]]),
        np.array([[1, 1]], np.int32),
        peaks,
        np.stack([np.zeros_like(full), full]),
        np.array([0, 0, 3], np.int32),
        cuts,
        np.array([0, 0, 5], np.int32),
        hits,
    )
    assert np.array_equal(total, [4])
    assert signature.tolist() == [[1, 1, 1]]
    assert np.array_equal(powers[0, 0, 2], [0.25] * 3)
    assert not powers[0, 1].any()


def test_mutually_exclusive_branch_opportunities():
    counts = np.array([[2, 2, 1], [1, 1, 1], [0, 0, 0], [2, 1, 0], [0, 1, 0], [1, 0, 0]])
    groups = assay.opportunity(counts)
    assert groups["exchange"].tolist() == [True, False, False, False, False, False]
    del groups["all"]
    assert np.all(np.stack(list(groups.values())).sum(0) == 1)
