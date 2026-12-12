import numpy as np
import pytest

from scripts.discovery import multiplex_gradient as study


def test_incremental_solve_matches_literal_repeated_labels_and_held_answers_irrelevant():
    rng = np.random.default_rng(11)
    spectra = study.normalized(rng.random((9, 4)))
    kernel = (spectra @ spectra.T) ** 2
    single = np.arange(3)
    extra = np.array([3, 4])
    pairs = np.array([[5, 6], [7, 8]])
    size = np.array([1, 1, 1, 2, 3, 1, 1, 1, 1])
    mean = study.normalized(rng.random((9, 6)))
    common = study.normalized(rng.random((9, 6)))
    common[single] = mean[single]
    centroid = mean.copy()
    mean[extra] *= 0.65
    perm = np.array([1, 0])
    targets = centroid, common, mean
    answer = study.predictions(kernel, single, extra, pairs, size, targets, perm)
    for name, ref in answer.items():
        n = np.arange(3 if name == "single" else 5)
        if name == "repeat":
            n = np.repeat(n, size[n])
        y = (common if name == "shared" else mean if name == "repeat" else centroid).copy()
        if name == "swapped":
            y[extra] = y[extra[perm]]
        labels = y[n].copy()
        if name == "repeat":
            labels[3] += 0.15
            labels[4] -= 0.15
        delta = (kernel[pairs[:, 0]] - kernel[pairs[:, 1]])[:, n]
        expected = delta @ np.linalg.solve(kernel[np.ix_(n, n)] + study.RIDGE * np.eye(len(n)), labels)
        np.testing.assert_allclose(ref, expected, atol=1e-10)
    for y in targets:
        y[pairs.ravel()] = np.nan
    again = study.predictions(kernel, single, extra, pairs, size, targets, perm)
    for key in answer:
        np.testing.assert_array_equal(answer[key], again[key])
    with pytest.raises(ValueError):
        study.coefficients(kernel, np.r_[single, 5], extra, pairs, size, 0.1)


def test_spectral_exchange_is_local_without_multiplicity_change():
    dose = np.array([2, 2, 2, 3, 3, 3, 3, 2])
    adduct = np.array([1, 1, 1, 1, 1, 1, 1, 2])
    pmz = np.array([110, 112, 111, 205, 250, 251, 203, 500])
    order = study.scramble(adduct, dose, pmz)
    assert np.array_equal(np.sort(order), np.arange(8))
    assert order[[3, 4, 5, 6, 7]].tolist() == [6, 5, 4, 3, 7]
    assert (order[:3] != np.arange(3)).all()
