import numpy as np

from scripts.discovery import analog_memory_hurdle as hurdle


def test_factorization_and_empty_slots():
    z = np.array([[5, 5, -np.inf, 3], [1, 5, 5, -np.inf]], float)
    g = np.array([[2, 2, 2, 3], [1, 2, 3, 2]])
    parts = hurdle.factors(z, g, np.array([1, 1]))
    np.testing.assert_allclose(parts.sum(1), [5, 5])
    np.testing.assert_allclose(parts[:, 2], [-np.log(2), 0])
    np.testing.assert_allclose(parts[:, 3], 0, atol=1e-8)


def test_control_reverses_writer_advantage_and_families_stay_intact():
    positive = np.array([True, True, False, False, False])
    values = np.tile(np.array([2.0, 2.0, -1.0, -1.0, -1.0])[:, None], (1, len(hurdle.FIELDS)))
    summary = hurdle.compare_family(np.array([0, 1, 1, 2, 2]), positive, ~positive, values, draws=75)
    assert summary["mean"]["direct"] == 1
    assert summary["joint"]["direct"] == [1, 1]
