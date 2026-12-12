import numpy as np
import pytest
from scipy.special import logsumexp

from casmi.inverse.analog_memory_writer import Writer, corroboration


def writer(gain=None, alias=None, represented=None):
    prior = np.log([[0.2, 0.8]])
    measured = prior + np.log(2)
    before = np.log([[0.1, 0.3, 0.05, 0.2]])
    delta = np.log([[1.0, 1.0, 4.0, 3.0]])
    identity = np.array([[1, 2, 3, 4]]) if alias is None else np.array([alias])
    seen = np.array([[True, False]]) if represented is None else np.array([represented])
    return Writer(
        prior, measured, before, delta, identity, np.array([[0.0, 0.0] if gain is None else gain]), seen
    )


def test_no_extra_parents_preserves_the_original_mass():
    w = writer()
    assert np.array_equal(w.prices("cw"), w.prices("paths"))
    assert np.exp(logsumexp(w.prices("paths")[0, -2:])) == pytest.approx(0.5)
    assert np.exp(w.prices()[0, 2:4]).sum() == pytest.approx(0.4)


def test_additional_independent_paths_receive_absolute_likelihood():
    w = writer([np.log(3), 0.0])
    z = w.prices("paths")
    # First reconstruction carries 0.2/0.8 of a 0.5 conserved volume,
    # plus two corroborating paths of absolute probability 0.2 each.
    assert np.exp(z[0, 4]) == pytest.approx(0.525)
    assert np.array_equal(w.prices("external"), z)
    assert np.isneginf(w.prices("missing")[0, 4])
    assert np.isfinite(corroboration(np.zeros(2), np.array([1.0e-10, 1000]), 0.0, 0.0)).all()


def test_formula_evidence_precedes_metric_key_assignment():
    w = writer(alias=[1, 2, 1, 4])
    assert np.isneginf(w.prices()[0, 2])
    assert np.isfinite(w.prices()[0, 4])
    correction = np.zeros((1, 6))
    correction[0, 2] = 1
    z = w.prices(adjustment=correction)
    assert np.isfinite(z[0, 2]) and np.isneginf(z[0, 4])


def test_denied_slots_consume_prior_mass():
    w = writer(alias=[1, 2, 3, -1])
    assert np.exp(w.prices()[0, 4]) == pytest.approx(0.1)
    assert np.isneginf(w.prices()[0, 5])
    with pytest.raises(ValueError, match="invalid extra"):
        writer([-1.0, 0.0])
    with pytest.raises(ValueError, match="formula"):
        w.prices(adjustment=np.zeros((1, 3)))
