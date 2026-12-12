import numpy as np
import pytest
from scipy.special import logsumexp

from casmi.models.inverse import analog_memory_presence as m
from casmi.models.inverse import novel_competition as legacy


def setup(duplicates=False):
    prior = np.zeros((1, 2))
    writer = np.log([[0.05, 0.05, 0.09, 0.01, 0.04, 0.06]])
    alias = np.array([[1, 2, 1 if duplicates else 3, 4, 5, 6]])
    owner = np.ones((1, 8), np.int32)
    return prior, writer, alias, owner, np.zeros((1, 2)), np.array([0.0, 1.25, -0.5])


def test_classes_preserve_first_and_ignore_denied_keys():
    keys = np.array([[-1, 2, 1, 2, 2, 1], [4, 4, 4, 2, 3, 2]])
    values = np.array([[100, 3, 4, 3, 2, 6], [1, 4, 2, 6, 2, 6]], float)
    expected = legacy.unique_prices(values[None], keys)[0]
    cls = m.Classes.build(keys, keys.shape[1])
    assert np.array_equal(cls.distinct(values), expected)
    assert np.array_equal(cls.distinct(-values), legacy.unique_prices(-values[None], keys)[0])
    for w in (1, 2, 3):
        wanted = np.concatenate(
            [
                legacy.unique_prices(a[None], b)[0]
                for a, b in zip(np.split(values, 6 // w, axis=1), np.split(keys, 6 // w, axis=1), strict=True)
            ],
            axis=1,
        )
        assert np.array_equal(m.Classes.build(keys, w).distinct(values), wanted)


@pytest.mark.parametrize("duplicates", [False, True])
def test_spend_one_prior_once(duplicates):
    db, before, alias, *rest = setup(duplicates)
    plan = m.Inventory(db, before, alias, *rest)
    scores = dict(plan.price(db, np.zeros_like(before)))
    assert tuple(scores) == m.POLICIES
    assert np.exp(scores["shared"][0, 2:]).sum() == pytest.approx(0.2)
    assert np.exp(scores["all"][0, 2:]).sum() == pytest.approx(0.5 if duplicates else 0.6)
    assert np.exp(scores["conditional"]).sum() == pytest.approx(2.0)
    assert np.allclose(scores["measure"], scores["shared"] + 1.25)
    assert np.isfinite(scores["shared"]).sum() == 8 - int(duplicates)


def test_unknown_formula_and_empty_catalogue_survive():
    db, before, alias, owner, gain, inc = setup()
    owner[0, -1] = 2
    plan = m.Inventory(db, before, alias, owner, gain, inc)
    z = dict(plan.price(db, np.ones_like(before)))
    assert z["shared"][0, -1] == z["raw"][0, -1] == z["conditional"][0, -1]
    assert z["measure"][0, -1] == pytest.approx(z["shared"][0, -1] - 0.5)
    assert logsumexp(z["conditional"][0, :-1]) == pytest.approx(logsumexp(db))
    before[0, :-1] = -np.inf
    owner[0, :-1] = 0
    db[:] = -np.inf
    missing = m.Inventory(db, before, alias, owner, gain, inc)
    z = dict(missing.price(db, np.ones_like(before)))
    assert np.isfinite(z["shared"]).sum() == 1
    assert z["shared"][0, -1] == pytest.approx(before[0, -1])
    assert z["free"][0, -1] == pytest.approx(before[0, -1] + 1.0)


def test_physical_effects_and_formula_ownership():
    args = setup()
    plan = m.Inventory(*args)
    db, before = args[:2]
    delta = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]])
    scores = dict(plan.price(db, delta))
    assert scores["shared"][0, -1] - scores["shared"][0, -2] == pytest.approx(np.log(0.06 / 0.04) + 1)
    assert scores["c"][0, 2] == pytest.approx(np.log(0.1))
    with pytest.raises(ValueError, match="across owners"):
        m.Inventory(*(np.concatenate((v, v)) for v in args[:-1]), args[-1])
    with pytest.raises(ValueError, match="observations"):
        list(plan.price(db, np.full_like(before, np.inf)))


def test_charge_alias_resolves_after_budget_and_after_gain():
    db, before, alias, owner, gain, inc = setup(True)
    owner[0, [1, 4]] = 2
    alias[0, -2:] = 6
    gain[0, 0] = 1.0
    plan = m.Inventory(db, before, alias, owner, gain, inc)
    out = dict(plan.price(db, np.zeros_like(before)))
    assert np.isfinite(out["all"][0, -1])
    assert np.isfinite(out["raw"][0, -2]) and not np.isfinite(out["raw"][0, -1])
    assert np.exp(plan.budget[1]) == pytest.approx(0.10 / 0.17)
