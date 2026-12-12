from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_path_mass as mass


def test_uniform_expectation_recovers_exact_average_across_all_assignments():
    group = np.array([[7, 10, 7, 7], [7, 7, 9, -1], [-1, -1, -1, -1]])
    base = np.array([[2, -5, -1, 0], [5, -4, 12, 0], [0, 0, 0, 0]], float)
    price = np.array([[4, 6, 10, -3], [1, 2, 13, 0], [0, 0, 0, 0]], float)
    result = mass.adjust(group, base, price)
    for row in range(len(group)):
        for g in np.unique(group[row]):
            mask = group[row] == g
            if g < 0:
                assert not any(a[row, mask].any() for a in result.values())
                continue
            b = base[row, mask]
            value = price[row, mask]
            expected = np.mean([np.exp(b + p).sum() / np.exp(b).sum() for p in permutations(value - b)])
            fixed = result["fixed"][row, mask]
            agree = result["agreement"][row, mask]
            np.testing.assert_allclose(np.exp(fixed).sum(), np.exp(b).sum())
            np.testing.assert_allclose(np.exp(agree) * expected, np.exp(value))
            for z in (fixed, agree):
                np.testing.assert_allclose(z - z[0], value - value[0])
                if len(value) == 1:
                    np.testing.assert_array_equal(z, b)


def test_conditional_odds_are_invariant_to_formula_offsets_and_permutation():
    group = np.array([[999, 888, 888, 999, -1]])
    base = np.array([[5.0, 90.0, 5.0, -5.0, 0.0]])
    price = np.array([[-900.0, 300.0, -10.0, 450.0, 0.0]])
    shift = np.array([[1500.0, -1123.5, -1123.5, 1500.0, 0.0]])
    left = mass.adjust(group, base, price)
    right = mass.adjust(group[:, ::-1], base[:, ::-1], (price + shift)[:, ::-1])
    for a in left:
        np.testing.assert_allclose(left[a], right[a][:, ::-1], rtol=0, atol=1e-10)


def test_reject_bad_padding_and_numerics_and_admit_empty_roster():
    group = np.full((4, 3), -1)
    b = np.zeros_like(group, float)
    assert all(not x.any() for x in mass.adjust(group, b, b).values())
    for z in (np.ones_like(b), np.full_like(b, np.nan), np.zeros_like(b, np.float32), b[:, :-1]):
        with pytest.raises(ValueError, match="invalid grouped"):
            mass.adjust(group, b, z)


def test_diagnostic_crosses_conserve_exact_original_marginal():
    base = np.array([[1.5, 2.5, 3.5]])
    menu = SimpleNamespace(scores=base, groups=np.array([[0, 0, 1]]), sid=np.array([[1, 2, 3]]))
    scores = dict(independent=base * 2, hazard=-base, coupled=base)
    out = mass.candidates(menu, scores)
    assert len(set(mass.contrasts())) == len(mass.contrasts()) == 19
    assert mass.contrasts()[0] == mass.PRIMARY
    assert all(k in out for pair in mass.contrasts() for k in pair)
    for a, b in (("independent", "hazard"), ("hazard", "independent")):
        x = out[f"{a}_at_{b}"][0]
        np.testing.assert_allclose(np.exp(x[:2]).sum(), np.exp(scores[b][0, :2]).sum())
        assert x[2] == scores[b][0, 2]
        assert x[1] - x[0] == pytest.approx(scores[a][0, 1] - scores[a][0, 0])


def test_grade_decomposes_missing_singletons_and_extreme_wrong_group():
    from scripts.discovery import observed_context_grade as common
    from scripts.discovery import observed_path_mass_grade as grade

    base = np.array([[2.0, -5.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    menu = SimpleNamespace(
        scores=base,
        groups=np.array([[0, 1, 0], [7, -1, -1], [-1, -1, -1]]),
        sid=np.array([[10, 11, 12], [99, -1, -1], [-1, -1, -1]]),
    )
    slot = np.array([0, 0, 3])
    new = base.copy()
    new[0, 1] = 20.0
    scores = mass.candidates(menu, dict(independent=new, hazard=base, coupled=base))
    rows = common.outcomes(scores, menu, slot)
    losses = grade.costs(menu, scores, slot, rows)
    d = grade.summary(np.array([True, True, True]), rows, losses)
    assert d["n"] == 3 and d["retained"] == 2
    assert d["scores"]["independent"]["extreme_group"] == 1
    assert d["scores"]["independent"]["spoil_group"] == 1
    assert d["scores"]["independent.fixed"]["spoil_group"] == 0
    assert d["scores"]["independent.fixed"]["rr"] == pytest.approx(2 / 3)
    assert grade.scales(menu, scores, slot, rows)["independent"]["pure_cross_loss"]["n"] == 1
    with pytest.raises(ValueError, match="development"):
        grade.assess("test")
