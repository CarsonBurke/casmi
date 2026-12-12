"""The dense catalogue reference must be independent of the new sampler and its inputs."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import fit_structure_audit as check
from scripts.discovery import isomer_support_issue, rotation_plan, rotation_support


@pytest.mark.parametrize("n", [2, 5, 34, 35, 68, 770, 945])
def test_lottery_matches_public_formula_schedule(n):
    formula = np.array([[2, 4, 0, 10, 0]], dtype="<i2")
    exclude = np.array([0, 1])
    support = SimpleNamespace(
        formula=formula, **isomer_support_issue.sample(formula, np.array([132]), np.array([n]), exclude)
    )
    order, tail = rotation_plan.sample(support, exclude)
    maps, _ = rotation_support.address_maps(support, order)
    reference = np.r_[support.address, tail][maps[:, :-1]]
    np.testing.assert_array_equal(check.literal(formula[0], 132, 132 + n, exclude + 132), reference)


def roster():
    # Lexicographic order reverses physical order. The middle group
    # occurs only in the held role, and must never nominate a negative.
    bank = SimpleNamespace(
        off=np.array([0, 75, 80, 83]),
        formula=np.array([[3, 1], [2, 1], [1, 1]]),
        group=np.array([0, 2, 1, 2, 0]),
        owners=np.arange(5, dtype=np.uint32) + 10,
    )
    donor = np.array([0, 1])
    answers = np.array([42, 80, 77, -1, 15])
    lex = np.arange(2, -1, -1)
    slots = np.setdiff1d(np.r_[0:75, 80:83], answers[donor]).astype("<i4")
    small = check.literal(bank.formula[2], 80, 83, np.array([80]))
    large = check.literal(bank.formula[0], 0, 75, np.array([42]))
    maps = np.searchsorted(slots, np.column_stack((small, large, np.full(24, 999)))).astype("<i4")
    support = SimpleNamespace(
        owners=bank.owners[donor],
        groups=np.array([2, 0]),
        off=np.array([0, 2, 2, 34]),
        log_weight=np.log([1, 1, 74 / 32]).astype("<f4"),
        slots=slots,
        family=np.where(slots < 75, 2, 0),
        maps=maps,
    )
    return bank, lex, donor, answers, support


def test_unobserved_groups_and_changed_held_witnesses():
    b, lex, donor, answers, s = roster()
    expected = check.verify(b, lex, donor, answers[donor], s)
    epochs = check.contact(s, answers)
    assert not epochs[:4].any()
    assert epochs[4] in (10, 11)
    assert expected["comparisons"] == 24 * 34
    answers[2:] = [77, 82, 4]
    assert check.verify(b, lex, donor, answers[donor], s) == expected
    assert check.contact(s, answers)[3] == 24


@pytest.mark.parametrize(
    "field", ["owners", "groups", "log_weight", "family", "off", "pad", "order", "negative"]
)
def test_rejects_changed_address_axis_budget_or_density(field):
    b, lex, donor, answers, s = roster()
    if field == "pad":
        s.maps[0, -1] = 0
    elif field == "order":
        s.maps[1, :2] = s.maps[1, 1::-1]
    elif field == "negative":
        s.maps[2, 10] = -1
    else:
        getattr(s, field)[0] += 1
    with pytest.raises(ValueError):
        check.verify(b, lex, donor, answers[donor], s)
