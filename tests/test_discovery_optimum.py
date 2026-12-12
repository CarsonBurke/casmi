import pytest

from scripts.discovery.optimum import Budget, Repair, partition


@pytest.mark.parametrize(("score", "support"), [(0.8, 0.79), (-0.1, 1.0), (0.7, float("nan")), (0.1, True)])
def test_invalid_budget(score, support):
    with pytest.raises(ValueError):
        Budget(score, support)


def test_joint_credit_and_no_double_counting():
    budget = Budget(0.5, 0.75)
    assert budget.score_if(Repair(0, 0, 0, 0)) == 0.5
    assert budget.score_if(Repair(1, 0, 1, 0)) == 0.75
    assert budget.score_if(Repair(1, 1, 1, 0)) == 1
    assert budget.score_if(Repair(0.2, 0.4, 0.5, 0.1)) == pytest.approx(0.55)
    assert budget.score_if(Repair(0, 1, 0, 0)) == 0.5
    assert budget.score_if(Repair(0, 0, 0, 1)) == 0
    with pytest.raises(ValueError):
        Repair(0.4, 1.1, 1)


def test_inverse_handles_no_slack_and_impossible_targets():
    for b in (Budget(0.0, 0.0), Budget(0.5, 0.5), Budget(0.6, 0.75)):
        kw = dict(admit=0.25, rr_added=0.25, loss=0.005)
        assert b.required_fraction(1, **kw) is None
        assert b.required_fraction(0, **kw) == 0
    b = Budget(0.529, 0.79)
    for target in (0.65, 0.70):
        value = b.required_fraction(target, **kw)
        assert b.score_if(Repair(value, **kw)) == pytest.approx(target)


def test_top25_tail_includes_retained_answers_with_zero_credit():
    # Two equally weighted answers, one receives half credit and one
    # is retained but falls below 25. A fixed-rank rewrite may recover both.
    view = dict(
        scores=dict(direct=0.25),
        direct=dict(
            parts=dict(missing=0.0, filtered=0.0, shortlist=0.0, order=0.75), top25=0.50, inside_cost=0.25
        ),
    )
    result = partition(view)
    assert result["retained"] == Budget(0.25, 1)
    assert result["top25"] == Budget(0.25, 0.5)
    view["direct"]["parts"]["missing"] = 0.1
    with pytest.raises(ValueError):
        partition(view)
