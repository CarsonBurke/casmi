import numpy as np

from scripts.discovery import prospective_cap as cap


def test_strict_inequality_all_constraints_and_neutral_ties():
    prior = np.array(
        [[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [2.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]
    )
    change = np.array([[0.0, 2.0, 3.0], [0.0, 2.0, 4.0], [0.0, 1.0, 1.0], [0.0, -2.0, -1.0], [0.0, 0.0, 1.0]])
    active = np.ones_like(prior, bool)
    target = np.ones(len(prior), int)
    assert cap.feasible(prior, change, active, target).tolist() == [True, False, False, False, False]
    assert cap.feasible(prior, change, active, target, radius=np.inf).tolist() == [
        True,
        False,
        True,
        False,
        False,
    ]
    assert cap.feasible(prior, change, active, target, radius=np.inf, signed=True).tolist() == [
        True,
        False,
        True,
        True,
        False,
    ]
    active[:, 2] = False
    assert cap.feasible(prior, change, active, target)[1]


def test_shared_family_draws_and_small_cells():
    labels = np.repeat(np.arange(36), 2)
    mask = labels < 8
    x = np.linspace(0, 1, len(labels))
    values = dict(a=x, b=x[::-1])
    out = cap.cell_intervals(labels, dict(all=np.ones_like(mask), small=mask), values, (("a", "b"),))
    main = out["contrasts"]["a - b"]
    ci, _ = cap.original.common.round_grade.intervals(labels, (x - x[::-1])[:, None, None], draws=8192)
    assert np.allclose(main["all"]["ci95"], ci[0, 0], atol=1e-12)
    assert "ci95" not in main["small"]
