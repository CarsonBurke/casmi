import numpy as np

from scripts.discovery import v13_scalar_residual as trial


def test_pool_holds_out_cross_pool_relatives():
    family = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    pool = np.array(list("ababcabc"))
    tests = {k: np.zeros(len(pool), dtype=int) for k in ("family", "source")}
    for k, value, fit, test in trial.splits(family, pool):
        assert not set(family[fit]).intersection(family[test])
        if k == "source":
            assert not set(pool[fit]).intersection(pool[test])
            if value == "a":
                assert not fit[1]
        tests[k] += test
    assert all(np.all(t == 1) for t in tests.values())


def test_minimal_evidence_is_portable():
    x = np.arange(12)[None, :]
    arms = trial.portable(x)
    assert arms["counts"].tolist() == [[0, 1, 2, 3, 4, 5]]
    assert arms["minimal"].tolist() == [[0, 1, 6, 7]]
