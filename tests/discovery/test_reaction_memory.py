import numpy as np

from scripts.discovery import reaction_memory as memory


def test_hash_respects_side_and_permutation():
    atom = np.arange(6, dtype=np.int32) + 1
    i = np.arange(5, dtype=np.int32)
    edges = i + ((i + 1) << 8) + (1 << 16)
    rev = i * 256 + i + 1 + (1 << 16)
    forward = memory.directed(atom, edges)
    backward = memory.directed(atom, rev[::-1].copy())
    np.testing.assert_array_equal(forward, backward[::-1, ::-1, :])
    atom[0] += 12
    changed = memory.directed(atom, edges)
    np.testing.assert_array_equal(forward[2, 1], changed[2, 1])
    np.testing.assert_array_equal(forward[2, 0, :2], changed[2, 0, :2])
    assert forward[2, 0, 2] != changed[2, 0, 2]


def test_hydrogen_alias_rejects_both_possible_origins():
    mass = np.array([[80.0, 180.0], [80.0 + memory.H, 180.0 - memory.H], [110.0, 150.0]], np.float32)
    assert [memory.unique_split(mass, t) for t in range(3)] == [False, False, True]
    assert not memory.unique_split(np.array([[90.0, 90.0]], np.float32), 0)


def test_precursor_tolerance_and_complement_must_both_pass():
    a, b = 100.0, 175.0
    h = memory.H
    product = a + memory.PROTON + h
    p = a + b + memory.PROTON
    peaks = (np.arange(4), np.full(3, product), np.array([0.1, 0.02, 0.2]), np.array([p, p, p + 0.004]))
    assert [memory.hit(i, a, b, 1, peaks) for i in range(3)] == [2, 1, 0]
    assert memory.hit(0, b, a, 1, peaks) == 0


def test_fold_exclusion_preserves_effective_owner_count():
    from scripts.discovery import reaction_memory_score as score

    owner = np.array([0, 0, 1, 1, 2])
    fold = np.array([1, 1, 1, 1, 2, 1, 2])
    events = np.array([0, 1, 3, 3, 1])
    axis = np.array([0, 0, 0, 0, 0, 0, 0])
    a, c = score.predict(axis, owner, fold, events)
    np.testing.assert_array_equal(c, [1, 1, 1, 1, 2, 1, 2])
    np.testing.assert_allclose(a[0], np.array([3, 4, 3, 3]) / 13)
    np.testing.assert_allclose(a[-1], np.array([3.5, 3.5, 3, 4]) / 14)
    events[:4] = 2
    b, _ = score.predict(axis, owner, fold, events)
    np.testing.assert_array_equal(a[fold == 1], b[fold == 1])
    assert (a[fold == 2] != b[fold == 2]).any()


def test_direction_is_a_conditional_ratio():
    from scripts.discovery import reaction_memory_score as score

    p = np.tile([0.1, 0.4, 0.2, 0.3], (4, 1))
    q = np.tile([0.2, 0.15, 0.30, 0.35], (4, 1))
    x = score.compare(np.arange(4), p, q, q)
    np.testing.assert_allclose(x["direction"], np.log([1, 2, 0.5, 1]))
    np.testing.assert_allclose(x["collapsed"] + x["direction"], x["raw"])
    np.testing.assert_allclose(x["centered"] @ q[0], 0, atol=1.0e-14)


def test_reaction_posterior_margin():
    from scripts.discovery import reaction_memory_issue as issue

    p = np.array([[0.1, 0.6, 0.2, 0.1], [0.1, 0.2, 0.6, 0.1]])
    model = np.log(np.repeat(p[:, None, :], 2, axis=1))
    u = np.ones(2, np.uint8)
    score, pairs, diff = issue.contest_values.py_func(
        np.array([0, 2]),
        np.arange(2),
        np.array([[100, 200], [100, 200]], np.float32),
        u,
        u,
        u,
        np.full_like(model, 0.25),
        model,
        model,
        np.array([[0.75, 0.25, 0]]),
        np.array([[0.5, 0.5, 0]]),
    )
    assert pairs == 1 and diff == 0
    expected = np.array([0.25, -0.75, 0]) * np.log(3)
    np.testing.assert_allclose(score[2, 0], expected)
    np.testing.assert_allclose(score[5, 0], expected)
    np.testing.assert_allclose(score[7, 0], -expected)
    np.testing.assert_allclose(score[8, 0], 0, atol=1e-14)


def test_training_donor_fold_exclusion_and_replication():
    from scripts.discovery import reaction_memory_supply as supply

    owner = np.array([0, 0, 1, 2, 3])
    fold = np.array([0, 0, 0, 1, 2, 0])
    key = np.array([99, 99, 99, 99, 77, 77])
    marked = np.array([1, 2, 3, 2, 0])
    actual = supply.cross_counts(key, owner, fold, marked)
    np.testing.assert_allclose(actual[0], [0, 0, 1, 0])
    np.testing.assert_allclose(actual[3], [0, 0.5, 0.5, 1])
    np.testing.assert_allclose(actual[4], 0)
    np.testing.assert_allclose(actual[5], [1, 0, 0, 0])


def test_directional_ratios_follow_scan_polarity_and_energy():
    from scripts.discovery import reaction_memory_breadth as breadth

    h = memory.PROTON
    raw = (
        np.array([0, 2]),
        np.array([6, 19]),
        np.array([0, 4, 8]),
        np.array([30.0, 100 + h, 160 + h, 190.0, 30.0, 100 - h, 160 - h, 190.0]),
        np.array([1.0, 0.5, 0.25, 0.02, 1.0, 0.2, 0.4, 0.02]),
        np.array([260 + h, 260 - h]),
    )
    observed = breadth.ratio.py_func(np.array([0, 0]), np.array([0, 1]), np.array([[100.0, 160.0]] * 2), raw)
    np.testing.assert_allclose(observed, [[0.5, 0.25], [0.2, 0.4]])


def test_quantitative_frequencies_exclude_receiving_folds():
    from scripts.discovery import reaction_memory_intensity as intensity

    owner = np.array([0, 1, 1, 2])
    fold = np.array([0, 1, 1, 0])
    key = np.ones(4, np.int64)
    marked = np.array([3, 3, 3, 1])
    observed = np.array([1.0, 3.0, 5.0, 1.0])
    n, v = intensity.cross_moments(key, owner, fold, marked, observed, np.ones(4, bool))
    np.testing.assert_allclose(n[0], [0, 0, 0, 1])
    np.testing.assert_allclose(v[0], [0, 0, 0, 4])
    np.testing.assert_allclose(n[1], [0, 1, 0, 1])
    np.testing.assert_allclose(v[1], [0, 1, 0, 1])


def test_amplitude_density_mass_and_posterior():
    from scripts.discovery import reaction_memory_density as density

    x = np.linspace(0, density.END, 1001)
    theta = np.tile([1.0, 2.0], (len(x), 1))
    z = np.exp(density.at(density.law(theta, np.zeros_like(x)), x))
    np.testing.assert_allclose(np.trapezoid(z, x), 1, atol=1.0e-6)
    c = np.zeros((2, 11))
    c[0, [2, 3, 5]] = 2.0
    one = np.array([1, 1], np.uint8)
    v, n = density.contrast.py_func(
        np.array([0, 2]),
        np.array([0, 1]),
        np.array([[100.0, 160.0]] * 2),
        one,
        one,
        c,
        np.array([[0.75, 0.25]]),
        np.array([[0.5, 0.5]]),
    )
    assert n == 1
    np.testing.assert_allclose(v[2, 0], [0.5, -1.5])
    np.testing.assert_allclose(v[3, 0], [2.0, 0.0])
