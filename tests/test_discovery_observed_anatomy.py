"""Exact count controls used for the exposed source audit."""

from itertools import combinations, permutations

import numpy as np
import pytest

from scripts.discovery.observed_anatomy import sample_rr


@pytest.mark.parametrize("k", [0, 1, 3, 5, 9])
def test_exact_random_panel_rr(k):
    rivals = [0, 1, 1, 2, 2, 2]
    truth = 1
    rewards = []
    for subset in combinations(rivals, min(k, len(rivals))):
        tied = [x for x in subset if x == truth]
        above = sum(x > truth for x in subset)
        group = range(len(tied) + 1)
        rewards.append(np.mean([1 / (above + order.index(0) + 1) for order in permutations(group)]))
    actual = sample_rr(np.array([7, 1]), np.array([3, 0]), np.array([2, 0]), k)
    np.testing.assert_allclose(actual, [np.mean(rewards), 1.0])


def test_paid_cutoff_in_uniform_control():
    v = sample_rr(np.array([90, 70]), np.array([89, 24]), np.array([0, 1]), 200)
    np.testing.assert_allclose(v, [0, 1 / 50])


def test_neighborhood_matches_literal():
    from scripts.discovery import observed_anatomy_fit as study

    x = np.array([[1, 3], [17, 127], [63, 2]], np.uint64)
    y = np.array([[4, 2], [1, 3], [1, 3]], np.uint64)
    idx, top = study.closest_morgan.py_func(x, y)
    literal = np.array([study.row_similarity(np.broadcast_to(row, y.shape), y) for row in x])
    np.testing.assert_array_equal(idx, literal.argmax(1))
    np.testing.assert_allclose(top, literal.max(1))
    counts = study.compare(x, np.arange(3), np.array([1, 2, 3]), 0)[0]
    assert counts["near128_rr"] == pytest.approx(1 / 3)
    assert counts["near128_errors"] == 2


def test_sparse_spectral_inverted_index():
    from scripts.discovery import observed_anatomy_fit as study

    ptr = np.array([0, 2, 4, 5])
    a = study.fine(ptr, np.array([1, 3, 1, 2, 0]), np.array([1.0, 1.0, 2.0, 2.0, 3.0]))
    b = study.fine(ptr, np.array([2, 1, 1, 3, 0]), np.array([2.0, 2.0, 1.0, 1.0, 1.0])).T.tocsr()
    idx, top = study.closest_signal.py_func(a.indptr, a.indices, a.data, b.indptr, b.indices, b.data, 3)
    np.testing.assert_array_equal(idx, [1, 0, 2])
    np.testing.assert_allclose(top, 1.0)


def test_inference_masks_and_original_normalization(monkeypatch):
    from types import SimpleNamespace

    from scripts.discovery import observed_anatomy_scan as scan

    freq = np.zeros(65536, np.int64)
    freq[[1, 2, 65290]] = [10, 1, 20]
    ptr = np.array([0, 2, 2, 4])
    idx = np.array([1, 2, 53252, 65290])
    val = np.array([0.8, 0.6, 0.6, 0.8], np.float32)
    search = SimpleNamespace(sparse=(ptr, idx, val))

    def singles(q, o):
        return np.array([0, 1, 2]), idx[:2], np.array([1.0, 1.0]), np.array([0, 1]), np.array([True, False])

    monkeypatch.setattr(scan, "single_scans", singles)
    x = scan.sparse(search, np.array([0, 2]), freq)
    np.testing.assert_array_equal(x["values"][:4], val)
    for j, kind in enumerate(scan.KINDS):
        for k in range(2):
            pos = 2 * j + k
            a, b = x["indptr"][pos : pos + 2]
            value = x["values"][a:b]
            assert np.isclose(np.linalg.norm(value), int(x["live"][pos]))
            if kind == "supported":
                assert freq[x["indices"][a]] >= 10 and b == a + 1
    assert x["p40"].sum() == 1
    assert not x["live"][2 * scan.KINDS.index("fine") + 1]


def test_graph_composition_recovers_elements_and_aromatic_count():
    from scripts.discovery import observed_anatomy_assay as assay

    atom = np.zeros((5, 9), dtype=np.int8)
    atom[:, 0] = [assay.BR, assay.OXYGEN, assay.S, assay.N, assay.F]
    atom[3, 4] = 1
    atom[2:4, 5] = 2
    out = assay.descriptors.py_func(np.array([1, 0]), np.array([0, 2, 5]), atom)
    np.testing.assert_array_equal(out, [[3, 1, 2, 1, 0, 1, 1], [2, 0, 0, 0, 1, 0, 1]])


def test_exact_filter_volume_matches_uniform_subsample():
    from scripts.discovery import observed_anatomy_report as report

    width = np.array([3, 70, 30, 65])
    higher = np.array([0, 26, 17, 9])
    tied = np.array([1, 2, 3, 0])
    keep = np.array([1, 70, 21, 22])
    control = report.matched_rr(width, higher, tied, keep)
    reference = [sample_rr(width, higher, tied, n - 1)[i] for i, n in enumerate(keep)]
    np.testing.assert_allclose(control, reference)


def test_exclusive_comparison_and_uniform_rival_selection():
    from scripts.discovery import observed_anatomy_head as head

    for width in (1, 2, 5, 9, 22):
        for truth in range(width):
            rivals = head.sample(width, truth)
            assert len(rivals) == len(set(rivals)) == min(width - 1, 8)
            assert truth not in rivals
            assert np.all((rivals >= 0) & (rivals < width))
    target = np.zeros((2, 9216), bool)
    target[:, [0, 100, 8500]] = True
    candidate = target.copy()
    candidate[1, 0] = False
    candidate[1, [1000, 1001]] = True
    logits = np.ones_like(target, dtype=float)
    logits[:, 0] = 1.5
    prior = np.full(9216, -0.3)
    values = head.margins(target, candidate, logits, prior)
    assert values["normalized"][0] == 0 and not values["both"][0]
    assert values["raw"][1] == -0.5 and values["balanced"][1] == 0.5 and values["prior"][1] == 0


def test_direction_and_cost_partition_agree_with_bernoulli():
    from scipy.special import expit

    from scripts.discovery import observed_anatomy_direction as diag

    x = np.array([[3.0, 1.5, 6.0], [-2.0, 0.1, 8.0], [1.0, 4.0, 9.0]])
    y = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]], bool)
    b = np.array([0.0, -1.0, -3.0])
    z = diag.contributions(x, y, b)
    p = expit(b)
    for k, t in (("quarter", 0.25), ("half", 0.5), ("full", 1.0)):
        q = expit(b + x * t)
        literal = np.log(np.where(y, q / p, (1.0 - q) / (1.0 - p))).sum(1)
        np.testing.assert_allclose(z[k], literal)
    kl = (p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))).sum(1)
    np.testing.assert_allclose(z["cost"], kl)
    assert z["d"][1] < 0 and z["quarter"][1] < 0
    controls = [x[i] @ (y[j] - p) for i, j in permutations(range(3), 2)]
    assert diag.unrelated(x, y, b, z["d"]) == pytest.approx(np.mean(controls))


def test_conditional_frequency_and_clamped_coordinates():
    from scripts.discovery import observed_anatomy_formula as diag

    x = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 2.0, 0.0, 5.0]])
    y = np.array([[0, 1, 0, 1], [1, 0, 0, 1]], bool)
    p = np.array([[0.25, 0.75, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0]])
    b = np.zeros(4)
    z = diag.evaluate(x, y, p, b)
    np.testing.assert_allclose(z["d"], [0.25, -1.5])
    np.testing.assert_array_equal(z["variable_bits"], [2, 2])
    expected = 0.5 * (x[0] @ (y[1] - p[1]) + x[1] @ (y[0] - p[0]))
    assert diag.mismatched(x, y, p, z["d"]) == pytest.approx(expected)
    np.testing.assert_allclose(z["gain_prior"], np.log([0.75 * 0.75 * 16, 0.5 * 0.5 * 16]))
    constant = diag.evaluate(x, y, y.astype(float), b)
    for k in ("d", "full", "half", "quarter", "cost"):
        np.testing.assert_array_equal(constant[k], 0.0)


def test_inventory_edges_cover_different_masks_and_target_order():
    from types import SimpleNamespace

    from scripts.discovery import observed_anatomy_formula as diag

    tile = diag.TILE
    x = SimpleNamespace(
        logical=np.array([0, tile - 1, tile, 2 * tile + 3], np.int32),
        group=np.array([2, 0, 1, 0]),
        off=np.array([0, 2, 3, 4]),
        target=np.array([0, 1, 0, 0]),
        width=np.array([1, 2, 1, 2]),
    )
    inventory = diag.Inventory(x)
    np.testing.assert_array_equal(inventory.cuts[:4], [0, 2, 3, 4])
    np.testing.assert_array_equal(inventory.target_cuts[:4], [0, 2, 3, 4])
    np.testing.assert_array_equal(inventory.blocks, [0, 1, 2])
    np.testing.assert_array_equal(inventory.target[inventory.ordered], x.logical)
