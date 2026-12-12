"""Independent adversarial controls for the 37818/37820 traversal audit."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import canonical, canonical_grade, choice_model, density
from scripts.discovery import traversal_audit as audit
from scripts.v34.slate_inputs import formula_groups


def inventory(hydrogen):
    f = np.zeros((len(hydrogen), 16), np.int16)
    f[:, :2] = np.column_stack((np.repeat(2, len(hydrogen)), hydrogen))
    return f


def test_missing_formula_can_make_answer_a_spurious_perfect_singleton():
    start = np.array([0, 3])
    truth = np.array([True, False, False, True, False, False])
    scores = np.array([-7, -1, -2, -2, -2, -8.0])
    old = formula_groups(["", "C2H6", "C2H4", "C2H6", "", "C2H6"])
    counts, rr = audit.census(start, truth, old, inventory([6, 6, 4, 6, 6, 6]), scores)
    np.testing.assert_array_equal(counts, [[1, 0, 1, 0], [2, 0, 1, 0]])
    # First case adds a strictly higher rival. Second adds an exact tie.
    np.testing.assert_allclose(rr, [[1, 0.5], [1, 0.75]])
    menu = SimpleNamespace(start=start, owner=np.repeat([0, 1], 3))
    judge = canonical_grade.density
    legacy = judge.credit(menu, truth, judge.formula_mask(menu, truth, old), scores)
    np.testing.assert_array_equal(legacy.same, rr[:, 0])
    # All-rival ranks are independent of the diagnostic.
    np.testing.assert_array_equal(
        legacy.rr, judge.credit(menu, truth, np.zeros(len(scores), bool), scores).rr
    )


def test_same_formula_does_not_merge_distinct_hydrogen_counts_or_owners():
    start = np.array([0, 2, 4])
    truth = np.array([True, False, True, False, False, False])
    old = np.zeros(6, int)
    f = inventory([4, 6, 4, 4, 4, 6])
    scores = np.array([-2, -1, np.nan, -1, -1, -2])
    counts, rr = audit.census(start, truth, old, f, scores)
    np.testing.assert_allclose(rr, [[0.5, 1], [0, 0], [0, 0]])
    np.testing.assert_array_equal(counts, [[0, 1, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0]])
    f[4] = 0
    with pytest.raises(ValueError, match="ambiguous"):
        audit.census(start, truth, old, f, scores)


def test_count_vectors_distinguish_opaque_owner_and_h_and_survive_bucketing():
    labels = np.array([3, 3, 1, 3, 1, 1])
    n = np.array([4, 4, 4, 4, 0, 4])
    tokens = np.tile([1, 4, 3, 2], (6, 1))
    tokens[4] = 0
    f = inventory([4, 6, 4, 4, 0, 6])
    f[4] = 0
    data = SimpleNamespace(owner=labels, length=n, tokens=tokens, formula=f)
    arrays = density._groups(data)
    alternate = SimpleNamespace(tokens=tokens[:, [0, 2, 1, 3]], length=n)
    _, groups, _, _, _ = canonical._plan(arrays, alternate, data, group_batch=2, batch=2)
    seen = []
    for ids, blocks in groups:
        for dest, local, _ in blocks:
            direct = dest // 3
            np.testing.assert_array_equal(labels[direct], arrays["owner"][ids[local]])
            np.testing.assert_array_equal(f[direct], arrays["formula"][ids[local]])
            seen.extend(dest.tolist())
    assert sorted(seen) == [3 * i + j for i in [0, 1, 2, 3, 5] for j in [0, 1]]


def test_judge_metadata_alone_cannot_prove_raw_token_equality():
    # Both first rows carry a different O and U. A stale change partition
    # passing every downstream duplicate and length check still changes
    # which key is counted as an unchanged answer. The token check catches it.
    original = np.array([[1, 3, 4, 2], [1, 4, 3, 2], [0, 0, 0, 0]])
    second = original[[1, 0, 2]]
    target = original.copy()
    target[1] = second[1]
    inputs = [(tokens, np.array([4, 4, 0])) for tokens in (original, second, target)]

    def tape(values):
        return {
            "length": np.array([3, 3, 0]),
            **{k: np.array([*values, np.nan], np.float32) for k in ("prior", "native", "free")},
        }

    o, u = tape([-4, -3]), tape([-5, -6])
    changed = np.array([[False, True], [True, False], [False, False]])
    triple = (o, u, tape([-4, -6]))
    earlier = np.array([True, True, False])
    assert audit.verify_drawings(inputs, triple, changed).sum() == 2
    stale = (o, u, tape([-5, -3]))
    swap = changed[[1, 0, 2]]
    assert canonical_grade.validate(o, (o, u), earlier, stale, swap)["canonical_changed_original"] == 1
    with pytest.raises(ValueError, match="traversal equality"):
        audit.verify_drawings(inputs, stale, swap)
    stale[2]["length"][1] += 1
    with pytest.raises(ValueError, match="token support"):
        audit.verify_drawings(inputs, stale, swap)


def test_lift_joint_query_features_cannot_recover_native_transform_linearly():
    # Set the best row and vary P and N-P separately. On an additive linear
    # design the lower-right entry must be bottom-left+top-right−top-left.
    owner = np.zeros(4, int)
    start = np.array([0])
    tape = dict(
        length=np.full(4, 3),
        prior=np.array([-1, -6, -1, -6.0]),
        native=np.array([-2, -7, -7, -12.0]),
        free=np.full(4, -4.0),
    )
    blocks, _ = canonical_grade.paired.transform(tape, owner, start)
    contrast = np.array([1, -1, -1, 1])
    np.testing.assert_allclose(contrast @ blocks["joint"], 0, atol=1e-14)
    assert np.all(contrast @ blocks["native"] > 0.2)


def test_outer_crossfit_ignores_the_other_library_relative_and_dormant_labels():
    owner = np.repeat(np.arange(6), 2)
    start = np.arange(0, len(owner), 2)
    x = np.linspace(-1, 1, 16 * len(owner)).reshape(-1, 16)
    menu = choice_model.Menu(
        owner, start, {"direct": x}, {"direct": np.ones((6, 3))}, np.full(len(owner), np.nan)
    )

    def triple(delta):
        p = np.linspace(-2, -5, len(owner))
        p[owner == 1] += delta
        tape = dict(length=np.full(len(owner), 3), prior=p, native=2 * p, free=3 * p)
        return canonical_grade.build(menu, (tape, tape, tape))[0]

    a, b = triple(0), triple(-100)
    for arm in a.x:
        np.testing.assert_array_equal(a.x[arm][owner != 1], b.x[arm][owner != 1])
    family = np.array([0, 0, 1, 2, 3, 4])
    library = np.array([0, 1, 0, 1, 1, 1])
    keep = np.array([True, True, True, True, True, False])
    truth = np.arange(len(owner)) % 2 == 0
    altered = truth ^ np.isin(owner, [0, 1, 2, 5])
    arm = "canonical/joint"

    def train(design, labels):
        return choice_model.crossfit(design, labels, family, library, keep, arms=[arm])[1]

    first = train(a, truth)
    second = train(b, altered)
    assert first["0"] == second["0"]
    assert first["0"]["purged"] == 1
    assert first["1"] != second["1"]
