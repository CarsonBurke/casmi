"""Prediction, custody and counterfactual checks with no real questions."""

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from scripts.v35 import retrieved_reader as rr
from scripts.v35.retrieved_grade import grade

NAMES = ("log_p_iso", "is_c3", "s_ret", "log_p_ppm", "exact_mass")
WIDTH = np.array([3, 4, 0, 4, 1, 4, 3, 4, 5, 2, 1, 0, 3, 3, 2, 1])
START = np.r_[0, WIDTH.cumsum()]
LOOKUP = np.repeat(np.arange(len(WIDTH)), WIDTH)
TARGET = np.array([1, 1, -1, -1, 0, 1, 0, -1, 2, 1, 0, -1, 1, 0, -1, 0])
FOLD = np.arange(len(WIDTH)) % 2
ALLOWED = np.arange(2)[:, None] != FOLD
ALLOWED[0, 3] = False
LOCAL = np.arange(len(LOOKUP)) - START[LOOKUP]
DATA = np.column_stack(
    [-(LOCAL**2), LOCAL % 2, (TARGET[LOOKUP] == LOCAL) * 2.0, -LOCAL, np.full_like(LOCAL, 800)]
).astype(np.float32)


def train(target=TARGET, data=DATA):
    return rr.crossfit(START, target, data, NAMES, FOLD, ALLOWED)


@pytest.fixture(scope="module")
def fitted():
    return train()


def test_missed_and_empty_slates_and_constant_reader(fitted):
    arms, details = fitted
    assert set(arms) == {"uniform", "source", "retrieval", "full", "tied_within"}
    for row, allowed in zip(details, ALLOWED, strict=True):
        assert row["embargoed"] == (row["fold"] == 0)
        active = allowed & (WIDTH > 0)
        assert row["nonempty"] == active.sum()
        assert row["present"] == (active & (TARGET >= 0)).sum()
        rate = ((active & (TARGET == -1)).sum() + 0.5) / (active.sum() + 1)
        outside = arms["uniform"][1][(row["fold"] == FOLD) & (WIDTH > 0)]
        np.testing.assert_allclose(expit(outside), rate, atol=1e-7)
    for logits, event in arms.values():
        assert np.isfinite(logits).all()
        assert np.isfinite(event[WIDTH > 0]).all()
        assert np.isposinf(event[WIDTH == 0]).all()
    results = grade(START, TARGET, np.arange(len(TARGET)), arms)
    assert results["support"]["owners"] == len(WIDTH)
    assert results["support"]["missing"] == (TARGET == -1).sum()
    assert results["scores"]["full"]["rr25"] == pytest.approx((TARGET >= 0).mean())
    assert results["scores"]["full"]["joint_nll"] < results["scores"]["source"]["joint_nll"]


def test_held_labels_and_embargoed_training_rows_cannot_change_predictions(fitted):
    # Redefine the labels of all held questions plus one embargoed TRAIN row.
    y, x = TARGET.copy(), DATA.copy()
    changed = (FOLD == 0) & (WIDTH > 0)
    y[changed] = np.where(y[changed] == -1, 0, -1)
    y[3] = 0
    x[LOOKUP == 3, 0] *= 1e6
    after, details = train(y, x)
    assert details[0] == fitted[1][0]
    for arm, (scores, missing) in fitted[0].items():
        np.testing.assert_array_equal(scores[FOLD[LOOKUP] == 0], after[arm][0][FOLD[LOOKUP] == 0])
        np.testing.assert_array_equal(missing[FOLD == 0], after[arm][1][FOLD == 0])


def test_blind_prediction_after_permuting_input_columns_and_rivals(fitted):
    arms, details = fitted
    order = np.concatenate([np.arange(a, b)[::-1] for a, b in zip(START[:-1], START[1:], strict=True)])
    design = rr.features(START, DATA[order, ::-1], NAMES[::-1])
    for row in details:
        # Replay coefficients with no labels, split memberships or owner metadata.
        predicted = rr.predict(row["parameters"], design, START)
        use = row["fold"] == FOLD
        kept = use[LOOKUP]
        for name, (scores, outside) in predicted.items():
            np.testing.assert_allclose(scores[kept], arms[name][0][order[kept]], atol=1e-10)
            np.testing.assert_allclose(outside[use], arms[name][1][use], atol=1e-10)


def test_source_masses_and_exact_ties_for_extreme_logits():
    start = np.array([0, 0, 5, 6, 6, 9])
    generated = np.array([True, False, True, True, False, True, False, False, False])
    scores = np.array([1230.0, -1500, -2000, 1220, -1540, 0, 5, 5, 5])
    tied = rr.tie_within(start, generated, scores)
    for a, b in zip(start[:-1], start[1:], strict=True):
        for group in (True, False):
            ix = np.flatnonzero(generated[a:b] == group) + a
            if len(ix):
                assert np.unique(tied[ix]).size == 1
                assert logsumexp(tied[ix]) == pytest.approx(logsumexp(scores[ix]), abs=1e-10)


def test_constant_columns_and_source_only_control(fitted):
    arms, details = fitted
    for row in details:
        p = row["parameters"]
        assert p["source"]["key"][1:] == [0.0] * 3
        assert p["source"]["outside"][2:] == [0.0] * 6
        assert p["retrieval"]["key"][0] == p["retrieval"]["outside"][1] == 0
        assert p["full"]["key"][rr.KEY.index("s_ret")] > 0
    assert np.all(arms["uniform"][0] == 0)
    np.testing.assert_array_equal(arms["full"][1], arms["tied_within"][1])
    design = rr.features(np.array([0, 0, 3]), np.ones((3, 4)), rr.KEY)
    assert not design.key.any()
    assert not design.outside[:, 2:].any()


def test_duplicate_or_missing_features_and_invalid_source_rejected():
    with pytest.raises(ValueError, match="columns"):
        rr.features(START, DATA, (*NAMES[:-1], NAMES[0]))
    with pytest.raises(ValueError, match="columns"):
        rr.features(START, DATA[:, :-2], NAMES[:-2])
    for col, value in [(1, 1.5), (2, np.nan)]:
        x = DATA.copy()
        x[0, col] = value
        with pytest.raises(ValueError, match="released"):
            rr.features(START, x, NAMES)


def test_invalid_fold_or_target_must_fail_before_any_fit():
    with pytest.raises(ValueError, match="training split"):
        rr.crossfit(START, TARGET, DATA, NAMES, FOLD, np.ones_like(ALLOWED))
    for bad_row, value in [(0, 3), (2, 0), (5, -2)]:
        invalid = TARGET.copy()
        invalid[bad_row] = value
        with pytest.raises(ValueError, match="local target"):
            train(invalid)


def test_projection_status_and_matched_source_isolation():
    from scripts.v35 import retrieved_reader_run as reporting

    # Catalogue truths have two and one catalogue rivals respectively.
    # Both questions get equal weight in the matched zero-rate comparison.
    start = np.array([0, 4, 6, 7, 8, 8])
    target = np.array([0, 0, 0, -1, -1])
    values = np.ones((8, 4))
    values[:, 0] = [0, 0, 1, 0, 0, 0, 1, 1]
    values[:, 1] = [0, 0, 0, 1, 1, 1, 1, 1]
    historical = np.array([True, True, True, False, True])
    masks, source = reporting.diagnostics(start, target, values, rr.KEY, historical)
    assert source["catalogue"]["matched_zero_rates"]["s_ret"] == {"truth": 0.5, "rivals": 0.25}
    assert source["generated"]["matched_zero_rates"] == {}
    assert source["generated"]["singleton_hits"] == 1
    assert masks["mixed"].tolist() == [True, False, False, False, False]
    assert masks["catalogue_only"].tolist() == [False, True, False, False, False]
    assert np.flatnonzero(masks["literal_absent"]).tolist() == [3]
    assert np.flatnonzero(masks["projection_loss"]).tolist() == [4]


def test_reader_report_roundtrip_and_cross_component_rejection(fitted):
    import json

    from scripts.v35 import retrieved_reader_run as reporting

    had = TARGET >= 0
    had[2] = True
    bundle = dict(start=START, target=TARGET, x=DATA, names=NAMES, full_width=WIDTH + 1, full_present=had)
    components = np.arange(len(WIDTH))
    report = reporting.measure(bundle, components, FOLD, ALLOWED)
    published = json.loads(json.dumps(report, allow_nan=False))
    assert published["grade"]["prefilter"]["lost_targets"] == 1
    assert published["grade"]["slices"]["literal_absent"]["support"]["owners"] == (~had).sum()
    assert published["fits"] == fitted[1]
    components[1] = components[0]
    with pytest.raises(ValueError, match="component split"):
        reporting.measure(bundle, components, FOLD, ALLOWED)
