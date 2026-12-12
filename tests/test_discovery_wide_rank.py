"""Small synthetic tests for training-support and held-roster invariants."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.discovery import choice_observations, wide_rank
from scripts.discovery import wide_rank_inputs as sources
from scripts.discovery import wide_rank_model as model


def fixture():
    owner = np.repeat(np.arange(8), 4)
    pos = np.arange(len(owner)) % 4
    origin = np.zeros((len(pos), 6))
    origin[:, :2] = np.column_stack((-np.log1p(pos), -np.log1p(2 * pos)))
    shared = (pos == 3) & (owner != 7)
    origin[shared, 4] = 1
    d = SimpleNamespace(
        retain=(pos < 2) | shared,
        writer=np.where(shared, 1.0, np.nan),
        base=-pos.astype(float),
        owner=owner,
        start=np.arange(0, len(owner), 4),
        outside=np.column_stack((np.ones(8), np.arange(8) % 2, np.arange(8) / 8)),
        x=origin,
    )
    old = np.zeros((d.retain.sum(), 16))
    old[:, :6] = origin[d.retain]
    old[:, 7] = (owner[d.retain] + pos[d.retain]) % 3
    evidence = np.zeros(((~d.retain).sum(), 7))
    evidence[:, 1] = np.arange(len(evidence)) / 10
    menu = model.assemble(d, old, evidence, np.zeros((8, 7)), np.ones(7))
    y = pos == owner % 5
    return menu, old, y


def test_sparse_tail_agrees_with_direct_including_zero_bits():
    rng = np.random.default_rng(40)
    fp = np.array([[1], [128], [255], [0]], np.uint8)
    enc = dict(
        mol_m2_weight_t=rng.normal(size=(8, 3)).astype(np.float32),
        mol_bias=np.ones(3, np.float32),
        z_spec=np.array([[0.0, 0.0, 1.0]], np.float32),
        z_rank=rng.normal(size=(1, 8)).astype(np.float32),
        tau_joint=np.array([3.0]),
        nb_coeff=np.array([0.4]),
    )
    actual = sources.direct(fp, enc, 0)
    expected = choice_observations.inverse(fp[:-1], 0, enc)[:, :4]
    np.testing.assert_allclose(actual[:-1], expected, atol=1e-6)
    np.testing.assert_allclose(actual[-1], [np.sqrt(3), 1 / np.sqrt(3), 0, 0], atol=1e-6)


def test_training_menu_preserves_interleaved_shared_keys_and_empty_fallback():
    menu, old, _ = fixture()
    np.testing.assert_array_equal(menu.x[menu.retain, :16], old)
    np.testing.assert_array_equal(menu.x[:, -1], ~menu.retain)
    assert not menu.x[~menu.retain, 13:16].any()
    assert np.isnan(menu.fallback[:-4]).all()
    np.testing.assert_array_equal(menu.fallback[-4:], [0, -1, -2, -3])
    active = np.array([1, 0, 1, 0, 1, 0, 0, 0], bool)
    sub = menu.subset(active)
    np.testing.assert_array_equal(sub.owner, np.repeat(np.arange(3), 4))
    np.testing.assert_array_equal(sub.start, [0, 4, 8])
    np.testing.assert_array_equal(sub.x, menu.x[active[menu.owner]])


def test_wide_loss_reclassifies_only_previously_censored_available_answers(monkeypatch):
    menu, _, y = fixture()
    audit = {}

    def capture(x, outside, start, labels):
        audit["rows"] = len(x)
        audit["found"] = np.logical_or.reduceat(labels, start)

    monkeypatch.setattr(model.arbitrate, "fit", capture)
    train = np.ones(8, bool)
    model.estimate(menu, y, train, "old")
    assert audit["rows"] == menu.retain.sum()
    np.testing.assert_array_equal(audit["found"], [1, 1, 0, 1, 0, 1, 1, 0])
    model.estimate(menu, y, train, "wide")
    assert audit["rows"] == len(y)
    np.testing.assert_array_equal(audit["found"], [1, 1, 1, 1, 0, 1, 1, 1])


def test_library_holdout_cannot_use_family_answers_elsewhere():
    menu, _, y = fixture()
    families = np.array([0, 1, 1, 2, 3, 4, 5, 6])
    split = np.array(["A", "A", "B", "B", "C", "C", "D", "D"])
    train, held = model.partition(families, split, "A")
    assert not train[2] and not held[2]
    a = model.crossfit(menu, y, families, split)
    y[~train[menu.owner]] = False
    b = model.crossfit(menu, y, families, split)
    assert a[3]["A"] == b[3]["A"] and a[3]["A"]["purged"] == 1
    for arm in model.ARMS:
        rows = held[menu.owner]
        np.testing.assert_array_equal(a[0][arm][rows], b[0][arm][rows])
    y[:2] = True
    with pytest.raises(ValueError, match="duplicate answer"):
        model.crossfit(menu, y, families, split)


def test_outside_loss_uses_full_census_and_avoids_overflow():
    start = np.array([0, 3])
    truth = np.array([False, False, True, False, False])
    score = np.array([900, -901, 903, -1001, -1004])
    outside = np.array([902, -1002])
    actual = model.losses(start, truth, score, outside)
    np.testing.assert_allclose(actual, [logsumexp([-3, -1804, 0, -1]), logsumexp([1, -2, 0])])


def test_head_scores_exclude_new_keys_while_all_scores_admit_them():
    menu, _, truth = fixture()
    raw = {a: np.where(truth, 4.0, 1.0) for a in model.ARMS}
    outside = {a: np.zeros(8) for a in model.ARMS}
    slopes = {a: np.ones((8, 2)) for a in model.ARMS}
    cells = dict(v13_C1C2=np.arange(8) < 5)
    rr, result, _ = wide_rank.summary(menu, truth, cells, raw, outside, slopes)
    assert rr["old_all"][2] == 1 and rr["old_head"][2] == 0
    assert rr["wide_all"][4] == rr["wide_head"][4] == 0
    assert rr["wide_all"][7] == pytest.approx(1 / 3)
    assert result["offset"]["omitted_top25"] == 2
