"""Signed spelling likelihoods, ragged gradients and paired answer accounting on fixtures."""

import json

import numpy as np
import pytest

from scripts.discovery import density_grade as g


def menu(sizes):
    n = np.array(sizes)
    owner = np.repeat(np.arange(len(n)), n)
    rng = np.random.default_rng(47)
    return g.choice_model.Menu(
        owner,
        n.cumsum() - n,
        {"direct": rng.normal(size=(len(owner), 16))},
        {"direct": np.column_stack([np.ones(len(n)), rng.normal(size=(len(n), 2))])},
        np.full(len(owner), np.nan),
    )


def tape():
    return dict(
        length=np.array([2, 4, 0, 0, 5, 5], np.int64),
        prior=np.array([-8, -8, np.nan, np.nan, -7, -6], np.float32),
        free=np.array([-4, -7, np.nan, np.nan, -5, -6], np.float32),
        native=np.array([-5, -3, np.nan, np.nan, -4, -8], np.float32),
        repaired=np.array([-5, -3, np.nan, np.nan, -8, -8], np.float32),
    )


def test_units_alignment_ownerwise_origin_and_missing_policy():
    m = menu([3, 1, 2])
    d = g.design(m, tape())
    assert d.valid.tolist() == [True, True, False, False, True, True]
    assert d.changed.tolist() == [False, False, False, False, True, False]
    assert d.menu.x["direct"] is m.x["direct"]
    for arm in g.BLOCKS:
        block = d.menu.x[arm]
        np.testing.assert_array_equal(block[:, :16], m.x["direct"])
        np.testing.assert_array_equal(block[:, 16], 0.5 * ~d.valid)
        assert np.isfinite(block).all()
        assert not block[~d.valid, 17:].any()
        assert d.menu.outside[arm] is m.outside["direct"]
        assert d.menu.fallback is m.fallback
    # P first two sum logs tie, P per token is -4 and -2. N-P is 3 and 5.
    expected = np.array([[0, -2, -2, 0], [0, 0, 0, -0.25]])
    np.testing.assert_allclose(d.menu.x["native"][:2, 17:], 0.5 * np.arcsinh(expected))
    assert d.single["native_lift"][1] == 5
    assert d.single["native_context_token"][1] == 1
    np.testing.assert_array_equal(d.menu.x["native"][:4], d.menu.x["repaired"][:4])
    assert d.menu.x["repaired"].shape == d.menu.x["native"].shape
    assert d.menu.x["repaired_split"].shape == d.menu.x["native_split"].shape
    assert d.menu.x["native_split"][0, -2] == pytest.approx(0.5 * np.arcsinh(-5))
    assert d.menu.x["native_split"][0, -1] == pytest.approx(0.5 * np.arcsinh(-1.5))


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("length", np.ones(5, np.int64)),
        ("length", np.ones(6, np.float32)),
        ("length", np.full(6, -1, np.int64)),
        ("prior", np.zeros(6, np.float32)),
        ("native", np.zeros((6, 1), np.float32)),
        ("free", tape()["free"].astype(float)),
        ("free", np.array([-2, -2, -np.inf, np.nan, -1, -2], np.float32)),
        ("repaired", np.array([-1, 0.1, np.nan, np.nan, -1, -2], np.float32)),
        ("labels", np.ones(6)),
    ],
)
def test_support_damage_rejected(field, replacement):
    with pytest.raises(ValueError):
        g.observed({**tape(), field: replacement}, 6)


def test_no_scope_dependence_across_slates_and_permutation():
    m, t = menu([3, 1, 2]), tape()
    base = g.design(m, t)
    t["native"][-1] = -1e29
    for arm, block in g.design(m, t).menu.x.items():
        np.testing.assert_array_equal(block[:4], base.menu.x[arm][:4])
    ix = [2, 0, 1, 3, 5, 4]
    m.x["direct"] = m.x["direct"][ix]
    other = g.design(m, {k: v[ix] for k, v in tape().items()})
    for arm in g.BLOCKS:
        np.testing.assert_array_equal(other.menu.x[arm], base.menu.x[arm][ix])


def test_unsupported_and_absent_do_not_earn_chance_credit():
    m = menu([3, 1, 2])
    answer = np.array([True, False, False, True, False, False])
    same = g.formula_mask(m, answer, np.array([5, 4, 5, 3, 3, 3], np.int64))
    assert same.tolist() == [True, False, True, True, False, False]
    c = g.credit(m, answer, same, tape()["native"])
    assert c.rr.tolist() == [0.5, 0, 0]
    assert c.same.tolist() == [1, 0, 0]
    assert c.paid.tolist() == [1, 0, 0]
    assert c.first.tolist() == [0, 0, 0]
    np.testing.assert_allclose(c.rr, np.nan_to_num(g.metric.grouped_rr(m.start, answer, tape()["native"])))
    answer[1] = True
    with pytest.raises(ValueError, match="multiple"):
        g.formula_mask(m, answer, np.zeros(6, np.int64))


def test_tie_at_25_and_gross_credit():
    m = menu([26, 2])
    y = np.zeros(28, bool)
    y[[25, 26]] = True
    same = np.ones(28, bool)
    score = np.r_[np.ones(24), np.zeros(4)]
    after = g.credit(m, y, same, score)
    before = g.credit(m, y, same, np.r_[np.ones(25), 0, 1, 0])
    assert after.rr[0] == pytest.approx(0.5 / 25)
    assert after.first.tolist() == [0, 0.5]
    assert after.paid.tolist() == [0.5, 1]
    gross = g.contrast(after, before, np.ones(2, bool))
    assert gross["rr"]["saved"] == pytest.approx(0.5 / 25)
    assert gross["rr"]["lost"] == pytest.approx(0.25)
    assert gross["wins"] == gross["harms"] == 1


def test_library_purge_holds_relatives_and_frozen_repair_local():
    n = 32
    m = menu([3] * n)
    m.fallback[:3] = [3, 1, 2]
    y = (np.arange(3 * n) % 3) == (m.owner % 3)
    y[m.owner % 5 == 3] = False
    labels = np.arange(n) % 2
    active = np.arange(n) < n - 2
    family = np.arange(n)
    family[1] = family[0]
    rng = np.random.default_rng(137)
    raw = {k: -rng.exponential(size=len(y)).astype(np.float32) for k in g.SOURCES}
    raw["repaired"] = raw["native"].copy()
    raw["repaired"][5] -= 8
    d = g.design(m, {"length": np.arange(3 * n, dtype=np.int64) + 1, **raw})
    _, previous = g.choice_model.crossfit(m, y, family, labels, active, arms=("direct",))
    same = np.ones(len(y), bool)
    _, scores, fits = g.fit(d, y, same, family, labels, active, previous)
    assert fits["0"]["purged"] == 1
    assert all(c.rr[0] == 1 for c in scores.values())
    assert scores["native"].rr[2:].tolist() == scores["frozen_repair"].rr[2:].tolist()
    alternate = y.copy()
    alternate[(labels[m.owner] == 0) | (family[m.owner] == 0) | ~active[m.owner]] = False
    _, _, again = g.fit(d, alternate, same, family, labels, active, previous)
    assert fits["0"]["weights"] == again["0"]["weights"]
    previous["1"]["train"] += 1
    with pytest.raises(ValueError, match="population"):
        g.check_splits(previous, fits, labels, family, active)


def test_signed_input_rejects_substitution(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "__file__", str(tmp_path / "density/judge.py"))  # the producer is its group's own script
    blob = tmp_path / "scores.npz"
    np.savez(blob, **tape())
    (tmp_path / "density").mkdir()
    code = tmp_path / "density/__init__.py"
    code.write_text("fixture")
    path = tmp_path / "receipt.json"
    receipt = dict(
        schema="casmi.discovery.density.v1",
        allow_promotion=False,
        raw_manifest=g.MANIFEST,
        slots=g.grade.SLOTS,
        checkpoint=g.CHECKPOINT,
        code=g.grade.sha(code.read_bytes()),
        scores=g.grade.sha(blob.read_bytes()),
    )
    path.write_text(json.dumps(receipt))
    digest = g.grade.sha(path.read_bytes())
    scores, _ = g.read(digest)
    np.testing.assert_array_equal(scores["free"], tape()["free"])
    np.savez(blob, **{**tape(), "native": tape()["free"]})
    with pytest.raises(ValueError, match="changed"):
        g.read(digest)
    path.write_text(json.dumps({**receipt, "allow_promotion": True}))
    with pytest.raises(ValueError, match="changed"):
        g.read(digest)
    with pytest.raises(ValueError, match="inputs"):
        g.read(g.grade.sha(path.read_bytes()))


def test_independent_lengths_lock_order_and_bos_exclusion(monkeypatch):
    lengths = np.zeros(34615, dtype=np.int64)
    lengths[:34454] = 54
    lengths[: 1883435 - lengths.sum()] += 1
    includes_bos = lengths + (lengths > 0)
    monkeypatch.setattr(g, "LENGTH_WITH_BOS", g.grade.sha(includes_bos.tobytes()))
    g.verify_token_axis(lengths)
    with pytest.raises(ValueError, match="BOS"):
        g.verify_token_axis(includes_bos)
    lengths[[0, -1]] = lengths[[-1, 0]]
    with pytest.raises(ValueError, match="support"):
        g.verify_token_axis(lengths)
