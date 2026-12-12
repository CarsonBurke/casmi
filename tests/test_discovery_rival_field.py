"""Exercise posterior edge arithmetic and both layers of family exclusion."""

import numpy as np
import pytest

from scripts.discovery import choice_model
from scripts.discovery import rival_field as r


def example(n=21):
    i = np.arange(n)
    owner = np.repeat(i, 5)
    slot = np.arange(len(owner)) % 5
    x = np.zeros((len(owner), 16))
    x[:, 0] = -np.log1p(slot)
    x[:, 2] = slot == 3
    x[:, 4] = slot == 1
    x[:, 6] = np.sin(owner + slot)
    fallback = np.full(len(slot), np.nan)
    fallback[-5:] = -np.arange(5.0)
    menu = choice_model.Menu(
        owner, i * 5, {"direct": x}, {"direct": np.column_stack([np.ones(n), np.zeros((n, 2))])}, fallback
    )
    formula = np.zeros((len(owner), 16), np.int16)
    formula[:, 0] = 1 + slot % 2
    tape = dict(
        length=slot + 4,
        native=-1.0 - abs(slot - owner % 4),
        prior=-slot.astype(float),
        free=-2.0 - abs(slot - owner % 3),
    )
    tape["length"][2] = 0
    for key in r.NAMES:
        tape[key][2] = np.nan
    truth = slot == owner % 4
    truth[owner == 3] = False
    return menu, formula, tape, truth


def test_true_partner_probabilities_before_compression():
    menu, f, t, _ = example(4)
    raw, valid = r.evidence(t, menu.fallback)
    field = r.Field.build(menu.owner, f, raw, valid)
    scores = 2 * np.sin(np.arange(len(raw)))
    p = field.weights(scores)
    x = field.pool(p)
    np.testing.assert_allclose(np.add.reduceat(x * p[:, None], field.start, axis=0), 0, atol=2e-15)
    assert len(field.slots) == 14
    for j, k in enumerate(field.slots):
        rivals = (f == f[k]).all(1) & (menu.owner == menu.owner[k]) & valid
        weights = np.exp(scores[rivals])
        direct = np.average(0.5 * np.arcsinh(raw[k] - raw[rivals]), weights=weights, axis=0)
        np.testing.assert_allclose(x[j], direct, atol=1e-15)
    with pytest.raises(ValueError, match="rival"):
        field.pool(2 * p)
    with pytest.raises(ValueError, match="composition"):
        r.Field.build(menu.owner, np.zeros_like(f), raw, valid)


def test_invariance_and_empty_inputs():
    menu, f, t, _ = example()
    raw, valid = r.evidence(t, menu.fallback)
    empty = r.Field.build(menu.owner, f, raw, np.zeros_like(valid))
    assert empty.pool(np.empty(0)).shape == (0, 6)
    order = np.arange(len(valid)).reshape(-1, 5)[:, ::-1].ravel()

    def calc(p):
        h = r.Field.build(menu.owner, f[p], raw[p], valid[p])
        z = np.zeros_like(raw)
        z[p[h.slots]] = h.pool(h.weights(raw[p, 0] + np.where(valid[p], 0, 17)))
        return z

    np.testing.assert_allclose(calc(order), calc(np.arange(len(valid))), atol=1e-14)
    bad = {**t, "length": t["length"] + 1}
    with pytest.raises(ValueError):
        r.evidence(bad, menu.fallback)


def test_fold_excludes_moved_labels_and_preserves_mass():
    m, f, t, y = example(30)
    owners = np.arange(len(m.start))
    family = owners.copy()
    family[5] = family[0]
    outer = owners % 3
    inner = owners % 4
    active = owners >= 0
    designs = r.fields(m, f, t)
    scores, fit = r.crossfit(m, designs, y, family, inner, outer, active)
    flipped = y.copy()
    masked = np.isin(family, family[outer == 0])[m.owner]
    flipped[masked] = False
    altered, params = r.crossfit(m, designs, flipped, family, inner, outer, active)
    assert fit["0"] == params["0"]
    assert fit["0"]["outer"]["purged"] == 1
    for a, z in scores.items():
        np.testing.assert_array_equal(z[outer[m.owner] == 0], altered[a][outer[m.owner] == 0])
        assert z[2] == scores["direct"][2]
        np.testing.assert_array_equal(z[-5:], m.fallback[-5:])
        for i in owners:
            for ident in [1, 2] if a != "unrestricted" else [0]:
                keep = (m.owner == i) & ((f[:, 0] == ident) | (ident == 0))
                np.testing.assert_allclose(
                    np.exp(z[keep]).sum(), np.exp(scores["direct"][keep]).sum(), rtol=1e-12
                )
    assert not np.array_equal(scores["field"], scores["direct"])
    np.testing.assert_allclose(
        scores["uniform"], r.crossfit(m, designs, y, family, inner, outer, active)[0]["uniform"]
    )
    active[5] = False
    with pytest.raises(ValueError, match="invalid fit"):
        r.crossfit(m, designs, y, family, inner, outer, active)


def test_labels_from_other_formulas_cannot_create_a_preference():
    m, f, t, y = example(15)
    field, _ = r.fields(m, f, t)[0]
    train = np.arange(15) < 7
    # Every training label is outside the roster.
    y[train[m.owner]] = False
    base = np.cos(m.owner)
    pos, updates, _ = field.train_and_apply(base, y, train, ~train, ["field"])
    np.testing.assert_array_equal(updates["field"], base[pos])


def test_two_values_make_partner_weights_unidentifiable_after_normalization():
    owner = np.zeros(3, dtype=int)
    x = np.repeat([[2.0], [7.0], [7.0]], 6, axis=1)
    field = r.Field.build(owner, None, x, np.ones(3, bool))
    directed = field.pool(field.weights(np.array([5.0, 0.0, 1.0])))
    np.testing.assert_allclose(directed - directed[0], field.uniform - field.uniform[0], atol=1e-14)
    x[2] = 9
    field = r.Field.build(owner, None, x, np.ones(3, bool))
    directed = field.pool(field.weights(np.array([5.0, 0.0, 1.0])))
    assert not np.allclose(directed - directed[0], field.uniform - field.uniform[0])


def test_control_read_and_intervals():
    from scripts.discovery import rival_field_grade as g
    from scripts.discovery import uniform_grade

    m, f, t, y = example(80)
    x, _ = uniform_grade.transform(t, m.owner, m.start)
    m.x["canonical/native"] = np.column_stack((m.x["direct"], x["native"]))
    m.outside["canonical/native"] = m.outside["direct"]
    ix = np.arange(len(m.start))
    keys = np.tile([a * 14 for a in "ABCDE"], len(ix))
    active = ix >= 0
    family = ix.copy()
    axes = dict(libraries=ix % 2, panel=ix % 5)
    cells = dict(v13_C1C2=ix < 40, c3=ix >= 40)
    old = dict(fits={}, scores={})
    prior = dict(fits={}, paired=dict(scores={k: {} for k in (*cells, "exact")}))
    for split, axis in axes.items():
        scores, weights = choice_model.crossfit(
            m, y, family, axis, active, arms=("direct", "canonical/native")
        )
        old["fits"][split] = weights
        prior["fits"][split] = weights
        for k, values in scores.items():
            for label, use in cells.items():
                prior["paired"]["scores"][label][f"{split}/{k}"] = float(values[use].mean())
            prior["paired"]["scores"]["exact"][f"{split}/{k}"] = float(
                0.85 * values[:40].mean() + 0.15 * values[40:].mean()
            )
    report = g.judge(
        m, r.fields(m, f, t), keys, y, np.ones_like(y), family, axes, active, cells, old, prior, None, {}
    )
    assert report["paired"]["contrasts"][g.PRIMARY]["exact"]["ci95"]
    assert len(report["paired"]["contrasts"]) == 20


def test_inner_offset_blind_to_training_sibling_across_folds(monkeypatch):
    m, f, t, y = example(32)
    owners = np.arange(len(m.start))
    family = owners.copy()
    family[5] = family[1]
    outer = owners % 3
    inner = owners % 7
    observed = []
    original = r.Field.train_and_apply

    def spy(self, base, truth, train, held, arms):
        if held[0] and "field" in arms:
            assert train[1] and train[5]
            observed.append(base[np.isin(m.owner, [1, 5])].copy())
        return original(self, base, truth, train, held, arms)

    monkeypatch.setattr(r.Field, "train_and_apply", spy)
    changed = y.copy()
    changed[np.isin(m.owner, [1, 5])] = False
    for truth in (y, changed):
        r.crossfit(m, r.fields(m, f, t), truth, family, inner, outer, owners >= 0)
    assert len(observed) == 2
    np.testing.assert_array_equal(*observed)
