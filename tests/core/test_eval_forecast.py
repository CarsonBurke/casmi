"""Synthetic checks of public score conditioning and whole-lineage isolation."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.eval import cumulative, screen, transfer
from casmi.eval import forecast as fc
from casmi.eval import forecast_odds as odds
from casmi.eval import forecast_pair as pair
from casmi.eval.transfer import History


def design():
    rng = np.random.default_rng(4)
    names = ("inverse", "reranker", "w1", "writer", "modern")
    family = np.repeat(names, 3)
    n = len(family)
    rr = rng.random((32, n))
    member = np.arange(len(rr)) < 22
    c2 = member & (np.arange(len(rr)) >= 3)
    x = rng.normal(size=(len(rr), 4))
    mix, sampling, projection, _ = fc.covariance_components(rr, member, c2, x)
    d = fc.Design(
        family,
        mix,
        rr[:6].mean(0),
        rr[c2].mean(0),
        sampling,
        projection,
        np.where(family == "modern", 0.1, 0),
        10,
    )
    y = np.round(rng.uniform(0.3, 0.6, n), 3)
    return d, y


def test_sampling_and_projection_are_weighted_centered_and_duplicate_safe():
    x = np.array([[1.0], [0.0], [1.0], [2.0], [1.0]])
    rr = np.array([[0.6, 0.5], [0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.4, 0.3]])
    member = np.array([1, 1, 1, 1, 0], bool)
    c2 = np.array([0, 1, 1, 1, 0], bool)
    mix, sampling, projection, rank = fc.covariance_components(rr, member, c2, x)
    np.testing.assert_allclose(mix, 0.85 * rr[:4].mean(0) + 0.15 * rr[-1])
    np.testing.assert_allclose(sampling, 0.85 * np.cov(rr[:4].T, ddof=0) / 133)
    np.testing.assert_allclose(projection, (0.66 * 0.85 * 0.75) ** 2 * np.cov(rr[c2].T, ddof=0))
    assert rank == 1
    u, v, w, r = fc.covariance_components(rr, member, c2, np.c_[x, x * 2 + 3, np.ones(len(x))])
    assert r == rank
    for a, b in ((mix, u), (sampling, v), (projection, w)):
        np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError, match="mechanism"):
        fc.covariance_components(rr, member, c2, np.ones_like(x))


def test_owner_row_order_does_not_change_covariance():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(80, 7))
    rr = rng.uniform(size=(80, 11))
    mask = np.arange(80) % 4 != 0
    c2 = mask & (np.arange(80) % 5 != 0)
    order = rng.permutation(80)
    original = fc.covariance_components(rr, mask, c2, x)
    permuted = fc.covariance_components(rr[order], mask[order], c2[order], x[order])
    for a, b in zip(original, permuted, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_kriging_agrees_with_gls_and_includes_intercept_uncertainty():
    m = np.array([1.0, 4.0, 2.0, 6.0])
    cov = np.diag([1.0, 2.0, 3.0, 4.0])
    train = np.array([True, True, False, False])
    y = np.array([2.0, 6.0, np.nan, np.nan])
    fit = fc.condition(train, m, cov)
    np.testing.assert_allclose(fit.predict(y), [2, 6, 2 + 4 / 3, 6 + 4 / 3])
    np.testing.assert_allclose(fit.predict(y + 5), fit.predict(y) + 5)
    np.testing.assert_allclose(fit.covariance[2:, 2:], cov[2:, 2:] + 2 / 3)
    assert fc.paired_sd(fit.covariance, 2, 3) == pytest.approx(np.sqrt(7))


def test_kriging_with_correlated_owners_reduces_comparison_variance():
    cov = np.eye(4)
    cov[2, 3] = cov[3, 2] = 0.8
    fit = fc.condition(np.array([True, True, False, False]), np.zeros(4), cov)
    assert fc.paired_sd(fit.covariance, 2, 3) ** 2 == pytest.approx(0.4)
    assert np.linalg.eigvalsh(fit.covariance).min() > -1e-10


def test_one_target_cannot_influence_other_target_prediction():
    d, y = design()
    train = ~np.isin(d.family, ["modern", "writer"])
    before = d.models(train)
    new = d.mix.copy()
    new[-1] += 0.25
    after = replace(d, mix=new).models(train)
    for name in fc.MENU:
        np.testing.assert_allclose(before[name].predict(y)[:-1], after[name].predict(y)[:-1])


def test_intervention_requires_its_anchor():
    d, y = design()
    train = d.family != "writer"
    a = d.models(train)
    np.testing.assert_allclose(a["primary"].predict(y), a["knockout"].predict(y))
    b = d.models(d.family != "modern")
    np.testing.assert_allclose(b["primary"].predict(y) - b["knockout"].predict(y), d.adjustment, atol=1e-10)


@pytest.mark.parametrize("target", ["inverse", "writer", "modern"])
def test_each_held_label_is_absent_from_all_fits_and_all_nested_choices(target):
    d, y = design()
    use = d.family == target
    i, j = np.triu_indices(len(y), 1)
    pairs = use[i] | use[j]
    before = fc.crossfit(d, y)
    after = fc.crossfit(d, np.where(use, 1 - y, y))
    for name in before.levels:
        np.testing.assert_allclose(before.levels[name][use], after.levels[name][use])
    for name in before.differences:
        np.testing.assert_allclose(before.differences[name][pairs], after.differences[name][pairs])
    for block, selection in before.selections.items():
        if target in block.split("/"):
            assert selection == after.selections[block]


def test_cross_family_contrasts_do_not_difference_separate_holdouts():
    d, y = design()
    result = fc.crossfit(d, y)
    i, j = np.triu_indices(len(y), 1)
    pair = np.flatnonzero((i == 1) & (j == 7))[0]
    target = np.isin(d.family, d.family[[1, 7]])
    same_fit = d.models(~target)["primary"].predict(y)
    actual = result.differences["primary"][pair]
    assert actual == pytest.approx(same_fit[1] - same_fit[7])
    assert actual != pytest.approx(result.levels["primary"][1] - result.levels["primary"][7])


def test_complete_ledger_reduces_to_consistent_pair_readouts():
    d, y = design()
    h = History(tuple(map(str, range(len(y)))), d.family, y, d.mix[:, None])
    result = fc.evaluate(h, d)
    assert result["paired"]["all"]["n"] == 105
    assert result["paired"]["within"]["n"] == 15
    for metric in ("primary", "legacy", "exact", "c2"):
        expected = result["paired"]["within"]["full"][metric]["regret"]
        assert result["permutations"][metric]["actual"] == pytest.approx(expected)
    assert result["selection"]["nested_minus_posthoc"] == pytest.approx(
        result["selection"]["outer_loss"]["nested"]
        - min(result["selection"]["outer_loss"][m] for m in fc.MENU)
    )
    assert len(result["versus_v13"]) == len(y) - 1
    for other in (2, 14):
        value = result["versus_v13"][str(other)]
        assert value["public"] == pytest.approx(y[other] - y[d.reference])
    calls = {s["called"] for s in result["paired"]["within"]["selective"].values()}
    assert len(calls) == 1


def _stress_fixture():
    d, y = design()
    rng = np.random.default_rng(4)
    rr = rng.random((32, len(y)))
    cleared = np.where(d.family == "modern", rng.uniform(0.3, 0.6, len(y)), np.nan)
    return odds.Panel(d, odds.discordance(rr), cleared, 0.4, 0.55, 0.75), y


def test_known_competition_shift():
    p = np.array([0.1, 0.2, 0.6, 0.9])
    y = p / (p + 3 * (1 - p))
    train = np.array([True, False, True, True])
    pred = odds.shift(p, np.where(train, y, np.nan)[:, None], train)
    np.testing.assert_allclose(pred[:, 0], y)
    with pytest.raises(ValueError, match="interior"):
        odds.shift(np.array([0.0, 0.2, 0.6, 0.9]), y[:, None], train)


def test_conditional_wins():
    rr = np.array([[1, 0], [0, 1], [1, 0], [0.5, 0.5]], float)
    actual = odds.discordance(rr)
    np.testing.assert_allclose(actual, -actual.T)
    assert actual[0, 1] == pytest.approx(np.log(2.75 / 1.75))


def test_anchor_absent_on_writer_holdout():
    p, y = _stress_fixture()
    held = np.isin(p.base.family, ["writer", "modern"])
    y[held] = np.nan
    levels, local = p.apply(y[:, None], ~held)
    for key in ("shift", "q0", "q1"):
        np.testing.assert_allclose(levels[key], levels["c2_shift"])
    modern = p.base.family == "modern"
    np.testing.assert_allclose(local["q1"][modern, 0], 0.25 * p.cleared[modern])
    with pytest.raises(ValueError, match="interventions"):
        replace(p, cleared=np.zeros(len(y)))


def test_intervention_measures_only_supported_levels_and_contrasts():
    p, y = _stress_fixture()
    use = p.base.family == "modern"
    levels, local = p.apply(y[:, None], ~use)
    a = p.base.reference
    expected = y[a] + p.price * (p.cleared[use] - p.reference_physics)
    np.testing.assert_allclose(levels["q1"][use, 0], expected)
    np.testing.assert_allclose(levels["shift"][~use], levels["c2_shift"][~use])
    np.testing.assert_allclose(levels["shift"], (1 - p.q) * levels["q0"] + p.q * levels["q1"])
    np.testing.assert_allclose(local["shift"], (1 - p.q) * local["q0"] + p.q * local["q1"])
    np.testing.assert_allclose(local["shift"][~use, 0], 0.25 * p.base.c2[~use])


def test_changing_held_anchor_or_modern_labels_cannot_move_any_related_prediction():
    p, y = _stress_fixture()
    i, j = np.triu_indices(len(y), 1)
    levels, pairs, choices = odds.crossfit(p, y)
    for g in ("writer", "modern"):
        hold = p.base.family == g
        affected = hold[i] | hold[j]
        changed, compare, chosen = odds.crossfit(p, np.where(hold, 0.9 * y, y))
        for k in levels:
            np.testing.assert_array_equal(levels[k][hold], changed[k][hold])
            np.testing.assert_array_equal(pairs[k][affected], compare[k][affected])
        for name, losses in choices["inner"].items():
            if g in name.split("/"):
                assert losses == chosen["inner"][name]


def test_odds_permutations_preserve_original_and_all_pairs():
    p, y = _stress_fixture()
    h = History(tuple(map(str, range(len(y)))), p.base.family, y, p.base.mix[:, None])
    out = odds.report(h, p)
    assert len(out["predictions"]["paired_i_minus_j"]) == 105
    assert sum(out["predictions"]["anchor_active"]) == 27
    assert sum(out["predictions"]["paired_knockout"]) == 3
    assert len(out["versus_v13"]) == 14
    for k in odds.MENU:
        assert out["randomization"]["observed_regret"][k] == pytest.approx(
            out["paired"]["within"][k]["regret"]
        )
    assert (
        out["randomization"]["fraction_any_rule_beats_primary"]
        >= out["randomization"]["fraction_no_worse"]["shift"]
    )


def test_c2_bootstrap_pairs_true_families_with_frozen_draws():
    design = cumulative.Design.build(
        list("abcdef"),
        np.array([0, 0, 1, 1, 2, 2]),
        np.array([1, 1, 1, 1, 1, 0], bool),
        draws=513,
    )
    # Brothers in a family cancel, so independent-owner resampling would fail.
    full = np.array([-1, 1, 0.5, -0.5, 0.0, 1.0])
    cleared = -full
    draws = np.random.default_rng(cumulative.SEED).integers(3, size=(design.draws, 3))
    frozen = replace(design, draw_sha=hashlib.sha256(draws.tobytes()).hexdigest())
    result = pair._c2_deltas(frozen, design.member, full, cleared, 0.2)
    assert result["paired_family_sensitivity95"] == [0.0, 0.0]
    assert result["n_c2_families"] == 3
    with pytest.raises(ValueError, match="resampling"):
        pair._c2_deltas(replace(design, draw_sha="wrong"), design.member, full, cleared, 0.2)


@pytest.fixture
def sample_pair(tmp_path, monkeypatch):
    ids = list("abcdef")
    c2 = np.array([1, 0, 1, 0, 1, 0], bool)
    member = c2.copy()
    masks = {"v13_C1C2": member, "v13_C2": c2}
    selected = pl.DataFrame({"uid": ids})
    design = cumulative.Design.build(ids, [1, 1, 2, 2, 3, 3], member, draws=128)
    contrasts = {"ll_total": c2 * 0.8, "cleared_ll_total": c2 * (-0.2)}
    rr = {
        "trial": c2 * 0.8,
        "control": np.zeros(len(ids)),
        "control_clear": c2 * 0.2,
        "trial_clear": np.zeros(len(ids)),
    }
    rows, _ = design.measure(contrasts)
    receipt = dict(
        comparison=cumulative.digest(cumulative.encode(["panel", "A", "B"])),
        allow_promotion=False,
        scores=cumulative.intervals(rows, 3.0),
    )
    exposure = dict(
        owners=len(ids),
        decision_exposed=len(ids),
        slot_positives=4,
        slot_nulls=2,
        unexposed_owners_after_family_exclusion=0,
        selection_eligible=False,
        decision_sha256="fixture",
    )
    binding = {
        "control": {"receipt": "A"},
        "trial": {"receipt": "B", "cumulative": receipt, "v13_exposure": exposure},
    }
    seen = []

    def read(data, control, trial):
        seen.append((data, control, trial))
        return selected, masks, rr, binding

    monkeypatch.setattr(screen, "read_pair", read)
    monkeypatch.setattr(cumulative, "load_design", lambda path: (design, None, None))
    monkeypatch.setattr(
        pair.deltas, "exact_roster", lambda panel, masks: (panel, masks, np.ones(len(ids), bool))
    )
    monkeypatch.setattr(fc, "mechanisms", lambda root, x: np.full((len(ids), 2), 1 - 0.6415155909408072))
    source = tmp_path / transfer.TABLE
    source.parent.mkdir(parents=True)
    source.write_text(
        json.dumps({"system_metrics": {"v13_shipped": {"v13_C2": 0.5}, "v13_pure_phys_db": {"v13_C2": 0.25}}})
    )
    monkeypatch.setattr(transfer, "TABLE_HASH", hashlib.sha256(source.read_bytes()).hexdigest())
    return tmp_path, binding, seen


def test_pair_uses_registered_scores_and_never_prices_the_change_from_public_labels(sample_pair, monkeypatch):
    data, binding, seen = sample_pair
    out = pair.compare(data, "control", "trial")
    assert seen == [(data, "control", "trial")]
    assert out["bindings"] == binding and out["allow_promotion"] is False
    change = out["development_c2"]
    assert change["full"] == pytest.approx(0.8)
    assert change["cleared"] == pytest.approx(-0.2)
    assert change["q_at_tie"] == pytest.approx(0.8)
    assert change["quarter_movement"] == pytest.approx(0.25 * (0.8 - change["q"]))
    assert not change["direction_survives_both_endpoints"]
    old = out["historical_anchor_only"]
    assert old["strict_independent_comparison"] is False
    assert old["v13_exposure"] == binding["trial"]["v13_exposure"]
    assert "all 6 replay owners" in old["scope"] and "2 supervised nulls" in old["scope"]
    monkeypatch.setitem(transfer.FAMILIES["writer"], "v13_shipped", old["v13_public"] + 0.1)
    changed = pair.compare(data, "control", "trial")
    assert change == changed["development_c2"]
    assert changed["historical_anchor_only"]["trial"] == pytest.approx(old["trial"] + 0.1)


def test_pair_requires_the_production_comparator_exposure_binding(sample_pair):
    data, binding, _ = sample_pair
    binding["trial"]["v13_exposure"]["selection_eligible"] = True
    with pytest.raises(ValueError, match="v13 exposure"):
        pair.compare(data, "control", "trial")
    del binding["trial"]["v13_exposure"]
    with pytest.raises(ValueError, match="v13 exposure"):
        pair.compare(data, "control", "trial")


@pytest.mark.parametrize("field", ["comparison", "ll_total", "cleared_ll_total", "probe"])
def test_pair_rejects_stale_or_unregistered_grades(sample_pair, monkeypatch, field):
    data, binding, _ = sample_pair
    record = binding["trial"]["cumulative"]
    if field == "comparison":
        record[field] = "different"
    elif field == "probe":
        monkeypatch.setattr(fc, "mechanisms", lambda root, x: np.ones((6, 2)))
    else:
        record["scores"][field]["delta"] += 0.01
    with pytest.raises(ValueError):
        pair.compare(data, "control", "trial")


def test_influence_excludes_all_related_pairs_and_preserves_fixed_pair_direction():
    labels = ["a", "b", "v30", "v31_f010", "v31_f035"]
    f = np.array(["old", "old", "modern", "modern", "modern"])
    i, j = np.triu_indices(len(f), 1)
    y = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    truth = y[i] - y[j]
    wrong = np.where(labels[2] == np.array(labels)[i], -truth, truth)
    predictions = dict(
        names=labels,
        family=f,
        paired_i_minus_j=np.column_stack((i, j)),
        actual=truth,
        predicted_delta=dict(shift=wrong, c2_shift=truth, legacy_shift=truth),
    )
    result = odds.influence(predictions)
    assert result["all"]["shift"]["wrong"] == 2
    assert result["v30"]["shift"]["n"] == 2
    assert result["v30"]["shift"]["wrong"] == 0
    assert result["both_v31"]["shift"]["n"] == 1
    assert result["modern"]["shift"]["n"] == 1
