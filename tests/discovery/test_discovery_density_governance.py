"""Independent adversarial checks of the all-spelling cross-fitted estimator."""

import numpy as np
import pytest

from scripts.discovery import choice_model
from scripts.discovery import density_grade as judge


def test_spelling_axis_rejects_shifted_coverage_at_unchanged_budgets(monkeypatch):
    # Synthetic lengths with the registered totals. Pin the framed token axis
    # independently of the prediction file, then swap two support indicators.
    n, extra = divmod(1883435, 34454)
    target = np.zeros(34615, np.int64)
    target[:34454] = n
    target[:extra] += 1
    framed = target.copy()
    framed[:34454] += 1
    monkeypatch.setattr(judge, "LENGTH_WITH_BOS", judge.grade.sha(framed.tobytes()))
    judge.verify_token_axis(target)
    with pytest.raises(ValueError):
        judge.verify_token_axis(framed)
    for i, j in [(0, -1), (0, extra)]:
        bad = target.copy()
        bad[i], bad[j] = bad[j], bad[i]
        with pytest.raises(ValueError):
            judge.verify_token_axis(bad)


def test_direct_controls_including_extra_historical_mix_and_silent_treatment():
    # Refit family crosses the library split. Each active family contributes
    # a member and a masked observation. Preserve an outside event per label.
    family = np.repeat(np.arange(25), 2)
    q = np.arange(len(family))
    active = family < 24
    axes = dict(panel=family % 2, libraries=family % 3)
    axes["libraries"][1] = 1
    owner = np.repeat(q, 3)
    start = 3 * q
    slot = np.tile(np.arange(3), len(q))
    rng = np.random.default_rng(7)
    x = rng.normal(size=(len(owner), 16))
    outside = np.column_stack([np.ones(len(q)), rng.normal(size=(len(q), 2))])
    menu = choice_model.Menu(owner, start, {"direct": x}, {"direct": outside}, np.full(len(slot), np.nan))
    tape = dict(length=np.full(len(owner), 4, np.int64))
    tape.update({k: np.full(len(owner), -5.0, np.float32) for k in judge.SOURCES})
    d = judge.design(menu, tape)
    y = ((owner % 3) == slot) & (owner > 1)
    same = np.ones(len(owner), bool)
    # v13cond is an extra derived archived control, absent in the new
    # bootstrap. Make its C3 component different from the exact population.
    cells = dict(v13_C1C2=q % 2 == 0, c3=q % 2 == 1, v13_C3=q == 1)
    old = dict(fits={}, scores={k: {} for k in [*cells, "v13cond", "exact"]})
    for kind, split in axes.items():
        rr, fits = choice_model.crossfit(menu, y, family, split, active, arms=("direct",))
        ref = "direct" if kind == "panel" else "transfer_direct"
        old["fits"][kind] = fits
        for cell, mask in cells.items():
            old["scores"][cell][ref] = rr["direct"][mask[active]].mean()
        member = old["scores"]["v13_C1C2"][ref] * 0.85
        old["scores"]["exact"][ref] = member + 0.15 * old["scores"]["c3"][ref]
        old["scores"]["v13cond"][ref] = member
    keys = np.tile(["A" * 14, "B" * 14, "C" * 14], len(q))
    args = d, y, family, axes, active, cells, old, keys, None, same, {}
    result = judge.evaluate(*args)
    assert result["fits"]["libraries"]["1"]["purged"] == 1
    for split in axes:
        reference = result["summary"]["c3"][split + "/direct"]
        for name in (*judge.BLOCKS, "frozen_repair"):
            assert result["summary"]["c3"][f"{split}/{name}"] == reference
    assert result["paired"]["contrasts"]["libraries/native - libraries/direct"]["exact"]["delta"] == 0
    old["scores"]["v13cond"]["transfer_direct"] = old["scores"]["exact"]["transfer_direct"]
    with pytest.raises(ValueError, match="control drift"):
        judge.evaluate(*args)


def test_budget_clipping_and_asymmetric_unsupported_spelling_policy():
    width = 28
    menu = choice_model.Menu(np.repeat(np.arange(3), width), np.arange(3) * width, {}, {}, np.empty(0))
    score = np.tile(-np.arange(width, dtype=float), 3)
    truth = np.zeros(len(score), bool)
    truth[[26, width, 2 * width + 26]] = True
    same = np.ones(len(truth), bool)

    def count(x):
        return judge.credit(menu, truth, same, x)

    full = count(score)
    assert full.rr.tolist() == [0.0, 1.0, 0.0]
    # Unsupported rivals never tie at the cutoff. The three remaining
    # equally scored rows compete for only one rank in the first slate.
    score[24:27] = -24
    score[width] = np.nan
    score[2 * width : 2 * width + 2] = np.nan
    spelling = count(score)
    np.testing.assert_allclose(spelling.paid, [1 / 3, 0, 1])
    np.testing.assert_allclose(spelling.rr, [1 / 75, 0, 1 / 25])


def test_uncertainty_uses_shared_multiplicities_and_reweights_each_stratum_before_mixing():
    family = np.repeat(np.arange(26), np.resize([2, 3, 4], 26))
    i = np.arange(len(family))
    member = i == np.unique(family, return_index=True)[1][family]
    cells = dict(v13_C1C2=member, c3=~member, small=family < 19)
    scores = dict(direct=(i % 7) / 6, native=(i % 4) / 3, free=(i % 5) / 4)
    pairs = [("native", "direct"), ("free", "direct")]
    estimates = judge.grade.intervals(family, cells, scores, pairs, draws=293)
    draws = np.random.default_rng(20261211).multinomial(26, np.full(26, 1 / 26), size=293)
    dx = np.column_stack([scores[a] - scores[b] for a, b in pairs])

    def mix(index):
        z = dx[index]
        is_member = member[index]
        return 0.85 * z[is_member].mean(0) + 0.15 * z[~is_member].mean(0)

    value = mix(i)
    replicated = np.stack([mix(np.repeat(i, count[family])) for count in draws])
    se = replicated.std(axis=0, ddof=1)
    crit = np.quantile((abs(replicated - value) / se).max(axis=1), 0.95)
    assert estimates["critical"] == pytest.approx(crit)
    for j, (a, b) in enumerate(pairs):
        item = estimates["contrasts"][f"{a} - {b}"]
        assert set(item["small"]) == {"delta"}
        assert item["exact"]["delta"] == pytest.approx(value[j])
        np.testing.assert_allclose(item["exact"]["ci95"], np.quantile(replicated[:, j], [0.025, 0.975]))
        np.testing.assert_allclose(
            item["exact"]["simultaneous95"], value[j] + np.array([-1, 1]) * se[j] * crit
        )
