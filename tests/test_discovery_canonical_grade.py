"""Small synthetic controls for the matched three-spelling comparison."""

import numpy as np
import pytest

from scripts.discovery import canonical_grade as grade


def tape(values):
    x = np.asarray(values, np.float32)
    out = {k: x - (2 * i) for i, k in enumerate(grade.paired.SOURCES)}
    out["length"] = np.where(np.isfinite(x), 3, 0).astype(np.int64)
    return out


def fixture():
    # rows 0..6 = equal, O=U, O=C, U=C, all distinct, new unsupported, old unsupported
    ref = tape([-2, -3, -4, -5, -6, -7, np.nan])
    u = tape([-2, -3, -2, -3, -5, -6, np.nan])
    o = tape([-2, -3.5, -4, -5, -6, np.nan, np.nan])
    b = tape([-2, -3.5, -2, -3, -4.5, np.nan, np.nan])
    c = tape([-2, -4, -4, -3, -3, np.nan, np.nan])
    ou = np.array([0, 0, 1, 1, 1, 1, 0], bool)
    change = np.array([[0, 0], [1, 1], [0, 1], [1, 0], [1, 1], [0, 0], [0, 0]], bool)
    return ref, (ref, u), ou, (o, b, c), change


def menu(counts):
    owner = np.repeat(np.arange(len(counts)), counts)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(len(owner), 16))
    outside = np.column_stack((np.ones(len(counts)), rng.normal(size=(len(counts), 2))))
    return grade.choice_model.Menu(
        owner, np.cumsum(counts) - counts, {"direct": x}, {"direct": outside}, np.full(len(owner), np.nan)
    )


def test_all_equivalence_classes():
    stats = grade.validate(*fixture())
    assert (stats["previous_supported"], stats["supported"]) == (6, 5)
    assert (stats["all_equal"], stats["two_distinct"], stats["all_distinct"]) == (1, 3, 1)
    assert stats["canonical_changed_uniform"] == stats["canonical_changed_original"] == 3
    assert stats["drift_vs_37801"]["original"]["prior"]["max_abs"] == 0.5


@pytest.mark.parametrize(
    "case",
    [
        "nontransitive",
        "equal_ou",
        "equal_oc",
        "equal_uc",
        "reuse",
        "drop",
        "wrong_axis",
        "unsupported",
        "different_previous",
        "unscored",
    ],
)
def test_cannot_reorder_a_control_or_rescore_identical_spelling(case):
    ref, previous, ou, (o, u, c), change = fixture()
    if case == "nontransitive":
        change[1, 0] = False
    if case == "equal_ou":
        u["native"][1] -= 0.05
    if case == "equal_oc":
        c["free"][2] -= 0.05
    if case == "equal_uc":
        u["prior"][3] -= 0.05
    if case == "reuse":
        for t in (o, u, c):
            t["free"][0] -= 0.05
    if case == "drop":
        c["length"][1] = 0
    if case == "wrong_axis":
        change = change.T
    if case == "unsupported":
        change[5, 1] = True
    if case == "different_previous":
        previous[1]["length"][4] += 1
    if case == "unscored":
        c["native"][5] = -1.0
    with pytest.raises(ValueError):
        grade.validate(ref, previous, ou, (o, u, c), change)


def test_integrate_before_ratio_including_far_tail():
    u = tape([-1, -950, np.nan, -3])
    c = tape([-5, -945, np.nan, -3])
    u["native"][:2] = [-4, -949]
    c["native"][:2] = [-2, -953]
    result = grade.mixture(u, c)
    # Normalize both sums by cancelling the common exp(-940) on row 1.
    y0 = np.log((np.exp(-4) + np.exp(-2)) / (np.exp(-1) + np.exp(-5)))
    y1 = np.log((np.exp(-9) + np.exp(-13)) / (np.exp(-10) + np.exp(-5)))
    np.testing.assert_allclose(result["lift"], [y0, y1, np.nan, -4], atol=1e-12)
    assert result["lift"][0] != 0  # averaging the log ratios would give zero
    reverse = grade.mixture(c, u)
    for k in result:
        np.testing.assert_array_equal(result[k], reverse[k])
    c["length"][2] = 3
    with pytest.raises(ValueError, match="support"):
        grade.mixture(u, c)


def test_matching_transforms_and_empty_supported_menu():
    _, _, _, triple, _ = fixture()
    o, u, c = triple
    base = menu([2, 3, 2])
    m, standalone = grade.build(base, triple)
    previous, old = grade.paired.build(base, o, u)
    for k, v in previous.x.items():
        np.testing.assert_array_equal(m.x[k], v)
    for k, v in old.items():
        np.testing.assert_array_equal(standalone[k], v)
    expected = grade.density.design(base, dict(**c, repaired=c["native"]))
    np.testing.assert_array_equal(m.x["canonical/joint"], expected.menu.x["native"])
    for side in grade.MIX:
        joint = m.x[f"{side}/sum_joint"]
        np.testing.assert_array_equal(joint[:, :16], base.x["direct"])
        np.testing.assert_array_equal(joint[:, 16], (o["length"] == 0) * 0.5)
        np.testing.assert_array_equal(joint[:, -1], m.x[f"{side}/sum_lift"][:, -1])
        if side != "mixture":
            np.testing.assert_array_equal(joint[:, 17:], m.x[f"{side}/joint"][:, [17, 19]])
        assert not joint[-2:, 17:].any()
    assert m.fallback is base.fallback
    assert all(x is base.outside["direct"] for x in m.outside.values())
    assert np.isnan(standalone["spelling/mixture/lift"][-1])


def test_supported_answer_subsets_do_not_follow_rivals():
    _, _, _, (_, _, c), changed = fixture()
    m = menu([2, 1, 1, 1, 1, 1])
    truth = np.array([1, 0, 1, 1, 0, 1, 0], bool)
    masked = np.array([1, 0, 1, 0, 1, 0], bool)
    cells = {"v13_C1C2": ~masked, "c3": masked}
    result = grade.answer_cells(m, truth, c["length"] > 0, changed, cells)
    assert set(cells) == {"c3", "v13_C1C2"}
    assert result["c3/original/equal"].tolist() == [1, 0, 0, 0, 0, 0]
    assert result["c3/original/changed"].tolist() == [0, 0, 1, 0, 0, 0]
    assert result["v13_C1C2/uniform/changed"].tolist() == [0, 1, 0, 0, 0, 0]
    assert not result["v13_C1C2/uniform/equal"].any()


def test_duplicate_drawings_recover_both_controls_with_family_purge(monkeypatch):
    family = np.repeat(np.arange(23), 2)
    active = family != 22
    q = np.arange(len(active))
    axes = dict(libraries=family % 2, panel=family % 3)
    axes["libraries"][1] = 1
    base = menu(np.full(len(active), 3))
    sample = tape(np.resize([-1, -2, -3], len(base.owner)))
    m, single = grade.build(base, (sample, sample, sample))
    truth = ((base.owner % 3) == (np.arange(len(base.owner)) % 3)) & (base.owner > 1)
    cells = dict(c3=q % 2 == 1, v13_C1C2=q % 2 == 0, v13_C3=q == 1)
    control = dict(fits={}, scores={k: {} for k in (*cells, "exact", "v13cond")})
    for split, axis in axes.items():
        scores, fits = grade.choice_model.crossfit(base, truth, family, axis, active, arms=("direct",))
        name = "direct" if split == "panel" else "transfer_direct"
        control["fits"][split] = fits
        for k, indices in cells.items():
            control["scores"][k][name] = scores["direct"][indices[active]].mean()
        control["scores"]["v13cond"][name] = 0.85 * control["scores"]["v13_C1C2"][name]
        control["scores"]["exact"][name] = (
            control["scores"]["v13cond"][name] + 0.15 * control["scores"]["c3"][name]
        )
    masks = {k: np.ones(len(truth), bool) for k in ("route", "origin", "formula")}
    standalone = {k: grade.paired.rank(m, truth, masks, v) for k, v in single.items()}
    intervals = grade.grade.intervals
    monkeypatch.setattr(grade.grade, "intervals", lambda *args: intervals(*args, draws=173))
    report = grade.evaluate(m, truth, masks, family, axes, active, cells, control, None, None, standalone)
    assert report["fits"]["libraries"]["1"]["purged"] == 1
    assert grade.PRIMARY in report["paired"]["contrasts"]
    for a, b in (
        ("libraries/canonical/joint", "libraries/original/joint"),
        ("panel/mixture/sum_joint", "panel/uniform/sum_joint"),
        ("libraries/mixture/sum_lift", "libraries/canonical/sum_lift"),
        ("spelling/mixture/lift", "spelling/canonical/lift"),
        ("spelling/canonical/native", "spelling/uniform/native"),
    ):
        assert report["paired"]["contrasts"][a + " - " + b]["exact"]["ci95"] == [0, 0]
