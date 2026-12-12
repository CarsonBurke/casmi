"""Synthetic checks of the paired spelling intervention and frozen controls."""

import numpy as np
import pytest

from scripts.discovery import uniform_grade as judge


def make_menu(counts):
    owners = np.repeat(np.arange(len(counts)), counts)
    rng = np.random.default_rng(416)
    x = rng.normal(size=(len(owners), 16))
    outside = np.column_stack((np.ones(len(counts)), rng.normal(size=(len(counts), 2))))
    return judge.choice_model.Menu(
        owners, np.cumsum(counts) - counts, {"direct": x}, {"direct": outside}, np.full(len(owners), np.nan)
    )


def tape(length):
    length = np.array(length, np.int64)
    data = {"length": length}
    for i, k in enumerate(judge.SOURCES):
        data[k] = np.where(length > 0, -(np.arange(len(length)) + 1) * (i + 1), np.nan).astype(np.float32)
    return data


def paired():
    reference = tape([2, 4, 6, 8, 0])
    old = tape([2, 4, 6, 0, 0])
    new = tape([3, 4, 6, 0, 0])
    changed = np.array([1, 0, 1, 0, 0], bool)
    old["native"][0] -= 0.0625
    new["native"][0] -= 1.0
    return reference, old, new, changed


def test_paired_reference_and_neutral_rows():
    reference, old, new, changed = paired()
    result = judge.validate(reference, old, new, changed)
    assert result["supported"] == 3 and result["reference_supported"] == 4
    assert result["different"] == 2 and result["reused"] == 1
    assert result["drift"]["native"]["signed_min"] == -0.0625
    menu = make_menu([3, 2])
    priced, single = judge.build(menu, old, new)
    for side, t in zip(judge.SPELLINGS, (old, new), strict=True):
        original = judge.density.design(menu, dict(**t, repaired=t["native"]))
        np.testing.assert_array_equal(priced.x[f"{side}/joint"], original.menu.x["native"])
        np.testing.assert_array_equal(priced.x[f"{side}/prior"], original.menu.x["prior"])
        np.testing.assert_array_equal(
            single[f"spelling/{side}/lift_token"], original.single["native_lift_token"]
        )
        for method in judge.METHODS:
            x = priced.x[f"{side}/{method}"]
            np.testing.assert_array_equal(x[:, :16], menu.x["direct"])
            np.testing.assert_array_equal(x[:, 16], [0, 0, 0, 0.5, 0.5])
            assert np.all(x[3:, 17:] == 0)
            assert priced.outside[f"{side}/{method}"] is menu.outside["direct"]
    assert np.isnan(single["spelling/original/prior"][-1])


@pytest.mark.parametrize(
    "failure",
    [
        "length",
        "zero",
        "prior",
        "old",
        "different",
        "change_unsupported",
        "extra",
        "nans",
        "wrong_size",
        "dtype",
        "positive",
        "bos",
        "mismatched",
    ],
)
def test_unverified_pair_rejected(failure):
    ref, a, b, changed = paired()
    if failure == "length":
        b["length"][1] += 1
    if failure == "zero":
        b["native"][3] = 0.0
    if failure == "prior":
        b["prior"][1] -= 1.0
    if failure == "old":
        a["prior"][1] -= 1.0
    if failure == "different":
        changed = changed.astype(np.uint8)
    if failure == "change_unsupported":
        changed[3] = True
    if failure == "extra":
        b["target"] = changed
    if failure == "nans":
        a["free"][1] = np.nan
    if failure == "wrong_size":
        b["native"] = b["native"][:-1]
    if failure == "dtype":
        b["prior"] = b["prior"].astype(float)
    if failure == "positive":
        a["native"][0] = 0.01
    if failure == "bos":
        a["length"][0] += 1
    if failure == "mismatched":
        b = tape([3, 4, 6, 3, 0])
    with pytest.raises(ValueError):
        judge.validate(ref, a, b, changed)


def test_role_denominators_and_deleting_rivals():
    menu = make_menu([3, 2, 1, 1])
    y = np.array([0, 1, 0, 1, 0, 0, 1], bool)
    tags = judge.Routes(
        np.array([0, 1, 1, 0, 1, 0, 0], bool),
        np.array([0, 2, 1, 0, 1, 0, 0]),
        np.array([0, 1, 1, 1], bool),
        np.array([1, 1, 2, 3, 4, 5, 6]),
    )
    valid = np.array([1, 1, 1, 1, 1, 0, 0], bool)
    changed = np.array([1, 1, 0, 0, 0, 0, 0], bool)
    coverage = judge.availability(menu, y, tags, np.ones(len(y), bool), valid, changed, np.ones(4, bool))
    assert coverage["retained"] == 3 and coverage["jointly_supported"] == 2
    assert coverage["changed_answers"] == 1 and coverage["unchanged_answers"] == 1
    assert coverage["changed_among_retained"] == 1 / 3 and coverage["changed_among_owners"] == 0.25
    assert coverage["historical_writer"] == 1 and coverage["upstream_union"] == 4
    assert coverage["owners_any_changed"] == 1 and coverage["changed_slots"] == 2
    masks = {
        k: judge.density.formula_mask(menu, y, v.astype(np.int64))
        for k, v in (("formula", tags.formula), ("route", tags.generated), ("origin", tags.origin))
    }
    ranked = judge.rank(menu, y, masks, np.array([2.0, 1.0, 1.0, 2.0, 2.0, np.nan, np.nan]))
    np.testing.assert_allclose(ranked.credit.rr, [(0.5 + 1 / 3) / 2, 0.75, 0, 0])
    np.testing.assert_allclose(ranked.credit.same, [0.5, 1, 0, 0])
    np.testing.assert_array_equal(ranked.credit.first, [0, 0.5, 0, 0])
    np.testing.assert_allclose(ranked.within_route, [0.75, 1, 0, 0])
    np.testing.assert_array_equal(ranked.within_origin, [1, 1, 0, 0])


def test_pair_probability_with_decoys_only():
    # No generated decoys on owner 2, no catalogue decoys on owner 3.
    scores = np.array([1.0, 3.0, 3.0 + 1.0e-6, 4.0, -1.0, 3.0, 3.0, 1.0, np.nan])
    generated = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0], bool)
    valid = np.isfinite(scores)
    valid[6] = False
    head = judge.opposite(np.array([0, 5, 7]), valid, generated, scores)
    np.testing.assert_allclose(head, [(1 + 0.5 + 2 + 0) / 6, np.nan, np.nan])


def test_censoring_and_original_grade_do_not_change_the_implicit_controls(monkeypatch):
    # Build 24 paired groups, one crossing the receiving library boundary and one purged.
    group = np.repeat(np.arange(25), 2)
    q = np.arange(len(group))
    active = group < 24
    axes = dict(libraries=group % 3, panel=group % 2)
    axes["libraries"][0] = 1
    base = make_menu(np.full(len(q), 3))
    y = (base.owner % 3 == np.arange(len(base.owner)) % 3) & (base.owner > 1)
    cells = dict(c3=q % 2 == 1, v13_C1C2=q % 2 == 0, v13_C3=q == 1)
    old = dict(fits={}, scores={k: {} for k in (*cells, "exact", "v13cond")})
    for split, axis in axes.items():
        scores, fits = judge.choice_model.crossfit(base, y, group, axis, active, arms=("direct",))
        direct = scores["direct"]
        control = "direct" if split == "panel" else "transfer_direct"
        old["fits"][split] = fits
        for k, m in cells.items():
            old["scores"][k][control] = direct[m[active]].mean()
        member = 0.85 * old["scores"]["v13_C1C2"][control]
        old["scores"]["v13cond"][control] = member
        old["scores"]["exact"][control] = member + 0.15 * old["scores"]["c3"][control]
    sample = tape(np.full(len(y), 5))
    menu, standalone = judge.build(base, sample, sample)
    masks = {k: np.ones(len(y), bool) for k in ("origin", "route", "formula")}
    singles = {k: judge.rank(menu, y, masks, v) for k, v in standalone.items()}
    family_intervals = judge.grade.intervals
    monkeypatch.setattr(judge.grade, "intervals", lambda *args: family_intervals(*args, draws=128))
    result = judge.evaluate(menu, y, masks, group, axes, active, cells, old, None, None, singles)
    assert result["fits"]["libraries"]["1"]["purged"] == 1
    assert result["paired"]["contrasts"][judge.PRIMARY]["exact"]["ci95"] == [0, 0]
    assert result["changes"][judge.PRIMARY]["c3"]["wins"] == 0
    for k in judge.METHODS:
        assert (
            result["summary"]["c3"]["libraries/original/" + k]
            == result["summary"]["c3"]["libraries/uniform/" + k]
        )
    old["scores"]["v13cond"]["transfer_direct"] = old["scores"]["exact"]["transfer_direct"]
    with pytest.raises(ValueError, match="v13cond/libraries"):
        judge.verify_controls(result["paired"]["scores"], old["scores"])


def test_routes_bind_primary_aliases_and_upstream_coverage(monkeypatch):
    from scripts.discovery import incumbent_native

    pl = judge.pl
    menu = make_menu(np.ones(845, np.int64))
    ids = pl.Series("uid", [f"q{i}" for i in range(845)])
    keys = np.array(["x"] * 792 + ["z"] * 53, object)
    target = np.full(845, "x", object)
    origin = np.zeros(845, np.uint8)
    origin[760:792] = 2
    search = [
        (uid, "w" if 760 <= i < 792 or i >= 816 else "x", int(i >= 569), 0) for i, uid in enumerate(ids)
    ]
    # Duplicate generated spelling of a catalogue key, and an off-policy alternate hit.
    search += [("q0", "x", 1, 0), ("q844", "x", 0, 1)]
    frame = pl.DataFrame(search, schema=["uid", "mk", "is_c3", "is_alt_precursor_hyp"], orient="row")
    monkeypatch.setattr(judge, "checked", lambda p, s: p)
    monkeypatch.setattr(pl, "scan_parquet", lambda _: frame.lazy())
    assert incumbent_native.provenance(frame)["q0"][1] == {"x"}
    tags = judge.routes(
        ids, keys, menu, keys == target, target, {"channel": origin, "formula_id": np.arange(845)}
    )
    assert not tags.generated[0] and tags.generated[569]
    assert tags.search_hit.sum() == 784 and not tags.search_hit[-1]
    assert not tags.search_hit[760] and tags.search_hit[792]
    origin[760] = 0
    with pytest.raises(ValueError, match="historical"):
        judge.routes(
            ids, keys, menu, keys == target, target, {"channel": origin, "formula_id": np.arange(845)}
        )
