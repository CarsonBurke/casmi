"""A numerical fake model tests the judge, without importing any development tapes."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi import usage
from scripts.discovery import choice_model
from scripts.discovery import common_choice_grade as judge
from scripts.discovery import common_choice_grade_metrics as audit


def fixture(n=66):
    owner = np.repeat(np.arange(n), 3)
    slot = np.tile(np.arange(3), n)
    x = np.zeros((len(slot), 16))
    x[:, 0] = -slot
    x[:, 2] = slot == 2
    x[:, 4] = slot == 1
    x[:, 6] = 0.1 * np.cos(owner + slot)
    base = choice_model.Menu(
        owner,
        3 * np.arange(n),
        {"direct": x, "unused": np.ones((len(owner), 1))},
        {"direct": np.ones((n, 3))},
        np.full(len(owner), np.nan),
    )
    base.fallback[-3:] = [0.0, -1.0, -2.0]
    canonical = {k: -np.arange(len(slot), dtype=float) for k in ("native", "free", "prior")}
    canonical.update(length=slot + 4)
    canonical["length"][0] = 0
    for k in ("native", "free", "prior"):
        canonical[k][0] = np.nan
    keys = np.array(["A" * 14, "B" * 14, "C" * 14])[slot]
    target = keys[:n].copy()
    target[4] = "W" * 14
    truth = keys == target[owner]
    family = np.arange(n)
    family[1] = 0
    axis = np.arange(n) % 3
    active = np.arange(n) < n - 2
    return judge.numerical_menu(base, canonical), keys, target, truth, family, axis, active


def archive(menu, family, axis, active, key):
    report = {}
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        report[str(label)] = dict(
            train=int(train.sum()),
            test=int(held.sum()),
            purged=int((active & ~held & ~train).sum()),
            weights={key: [0.0] * (menu.x[key].shape[1] + 3)},
        )
    return report


def learner(menu, train, y):
    # Any exposure of a held, inactive or purged label fails by construction.
    assert not train.flags.writeable and not y.flags.writeable
    assert not y[~train[menu.owner]].any()
    x = menu.x[audit.DIRECT]
    coefficient = x[:, 6] @ y
    z = np.where(np.isfinite(menu.fallback), menu.fallback, coefficient * x[:, 6])
    return {"conditional": z, "extra": z.copy()}, dict(coefficient=float(coefficient))


def policy(fit=learner):
    return SimpleNamespace(
        ARMS=("conditional", "extra"),
        PRIMARY="conditional",
        PAIRS=(("conditional", "extra"), ("conditional", audit.DIRECT)),
        fit_partition=fit,
    )


def test_only_direct_and_native_observations_survive_freeze():
    menu, *_ = fixture()
    assert tuple(menu.x) == tuple(menu.outside) == audit.CONTROLS
    assert menu.x[audit.NATIVE].shape == (198, 19)
    assert menu.x[audit.NATIVE][0, 16:].tolist() == [0.5, 0.0, 0.0]
    np.testing.assert_array_equal(menu.x[audit.NATIVE][:, :16], menu.x[audit.DIRECT])
    before = judge.freeze(menu)
    with pytest.raises(ValueError):
        menu.x[audit.DIRECT][0, 1] = 77.0
    assert judge.freeze(menu) == before
    with pytest.raises(ValueError, match="nonnumeric"):
        judge.freeze(dict(keys=np.array(["123"])))


def test_receiving_family_is_removed_across_libraries_and_exclusions():
    menu, _, _, truth, family, axis, active = fixture()
    direct, native = [archive(menu, family, axis, active, k) for k in audit.CONTROLS]

    def run(y):
        return judge.fit_partitioned(policy(), menu, menu, y, family, axis, active, direct, native)

    z, report = run(truth)
    assert report["0"]["purged"] == 1
    poisoned = truth.copy()
    unrelated = ~active | np.isin(family, family[axis == 0])
    poisoned[unrelated[menu.owner]] = False
    changed, other = run(poisoned)
    assert report["0"] == other["0"]
    rows = (axis == 0)[menu.owner]
    np.testing.assert_array_equal(z["conditional"][rows], changed["conditional"][rows])
    assert report["2"]["params"] != other["2"]["params"]
    native["0"]["purged"] = 0
    with pytest.raises(ValueError, match="training population"):
        run(truth)


@pytest.mark.parametrize("error", ["short", "inf", "missing", "fallback"])
def test_missing_prices_cannot_become_a_denominator_change(error):
    menu, _, _, truth, family, axis, active = fixture()
    direct, native = [archive(menu, family, axis, active, k) for k in audit.CONTROLS]

    def broken(*args):
        values, info = learner(*args)
        if error == "short":
            values["extra"] = values["extra"][:-1]
        if error == "inf":
            values["extra"][0] = np.inf
        if error == "missing":
            del values["extra"]
        if error == "fallback":
            values["extra"][-1] = 77.0
        return values, info

    with pytest.raises(ValueError, match="output"):
        judge.fit_partitioned(policy(broken), menu, menu, truth, family, axis, active, direct, native)


def test_unknown_formula_is_not_reused_for_an_isomer_pair():
    f = np.zeros((5, 16), np.int16)
    f[[0, 2, 4], 0] = [6, 6, 4]
    codes = audit.composition(f, f.any(1))
    assert codes[0] == codes[2] and len(np.unique(codes)) == 4
    with pytest.raises(ValueError, match="composition"):
        audit.composition(f, np.ones(5, bool))


def test_expected_ties_crossing_25_and_first_losses_are_distinct():
    n = 26
    menu = choice_model.Menu(
        np.repeat(np.arange(2), n),
        np.array([0, n]),
        {audit.DIRECT: np.zeros((2 * n, 16))},
        {},
        np.full(2 * n, np.nan),
    )
    keys = np.tile([chr(65 + i) * 14 for i in range(n)], 2)
    target = np.array(["Z" * 14, "A" * 14])
    truth = keys == target[menu.owner]
    views = dict(
        v13_C1C2=np.array([True, False]),
        c3=np.array([False, True]),
        writer_only=np.array([False, True]),
        np_shared=np.zeros(2, bool),
    )
    base = np.zeros(n * 2)
    predicted = base.copy()
    predicted[[25, 27]] = 1.0
    scores = {audit.DIRECT: base, audit.NATIVE: base, "conditional": predicted}
    rr, report = audit.readout(
        menu,
        keys,
        target,
        truth,
        np.ones(2 * n, bool),
        np.ones(2, bool),
        views,
        scores,
        [("conditional", audit.DIRECT)],
    )
    expected = sum(1.0 / i for i in range(1, 26)) / 26
    np.testing.assert_allclose(rr[audit.DIRECT], expected)
    ch = report["changes"]["conditional - direct"]
    assert ch["v13_C1C2"]["literal_paid"] == dict(saved=1, lost=0)
    assert ch["v13_C1C2"]["paid"]["saved"] == pytest.approx(1 / 26)
    assert ch["c3"]["literal_first"] == dict(saved=0, lost=1)
    assert report["arms"]["conditional"]["c3"]["expected_first"] == 0
    contributions = report["contributions"]["conditional - direct"]
    assert contributions["members"]["delta"] == pytest.approx(0.85 * (1 - expected))


def test_complete_synthetic_two_axis_read_reproduces_baselines_and_zero_misses():
    menu, keys, target, truth, family, axis, active = fixture()
    axes = {"libraries": axis, "panel": np.arange(len(axis)) % 5}
    cells = dict(
        v13_C1C2=family < 34,
        c3=family >= 34,
        writer_only=(family >= 34) & (family % 3 == 2),
        np_shared=(family >= 34) & (family % 3 == 1),
        missing=family == 4,
    )
    old, native = [
        dict(fits={name: archive(menu, family, f, active, k) for name, f in axes.items()})
        for k in audit.CONTROLS
    ]
    kset = [f"{a}/{k}" for a in axes for k in audit.CONTROLS]
    # Both controls assign equal scores to all three options here.
    expected = np.full(len(axis), (1 + 0.5 + 1 / 3) / 3)
    expected[4] = 0
    control = {name: dict.fromkeys(kset, expected[active & m].mean()) for name, m in cells.items()}
    exact = 0.85 * control["v13_C1C2"][kset[0]] + 0.15 * control["c3"][kset[0]]
    control["exact"] = dict.fromkeys(kset, exact)
    old["scores"] = {"exact": dict(direct=exact, transfer_direct=exact)}
    native["paired"] = dict(scores=control)

    def read():
        return judge.judge(
            policy(),
            menu,
            menu,
            keys,
            target,
            truth,
            np.ones_like(truth),
            family,
            axes,
            active,
            cells,
            old,
            native,
            native,
            None,
            None,
        )

    r = read()
    assert len(r["paired"]["contrasts"]) == 12
    assert r["paired"]["n_families"] == 63
    assert r["paired"]["scores"]["missing"]["libraries/conditional"] == 0
    assert "simultaneous95" in r["paired"]["contrasts"][judge.PRIMARY]["exact"]
    with pytest.raises(ValueError, match="baseline drift"):
        control["exact"][kset[1]] = 0.95
        read()
    print(usage.process())


def test_independent_common_e_inputs_share_one_nonphysics_fit():
    fake = policy()
    fake.ARMS = ("physical", "neutral", "additive", "no_physics", "conditional", "anchor")
    fake.PAIRS = tuple((fake.PRIMARY, b) for b in ("additive", "no_physics", "neutral", "anchor"))
    fake.design = lambda menu, tape, raw: raw

    def partition(raw, train, truth):
        return {k: np.array([float(raw if k != "no_physics" else 0)]) for k in fake.ARMS}, {}

    fake.fit_partition = partition
    matched = judge.Matched(fake)
    assert len(audit.comparisons(matched)) == 36
    design = matched.design(None, None, {"v8": 1, "v10_48": 2})
    pred, _ = matched.fit_partition(design, None, None)
    assert pred["conditional"][0] == 1 and pred["v10_48/conditional"][0] == 2
    assert "v10_48/no_physics" not in pred

    def mismatch(raw, train, truth):
        z, diagnostics = partition(raw, train, truth)
        z["no_physics"][0] = raw
        return z, diagnostics

    fake.fit_partition = mismatch
    with pytest.raises(ValueError, match="no_physics control"):
        matched.fit_partition(design, None, None)
