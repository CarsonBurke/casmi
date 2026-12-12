"""Independent nested-fold and mass-accounting checks with no historical data."""

import numpy as np
from scipy.special import logsumexp

from scripts.discovery import arbitrate, choice_model, origin_density, origin_tilt


def synthetic():
    rng = np.random.default_rng(47)
    q = np.arange(30)
    family = q % 15
    active = family != 13
    # Each family spans two inner folds. In library A, owner 0 has a B
    # relative (15). Neither is eligible for any A-side calibration fit.
    inner = (q % 5 + q // 15) % 5
    library = np.array(list("ABC" * 10))
    library[15] = "B"
    width = 6 + q % 2
    start = width.cumsum() - width
    owner = np.repeat(q, width)
    index = np.arange(len(owner)) - start[owner]
    n = len(owner)
    route = (index % 2 == 1) | (index % 3 == 2)
    nomination = index % 3
    nomination[owner == 1] = 0
    x = rng.normal(size=(n, 16))
    x[:, 0] = -np.log1p(index)
    x[:, 1] = -index
    x[:, 2] = nomination == 2
    x[:, 4] = nomination == 1
    outside = np.column_stack([np.ones(len(q)), rng.normal(size=(len(q), 2))])
    fallback = np.where(owner == 1, -index, np.nan)
    menu = choice_model.Menu(owner, start, {"direct": x}, {"direct": outside}, fallback)
    length = rng.integers(2, 30, size=n, dtype=np.int64)
    length[(np.arange(n) % 13 == 4) | (owner == 3)] = 0
    tape = {"length": length}
    for key in ("native", "prior", "free", "repaired"):
        tape[key] = np.where(length, -rng.uniform(0.01, 50, size=n), np.nan).astype(np.float32)
    truth = (index == (owner % 6)) & (owner % 7 != 6)
    return menu, truth, family, inner, library, active, tape, route


def independent_direct(menu, truth, train, receive):
    # Construct each training table from owner slices, never from the nested
    # split helper or its cache. Include true outside events when y is empty.
    rows = [np.flatnonzero(menu.owner == i) for i in np.flatnonzero(train)]
    offsets = np.cumsum([0] + [len(x) for x in rows[:-1]])
    x = menu.x["direct"]
    keep = np.concatenate(rows)
    beta = arbitrate.fit(x[keep], menu.outside["direct"][train], offsets, truth[keep])
    moving = receive[menu.owner]
    base = x[moving] @ beta[:16]
    old = menu.fallback[moving]
    return np.where(np.isnan(old), base, old)


def test_nested_forecast_matches_fresh_inner_retraining_and_explicit_normalizers():
    menu, y, family, inner, axis, active, tape, route = synthetic()
    d = origin_density.design(menu, tape, route)
    issued, _ = origin_density.nest(menu, y, family, inner, axis, active, d)
    held = (axis == "A") & active
    train = active & (axis != "A")
    train[15] = False
    assert set(family[train]).isdisjoint(family[held])
    take = train[menu.owner]
    inner_base = np.full(len(y), np.nan)
    for fold in range(5):
        inner_held = train & (inner == fold)
        banned = set(family[inner_held])
        used = train & np.array([x not in banned for x in family])
        inner_base[inner_held[menu.owner]] = independent_direct(menu, y, used, inner_held)
    rows = held[menu.owner]
    frozen = independent_direct(menu, y, train, held)
    np.testing.assert_allclose(issued["direct"][rows], frozen, rtol=0, atol=1e-11)
    start = np.flatnonzero(np.r_[True, np.diff(menu.owner[take]) != 0])
    valid = (tape["length"] > 0) & np.isnan(menu.fallback)
    for name, x in d.x.items():
        origin = d.origins[name.split("_")[0]]
        fit = origin_tilt.fit(start, origin[take], inner_base[take], x[take], y[take], valid[take])
        observed = issued[name][rows]
        fixed = ~valid[rows]
        np.testing.assert_array_equal(observed[fixed], issued["direct"][rows][fixed])
        expected = frozen.copy()
        for code, local in zip(fit.origins, fit.deviations, strict=True):
            for owner in np.flatnonzero(held):
                group = (menu.owner[rows] == owner) & (origin[rows] == code)
                update = group & ~fixed
                if update.any():
                    raw = frozen[update] + x[rows][update] @ (np.array(fit.shared) + local)
                    expected[update] = raw + logsumexp(frozen[update]) - logsumexp(raw)
                if group.any():
                    np.testing.assert_allclose(
                        logsumexp(observed[group]), logsumexp(frozen[group]), atol=1e-11, rtol=0
                    )
        np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=0)
        assert np.max(abs(expected - frozen)) > 1e-4


def test_held_family_inactive_owner_and_outside_poison_cannot_return_via_inner_fits():
    menu, truth, family, inner, axis, active, tape, route = synthetic()
    d = origin_density.design(menu, tape, route)
    before, _ = origin_density.nest(menu, truth, family, inner, axis, active, d)
    held = active & (axis == "A")
    dirty = ~active | (np.arange(len(active)) == 15)
    # The held features must remain identical to allow comparing outputs.
    # Poison every receiving answer, the sibling's features and labels,
    # plus the owner's missing-answer logits outside the permitted training set.
    truth[(held | dirty)[menu.owner]] = False
    truth[menu.start[dirty]] = True
    menu.outside["direct"][dirty | held] += 10
    menu.x["direct"][dirty[menu.owner], 7] += 30
    tape["native"][dirty[menu.owner]] -= 42
    changed = origin_density.design(menu, tape, route)
    after, _ = origin_density.nest(menu, truth, family, inner, axis, active, changed)
    for name in before:
        np.testing.assert_array_equal(before[name][held[menu.owner]], after[name][held[menu.owner]])
    assert not np.array_equal(before["direct"], after["direct"])


def test_lift_centering_removes_raw_level_and_unsupported_other_group_effects():
    menu, _, _, _, _, _, tape, route = synthetic()
    d = origin_density.design(menu, tape, route)
    np.testing.assert_array_equal(d.origins["route"], route)
    np.testing.assert_array_equal(
        d.origins["nomination"], 2 * menu.x["direct"][:, 2] + menu.x["direct"][:, 4]
    )
    eligible = (tape["length"] > 0) & np.isnan(menu.fallback)
    for mode, code in d.origins.items():
        for label, z in (
            ("native", tape["native"].astype(float)),
            ("prior", tape["prior"].astype(float)),
            ("lift", tape["native"].astype(float) - tape["prior"].astype(float)),
        ):
            design = d.x[f"{mode}_{label}"]
            for q in range(len(menu.start)):
                for k in np.unique(code):
                    use = (menu.owner == q) & (code == k) & eligible
                    if use.any():
                        raw = np.column_stack([z[use], z[use] / tape["length"][use]])
                        np.testing.assert_allclose(
                            design[use], 0.5 * np.arcsinh(raw - raw.max(0)), atol=1e-12, rtol=0
                        )
    tape["native"][route] -= 1000
    shifted = origin_density.design(menu, tape, route)
    np.testing.assert_array_equal(d.x["route_lift"][~route], shifted.x["route_lift"][~route])
