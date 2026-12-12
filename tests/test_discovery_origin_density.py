"""Origin and rank diagnostics only on compact synthetic menus."""

import json

import numpy as np
import polars as pl
import pytest

from casmi import usage
from scripts.discovery import choice_model, system_grade
from scripts.discovery import origin_density as o
from scripts.discovery import origin_density_grade as grade

A, B, C, D, E = (z * 14 for z in "ABCDE")


def test_catalogue_alias_and_writer_keys_are_owner_local():
    slots = pl.DataFrame({"uid": ["x", "x", "y", "y"], "mk": [A, B, A, B]})
    aliases = pl.DataFrame(
        {"uid": ["y", "x", "x", "x", "y"], "mk": [B, A, A, C, A], "is_c3": [0, 1, 0, 1, 1]}
    )
    known = np.array([True, False, True, True])
    np.testing.assert_array_equal(o.canonical_route(slots, aliases, known), [False, True, True, False])
    with pytest.raises(ValueError, match="coverage"):
        o.canonical_route(slots, aliases, ~known)
    with pytest.raises(ValueError, match="routing"):
        o.canonical_route(slots, aliases.with_columns(is_c3=pl.lit(2)), known)
    with pytest.raises(ValueError, match="routing"):
        o.canonical_route(pl.concat([slots, slots]), aliases, known)


def example(n):
    owner = np.repeat(np.arange(n), 4)
    start = np.arange(n) * 4
    j = np.arange(len(owner)) % 4
    direct = np.zeros((len(owner), 16))
    direct[:, 0] = -np.log1p(j)
    direct[:, 2] = j > 1
    direct[:, 4] = j == 1
    outside = np.zeros((n, 3))
    outside[:, 0] = 1
    menu = choice_model.Menu(
        owner, start, dict(direct=direct), dict(direct=outside), np.full(len(owner), np.nan)
    )
    tape = {
        k: np.tile(np.array([-4, -3, -2, -1], np.float32), n) for k in ("native", "prior", "repaired", "free")
    }
    tape["prior"] -= j.astype(np.float32)
    tape["length"] = np.full(len(owner), 5, np.int64)
    generated = j > 1
    d = o.design(menu, tape, generated)
    return menu, d, np.tile([A, B, C, D], n)


def test_grouped_diagnostics_charge_absent_and_compute_nll_and_gross():
    menu, d, keys = example(4)
    score = np.tile(np.array([2.0, 0.0, 1.0, -1.0]), 4)
    # Exactly swap C and D within generated, retaining both group masses.
    scores = {k: score.copy() for k in ("direct", *d.x)}
    scores["route_lift"][[2, 3]] = score[[3, 2]]
    assert max(o.preservation(menu.owner, d, scores).values()) < 1e-14
    target = np.array([D, E, B, A])
    active = np.array([True, True, True, False])
    truth = keys == target[menu.owner]
    ranks, within, points = grade.movements(
        menu, keys, target, truth, d, scores, active, np.arange(4), {"all": active}
    )
    np.testing.assert_allclose(ranks["direct"], [0.25, 0, 1 / 3])
    np.testing.assert_allclose(ranks["route_lift"], [0.5, 0, 1 / 3])
    np.testing.assert_allclose(within["route_lift"], [1, 0, 0.5])
    np.testing.assert_allclose(within["nomination_direct"], [0.5, 0, 1])
    assert points["changes"]["all"]["represented"] == 2
    assert points["changes"]["all"]["arms"]["route_lift"]["delta_nll"] == -1.0
    with pytest.raises(ValueError, match="ranking"):
        grade.movements(
            menu, keys, target, truth, d, scores, active, np.arange(4), {"all": active}, np.full((3, 25), "")
        )
    scores["route_lift"][2] += 1
    with pytest.raises(ValueError, match="mass"):
        o.preservation(menu.owner, d, scores)


def test_unavailable_slot_cannot_be_changed_even_if_mass_preserved():
    menu, d, _ = example(2)
    d.valid[0] = False
    base = np.arange(8, dtype=float)
    scores = {k: base.copy() for k in ("direct", *d.x)}
    scores["route_native"][:2] = base[1::-1]
    with pytest.raises(ValueError, match="mass"):
        o.preservation(menu.owner, d, scores)


def test_historical_parity_and_all_report_controls():
    menu, d, keys = example(60)
    owner = np.arange(len(menu.start))
    cells = dict(all=owner >= 0, v13_C1C2=owner < 30, c3=owner >= 30, v13_C3=owner % 2 == 0)
    target = np.array([A, B, C, D, E])[owner % 5]
    truth = keys == target[menu.owner]
    group = owner * 70
    axes = {"panel": owner % 3, "libraries": owner % 2}
    previous = {"fits": {}, "scores": {"v13cond": {}}}
    issued = {}
    for name, axis in axes.items():
        values, fits = choice_model.crossfit(menu, truth, group, axis, cells["all"], arms=("direct",))
        previous["fits"][name] = fits
        rr = values["direct"]
        key = "direct" if name == "panel" else "transfer_direct"
        previous["scores"]["v13cond"][key] = (
            0.85 * rr[cells["v13_C1C2"]].mean() + 0.15 * rr[cells["v13_C3"]].mean()
        )
        projected = np.concatenate(
            [
                menu.x["direct"][menu.owner == i] @ np.asarray(fits[str(label)]["weights"]["direct"][:16])
                for i, label in enumerate(axis)
            ]
        )
        issued["direct" if name == "panel" else "direct_library"] = system_grade.order(
            menu.start, keys, projected
        )
    reads = grade.judge(menu, keys, target, truth, d, group, cells, axes, cells["all"], previous, issued, {})
    assert reads["paired"]["n_families"] == 60
    assert reads["paired"]["contrasts"][grade.PRIMARY]["exact"]["ci95"]
    assert reads["within"]["contrasts"]["panel/route_lift - panel/route_direct"]["exact"]["simultaneous95"]
    json.dumps(reads, allow_nan=False)
    previous["fits"]["panel"]["0"]["weights"]["direct"][0] += 0.01
    with pytest.raises(ValueError, match="Direct fit"):
        o.nest(menu, truth, group, axes["panel"], axes["panel"], cells["all"], d, previous["fits"]["panel"])


def test_unapproved_source_refusal():
    with pytest.raises(ValueError, match="score release"):
        grade.run("x" * 64)
    print("fixture usage", usage.process())
