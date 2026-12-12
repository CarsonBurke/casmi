"""Falsifiers for a signed, fixed-menu, two-owner assignment test."""

import json

import numpy as np
import pytest

from scripts.discovery import reciprocal_grade as judge


def tape(keys="ABC,BAC"):
    menus = keys.split(",")
    slots = np.cumsum([0] + list(map(len, menus)))
    owner = np.repeat(np.arange(len(menus)), np.diff(slots))
    key = np.array(list("".join(menus)))
    rows = [(i, s) for i, o in enumerate(owner) for j, s in enumerate(slots[:-1]) if o != j]
    idx, peer = np.array(rows).T
    formula = np.zeros((len(key), 16), np.int16)
    formula[:, :2] = [2, 6]
    data = dict(slot=idx, peer=peer, formula=formula, length=np.full((len(rows), 2), 5, np.int64))
    # In both menus, A is more popular. For the native model a calibration offset
    # overwhelms the weaker B response but is exactly explained by P.
    priors = np.array([-3, -9, -6, -5], np.float32)
    p = priors[[ord(k) - ord("A") for k in key[idx]]]
    response = np.where(
        np.array([ord(x) for x in key[idx]])[:, None] - 65 == np.column_stack([owner[idx], owner[peer]]),
        2.0,
        -2.0,
    ).astype(np.float32)
    data["prior"] = np.broadcast_to(p[:, None, None], (len(rows), 2, 2)).copy()
    data["free"] = np.stack([-7 - response, -7 + response], axis=1)
    data["native"] = np.stack([p[:, None] - response, p[:, None] + response], axis=1)
    return owner, key, data


def run(fixture=None, truth="AB", formula=None, family=None, active=None):
    if fixture is None:
        fixture = tape()
    n = len(truth)
    panel = judge.prepare(*fixture)
    result = judge.evaluate(
        panel,
        np.array(list(truth)),
        formula if formula is not None else ["C2H6"] * n,
        np.asarray(family) if family is not None else np.arange(n),
        np.arange(n) % 2 == 1,
        np.asarray(active) if active is not None else np.ones(n, bool),
    )
    json.dumps(result, allow_nan=False)
    return result


def test_exchange_decomposes_invariant_prior_and_retains_marginal_harm():
    result = run()
    doc = result["joint"]
    assert doc["components"] == doc["pairs"] == 1
    assert "ci95" not in doc
    assert doc["mean"]["uniform_native_assignment"] == 1
    assert doc["mean"]["uniform_native_both"] == 0
    assert doc["mean"]["uniform_native_direction"] == 0.5
    assert doc["mean"]["original_native_assignment"] == 0
    assert doc["mean"]["uniform_prior_assignment"] == 0.5
    assert doc["counts"]["uniform_prior"]["tied"] == 1
    native = doc["counts"]["uniform_native"]
    assert native["median_exchange"] == 4
    assert native["median_absolute_intercept"] == 6
    assert native["same_winner_correct_assignment"] == 1
    assert doc["counts"]["uniform_native_lift"]["both"] == 1
    assert doc["counts"]["uniform_native_lift"]["median_exchange"] == 4
    assert doc["changes"]["uniform_native_lift - uniform_native"]["both"] == dict(gains=1, losses=0)
    assert doc["strata"]["mixed"]["pairs"] == 1


def test_directional_control_holds_the_answer_and_its_rivals_fixed():
    result = run()["auc"]
    local = result["local"]
    assert local["rivals"] == 4 and result["neither_answer"]["rivals"] == result["shared"]["rivals"] == 2
    assert local["mean"]["uniform_free_own"] == 1
    # The other truth wins after swapping bundles. The common decoy ties.
    assert local["mean"]["uniform_free_swap"] == 0.25
    assert local["mean"]["uniform_free_drop"] == 0.75
    assert local["mean"]["uniform_prior_drop"] == 0
    assert result["shared"]["mean"]["uniform_free_drop"] == 0.5


def test_directional_requires_two_rival_sets_and_does_not_impute_chance():
    result = run(tape("AC,B"))
    assert result["auc"]["local"]["empty_directions"] == 1
    assert result["auc"]["local"]["pairs"] == 0
    assert "mean" not in result["auc"]["local"]
    assert result["joint"]["pairs"] == 1
    result = run(tape("AC,BD"))
    assert result["auc"]["neither_answer"]["pairs"] == 1
    assert result["auc"]["shared"]["pairs"] == 0


def test_directional_ties_do_not_count_as_strict_both():
    fixture = tape()
    fixture[2]["native"][:] = -2
    doc = run(fixture)["joint"]
    assert doc["mean"]["uniform_native_assignment"] == doc["mean"]["uniform_native_direction"] == 0.5
    assert doc["counts"]["uniform_native"]["directional_tie"] == 1
    assert doc["mean"]["uniform_native_both"] == 0


def test_retention_and_support_losses_have_distinct_denominators():
    result = run(tape("AC,BD"), truth="AB", formula=["H6C2", "C2H4"])
    assert result["support"]["proposed"] == 1
    assert result["support"]["wrong_or_unknown_composition"] == 1
    assert result["support"]["same_formula_opportunities"] == 0
    assert result["support"]["qualified"] == 0
    assert "joint" not in result
    result = run(tape("AC,BD"), truth="AD", formula=["H6C2", "C2H6"])
    assert result["support"]["qualified"] == 1
    result = run(tape("AC,D"))
    assert result["support"]["missing_answer"] == 1
    assert result["support"]["at_truth_by_matched_sides"] == [0, 1, 0]
    assert result["support"]["same_formula_opportunities"] == 1
    assert result["support"]["both_retained"] == 0
    owner, keys, raw = tape()
    raw["length"][0] = 0
    for k in judge.SOURCES:
        raw[k][0] = np.nan
    result = run((owner, keys, raw))
    assert result["support"]["both_exact_original"] == 1
    assert result["support"]["lost_to_serialization"] == 1
    assert result["support"]["qualified"] == 0


def test_triples_share_one_component_and_filter_both_endpoints():
    fixture = tape("ABC,BCA,CAB")
    result = run(fixture, truth="ABC")
    assert result["joint"]["pairs"] == 3
    assert result["joint"]["components"] == result["joint"]["formulas"] == 1
    assert result["support"]["participating_owners"] == 3
    assert run(fixture, truth="ABC", active=[False, True, True])["joint"]["pairs"] == 1
    with pytest.raises(ValueError, match="split family"):
        run(fixture, truth="ABC", family=[6, 6, 7], active=[False, True, True])
    for key, value in fixture[2].items():
        if key != "formula":
            fixture[2][key] = value[::-1]
    assert run(fixture, truth="ABC") == result


@pytest.mark.parametrize("field", ["slot", "peer", "prior", "length", "native", "formula", "key"])
def test_changed_geometry_and_inconsistent_controls_fail_closed(field):
    owner, key, raw = tape()
    if field == "key":
        key[1] = key[0]
    elif field == "formula":
        raw["formula"][0, 1] += 1
    elif field == "native":
        raw["native"][0, 1, 0] = np.nan
    elif field == "prior":
        raw["prior"][0, 1, 1] -= 1
    elif field == "length":
        raw["length"][0, 1] = 0
    else:
        raw[field][0] += 1
    with pytest.raises(ValueError):
        judge.prepare(owner, key, raw)


def test_only_the_lowest_original_peer_is_permitted_and_no_edge_can_disappear():
    owner, keys, raw = tape()
    raw["peer"][:3] = 4
    with pytest.raises(ValueError, match="swap graph"):
        judge.prepare(owner, keys, raw)
    owner, keys, raw = tape()
    for key, value in raw.items():
        if key != "formula":
            raw[key] = value[:-1]
    with pytest.raises(ValueError, match="swap graph"):
        judge.prepare(owner, keys, raw)


def test_component_bootstrap_transitive_and_pair_weighted():
    endpoints = [(1, 2), (3, 4), (2, 3)] + [(i, i) for i in range(5, 24)]
    groups = judge.components(endpoints)
    assert list(groups[:3]) == [0, 0, 0]
    assert len(set(groups)) == 20
    x = (groups == 0).astype(float)
    result = judge.estimates(dict(a=x, b=x + 1), groups)
    assert result["mean"]["a"] == 3 / 22
    np.testing.assert_allclose(np.array(result["ci95"]["a"]) + 1, result["ci95"]["b"])
    assert "ci95" not in judge.estimates(dict(a=x[:-1]), groups[:-1])


def test_reject_wrong_receipt_before_opening_any_path():
    with pytest.raises(ValueError, match="unregistered"):
        judge.load_panel("0" * 64)
