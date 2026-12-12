"""Compact competitions have no implicit identity or answered-only filtering."""

import numpy as np
import pytest

from scripts.discovery import generated_competition_fit as fit


def test_noncolliding_skeletons_never_require_canonicalization(monkeypatch):
    seen = []
    target = "A" * 14
    repeated = "B" * 14
    skel = dict(a=1, b=1, c=2, d=2, e=3)
    labels = {"a": target, "b": target, "c": repeated, "d": repeated}

    def keys(names, workers):
        seen.extend(names)
        return np.asarray([labels[n] for n in names], dtype="S14")

    monkeypatch.setattr(fit.chem, "skeletons", lambda names, workers: np.asarray([skel[s] for s in names]))
    monkeypatch.setattr(fit.chem, "metric_keys", keys)
    tags = fit.canonical([["b", "c", "d", "e"], ["a"]], ["a", "e"], [target, "E" * 14])
    assert tags == [[target, repeated, repeated, None], [None]]
    assert seen == ["a", "b", "c", "d"]


def test_collision_must_resolve_to_correct_target(monkeypatch):
    monkeypatch.setattr(fit.chem, "skeletons", lambda names, workers: np.ones(len(names), dtype=np.uint64))
    monkeypatch.setattr(fit.chem, "metric_keys", lambda names, workers: np.asarray([b"B" * 14, b"C" * 14]))
    with pytest.raises(ValueError, match="target canonical mismatch"):
        fit.canonical([["b"]], ["a"], ["A" * 14])
    monkeypatch.setattr(fit.chem, "metric_keys", lambda names, workers: np.asarray([b"A" * 14, b""]))
    with pytest.raises(ValueError, match="unresolved metric key"):
        fit.canonical([["b"]], ["a"], ["A" * 14])


def test_alias_only_competition_is_never_used_as_a_training_choice():
    plain = {5: np.zeros((2, 44)), 2: np.zeros((1, 44)), 7: np.zeros((3, 44))}
    proposed = {7: np.zeros((1, 44)), 2: np.zeros((2, 44)), 5: np.zeros((6, 44))}
    assert fit.matched(plain, proposed) == ([5], [2, 5])


def test_priced_null_slots_are_retained():
    graphs = {"a": (b"single", b""), "b": (b"single", b""), "x": (b"other", b"")}
    rows = [[None, "a", "b"] + [None] * 22, ["b", "x"] + [None] * 23, [None] * 25]
    names, prior = fit.model.menu(rows, graphs)
    scores = {graphs[s][0]: w for s, w in zip(names, np.exp(prior), strict=True)}
    assert scores == pytest.approx({b"single": 1.5, b"other": 0.5})


def test_geometry_control_has_no_mass_path():
    cases = []
    for i in range(2):
        case = np.zeros((2, 44))
        case[0, i] = 1
        case[0, -1] = 2
        cases.append(case)
    beta, stats = fit.fit(cases, geometry=True)
    assert not beta[:40].any()
    assert beta[-1] > 0 and stats["owners"] == 2
    assert cases[0][0, 0] == 1.0


def test_formula_charge_and_hydrogens_survive_projection():
    from scripts.discovery.generated_competition_read import formula

    def code(atoms):
        labels = [e | (h << 4) | ((q + 16) << 8) for e, h, q in atoms]
        return np.array([len(labels), *labels], "<u4").tobytes()

    ethanol = [(0, 3, 0), (0, 2, 0), (3, 1, 0)]
    ether = [(3, 0, 0), (0, 3, 0), (0, 3, 0)]
    assert formula(code(ethanol)) == formula(code(ether))
    assert formula(code(ether)) != formula(code([(3, 0, 1), *ether[1:]]))
    assert formula(code(ether)) != formula(code([(3, 1, 0), *ether[1:]]))


def test_post_lock_insertion_preserves_zero_raw_and_replaces_aliases_once():
    from scripts.discovery.generated_competition_read import read_one

    raw = np.zeros((25, 4))
    score = read_one(
        [str(i) for i in range(25)],
        np.arange(25),
        raw,
        [None] * 25,
        np.ones(25, bool),
        "T",
        "target",
        np.zeros(4),
    )
    assert all(v["rr"] == 0 for v in score["raw"].values())
    assert set(score["conditional"]) == set(fit.model.MODELS)
    assert all(v["hit"] == pytest.approx(25 / 26) for v in score["conditional"].values())
    aliases = read_one(
        ["a", "b", "c"],
        [5.0, 4.0, 1.0],
        np.zeros((3, 4)),
        ["target", "target", None],
        np.ones(3, bool),
        "T",
        "target",
        np.zeros(4),
    )
    assert aliases["raw"]["graph"]["rr"] == 1
    assert aliases["conditional"]["generated"]["rr"] == 0.75


def test_common_shift_and_imputed_alias_order_do_not_change_conditional_rr():
    from scripts.discovery.generated_competition_read import policies

    x = np.arange(48, dtype=float).reshape(-1, 4)
    assert np.array_equal(policies(None, x)["measured"], policies(None, x + 1000)["measured"])
    assert np.array_equal(
        policies(np.ones(len(x)), x)["joint_geometry"], 1 + 0.5 * (x[:, -1] - np.median(x[:, -1]))
    )


def test_no_self_or_sibling_spectrum_or_reused_donor():
    from scripts.discovery.generated_competition_wrong import assignment

    mz = np.array([[100, 0], [101, 0], [102, 0], [103, 0], [0, 100]])
    groups = np.array([3, 3, 17, 22, 3])
    i, j = assignment(mz, groups)
    assert sorted(i) == sorted(j) == list(range(4))
    assert (groups[i] != groups[j]).all()


def test_wrong_assignment_minimizes_precursor_gap():
    from scripts.discovery.generated_competition_wrong import assignment

    mass = np.array([[400, 398], [410, 408], [700, 698], [702, 700]])
    i, j = assignment(mass, np.arange(4))
    assert i.tolist() == [0, 1, 2, 3]
    assert j.tolist() == [1, 0, 3, 2]


def test_linked_bootstrap_connects_families_through_shared_observations():
    from scripts.discovery.generated_competition_wrong import components

    family = np.array([3, 3, 6, 7, 29, 33])
    linked = components(family, np.arange(6), np.array([2, 3, 0, 1, 5, 4]))
    assert len(set(linked[:4])) == 1 and linked[-1] == linked[-2] != linked[0]
