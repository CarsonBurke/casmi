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
