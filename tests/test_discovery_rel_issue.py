"""Candidate ordering, native addresses, immutable release scope and miss semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_issue as issue
from scripts.discovery.refit_model_catalogue import Layout


def sample():
    bank = SimpleNamespace(
        owners=np.array([8, 9, 20], np.uint32),
        group=np.array([1, 0, 1]),
        rep_start=np.array([3, 100]),
        off=np.array([0, 2, 7]),
        bits=np.broadcast_to(np.arange(1, 8, dtype=np.uint8)[:, None], (7, 1152)),
        sha256="a" * 64,
    )
    z = np.array([0.0, 4.0, 4.0, 6.0, 4.0, -3.0, -4.0, 0.1, 1.0, 4.0, 0.0, -1.0], np.float32)
    return bank, Layout(bank.group, bank.off), z


def test_tie_exact_cutoff_and_signed_padding():
    bank, layout, z = sample()
    ids, scores = issue.select(z, bank, layout, depth=3)
    assert ids.tolist() == [[103, 101, 102], [3, 4, -1], [102, 101, 100]]
    assert np.array_equal(scores, np.array([[6.0, 4.0, 4.0], [-3.0, -4.0, 0.0], [4.0, 1.0, 0.1]], np.float32))
    issue.validate(bank.owners, ids, scores, bank, depth=3)
    lazy = issue.Packed(bank, ids)
    assert lazy.shape == (3, 3, 1152)
    assert lazy[0][:, 0].tolist() == [6, 4, 5]
    assert lazy[np.array([2, 1])][:, :, 0].tolist() == [[5, 4, 3], [1, 2, 0]]


def test_rowwise_selection_matches_stable_order():
    rng = np.random.default_rng(42)
    for n in (1, 7, 127, 128, 129, 2**14):
        for values in (rng.normal(size=n), rng.integers(-1, 3, n), np.zeros(n)):
            row = values.astype(np.float32)
            assert np.array_equal(issue.top(row, 128), np.argsort(-row, kind="stable")[:128])


@pytest.mark.parametrize("bad", ["dupe", "group", "order", "padding", "nonfinite", "swapOwners"])
def test_invalid_menu(bad):
    bank, layout, z = sample()
    ids, scores = issue.select(z, bank, layout, depth=3)
    owners = bank.owners.copy()
    if bad == "dupe":
        ids[0, 2] = ids[0, 0]
    if bad == "group":
        ids[0, 0] = ids[1, 0]
    if bad == "order":
        ids[0, 1:] = ids[0, 1:][::-1]
    if bad == "padding":
        scores[1, 2] = -4.0
    if bad == "nonfinite":
        scores[1, 0] = -np.inf
    if bad == "swapOwners":
        owners = owners[::-1]
    with pytest.raises(ValueError):
        issue.validate(owners, ids, scores, bank, depth=3)


def test_nonfinite_outside_first_positions():
    bank, layout, z = sample()
    z[-1] = np.nan
    with pytest.raises(ValueError):
        issue.select(z, bank, layout, depth=1)


def test_binding_immutable_and_role_isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bank, layout, z = sample()
    monkeypatch.setattr(issue, "POPULATION", {"fit": (3, 12, 12), "receiver": (3, 12, 12)})
    h, j = "1" * 64, "2" * 64
    proof = issue.binding("fit", bank, layout, h, j)
    sid, scores = issue.select(z, bank, layout)
    scope = SimpleNamespace(report=lambda: {})
    pin = issue.publish(proof, bank, sid, scores, scope)
    loaded = issue._open("fit", pin, bank, layout, h, j)
    assert np.array_equal(loaded.sid, sid) and not loaded.sid.flags.writeable
    with pytest.raises(ValueError):
        issue.publish(proof, bank, sid, scores, scope)
    with pytest.raises(ValueError):
        issue._open("fit", pin, bank, layout, j, h)
    (issue.ROOT / "fit").rename(issue.ROOT / "receiver")
    with pytest.raises(ValueError):
        issue._open("receiver", pin, bank, layout, h, j)
    (issue.ROOT / "receiver").rename(issue.ROOT / "fit")
    scores[0, 0] += 1
    scores.tofile(issue.ROOT / "fit" / "scores")
    with pytest.raises(ValueError):
        issue._open("fit", pin, bank, layout, h, j)


def test_indexed_pruned_and_missing_have_one_miss_event():
    from scripts.discovery import rel_issue_grade as grade

    bank, layout, z = sample()
    ids, _ = issue.select(z, bank, layout, depth=3)
    target = grade.identify(ids, bank, np.array([3, -1, 6]))
    assert target.tolist() == [1, 3, 3]
    with pytest.raises(ValueError):
        grade.identify(ids, bank, np.array([1, -1, 6]))
    with pytest.raises(ValueError):
        grade.identify(ids, bank, np.array([3, -2, 6]))


def test_attachment_rejects_reordered_candidates(monkeypatch):
    from dataclasses import replace

    from scripts.discovery import rel_issue_grade as grade

    bank, layout, z = sample()
    ids, scores = issue.select(z, bank, layout, depth=3)
    menu = issue.Menu("receiver", "a" * 64, bank.owners, ids, scores, issue.Packed(bank, ids))
    monkeypatch.setattr(issue, "load_receiver", lambda: menu)
    assert grade._authenticate(menu) is bank
    with pytest.raises(ValueError):
        grade._authenticate(replace(menu, sid=ids[::-1]))
    with pytest.raises(ValueError):
        grade._authenticate(replace(menu, scores=scores + 1.0))
