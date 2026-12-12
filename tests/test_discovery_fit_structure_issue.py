"""The replacement scorer is sealed independently from the inherited FIT release."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import fit_structure_issue as issue
from scripts.discovery import fit_structure_issue_grade as grade
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_catalogue import Layout


def fixture():
    bank = SimpleNamespace(
        owners=np.array([8, 11, 19], np.uint32),
        group=np.array([1, 0, 1]),
        rep_start=np.array([3, 100]),
        off=np.array([0, 2, 132]),
        sha256="a" * 64,
        bits=np.broadcast_to(np.arange(132, dtype=np.uint8)[:, None], (132, 1152)),
    )
    z = np.r_[np.ones(130), -1.0, -3.0, np.linspace(1, -1, 130)].astype(np.float32)
    layout = Layout(bank.group, bank.off)
    return bank, layout, z


@pytest.mark.parametrize("bad", ["score", "cutoff", "none"])
def test_rank_check_including_earlier_physical_ties(bad):
    bank, layout, z = fixture()
    sid, values = rel_issue.select(z, bank, layout)
    if bad == "score":
        values[1, 1] += 1
    elif bad == "cutoff":
        sid[0, -1] += 1
    else:
        issue.boundary(bank, layout, z, sid, values)
        return
    with pytest.raises(ValueError, match="omitted"):
        issue.boundary(bank, layout, z, sid, values)


def test_tape_hash_cannot_be_reused_with_changed_scores(tmp_path):
    _, _, z = fixture()
    root = tmp_path / "tape"
    spec = dict(shape=[1, len(z)], fit="f" * 64, support="b" * 64)
    scope = SimpleNamespace(report=lambda: {})
    pin = issue.observed_issue.publish(root, torch.from_numpy(z[None]), dict(binding=spec), scope)
    np.testing.assert_array_equal(issue.core.kernel.open_prices(root, pin, spec)[0], z)
    with pytest.raises(ValueError):
        issue.core.kernel.open_prices(root, pin, dict(spec, fit="e" * 64))
    z[::-1].tofile(root / "scores.f32")
    with pytest.raises(ValueError, match="mismatch"):
        issue.core.kernel.open_prices(root, pin, spec)


def test_menu_identity_signed_immutable_and_guarded_before_labels(tmp_path, monkeypatch):
    bank, layout, z = fixture()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rel_issue, "POPULATION", {"fit": (3, len(z), 258)})
    monkeypatch.setattr(issue.rel_bank, "open_bank", lambda: (bank, layout))
    sid, scores = rel_issue.select(z, bank, layout)
    h, t = "a" * 64, "b" * 64
    spec = issue.menu_binding(bank, layout, h, t)
    scope = SimpleNamespace(report=lambda: {})
    issue.ROOT.mkdir(parents=True)
    pin = issue.observed_issue_rank.publish(
        issue.ROOT / "fit", spec, dict(owners=bank.owners, sid=sid, scores=scores), {}, scope
    )
    menu = issue._open(h, t, pin)
    np.testing.assert_array_equal(menu.scores, scores)
    np.testing.assert_array_equal(menu.sid, sid)
    assert menu.role == "fit"
    assert menu.bits[1][0, 0] == 0
    for arr in (menu.sid, menu.scores, menu.owners):
        with pytest.raises(ValueError):
            arr.flags.writeable = True
    with pytest.raises(ValueError, match="lineage"):
        issue._open(t, h, pin)
    monkeypatch.setattr(issue, "load_fit", lambda: menu)
    assert grade._authenticate(menu) is bank
    for changed in (
        replace(menu, role="receiver"),
        replace(menu, sha256=h),
        replace(menu, sid=sid[::-1]),
        replace(menu, scores=scores[::-1]),
    ):
        with pytest.raises(ValueError):
            grade.attach(changed)
    path = issue.ROOT / "fit" / "menu.npz"
    path.write_bytes(path.read_bytes()[::-1])
    with pytest.raises(ValueError):
        issue._open(h, t, pin)


def test_bounded_credit_matches_original_judge_with_outside_and_ties():
    bank, layout, z = fixture()
    sid, scores = rel_issue.select(z, bank, layout)
    menu = rel_issue.Menu("fit", "a" * 64, bank.owners, sid, scores, rel_issue.Packed(bank, sid))
    label = SimpleNamespace(
        target=np.array([7, 128, 0]),
        family=np.array([1, 2, 2]),
        indexed=np.array([True, False, True]),
        sha256="f" * 64,
    )
    summary = grade.rel_issue_grade.assess(menu, label)
    value = grade.credits(menu, label)
    np.testing.assert_allclose(value.mean(0), [summary[k] for k in ("reach", "first", "paid", "rr")])
    assert value[1].sum() == 0
    summary = grade.comparison(value, value, label.family, np.ones(3, bool))
    assert summary["families"] == 2 and summary["simultaneous95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="few families"):
        grade.comparison(value, value, label.family, label.family == 2)


def test_descriptive_contrasts_require_within_composition_overlap():
    # The last formula has only sampled answers so has zero weight.
    group = np.array([0, 0, 1, 1, 2, 2, 3])
    indexed = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    touched = np.array([1, 0, 0, 1, 1, 1, 0], bool)
    diff = np.array([0.1, 0.2, 0.3, 0.1, 0.7, 0.9, 0])
    summary = grade.matched(group, indexed, touched, diff)
    assert summary["owners"] == 4
    assert summary["sampled"] == summary["groups"] == 2
    assert summary["delta"] == pytest.approx(-0.15)
    bank, layout, z = fixture()
    sid, scores = rel_issue.select(z, bank, layout)
    values = grade.margin(SimpleNamespace(scores=scores, sid=sid), np.array([0, 1, 128]))
    np.testing.assert_allclose(values, [0, -2, np.nan])
