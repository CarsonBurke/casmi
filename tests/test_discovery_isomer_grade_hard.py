"""Immutable arm order, no duplicate score axes, reproducible old subset."""

import hashlib
import io
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import isomer_grade_hard as lab
from scripts.discovery import isomer_grade_hard_issue as hard


def models():
    return {
        k: hard.isomer.Isomer("catalogue", width=12, hidden=8, channels=(4, 4, 4, 4), heads=2)
        for k in hard.ARMS
    }


def test_arms_are_two_catalogue_models(monkeypatch):
    state = {k: m.state_dict() for k, m in models().items()}

    def load(raw):
        b = io.BytesIO()
        torch.save(raw, b)
        payload = b.getvalue()
        return hard.load_models(payload, hashlib.sha256(payload).hexdigest(), "cpu")

    fake = partial(hard.isomer.Isomer, width=12, hidden=8, channels=(4, 4, 4, 4), heads=2)
    monkeypatch.setattr(hard.isomer, "Isomer", fake)
    loaded = load(state)
    slot = hard.slots(loaded)
    assert tuple(slot.values()) == tuple(loaded.values())
    for a, b in zip(hard.first.ARMS, hard.ARMS, strict=True):
        assert slot[a].policy == "catalogue" and slot[a] is loaded[b]
    with pytest.raises(ValueError, match="order"):
        load(dict(reversed(list(state.items()))))
    loaded["hard"].policy = "contrast"
    with pytest.raises(ValueError, match="architecture"):
        hard.slots(loaded)
    state["hard"]["prior"][2] = torch.nan
    with pytest.raises(ValueError, match="architecture"):
        load(state)


def fixture():
    bank = SimpleNamespace(
        group=np.array([0, 0, 1, 1]), off=np.array([0, 3, 6]), rep_start=np.array([41, 77])
    )
    layout = lab.prior.stream.Layout(bank.group, bank.off)
    c = SimpleNamespace(
        bank=bank,
        layout=layout,
        answers=np.array([0, 1, 5, -1]),
        keys=np.array(list("abcd")),
        family=np.array([1, 1, 3, 4]),
        edges=lab.prior.Edges(
            np.array([0.7, 0.8, 0.99, -1.0]), np.arange(3), np.array([1, 3, 7]), np.array([0.7, 0.8, 0.99])
        ),
    )
    scores = np.array([np.tile([1, 0, 0.5], 4), np.tile([1, 1, 0.5], 4)], np.float32)
    raw = lab.outcomes(c, scores)
    c.counts, c.uniform = raw.counts, raw.null
    return c, raw, scores


def test_held_eligibility_and_reference_hashes(monkeypatch):
    c, raw, scores = fixture()
    monkeypatch.setattr(lab, "baseline", lambda c: raw)
    arms = hard.ARMS
    eligible = np.array([False, True, True, False])
    pairs = (("stratified", "catalogue"), ("hard", "contrast"))
    out, r = lab.evaluate(c, scores, arms, pairs, eligible=eligible)
    assert r["cells"]["eligible_close"]["owners"] == r["cells"]["eligible_very_close"]["owners"] == 2
    assert r["cells"]["complement"]["matches"] == 1
    assert r["cells"]["very_close"]["paired"]["hard - contrast"]["near"]["bootstrap95"] == [0.0, 0.0]
    np.testing.assert_array_equal(out, raw.order)
    # Reconstruct the archive proof for original controls plus the two new scores.
    lab.verify(c, raw, r)
    with pytest.raises(ValueError, match="orders"):
        lab.verify(c, raw, dict(r, counts="mismatched"))
    with pytest.raises(ValueError, match="eligible"):
        lab.evaluate(c, scores, arms, pairs, eligible=eligible[:-1])
    scores[0, 2] = np.nan
    with pytest.raises(ValueError, match="score axis"):
        lab.outcomes(c, scores)
