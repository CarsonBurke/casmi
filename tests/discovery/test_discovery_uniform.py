"""Counterfactual spelling must not change a candidate's input memory or its audience."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from test_discovery_density_oracle import _fixture, _oracle
from test_discovery_density_oracle import writer as writer
from test_v33_live_writer import bundle as bundle

from scripts.discovery import uniform as u
from scripts.discovery.density_inputs import Inputs


def _fixture_pair(w):
    arrays = _fixture(w, False)
    # The first drawing, the fifth and the last are the same formula
    # but use two owners. One supported slot abstains from the new read.
    tokens = arrays["tokens"].copy()
    for idx, s in ((0, "COC"), (4, "CCO"), (len(tokens) - 1, "CCO")):
        tok = w.vocab.encode(s)
        assert np.count_nonzero(tokens[idx]) == len(tok)
        tokens[idx, : len(tok)] = tok
    tokens[2] = 0
    length = np.count_nonzero(tokens, axis=1)
    changed = (length > 0) & (tokens != arrays["tokens"]).any(1)
    assert changed.sum() == 3
    return arrays, tokens, length, changed


def _original(w, a):
    import torch

    with torch.inference_mode():
        base = _oracle(w, a)
    return {k: v.astype(np.float32) if k != "length" else v for k, v in base.items()}


@pytest.mark.parametrize(("groups", "pairs"), [(1, 1), (2, 3), (128, 96)])
def test_pair_matches_separate_uncropped_teacher_logits_for_two_owners(writer, groups, pairs):
    a, tokens, length, diff = _fixture_pair(writer)
    base = _original(writer, a)
    old, new = u._pair(writer.model, a, tokens, length, diff, base, group_batch=groups, pair_batch=pairs)
    alternate = _original(
        writer, {**a, "tokens": tokens, "length": length, "index": np.where(length, a["index"], -1)}
    )
    for key in (*u.CONDITIONS, "length"):
        reference = base[key].copy()
        reference[length == 0] = 0 if key == "length" else np.nan
        np.testing.assert_allclose(old[key], reference, atol=1.0e-5, rtol=0)
        np.testing.assert_allclose(new[key], alternate[key], atol=1.0e-5, rtol=0)
        np.testing.assert_array_equal(old[key][~diff], new[key][~diff])
    assert not np.allclose(old["native"][diff], new["native"][diff])
    with pytest.raises(ValueError, match="unpaired"):
        u._pair(writer.model, a, tokens, length, np.zeros_like(diff), base)


def test_binding_support_and_frame(writer, monkeypatch):
    d = u.density
    a, tokens, length, diff = _fixture_pair(writer)
    owner = np.arange(len(tokens), dtype=np.int64)
    monkeypatch.setitem(d.PROJECTION, "owner", hashlib.sha256(owner).hexdigest())
    monkeypatch.setattr(u, "N", len(tokens))
    f = np.where(length[:, None], a["formula"][a["index"]], 0).astype(np.int16)
    data = Inputs(owner, f, tokens, length, d.SLOTS, d.ROSTER)
    np.testing.assert_array_equal(u._validate(a, data, writer.cfg), diff)
    for bad in (
        replace(data, owner=owner[::-1].copy()),
        replace(data, formula=f + 1),
        replace(data, slot_sha="invalid"),
        replace(data, tokens=np.roll(tokens, 1, axis=1)),
        replace(data, length=length + 1),
    ):
        with pytest.raises(ValueError):
            u._validate(a, bad, writer.cfg)


def test_time_and_memory_plan_skips_unchanged_groups():
    a = dict(index=np.array([0, 1, 3, 1, 2, -1]), length=np.array([9, 99, 61, 16, 35, 0]))
    edited = np.array([False, True, False, True, True, False])
    other = np.array([9, 89, 61, 18, 35, 0])
    blocks = list(u._paired_rows(a, other, edited, group_batch=2, pair_batch=2))
    np.testing.assert_array_equal(blocks[0][0], [1, 2])
    assert len(blocks) == 1 and len(blocks[0][1]) == 2
    for (rows, local, width), expected in zip(blocks[0][1], [35, 99], strict=True):
        np.testing.assert_array_equal(a["index"][rows], blocks[0][0][local])
        assert width == expected


def test_tamper_and_unsupported_slots(tmp_path, monkeypatch):
    n = 3
    monkeypatch.setattr(u, "ROOT", tmp_path)
    monkeypatch.setattr(u, "N", n)
    scores = np.array([[np.nan, np.nan], [-2, -2], [-2, -3]], np.float32)
    t = {
        "length": np.array([[0, 0], [4, 4], [3, 4]]),
        "different": np.array([False, False, True]),
        **{k: scores.copy() for k in u.CONDITIONS},
    }
    path = tmp_path / "paired.npz"
    np.savez(path, **t)
    pin = u.density._publish(
        tmp_path / "receipt.json",
        dict(**u._binding(), stats=dict(represented=2, different=1), scores=u.file_digest(path)["sha256"]),
    )
    old, new = u.load(pin)
    assert new["native"][2] < old["native"][2]
    assert u.changed(pin).sum() == 1
    with pytest.raises(ValueError, match="changed"):
        u.load("0" * 64)
    with pytest.raises(ValueError, match="unmatched"):
        u._unpack({**t, "length": np.array([[0, 0], [0, 4], [3, 4]])}, n)
    t["native"][1, 0] = -1
    with pytest.raises(ValueError, match="native"):
        u._unpack(t, n)
    np.savez(path, **t)
    with pytest.raises(ValueError, match="changed"):
        u.load(pin)
