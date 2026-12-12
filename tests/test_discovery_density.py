"""Issuer and input guards on synthetic data. The independent logits oracle lives separately."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import density as d


def test_memory_and_decoder_plan_ignores_invalid_and_keeps_owners_separate():
    data = SimpleNamespace(
        owner=np.array([0, 0, 0, 1, 1, 0, 2]),
        formula=np.array([[1, 2], [3, 4], [1, 2], [1, 2], [1, 2], [0, 0], [4, 5]], np.int16),
        length=np.array([8, 6, 13, 4, 8, 0, 16]),
        tokens=None,
    )
    grouped = d._groups(data)
    assert grouped["index"].tolist() == [0, 1, 0, 2, 2, -1, 3]
    changed = np.array([True, True, False, False])
    seen = []
    for edited, ids, blocks in d._plan(grouped["index"], data.length, changed, 2, 2):
        assert (changed[ids] == edited).all()
        for rows, address, width in blocks:
            assert len(rows) <= 2
            assert np.array_equal(ids[address], grouped["index"][rows])
            assert data.length[rows].max() == width
            assert np.all(np.diff(data.length[rows]) >= 0)
            seen.extend(rows)
    assert sorted(seen) == [0, 1, 2, 3, 4, 6]
    with pytest.raises(ValueError, match="unused"):
        list(d._plan(grouped["index"], data.length, np.r_[changed, True], 1, 1))


def test_scan_response_additions_are_the_only_legal_changes():
    before = np.array([[[0, 0.2], [0, 0]], [[0.3, 0], [0, 0]]], np.float32)
    after = before.copy()
    after[0, 0, 0] = 0.4
    np.testing.assert_array_equal(d._response_change(before, after), [1, 0])
    for x in (-1, np.nan, np.inf, 0.4, 0):
        after[0, 0, 1] = x
        with pytest.raises(ValueError, match="non-additive"):
            d._response_change(before, after)
    with pytest.raises(ValueError, match="layout"):
        d._response_change(before, after[:1])


def _outputs(n):
    length = np.full(n, 2, dtype=np.int64)
    length[0] = 0
    return dict(length=length, **{k: np.where(length, -1, np.nan).astype(np.float32) for k in d.CONDITIONS})


@pytest.mark.parametrize("v", [np.inf, -np.inf, np.nan, 1.0])
def test_impossible_or_unavailable_likelihoods_are_not_zero_filled(v):
    out = _outputs(4)
    out["native"][2] = v
    with pytest.raises(ValueError, match="native"):
        d._check(out, 4)
    out["native"][2] = -2.0
    out["repaired"][0] = 0.0
    with pytest.raises(ValueError, match="repaired"):
        d._check(out, 4)


def test_rejects_substituted_score_stream_or_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    np.savez(tmp_path / "scores.npz", **_outputs(34615))
    meta = dict(
        schema="casmi.discovery.density.v1",
        **d._binding(),
        scores=d.file_digest(tmp_path / "scores.npz")["sha256"],
    )
    release = tmp_path / "receipt.json"
    pin = d._publish(release, meta)
    assert d.load(pin)["length"].sum() == 2 * 34614
    with pytest.raises(ValueError, match="changed"):
        d.load("f" * 64)
    (tmp_path / "scores.npz").write_bytes(b"different")
    with pytest.raises(ValueError, match="changed"):
        d.load(pin)
    meta["allow_promotion"] = True
    with pytest.raises(ValueError, match="binding"):
        d.load(d._publish(release, meta))


def test_preparation_rejects_changed_hypothesis_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "PREP", tmp_path)
    a = tmp_path / "formula.npy"
    np.save(a, np.array([1, 2, 3]))
    pin = d._publish(
        tmp_path / "prep.json",
        dict(
            schema="casmi.discovery.density.input.v1", binding=d._binding(), files={a.name: d.file_digest(a)}
        ),
    )
    arrays, _ = d._validated_inputs(pin)
    np.testing.assert_array_equal(arrays["formula"], [1, 2, 3])
    np.save(a, np.array([1, 3, 2]))
    with pytest.raises(ValueError, match="payload"):
        d._validated_inputs(pin)
