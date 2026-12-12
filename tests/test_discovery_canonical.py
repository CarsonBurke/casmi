"""Triple comparisons are valid only within the same question, support and arithmetic."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_density_oracle import writer as writer
from test_discovery_uniform import _fixture_pair, _original
from test_v33_live_writer import bundle as bundle

from scripts.discovery import canonical as c


def _input(tokens):
    return SimpleNamespace(tokens=tokens, length=np.count_nonzero(tokens, axis=1))


@pytest.mark.parametrize(("groups", "batch"), [(1, 1), (2, 3), (128, 64)])
def test_all_equality_patterns_and_direct_logits(writer, groups, batch):
    a, second, _, _ = _fixture_pair(writer)
    third = a["tokens"].copy()
    third[0] = a["tokens"][5]  # Three different sequences
    third[4] = second[4]  # B=C
    third[7] = a["tokens"][0]  # A=B
    third[1] = 0  # Unavailable only on C
    plan = c._plan(a, _input(second), _input(third), group_batch=groups, batch=batch)
    stats = plan[-1]
    assert (stats["represented"], stats["sequences"], stats["reused"]) == (7, 9, 3)
    assert stats["targets"] == 9 * 4 * 3
    tape = c._score(writer.model, a, plan, _original(writer, a))
    triples, diff = c._unpack(tape, len(second))
    np.testing.assert_array_equal(diff[[0, 1, 2, 4, 7, -1]], [[1, 1], [0, 0], [0, 0], [1, 0], [1, 1], [0, 1]])
    valid = plan[3][:, 0] > 0
    for tokens, arm in zip((a["tokens"], second, third), triples, strict=True):
        length = np.where(valid, np.count_nonzero(tokens, axis=1), 0)
        exact = _original(
            writer, {**a, "tokens": tokens, "length": length, "index": np.where(valid, a["index"], -1)}
        )
        for k in (*c.CONDITIONS, "length"):
            np.testing.assert_allclose(arm[k], exact[k], rtol=0, atol=1e-5)


def test_equal_inputs_require_no_reads(writer):
    a, *_ = _fixture_pair(writer)
    other = _input(a["tokens"])
    plan = c._plan(a, other, other)
    assert not plan[1] and plan[-1]["targets"] == 0
    base = _original(writer, a)
    tape = c._score(writer.model, a, plan, base)
    triples, diff = c._unpack(tape, len(other.tokens))
    assert not diff.any()
    for arm in triples:
        np.testing.assert_array_equal(arm["native"], base["native"])


def test_rejects_bad_references_support_and_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "N", 3)
    monkeypatch.setattr(c, "_binding", lambda: {"allow_promotion": False})
    scores = np.array([[np.nan] * 3, [-3, -3, -2], [-1, -2, -3]], np.float32)
    tape = dict(
        length=np.array([[0, 0, 0], [4, 4, 3], [4, 2, 3]]),
        gather=np.array([[0, 0, 0], [0, 0, 2], [0, 1, 2]]),
        **{k: scores.copy() for k in c.CONDITIONS},
    )
    path = tmp_path / "triples.npz"
    np.savez(path, **tape)
    meta = dict(
        **c._binding(),
        scores=c.file_digest(path)["sha256"],
        stats=dict(represented=2, canonical_vs_original=2, canonical_vs_uniform=2),
    )
    pin = c.density._publish(tmp_path / "receipt.json", meta)
    np.testing.assert_array_equal(c.load(pin)[2]["free"], scores[:, 2])
    assert c.changed(pin).sum() == 4
    for k, i, j, val in (
        ("length", 0, 1, 2),
        ("gather", 1, 2, 1),
        ("gather", 0, 2, 2),
        ("free", 1, 1, -50),
        ("native", 2, 1, np.inf),
    ):
        altered = tape[k].copy()
        altered[i, j] = val
        with pytest.raises(ValueError):
            c._unpack({**tape, k: altered}, 3)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        c.load(pin)
