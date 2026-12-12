"""Independent dense oracle over tiny ragged rows for the streaming consensus judge."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import round_diversity as rd


def case():
    group = np.array([1, 0, 1, 2, 0])
    bank = SimpleNamespace(group=group, rep_start=np.array([0, 55, 90]))
    layout = rd.prior.stream.Layout(group, np.array([0, 4, 56, 84]))
    answers = np.array([4, 2, 5, -1, 0])
    targets = answers - layout.starts
    good = np.flatnonzero(answers >= 0)
    rival = (targets[good] + 1) % np.diff(layout.scores)[good] + layout.scores[good]
    confidence = np.array([0.67, 0.82, 0.83, 0.67])
    best = np.full(5, -1.0)
    best[good] = confidence
    edges = rd.prior.Edges(best, good, rival, confidence)
    c = SimpleNamespace(answers=answers, bank=bank, layout=layout, keys=np.arange(5), edges=edges)
    scores = np.random.default_rng(38199).normal(size=(7, layout.scores[-1])).astype(np.float32)
    scores[:, :50] = np.linspace(0.99998, 1.00002, 50, dtype=np.float32)
    scores[:, layout.scores[2] : layout.scores[3]] = 0
    # Ties at rank 25 must receive expected credit even when the slate has >25 ties.
    slots = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    return c, scores, slots


def test_stream_matches_dense_controls_and_means():
    c, scores, slots = case()
    one = rd.reduce(c, scores, slots, block=2)
    many = rd.reduce(c, scores, slots, block=9999)
    for x, y in zip(one, many, strict=True):
        np.testing.assert_array_equal(x, y)
    full = np.stack(
        [
            *scores,
            *[
                scores[[rd.ARMS.index(a) for a in mix]].mean(0, dtype=np.float64).astype(np.float32)
                for mix in rd.MIXES.values()
            ],
        ]
    )
    counts, observed, near, restricted = one
    nearest, lim = rd.prior.rivals(c.layout, c.answers, full, c.edges)
    np.testing.assert_array_equal(observed, full[:, slots].transpose(1, 2, 0))
    np.testing.assert_array_equal(near, nearest)
    np.testing.assert_array_equal(restricted, lim)
    for i, row in enumerate(full):
        ref, _, _ = rd.grade.ranks(c, row, np.arange(len(c.keys)))
        np.testing.assert_array_equal(counts[:, i], ref[0])
    assert np.all(counts[3, :, 0] == 25) and np.all(counts[2, :, 1] == 51)


def test_rejects_bad_coordinates_and_nonfinite_values():
    c, scores, slots = case()
    with pytest.raises(ValueError, match="axis"):
        rd.reduce(c, scores[:-1], slots)
    with pytest.raises(ValueError, match="axis"):
        rd.reduce(c, scores, slots - 10)
    scores[0, -1] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        rd.reduce(c, scores, slots)
    c.answers[0] = 999
    with pytest.raises(ValueError, match="axis"):
        rd.reduce(c, scores, slots)


def test_consensus_can_win_without_any_member_winning():
    n = len(rd.ARMS)
    first = np.eye(n)
    rr = first + (1 - first) * 0.5
    table = rd.complement({"first": first, "rr25": rr})
    assert table["by_mix"]["all"]["new_first"] == 1
    assert table["by_mix"]["all"]["lost_first"] == 7
    assert table["only_interactions"] == 2
    assert table["only_ordinary"] == 5
    assert all(v == 1 for v in table["sole_correct"].values())
    assert table["strict_error_overlap"][0][1] == n - 2


def test_family_intervals_and_standalone_drift():
    x = np.random.default_rng(33).random((40, len(rd.ARMS)))
    family = np.arange(40) % 20
    report = rd.summarize(family, dict(rr=x), draws=128)
    assert len(report["paired"]) == 15
    matched = report["paired"]["core - pair"]["rr"]
    assert matched["delta"] == pytest.approx(np.mean(x[:, 7] - x[:, 1]))
    bands = rd.grade.judge.bootstrap(family, (x[:, 7] - x[:, 1])[:, None], draws=128)
    np.testing.assert_allclose(matched["bootstrap95"], bands[0])
    rd.audit_cells({"all": report}, {"all": report})
    with pytest.raises(ValueError, match="drift"):
        rd.audit_cells({"all": report}, {"all": rd.summarize(family, dict(rr=x + 0.01), draws=128)})


def test_sparse_access_rejects_unknown_address_and_permits_repeats():
    view = rd.SparseView(np.array([0, 3, 6]), np.array([0.4, 0.1, 0.7]))
    np.testing.assert_array_equal(view[np.array([[3, 6], [0, 3]])], [[0.1, 0.7], [0.4, 0.1]])
    for k in (-1, 1, 7):
        with pytest.raises(ValueError, match="unregistered"):
            view[np.array([k])]


def test_stream_rejects_wrong_diagnostic_address():
    c, scores, slots = case()
    c.edges.slot[0] = scores.shape[1]
    with pytest.raises(ValueError, match="diagnostic slot"):
        rd.reduce(c, scores, slots)
