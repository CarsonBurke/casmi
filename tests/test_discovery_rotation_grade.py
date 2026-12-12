"""Changing a matched control, sign or reference file must not be silent."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rotation_grade as grade
from scripts.discovery import rotation_grade_issue as issue

ARMS = ("catalogue", "pair", "rot_catalogue", "rot_pair")


@pytest.mark.parametrize(
    "arms",
    [
        ("catalogue", "rot_unknown"),
        ("catalogue", "pair", "rot_catalogue"),
        ("catalogue", "pair", "rot_local"),
        ("catalogue", "rot_pair"),
        ("catalogue", "pair", "rot_pair", "rot_pair"),
    ],
)
def test_missing_or_duplicate_controls(arms):
    with pytest.raises(ValueError, match="menu"):
        grade.comparisons(arms)


def test_replay_requires_both_compact_orders_and_counts(tmp_path):
    data = grade.lab.data
    original, matched = grade.comparisons(ARMS)
    assert matched == (("rot_catalogue", "catalogue"), ("rot_pair", "pair"))
    ref = dict(arms=grade.lab.ARMS, payload_shapes={})
    order = np.arange(7 * 3 * 25, dtype=np.int32).reshape(7, 3, 25)
    counts = np.arange(2 * 3 * 7 * 2, dtype=np.int32).reshape(2, 3, 7, 2)
    for key, array in (("order", order), ("counts", counts)):
        array.tofile(tmp_path / (key + ".i32"))
        ref["payload_shapes"][key] = list(array.shape)
        ref[key] = data.sha(array)
    grade.verify_arrays(tmp_path, ref, original, order[:4], counts[:, :, :4])
    with pytest.raises(ValueError, match="ranking"):
        grade.verify_arrays(tmp_path, ref, original, order[:4], counts[:, :, [1, 0, 2, 3]])
    counts[0, 0, 6, 0] = 7
    counts.tofile(tmp_path / "counts.i32")
    with pytest.raises(ValueError, match="payload"):
        grade.verify_arrays(tmp_path, ref, original, order[:4], counts[:, :, :4])


def test_signed_matched_change_and_reciprocal_components():
    _, paired = grade.comparisons(ARMS)
    family = np.array([[0, 1], [2, 1], [4, 5], [6, 5]])
    owners = np.arange(8).reshape(4, 2)
    slots = np.zeros((4, 4, 4), np.float32)
    slots[0] = 1
    slots[2] = np.array([-1, 2, 2, -1])
    subsets = {"close": np.ones(4, bool), "matched": np.array([True, False, True, True])}
    cells = grade.lab.reciprocal(ARMS, slots, family, owners, subsets)
    grade.pair_comparisons(ARMS, paired, cells, slots, family, subsets)
    grade.check_matches(paired, cells)
    value = cells["close"]["matched"]
    assert value["rot_pair - pair"]["both"]["delta"] == -1
    assert value["rot_catalogue - catalogue"]["both"]["delta"] == 1
    assert cells["close"]["components"] == 2
    value["rot_pair - pair"]["both"]["delta"] += 1
    with pytest.raises(ValueError, match="drift"):
        grade.check_matches(paired, cells)


def test_multi_tape_owner_grade_and_nearest(tmp_path):
    lab = grade.lab
    base, paired = grade.comparisons(ARMS)
    bank = SimpleNamespace(group=np.array([0, 0, 1, 0, 1, 1]), rep_start=np.array([30, 50]))
    layout = lab.prior.stream.Layout(bank.group, np.array([0, 4, 8]))
    c = SimpleNamespace(
        bank=bank,
        layout=layout,
        answers=np.array([0, 1, 4, -1, 5, 6]),
        keys=np.array(list("abcdef")),
        family=np.arange(6),
    )
    support = np.flatnonzero(c.answers >= 0)
    local = c.answers[support] - layout.starts[support]
    best = np.array([0.7, 0.7, 0.8, -1.0, 0.9, 0.95])
    c.edges = lab.prior.Edges(best, support, layout.scores[support] + ((local + 1) % 4), best[support])
    old = np.tile([1.0, 2.0, 3.0, 4.0], 6).astype(np.float32)
    fixed = np.stack((old, -old))
    changed = np.stack((-old, old))
    tapes = []
    for j, array in enumerate((fixed, changed)):
        path = tmp_path / f"tape{j}"
        array.tofile(path)
        tapes.append(np.memmap(path, mode="r", dtype="<f4", shape=array.shape))
    scores = issue.Rows(*tapes, (0, 1))
    _, counts, null, nearest, restricted, _ = lab.reduce_rows(c, ARMS, scores, np.arange(8).reshape(4, 2))
    cells = lab.owner_cells(c, ARMS, counts, null, nearest, restricted)
    grade.owner_comparisons(c, ARMS, paired, cells, counts, null, nearest, restricted)
    grade.check_matches(paired, cells)
    table = cells["all"]["matched"]
    diff = table["rot_pair - pair"]["rr25"]
    assert diff["delta"] == -table["rot_catalogue - catalogue"]["rr25"]["delta"]
    assert diff["delta"] < 0 and len(diff["simultaneous95"]) == 2
    grade.verify_cells(cells, cells, base)
    with pytest.raises(ValueError, match="strata"):
        grade.verify_cells(cells, {"all": cells["all"]}, base)
