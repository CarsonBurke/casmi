"""Test the three-tape reader, control positions and orientation of exposure comparisons."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rival_gradient_grade as grade


def test_required_issuer_controls_and_proposal():
    old = dict.fromkeys(grade.issue.control.AXES, "shared") | dict(
        observations="original",
        bank="unchanged",
        inherited="OOF",
        readers={},
        fit=grade.issue.FIT,
        contract="old",
        issuer="signed",
    )
    new = dict(
        old,
        fit="replacement",
        control_fit=grade.issue.FIT,
        control_tape=grade.issue.TAPE,
        control_contract=old["contract"],
        control_issuer=old["issuer"],
        arms=list(grade.issue.NAMES),
        shape=[2, 88_171_434],
        latent=dict.fromkeys(grade.issue.NAMES, 1024),
        projections=dict.fromkeys(grade.issue.NAMES, "original"),
        allow_evaluation=False,
        allow_promotion=False,
    )
    grade.check_issuance(old, new)
    for field in (
        "fit",
        "control_tape",
        "control_fit",
        "bank",
        "inherited",
        "owners",
        "formula",
        "allow_evaluation",
        "arms",
    ):
        bad = dict(new, **{field: old["fit"] if field == "fit" else "invalid"})
        with pytest.raises(ValueError, match="controls"):
            grade.check_issuance(old, bad)


def test_lazy_rows_keep_correct_ordinal(tmp_path):
    expected = [3, 10, 11, 20, 21]
    sources = []
    for name, n, offset, ids in (("archived", 5, 0, [3]), ("prior", 4, 10, [0, 1]), ("trial", 2, 20, [0, 1])):
        path = tmp_path / name
        array = (np.arange(n, dtype="<f4") + offset)[:, None].repeat(2, axis=1)
        array.tofile(path)
        mmap = np.memmap(path, dtype="<f4", shape=array.shape, mode="r")
        sources.extend((mmap, i) for i in ids)
    rows = grade.Rows(tuple(sources))
    assert rows.shape == (5, 2)
    for _ in range(2):
        assert [row[0] for row in rows] == expected
        assert all(isinstance(row, np.memmap) for row in rows)


def test_all_three_previous_grade_columns_reproduced(tmp_path):
    order = np.arange(5 * 9 * 4, dtype=np.int32).reshape(5, 9, 4)
    counts = np.arange(2 * 9 * 5 * 2, dtype=np.int32).reshape(2, 9, 5, 2)
    ref = {"payload_shapes": {}}
    for k, data in (("order", order), ("counts", counts)):
        path = tmp_path / f"{k}.i32"
        data.tofile(path)
        ref[k] = grade.digest(path)
        ref["payload_shapes"][k] = list(data.shape)
    order[3:] += 17
    counts[:, :, 3:] += 3
    grade.verify_controls(tmp_path, ref, order, counts)
    for i in range(3):
        x = order.copy()
        x[i, 0, 0] += 1
        with pytest.raises(ValueError, match="order"):
            grade.verify_controls(tmp_path, ref, x, counts)
        y = counts.copy()
        y[1, 3, i, 0] += 5
        with pytest.raises(ValueError, match="count"):
            grade.verify_controls(tmp_path, ref, order, y)


def test_stable_arm_labels_and_family_deltas():
    family = np.repeat(np.arange(4), 4)
    means = np.array([0.11, 0.24, 0.32, 0.48, 0.56])
    values = np.broadcast_to(means[None, :, None], (len(family), 5, 1))
    result = grade.compare(family, values, ["rr25"], draws=32)["rr25"]
    assert len(result) == 10
    assert result["query - leaders"]["simultaneous95"] == pytest.approx([0.24, 0.24])
    assert result["centered - uniform"]["delta"] == pytest.approx(0.24)
    raw = grade.challenge_grade.summarize(grade.SLOTS, family, dict(rr25=values[:, :, 0]))
    control = dict(
        owners=len(family),
        families=4,
        scores={k: dict(rr25=x) for k, x in zip(grade.CONTROLS, means[:3], strict=True)},
    )
    c = grade.named(dict(all=deepcopy(raw)), dict(all=control))["all"]
    assert tuple(c["scores"]) == grade.ARMS
    assert c["matched"]["query - structure"]["rr25"]["delta"] == pytest.approx(0.45)
    control["scores"]["leaders"]["rr25"] = 0.54
    with pytest.raises(ValueError, match="parent outcomes"):
        grade.named(dict(all=raw), dict(all=control))


def test_exposure_loss_chain_and_projected_contrasts():
    groups = np.array([3, 3, 1, 4])
    row = grade.pressure.row(np.log([0.1, 0.3, 0.5, 0.1]), 1, groups)
    assert row[:3] == pytest.approx([-np.log(0.3), -np.log(0.4), -np.log(0.75)])
    assert row[7] == pytest.approx(0.40)
    values = np.broadcast_to(np.array(row), (8, 5, len(row))).copy()
    values[:, 4, 0] += np.repeat([1.0, -1.0], 4)
    families = np.repeat([1, 2], 4)
    result = grade.compare(families, values, grade.pressure.METRICS, grade.PRESSURE_PAIRS, draws=96)
    assert set(result["nll"]) == {
        "centered - uniform",
        "centered - leaders",
        "query - uniform",
        "query - leaders",
    }
    assert result["nll"]["query - uniform"]["simultaneous95"] == pytest.approx([-1, 1])
    assert grade.summaries(values)["centered"]["leaders"] == pytest.approx(0.40)


def test_singleton_and_multiple_fit_roles_follow_full_composition():
    receiver = SimpleNamespace(
        group=np.array([1, 1, 2, 0, 2]),
        formula=np.array([[4, 2], [1, 5], [5, 1]]),
    )
    fitted = SimpleNamespace(
        group=np.array([0, 1, 0]),
        formula=np.array([[5, 1], [1, 5]]),
    )
    extra = np.array([1, 0, 1, 0, 0], bool)
    roles = grade.support_masks(receiver, fitted, np.ones(5, int), extra)
    np.testing.assert_array_equal(roles["multiple"], [0, 0, 1, 0, 1])
    np.testing.assert_array_equal(roles["one"], [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(roles["one_extra"], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(roles["multiple_extra"], [0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="impossible head"):
        grade.support_masks(receiver, fitted, np.ones(5, int), ~extra)
