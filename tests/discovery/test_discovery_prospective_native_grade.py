from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import prospective_native_grade as g


def test_disposition_upper_bound_distinguishes_native_error_from_direction_error():
    # In the second row no scale wins against both peers.
    z = np.array([[0.0, 2, -1], [0.0, 2, -1], [0.0, 1, 4]])
    native = np.array([[0.0, 4, 0], [0.0, 3, -4], [0.0, 3, -4]])
    terms = dict(native=native, fingerprint=native, learned=native * 0, physical=z - native)
    valid = np.ones_like(native, dtype=bool)
    report = g.diagnose.response(z, terms, valid, valid, np.zeros(3, np.int64), np.arange(9).reshape(3, 3))
    assert report["scales"]["native"]["within_positive"] == 1
    assert report["contrasts"]["top_two"]["n"] == 2
    assert report["contrasts"]["top_two"]["native"]["loses_conflict"] == 2
    assert report["contrasts"]["behind"]["n"] == 3


def test_conditional_credit_skips_absent_answers_and_charge_suffix_requires_no_hand_repair():
    menu = SimpleNamespace(
        sid=np.array([[21, 22, 23], [9, -1, -1]]), groups=np.array([[4, 1, 4], [1, -1, -1]])
    )
    scores = np.array([[0.0, 999, 1], [8, 0, 0]])
    assert np.allclose(g.nll(menu, np.array([0, 3]), scores), [np.log(1 + np.exp(1))])


def test_opaque_issuance_must_be_authenticated_before_any_analysis(tmp_path):
    with pytest.raises(ValueError, match="invalid development roster"):
        g.load("test")
    f = tmp_path / "proof"
    f.write_text("{}")
    with pytest.raises(ValueError, match="unconfirmed"):
        g.check(f, "0" * 64)


def test_raw_composition_alignment_to_serialized_calibration_report():
    import json

    tape = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    bank = SimpleNamespace(
        search=SimpleNamespace(routes=SimpleNamespace(group=np.array([9]))), sid=np.array([4, 7])
    )
    layout = SimpleNamespace(
        slot=np.arange(0, 10, 2),
        starts=np.zeros(4, np.int64),
        ends=np.full(4, 2),
        owner=np.arange(4),
        routes=np.zeros(4, np.int64),
    )
    labels = SimpleNamespace(
        cells={"offered": np.ones(4, bool)},
        positions=[[0], [2], [4], [7]],
        offered=[[4], [4], [4], [7]],
        groups=[[9]] * 4,
        known=np.full(4, 9),
        family=np.arange(4),
    )
    previous = g.control.standalone(tape.reshape(4, 2), np.array([0, 0, 0, 1]), np.full(4, 2), np.arange(4))
    report = g.diagnose.known_group(
        (bank, layout, tape, None), labels, {"control": json.loads(json.dumps(previous))}
    )
    assert report["matched"]["control"]["all"]["moments"]["first"] == [0.75, 0.75]
