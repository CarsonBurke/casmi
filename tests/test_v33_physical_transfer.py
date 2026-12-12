import numpy as np
import pytest

from scripts.v33 import physical_transfer as transfer


def example():
    raw = np.array([0.0, 0.201, -3.2])
    issued = {"raw": raw, "conditional": 0.7 * raw, "shared": 0.6 * raw}
    reference = {name: issued[k].copy() for k, name in transfer.ARMS.items()}
    return issued, reference


def test_swapping_requires_opposite_signs():
    issued, reference = example()
    assert transfer.compare(issued, reference, 1) == dict.fromkeys(transfer.ARMS, 0.0)
    flip = {k: -v for k, v in reference.items()}
    assert transfer.compare(issued, flip, -1) == dict.fromkeys(transfer.ARMS, 0.0)
    with pytest.raises(ValueError, match="sign or tie"):
        transfer.compare(issued, flip, 1)


def test_ties_and_raw_values_are_exact():
    issued, reference = example()
    issued["conditional"][0] = 1e-14
    with pytest.raises(ValueError, match="sign or tie"):
        transfer.compare(issued, reference, 1)
    issued["conditional"][0] = 0
    issued["raw"][1] += 1e-14
    with pytest.raises(ValueError, match="margin mismatch"):
        transfer.compare(issued, reference, 1)


def test_deployment_margins_reject_invalid_data():
    issued, reference = example()
    for bad in (np.array([0.0, 0.2, np.inf]), np.ones((3, 1)), np.ones(3, dtype=int)):
        with pytest.raises(ValueError, match="bad shape or values"):
            transfer.compare(dict(issued, shared=bad), reference, 1)
    with pytest.raises(ValueError, match="unknown arms"):
        transfer.compare(dict(issued, extra=issued["raw"]), reference, 1)


def test_issuer_binds_models_orientation_and_producer(monkeypatch):
    info = dict(
        schema="casmi.v34.issue-physical.v1",
        predictions="signed",
        transfer=transfer.VOTES_SHA,
        physics=transfer.PHYSICAL_SHA,
        model=transfer.local.MODEL_SHA,
        convention="column0-minus-column1",
        arms=list(transfer.ARMS),
        signs_changed=0,
        allow_promotion=False,
        code="a",
        issuer="b",
        package="c",
    )
    checks = {}
    monkeypatch.setattr(transfer, "checked", lambda p, d: checks.update({p.name: d}))
    transfer.verify_receipt(info, "signed")
    assert checks == {"issue_physical.py": "a", "issue_physical_verify.py": "b", "conditional.json": "c"}
    for key in ("predictions", "physics", "transfer", "model", "convention", "arms", "allow_promotion"):
        with pytest.raises(ValueError, match="unbound issuer"):
            transfer.verify_receipt({**info, key: "other"}, "signed")


def test_deployment_transitions_keep_ties_and_count_no_effect():
    truth = np.array([True, False, False, True, False, False])
    pairs = np.array([[0, 0, 1], [1, 2, 3], [2, 4, 5]])
    prior = np.array([0, -1, 1])
    corrected = np.array([-1, 0, -1])
    assert transfer.transitions(truth, pairs, prior, corrected) == {
        "defend": {"added": 1, "removed": 0},
        "recover": {"added": 0, "removed": 1},
        "neither": {"added": 1, "removed": 0},
    }
    with pytest.raises(ValueError, match="two truths"):
        transfer.transitions(~truth, pairs, prior, corrected)
