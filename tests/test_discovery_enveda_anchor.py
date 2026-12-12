import numpy as np
import pytest

from scripts.discovery import enveda_anchor as audit


def labels():
    return {
        "family": np.arange(3),
        "target": np.array([1, 0, 128]),
        "train_clear": np.ones(3, bool),
        "train_and_v13_clear": np.array([False, True, True]),
        "unindexed": np.array([False, False, True]),
        "enveda-180": np.ones(3, bool),
    }


def test_historical_contact_kept_and_signed_empty_positions():
    data = labels()
    cells = audit.masks(data, 3)
    assert tuple(x.sum() for x in cells.values()) == (3, 2, 1, 2, 1)
    for k, pos, bad in (
        ("family", 0, 1),
        ("target", 0, -1),
        ("target", 0, 129),
        ("target", 2, 1),
        ("train_clear", 0, False),
    ):
        changed = labels()
        changed[k][pos] = bad
        with pytest.raises(ValueError):
            audit.masks(changed, 3)


def test_rr_and_loss_keep_misses_and_ties():
    a = dict(
        rr=np.array([0.75, 0.5, 0.0]),
        within=np.array([1.0, 0.5, 0.0]),
        match=np.array([True, True, False]),
        first=np.array([0.5, 0.0, 0.0]),
        paid=np.array([1.0, 1.0, 0.0]),
    )
    b = {**a, "rr": np.array([1.0, 0.5, 0.0]), "first": np.array([1.0, 0.0, 0.0])}
    entries = dict(zip(audit.ARMS, (a, b), strict=True))
    ans = audit.compare(entries, np.arange(3), np.ones(3, bool), bootstrap=False)
    assert ans["delta"] == pytest.approx(0.25 / 3)
    assert ans["first_credit_gained"] == 0.5 and ans["retained"] == 2
    for v in ans["scores"].values():
        assert sum(v[k] for k in ("rr", "lost_absent", "lost_within", "lost_across")) == pytest.approx(1.0)
    b["match"] = np.ones(3, bool)
    with pytest.raises(ValueError):
        audit.compare(entries, np.arange(3), np.ones(3, bool), bootstrap=False)


def test_receipt_change_rejected(tmp_path):
    path = tmp_path / "counterfeit.json"
    path.write_text("{}")
    pin = audit.digest(path)
    assert audit.document(path, pin) == {}
    path.write_text("[]")
    with pytest.raises(ValueError):
        audit.document(path, pin)
