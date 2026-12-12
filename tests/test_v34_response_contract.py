"""Frozen Direct competition receipts. Small arrays stand in for all original stores."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from casmi.v34 import receipt as rec
from scripts.v33.response_contract_judge import _orient, direct_margins


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path, data):
    path.write_text(json.dumps(data))
    return _sha(path)


def _layout():
    return rec._Layout(
        np.array([0, 0, 2, 4, 5]),
        np.array([0, 2, 3, 4]),
        np.arange(4),
        np.array([[3, 1], [3, 1], [6, 2], [4, 7]]),
    )


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    def pin(name, value):
        monkeypatch.setattr(rec, name, value)

    def store(name):
        path = tmp_path / (name + "_20261211")
        path.mkdir()
        return path

    layout = _layout()
    for name, n in (("SCANS", 4), ("PEAKS", 5), ("DUELS", 3)):
        pin(name, n)
    direct = store("v34_transfer")
    files = {}
    for key, value in vars(layout).items():
        np.save(direct / (key + ".npy"), value)
        files[key + ".npy"] = _sha(direct / (key + ".npy"))

    # The judge also includes an object array which the handoff must never access.
    np.savez(direct / "judge.npz", sign=[-1, 1, -1], strict=[True, False, True], truth=np.array([{}], object))
    pin("JUDGE", _sha(direct / "judge.npz"))
    pin(
        "TRANSFER",
        _save(
            direct / "receipt.json",
            dict(
                schema="casmi.v34.transfer.v1",
                judge=rec.JUDGE,
                allow_promotion=False,
                scans=4,
                peaks=5,
                training="train",
                files=files,
            ),
        ),
    )
    pin("AUDIT", _save(direct / "forward.json", dict(source=rec.TRANSFER, forward=rec.FORWARD)))
    pin(
        "CLOSURE",
        _save(
            direct / "closure.json",
            dict(
                projection=rec.TRANSFER,
                audit=rec.AUDIT,
                valid=[0, 1],
                missing=1,
                resolved=1,
            ),
        ),
    )

    channels = dict(
        obs_channels=["test"], global_channels=["ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m"]
    )
    pin(
        "FIT_PHYSICS",
        _save(
            store("v34_physics") / "receipt.json",
            dict(
                inputs=dict(checkpoint=rec.FORWARD),
                response="train",
                **channels,
            ),
        ),
    )
    physics = store("v34_physics_transfer")
    global_terms = np.zeros((4, 2, 4), np.float32)
    global_terms[:, 0, 0] = [5, -2, 9, 1]
    global_terms[:, 1, 1] = 2
    np.save(physics / "global.npy", global_terms)
    pin(
        "PHYSICS",
        _save(
            physics / "receipt.json",
            dict(
                transfer=rec.TRANSFER,
                response=rec.TRANSFER,
                training=rec.FIT_PHYSICS,
                files={"global.npy": _sha(physics / "global.npy")},
                candidate_order="Ordered candidate columns of transfer rows.npy",
                allow_promotion=False,
                **channels,
            ),
        ),
    )

    raw = global_terms[:, 0, 0]
    pin(
        "WEIGHTS",
        _save(
            store("v34_model") / "receipt.json",
            dict(
                physics_sha256=rec.FIT_PHYSICS,
                files={k + ".pt": "pre-fit-" + k for k in rec.FRAGMENT},
            ),
        ),
    )
    final = store("v34_finals")
    learned = {k: np.array([0.0, 8.0, 4.0, -1.0], np.float32) for k in rec.FRAGMENT}
    np.savez(final / "signed.npz", forward=raw, observed=np.full(4, -2.0, np.float32), **learned)
    pin(
        "V34",
        _save(
            final / "receipt.json",
            dict(
                transfer=rec.TRANSFER,
                physics=rec.PHYSICS,
                model=rec.WEIGHTS,
                predictions=_sha(final / "signed.npz"),
            ),
        ),
    )

    correction = store("v34_issue_physical")
    pin("PACKAGE", _save(correction / "conditional.json", dict(scale=[1.0])))
    np.savez(
        correction / "signed.npz",
        raw=raw.astype(float),
        conditional=[3.0, 2.0, 9.0, 1.0],
        shared=[10.0, -5.0, -1.0, 0.0],
    )
    pin(
        "CALIBRATED",
        _save(
            correction / "receipt.json",
            dict(
                transfer=rec.TRANSFER,
                physics=rec.PHYSICS,
                model=rec.FIT,
                predictions=_sha(correction / "signed.npz"),
                package=rec.PACKAGE,
                convention=rec.SIGN,
                allow_promotion=False,
                signs_changed=0,
            ),
        ),
    )
    return tmp_path, tmp_path / "output"


def test_issuance_is_blind_and_judge_restores_orientation_only_after_verification(frozen, monkeypatch):
    root, out = frozen
    read = Path.read_bytes

    def no_judgment(path):
        assert path.name not in {"judge.npz", "forward.json", "closure.json"}
        return read(path)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", no_judgment)
        token = rec.issue(root, out, "shared-consensus")
        # Mean independently before taking signs. No rule on a per-scan agreement
        # basis would produce this first vote because neither individual agrees.
        np.testing.assert_array_equal(rec.verify(root, out, token, "shared-consensus"), [1.0, 0.0, 0.0])
    with pytest.raises(FileExistsError):
        rec.issue(root, out, "shared-consensus")
    with pytest.raises(ValueError, match="Unregistered"):
        rec.verify(root, out, token, "shared")

    values, selected = direct_margins(root, out, token, "shared-consensus")
    np.testing.assert_array_equal(values, [-1.0, 0.0, 0.0])
    np.testing.assert_array_equal(selected, [True, False, False])


@pytest.mark.parametrize("arm", rec.ARMS)
def test_graph_sign_and_empty_vote_semantics(frozen, arm):
    root, out = frozen
    result = rec.verify(root, out, rec.issue(root, out, arm), arm)
    assert result[0] == (
        4
        if arm in rec.FRAGMENT
        else {
            "shared-consensus": 1,
            "shared": 2.5,
            "raw": 1.5,
            "conditional": 2.5,
            "forward": 1.5,
            "observed": -2,
        }[arm]
    )


@pytest.mark.parametrize(
    "change", ["sign", "score", "geometry", "exclusions", "calibration", "issuer", "partial"]
)
def test_self_rehashed_decision_never_overrides_fixed_inputs(frozen, change):
    root, out = frozen
    rec.issue(root, out, "shared-consensus")
    path = out / "receipt.json"
    meta = json.loads(path.read_bytes())
    if change in ("score", "partial"):
        data = out / "decisions.npy"
        values = np.load(data, allow_pickle=False)
        np.save(data, -values if change == "score" else values[:-1])
        meta["decisions"] = _sha(data)
    elif change == "calibration":
        meta["producers"]["correction"]["calibration"]["conditional"] = "recalibrated"
    elif change == "issuer":
        meta["producers"]["v34"]["model"] = "v13"
    else:
        meta[change] = "different"
    with pytest.raises(ValueError, match="decision receipt"):
        rec.verify(root, out, _save(path, meta), "shared-consensus")


@pytest.mark.parametrize(
    "filename",
    [
        "v34_transfer_20261211/rows.npy",
        "v34_transfer_20261211/scan_ids.npy",
        "v34_transfer_20261211/duel_off.npy",
        "v34_finals_20261211/signed.npz",
        "v34_finals_20261211/receipt.json",
        "v34_physics_transfer_20261211/global.npy",
        "v34_issue_physical_20261211/conditional.json",
    ],
)
def test_changed_roster_or_predictions_fail_before_issue(frozen, filename):
    root, out = frozen
    (root / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed response input"):
        rec.issue(root, out, "shared-consensus")
    assert not out.exists()


def test_no_unregistered_producer_or_extra_label_file(frozen):
    root, out = frozen
    for arm in ("v13", "raw-masked-v33", "conditional.npy", None):
        with pytest.raises(ValueError, match="Unknown"):
            rec.issue(root, out, arm)
    token = rec.issue(root, out, "conditional")
    (out / "labels.json").touch()
    with pytest.raises(ValueError, match="side input"):
        rec.verify(root, out, token, "conditional")


def test_changed_forward_gate_cannot_be_omitted(frozen):
    root, out = frozen
    token = rec.issue(root, out, "full")
    (root / "v34_transfer_20261211/closure.json").write_text("{}")
    with pytest.raises(ValueError, match="changed response input"):
        direct_margins(root, out, token, "full")


def test_order_empty_scans_names_and_global_sign_are_independent_witnesses(frozen):
    root, _ = frozen
    layout, g, _ = rec._layout(root)
    with np.load(root / "v34_finals_20261211/signed.npz", allow_pickle=False) as data:
        values = dict(data)
    for overrides in (
        dict(forward=-values["forward"]),
        dict(full=np.ones(4, np.float32)),
        dict(teacher=values["full"]),
        dict(full=np.ones(4, np.float64)),
        dict(full=np.full(4, np.nan, np.float32)),
    ):
        with pytest.raises(ValueError):
            rec._check_scores(dict(values, **overrides), True, layout, g)


def test_distinct_neighbours_with_shared_scans_remain_disjoint():
    layout = _layout()
    replace(layout, scan_ids=np.array([0, 1, 1, 3])).check()
    reversed_pair = layout.rows.copy()
    reversed_pair[0] = reversed_pair[0, ::-1]
    for changes in (
        dict(rows=reversed_pair),
        dict(scan_ids=np.array([0, 0, 2, 3])),
        dict(off=np.array([0, 0, 2, 3, 52])),
        dict(duel_off=np.array([0, 2, 2, 4])),
        dict(scan_ids=np.array([0, 1, 1, 3]), off=np.array([0, 0, 2, 3, 6])),
    ):
        with pytest.raises(ValueError):
            replace(layout, **changes).check()


def test_no_exposure_override_or_half_sign():
    votes = np.array([2.0, -1.0, -1.0])
    exposed = np.array([True, False, True])
    sign = np.array([-1, 1, -1])
    scores, eligible = _orient(votes, sign, exposed, [0, 1])
    assert scores.tolist() == [-2, 0, 0]
    assert eligible.tolist() == [True, False, False]
    for bad in ([0, 0], [-1], [True], [3]):
        with pytest.raises(ValueError):
            _orient(votes, sign, exposed, bad)
    with pytest.raises(ValueError):
        _orient(votes, np.array([0, 1, 1]), exposed, [1])
