"""Synthetic rosters and packages only. Never read the real role rows."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest

from scripts.discovery import panel_allowlist as public
from scripts.discovery import panel_allowlist_export as private

SOURCE = dict(metadata_sha256=public.METADATA_SHA, structures_sha256=public.STRUCTURES_SHA)


def _fixture():
    return pl.DataFrame(
        dict(
            scan=[0, 1, 2, 3, 4, 5, 9, 10],
            mol_id=[10, 10, 11, 12, 13, 13, 14, 15],
            family=[1, 1, 1, 2, 3, 3, 4, 3],
            copy_root=[51, 52, 52, 53, 54, 55, 56, 57],
            missing=[False, False, False, True, False, False, False, True],
        ),
        schema_overrides={"scan": pl.UInt32, "mol_id": pl.UInt32},
    )


def _partition(frame):
    return private.partition(frame, np.array([0, 3]), 1)


def _encode(fit):
    return fit.to_numpy(order="c").astype("<u4").tobytes()


@pytest.fixture
def approved(monkeypatch, tmp_path):
    _, fit = _partition(_fixture())
    raw = _encode(fit)
    monkeypatch.setattr(public, "ROOT", tmp_path / "test")
    monkeypatch.setattr(public, "SCANS", len(fit))
    monkeypatch.setattr(public, "OWNERS", 3)
    monkeypatch.setattr(public, "PAIRS_SHA", hashlib.sha256(raw).hexdigest())
    private.publish(raw)
    return raw


def test_partition_and_bytes_only_contain_fit(approved):
    roles, fit = _partition(_fixture())
    assert roles["primary"]["quarantine"]["owners"] == 1
    assert roles["primary"]["held"]["scans"] == 3
    assert fit.rows() == [(4, 13), (5, 13), (9, 14), (10, 15)]
    private.publish(approved)
    package = public.Allowlist()
    np.testing.assert_array_equal(package.pairs, fit.to_numpy())
    assert set(p.name for p in public.ROOT.iterdir()) == {public.RECEIPT, public.PAIRS}
    meta = json.loads((public.ROOT / public.RECEIPT).read_bytes())
    assert set(meta) == {
        "schema",
        "plan_sha256",
        "metadata",
        "structures",
        "train",
        "allow_evaluation",
        "allow_promotion",
    }
    assert meta["train"]["columns"] == ["scan", "mol_id"]
    assert not meta["allow_evaluation"] and not meta["allow_promotion"]
    with pytest.raises(ValueError):
        package.pairs.flags.writeable = True
    package.require_pairs(np.array([10, 4, 4]), np.array([15, 13, 13]), **SOURCE)


@pytest.mark.parametrize("field,idx", [("scan", 1), ("copy_root", 2), ("family", 5), ("mol_id", 5)])
def test_commitment_includes_nonrepresentatives_and_quarantine(field, idx):
    frame = _fixture()
    proof, _ = _partition(frame)
    frame[idx, field] = 100
    changed, _ = _partition(frame)
    with pytest.raises(ValueError, match="manifest changed"):
        private.plan.signature(changed, private.plan.signature(proof))


def test_invalid_copy_or_stratum_is_rejected():
    frame = _fixture()
    frame[5, "copy_root"] = 52
    with pytest.raises(ValueError, match="recording leaks to fit"):
        _partition(frame)
    frame = _fixture()
    frame[3, "missing"] = False
    with pytest.raises(ValueError, match="stratum"):
        _partition(frame)


@pytest.mark.parametrize(
    "scans,owners",
    [
        ([0], [10]),
        ([1], [10]),
        ([2], [11]),
        ([3], [12]),
        ([7], [13]),
        ([20], [13]),
        ([4], [14]),
        ([4, 9], [14, 13]),
        ([4, 9], [13]),
        ([4, 9], [13, 15]),
        ([], []),
        ([4.0], [13]),
        ([4], [13.0]),
        ([-1], [13]),
        ([2**32 + 4], [13]),
        ([4], [2**32 + 13]),
        ([[4]], [[13]]),
        ([True], [13]),
        ([4], [None]),
    ],
)
def test_held_relatives_outside_scans_and_reassigned_owners_rejected(approved, scans, owners):
    with pytest.raises(ValueError):
        public.Allowlist().require_pairs(np.asarray(scans), np.asarray(owners), **SOURCE)


@pytest.mark.parametrize("field", list(SOURCE))
def test_source_fingerprint_required(approved, field):
    with pytest.raises(ValueError, match="namespace"):
        public.Allowlist().require_pairs(np.array([4]), np.array([13]), **(SOURCE | {field: "x"}))


@pytest.mark.parametrize(
    "tamper", ["resigned", "extra", "missing", "reordered", "modified_receipt", "truncated"]
)
def test_do_not_overwrite_or_trust_adjacent_replacement(approved, tamper):
    path = public.ROOT / public.PAIRS
    receipt = public.ROOT / public.RECEIPT
    if tamper == "resigned":
        altered = approved[:-1] + b"x"
        path.write_bytes(altered)
        receipt.write_bytes(
            receipt.read_bytes().replace(
                public.PAIRS_SHA.encode(), hashlib.sha256(altered).hexdigest().encode()
            )
        )
    elif tamper == "extra":
        (public.ROOT / "excluded").touch()
    elif tamper == "missing":
        receipt.unlink()
    elif tamper == "reordered":
        path.write_bytes(approved[8:] + approved[:8])
    elif tamper == "modified_receipt":
        receipt.write_bytes(receipt.read_bytes() + b" ")
    elif tamper == "truncated":
        path.write_bytes(approved[:-1])
    with pytest.raises(ValueError):
        private.publish(approved)
    with pytest.raises(ValueError):
        public.Allowlist()


def test_bound_bytes_still_require_unique_scans(monkeypatch, approved):
    dup = approved[:8] + approved[:8] + approved[16:]
    monkeypatch.setattr(public, "PAIRS_SHA", hashlib.sha256(dup).hexdigest())
    (public.ROOT / public.PAIRS).write_bytes(dup)
    (public.ROOT / public.RECEIPT).write_bytes(public._receipt())
    with pytest.raises(ValueError, match="repeated"):
        public.Allowlist()


def test_cannot_publish_unapproved_bytes(approved):
    with pytest.raises(ValueError, match="unapproved"):
        private.publish(approved[::-1])


def test_changed_code_aborts_before_any_training_input(monkeypatch):
    monkeypatch.setattr(private.receipt, "file_digest", lambda path: {"sha256": "bad"})
    with pytest.raises(ValueError, match="manifest changed"):
        private.contract()
