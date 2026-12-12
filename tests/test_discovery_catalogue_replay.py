"""A second file identity must prove exactly the original ordered content."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import catalogue_replay as replay
from scripts.discovery import catalogue_replay_issue as publisher
from scripts.discovery import refit_catalogue as source
from scripts.discovery import refit_catalogue_build as builder


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive, root = Path("archive"), Path("replay")
    archive.mkdir()
    monkeypatch.setattr(source, "ROOT", archive)
    monkeypatch.setattr(publisher, "ROOT", root)
    monkeypatch.setattr(replay, "ROOT", root)
    layout = dict(
        owners=np.array([7, 8, 9], "<u4"),
        group=np.array([1, 1, 0], "<i8"),
        formula=np.array([[1, 2], [2, 1]], "<i2"),
        off=np.array([0, 1, 3], "<i8"),
        rep_start=np.array([3, 6], "<i8"),
    )
    np.savez(archive / "layout.npz", **layout)
    monkeypatch.setattr(source, "SHAPES", {k: (v.dtype.str, v.shape) for k, v in layout.items()})
    monkeypatch.setattr(source, "ROWS", 3)
    header = dict(
        assignments=builder.sha(archive / "layout.npz"),
        schema="casmi.discovery.refit-catalogue.v1",
        producer=publisher.PUBLISHER,
        plan=source.refit_structure.PLAN,
        structure=source.refit_structure.RECEIPT_SHA,
        fold=0,
        dimensions=[3, 1152],
        channels=list(source.refit_structure.CHANNELS),
        catalogue=source.MANIFEST,
        isomer_meta=source.META,
        allow_evaluation=False,
        allow_promotion=False,
    )

    def emit(path, axes):
        for k, row in layout.items():
            np.testing.assert_array_equal(axes[k], row)
        path.write_bytes(bytes(range(128)) * 27)
        path.chmod(0o400)
        st = path.stat()
        return dict(
            dev=st.st_dev,
            ino=st.st_ino,
            ctime=st.st_ctime_ns,
            mtime=st.st_mtime_ns,
            sha256=builder.sha(path),
            bytes=st.st_size,
            source_columns=["one"],
            source_bytes=123,
        )

    pinned = emit(archive / "bits.u8", layout)
    (archive / "bits.u8").unlink()
    proof = builder._record(archive / "receipt.json", dict(header=header, bits=pinned))
    monkeypatch.setattr(source, "RECEIPT_SHA", proof)
    monkeypatch.setattr(builder, "_stream", emit)
    publisher.publish()
    monkeypatch.setattr(replay, "RECEIPT_SHA", builder.sha(root / "receipt.json"))
    monkeypatch.setattr(replay, "PRODUCER", builder.sha(Path(publisher.__file__)))
    return root, archive


def test_score_side_requires_no_witness_and_uses_new_binding(release, monkeypatch):
    root, archive = release
    with pytest.raises(ValueError, match="missing"):
        source.load()
    bank = replay.load(verify_bits=True)
    assert bank.sha256 == replay.RECEIPT_SHA != source.RECEIPT_SHA
    assert not bank.bits.flags.writeable and not bank.owners.flags.writeable
    assert not (root / "answers.json").exists()
    assert not (root / "layout.npz").exists()
    with pytest.raises(ValueError, match="prior release"):
        publisher.publish()
    np.array([1, 2, -1], "<i8").tofile(archive / "answers.i64le")
    witness = dict(
        schema="casmi.discovery.refit-catalogue-answers.v1",
        catalogue=source.RECEIPT_SHA,
        targets=source.panel_targets.RECEIPT_SHA,
        addresses=builder.sha(archive / "answers.i64le"),
        stats=dict(cold=0, empty=0, unresolved=0, direct_mismatch=0, found=2),
        allow_evaluation=False,
        allow_promotion=False,
    )
    monkeypatch.setattr(replay, "ANSWER_SHA", builder._record(archive / "answers.json", witness))
    np.testing.assert_array_equal(replay.answers(bank), [1, 2, -1])
    with pytest.raises(ValueError, match="axis"):
        replay.answers(replace(bank, owners=bank.owners[::-1]))
    with pytest.raises(ValueError, match="wrong replay"):
        replay.answers(replace(bank, sha256=source.RECEIPT_SHA))
    (archive / "answers.i64le").write_bytes(bytes(24))
    with pytest.raises(ValueError, match="untrusted"):
        replay.answers(bank)


@pytest.mark.parametrize("key", ["source_columns", "source_bytes", "sha256", "bytes"])
def test_content_changes_fail_even_with_new_physical_receipt(release, key, monkeypatch):
    root, archive = release
    path = root / "receipt.json"
    doc = json.loads(path.read_bytes())
    doc["bits"][key] = None
    old = json.loads((archive / "receipt.json").read_bytes())
    with pytest.raises(ValueError, match="different projection"):
        publisher.check_proof(doc["bits"], old["bits"])
    monkeypatch.setattr(replay, "RECEIPT_SHA", builder._record(path, doc))
    with pytest.raises(ValueError, match="different feature"):
        replay.load()


def test_new_identity_and_old_layout_are_both_required(release):
    root, archive = release
    bits = root / "bits.u8"
    original = bits.read_bytes()
    bits.rename(root / "old")
    bits.write_bytes(original)
    bits.chmod(0o400)
    with pytest.raises(ValueError, match="identity"):
        replay.load()
    (archive / "layout.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="untrusted"):
        replay.load()


def test_wrong_old_marker_fails_closed(release, monkeypatch):
    root, _ = release
    path = root / "receipt.json"
    doc = json.loads(path.read_bytes())
    doc["assignments"] = "x" * 64
    monkeypatch.setattr(replay, "RECEIPT_SHA", builder._record(path, doc))
    with pytest.raises(ValueError, match="different catalogue"):
        replay.load()
