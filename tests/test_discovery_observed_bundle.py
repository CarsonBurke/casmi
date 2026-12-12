"""Drawing and prior transport use the same physical IDs, including partial final tiles."""

import hashlib
import json

import numpy as np
import pytest

from scripts.discovery import observed_bundle as reader
from scripts.discovery import observed_bundle_build as build


def test_certificate_sparse_partition():
    # The last row of each group is a nonrepresentative tail, deliberately colliding.
    skel = np.array([0, 8, 8, 16, 0, 8, 16, 1, 1], np.uint64)
    rows, first = build.ambiguous(skel, np.array([0, 3, 9]), np.array([2, 5]), 8)
    assert rows.tolist() == [4, 5, 6]
    assert first.tolist() == [0, 1, 3]


@pytest.fixture
def local(tmp_path, monkeypatch):
    strings = np.array(["O", "C", "CCO", "CCC", "N"], object)
    prior = np.arange(35, dtype=np.uint8).reshape(5, 7)
    heap = np.frombuffer("".join(strings).encode(), np.uint8)
    offsets = np.r_[0, np.cumsum([len(s) for s in strings])]
    monkeypatch.setattr(reader, "PHYSICAL", 5)
    monkeypatch.setattr(reader, "TILE", 2)
    proof = dict(schema=reader.FORMAT, physical=5, tile=2)
    for kind in ("smiles", "public"):
        path = tmp_path / (kind + ".zst")
        desc = []
        with path.open("wb") as stream:
            for i in range(0, 5, 2):
                end = min(5, i + 2)
                raw = build.drawing(offsets, heap, i, end) if kind == "smiles" else prior[i:end].tobytes()
                blob = build.compress(raw)
                stream.write(blob)
                desc.append([len(blob), len(raw), hashlib.sha256(blob).hexdigest()])
        proof[kind] = dict(bytes=path.stat().st_size, blocks=desc)
    meta = json.dumps(proof).encode()
    (tmp_path / "identity.json").write_bytes(meta)
    return tmp_path, hashlib.sha256(meta).hexdigest(), strings, prior


@pytest.mark.parametrize("sid", [np.array([[4, 1, 0], [3, 2, 4]]), np.array([4, 0]), np.array([], int)])
def test_roundtrip(local, sid):
    path, pin, strings, prior = local
    assert np.array_equal(reader.read_smiles(path, sid, pin), strings[sid])
    assert np.array_equal(reader.read_public(path, sid, pin), prior[sid])


@pytest.mark.parametrize("sid", [[-1], [5], [0.5]])
def test_bad_ids(local, sid):
    path, pin, _, _ = local
    with pytest.raises(ValueError, match="invalid physical"):
        reader.read_public(path, sid, pin)


def test_corruption(local):
    path, pin, _, _ = local
    with pytest.raises(ValueError, match="proof"):
        reader.read_smiles(path, [0], "changed")
    z = path / "smiles.zst"
    z.write_bytes(b"x" + z.read_bytes()[1:])
    with pytest.raises(ValueError, match="block"):
        reader.read_smiles(path, [0], pin)


@pytest.mark.parametrize("text", [b"", b"\0", b"C;O", b"C\nN", b"\xff"])
def test_bad_drawing(text):
    with pytest.raises(ValueError):
        build.drawing(np.array([0, len(text)]), np.frombuffer(text, np.uint8), 0, 1)


def test_unsupported_and_exclusion():
    from casmi.inverse.observed_search import Inventory
    from scripts.discovery.observed_bundle_runtime import complete

    rows = 60
    grid = Inventory(
        np.arange(100.0, 100.0 + rows),
        np.full((rows, 16), 2, np.uint8),
        np.arange(rows + 1),
        np.ones(rows, np.int32),
    )
    identities = np.arange(rows)
    identities[20] = 13
    for raw in ([(121.007276, "[M+H]+")], [(121.007276, "unreported")], [(None, "")]):
        row = np.full(25, -1, np.int32)
        row[:2] = [13, 15]
        complete(row, grid, raw, identities, {21})
        assert (row >= 0).all()
        assert row[:2].tolist() == [13, 15]
        assert len(set(identities[row])) == 25
        assert 20 not in row and 21 not in row


def test_submission_reorder_and_nonduplicated(tmp_path):
    from scripts.discovery.observed_bundle_runtime import submit

    sample = tmp_path / "sample.csv"
    sample.write_text("molecule_id,smiles\nb,s\na,s\n")
    path = tmp_path / "out.csv"
    raw = np.array([["C" * (i + 1) for i in range(25)], ["N" * (i + 1) for i in range(25)]])
    submit(path, np.array(["a", "b"]), raw, sample)
    assert path.read_text().splitlines()[1].startswith("b,N;NN;")
    raw[0, 1] = raw[0, 2]
    with pytest.raises(ValueError, match="duplicate"):
        submit(path, np.array(["a", "b"]), raw, sample)


def test_empty_and_stable_menu_selection():
    from types import SimpleNamespace

    from scripts.discovery.observed_bundle_runtime import select

    sid = np.array([[-1, -1, -1], [4, 28, -1], [2, 3, 4]])
    x = select(SimpleNamespace(sid=sid), np.array([[0.0, 0.0, 0.0], [-1.0, -1.0, 0.0], [-4.0, -1.0, 0.0]]))
    assert x.tolist() == [[-1, -1, -1], [4, 28, -1], [4, 3, 2]]


@pytest.mark.parametrize("legacy", [False, True])
def test_kaggle_paths(tmp_path, monkeypatch, legacy):
    from scripts.discovery import observed_bundle_kaggle as kernel

    root = tmp_path / ("asset" if legacy else "datasets/owner/asset")
    comp = tmp_path / ("casmi" if legacy else "competitions/casmi")
    root.mkdir(parents=True)
    comp.mkdir(parents=True)
    (comp / "test.parquet").touch()
    launcher = root / "run.py"
    launcher.write_bytes(b"predict")
    manifest = json.dumps({"pins": {"launcher": hashlib.sha256(launcher.read_bytes()).hexdigest()}}).encode()
    (root / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(kernel, "PIN", hashlib.sha256(manifest).hexdigest())
    assert kernel.paths(tmp_path) == (launcher, comp / "test.parquet")
    launcher.write_bytes(b"different")
    with pytest.raises(ValueError, match="launcher"):
        kernel.paths(tmp_path)
