import hashlib
import json

import numpy as np
import pytest

from scripts.discovery import rel_site_inputs as inputs


def test_partition_always_reserves_zero():
    for sid in (np.array([[2, 1, 3], [3, 8, 1]], "<i4"), np.array([[-1, -1]], "<i4")):
        unique, ix = inputs._partition(sid)
        np.testing.assert_array_equal(unique[ix], sid)
        np.testing.assert_array_equal(unique, np.unique(np.r_[np.int32(-1), sid.ravel()]))
        np.testing.assert_array_equal(ix == 0, sid == -1)
        assert ix.dtype == np.int32
    with pytest.raises(ValueError):
        inputs._partition(np.array([[-2, -1]], "<i4"))


def published(monkeypatch, root):
    sid = np.array([[6, -1, -1], [0, 2, 4], [6, 5, 0]], "<i4")
    header = dict(role="test", menu="a" * 64, owners=3, depth=3, positions=7)
    seen = []

    def read(rows, *, stats):
        seen.extend(rows.tolist())
        stats.update(unique=int((rows >= 0).sum()), pad=int((rows == -1).sum()), sites=48)
        x = np.zeros((len(rows), 48, 8), np.uint8)
        x[:, 0, 0] = rows + 1
        return x

    monkeypatch.setattr(inputs, "ROWS", 2)
    monkeypatch.setattr(inputs.rel_sites, "read", read)
    doc = inputs._write(root, sid)
    assert seen == [-1, 0, 2, 4, 5, 6]
    raw = json.dumps(dict(doc, binding=header)).encode()
    (root / "receipt.json").write_bytes(raw)
    for p in root.iterdir():
        p.chmod(0o444)
    return sid, header, hashlib.sha256(raw).hexdigest()


def test_exact_slots_and_read_only(monkeypatch, tmp_path):
    sid, header, pin = published(monkeypatch, tmp_path)
    x = inputs._load(tmp_path, pin, header)
    assert x.menu == header["menu"] and x.sha256 == pin
    assert x.unique.shape == (6, 48, 8) and not x.unique.flags.writeable
    assert x.index.shape == (3, 3) and not x.index.flags.writeable
    assert isinstance(x.index, np.memmap) and isinstance(x.unique, np.memmap)
    np.testing.assert_array_equal(x.unique[x.index, 0, 0], sid + 1)
    with pytest.raises(ValueError, match="role"):
        inputs._load(tmp_path, pin, dict(header, role="other"))


@pytest.mark.parametrize("name", ["index", "unique", "receipt.json"])
def test_cannot_change_payload_or_receipt(monkeypatch, tmp_path, name):
    _, header, pin = published(monkeypatch, tmp_path)
    target = tmp_path / name
    target.chmod(0o644)
    target.write_bytes(b"z" + target.read_bytes()[1:])
    target.chmod(0o444)
    with pytest.raises(ValueError, match="changed"):
        inputs._load(tmp_path, pin, header)


def test_refuse_alternate_inode_alias(monkeypatch, tmp_path):
    _, header, pin = published(monkeypatch, tmp_path)
    path = tmp_path / "unique"
    path.rename(tmp_path / "wrong")
    path.symlink_to(tmp_path / "wrong")
    with pytest.raises(ValueError, match="aliased"):
        inputs._load(tmp_path, pin, header)
