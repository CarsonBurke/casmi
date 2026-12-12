"""Authenticate the side projection independently of the packed path reader."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import path_counts
from scripts.discovery import observed_counts_issue as raw
from scripts.discovery import path_counts_issue
from scripts.discovery import path_multiplicity_table as tables
from scripts.discovery.refit_model_data import digest


def _pair():
    one = SimpleNamespace(
        sid=np.asarray([-1, 23, 44], np.int32),
        whole=np.zeros((3, 24), np.uint8),
        cuts=np.zeros((3, 24), np.uint8),
        cut_off=np.asarray([0, 0, 1, 3], np.int32),
        mask=np.asarray([[2, 0], [2, 0], [4, 0]], np.uint64),
    )
    one.whole[:, 8] = [0, 8, 6]
    one.cuts[:, 8] = [1, 3, 2]
    two = SimpleNamespace(
        ring_off=np.asarray([0, 0, 3, 3], np.int32),
        ring=np.zeros((3, 24), np.uint8),
        group=np.zeros(3, np.uint8),
        exposure=np.asarray([[0, 0], [0, 6], [1, 0]], np.int32),
    )
    two.ring[:, 8] = [0, 2, 5]
    return one, two


def test_unsigned_reuse_requires_exact_inventory():
    one, two = _pair()
    source = path_counts.build(one, two)
    post = raw.Projection("prospective", one, two)
    post.reuse("fit", one.sid, one, two, source)
    assert post.unfilled.size == 0
    assert post.reused == {"fit": 2}
    copy = post.finish()
    for x, y in zip(copy, source, strict=True):
        np.testing.assert_array_equal(x, y)
    for key in ("mask", "cuts", "ring"):
        fake, arcs = _pair()
        if key == "mask":
            fake.mask[1, 1] = 1
        elif key == "cuts":
            fake.cuts[1, 9] += 1
        else:
            arcs.ring[1, 16] = 1
        check = raw.Projection("history", fake, arcs)
        with pytest.raises(ValueError, match="changed"):
            check.reuse("receiver", one.sid, one, two, source)


def test_mounted_column_identity_and_binding(tmp_path):
    one, two = _pair()
    obj = raw.Projection("prospective", one, two)
    result = obj.finish()
    obj.write(tmp_path, result)
    root = tmp_path / "prospective"
    pin = digest(root / "receipt.json")
    proof = raw.binding("prospective")
    columns = tables._manifest(root, pin, proof, len(one.sid))
    assert {c.path.name for c in columns} == {"codes", "offsets", "values"}
    for c in columns:
        value, _, _ = c.read()
        assert np.array_equal(value, getattr(result, c.path.name))
    with pytest.raises(ValueError, match="recipe"):
        tables._manifest(root, pin, raw.binding("history"), len(one.sid))
    with pytest.raises(ValueError, match="multiplicity axes"):
        tables._manifest(root, pin, proof, len(one.sid) + 1)
    code = root / "codes"
    payload = bytearray(code.read_bytes())
    payload[0] ^= 1
    code.chmod(0o644)
    code.write_bytes(payload)
    code.chmod(0o444)
    with pytest.raises(ValueError, match="changed physical payload"):
        columns[0].read()
    assert path_counts_issue.verify(one, two, result)["rows"] == len(result.codes)


def test_reject_unknown_roles():
    with pytest.raises(ValueError, match="unknown raw count"):
        raw.binding("historical")
    with pytest.raises(ValueError, match="unknown supplied"):
        tables.binding("prospective")
