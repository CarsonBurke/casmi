from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import path_archive
from scripts.discovery import path_scan_table as scan
from scripts.discovery import path_scan_virtual as virtual
from scripts.discovery import refit_model_data as data


def _fixture(tmp_path):
    x = torch.arange(3 * 96 * 48).view(3, 96, 48).bfloat16()
    path = tmp_path / "features"
    x.view(torch.uint16).numpy().tofile(path)
    path.chmod(0o444)
    col = path_archive.Column("test", path, data.digest(path), "<u2", tuple(x.shape))
    return col, x


def test_raw_carrier_assignment_must_preserve_measurements_and_owners():
    x = np.arange(3 * 96 * 16, dtype=np.float32).reshape(3, 96, 16)
    physical = SimpleNamespace(values=x, owners=np.array(["one", "two", "three"]))
    ix = np.array([2, 2, 1, 0], np.int32)
    v = SimpleNamespace(role="history", policy="products", source=physical, owner=ix, values=x[ix].copy())
    v.values[:, :, 6] = 11
    doc = dict(roster=data.sha(physical.owners), owners=3, values=data.sha(x))
    np.testing.assert_array_equal(scan._virtual(doc, v, "history", "products"), ix)
    v.values[1, 0, 7] *= -1
    with pytest.raises(ValueError, match="physical measurement"):
        scan._virtual(doc, v, "history", "products")
    with pytest.raises(ValueError, match="observed table"):
        scan._virtual(doc, v, "history", "full")


def test_shared_mount_supports_arbitrary_duplicate_addresses_and_signed_failures(tmp_path):
    col, x = _fixture(tmp_path)
    order = np.array([2, 2, 0, 1], np.int32)
    loaded = scan._mount(col, "cpu", order)
    assert torch.equal(loaded, x[order])
    assert torch.equal(scan._mount(col, "cpu", None), x)
    col.path.chmod(0o644)
    with pytest.raises(ValueError, match="unsafe"):
        scan._mount(col, "cpu", order)


def test_terminal_padding_and_map_replay(tmp_path):
    col, x = _fixture(tmp_path)
    owner = np.array([0, 1, 1, 1, 2], np.int32)
    routed = virtual._lookup(col, owner, "cpu")
    assert routed.shape == (6, 96, 48) and routed.dtype == torch.bfloat16
    seq = torch.tensor([2, 5, 0, 1, 4], dtype=torch.int32)
    assert torch.equal(routed[seq], torch.stack((x[1], torch.zeros_like(x[0]), x[0], x[1], x[2])))
    assert routed.values.nbytes == (len(x) + 1) * 96 * 48 * 2


def test_routing_rejects_copied_proof_with_changed_peak_or_permutation():
    owner = np.array([0, 1, 1, 1, 2], np.int32)
    peaks = torch.zeros(len(owner) + 1, 96, 16)
    router = SimpleNamespace(
        start=torch.tensor([0, 1, 4], dtype=torch.int32),
        length=torch.tensor([1, 3, 1], dtype=torch.int32),
        pad=len(owner),
    )
    t = SimpleNamespace(peaks=peaks, router=router)
    pin = data.sha(peaks[:-1].numpy())
    virtual._check(t, owner, 3, pin)
    peaks[2, 0, 7] = -1
    with pytest.raises(ValueError, match="content"):
        virtual._check(t, owner, 3, pin)
    peaks.zero_()
    with pytest.raises(ValueError, match="owner"):
        virtual._check(t, np.array([0, 0, 1, 1, 2], np.int32), 3, pin)


def test_supplied_attach_preserves_proof_and_existing_checks(monkeypatch, tmp_path):
    col, x = _fixture(tmp_path)
    proof = dict(role="fit", ions="signed")
    t = SimpleNamespace(proof=proof, peaks=torch.zeros(3, 96, 16))
    doc = dict(binding=dict(ions="signed"), owners=3)
    monkeypatch.setattr(scan, "columns", lambda role: (doc, dict(features=col)))
    assert scan.attach(t, "fit") is t and t.proof is proof and torch.equal(t.scan_context, x)
    with pytest.raises(ValueError, match="already present"):
        scan.attach(t, "fit")
    with pytest.raises(ValueError, match="ion exposure"):
        scan.attach(SimpleNamespace(proof=dict(role="fit", ions="new")), "fit")
