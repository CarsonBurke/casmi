"""Ownership, sealing and control selection with tiny synthetic price tapes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from scripts.discovery import rotation_grade_issue as issue

SOURCE = ("catalogue", "pair", "local", "smooth", "views", "regular", "combined")


@pytest.mark.parametrize(
    ("names", "selected"),
    [
        (("catalogue",), (0,)),
        (("smooth",), (0, 3)),
        (("catalogue", "combined"), (0, 6)),
        (("regular", "catalogue", "local"), (0, 5, 2)),
    ],
)
def test_authenticate_and_join_only_corresponding_controls(tmp_path, monkeypatch, names, selected):
    prior = issue.fixed
    for mod, subdir in ((prior, "fixed"), (issue, "current")):
        monkeypatch.setattr(mod, "ROOT", tmp_path / subdir)
        monkeypatch.setattr(mod, "ISSUE", tmp_path / subdir / "issue")
    monkeypatch.setattr(prior, "open_bank", lambda: (None, None))
    monkeypatch.setattr(issue, "open_bank", lambda: (None, None))
    monkeypatch.setattr(discovery, "rotation_fit", SimpleNamespace(ARMS=names), raising=False)
    monkeypatch.setattr(prior, "arms", lambda: SOURCE)
    old = torch.arange(len(SOURCE) * 13, dtype=torch.float32).reshape(len(SOURCE), -1)
    fresh = -torch.arange(len(names) * 13, dtype=torch.float32).reshape(len(names), -1)
    old_proof = dict(shape=list(old.shape), arms=list(SOURCE), contract="prior", fit=issue.ROUND_FIT)
    old_pin = prior.write(old, dict(binding=old_proof))
    monkeypatch.setattr(issue, "ROUND", old_pin)
    monkeypatch.setattr(prior, "binding", lambda fit, *_: dict(old_proof, fit=fit))
    contract = dict(base=issue.isomer_fit.contract(), rotation="a" * 64, arms=list(names))
    monkeypatch.setattr(discovery.rotation_fit, "contract", lambda: contract, raising=False)
    monkeypatch.setattr(
        discovery, "rotation_support", SimpleNamespace(RECEIPT_SHA=contract["rotation"]), raising=False
    )

    proof = issue.binding("new", old_pin, issue.ROUND_FIT, None, None)
    pin = issue.write(fresh, dict(binding=proof), SimpleNamespace(report=lambda: {}))
    z, b = issue.tape(pin, "new")
    assert tuple(b["arms"]) == issue.arms() == (*[SOURCE[i] for i in selected], *["rot_" + n for n in names])
    assert z.shape == (len(selected) + len(names), 13) and z.dtype == np.float32
    assert tuple(b["new_shape"]) == fresh.shape
    assert (issue.ISSUE / "scores.f32").stat().st_size == 4 * fresh.numel()
    assert all(isinstance(r, np.memmap) and not r.flags.writeable for r in z)
    np.testing.assert_array_equal(np.stack(list(z)), torch.cat((old[list(selected)], fresh)).numpy())
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "different")
    with pytest.raises(ValueError, match="fixed controls"):
        issue.binding("new", "different", issue.ROUND_FIT, None, None)
    with pytest.raises(ValueError, match="untrusted receipt"):
        issue.tape("bad", "new")

    # Even a byte in a reference row that the grade never reads must fail.
    for mod in (prior, issue):
        path = mod.ISSUE / "scores.f32"
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes((raw[-1] ^ 1,)))
        with pytest.raises(ValueError, match="score mismatch"):
            issue.tape(pin, "new")
        path.write_bytes(raw)


def test_invalid_arms_and_bad_control_mapping():
    for names in [(), ("catalogue", "catalogue"), ("outside",)]:
        with pytest.raises(ValueError, match="duplicate"):
            issue.roster(names, SOURCE)
    old = np.zeros((7, 10), dtype=np.float32)
    z = np.zeros((1, 10), dtype=np.float32)
    ref = dict(shape=list(old.shape), arms=list(SOURCE))
    bad = dict(shape=list(z.shape), controls=["catalogue", "regular"], arms=["rot_views"])
    with pytest.raises(ValueError, match="incompatible"):
        issue.join(old, ref, z, bad)


def test_binding_rejects_wrong_rotation_release(monkeypatch):
    old = {"arms": list(SOURCE), "shape": [7, 11], "contract": "original"}
    monkeypatch.setattr(issue.fixed, "binding", lambda *_: old)
    monkeypatch.setattr(issue, "read_receipt", lambda *_: {"binding": old})
    fit = SimpleNamespace(
        ARMS=("pair",),
        contract=lambda: dict(base=issue.isomer_fit.contract(), arms=["pair"], rotation="a" * 64),
    )
    monkeypatch.setattr(discovery, "rotation_fit", fit, raising=False)
    monkeypatch.setattr(discovery, "rotation_support", SimpleNamespace(RECEIPT_SHA="b" * 64), raising=False)
    with pytest.raises(ValueError, match="rival support"):
        issue.binding("new", issue.ROUND, issue.ROUND_FIT, None, None)
