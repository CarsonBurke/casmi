"""No training or real answers. Verify the one-pass comparison against direct scores."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer, refit
from scripts.discovery import round_grade_issue as issuer


class DifferentCandidate(isomer.Isomer):
    def candidate(self, bits):
        return -super().candidate(bits)


class DifferentParts(isomer.Isomer):
    def _structure_parts(self, bits):
        a, b = super()._structure_parts(bits)
        return -a, b


def model(name):
    cls = {"modified": DifferentCandidate, "parts": DifferentParts}.get(name, isomer.Isomer)
    return cls("contrast" if name == "contrast" else "catalogue", width=8, hidden=8, channels=(4, 4, 4, 4))


def array(n):
    x = np.arange(n, dtype=np.uint32)
    z = issuer.refit_spectra.Spectra(
        x.tobytes(),
        np.arange(n + 1, dtype=np.int64).tobytes(),
        x.tobytes(),
        (2 * np.arange(n + 1, dtype=np.int64)).tobytes(),
        (np.arange(2 * n, dtype=np.int32) % 8).tobytes(),
        np.linspace(0.1, 1, 2 * n, dtype=np.float32).tobytes(),
        "fixture",
    )

    class Tiny(issuer.refit_spectra.Spectra):
        width = 8

    return Tiny(z._owners, z._owner_offsets, z._scan, z._indptr, z._indices, z._values, z.sha256)


@torch.inference_mode()
def test_single_pass_with_real_candidate_method_overrides(monkeypatch):
    monkeypatch.setattr(issuer.data, "BATCH", 3)
    names = ("catalogue", "pair", "smooth", "parts", "modified", "contrast", "combined")
    models = {a: model(a).eval() for a in names}
    physical = array(5)
    other = replace(physical, _values=physical.values[::-1].tobytes())
    layout = issuer.stream.Layout(np.array([1, 0, 2, 0, 1]), np.array([0, 2, 6, 7]))
    seen = []

    def adapter(arm, inputs):
        assert inputs.bits.size == 0 and not inputs.groups.any()
        seen.append(arm)
        return replace(inputs, spectra=other) if arm in ("smooth", "combined") else inputs

    q = issuer.queries(models, physical, layout.order, adapter=adapter, device="cpu", width=24)
    assert seen == list(names[1:])
    packed = torch.tensor(
        [[1, 2], [5, 1], [7, 8], [95, 11], [23, 47], [167, 2], [199, 93]], dtype=torch.uint8
    )
    tiles = []

    def read(lo, hi):
        for a, b, span in layout.tiles(lo, hi, block=3):
            tiles.extend(range(a, b))
            yield a, b, span, packed[a:b]

    reader = SimpleNamespace(read=read, read_seconds=0.0)
    z, timing = issuer.sweep(q, models, reader, layout, [(0, 7)], int(layout.scores[-1]), verify=True)
    assert tiles == list(range(7)) and timing[0]["shared"] == 4 and timing[0]["tiles"] == 3
    bits = refit.unpack(packed, torch.arange(7, -1, -1).byte()).float()
    for j, (key, m) in enumerate(models.items()):
        x = other if key in ("smooth", "combined") else physical
        idx = torch.tensor(x.indices.reshape(-1, 2)).long()
        w = torch.tensor(x.values.reshape(-1, 2))
        row = m.spectrum(idx, w)[0]
        torch.testing.assert_close(q[j], row[layout.order], rtol=2e-5, atol=2e-5)
        expected = row @ m.candidate(bits).T
        paid = torch.cat([r[a:b] for r, a, b in zip(expected, layout.starts, layout.ends, strict=True)])
        torch.testing.assert_close(z[j], paid, rtol=2e-5, atol=2e-5)


@torch.inference_mode()
def test_broken_roles_and_bad_query_permutation_rejected():
    x = array(5)
    for key in ("_owners", "_scan", "_owner_offsets"):
        with pytest.raises(ValueError, match="changed owner"):
            issuer._observations(x, replace(x, **{key: getattr(x, key)[::-1]}))
    with pytest.raises(ValueError, match="query order"):
        issuer.queries(
            {"catalogue": model("")}, x, np.array([1, 0, 2, 3, 3]), adapter=None, device="cpu", width=24
        )


def test_strict_state_restore():
    states = {k: model(k).state_dict() for k in ("pair", "modified")}
    names = tuple(states)
    restored = issuer.restore(states, names, model, "cpu")
    assert tuple(restored) == names
    assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in restored.values())
    with pytest.raises(ValueError, match="registry"):
        issuer.restore(states, names[::-1], model, "cpu")
    states["pair"]["prior"].fill_(torch.inf)
    with pytest.raises(ValueError, match="nonfinite"):
        issuer.restore(states, names, model, "cpu")
    states["pair"]["prior"] = states["pair"]["prior"].double()
    with pytest.raises(ValueError, match="checkpoint tensors"):
        issuer.restore(states, names, model, "cpu")


def test_physical_binding_and_steps():
    names = ("pair", "modified")
    expected = {"pairs": "fixed"}
    doc = {"contract": {"base": issuer.isomer_fit.contract(), "arms": list(names)}, "binding": expected}
    doc.update({n: {"steps": 1680} for n in names})
    issuer.check_recipe(doc, expected, names)
    with pytest.raises(ValueError, match="fitting role"):
        issuer.check_recipe(doc, {"pairs": "substitute"}, names)
    doc["pair"]["steps"] -= 1
    with pytest.raises(ValueError, match="step count"):
        issuer.check_recipe(doc, expected, names)


def test_rowwise_archive_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(issuer, "ROOT", tmp_path)
    monkeypatch.setattr(issuer, "ISSUE", tmp_path / "issue")
    z = torch.arange(77, dtype=torch.float32).view(7, 11)
    proof = dict(arms=list(range(7)), shape=list(z.shape))
    pin = issuer.write(z, dict(binding=proof))
    loaded = issuer.open_prices(issuer.ISSUE, pin, proof)
    assert isinstance(loaded, np.memmap) and loaded.mode == "r"
    np.testing.assert_array_equal(z.numpy(), loaded)
    with pytest.raises(ValueError, match="wrong receipt"):
        issuer.open_prices(issuer.ISSUE, pin, dict(proof, arms=proof["arms"][::-1]))
    with pytest.raises(ValueError, match="untrusted issue"):
        issuer.open_prices(issuer.ISSUE, "wrong", proof)
    with (issuer.ISSUE / "scores.f32").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(ValueError, match="score mismatch"):
        issuer.open_prices(issuer.ISSUE, pin, proof)


@torch.inference_mode()
def test_local_model_can_share_prefix_with_different_structure_forward():
    from casmi.inverse.local_model import LocalModel

    models = (
        model("catalogue").eval(),
        LocalModel(spectral_channels=(2, 2, 2, 2), channels=(4, 4, 4, 4), hidden=8).eval(),
    )
    share = tuple(map(issuer.can_share, models))
    assert share == (True, True)
    q = torch.arange(2 * 7 * 24, dtype=torch.float32).reshape(2, 7, 24) / 100
    packed = torch.arange(10, dtype=torch.uint8).reshape(5, 2)
    shifts = torch.arange(7, -1, -1).byte()
    shared = issuer.compare(q, models, packed, shifts, share, verify=True)
    native = issuer.compare(q, models, packed, shifts, (False, False))
    assert torch.equal(shared, native)


@torch.inference_mode()
def test_precommit_profile_leaves_nan_outside_window():
    layout = issuer.stream.Layout(np.array([1, 0, 2, 0]), np.array([0, 2, 6, 7]))
    models = {label: model(label).eval() for label in ("catalogue", "pair", "smooth")}
    packed = torch.arange(14, dtype=torch.uint8).reshape(7, 2)
    q = torch.arange(3 * 4 * 24, dtype=torch.float32).reshape(3, 4, 24) / 10

    def read(lo, hi):
        for a, b, span in layout.tiles(lo, hi, block=2):
            yield a, b, span, packed[a:b]

    r = SimpleNamespace(read=read, read_seconds=0.0)
    z, _ = issuer.sweep(q, models, r, layout, [(1, 4), (5, 6)], int(layout.scores[-1]), verify=True)
    np.testing.assert_array_equal(
        torch.isfinite(z[0]), [True, True, False, True, False, True, False, False, True]
    )
    assert torch.equal(torch.isfinite(z), torch.isfinite(z[0]).expand_as(z))
