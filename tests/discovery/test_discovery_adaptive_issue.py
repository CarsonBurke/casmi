"""Every competing inverse retains its own scores and declared measurement axes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer, refit
from scripts.discovery import adaptive_issue as issue


def projections():
    def bank(width):
        extra = int(width > 8)
        indices = [[0, i + 1, 8 + i] if extra else [0, i + 1] for i in range(4)]
        values = [[0.5, 0.8, -0.2] if extra else [0.5, 0.8] for _ in range(4)]
        return SimpleNamespace(
            sha256=issue.recurrence_spectra.RECEIVER if extra else "plain",
            width=width,
            owners=np.arange(4),
            scan=np.arange(6),
            owner_offsets=np.array([0, 2, 3, 4, 6]),
            indptr=np.arange(5) * (2 + extra),
            indices=np.array(indices, np.int32).ravel(),
            values=np.array(values, np.float32).ravel(),
        )

    return bank(8), bank(12)


@pytest.fixture
def physical(monkeypatch):
    plain, other = projections()
    monkeypatch.setattr(issue.recurrence_spectra, "load_receiver", lambda: other)
    monkeypatch.setattr(issue.recurrence_spectra, "WIDTH", 12)
    monkeypatch.setattr(issue.refit_spectra, "WIDTH", 8)
    monkeypatch.setattr(issue.refit, "BITS", 16)
    monkeypatch.setattr(issue, "LATENT", dict(zip(issue.NAMES, (8, 16, 8, 16, 8), strict=True)))
    return plain, other


def models():
    return {
        k: isomer.Isomer(
            "catalogue",
            width=12 if issue.PROJECTIONS[k] == "recurrence" else 8,
            hidden=issue.LATENT[k],
            channels=(4, 4, 4, 4),
        ).eval()
        for k in issue.NAMES
    }


@torch.inference_mode()
def test_mixed_widths_and_both_projections_match_direct_inference(physical):
    plain, other = physical
    networks = models()
    issue.validate_models(networks)
    layout = issue.kernel.stream.Layout(np.array([1, 0, 2, 0]), np.array([0, 2, 6, 7]))
    packed = torch.arange(1, 15, dtype=torch.uint8).reshape(7, 2)
    calls = []

    def read(lo, hi):
        for a, b, span in layout.tiles(lo, hi, block=2):
            calls.append((a, b))
            yield a, b, span, packed[a:b]

    reader = SimpleNamespace(read=read, read_seconds=0.0)
    q = issue.encode(networks, plain, layout.order, device="cpu")
    z, stats = issue.sweep(q, networks, reader, layout, [(0, 7)])
    assert stats[0]["tiles"] == len(calls) and sum(b - a for a, b in calls) == 7
    shifts = torch.arange(7, -1, -1).byte()
    bits = refit.unpack(packed, shifts).float()
    for j, (name, model) in enumerate(networks.items()):
        src = other if issue.PROJECTIONS[name] == "recurrence" else plain
        idx = torch.tensor(src.indices.reshape(4, -1)).long()
        val = torch.tensor(src.values.reshape(4, -1))
        query, _ = model.spectrum(idx, val)
        assert torch.equal(query[layout.order], q[j])
        full = query @ model.candidate(bits).T
        real = torch.cat([row[a:b] for row, a, b in zip(full, layout.starts, layout.ends, strict=True)])
        torch.testing.assert_close(z[j], real, atol=2e-5, rtol=2e-5)
    z, _ = issue.sweep(q, networks, reader, layout, [(1, 4), (5, 6)])
    valid = torch.tensor([True, True, False, True, False, True, False, False, True])
    assert torch.equal(z.isfinite(), valid.expand_as(z))


def test_recurring_input_keeps_raw_coordinates_and_correct_sparse_padding(physical):
    plain, other = physical
    other.indptr[-1] -= 1
    other.values = other.values[:-1]
    other.indices = other.indices[:-1]
    result = issue.receiver(plain)
    index, weight = issue.data.Device(result, device="cpu").observations(torch.arange(4))
    assert index[-1, -1] == other.width and weight[-1, -1] == 0
    assert index[0, 2] == plain.width and weight[0, 2] < 0
    other.values[1] += 1
    with pytest.raises(ValueError, match="changed original"):
        issue.receiver(plain)


@pytest.mark.parametrize("key", ["scan", "owner_offsets", "owners"])
def test_projection_never_rebinds_measurements(physical, key):
    plain, other = physical
    setattr(other, key, getattr(other, key)[::-1])
    with pytest.raises(ValueError, match="changed owner"):
        issue.receiver(plain)


def test_undeclared_model_widths_and_partial_registry_rejected(physical):
    networks = models()
    with pytest.raises(ValueError, match="model order"):
        issue.validate_models(dict(reversed(networks.items())))
    networks["recurrence"] = networks["wide"]
    with pytest.raises(ValueError, match="incompatible"):
        issue.validate_models(networks)


def test_payload_preserves_all_independent_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(issue, "ROOT", tmp_path)
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    z = torch.arange(11 * len(issue.NAMES), dtype=torch.float32).view(len(issue.NAMES), 11)
    proof = dict(
        shape=list(z.shape), arms=list(issue.NAMES), projections=issue.PROJECTIONS, latent=issue.LATENT
    )
    pin = issue.write(z, dict(binding=proof), SimpleNamespace(report=lambda: {}))
    monkeypatch.setattr(issue, "open_bank", lambda: ())
    monkeypatch.setattr(issue, "binding", lambda fit: proof)
    tape, sealed = issue.tape(pin, "dummy")
    assert sealed == proof and not tape.flags.writeable
    np.testing.assert_array_equal(z.numpy(), tape)
    with pytest.raises(ValueError, match="untrusted"):
        issue.tape("wrong", "dummy")
