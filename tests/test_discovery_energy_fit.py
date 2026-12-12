import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import energy_fit, energy_inputs, fit_worker


def fixture():
    owner = np.array([4, 7, 13])
    m = SimpleNamespace(
        owners=owner,
        indptr=np.array([0, 0, 2, 3]),
        indices=np.array([0, 2, 4095]),
        values=np.array([0.125, -0.25, 0.0625], np.float32),
        sign=np.array([1, -1, 1]),
    )
    t = SimpleNamespace(
        indices=torch.tensor([[5, 6], [42, 65536], [0, 65536]], dtype=torch.int32),
        weights=torch.tensor([[0.4, 0.2], [0.35, 0.0], [0.25, 0.0]]),
    )
    return t, m, owner


def test_sign_null_isolated_and_base_padding_never_collides():
    t, m, owners = fixture()
    a, b = (energy_inputs.observations(t, m, owners, flipped=f) for f in (False, True))
    assert torch.equal(a.indices, b.indices) and torch.equal(a.weights.abs(), b.weights.abs())
    assert torch.equal(t.weights, a.weights[:, :2])
    assert a.indices[1].tolist() == [42, 69632, 65536, 65538]
    assert a.indices[0, 2:].tolist() == [69632, 69632]
    assert a.indices[2, 2].item() == 69631
    assert a.weights[1, 2:].tolist() == [0.125, -0.25] and b.weights[1, 2:].tolist() == [-0.125, 0.25]
    ix, w = a.observations(torch.arange(3))
    dense = torch.zeros(3, energy_inputs.WIDTH + 1).scatter_(1, ix, w)
    assert dense[1, 65536] == 0.125 and not dense[:, -1].any()
    assert torch.equal(t.indices[1], torch.tensor([42, 65536]))


def test_isolated_worker_output(tmp_path, monkeypatch):
    # Only a synthetic state and the reserved output descriptor cross this boundary.
    control = tmp_path / "fit_tiny.py"
    control.write_text(
        "import sys, torch\nfrom scripts.discovery import fit_worker\n"
        'assert sys.argv[1:4]==["worker","--sources","example"]\n'
        'fit_worker.publish(int(sys.argv[-1]),{"dummy": torch.tensor([1])},{"updates": 2})\n'
    )
    monkeypatch.setenv(
        "PYTHONPATH", str(tmp_path) + os.pathsep + os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    stats = {}
    dest = tmp_path / "weights.pt"
    with dest.open("xb") as stream:
        fit_worker.serializer("fit_tiny", "example", stats)(stream)
        with pytest.raises(ValueError, match="fresh"):
            fit_worker.serializer("fit_tiny", "example", stats)(stream)
    assert stats["updates"] == 2 and stats["weight_bytes"] == dest.stat().st_size
    assert torch.load(dest, weights_only=True)["dummy"].item() == 1


def test_missing_ce_means_no_new_evidence():
    t, m, owners = fixture()
    m.indptr[:] = 0
    m.indices, m.values = m.indices[:0], m.values[:0]
    x = energy_inputs.observations(t, m, owners)
    assert x.weights.shape == t.weights.shape
    assert torch.equal(x.weights, t.weights)


def test_invalid_support():
    t, m, owners = fixture()
    with pytest.raises(ValueError, match="misaligned"):
        energy_inputs.observations(t, m, owners[::-1])
    m.indices[1] = m.indices[0]
    with pytest.raises(ValueError, match="repeated"):
        energy_inputs.observations(t, m, owners)
    assert energy_fit.ARMS == ("aligned", "flipped")
