from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from casmi import f0_runtime


class ScoreFixture(nn.Module):
    def __init__(self, *_):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.untrained = nn.Parameter(torch.tensor(3.0))
        self.register_buffer("grid", torch.tensor(1.0), persistent=False)
        self.f = nn.Module()
        self.f.acquisition = nn.Linear(1, 1, bias=False)
        self.f.noise = nn.Linear(1, 1, bias=False)

    def trained(self):
        return [self.weight, *self.f.parameters()]

    def forward(self, batch):
        cond = self.f.acquisition(batch["lib"])
        noise = self.f.noise(batch["peak_feat"])
        return {"ll": batch["x"] * self.weight + cond * self.grid + noise + self.untrained}


def test_direct_ema_load_preserves_non_ema_state_and_nonpersistent_buffers(tmp_path, monkeypatch):
    model = ScoreFixture()
    ema = [torch.full_like(param, 7) for param in model.trained()]
    torch.save(
        dict(step=4737, recipe=dict(model={}, forward={}), model=model.state_dict(), ema=dict(avg=ema)),
        tmp_path / "last.pt",
    )
    modules = {
        "forward": SimpleNamespace(ForwardConfig=dict),
        "trunk": SimpleNamespace(TrunkConfig=dict),
        "ftrain": SimpleNamespace(FModel=ScoreFixture),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"casmi.one.{name}", module)
    loaded = f0_runtime.load_ema(tmp_path, torch.device("cpu"))

    for param, expected in zip(loaded.trained(), ema, strict=True):
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
    torch.testing.assert_close(loaded.untrained, model.untrained, rtol=0, atol=0)
    torch.testing.assert_close(loaded.grid, model.grid, rtol=0, atol=0)
    assert not loaded.training


def test_export_uses_explicit_weights_and_acquisitions(monkeypatch):
    package = ModuleType("casmi.one")
    package.fdata = SimpleNamespace(on_device=dict)
    monkeypatch.setitem(sys.modules, "casmi.one", package)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    model = ScoreFixture()
    model.f.acquisition = f0_runtime.Precomputed()
    model.f.noise = f0_runtime.Precomputed()
    core = f0_runtime.Core(model)
    wire = {"x": torch.tensor([[3.0], [2.0]])}
    cond = torch.tensor([[4.0], [5.0]])
    noise = torch.tensor([[1.0], [2.0]])
    state = f0_runtime.core_state(model)
    exported = torch.export.export(core, (wire, cond, noise, state)).module()

    torch.testing.assert_close(exported(wire, cond, noise, state)["ll"], torch.tensor([[14.0], [14.0]]))
    updated = state | {"weight": state["weight"] + 1, "grid": state["grid"] * 2}
    torch.testing.assert_close(
        exported(wire, cond + 1, noise - 1, updated)["ll"], torch.tensor([[22.0], [22.0]])
    )


@pytest.mark.parametrize("compiler_fails", [False, True])
def test_build_publishes_atomically_and_restores_model(tmp_path, monkeypatch, compiler_fails):
    from torch import _inductor

    package = ModuleType("casmi.one")
    wire = SimpleNamespace(nbytes=4, views=lambda buf: {"x": buf.view(torch.float32).reshape(1, 1)})
    package.fdata = SimpleNamespace(on_device=dict, wire_of=lambda shape: wire)
    monkeypatch.setitem(sys.modules, "casmi.one", package)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    model = ScoreFixture()
    acquisition, noise = model.f.acquisition, model.f.noise
    output = tmp_path / "shape.pt2"

    def compile_package(program, *, package_path):
        assert isinstance(package_path, str)
        assert not output.exists()
        Path(package_path).write_bytes(b"package")
        if compiler_fails:
            raise OSError("compiler failed")

    monkeypatch.setattr(_inductor, "aoti_compile_and_package", compile_package)
    shape = SimpleNamespace(spectra=1, peaks=1)
    if compiler_fails:
        with pytest.raises(OSError, match="compiler failed"):
            f0_runtime.build_package(output, model, shape, 1, torch.device("cpu"))
        assert list(tmp_path.iterdir()) == []
    else:
        f0_runtime.build_package(output, model, shape, 1, torch.device("cpu"))
        assert list(tmp_path.iterdir()) == [output]
        assert output.read_bytes() == b"package"
    assert model.f.acquisition is acquisition and model.f.noise is noise


def test_lookup_inputs_can_change_extent_without_changing_active_values():
    model = ScoreFixture()
    model.f.acquisition = f0_runtime.Precomputed()
    model.f.noise = f0_runtime.Precomputed()
    forward = f0_runtime.lookup_forward(model)
    batch = {"x": torch.tensor([3.0, 2.0, 1.0]), "slot": torch.tensor([1, 0, -1])}
    slot = torch.tensor([0, 2, 0])
    cond = torch.tensor([4.0, 5.0, 6.0])
    noise = torch.tensor([1.0, 2.0, 3.0])
    expected = torch.tensor([18.0, 12.0, 10.0])

    torch.testing.assert_close(forward(dict(batch), slot, cond, noise)["ll"], expected, atol=0, rtol=0)
    torch.testing.assert_close(
        forward(
            dict(batch),
            torch.cat((slot, torch.zeros(3, dtype=slot.dtype))),
            torch.cat((cond, torch.zeros(7))),
            torch.cat((noise, torch.zeros(7))),
        )["ll"],
        expected,
        atol=0,
        rtol=0,
    )
