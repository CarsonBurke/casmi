from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.core import receipt
from casmi.models.isoformer import train
from casmi.models.isoformer.train import (
    TrainConfig,
    _backbone_norms,
    _backbone_payload,
    _l2_sp,
    _optimizer_parts,
    _restore_backbone,
    _update,
    _verified_backbone_digest,
)
from casmi.nn.training import EMA, set_lr_scale


def test_backbone_anchor_is_an_immutable_squared_weight_distance():
    learned = torch.nn.Parameter(torch.tensor([-1.0, 2.0]))
    anchor = learned.detach().clone()
    _l2_sp((learned,), (anchor,)).backward()
    torch.testing.assert_close(learned.grad, torch.zeros(2))
    with torch.no_grad():
        learned.add_(torch.tensor([1.0, -3.0]))
    learned.grad = None
    distance = _l2_sp((learned,), (anchor,))
    assert distance.item() == pytest.approx(5.0)
    distance.backward()
    torch.testing.assert_close(learned.grad, torch.tensor([1.0, -3.0]))
    torch.testing.assert_close(anchor, torch.tensor([-1.0, 2.0]))


class _TinyIso(torch.nn.Linear):
    graph_adapter = None
    output_layers = ()


class _TinyOmni(torch.nn.Linear):
    def param_sets(self):
        return {"core": SimpleNamespace(hidden=[self.weight])}


@pytest.mark.parametrize("mode", ["none", "top-gnn"])
def test_optimizer_shares_schedule_with_scaled_backbone_and_leaves_frozen_weights_out(mode):
    axial, backbone = _TinyIso(24, 24), _TinyOmni(24, 24)
    backbone.bias.requires_grad_(False)
    backbone.weight.requires_grad_(mode != "none")
    selected = {"weight": backbone.weight} if mode != "none" else {}
    config = TrainConfig(unfreeze_backbone_mode=mode, backbone_lr_scale=0.15)
    params, opts = _optimizer_parts(axial, backbone, selected, config)
    set_lr_scale(opts, 0.5)
    lr = {id(p): float(g["lr"]) for opt in opts for g in opt.param_groups for p in g["params"]}
    assert set(map(id, params)) == set(lr)
    assert lr[id(axial.weight)] == pytest.approx(config.muon_lr * 0.5)
    assert lr[id(axial.bias)] == pytest.approx(config.lr * 0.5)
    assert id(backbone.bias) not in lr
    if selected:
        assert lr[id(backbone.weight)] == pytest.approx(config.muon_lr * 0.15 * 0.5)
    else:
        assert id(backbone.weight) not in lr


def test_clip_and_ema_cover_both_towers_and_save_only_selected_ema_delta():
    axial = torch.nn.Parameter(torch.tensor([0.0]))
    kinetic = torch.nn.Parameter(torch.tensor([0.0]))
    params = [axial, kinetic]
    opt = torch.optim.SGD(params, lr=torch.tensor(1.0))
    opt.param_groups[0]["base_lr"] = 1.0
    parts = SimpleNamespace(params=params, opts=[opt], selected={"emission.rate": kinetic}, sha256="0" * 64)
    ema = EMA(params, decay=0.999)
    (axial * 3 + kinetic * 4).sum().backward()
    joint, components = _update(parts, ema, TrainConfig(), 1.0, diagnostics=True)
    assert joint.item() == pytest.approx(5.0)
    assert components["emission"].item() == pytest.approx(4.0)
    assert axial.item() == pytest.approx(-0.6)
    assert kinetic.item() == pytest.approx(-0.8)
    assert all(p.grad is None for p in params)
    with ema.applied():
        payload = _backbone_payload(parts)
    assert set(payload) == {"backbone_state", "backbone_sha256"}
    assert set(payload["backbone_state"]) == {"emission.rate"}
    assert payload["backbone_state"]["emission.rate"].item() == pytest.approx(-0.72)
    assert kinetic.item() == pytest.approx(-0.8)
    _restore_backbone(parts, payload)
    assert kinetic.item() == pytest.approx(-0.72)
    with pytest.raises(ValueError, match="initializer"):
        _restore_backbone(parts, payload | {"backbone_sha256": "1" * 64})


def test_nonfinite_gradient_fails_before_updating_params():
    p = torch.nn.Parameter(torch.tensor([6.0]))
    p.grad = torch.full_like(p, float("nan"))
    parts = SimpleNamespace(params=[p], opts=[], selected={})
    ema = EMA([p], decay=0.999)
    with pytest.raises(RuntimeError, match="nonfinite IsoFormer gradient"):
        _update(parts, ema, TrainConfig(), 1.0, diagnostics=False)
    assert p.item() == 6.0
    assert ema.n.item() == 0.0
    assert _backbone_norms({}, p)["backbone"].item() == 0.0


def test_peak_dropout_keeps_physical_batch_identity_after_resume(monkeypatch):
    def sample(*args, rng, **kwargs):
        return rng.integers(2**31, size=32)

    monkeypatch.setattr(train, "precompute_peak_bag_cpu", sample)
    monkeypatch.setattr(train, "shuffle_unit_stream_candidates", lambda batch, rng: (batch, rng.integers(2**31)))

    def get(order, index):
        ds = object.__new__(train.UnitBatchDataset)
        ds.order, ds.seed = np.asarray(order), 42
        ds.bucket, ds.shapes, ds.layouts = np.zeros(3, dtype=np.int64), [None], [None]
        ds.us = SimpleNamespace(batch=lambda index: index)
        ds.collators = [lambda nll, selected, *, step: {"buf": (selected, step)}]
        ds.p_max, ds.s_max, ds.peak_dropout, ds.compute_ann, ds.adduct_carrier = 1, 1, 0.1, False, None
        return ds[index]

    _, before_buf, before_peaks = get([2, 0], 1)
    _, resumed_buf, resumed_peaks = get([0], 0)
    assert before_buf == resumed_buf
    assert before_buf[0][0] == before_buf[1] == 0
    np.testing.assert_array_equal(before_peaks, resumed_peaks)


def test_strict_backbone_must_match_separately_attested_bytes(tmp_path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"approved bytes")
    kwargs = {"strict_pack": "bags", "edges_path": "edges.npz", "hits": 32, "backbone_ckpt": str(base)}
    with pytest.raises(ValueError, match="independently attested"):
        TrainConfig(**kwargs)
    sha = receipt.file_digest(base)["sha256"]
    config = TrainConfig(**kwargs, backbone_sha256=sha)
    assert _verified_backbone_digest(config) == sha
    base.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="backbone bytes"):
        _verified_backbone_digest(config)


def test_dispatch_trace_cli_passes_tail_and_keeps_tracing_opt_in(monkeypatch, tmp_path):
    received = []
    monkeypatch.setattr(train, "run_profile", lambda cfg, **kwargs: received.append(kwargs))
    trace = tmp_path / "dispatch.json"
    train.main(["profile", "--steps", "50"])
    train.main(["profile", "--steps", "50", "--trace-out", str(trace), "--trace-updates", "4"])
    assert received == [
        {"steps": 50, "trace_out": None, "trace_updates": 3},
        {"steps": 50, "trace_out": trace, "trace_updates": 4},
    ]


def test_dispatch_trace_rejects_a_window_without_measured_plain_updates(tmp_path):
    with pytest.raises(ValueError, match="uninstrumented measured update"):
        train.run_profile(TrainConfig(), steps=8, trace_out=tmp_path / "dispatch.json")


def test_dispatch_trace_reports_only_cuda_kernel_events(tmp_path):
    gpu, cpu = torch.autograd.DeviceType.CUDA, torch.autograd.DeviceType.CPU
    events = [SimpleNamespace(name=name, device_type=device)
              for name, device in (("triton_fused", gpu), ("Memcpy HtoD", gpu), ("iso-unfreeze/optimizer", cpu))]
    trace = tmp_path / "outputs" / "dispatch.json"
    prof = SimpleNamespace(export_chrome_trace=lambda path: train.Path(path).write_text('{"traceEvents": []}'),
                           events=lambda: events)
    assert train._write_dispatch_trace(prof, trace) == 1
    assert trace.read_text() == '{"traceEvents": []}'
