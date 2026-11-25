from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import receipt
from casmi.isoformer import train
from casmi.isoformer.train import (
    TrainConfig,
    _backbone_norms,
    _backbone_payload,
    _l2_sp,
    _optimizer_parts,
    _restore_backbone,
    _update,
    _verified_backbone_digest,
)
from casmi.training import EMA, set_lr_scale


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


@pytest.mark.parametrize("stage3", [False, True])
def test_uploaded_training_batch_reaches_consumer_before_next_dequeue(monkeypatch, stage3):
    from casmi.isoformer.train_s3 import _S3Prefetcher

    actions = []
    copy = object()
    compute = SimpleNamespace(wait_stream=lambda stream: actions.append(("wait", stream)))

    @contextmanager
    def copy_stream(stream):
        assert stream is copy
        actions.append("copy")
        yield

    def collect():
        for i in range(2):
            actions.append(("dequeue", i))
            yield batch

    tensor = torch.tensor(2)
    batch = (3, tensor, (tensor, None, 4), (None, (tensor,)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: copy)
    monkeypatch.setattr(torch.cuda, "stream", copy_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: compute)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda value, stream: actions.append(("record", stream)))
    prefetcher = _S3Prefetcher if stage3 else train._BatchPrefetcher
    loader = prefetcher(collect(), torch.device("cuda"))
    monkeypatch.setattr(loader, "_to_device", lambda item: item)
    batches = iter(loader)
    expected = ["copy", ("wait", copy)] + [("record", compute)] * 3
    assert next(batches) is batch
    assert actions == [("dequeue", 0), *expected]
    assert next(batches) is batch
    with pytest.raises(StopIteration):
        next(batches)
    assert actions == [("dequeue", 0), *expected, ("dequeue", 1), *expected]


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
