import numpy as np
import pytest
import torch

from casmi.specworld.training import PackedRows


def test_packed_rows_reads_repeats_empty_and_padded_lanes(tmp_path):
    path = tmp_path / "records.npy"
    np.save(path, np.array([[11, 12], [21, 22], [31, 32]], dtype=np.int16))
    source = np.load(path, mmap_mode="r")
    store = PackedRows.upload(np.array([0, 2, 2, 3]), (source, source[:, 0]), torch.device("cpu"))

    valid, (pairs, first) = store.bucket(torch.tensor([[2, 0], [-1, 1]]), torch.arange(2))

    assert valid.tolist() == [[[True, False], [True, True]], [[False, False], [False, False]]]
    assert pairs.tolist() == [[[[31, 32], [0, 0]], [[11, 12], [21, 22]]], [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]]
    torch.testing.assert_close(first, pairs[..., 0])
    with pytest.raises(RuntimeError, match="exceeds bucket capacity"):
        store.bucket(torch.tensor([0]), torch.arange(1))
    with pytest.raises(RuntimeError, match="invalid packed row"):
        store.bucket(torch.tensor([3]), torch.arange(2))


def test_packed_rows_preserves_bitfields():
    flags = np.array([2**63 + 11], dtype=np.uint64)
    store = PackedRows.upload(np.array([0, 1]), (flags,), torch.device("cpu"))
    valid, (gathered,) = store.bucket(torch.tensor([0, 0]), torch.arange(1))
    assert valid.all()
    np.testing.assert_array_equal(gathered.numpy().view(np.uint64), [[flags[0]], [flags[0]]])


def test_packed_rows_validates_shared_offsets():
    with pytest.raises(ValueError, match="monotone"):
        PackedRows.upload(np.array([0, 2, 1]), (np.arange(1),), torch.device("cpu"))
    with pytest.raises(ValueError, match="offset extent"):
        PackedRows.upload(np.array([0, 2]), (np.arange(1),), torch.device("cpu"))


def test_packed_rows_gathers_an_empty_store():
    store = PackedRows.upload(np.array([0]), (np.empty((0, 2), dtype=np.int16),), torch.device("cpu"))
    valid, (values,) = store.bucket(torch.tensor([[-1, -1]]), torch.arange(3))
    assert not valid.any()
    assert values.shape == (1, 2, 3, 2)
    assert not values.any()


@pytest.mark.gpu
@pytest.mark.slow(reason="compiles two CUDA graph shapes and compares optimizer updates")
def test_captured_buckets_match_eager_bf16_updates():
    from copy import deepcopy

    from casmi.batchbuf import layout, views
    from casmi.cuda_graph import StaticBatch
    from casmi.specworld.training import BucketStep, compile_objective, training_device

    device = training_device()
    torch.manual_seed(91)
    model = torch.nn.Linear(8, 4).to(device)
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=True, capturable=True)
    eager_optimizer = torch.optim.AdamW(reference.parameters(), lr=.001, fused=True, capturable=True)

    def objective(batch):
        loss = model(batch["input"]).float().square().mean()
        return loss, loss

    class Shape:
        def __init__(self, size):
            self.lay, self.nbytes = layout({"input": (np.float32, (size, 8))})

        def layout(self):
            return self.lay, self.nbytes

        def views(self, buffer):
            return views(buffer, self.lay)

    compiled = compile_objective(objective, buckets=2)
    shared_pool = torch.cuda.graph_pool_handle()
    steps = {
        size: BucketStep(StaticBatch(Shape(size), device), compiled, optimizer, torch.zeros((), device=device),
                         clip=1., pool=lambda: shared_pool)
        for size in (4, 8)
    }
    for tick, size in enumerate((4, 8) * 5):
        batch = torch.randn(size, 8, device=device)
        lr = .001 / (1 + tick)
        optimizer.param_groups[0]["lr"].fill_(lr)
        eager_optimizer.param_groups[0]["lr"] = lr
        step = steps[size]
        step.batch.views["input"].copy_(batch)
        step(None)
        eager_optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = reference(batch).float().square().mean()
        expected.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1., foreach=True)
        eager_optimizer.step()
        torch.testing.assert_close(step.metrics, expected)
        for actual, wanted in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, wanted)
    assert all(step.graph is not None for step in steps.values())


def test_warm_wall_uses_completed_update_interval(monkeypatch):
    from types import SimpleNamespace

    from casmi.specworld import training

    clock = iter((0., 1., 2., 2.8, 3.2))
    monkeypatch.setattr(training, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(training.FitThroughput, "_poll", lambda self: None)
    event = SimpleNamespace(elapsed_time=lambda finish: 2.)
    with training.FitThroughput() as fit:
        fit.record(1, event, event, warmup=5, graphs=1)
        fit.record(8, event, event, warmup=5, graphs=2)
        fit.record(16, event, event, warmup=5, graphs=2)
        fit.record(24, event, event, warmup=5, graphs=3)
    assert len(fit.samples) == 1
    wall, cuda = fit.samples[0]
    assert (wall, cuda) == pytest.approx((100., 2.))


def test_packed_rows_ragged_preserves_variable_sequences_and_empty_rows():
    offsets = np.array([0, 2, 2, 5, 6])
    column = np.array([10, 11, 20, 21, 22, 30], dtype=np.int16)
    rows = PackedRows.upload(offsets, (column,), torch.device("cpu"))
    starts, (values,) = rows.ragged(torch.tensor([2, 1, 0, 3]), records=6)
    assert starts.dtype == torch.int32
    assert starts.tolist() == [0, 3, 3, 5, 6]
    assert values.tolist() == [20, 21, 22, 10, 11, 30]
