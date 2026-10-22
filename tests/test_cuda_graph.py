"""CUDA graph dispatch and cross-stream input transfer correctness."""
import numpy as np
import pytest
import torch

from casmi.batchbuf import layout, views
from casmi.cuda_graph import StaticBatch


@pytest.mark.parametrize('deferred', [False, True])
def test_capture_waits_for_dependency_without_adding_or_skipping_calls(monkeypatch, deferred):
    """An early evaluation must not create its own pool before training captures.

    Dispatch is tested with fake streams/graphs and an integer body, without a
    model forward or any CUDA operation. The default eager/capture schedule is
    covered as well as a pool that becomes available after several calls.
    """
    from types import SimpleNamespace

    import casmi.cuda_graph as graphs

    events, bodies, loaded = [], [], []
    ready = False
    shared_pool = object()
    monkeypatch.setattr(torch.cuda, 'Stream', lambda: object())
    monkeypatch.setattr(graphs, 'eager', lambda fn, stream: (events.append('eager'), fn()))

    def capture(fn, pool):
        events.append(('capture', pool))
        return SimpleNamespace(replay=fn)

    monkeypatch.setattr(graphs, 'capture', capture)

    class Step(graphs.GraphedStep):
        def _body(self):
            bodies.append(loaded[-1])

    options = {'capture_ready': lambda: ready} if deferred else {}
    step = Step(SimpleNamespace(load=loaded.append), warmup=1,
                pool=lambda: shared_pool if ready else None, **options)
    for item in range(3):
        step(item)
    assert events == (['eager'] * 3 if deferred else ['eager', ('capture', None)])
    assert bodies == [0, 1, 2]
    ready = True
    step(3)
    step(4)
    assert bodies == [0, 1, 2, 3, 4]
    assert step.calls == 5
    if deferred:
        assert events == ['eager'] * 3 + [('capture', shared_pool)]


class ByteShape:
    def __init__(self, size):
        self.fields = {'bytes': (np.uint8, (size,))}

    def layout(self):
        return layout(self.fields)

    def views(self, buffer):
        return views(buffer, self.layout()[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for cross-stream allocation reuse')
def test_first_host_copy_follows_pending_writes_to_recycled_staging_allocation():
    """Pending allocation-stream writes cannot overwrite the first staged input.

    Deleting tensors permits same-stream allocator reuse while their writes are
    still pending. A new copy stream must wait for that allocation stream even
    though its destination tensor has no initialized contents to preserve.
    """
    size = 1 << 20
    device = torch.device('cuda')
    host = torch.full((size,), 73, dtype=torch.uint8).pin_memory()
    # Other tests may leave equal-sized unused blocks in the cache. Remove
    # those so the two allocations below are the blocks subsequently reused.
    torch.cuda.empty_cache()
    first = torch.empty(size, dtype=torch.uint8, device=device)
    second = torch.empty_like(first)
    pointers = {first.data_ptr(), second.data_ptr()}
    # Queue enough work to let the independent copy stream finish H2D first.
    # This diagnostic uses byte buffers only, without executing a model.
    torch.cuda._sleep(100_000_000)
    first.fill_(11)
    second.fill_(19)
    del first, second
    batch = StaticBatch(ByteShape(size), device)
    assert batch.staging.data_ptr() in pointers, 'regression must exercise allocator reuse'
    batch.load(host)
    assert torch.equal(batch.buf.cpu(), host)
    assert torch.equal(batch.staging.cpu(), host)
