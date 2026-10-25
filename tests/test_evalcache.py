"""Evaluation batches recorded once and replayed: the same items, byte for byte."""

import pytest
import torch

from casmi.evalcache import LARGE, Replay


def _items(n: int = 7):
    g = torch.Generator().manual_seed(0)
    for i in range(n):
        yield {"index": i, "buf": torch.randint(0, 255, (LARGE + 13 * i,), generator=g, dtype=torch.uint8),
               "owner": torch.arange(5) + i,
               "parts": [{"buf": torch.randn(LARGE // 4 + 1, 3, generator=g), "mask": torch.rand(LARGE + 1, generator=g) > 0.5,
                          "n_spectra": i}]}


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_replays_are_the_recorded_items():
    calls = []
    replay = Replay(lambda: calls.append(1) or _items(), "test")
    want = list(_items())
    for x, y in zip(next(iter([replay])), want, strict=True):  # partial first pass: recorded again later
        assert _same(x, y)
        break
    for _ in range(3):
        got = []
        for item in replay:  # each item used before the next is taken: a reused buffer is copied out
            got.append({k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in item.items()}
                       | {"parts": [{k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
                                    for p in item["parts"]]})
        assert len(got) == len(want) and all(_same(x, y) for x, y in zip(got, want, strict=True))
    assert len(calls) == 2 and replay.nbytes > 7 * 2 * LARGE


def test_without_recording_each_pass_is_fresh():
    calls = []
    replay = Replay(lambda: calls.append(1) or _items(3), "test", record=False)
    for _ in range(2):
        assert all(_same(x, y) for x, y in zip(replay, _items(3), strict=True))
    assert len(calls) == 2 and replay.nbytes == 0


def test_replay_buffers_are_bounded_for_variable_batch_sizes(tmp_path, monkeypatch):
    import weakref

    import casmi.evalcache as cache

    monkeypatch.setattr(cache, "_scratch", lambda: tmp_path)
    sizes = [LARGE + 64 * i for i in range(30)]
    replay = Replay(lambda: (torch.full((size,), i, dtype=torch.uint8)
                            for i, size in enumerate(sizes)), "bounded")
    replay.prepare()
    empty = cache.np.empty
    allocated = []
    peak_bytes = 0

    def tracked_empty(*args, **kwargs):
        nonlocal peak_bytes
        array = empty(*args, **kwargs)
        allocated.append(weakref.ref(array))
        peak_bytes = max(peak_bytes, sum(a.nbytes for ref in allocated if (a := ref()) is not None))
        return array

    monkeypatch.setattr(cache.np, "empty", tracked_empty)
    for i, item in enumerate(replay):
        assert item.shape == (sizes[i],)
        assert torch.all(item == i)
    # At most three reusable buffers and a buffer being replaced, independent of batch count.
    assert peak_bytes <= (cache.RING + 1) * max(sizes)


@pytest.mark.parametrize("truncated", [False, True])
def test_early_close_does_not_block_on_terminal_message(tmp_path, monkeypatch, truncated):
    import queue
    import threading

    import casmi.evalcache as cache

    monkeypatch.setattr(cache, "_scratch", lambda: tmp_path)
    original_queue = queue.Queue
    terminal = threading.Event()

    class ObservedQueue(original_queue):
        def put(self, item, *args, **kwargs):
            if item[0] is None:
                terminal.set()
            return super().put(item, *args, **kwargs)

    monkeypatch.setattr(cache.queue, "Queue", ObservedQueue)
    replay = Replay(lambda: (torch.zeros(LARGE, dtype=torch.uint8) for _ in range(3)), f"close-{truncated}")
    replay.prepare()
    if truncated:
        with replay.path.open("r+b") as stream:
            stream.truncate(2 * LARGE)
    iterator = iter(replay)
    next(iterator)
    if not truncated:
        next(iterator)
    assert terminal.wait(3), "reader did not reach EOF/error with a full queue"
    closer = threading.Thread(target=iterator.close, daemon=True)
    closer.start()
    closer.join(3)
    assert not closer.is_alive(), "closing replay deadlocked on a terminal queue message"
    assert not any(t.name == f"replay-{replay.name}" for t in threading.enumerate())
    if truncated:
        with pytest.raises(AssertionError, match="truncated"):
            list(replay)
