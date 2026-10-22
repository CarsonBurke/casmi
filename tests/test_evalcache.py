"""Evaluation batches recorded once and replayed: the same items, byte for byte."""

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
