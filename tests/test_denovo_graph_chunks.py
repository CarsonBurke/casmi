"""Offline graph orchestration checks; no neural model executes on CPU."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from casmi.denovo import fast_decode


@pytest.mark.parametrize('chunk', [0, -1, 162, 1.5, True])
def test_invalid_graph_chunk_rejected_before_allocating(chunk):
    with pytest.raises(ValueError, match='graph chunk'):
        fast_decode.workspace(None, None, None, None, None, 128, 162, 'sample', graph_chunk=chunk)


class FakeRng:
    def __init__(self, state=0):
        self.state = state

    def get_state(self):
        return self.state

    def set_state(self, state):
        self.state = state


def fake_workspace(monkeypatch, length, chunk, dtype=torch.bfloat16):
    """Simulate capture/replay state transitions without CUDA or model computation."""
    state = object.__new__(fast_decode.DecodeWorkspace)
    state.length, state.graph_chunk, state.method = length, chunk, 'sample'
    state.dtype = dtype  # None is the FP32 reference read; the default reads under bf16 autocast
    state.graph = state.remainder_graph = None
    state.rng = FakeRng(17)
    state.token = SimpleNamespace(device=SimpleNamespace(type='cuda', index=0))
    state.ids, state.score = object(), object()
    state.position = 0
    active = []
    captures, replays = [], []

    def advance():
        state.position += 1
        state.rng.state += 1
        assert state.position < length

    def body():
        if active:
            active[0].steps += 1
        advance()

    class Graph:
        def __init__(self):
            self.steps = 0
            self.generators = []

        def register_generator_state(self, generator):
            self.generators.append(generator)

        def replay(self):
            replays.append(self.steps)
            for _ in range(self.steps):
                advance()

    @contextmanager
    def capture(graph, **kwargs):
        captures.append(graph)
        active.append(graph)
        try:
            yield
        finally:
            active.pop()

    @contextmanager
    def stream_context(stream):
        yield

    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, 'Stream', lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *args: stream)
    monkeypatch.setattr(torch.cuda, 'stream', stream_context)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Graph)
    monkeypatch.setattr(torch.cuda, 'graph', capture)
    state.reset = lambda heavy: setattr(state, 'position', 0)
    state._body = body
    return state, captures, replays


@pytest.mark.parametrize('length,chunk,expected', [
    (162, 1, [1] * 161),
    (162, 8, [8] * 20 + [1]),
    (17, 8, [8, 8]),
    (4, 3, [3]),
])
def test_capture_replay_preserves_position_count_and_rng(monkeypatch, length, chunk, expected):
    state, captures, replays = fake_workspace(monkeypatch, length, chunk)
    state.capture(None)
    assert state.rng.state == 17
    assert state.position == 0
    assert [g.steps for g in captures] == list(dict.fromkeys(expected))
    # Every graph advances the sampling generator on replay: torch 2.10 refuses to capture an unregistered one.
    assert [g.generators for g in captures] == [[state.rng]] * len(captures)
    # Repeated capture must keep graph buffers and must not consume RNG.
    graphs = tuple(captures)
    state.capture(None)
    assert tuple(captures) == graphs
    source = FakeRng(31)
    ids, scores = state.run(None, rng=source)
    assert (ids, scores) == (state.ids, state.score)
    assert replays == expected
    assert state.position == length - 1
    assert source.state == 31 + length - 1
    assert state.rng.state == source.state
    replays.clear()
    state.run(None, rng=source)
    assert replays == expected
    assert source.state == 31 + 2 * (length - 1)


def test_manage_rng_false_preserves_caller_and_advances_workspace(monkeypatch):
    state, _, replays = fake_workspace(monkeypatch, 10, 8)
    source = FakeRng(99)
    state.run(None, rng=source, manage_rng=False)
    assert source.state == 99
    assert state.rng.state == 26
    assert replays == [8, 1]


@pytest.mark.parametrize('precision,captured', [('highest', True), ('high', False)])
def test_fp32_capture_requires_ieee_matmul_before_any_graph(monkeypatch, precision, captured):
    state, captures, _ = fake_workspace(monkeypatch, 10, 8, dtype=None)
    monkeypatch.setattr(torch, 'get_float32_matmul_precision', lambda: precision)
    if captured:
        state.capture(None)
    else:
        with pytest.raises(ValueError, match='highest matmul precision'):
            state.capture(None)
    assert bool(captures) is captured
    assert (state.graph is not None) is captured
    assert state.rng.state == 17 and state.position == 0


def test_failed_capture_restores_rng_and_leaves_no_partial_graph(monkeypatch):
    state, _, _ = fake_workspace(monkeypatch, 10, 8)
    body = state._body
    calls = 0

    def fail_during_chunk():
        nonlocal calls
        calls += 1
        body()
        if calls == 5:
            raise RuntimeError('capture failed')

    state._body = fail_during_chunk
    with pytest.raises(RuntimeError, match='capture failed'):
        state.capture(None)
    assert state.rng.state == 17 and state.position == 0
    assert state.graph is None and state.remainder_graph is None


def test_chunk_is_part_of_bounded_workspace_cache(monkeypatch):
    made = []

    class State:
        def __init__(self, *args):
            self.chunk = args[-1]
            self.closed = False
            made.append(self)

        def close(self):
            self.closed = True

        def update_memory(self, *args):
            pass

    monkeypatch.setattr(fast_decode, 'DecodeWorkspace', State)
    model = SimpleNamespace(config=SimpleNamespace(cond_tokens=4, relatives=4, rel_len=162))
    vocab = SimpleNamespace(tokens=('a', 'b'))
    memory, mask = torch.zeros(1, 5, 2), torch.ones(1, 5, dtype=torch.bool)
    for method, chunks in [('sample', (1, 8, 4)), ('beam', (1, 8))]:
        for chunk in chunks:
            fast_decode.workspace(model, vocab, memory, mask, None, 128, 162,
                                  method, graph_chunk=chunk)
    assert made[0].closed and made[3].closed
    assert not made[1].closed and not made[2].closed and not made[4].closed
    assert len(model._denovo_decode_workspaces) == 3


def test_close_releases_both_graphs_and_rng():
    state = object.__new__(fast_decode.DecodeWorkspace)
    state.method = 'sample'
    state.graph, state.remainder_graph, state.rng = object(), object(), object()
    state.close()
    assert state.graph is None and state.remainder_graph is None and state.rng is None
