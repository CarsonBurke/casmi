"""Sparse reads preserve proposal Forward ordering, error handling and scores."""

import threading

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import inference, pass1
from casmi.v33 import pass1_io as io
from casmi.v33 import serve_pipeline as serve

LIMITS = dict(max_slots=160_000, max_pairs=320_000, max_instances=2, sparse_reads=True)


@pytest.mark.parametrize("workers", [1, 2])
def test_only_one_next_hint_while_current_chunk_runs(toy_world, workers, monkeypatch):
    ms = toy_world["ms"]
    rows = np.array([len(ms) - 1, len(ms) - 1, 3, 2, 3])
    main_thread = threading.get_ident()
    prefetch_started = threading.Event()
    hints = []
    chunks = []

    def record(mols, *, threads, compute):
        assert threads == 1 and not compute
        hints.append((mols.tolist(), threading.get_ident()))
        if len(hints) == 2:
            prefetch_started.set()

    def consume(lo, hi):
        assert threading.get_ident() == main_thread
        if (not lo) and workers == 2:
            assert prefetch_started.wait(3)
            assert len(hints) == 2
        chunks.append((lo, hi))

    monkeypatch.setattr(io, "grant", lambda: workers)
    monkeypatch.setattr(ms, "read_ahead", record)
    io.visit_pass1_chunks(ms, rows, consume, **LIMITS)
    assert chunks == [(0, 2), (2, 4), (4, 5)]
    assert [a for a, _ in hints] == [rows[i:j].tolist() for i, j in chunks]
    assert [tid == main_thread for _, tid in hints] == [True, workers == 1, workers == 1]


def test_failed_hint_propagates_before_consuming_next_chunk(toy_world, monkeypatch):
    ms = toy_world["ms"]
    calls = []

    def hint(rows, **kwargs):
        if rows[0] == 2:
            raise OSError("hint failed")

    monkeypatch.setattr(io, "grant", lambda: 2)
    monkeypatch.setattr(ms, "read_ahead", hint)
    with pytest.raises(OSError, match="hint failed"):
        io.visit_pass1_chunks(ms, np.arange(4), lambda *idx: calls.append(idx), **LIMITS)
    assert calls == [(0, 2)]
    for row in (-1, len(ms)):
        with pytest.raises(ValueError, match="Invalid molecule"):
            io.visit_pass1_chunks(ms, np.array([row]), lambda *_: None, **LIMITS)


def test_pass1_multiple_scans_and_oom_bisection_exact(toy_world, monkeypatch):
    ms = toy_world["ms"]
    fwd = _make_joint_model(len(toy_world["adducts"])).forward_model
    sids = toy_world["bags"][0].scan_ids
    rows = [np.array([3, -1, 2, 3]), np.array([1])]
    scorer = pass1.score_bag_candidates_differentiable
    monkeypatch.setattr(io, "grant", lambda: 2)
    monkeypatch.setattr(inference, "_clear_cuda_cache_safe", lambda: None)

    def score(sparse):
        attempts = []

        def fail_once(*args, **kwargs):
            attempts.append(True)
            if len(attempts) == 1:
                raise torch.cuda.OutOfMemoryError("injected bisection")
            return scorer(*args, **kwargs)

        monkeypatch.setattr(pass1, "score_bag_candidates_differentiable", fail_once)
        return serve.score_pass1_forward_v10(
            fwd,
            ms,
            toy_world["packed"],
            rows,
            [sids, sids[:0]],
            device=torch.device("cpu"),
            max_inst_per_batch=3,
            sparse_reads=sparse,
        )

    expected, baseline = score(False)
    actual, stats = score(True)
    assert stats == baseline
    assert stats["n_instances"] == 3 * len(sids) and stats["n_oom_bisections"] == 1
    assert actual[0][1] == actual[1][0] == -100
    for new, old in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(new, old)
