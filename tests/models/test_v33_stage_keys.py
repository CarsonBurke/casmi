"""Exact key reuse must preserve selected drawings, candidate order and custom chemistry."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from casmi.cache import KeyIndex
from casmi.chem import MetricKeys, metric_key
from casmi.v32 import input as serve_input
from casmi.v32.c3 import _is_standard_metric_key_fn
from casmi.v32.input import CleanQueryBag, cached_metric_key_fn
from casmi.v32.retrieval import CuratedCatalogue, WholeDBRetriever
from casmi.v33.serve_pipeline import _assemble_v33_stage1


def _prime(spellings):
    cache = MetricKeys()
    cache.keys(spellings)
    cache.refresh_keys(workers=1, min_tail=0)
    return cache


def _catalogue():
    # The enol and aldehyde have distinct row identifiers and the same competition key.
    spellings = ["C=CO", "CC=O", "C1CO1"]
    assert metric_key(spellings[0]) == metric_key(spellings[1]) != metric_key(spellings[2])
    formula = np.zeros((1, 16), np.int16)
    formula[0, :4] = (2, 4, 0, 1)
    mass = 44.02621475
    store = WholeDBRetriever(
        group_mass=np.array([mass]),
        group_off=np.array([0, 3]),
        group_formula=formula,
        smiles_heap=np.frombuffer("".join(spellings).encode(), np.uint8),
        smiles_off=np.r_[0, np.cumsum(list(map(len, spellings)))],
        ik14=np.array(["A" * 14, "B" * 14, "C" * 14], "S14"),
        flags=np.zeros(3, np.uint8),
        key_rows=np.arange(3, dtype=np.int64),
        key_vals=np.array(["X" * 14, "Y" * 14, "Z" * 14], "S14"),
    )
    bag = CleanQueryBag("q", (), mass + 1.007276, mass, "[M+H]+", "timstof")
    return store, bag, spellings


@pytest.mark.parametrize("removed", [[], [0], [1, 2]])
def test_real_assembler_uses_literal_keys_after_selection(monkeypatch, removed):
    source, bag, spellings = _catalogue()
    store = source.without_rows(removed)
    _prime(spellings)
    args = dict(curated=CuratedCatalogue.load(None), retriever=store, use_c3_analog_delta_m=False)
    reference = _assemble_v33_stage1(bag, mk_fn=metric_key, **args)
    lookup = cached_metric_key_fn()
    assert _is_standard_metric_key_fn(lookup)
    fallback = Mock(side_effect=AssertionError("an indexed row was re-keyed"))
    monkeypatch.setattr(serve_input, "metric_key", fallback)
    measured = _assemble_v33_stage1(bag, mk_fn=lookup, **args)
    assert measured["cands"] == reference["cands"]
    assert measured["seen_mk"] == reference["seen_mk"]
    assert set(lookup._hits) == {s for i, s in enumerate(spellings) if i not in removed}
    assert len(measured["cands"]) == (1 if 2 in removed else 2)
    fallback.assert_not_called()


def test_spelling_misses_tail_and_empty_keys_are_distinct(monkeypatch):
    cache = _prime(["OCC", "not-a-valid-drawing"])
    cache.keys(["CNC"])  # appended after the immutable prefix
    before = cache.index_parts()
    call = Mock(wraps=metric_key)
    monkeypatch.setattr(serve_input, "metric_key", call)
    lookup = cached_metric_key_fn()
    inputs = [" OCC ", "OCC", "CCO", "not-a-valid-drawing", "CNC", "CNC", ""]
    lookup.prefetch(inputs)
    assert not call.called
    expected = [metric_key(s.strip()) if s.strip() else None for s in inputs]
    assert [lookup(s) for s in inputs] == expected
    assert [lookup(s) for s in inputs] == expected
    assert [c.args for c in call.call_args_list] == [("CCO",), ("CNC",)]
    assert cache.index_parts() == before and len(cache) == 3


def test_stale_generation_never_serves_a_key(monkeypatch):
    cache = _prime(["CCO"])
    (version,) = KeyIndex(cache.root).versions()
    path = version / "keys.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"generation": "older"}))
    lookup = cached_metric_key_fn()
    call = Mock(wraps=metric_key)
    monkeypatch.setattr(serve_input, "metric_key", call)
    lookup.prefetch(["CCO"])
    assert lookup("CCO") == metric_key("CCO")
    call.assert_called_once_with("CCO")


def test_custom_key_function_is_never_primed():
    store, bag, spellings = _catalogue()
    _prime(spellings)
    custom = Mock(return_value="D" * 14)
    custom.prefetch.side_effect = AssertionError("must not prefetch a custom resolver")
    assert not _is_standard_metric_key_fn(custom)
    measured = _assemble_v33_stage1(
        bag,
        mk_fn=custom,
        curated=CuratedCatalogue.load(None),
        retriever=store,
        use_c3_analog_delta_m=False,
    )
    assert measured["seen_mk"] == {"D" * 14}
    assert len(measured["cands"]) == 1
    assert [c.args[0] for c in custom.call_args_list] == spellings


def test_single_calls_through_wrapper_and_eviction(monkeypatch):
    inputs = ["CCO", "COC", "CCO", "N", "CCO", "N"]
    cache = _prime(inputs[:2])
    lookup = cached_metric_key_fn()
    lookup._WINDOW = 1
    monkeypatch.setattr(serve_input, "metric_key", call := Mock(wraps=metric_key))

    def wrapper(s):
        return lookup(s)

    assert [wrapper(s) for s in inputs] == [metric_key(s) for s in inputs]
    call.assert_called_once_with("N")
    assert len(cache) == 2


def test_missing_values_reverts_to_exact_computation():
    cache = _prime(["OCC"])
    (cache.root / "key.bin").unlink()
    lookup = cached_metric_key_fn()
    assert lookup("OCC") == metric_key("OCC")
    assert not (cache.root / "key.bin").exists()


def test_concurrent_priming_keeps_each_lookup_independent(monkeypatch):
    _prime(["OCC", "CCN"])
    lookup = cached_metric_key_fn()
    real = lookup._index.lookup
    barrier = threading.Barrier(2)

    def simultaneous(*args):
        barrier.wait(timeout=5)
        return real(*args)

    monkeypatch.setattr(lookup._index, "lookup", simultaneous)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lookup.prefetch, [["OCC"], ["CCN"]]))
    assert [lookup("OCC"), lookup("CCN")] == [metric_key("OCC"), metric_key("CCN")]
