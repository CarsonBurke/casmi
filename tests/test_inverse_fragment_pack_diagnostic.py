"""Instrumentation must preserve frozen production shape fields and dispatch."""
import importlib.util
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import pytest

from casmi.inverse.data import InverseShape


def test_frozen_shape_hook_preserves_fields_and_original_fragment_dispatch(monkeypatch):
    path = Path(__file__).resolve().parents[1]/'scripts/inverse_architecture/fragment_pack_diagnostic.py'
    spec = importlib.util.spec_from_file_location('fragment_pack_diagnostic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shape = InverseShape(spectra=2, rows=2, row_len=8, peaks=3, mols=5, entries=64, ce_values=2)
    with pytest.raises(FrozenInstanceError):
        shape._fragments = lambda: None
    calls = []
    def original(self, array, factor=1):
        assert asdict(self) == asdict(shape)
        calls.append((array, factor))
        return array*factor
    monkeypatch.setattr(InverseShape, '_fragments', original)
    observed = []
    def hook(fn, *a, **kw):
        observed.append('start')
        return fn(*a, **kw)
    traced = module.with_fragment_hook(shape, hook)
    assert asdict(traced) == asdict(shape)
    assert traced.fields() == shape.fields()
    assert traced._fragments(7, factor=3) == shape._fragments(7, factor=3) == 21
    assert calls == [(7, 3), (7, 3)]
    assert observed == ['start']
    assert not hasattr(shape, 'fragment_hook')
    with pytest.raises(FrozenInstanceError):
        traced.spectra = 9
