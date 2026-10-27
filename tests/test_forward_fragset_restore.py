"""Configuration/state compatibility only; no neural forward or CUDA execution."""
from dataclasses import asdict

import pytest
import torch

from casmi.forward.model import ForwardConfig, ForwardModel


def small(**extra):
    return ForwardConfig(d_model=16, d_pair=8, n_heads=4, n_layers=6, **extra)


def test_active_fragment_blocks_preserve_shared_schema_and_require_all_trained_keys():
    with torch.device('meta'):
        baseline = ForwardModel(small())
        active = ForwardModel(small(frag_layers=2))
        restored = ForwardModel(small(frag_layers=2))
    b, a = baseline.state_dict(), active.state_dict()
    assert len(b) == 140 and len(a) == 166
    assert len(active.frag_set) == 2 and not baseline.frag_set
    assert {k: tuple(v.shape) for k, v in b.items()} == {k: tuple(a[k].shape) for k in b}
    assert len(a.keys() - b.keys()) == 26
    assert all(k.startswith('frag_set.') for k in a.keys() - b.keys())
    result = restored.load_state_dict(a, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    incomplete = dict(a)
    incomplete.pop('frag_set.0.rel_bias')
    with pytest.raises(RuntimeError, match='frag_set.0.rel_bias'):
        restored.load_state_dict(incomplete, strict=True)
    assert all(t.device.type == 'meta' for t in a.values())
    assert not torch.cuda.is_initialized()


def test_unknown_or_unsupported_historical_recipe_is_never_silently_filtered():
    with pytest.raises(TypeError):
        ForwardConfig(unknown_model_recipe=True)
    for field, value in [('film_centre', True), ('film_centre_decay', .9),
                         ('lib_dropout', .1), ('disc', True), ('disc_hidden', 32)]:
        with pytest.raises(ValueError, match=field):
            small(**{field: value})
    with pytest.raises(ValueError, match='frag_heads'):
        small(frag_layers=2, frag_heads=3)
    with pytest.raises(ValueError, match='frag_layers'):
        small(frag_layers=True)
    assert ForwardConfig(d_pair=3).frag_layers == 0


def test_legacy_missing_defaults_normalize_without_accepting_a_recipe_change():
    current = asdict(small())
    legacy = dict(current)
    for field in ('film_centre', 'film_centre_decay', 'lib_dropout', 'disc',
                  'disc_hidden', 'frag_layers', 'frag_heads'):
        legacy.pop(field)
    assert asdict(ForwardConfig(**legacy)) == current
    assert asdict(ForwardConfig(**(legacy | {'frag_layers': 2}))) != current
    with pytest.raises(TypeError):
        ForwardConfig(**(legacy | {'unknown_model_recipe': True}))
    with pytest.raises(ValueError, match='disc'):
        ForwardConfig(**(legacy | {'disc': True}))
