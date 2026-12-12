"""A signed training export may read only its own versioned spelling index."""

from unittest.mock import Mock

import pytest
from test_molstore import _full_store
from test_v33_masked_runner import _mixed_masked_inputs

from casmi.cache import CACHE
from casmi.chem import MetricKeys, metric_key
from casmi.molstore import mol_cache
from casmi.v32 import input as serve_input
from casmi.v33 import serve_pipeline as serve


def _snapshot(directory):
    return {
        path.relative_to(directory): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_isolated_runner_can_reuse_only_declared_training_cache(tmp_path, monkeypatch):
    args = _mixed_masked_inputs()
    shared = tmp_path / "shared"
    _full_store(mol_cache(shared).root, ["CCC"])
    cache = MetricKeys(shared / CACHE.name / MetricKeys.NAME)
    drawings = [row["smiles"] for row in args["curated"].missing_rows]
    cache.keys(drawings)
    cache.refresh_keys(workers=1, min_tail=0)
    before = _snapshot(cache.root)
    assert cache.root != MetricKeys().root
    fallback = Mock(wraps=metric_key)
    monkeypatch.setattr(serve_input, "metric_key", fallback)

    def export(name, training_cache):
        capture = serve.ServeSlateCapture(
            export_dir=tmp_path / name,
            provenance={"checkpoint_sha256": "a" * 64, "catalogue_exclusions_sha256": "b" * 64},
            training_cache=training_cache,
        )
        serve.run_v33_serving(
            **args, output_csv=tmp_path / "forbidden.csv", chunk_size=2, slate_capture=capture
        )
        return capture.digests

    reference = export("fresh", None)
    assert {c.args[0] for c in fallback.call_args_list} == set(drawings)
    fallback.reset_mock()
    assert export("training", shared) == reference
    fallback.assert_not_called()
    assert _snapshot(cache.root) == before
    # Even after a training export in the same process, replay remains isolated.
    assert export("again", None) == reference
    assert {c.args[0] for c in fallback.call_args_list} == set(drawings)


@pytest.mark.parametrize("kind", ["absent", "unindexed", "wrong_version"])
def test_explicit_root_misses_use_exact_chemistry_without_touching_either_store(tmp_path, monkeypatch, kind):
    shared = tmp_path / "training"
    shared.mkdir()
    drawing = "C=CO"
    default = MetricKeys()
    default.keys([drawing])
    default.refresh_keys(workers=1, min_tail=0)
    if kind != "absent":
        version = CACHE.name if kind == "unindexed" else "rdkit-other"
        external = MetricKeys(shared / version / MetricKeys.NAME)
        external.keys([drawing])
        if kind == "wrong_version":
            external.refresh_keys(workers=1, min_tail=0)

    before = _snapshot(shared), _snapshot(default.root)
    fallback = Mock(wraps=metric_key)
    monkeypatch.setattr(serve_input, "metric_key", fallback)
    other = serve_input.cached_metric_key_fn(cache_root=shared)
    other.prefetch([drawing])
    assert (
        other(drawing) == other(drawing) == serve_input.cached_metric_key_fn()(drawing) == metric_key(drawing)
    )
    fallback.assert_called_once_with(drawing)
    assert (_snapshot(shared), _snapshot(default.root)) == before
