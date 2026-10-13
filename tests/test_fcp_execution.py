"""Fail-closed feasibility decisions, without executing models or queued jobs."""
import copy
import importlib.util
import os
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("fcp_execute", Path(__file__).parents[1] / "scripts/fcp/execute.py")
EXECUTE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXECUTE)


def profiles():
    control = {"arm": "control", "mode": "train", "shape": {"rows": 97}, "source_hashes": {"src/a.py": "abc"},
               "benchmark_sha256": "bench", "ranking_manifest_sha256": "protocol", "gpu_name": "same-device",
               "held_parts": 4, "held_spectra": [100] * 4, "held_molecules": [25] * 4,
               "data_inputs": {"data/cache.npy": {"sha256": "abc", "stat": {"size": 1}}},
               "runtime_versions": {"torch": "version", "cuda": "version", "triton": "version"},
               "config": {"model": {"fragment_query_pooling": False}, "lr": .0004}}
    control.update(dict.fromkeys(EXECUTE.FINITE, True))
    control.update(dict.fromkeys(EXECUTE.COSTS, 100.))
    query = copy.deepcopy(control)
    query["arm"] = "query"
    query["config"]["model"]["fragment_query_pooling"] = True
    return control, query


def test_cost_gate_holds_each_cost_to_declared_boundary():
    control, query = profiles()
    query.update(dict.fromkeys(EXECUTE.COSTS, 150.))
    assert EXECUTE.feasibility(control, query)["passes"]
    query["ranking_steady_ema_seconds"] = 150.001
    gate = EXECUTE.feasibility(control, query)
    assert not gate["passes"]
    assert not gate["costs"]["ranking_steady_ema_seconds"]["passes"]
    assert gate["costs"]["resident_wall_ms_per_step"]["passes"]


@pytest.mark.parametrize("invalid", [False, "true", 1, None])
def test_nonpassing_numerical_diagnostic_never_allows_training(invalid):
    control, query = profiles()
    query["resident_finite_gradients"] = invalid
    with pytest.raises(ValueError, match="resident_finite_gradients"):
        EXECUTE.feasibility(control, query)


@pytest.mark.parametrize("invalid", [0., -1., float("nan"), float("inf"), True])
def test_invalid_costs_fail_closed(invalid):
    control, query = profiles()
    query["ranking_steady_raw_seconds"] = invalid
    with pytest.raises(ValueError, match="invalid profile cost"):
        EXECUTE.feasibility(control, query)


def test_different_execution_source_or_recipe_cannot_pass():
    control, query = profiles()
    query["source_hashes"] = {"src/a.py": "changed"}
    with pytest.raises(ValueError, match="unmatched profile inputs"):
        EXECUTE.feasibility(control, query)
    query["source_hashes"] = control["source_hashes"]
    query["config"]["lr"] = .002
    with pytest.raises(ValueError, match="recipes differ"):
        EXECUTE.feasibility(control, query)


def test_small_split_rehash_catches_changed_bytes_even_with_restored_metadata(tmp_path):
    api = EXECUTE.runner_api()
    mask = tmp_path / "mask.npy"
    mask.write_bytes(b"old-mask")
    inputs = {"mask.npy": {"sha256": api.file_digest(mask), "stat": api.file_stat(mask),
                           "verify_hash_each_session": True}}
    before = mask.stat()
    mask.write_bytes(b"new-mask")
    os.utime(mask, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert api.file_stat(mask) == inputs["mask.npy"]["stat"]
    with pytest.raises(ValueError, match="split input changed"):
        api.verify_data_inputs(tmp_path, inputs)


def test_large_cache_stat_verification_does_not_rehash_outside_compute_lease(tmp_path, monkeypatch):
    api = EXECUTE.runner_api()
    cache = tmp_path / "cache.npy"
    cache.write_bytes(b"immutable-cache")
    inputs = {"cache.npy": {"sha256": api.file_digest(cache), "stat": api.file_stat(cache),
                            "verify_hash_each_session": False}}
    monkeypatch.setattr(api, "file_digest", lambda _: pytest.fail("large cache was rehashed"))
    api.verify_data_inputs(tmp_path, inputs)
    cache.write_bytes(b"changed-cache")
    with pytest.raises(ValueError, match="metadata changed"):
        api.verify_data_inputs(tmp_path, inputs)
