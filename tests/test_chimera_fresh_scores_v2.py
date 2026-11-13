"""Changed producer source invalidates whole families; fixed data never adapts."""

import hashlib
from pathlib import Path

import polars as pl
import pytest

from casmi.studies import chimera_fresh_scores_v2 as v2


def rows():
    return pl.DataFrame({"qid": [0, 0], "ik14": ["first", "second"], "smiles": ["CCO", "COC"],
                         "formula": ["C2H6O"] * 2, "mono": [46.] * 2, "query_mass": [46.] * 2}).cast({"qid": pl.UInt32})


def test_source_change_means_zero_cached_and_full_union_rescore():
    old = {"/model.py": "old", "/fixed.parquet": "data", "/best.pt": "weights"}
    new = old | {"/model.py": "current"}
    admission = v2.cache_admission(old, ["/model.py"], new, {"torch": "same"}, {"torch": "same"}, "/best.pt")
    frame = rows()
    cached, missing, possible = v2.admitted_cache(frame, frame.with_columns(score=pl.Series([1., None])), ["score"], admission)
    assert len(cached) == 0 and possible == 2
    assert missing.equals(frame.sort(v2.frozen.PHYSICAL))
    assert admission["decision"] == "rescore_entire_family"
    assert admission["reasons"] == [{"kind": "source_changed", "path": "/model.py", "old_sha256": "old",
                                     "current_sha256": "current"}]


def test_missing_dependency_binding_rescores_even_if_known_model_source_matches():
    admission = v2.cache_admission({"/model.py": "same"}, ["/model.py", "/math.py"],
                                    {"/model.py": "same", "/math.py": "now"}, {}, {})
    assert admission["reuse_allowed"] is False
    assert admission["reasons"][0] == {"kind": "source_binding_missing", "path": "/math.py",
                                       "old_sha256": None, "current_sha256": "now"}


def test_full_matching_source_data_and_runtime_can_reuse_genuine_null():
    refs = {"/model.py": "same", "/fixed.parquet": "same-data"}
    admission = v2.cache_admission(refs, ["/model.py"], refs, {"torch": "same"}, {"torch": "same"})
    cached, missing, possible = v2.admitted_cache(rows(), rows().with_columns(score=pl.Series([1., None])), ["score"], admission)
    assert admission["reuse_allowed"] is True
    assert len(cached) == possible == 2 and len(missing) == 0
    assert cached["score"].to_list() == [1., None]


@pytest.mark.parametrize("path,kind", [("/fixed.parquet", "fixed data"), ("/best.pt", "checkpoint")])
def test_fixed_inputs_hard_fail_instead_of_rescoring(path, kind):
    with pytest.raises(ValueError, match=kind):
        v2.cache_admission({path: "old"}, [], {path: "changed"}, {}, {}, "/best.pt")


def test_missing_runtime_binding_is_not_inferred_from_default_off_tests():
    decision = v2.cache_admission({"/model.py": "same"}, ["/model.py"], {"/model.py": "same"},
                                   None, {"precision": "native_cuda_bfloat16"})
    assert decision["reuse_allowed"] is False
    assert decision["reasons"][0]["kind"] == "runtime_binding_missing"


def test_dependency_closure_includes_function_imports_and_relative_math(tmp_path):
    package = tmp_path / "src/casmi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .package_math import constant\n")
    (package / "package_math.py").write_text("constant=1\n")
    (package / "score.py").write_text("from casmi.math import value\ndef run():\n    from casmi.data import load\n")
    (package / "math.py").write_text("from .leaf import value\n")
    (package / "leaf.py").write_text("value=1\n")
    (package / "data.py").write_text("def load(): pass\n")
    actual = v2.source_closure(["casmi.score"], tmp_path)
    assert {p.name for p in actual} == {"__init__.py", "score.py", "math.py", "leaf.py", "data.py", "package_math.py"}


def test_fixed_checkpoint_selection_also_matches_parent_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "ROOT", tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"inputs":{"inverse_mined8x":{"sha256":"inv"},"forward_v2":{"sha256":"fwd"}}}')
    monkeypatch.setattr(v2, "BASE_MANIFEST", manifest)
    inv = str(tmp_path / "runs/inverse/v3_mined8x/best.pt")
    fwd = str(tmp_path / "runs/forward/v2/best.pt")
    records = {"inverse_00of01": {"references": {inv: "inv"}}, "forward_00of01": {"references": {fwd: "fwd"}}}
    v2.fixed_checkpoint_check(records, {inv: "inv", fwd: "fwd"})
    with pytest.raises(ValueError, match="fixed program checkpoint"):
        v2.fixed_checkpoint_check(records, {inv: "other", fwd: "fwd"})


def test_v1_source_archive_remains_byte_identical():
    assert hashlib.sha256(Path(v2.frozen.__file__).read_bytes()).hexdigest() == \
        "94c05c751dba482667ee798949c940d6f84d29698a44bde01754acb7d56f1e80"


def test_runtime_binds_numerical_and_compiler_dependencies_without_using_cuda():
    import torch

    initialized = torch.cuda.is_initialized()
    runtime = v2.runtime_fingerprint([])
    assert torch.cuda.is_initialized() == initialized
    assert {"numba", "llvmlite", "ms_entropy", "triton", "pyarrow", "scipy"} <= set(runtime["external_versions"])
    assert set(runtime["compiler"]["host"]) == {"CC", "CXX"}
    assert runtime["torch_build_config"] and runtime["compile_policy"] == v2.COMPILE_POLICY
