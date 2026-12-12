"""Exercise release admission using tiny payloads, without installing or running models."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def kernel():
    path = Path(__file__).resolve().parents[2] / "kaggle/kernel/casmi_submit.py"
    spec = importlib.util.spec_from_file_location("casmi_submit_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_release(root, marker="casmi-assets.json"):
    root.mkdir(parents=True)
    payload = {marker: b"{}", "src/casmi/__init__.py": b"# payload\n", "wheels/example.whl": b"wheel"}
    for name, content in payload.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {
        "format": "casmi.release.v1",
        "files": {name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
                  for name, content in payload.items()},
    }
    (root / "casmi-release.json").write_text(json.dumps(manifest))
    return manifest


def test_verify_release_includes_markers_and_allows_dataset_metadata(kernel, tmp_path):
    make_release(tmp_path / "assets")
    (tmp_path / "assets/dataset-metadata.json").write_text('{"id": "publication metadata"}')
    kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("change,match", [
    ("modified", "SHA256 mismatch"),
    ("truncated", "size mismatch"),
    ("missing", "missing=.*example.whl"),
    ("unexpected", "unexpected=.*untracked.py"),
    ("legacy", "missing release manifest.*rebuild"),
])
def test_verify_release_rejects_incomplete_or_changed_payload(kernel, tmp_path, change, match):
    make_release(tmp_path / "assets")
    path = tmp_path / "assets/wheels/example.whl"
    if change == "modified":
        path.write_bytes(b"other")  # Same size: checking size alone must not admit this file.
    elif change == "truncated":
        path.write_bytes(b"x")
    elif change == "missing":
        path.unlink()
    elif change == "unexpected":
        (tmp_path / "assets/src/untracked.py").write_text("untracked")
    else:
        (tmp_path / "assets/casmi-release.json").unlink()
    with pytest.raises(ValueError, match=match):
        kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("name", ["../outside", "/absolute", "src/../outside", "src//file", "src\\file",
                                 "./file", "casmi-release.json", "dataset-metadata.json"])
def test_verify_release_rejects_unsafe_manifest_paths(kernel, tmp_path, name):
    manifest = make_release(tmp_path / "assets")
    manifest["files"][name] = {"sha256": "0" * 64, "bytes": 0}
    (tmp_path / "assets/casmi-release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsafe release payload path"):
        kernel.verify_release(tmp_path / "assets")


def test_verify_release_rejects_symlinks(kernel, tmp_path):
    make_release(tmp_path / "assets")
    (tmp_path / "outside").write_text("secret")
    (tmp_path / "assets/src/escape").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="unverified symlink"):
        kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("name", ["casmi-assets.json", "casmi-overlay.json", "test.parquet"])
def test_find_rejects_ambiguous_datasets(kernel, monkeypatch, tmp_path, name):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    for directory in ["first", "second"]:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / name).write_text("{}")
    with pytest.raises(ValueError, match=f"ambiguous {name}"):
        kernel.find(name)


def test_missing_optional_overlay_and_required_assets(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    assert kernel.find_optional("casmi-overlay.json") is None
    with pytest.raises(FileNotFoundError, match="casmi-assets.json not found"):
        kernel.find("casmi-assets.json")


@pytest.mark.parametrize("invalid", ["assets", "overlay"])
def test_pipeline_verifies_all_bundles_before_pip_or_copy(kernel, monkeypatch, tmp_path, invalid):
    make_release(tmp_path / "assets")
    make_release(tmp_path / "overlay", "casmi-overlay.json")
    (tmp_path / invalid / "src/casmi/__init__.py").write_text("tampered")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    calls = []
    monkeypatch.setattr(kernel.subprocess, "run", lambda *a, **kw: calls.append("run"))
    monkeypatch.setattr(kernel.shutil, "copytree", lambda *a, **kw: calls.append("copy"))
    with pytest.raises(ValueError, match="mismatch"):
        kernel.pipeline(tmp_path / "test.parquet")
    assert calls == []


def test_pipeline_verifies_once_before_install_and_copy(kernel, monkeypatch, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    make_release(overlay, "casmi-overlay.json")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    calls = []
    verify = kernel.verify_release

    def record_verify(root):
        calls.append(root.name)
        verify(root)

    def stop_at_copy(*args, **kwargs):
        calls.append("copy")
        raise RuntimeError("stop before model execution")

    monkeypatch.setattr(kernel, "verify_release", record_verify)
    monkeypatch.setattr(kernel.subprocess, "run", lambda *a, **kw: calls.append("pip"))
    monkeypatch.setattr(kernel.shutil, "copytree", stop_at_copy)
    with pytest.raises(RuntimeError, match="stop before model execution"):
        kernel.pipeline(tmp_path / "test.parquet")
    assert calls == ["assets", "overlay", "pip", "copy"]


def test_verified_legacy_runtime_failure_retains_explicit_fallback(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path)
    monkeypatch.setenv("CASMI_FULL", "1")
    (tmp_path / "test.parquet").touch()
    (tmp_path / "sample_submission.csv").write_text("molecule_id,smiles\n17,CCC\n18,CC\n")
    make_release(tmp_path / "assets")

    def fail(test, **kwargs):
        raise ValueError("legacy runtime failed")

    monkeypatch.setattr(kernel, "pipeline", fail)
    kernel.main()
    assert (tmp_path / "submission.csv").read_text() == "molecule_id,smiles\n17,CCO\n18,CCO\n"


def placeholder_run(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path / "work")
    (tmp_path / "work").mkdir()
    monkeypatch.delenv("CASMI_FULL", raising=False)
    monkeypatch.delenv(kernel.RERUN, raising=False)
    monkeypatch.setattr(kernel, "is_placeholder", lambda path: True)
    monkeypatch.setattr(kernel, "pipeline", lambda *a, **kw: pytest.fail("executed the release on the placeholder"))
    (tmp_path / "test.parquet").touch()
    (tmp_path / "sample_submission.csv").write_text("molecule_id,smiles\n17,CCC\n")


def test_placeholder_admits_but_does_not_execute_release(kernel, monkeypatch, tmp_path):
    placeholder_run(kernel, monkeypatch, tmp_path)
    make_release(tmp_path / "assets")
    kernel.main()
    assert (tmp_path / "work/submission.csv").read_text() == "molecule_id,smiles\n17,CCC\n"


def test_placeholder_fails_without_a_release_or_with_one_the_rerun_would_refuse(kernel, monkeypatch, tmp_path):
    placeholder_run(kernel, monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="casmi-assets.json"):
        kernel.main()
    make_release(tmp_path / "assets")
    add_library_source(tmp_path / "assets", requires=list(kernel.LIBRARY_DATA))
    with pytest.raises(ValueError, match="neither bundle holds"):
        kernel.main()
    assert not (tmp_path / "work/submission.csv").exists()


def add_library_source(root, requires=None, data=()):
    """Source that serves the reference library, its header's required data and the data files it carries."""
    marker = root / ("casmi-overlay.json" if (root / "casmi-overlay.json").exists() else "casmi-assets.json")
    marker.write_text(json.dumps({} if requires is None else {"requires": requires}))
    for name in ("src/casmi/data/library.py", *data):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("fixture")
    rehash_release(root)


def test_release_source_data_must_be_declared_and_held_by_a_bundle(kernel, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    make_release(overlay, "casmi-overlay.json")
    kernel.required_data(assets, overlay)  # older source declares nothing and reads its own assets
    add_library_source(overlay)
    with pytest.raises(ValueError, match="declares no required data"):
        kernel.required_data(assets, overlay)
    library = list(kernel.LIBRARY_DATA)
    add_library_source(overlay, library[:1])
    with pytest.raises(ValueError, match="does not require all of it"):
        kernel.required_data(assets, overlay)
    add_library_source(overlay, [*library, "data/db/structures.parquet"])
    with pytest.raises(ValueError, match="neither bundle holds"):
        kernel.required_data(assets, overlay)
    add_library_source(assets, None, ["data/db/structures.parquet"])
    add_library_source(overlay, [*library, "data/db/structures.parquet"], library)
    kernel.verify_release(assets)
    kernel.verify_release(overlay)
    kernel.required_data(assets, overlay)  # the overlay carries the library, the assets the database


def test_a_library_comes_whole_from_one_bundle(kernel, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    make_release(overlay, "casmi-overlay.json")
    library = list(kernel.LIBRARY_DATA)
    add_library_source(assets, None, library)
    add_library_source(overlay, library, library[:1])  # a structures table without its store
    with pytest.raises(ValueError, match="part of the reference library"):
        kernel.required_data(assets, overlay)


@pytest.mark.parametrize("name", ["data/../etc/passwd", "data/models/forward.pt", "data//library/x", "data\\x",
                                  "src/casmi/x.py", 3])
def test_required_data_names_are_plain_data_paths(kernel, tmp_path, name):
    make_release(tmp_path / "assets")
    add_library_source(tmp_path / "assets", [*kernel.LIBRARY_DATA, name], kernel.LIBRARY_DATA)
    with pytest.raises(ValueError, match="invalid required data"):
        kernel.required_data(tmp_path / "assets", None)


def test_release_sources_are_found_in_the_layer_layout(kernel, tmp_path):
    """A release staged from this tree holds `casmi.poe` and `casmi.data.library` at their layered places; the
    kernel finds them through the release's own former-name table, as it finds them at their former places in a
    release staged before the layout."""
    assets = tmp_path / "assets"
    make_release(assets)
    moved = Path(__file__).resolve().parents[2] / "src/casmi/_moved.py"
    (assets / "src/casmi").mkdir(parents=True, exist_ok=True)
    (assets / "src/casmi/_moved.py").write_bytes(moved.read_bytes())
    add_poe(assets)
    (assets / "src/casmi/pipeline").mkdir(parents=True)
    (assets / "src/casmi/poe.py").rename(assets / "src/casmi/pipeline/poe.py")
    assert kernel.module_source(assets, "casmi.poe") == assets / "src/casmi/pipeline/poe.py"
    rehash_release(assets)
    kernel.verify_release(assets)
    assert kernel.stage2_arguments(assets, None) == ["--stage2-backend", "poe", "--ranker-s2", "data/models/ranker_s2"]
    (assets / "src/casmi/pipeline/poe.py").write_text("# incompatible runtime\n")
    with pytest.raises(ValueError, match="does not match the selected runtime source"):
        kernel.stage2_arguments(assets, None)
    library = assets / "src/casmi/core/data/library.py"
    library.parent.mkdir(parents=True)
    library.write_text("fixture")
    with pytest.raises(ValueError, match="declares no required data"):
        kernel.required_data(assets, None)


def test_kernel_library_data_is_what_releases_require(kernel):
    spec = importlib.util.spec_from_file_location("casmi_build_assets_kernel_test",
                                                  Path(__file__).resolve().parents[2] / "kaggle/build_assets.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert {name for name in builder.REQUIRED if name.startswith("data/library/")} == set(kernel.LIBRARY_DATA)


def add_poe(root, marker="casmi-assets.json"):
    runtime = b"# tiny fake PoE source\n"
    payloads = {"src/casmi/poe.py": runtime, "data/models/forward.pt": b"checkpoint fixture",
                "data/models/ranker_s2/poe_artifact.json": json.dumps({"format": "casmi-poe", "version": 1,
                    "model_count": 5, "aggregation": "arithmetic_mean_scores",
                    "raw_schema": {"qid": "query_id", "ik14": "string"},
                    "runtime_source_sha256": hashlib.sha256(runtime).hexdigest(),
                    "validation": {"exact_fold_scores": True, "exact_oof_rr": True}}).encode(),
                marker: json.dumps({"stage2": {"backend": "poe", "artifact": "data/models/ranker_s2",
                                      "manifest": "data/models/ranker_s2/poe_artifact.json"}}).encode()}
    for name, value in payloads.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    rehash_release(root)


def rehash_release(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name not in {"casmi-release.json", "dataset-metadata.json"}:
            value = path.read_bytes()
            files[path.relative_to(root).as_posix()] = {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
    (root / "casmi-release.json").write_text(json.dumps({"format": "casmi.release.v1", "files": files}))


def test_explicit_legacy_and_poe_kernel_arguments(kernel, tmp_path):
    assets = tmp_path / "assets"
    make_release(assets)
    assert kernel.stage2_arguments(assets, None) == []  # Existing source keeps its old CLI.
    add_poe(assets)
    kernel.verify_release(assets)
    assert kernel.stage2_arguments(assets, None) == ["--stage2-backend", "poe", "--ranker-s2", "data/models/ranker_s2"]


@pytest.mark.parametrize("bad", ["manifest", "source", "folds", "aggregation", "validation", "backend", "path"])
def test_invalid_poe_fails_before_install_without_backend_fallback(kernel, tmp_path, monkeypatch, bad):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    artifact = assets / "data/models/ranker_s2/poe_artifact.json"
    metadata = json.loads(artifact.read_text())
    if bad == "manifest":
        artifact.unlink()
    elif bad == "source":
        (assets / "src/casmi/poe.py").write_text("# incompatible runtime\n")
    elif bad in {"backend", "path"}:
        marker = assets / "casmi-assets.json"
        header = json.loads(marker.read_text())
        header["stage2"]["backend" if bad == "backend" else "artifact"] = "unknown" if bad == "backend" else "../escape"
        marker.write_text(json.dumps(header))
    else:
        if bad == "folds":
            metadata["model_count"] = 4
        elif bad == "aggregation":
            metadata["aggregation"] = "choose_best_fold"
        else:
            metadata["validation"]["exact_oof_rr"] = False
        artifact.write_text(json.dumps(metadata))
    rehash_release(assets)  # Integrity alone does not imply backend compatibility.
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel.subprocess, "run", lambda *a, **kw: pytest.fail("installed/executed invalid PoE release"))
    with pytest.raises(ValueError):
        kernel.pipeline(tmp_path / "test.parquet")


def test_code_only_overlay_must_match_base_poe_runtime(kernel, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    add_poe(assets)
    make_release(overlay, "casmi-overlay.json")
    with pytest.raises(ValueError, match="runtime source"):
        kernel.stage2_arguments(assets, overlay)
    (overlay / "src/casmi/poe.py").write_bytes((assets / "src/casmi/poe.py").read_bytes())
    assert kernel.stage2_arguments(assets, overlay)[1] == "poe"


def test_model_overlay_owns_its_backend_instead_of_inheriting_base(kernel, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    add_poe(assets)
    make_release(overlay, "casmi-overlay.json")
    models = overlay / "data/models"
    models.mkdir(parents=True)
    (models / "forward.pt").write_bytes(b"legacy checkpoint")
    assert kernel.stage2_arguments(assets, overlay) == []


def test_valid_poe_selection_is_passed_to_runtime_without_model_execution(kernel, tmp_path, monkeypatch):
    assets = tmp_path / "inputs/assets"
    make_release(assets)
    add_poe(assets)
    monkeypatch.setattr(kernel, "INPUT", tmp_path / "inputs")
    monkeypatch.setattr(kernel, "TREE", tmp_path / "tree")
    monkeypatch.setattr(kernel, "WORK", tmp_path / "work")
    calls = []
    monkeypatch.setattr(kernel.subprocess, "run", lambda argv, **kw: calls.append(argv))
    kernel.pipeline(tmp_path / "test.parquet")
    argv = calls[-1]
    assert argv[2] == "casmi.submit"
    assert argv[argv.index("--stage2-backend") + 1] == "poe"
    assert argv[argv.index("--ranker-s2") + 1] == "data/models/ranker_s2"


@pytest.mark.parametrize("feature,asset,suffix", [("fwd_readout", "readout", "pt"),
                                                  ("env_ratio", "envprior", "npz"),
                                                  ("env_np", "envprior", "npz"),
                                                  ("env_np_min", "envprior", "npz"),
                                                  ("env_seen", "envprior", "npz")])
def test_poe_requires_and_forwards_actual_feature_producer_assets(kernel, tmp_path, feature, asset, suffix):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    artifact = assets / "data/models/ranker_s2/poe_artifact.json"
    metadata = json.loads(artifact.read_text())
    metadata["raw_schema"][feature] = "numeric"
    artifact.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=f"requires the declared {asset}"):
        kernel.stage2_arguments(assets, None)
    path = f"data/models/{asset}.{suffix}"
    marker = assets / "casmi-assets.json"
    header = json.loads(marker.read_text())
    header["stage2"]["assets"] = {asset: path}
    marker.write_text(json.dumps(header))
    with pytest.raises(ValueError, match=f"declared {asset}"):
        kernel.stage2_arguments(assets, None)
    (assets / path).write_bytes(b"tiny producer fixture")
    argv = kernel.stage2_arguments(assets, None)
    assert argv[argv.index(f"--{asset}") + 1] == path


def test_poe_curated_table_is_required_but_not_a_runtime_argument(kernel, tmp_path):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    artifact = assets / "data/models/ranker_s2/poe_artifact.json"
    metadata = json.loads(artifact.read_text())
    metadata["raw_schema"]["in_chebi"] = "boolean"
    artifact.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="requires the declared curated"):
        kernel.stage2_arguments(assets, None)
    path = "data/db/curated_flags.parquet"
    marker = assets / "casmi-assets.json"
    header = json.loads(marker.read_text())
    header["stage2"]["assets"] = {"curated": path}
    marker.write_text(json.dumps(header))
    (assets / path).parent.mkdir(parents=True, exist_ok=True)
    (assets / path).write_bytes(b"tiny table fixture")
    assert "--curated" not in kernel.stage2_arguments(assets, None)


def test_declared_prior_shift_asset_becomes_its_runtime_argument(kernel, tmp_path):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    path = "data/models/prior_shift.json"
    marker = assets / "casmi-assets.json"
    header = json.loads(marker.read_text())
    header["stage2"]["assets"] = {"prior_shift": path}
    marker.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="declared prior_shift"):
        kernel.stage2_arguments(assets, None)
    (assets / path).write_text("{}")
    argv = kernel.stage2_arguments(assets, None)
    assert argv[argv.index("--prior-shift") + 1] == path
    header["stage2"]["assets"] = {"prior_shift": "data/models/elsewhere.json"}
    marker.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="prior_shift"):
        kernel.stage2_arguments(assets, None)


def test_declared_poe_pipeline_failure_preserves_prior_submission(kernel, tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    (tmp_path / "test.parquet").touch()
    prior = tmp_path / "submission.csv"
    prior.write_text("existing reviewed output\n")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path)
    monkeypatch.setenv("CASMI_FULL", "1")

    def fail(test, **kwargs):
        raise ValueError("deliberate inference failure")

    monkeypatch.setattr(kernel, "pipeline", fail)
    monkeypatch.setattr(kernel, "write_fallback", lambda *a: pytest.fail("silent wrong-answer fallback"))
    with pytest.raises(ValueError, match="deliberate inference failure"):
        kernel.main()
    assert prior.read_text() == "existing reviewed output\n"


def test_tampered_declared_header_cannot_downgrade_to_legacy_fallback(kernel, tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    (assets / "casmi-assets.json").write_text("{}")  # Remove declaration, leaving its content receipt stale.
    (tmp_path / "test.parquet").touch()
    prior = tmp_path / "submission.csv"
    prior.write_text("prior output\n")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path)
    monkeypatch.setenv("CASMI_FULL", "1")
    monkeypatch.setattr(kernel, "write_fallback", lambda *a: pytest.fail("fallback after unverified header"))
    with pytest.raises(ValueError, match="mismatch"):
        kernel.main()
    assert prior.read_text() == "prior output\n"


def test_poe_payload_without_backend_declaration_is_not_a_legacy_bundle(kernel, tmp_path):
    assets = tmp_path / "assets"
    make_release(assets)
    add_poe(assets)
    (assets / "casmi-assets.json").write_text("{}")
    rehash_release(assets)
    with pytest.raises(ValueError, match="explicit stage-2 backend declaration"):
        kernel.stage2_arguments(assets, None)


def test_guided_stage1_is_explicit_optional_and_passes_fixed_budgets(kernel, tmp_path):
    assets = tmp_path / "assets"
    make_release(assets)
    assert kernel.guided_arguments(assets, None) == []
    marker = assets / "casmi-assets.json"
    marker.write_text(json.dumps({"stage1_guided": "data/models/ranker_guided", "guided_k": 20, "guided_refs": 5}))
    with pytest.raises(ValueError, match="guided Stage-1 ranker"):
        kernel.guided_arguments(assets, None)
    (assets / "data/models/ranker_guided").mkdir(parents=True)
    assert kernel.guided_arguments(assets, None) == ["--ranker-guided", "data/models/ranker_guided",
                                                  "--guided-k", "20", "--guided-refs", "5"]
    header = json.loads(marker.read_text())
    header["guided_k"] = True
    marker.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="positive declared integers"):
        kernel.guided_arguments(assets, None)


def test_code_overlay_inherits_model_owners_guided_configuration(kernel, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    make_release(overlay, "casmi-overlay.json")
    (assets / "data/models/ranker_guided").mkdir(parents=True)
    (assets / "casmi-assets.json").write_text(json.dumps({"stage1_guided": "data/models/ranker_guided",
                                                       "guided_k": 20, "guided_refs": 5}))
    assert kernel.guided_arguments(assets, overlay)[1] == "data/models/ranker_guided"
    (overlay / "data/models").mkdir(parents=True)
    assert kernel.guided_arguments(assets, overlay) == []
