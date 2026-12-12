"""Release staging rejects partial models and publishes independent verified snapshots."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def builder():
    spec = importlib.util.spec_from_file_location("casmi_build_assets_test", ROOT / "kaggle/build_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_files_are_found_on_either_side_of_the_layer_layout(builder, tmp_path):
    """This tree holds `casmi.poe` at its layered place; an archived tree from before the layout at its former one,
    and a module either lacks is placed where that tree's own layout would put it."""
    assert builder.source_file(ROOT / "src", "casmi.poe") == ROOT / "src/casmi/pipeline/poe.py"
    assert builder.source_file(ROOT / "src", "casmi.isoformer.kaggle_serve") == (
        ROOT / "src/casmi/models/isoformer/kaggle_serve.py")
    archive = tmp_path / "archive/src"
    (archive / "casmi/omni").mkdir(parents=True)
    (archive / "casmi/omni/serve.py").write_text("READ = True\n")
    assert builder.source_file(archive, "casmi.omni.serve") == archive / "casmi/omni/serve.py"
    assert builder.source_file(archive, "casmi.data.mirrors") == archive / "casmi/data/mirrors.py"
    (archive / "casmi/_moved.py").write_bytes((ROOT / "src/casmi/_moved.py").read_bytes())
    assert builder.source_file(archive, "casmi.omni.serve") == archive / "casmi/omni/serve.py"
    assert builder.source_file(archive, "casmi.data.mirrors") == archive / "casmi/core/data/mirrors.py"


def test_release_snapshot_does_not_follow_live_file_edits(builder, tmp_path):
    live = tmp_path / "live.txt"
    live.write_text("original")
    release = tmp_path / "release"
    builder.publish(release, lambda target: builder.snapshot(live, target / "model.txt"))
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert manifest["format"] == "casmi.release.v1"
    assert manifest["files"] == {"model.txt": builder.file_digest(release / "model.txt")}
    assert live.stat().st_ino != (release / "model.txt").stat().st_ino
    live.write_text("modified")
    assert (release / "model.txt").read_text() == "original"


def test_isoformer_binding_requires_the_exact_shared_backbone(builder, tmp_path):
    import torch

    recorded = tmp_path / "recorded.pt"
    shared = tmp_path / "shared.pt"
    head = tmp_path / "head.pt"
    recorded.write_bytes(b"same Omni weights")
    shared.write_bytes(recorded.read_bytes())
    torch.save({"model_config": {}, "model": {"param": torch.ones(1)}, "backbone_ckpt": str(recorded)}, head)
    binding = builder.isoformer_binding(head, shared)
    assert binding == {"format": "casmi.isoformer.shared.v1", "checkpoint": "isoformer.pt", "precision": "fp16",
                       "checkpoint_sha256": builder.file_digest(head)["sha256"],
                       "backbone_sha256": builder.file_digest(shared)["sha256"]}
    shared.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="match the shared release byte for byte"):
        builder.isoformer_binding(head, shared)


def test_live_isoformer_binding_refuses_native_only_flash_analog(builder, tmp_path):
    import torch

    head = tmp_path / "head.pt"
    backbone = tmp_path / "omni.pt"
    backbone.write_bytes(b"frozen Omni")
    torch.save({"model_config": {"library_analog": True, "library_donor_readout": True, "library_flash_analog": True},
                "model": {"param": torch.ones(1)}, "backbone_ckpt": str(backbone)}, head)
    with pytest.raises(ValueError, match="live IsoFormer producer"):
        builder.isoformer_binding(head, backbone, donor_width=25)


def test_isoformer_release_binds_a_separate_backbone_and_gates_missing_library(builder, tmp_path, monkeypatch):
    import polars as pl
    import torch

    from casmi.isoformer import kaggle_serve, serve

    incumbent = tmp_path / "incumbent.pt"
    backbone = tmp_path / builder.ISOFORMER_BACKBONE
    head = tmp_path / builder.ISOFORMER_CHECKPOINT
    omni = {"adducts": ["[M+H]+"], "emission": "kinetics"}
    for path, weight in ((incumbent, 0.), (backbone, 1.)):
        torch.save({"omni": omni, "model": {"weight": torch.tensor(weight)}}, path)
    checkpoint = {"model_config": {"library_analog": True}, "model": {"weight": torch.ones(1)},
                  "backbone_ckpt": str(backbone)}
    torch.save(checkpoint, head)
    binding = builder.isoformer_binding(head, backbone, incumbent=incumbent)
    assert binding["backbone"] == backbone.name
    assert binding["backbone_sha256"] == builder.file_digest(backbone)["sha256"]
    assert binding["backbone_sha256"] != builder.file_digest(incumbent)["sha256"]
    assert binding["requires_library"] is True
    assert "live_donor_width" not in binding
    with pytest.raises(ValueError, match="enabled LibraryDonorReadout"):
        builder.isoformer_binding(head, backbone, donor_width=25)
    torch.save(checkpoint | {"model_config": {"library_analog": True, "library_donor_readout": True}}, head)
    assert builder.isoformer_binding(head, backbone, donor_width=25)["live_donor_width"] == 25
    with pytest.raises(ValueError, match="integer from 4 to 25"):
        builder.isoformer_binding(head, backbone, donor_width=26)
    torch.save(checkpoint, head)
    release = tmp_path / "omni.json"
    release.write_text(json.dumps({"ckpt": incumbent.name, "precision": "fp16", "isoformer": binding}))
    with pytest.raises(ValueError, match="signed live evidence"):
        kaggle_serve.run(tmp_path, tmp_path / "absent.parquet", tmp_path / "score.parquet", tmp_path, 1)

    checkpoint["model_config"] = {}
    torch.save(checkpoint, head)
    binding = builder.isoformer_binding(head, backbone, incumbent=incumbent)
    release.write_text(json.dumps({"ckpt": incumbent.name, "precision": "fp16", "isoformer": binding}))
    keys = pl.DataFrame({"qid": [1], "ik14": ["X"]})
    keys.with_columns(ok=pl.lit(True)).write_parquet(tmp_path / "table.parquet")
    proposals = tmp_path / "proposals.parquet"
    keys.with_columns(*(pl.lit(1.).alias(name) for name in kaggle_serve.READERS), mkey=pl.lit("X")).write_parquet(proposals)
    monkeypatch.setattr(kaggle_serve, "configure_fp16", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(serve, "score_packed", lambda *_args, **kwargs: kwargs)
    result = kaggle_serve.run(tmp_path, proposals, tmp_path / "score.parquet", tmp_path, 1)
    assert result["backbone"] == backbone
    assert result["backbone_sha"] == binding["backbone_sha256"]
    torch.save({"omni": omni | {"adducts": ["[M+Na]+"]}}, incumbent)
    with pytest.raises(ValueError, match="counted kinetic adduct vocabulary"):
        builder.isoformer_binding(head, backbone, incumbent=incumbent)


@pytest.mark.slow(reason="starts isolated archived readers for complete and incomplete checkpoints")
def test_isoformer_archive_checks_the_enabled_readout_weights(builder, tmp_path):
    from dataclasses import asdict

    import torch

    from casmi.isoformer.model import IsoFormer, IsoFormerConfig

    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "src").symlink_to(ROOT / "src")
    config = IsoFormerConfig(d_model=32, n_heads=4, d_mol=32, d_row=16, cross_heads=4, q_layers=1, ax_layers=1,
                             library_analog=True, library_separate_alignments=True, library_donor_readout=True)
    state = IsoFormer(config).state_dict()
    head = tmp_path / "head.pt"
    imports = "from casmi.isoformer.serve import score_packed"
    checkpoint = {"model_config": asdict(config), "model": state, "backbone_ckpt": "omni.pt"}
    torch.save(checkpoint, head)
    builder._check_omni_archive(archive, imports, head)
    with pytest.raises(ValueError, match="beam shadow requires an ABSENT head"):
        builder._check_omni_archive(archive, imports, head, beam_shadow=True)

    incomplete = {name: value for name, value in state.items() if not name.startswith("library_donor.")}
    torch.save(checkpoint | {"model": incomplete}, head)
    with pytest.raises(ValueError, match="library_donor"):
        builder._check_omni_archive(archive, imports, head)


def test_isoformer_release_rejects_a_renamed_retracted_head(builder, tmp_path, monkeypatch):
    from casmi.isoformer import checkpoints

    copied = tmp_path / "portable.pt"
    copied.write_bytes(b"a copy of retracted weights")
    monkeypatch.setattr(checkpoints, "RETRACTED_STAGE2", {builder.file_digest(copied)["sha256"]})
    with pytest.raises(ValueError, match="retracted IsoFormer Stage 2 checkpoint"):
        builder.isoformer_binding(copied, tmp_path / "omni.pt")


def test_isoformer_release_requires_padding_safe_weights_and_frozen_backbone(builder, tmp_path):
    import torch

    backbone = tmp_path / "omni.pt"
    backbone.write_bytes(b"Omni base")
    head = tmp_path / "head.pt"
    model = {"model_config": {"row_context": True}, "model": {"row_context.weight": torch.ones(1)},
             "backbone_ckpt": str(backbone)}
    torch.save(model, head)
    with pytest.raises(ValueError, match="predates the padding fix"):
        builder.isoformer_binding(head, backbone)
    model["row_context_format"] = 1
    torch.save(model, head)
    assert builder.isoformer_binding(head, backbone)["row_context_format"] == 1
    model["train_config"] = {"unfreeze_backbone_mode": "partial"}
    torch.save(model, head)
    with pytest.raises(ValueError, match="requires a frozen Omni backbone"):
        builder.isoformer_binding(head, backbone)


def test_entropy_projection_staging_binds_native_source_and_payload(builder, tmp_path):
    base = staged_base(builder, tmp_path / "base", [])
    overlay = tmp_path / "overlay"
    analogs = overlay / "src/casmi/analogs.py"
    analogs.parent.mkdir(parents=True)
    analogs.write_bytes(b"frozen source")
    spectra = analogs.with_name("spectra.py")
    spectra.write_bytes(b"frozen corpus")
    mount = tmp_path / "h1/runtime/mount.json"
    mount.parent.mkdir(parents=True)
    mount.write_text(json.dumps({"assets_manifest": builder.file_digest(base / builder.RELEASE),
                                 "native_source": {f"casmi/{p.name}": builder.file_digest(p) for p in (analogs, spectra)}}))
    reference = mount.parent.parent / "entropy_reference"
    reference.mkdir()
    usable = reference / "usable.sha256"
    usable.write_bytes(b"mask digest")
    marker = reference / "complete.json"
    marker.write_text(json.dumps({"phase": "entropy_reference", "inputs": {"runtime/mount.json": builder.file_digest(mount)},
                                  "outputs": {"usable.sha256": builder.file_digest(usable)}}))
    output = tmp_path / "staged"

    binding = builder.stage_entropy_reference(reference, output, base, overlay)
    assert binding["receipt_sha256"] == builder.file_digest(marker)["sha256"]
    assert (output / usable.name).read_bytes() == usable.read_bytes()
    analogs.write_bytes(b"changed")
    with pytest.raises(ValueError, match="another frozen reference corpus or search implementation"):
        builder.stage_entropy_reference(reference, tmp_path / "wrong-native", base, overlay)
    analogs.write_bytes(b"frozen source")
    spectra.write_bytes(b"changed")
    with pytest.raises(ValueError, match="another frozen reference corpus or search implementation"):
        builder.stage_entropy_reference(reference, tmp_path / "wrong-spectrum-reader", base, overlay)
    spectra.write_bytes(b"frozen corpus")
    usable.write_bytes(b"alteredxxxx")
    with pytest.raises(ValueError, match="payload differs"):
        builder.stage_entropy_reference(reference, tmp_path / "bad-payload", base, overlay)


NATIVE_ANALOGS = """\"\"\"Analogs.\"\"\"
import numpy as np

TOL_DA = 0.01


def build_index(store):
    return np.sort(store)


def _feature_chunk(x):
    return x


def analog_features(x):
    return _feature_chunk(x)
"""
WITHHOLDING = NATIVE_ANALOGS.replace("import numpy as np", "import numpy as np\nfrom os import fspath").replace(
    "    return _feature_chunk(x)", "    return _feature_chunk(own_keys(x))") + """

def own_keys(x):
    return fspath(x)
"""


def test_a_served_analogs_differing_only_on_the_feature_side_is_search_equivalent(builder):
    assert builder.search_equivalent(NATIVE_ANALOGS, WITHHOLDING) == ["analog_features", "fspath", "own_keys"]
    for bad in (NATIVE_ANALOGS.replace("np.sort(store)", "store"),  # the index build
                NATIVE_ANALOGS.replace("TOL_DA = 0.01", "TOL_DA = 0.02"),  # what the search reads
                NATIVE_ANALOGS + "\nfrom os import path as build_index\n",  # an import rebinding the build
                NATIVE_ANALOGS + "\nnp = None\n",  # a definition rebinding an import
                NATIVE_ANALOGS.replace("import numpy as np\n", ""),  # an import the rest reads, gone
                NATIVE_ANALOGS + "\nprint(TOL_DA)\n"):  # any other top-level statement
        with pytest.raises(ValueError, match="beyond the feature side"):
            builder.search_equivalent(NATIVE_ANALOGS, bad)


def test_only_the_audited_entropy_stamp_loader_is_search_equivalent(builder):
    served = (ROOT / "kaggle/overlay_s2o/src/casmi/analogs.py").read_text()
    original, indexed = served.split("class _IndexedEntropySearch(", 1)
    native = original + "@cache\ndef _index" + indexed.split("@cache\ndef _index", 1)[1]
    native = native.replace("cache, cached_property", "cache").replace("from threading import local\n", "")
    native = native.replace("core = _IndexedEntropySearch()", "core = FlashEntropySearchCore()")
    assert "_index" in builder.search_equivalent(native, served)
    with pytest.raises(ValueError, match="beyond the feature side"):
        builder.search_equivalent(native, served.replace("<= masses[-1] <= 8192", "<= masses[-1] <= 1e9"))
    with pytest.raises(ValueError, match="beyond the feature side"):
        builder.search_equivalent(native.replace('np.load(path / "mols.npy")', 'np.load(path / "rows.npy")'), served)
    with pytest.raises(ValueError, match="audited stamp source"):
        builder.search_equivalent(served, served.replace("from threading import local", "from threading import Lock as local"))


def test_entropy_projection_stages_under_a_feature_side_patch_of_the_frozen_source(builder, tmp_path):
    base = staged_base(builder, tmp_path / "base", [])
    frozen, overlay = tmp_path / "frozen", tmp_path / "overlay"
    for tree, analogs in ((frozen, NATIVE_ANALOGS), (overlay, WITHHOLDING)):
        (tree / "src/casmi").mkdir(parents=True)
        (tree / "src/casmi/analogs.py").write_text(analogs)
        (tree / "src/casmi/spectra.py").write_text("frozen corpus")
    mount = tmp_path / "h1/runtime/mount.json"
    mount.parent.mkdir(parents=True)
    mount.write_text(json.dumps({"assets_manifest": builder.file_digest(base / builder.RELEASE), "native_source": {
        f"casmi/{n}": builder.file_digest(frozen / "src/casmi" / n) for n in ("analogs.py", "spectra.py")}}))
    reference = mount.parent.parent / "entropy_reference"
    reference.mkdir()
    (reference / "usable.sha256").write_text("mask digest")
    (reference / "complete.json").write_text(json.dumps({
        "phase": "entropy_reference", "inputs": {"runtime/mount.json": builder.file_digest(mount)},
        "outputs": {"usable.sha256": builder.file_digest(reference / "usable.sha256")}}))

    with pytest.raises(ValueError, match="another frozen reference corpus or search implementation"):
        builder.stage_entropy_reference(reference, tmp_path / "unbound", base, overlay)  # no frozen tree to read
    binding = builder.stage_entropy_reference(reference, tmp_path / "staged", base, overlay, frozen)
    assert binding["search_equivalent"]["casmi/analogs.py"] == {
        "native_sha256": builder.file_digest(frozen / "src/casmi/analogs.py")["sha256"],
        "served_sha256": builder.file_digest(overlay / "src/casmi/analogs.py")["sha256"],
        "differs_in": ["analog_features", "fspath", "own_keys"]}
    (overlay / "src/casmi/analogs.py").write_text(WITHHOLDING.replace("np.sort(store)", "store"))
    with pytest.raises(ValueError, match="beyond the feature side"):
        builder.stage_entropy_reference(reference, tmp_path / "search-changed", base, overlay, frozen)
    (overlay / "src/casmi/analogs.py").write_text(WITHHOLDING)
    (overlay / "src/casmi/spectra.py").write_text("changed")  # the spectrum reader has no such allowance
    with pytest.raises(ValueError, match="another frozen reference corpus or search implementation"):
        builder.stage_entropy_reference(reference, tmp_path / "reader-changed", base, overlay, frozen)


def test_failed_stage_preserves_release_and_success_preserves_backup(builder, tmp_path):
    release = tmp_path / "release"
    builder.publish(release, lambda target: (target / "model").write_text("old"))
    previous = (release / builder.RELEASE).read_bytes()

    def fail(target):
        (target / "model").write_text("partial")
        raise ValueError("failed gate")

    with pytest.raises(ValueError, match="failed gate"):
        builder.publish(release, fail)
    assert (release / "model").read_text() == "old"
    assert (release / builder.RELEASE).read_bytes() == previous
    assert not list(tmp_path.glob(".release.staging-*"))
    builder.publish(release, lambda target: (target / "model").write_text("new"))
    backup, = tmp_path.glob("release.previous-*")
    assert (backup / "model").read_text() == "old"
    assert (release / "model").read_text() == "new"


def test_mutating_source_during_copy_aborts_release(builder, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_text("original")
    run = builder.subprocess.run

    def copy_then_modify(*args, **kwargs):
        result = run(*args, **kwargs)
        source.write_text("modified")
        return result

    monkeypatch.setattr(builder.subprocess, "run", copy_then_modify)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.publish(tmp_path / "release", lambda target: builder.snapshot(source, target / "model"))
    assert not (tmp_path / "release").exists()


def test_legacy_export_requires_exact_explicit_fold_count(builder, tmp_path, monkeypatch):
    for fold in range(4):
        (tmp_path / f"fold{fold}.txt").write_text("fixture")
    monkeypatch.setattr(builder, "load_boosters", lambda *args, **kwargs: pytest.fail("loaded incomplete ensemble"))
    with pytest.raises(ValueError, match="explicit --legacy-folds"):
        builder.validate_ranker(tmp_path, None)
    with pytest.raises(ValueError, match="declared 5 folds"):
        builder.validate_ranker(tmp_path, 5)
    (tmp_path / "fold4.txt").write_text("fixture")
    monkeypatch.setattr(builder, "load_boosters", lambda *args, **kwargs: [object()] * 5)
    result = builder.validate_ranker(tmp_path, 5)
    assert result == {"folds": 5, "kind": "legacy", "producer_provenance": "unavailable; explicit fold count only"}


def test_managed_incomplete_ranker_rejected_even_with_legacy_override(builder, tmp_path):
    # A managed directory can never fall back to accepting an arbitrary partial fold set.
    (tmp_path / "contract.json").write_text(json.dumps({"format": "casmi.ranker.v1", "folds": 5,
                                                        "features": ["x"], "receipt": {}}))
    (tmp_path / "fold0.txt").write_text("partial")
    with pytest.raises(ValueError, match="metadata"):
        builder.validate_ranker(tmp_path, 1)


def staged_base(builder, root, files=None):
    """Published base assets holding `files` (every required data file by default)."""
    def build(out):
        (out / "casmi-assets.json").write_text("{}")
        for rel in builder.REQUIRED if files is None else files:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_text("fixture")
    builder.publish(root, build)
    return root


def test_overlay_requires_its_source_data_from_the_base_or_itself(builder, tmp_path, monkeypatch):
    """An overlay whose source reads the reference library is refused at staging on a base without it."""
    (tmp_path / "src/casmi").mkdir(parents=True)
    (tmp_path / "src/casmi/__init__.py").write_text("fixture = 1\n")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    assert {f"data/library/spectra_store/{f}" for f in ("mz.npy", "meta.parquet")} <= set(builder.REQUIRED)
    old = staged_base(builder, tmp_path / "old", [r for r in builder.REQUIRED if not r.startswith("data/library/")])
    with pytest.raises(ValueError, match="neither its assets nor its overlay"):
        builder.stage_overlay("code", None, None, None, None, "ranker", [], old)
    assert not (tmp_path / "data/kaggle/code").exists()
    with pytest.raises(ValueError, match="not staged base assets"):
        builder.stage_overlay("code", None, None, None, None, "ranker", [], tmp_path / "src")

    # The overlay may carry the library itself.
    for rel in builder.REQUIRED:
        if rel.startswith("data/library/"):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text("library")
    builder.stage_overlay("code", None, None, None, None, "ranker", ["data/library"], old)
    header = json.loads((tmp_path / "data/kaggle/code/casmi-overlay.json").read_text())
    assert header["requires"] == list(builder.REQUIRED)
    builder.stage_overlay("code", None, None, None, None, "ranker", [], staged_base(builder, tmp_path / "new"))
    # A library comes whole: a structures table over another build's store is refused.
    with pytest.raises(ValueError, match="part of the reference library"):
        builder.stage_overlay("code", None, None, None, None, "ranker", ["data/library/structures.parquet"],
                              tmp_path / "new")


def test_overlay_cli_requires_its_base(builder, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_assets.py", "--overlay", "fixture", "--mode", "prior"])
    monkeypatch.setattr(builder, "publish", lambda *a: pytest.fail("published an overlay without its base"))
    with pytest.raises(SystemExit):
        builder.main()


def test_prior_overlay_has_verified_source_and_rejects_path_escape(builder, tmp_path, monkeypatch):
    (tmp_path / "src/casmi").mkdir(parents=True)
    (tmp_path / "src/casmi/__init__.py").write_text("fixture = 1\n")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    base = staged_base(builder, tmp_path / "base")
    builder.stage_overlay("prior", None, None, None, None, "prior", [], base)
    release = tmp_path / "data/kaggle/prior"
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert set(manifest["files"]) == {"src/casmi/__init__.py", "casmi-overlay.json"}
    with pytest.raises(ValueError, match="single dataset"):
        builder.stage_overlay("../escape", None, None, None, None, "prior", [], base)
    with pytest.raises(ValueError, match="repository-relative"):
        builder.stage_overlay("prior", None, None, None, None, "prior", ["../escape"], base)


@pytest.mark.parametrize("mutation", ["change_first", "add_file", "delete_first"])
def test_tree_snapshot_rejects_changes_outside_current_file(builder, tmp_path, monkeypatch, mutation):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a").write_text("first")
    (source / "b").write_text("second")
    run = builder.subprocess.run

    def copy_then_modify(command, **kwargs):
        result = run(command, **kwargs)
        if Path(command[-2]).name == "b":
            if mutation == "change_first":
                (source / "a").write_text("mutated")
            elif mutation == "add_file":
                (source / "c").write_text("added")
            else:
                (source / "a").unlink()
        return result

    monkeypatch.setattr(builder.subprocess, "run", copy_then_modify)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.publish(tmp_path / "release", lambda target: builder.snapshot(source, target / "source"))
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("data", ["data/models/ranker", "data/models", "data", "data/kaggle/other"])
def test_overlay_data_cannot_override_validated_models_or_include_release_tree(builder, data):
    with pytest.raises(ValueError, match="repository-relative"):
        builder.stage_overlay("fixture", None, None, None, None, "prior", [data], Path("unused"))


def test_source_symlink_directory_and_staged_symlink_rejected(builder, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "nested").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink directory"):
        builder.snapshot(source, tmp_path / "copied")
    with pytest.raises(ValueError, match="non-regular"):
        builder.publish(tmp_path / "release", lambda target: (target / "link").symlink_to(source))
    with pytest.raises(ValueError, match="must not supply"):
        builder.publish(tmp_path / "release", lambda target: (target / builder.RELEASE).write_text("stale"))


def test_second_publication_rename_failure_restores_previous_release(builder, tmp_path, monkeypatch):
    release = tmp_path / "release"
    builder.publish(release, lambda target: (target / "model").write_text("old"))
    previous = (release / builder.RELEASE).read_bytes()
    rename = Path.rename

    def fail_publication(path, destination):
        if path.name.startswith(".release.staging-"):
            raise OSError("injected publication failure")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_publication)
    with pytest.raises(OSError, match="injected publication"):
        builder.publish(release, lambda target: (target / "model").write_text("new"))
    assert (release / "model").read_text() == "old"
    assert (release / builder.RELEASE).read_bytes() == previous
    assert not list(tmp_path.glob("release.previous-*"))


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", ".", ".."])
def test_inverse_name_cannot_escape_model_destination(builder, name):
    with pytest.raises(ValueError, match="nonempty labels"):
        builder.inverse_path(name)


@pytest.mark.parametrize("specifications", [["a.pt", "b.pt"], ["a.pt", "x=b.pt", "x=c.pt"]])
def test_duplicate_inverse_specs_fail_before_build(builder, monkeypatch, specifications):
    monkeypatch.setattr("sys.argv", ["build_assets.py", "--inverse", *specifications, "--ranker", "ranker"])
    monkeypatch.setattr(builder, "publish", lambda *args: pytest.fail("published duplicate specifications"))
    with pytest.raises(SystemExit):
        builder.main()


def test_file_symlink_retarget_and_restore_during_snapshot_is_detected(builder, tmp_path, monkeypatch):
    original, different = tmp_path / "original", tmp_path / "different"
    original.write_text("original")
    different.write_text("different")
    source = tmp_path / "source"
    source.symlink_to(original)
    run = builder.subprocess.run

    def retarget_copy_restore(command, **kwargs):
        source.unlink()
        source.symlink_to(different)
        command[-2] = str(source.resolve())
        result = run(command, **kwargs)
        source.unlink()
        source.symlink_to(original)
        return result

    monkeypatch.setattr(builder.subprocess, "run", retarget_copy_restore)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.snapshot(source, tmp_path / "snapshot")


def test_poe_snapshot_validates_artifact_and_retains_stage1_booster_path(builder, tmp_path, monkeypatch):
    source, out = tmp_path / "live", tmp_path / "staged"
    source.mkdir()
    out.mkdir()
    runtime = out / "src/casmi/poe.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("# fake production runtime\n")
    artifact = source / "poe.json"
    artifact.write_text(json.dumps({"model_count": 5, "aggregation": "arithmetic_mean_scores",
                                    "runtime_source_sha256": builder.file_digest(runtime)["sha256"]}))
    inverse, forward, ranker = source / "inverse.pt", source / "forward.pt", source / "stage1"
    inverse.write_bytes(b"fixture inverse")
    forward.write_bytes(b"fixture forward")
    ranker.mkdir()
    (ranker / "fold0.txt").write_text("stage1 fixture")
    boosters, poes = [], []
    monkeypatch.setattr(builder, "validate_ranker", lambda p, n: boosters.append(p) or {"folds": 5})
    monkeypatch.setitem(sys.modules, "casmi.poe", SimpleNamespace(load_ranker=lambda p: poes.append(p)))
    validation = builder.snapshot_models(out, {None: inverse}, ranker, forward, artifact, 5, "poe")
    assert boosters == [ranker, out / "data/models/ranker"]
    assert poes == [artifact, out / "data/models/ranker_s2"]
    staged = out / "data/models/ranker_s2/poe_artifact.json"
    assert staged.read_bytes() == artifact.read_bytes()
    assert staged.stat().st_ino != artifact.stat().st_ino
    assert validation["stage2"]["kind"] == "poe"
    assert builder.stage2_header(out, "poe", True) == {
        "backend": "poe", "artifact": "data/models/ranker_s2", "manifest": "data/models/ranker_s2/poe_artifact.json",
        "assets": {}}


def test_poe_validation_never_falls_back_to_lightgbm(builder, tmp_path, monkeypatch):
    def invalid(path):
        raise ValueError("invalid PoE fixture")

    monkeypatch.setitem(sys.modules, "casmi.poe", SimpleNamespace(load_ranker=invalid))
    monkeypatch.setattr(builder, "validate_ranker", lambda *a: pytest.fail("silent booster fallback"))
    with pytest.raises(ValueError, match="invalid PoE fixture"):
        builder.validate_stage2(tmp_path, "poe", 5)


def test_poe_snapshot_rejects_runtime_source_mismatch(builder, tmp_path, monkeypatch):
    artifact, runtime = tmp_path / "poe.json", tmp_path / "poe.py"
    artifact.write_text(json.dumps({"runtime_source_sha256": "0" * 64}))
    runtime.write_text("# different source\n")
    monkeypatch.setitem(sys.modules, "casmi.poe", SimpleNamespace(load_ranker=lambda p: None))
    with pytest.raises(ValueError, match="staged runtime source"):
        builder.validate_stage2(artifact, "poe", None, runtime)


def test_poe_cli_requires_explicit_stage2_pair(builder, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_assets.py", "--stage2-backend", "poe", "--overlay", "fixture"])
    monkeypatch.setattr(builder, "publish", lambda *a: pytest.fail("published incomplete PoE release"))
    with pytest.raises(SystemExit):
        builder.main()


@pytest.mark.parametrize("feature,asset", [("fwd_readout", "readout"), ("env_ratio", "envprior"),
                                          ("env_np", "envprior"), ("env_np_min", "envprior"), ("env_seen", "envprior")])
def test_poe_required_feature_assets_are_not_optional(builder, tmp_path, monkeypatch, feature, asset):
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"raw_schema": {feature: "numeric"}, "model_count": 5,
                                   "aggregation": "arithmetic_mean_scores", "runtime_source_sha256": "0" * 64}))
    monkeypatch.setitem(sys.modules, "casmi.poe", SimpleNamespace(load_ranker=lambda p: None))
    with pytest.raises(ValueError, match=f"requires --{asset}"):
        builder.validate_stage2(artifact, "poe", None)
    producer = tmp_path / "producer.fixture"
    producer.write_bytes(b"tiny source-bound producer fixture")
    result = builder.validate_stage2(artifact, "poe", None, **{asset: producer})
    assert result["required_assets"] == [asset]


def test_poe_curated_membership_table_is_staged_when_consumed(builder, tmp_path, monkeypatch):
    table = tmp_path / "curated_flags.parquet"
    table.write_bytes(b"tiny table fixture")
    monkeypatch.setattr(builder.curated_db, "TABLE", table)
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"raw_schema": {"in_hmdb": "boolean"}, "model_count": 5,
                                   "aggregation": "arithmetic_mean_scores", "runtime_source_sha256": "0" * 64}))
    monkeypatch.setitem(sys.modules, "casmi.poe", SimpleNamespace(load_ranker=lambda p: None))
    with pytest.raises(ValueError, match="curated membership table"):
        builder.validate_stage2(artifact, "poe", None)
    inverse, forward, ranker = tmp_path / "inverse.pt", tmp_path / "forward.pt", tmp_path / "stage1"
    for path in (inverse, forward):
        path.write_bytes(b"fixture")
    ranker.mkdir()
    monkeypatch.setattr(builder, "validate_ranker", lambda p, n: {"folds": 5})
    out = tmp_path / "staged"
    runtime = out / "src/casmi/poe.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("# tiny runtime fixture\n")
    artifact.write_text(json.dumps({**json.loads(artifact.read_text()),
                                    "runtime_source_sha256": builder.file_digest(runtime)["sha256"]}))
    result = builder.snapshot_models(out, {None: inverse}, ranker, forward, artifact, 5, "poe")
    assert result["stage2"]["required_assets"] == ["curated"]
    assert (out / builder.MODELS["curated"]).read_bytes() == b"tiny table fixture"
    assert builder.stage2_header(out, "poe", True)["assets"] == {"curated": builder.MODELS["curated"]}


def test_guided_stage1_uses_same_validation_before_and_after_snapshot(builder, tmp_path, monkeypatch):
    ranker, guided = tmp_path / "ranker", tmp_path / "guided"
    for path in (ranker, guided):
        path.mkdir()
        (path / "fold0.txt").write_text("tiny booster fixture")
    inverse = tmp_path / "inverse.pt"
    inverse.write_bytes(b"fixture")
    out = tmp_path / "release"
    calls = []
    monkeypatch.setattr(builder, "validate_ranker", lambda p, n: calls.append((p, n)) or {"folds": n})
    validation = builder.snapshot_models(out, {None: inverse}, ranker, None, None, 5, ranker_guided=guided)
    assert calls == [(ranker, 5), (guided, 5), (out / "data/models/ranker", 5), (out / "data/models/ranker_guided", 5)]
    assert validation["stage1"] == validation["stage1_guided"] == {"folds": 5}
    assert (out / "data/models/ranker_guided/fold0.txt").stat().st_ino != (guided / "fold0.txt").stat().st_ino


def test_guided_cli_requires_positive_budgets(builder, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_assets.py", "--inverse", "fixture.pt", "--ranker", "base",
                                       "--ranker-guided", "guided", "--guided-k", "0"])
    monkeypatch.setattr(builder, "publish", lambda *a: pytest.fail("published invalid guided configuration"))
    with pytest.raises(SystemExit):
        builder.main()


@pytest.mark.parametrize("raw,feature,asset", [("fwd_readout", "fwd_readout.z", "readout"),
    ("env_ratio", "env_ratio.z", "envprior"), ("env_np", "env_np.z", "envprior"),
    ("env_np_min", "env_np_min.z", "envprior"), ("env_seen", "env_seen.log", "envprior")])
def test_real_poe_artifact_dependency_snapshot_and_kernel_contract(builder, tmp_path, monkeypatch, raw, feature, asset):
    from casmi import poe

    def no_scoring(*args, **kwargs):
        pytest.fail("release admission must never score candidates")

    monkeypatch.setattr(poe.PoERanker, "score_candidates", no_scoring)
    evidence = [] if feature.endswith(".log") else [raw]
    kinds = {"edit_kind": [], "guided_kind": []}
    manifest = {"format": "casmi-poe", "version": 1, "runtime_source_sha256": poe.file_hash(Path(poe.__file__)),
        "model_count": 5, "aggregation": "arithmetic_mean_scores", "continuous": [feature], "flags": [],
        "raw_schema": poe.requirements([feature], [], evidence, kinds), "kind_vocab": kinds,
        "recipe": {"evidence": evidence, "knots": 17, "clip": 5., "unknown_category": "all_zero_one_hot",
                   "normalization": "query_sample_sd; training_rows_population_sd; null_or_nan_training_mean; float32_fraction"},
        "folds": [{"fold": k, "stats": {feature: [0., 1.]}, "theta": [0.] * 17} for k in range(5)],
        "validation": {"exact_fold_scores": True, "exact_oof_rr": True}, "provenance": {"scope": "tiny metadata fixture"}}
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f"requires --{asset}"):
        builder.validate_stage2(artifact, "poe", None)
    producer, inverse, forward, ranker = [tmp_path / name for name in ("producer", "inverse.pt", "forward.pt", "stage1")]
    for path in (producer, inverse, forward):
        path.write_bytes(b"tiny non-neural fixture")
    ranker.mkdir()
    (ranker / "fold0.txt").write_text("tiny Stage-1 fixture")
    out = tmp_path / "staged"
    runtime = out / "src/casmi/poe.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(Path(poe.__file__).read_bytes())
    monkeypatch.setattr(builder, "validate_ranker", lambda p, n: {"folds": 5})
    result = builder.snapshot_models(out, {None: inverse}, ranker, forward, artifact, 5, "poe", **{asset: producer})
    assert result["stage2"]["required_assets"] == [asset]
    assert poe.load_ranker(out / "data/models/ranker_s2").schema == manifest["raw_schema"]
    builder._write_json(out / "casmi-assets.json", {"stage2": builder.stage2_header(out, "poe", True)})
    spec = importlib.util.spec_from_file_location("casmi_real_poe_kernel_fixture", ROOT / "kaggle/kernel/casmi_submit.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    argv = kernel.stage2_arguments(out, None)
    assert argv[argv.index(f"--{asset}") + 1] == builder.MODELS[asset]


def test_prior_shift_snapshot_is_validated_staged_and_declared(builder, tmp_path, monkeypatch):
    import numpy as np

    from casmi.prior_shift import Calibration, Patterns, manifest

    patterns = Patterns(("origin", "library"))
    mass = np.full(patterns.count, 0.9 / patterns.count)
    cal = Calibration(patterns, 1.0, np.zeros(patterns.dims), -2.0, mass, 0.1)
    source, out = tmp_path / "live", tmp_path / "staged"
    source.mkdir()
    out.mkdir()
    shift = source / "prior_shift.json"
    shift.write_text(json.dumps(manifest(cal, 3.0, {}, 500)))
    inverse, forward, ranker, ranker_s2 = (source / "inverse.pt", source / "forward.pt", source / "stage1",
                                           source / "stage2")
    inverse.write_bytes(b"fixture inverse")
    forward.write_bytes(b"fixture forward")
    for d in (ranker, ranker_s2):
        d.mkdir()
        (d / "fold0.txt").write_text("fixture booster")
    monkeypatch.setattr(builder, "validate_ranker", lambda p, n: {"folds": 5})
    monkeypatch.setattr(builder, "validate_stage2", lambda *a, **k: {"kind": "lightgbm"})
    validation = builder.snapshot_models(out, {None: inverse}, ranker, forward, ranker_s2, 5, prior_shift=shift)
    staged = out / builder.MODELS["prior_shift"]
    assert staged.read_bytes() == shift.read_bytes()
    assert validation["prior_shift"] == builder.file_digest(shift)
    assert builder.stage2_header(out, "lightgbm", True)["assets"]["prior_shift"] == builder.MODELS["prior_shift"]
    with pytest.raises(ValueError, match="requires it"):
        builder.snapshot_models(tmp_path / "other", {None: inverse}, ranker, None, None, 5, prior_shift=shift)
    bad = json.loads(shift.read_text())
    bad["calibration"]["source_null"] = 0.5
    shift.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="sum to one"):
        builder.snapshot_models(tmp_path / "third", {None: inverse}, ranker, forward, ranker_s2, 5, prior_shift=shift)


def test_writer_release_carries_source_checkpoint_entry_point_and_arguments(builder, tmp_path, monkeypatch):
    import torch

    (tmp_path / "src/casmi").mkdir(parents=True)
    (tmp_path / "src/casmi/__init__.py").write_text("fixture = 1\n")
    (tmp_path / "w1.py").write_text("entry = 1\n")
    (tmp_path / "compile_cache.py").write_text("compiler = 1\n")
    run = tmp_path / "runs/writer"
    run.mkdir(parents=True)
    torch.save({"step": 7}, run / "best.pt")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "WRITER", tmp_path / "w1.py")
    monkeypatch.setattr(builder, "committed_source", lambda: "abc")
    builder.stage_writer("writer", run, 2.0, 500, {"policy": "written"})
    release = tmp_path / "data/kaggle/writer"
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert set(manifest["files"]) == {"src/casmi/__init__.py", "run/best.pt", "w1.py", "casmi-writer.json", "compile_cache.py"}
    header = json.loads((release / "casmi-writer.json").read_text())
    assert header == {"run": str(run), "step": 7, "checkpoint": builder.file_digest(run / "best.pt"),
                      "arguments": {"weight": 2.0, "top": 500, "policy": "written"}, "head": "abc"}
    with pytest.raises(ValueError, match="positive weight"):
        builder.stage_writer("writer", run, 0.0, 500)
    shared = tmp_path / "shared"
    (tmp_path / "src/casmi/__init__.py").write_text("unreleased = 1\n")
    builder.stage_writer("fast-writer", None, None, 500, frozen=release, data_root=shared)
    clone = shared / "kaggle/fast-writer"
    for name in ("src/casmi/__init__.py", "run/best.pt", "casmi-writer.json"):
        assert (clone / name).read_bytes() == (release / name).read_bytes()
    assert (clone / "compile_cache.py").read_text() == "compiler = 1\n"
    visible = shared / "raw/competition/test.parquet"
    visible.parent.mkdir(parents=True)
    visible.write_bytes(b"the visible placeholder")
    builder.stage_writer("reduced-writer", None, None, 500, frozen=release, data_root=shared, commit_queries=40)
    reduced = json.loads((shared / "kaggle/reduced-writer/casmi-writer.json").read_text())
    assert reduced == {**header, "commit_queries": {"molecules": 40, "test_sha256": builder.file_digest(visible)["sha256"]}}
    builder.stage_writer("full-writer", None, None, 500, frozen=shared / "kaggle/reduced-writer", data_root=shared)
    assert json.loads((shared / "kaggle/full-writer/casmi-writer.json").read_text()) == header
    with pytest.raises(ValueError, match="at least one molecule"):
        builder.stage_writer("empty-writer", None, None, 500, frozen=release, data_root=shared, commit_queries=0)
    (release / "src/casmi/__init__.py").write_text("modified after release\n")
    with pytest.raises(ValueError, match="source does not match"):
        builder.stage_writer("stale-writer", None, None, 500, frozen=release, data_root=shared)


def test_a_probe_dataset_names_one_of_the_entry_points_probes(builder, tmp_path):
    builder.stage_probe("probe-top1", "top1", data_root=tmp_path)
    release = tmp_path / "kaggle/probe-top1"
    assert json.loads((release / "casmi-probe.json").read_text()) == {"probe": "top1"}
    assert set(json.loads((release / builder.RELEASE).read_text())["files"]) == {"casmi-probe.json"}
    with pytest.raises(ValueError, match="unknown probe"):
        builder.stage_probe("probe-x", "np_tail", data_root=tmp_path)


def test_a_token_probe_dataset_names_one_domain_and_nothing_else(builder, tmp_path):
    builder.stage_token_probe("token-qtof", "qtof", data_root=tmp_path)
    release = tmp_path / "kaggle/token-qtof"
    assert json.loads((release / "casmi-token-probe.json").read_text()) == {"inverse_domain": "qtof"}  # the kernel's name
    assert set(json.loads((release / builder.RELEASE).read_text())["files"]) == {"casmi-token-probe.json"}
    with pytest.raises(ValueError, match="unknown domain"):
        builder.stage_token_probe("token-x", "tof", data_root=tmp_path)
    builder.stage_token_probe("token-qtof-full", "qtof", data_root=tmp_path, omni_domain="qtof", full=True)
    marker = json.loads((tmp_path / "kaggle/token-qtof-full/casmi-token-probe.json").read_text())
    assert marker == {"inverse_domain": "qtof", "omni_domain": "qtof", "stack": "full"}
    with pytest.raises(ValueError, match="only to the full stack"):
        builder.stage_token_probe("token-y", "qtof", data_root=tmp_path, omni_domain="qtof")


def test_a_fallback_marker_dataset_is_the_kernels_marker_and_nothing_else(builder, tmp_path):
    import ast

    writer = ast.parse((Path(builder.__file__).parent / "writer/casmi_w1_writer.py").read_text())
    kernel = next(n.value.value for n in writer.body if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", None) == "MARKER" for t in n.targets))
    assert builder.FALLBACK_MARKER == kernel
    builder.stage_fallback_marker("casmi-fallback-marker", data_root=tmp_path)
    release = tmp_path / "kaggle/casmi-fallback-marker"
    assert json.loads((release / kernel).read_text()) == {"marker": True}
    assert set(json.loads((release / builder.RELEASE).read_text())["files"]) == {kernel}
    with pytest.raises(ValueError, match="single dataset name"):
        builder.stage_fallback_marker("a/b", data_root=tmp_path)

def test_a_slot_fill_writer_release_carries_the_independent_writer_and_the_weights(builder, tmp_path, monkeypatch):
    import torch

    (tmp_path / "src/casmi").mkdir(parents=True)
    (tmp_path / "src/casmi/__init__.py").write_text("fixture = 1\n")
    (tmp_path / "w1.py").write_text("entry = 1\n")
    (tmp_path / "compile_cache.py").write_text("compiler = 1\n")
    run, aprime = tmp_path / "runs/writer", tmp_path / "runs/aprime"
    for path, step in ((run, 7), (aprime, 15)):
        path.mkdir(parents=True)
        torch.save({"step": step}, path / "best.pt")
    from casmi.absent.slotfill import Weights

    fitted = {"weight": 2.0, "top": 500, "draws": "512", "insert": "50", "bias": "-0.5"}  # as a release header has them

    def weights_file(name, names, stage=fitted):
        path = tmp_path / name
        n = len(names)
        Weights(name, tuple(names), (1.0,) * n, (1.0,) * n, (0.0,) * n, (1.0,) * n, 1.0, {"stage": stage}).save(path)
        return path

    weights = weights_file("weights.json", ["a_gap"])
    fill = {"policy": "slot_fill", "draws": 512, "insert": 50, "bias": -0.5}
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "WRITER", tmp_path / "w1.py")
    monkeypatch.setattr(builder, "committed_source", lambda: "abc")
    builder.stage_writer("filler", run, 2.0, 500, fill, aprime=aprime, slot_fill=weights)
    release = tmp_path / "data/kaggle/filler"
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert {"aprime/best.pt", "slot_fill.json", "run/best.pt"} <= set(manifest["files"])
    header = json.loads((release / "casmi-writer.json").read_text())
    assert header["arguments"] == {"weight": 2.0, "top": 500, **fill, "aprime": "aprime", "slot-fill": "slot_fill.json"}
    assert header["aprime"] == {"run": str(aprime), "step": 15, "sha256": builder.file_digest(aprime / "best.pt")}
    assert header["slot_fill_sha256"] == builder.file_digest(weights)
    with pytest.raises(ValueError, match="slot_fill"):
        builder.stage_writer("filler2", run, 2.0, 500, {"policy": "interleave"}, aprime=aprime, slot_fill=weights)
    with pytest.raises(ValueError, match="slot_fill"):
        builder.stage_writer("filler3", run, 2.0, 500, {"policy": "slot_fill"})
    builder.stage_writer("filler-fast", None, None, 500, frozen=release)  # a performance copy keeps both
    fast = tmp_path / "data/kaggle/filler-fast"
    assert (fast / "aprime/best.pt").read_bytes() == (aprime / "best.pt").read_bytes()
    assert (fast / "slot_fill.json").read_bytes() == weights.read_bytes()
    assert json.loads((fast / "casmi-writer.json").read_text())["aprime"] == header["aprime"]
    with pytest.raises(ValueError, match="retains"):
        builder.stage_writer("filler-fast2", None, None, 500, frozen=release, aprime=aprime, slot_fill=weights)
    (release / "slot_fill.json").write_text('{"variant": "other"}\n')
    with pytest.raises(ValueError, match="slot-fill digest"):
        builder.stage_writer("filler-fast3", None, None, 500, frozen=release)
    with pytest.raises(ValueError, match="stage differs"):  # the features are of the stage the weights were fitted on
        builder.stage_writer("filler6", run, 2.0, 500, fill | {"insert": 30}, aprime=aprime, slot_fill=weights)
    with pytest.raises(ValueError, match="refit"):
        builder.stage_writer("filler7", run, 2.0, 500, fill, aprime=aprime, slot_fill=weights_file("old.json", ["a_gap"], None))
    reads_f0 = weights_file("weights_f0.json", ["f0_gap", "a_gap"])
    f0 = tmp_path / "f0.pt"
    torch.save({"step": 4737, "source": {"run": "runs/one/forward/f0/step4737", "sha256": "ab"}}, f0)
    with pytest.raises(ValueError, match="--f0"):
        builder.stage_writer("filler4", run, 2.0, 500, fill, aprime=aprime, slot_fill=reads_f0)
    with pytest.raises(ValueError, match="--f0"):
        builder.stage_writer("filler5", run, 2.0, 500, fill, aprime=aprime, slot_fill=weights, f0=f0)
    builder.stage_writer("filler-f0", run, 2.0, 500, fill, aprime=aprime, slot_fill=reads_f0, f0=f0)
    with_f0 = tmp_path / "data/kaggle/filler-f0"
    header = json.loads((with_f0 / "casmi-writer.json").read_text())
    assert header["arguments"]["f0"] == "f0/f0.pt" and (with_f0 / "f0/f0.pt").read_bytes() == f0.read_bytes()
    assert header["f0"] == {"file": str(f0), "step": 4737, "source": {"run": "runs/one/forward/f0/step4737", "sha256": "ab"},
                            "sha256": builder.file_digest(f0)}
    builder.stage_writer("filler-f0-fast", None, None, 500, frozen=with_f0)
    assert (tmp_path / "data/kaggle/filler-f0-fast/f0/f0.pt").read_bytes() == f0.read_bytes()


def test_frozen_w1_overlay_keeps_scorers_and_adds_only_performance_assets(builder, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    db = "data/db/structures.parquet"
    base = staged_base(builder, tmp_path / "base", [db])
    archive = tmp_path / "archive"
    (archive / "src/casmi").mkdir(parents=True)
    (archive / "src/casmi/submit.py").write_text("frozen submission entry point")
    (archive / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker", "data": []}))
    models = archive / "data/models"
    models.mkdir(parents=True)
    for name in ("inverse.pt", "forward.pt", "readout.pt"):
        (models / name).write_text(name)
    for name in ("ranker", "ranker_g", "ranker_s2"):
        (models / name).mkdir()
        for i in range(5):
            (models / name / f"fold{i}.txt").write_text(f"{name} {i}")
    for name in builder.FROZEN_W1_UPDATES:
        path = tmp_path / builder.FROZEN_W1_SOURCE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("updated " + name)
    extra = "data/e2s/isomers/fp.npy"
    shared_root = tmp_path / "shared/data"
    packed = shared_root / "e2s/isomers/fp.npy"
    packed.parent.mkdir(parents=True)
    packed.write_bytes(b"packed bits")
    (packed.parent / "db_to_row.npy").write_bytes(b"packed rows")
    meta = packed.parent / "meta.json"
    meta.write_text(json.dumps({"database": {"sha256": "wrong"}}))
    files = sorted(builder.GUIDED_FINGERPRINT_FILES)
    with pytest.raises(ValueError, match="complete guided fingerprint set"):
        builder.stage_overlay("partial-w1", None, None, None, None, "ranker", [extra], base,
                              frozen_w1=archive, data_root=shared_root)
    with pytest.raises(ValueError, match="guided fingerprint asset belongs to another database"):
        builder.stage_overlay("wrong-w1", None, None, None, None, "ranker", files, base,
                              frozen_w1=archive, data_root=shared_root)
    meta.write_text(json.dumps({"database": builder.file_digest(base / db)}))

    builder.stage_overlay("fast-w1", None, None, None, None, "ranker", files, base,
                          frozen_w1=archive, data_root=shared_root)
    out = shared_root / "kaggle/fast-w1"
    assert (out / "src/casmi/submit.py").read_bytes() == (archive / "src/casmi/submit.py").read_bytes()
    assert (out / "src/casmi/molgraph.py").read_text() == "updated molgraph.py"
    for file in models.rglob("*"):
        if file.is_file():
            assert (out / file.relative_to(archive)).read_bytes() == file.read_bytes()
    manifest = json.loads((out / builder.RELEASE).read_text())
    for rel in files:
        assert manifest["files"][rel] == builder.file_digest(shared_root / rel.removeprefix("data/"))
    with pytest.raises(ValueError, match="unrecognized"):
        builder.stage_overlay("fast-w1", None, None, None, None, "ranker", ["data/corpus"], base, frozen_w1=archive)

    compact = tmp_path / "compact"
    compact.mkdir()
    for rel in builder.MORGAN_ROWS_FILES:
        (compact / Path(rel).name).write_bytes(b"compact file")
    meta = {"format": "morgan-rows-v1", "fingerprint": "morgan2-2048 bits",
            "source": {"database": {"sha256": "wrong"}}}
    (compact / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="compact Morgan store belongs to another database"):
        builder.stage_overlay("wrong-morgan", None, None, None, None, "ranker", [], base,
                              frozen_w1=archive, data_root=shared_root, morgan_rows=compact)
    meta["source"]["database"] = builder.file_digest(base / db)
    (compact / "meta.json").write_text(json.dumps(meta))
    builder.stage_overlay("compact-w1", None, None, None, None, "ranker", [], base,
                          frozen_w1=archive, data_root=shared_root, morgan_rows=compact)
    released = shared_root / "kaggle/compact-w1"
    manifest = json.loads((released / builder.RELEASE).read_text())
    for rel in builder.MORGAN_ROWS_FILES:
        assert manifest["files"][rel] == builder.file_digest(compact / Path(rel).name)
    marker = json.loads((released / "casmi-overlay.json").read_text())["compact_morgan"]
    assert marker == {"format": "morgan-rows-v1", "database_sha256": builder.file_digest(base / db)["sha256"]}
    assert not (released / "data/e2s/isomers").exists()


def _boosters(directory: Path, names: list[str]) -> None:
    import lightgbm as lgb
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, len(names)))
    for i in range(5):
        data = lgb.Dataset(x, label=x[:, 0] > 0, feature_name=names, free_raw_data=False)
        lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 2}, data, 2).save_model(str(directory / f"fold{i}.txt"))


def test_s2o_on_a_frozen_w1_copy_swaps_stage_2_and_adds_the_omni_release(builder, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    patch = tmp_path / "kaggle/overlay_s2o/src"
    (patch / "casmi").mkdir(parents=True)
    (patch / "casmi/submit.py").write_text("patched submit")
    (patch / "casmi/rank.py").write_text("patched rank")
    monkeypatch.setattr(builder, "S2O_PATCH", patch)
    sha = lambda text: __import__("hashlib").sha256(text.encode()).hexdigest()
    (patch.parent / "base.json").write_text(json.dumps({"files": {"casmi/submit.py": sha("frozen submit.py"),
                                                                   "casmi/rank.py": sha("frozen rank.py")}}))
    base = staged_base(builder, tmp_path / "base", ["data/db/structures.parquet"])
    archive = tmp_path / "archive"
    (archive / "src/casmi").mkdir(parents=True)
    for name in ("submit.py", "rank.py", "other.py"):
        (archive / "src/casmi" / name).write_text("frozen " + name)
    (archive / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker", "data": []}))
    models = archive / "data/models"
    models.mkdir(parents=True)
    for name in ("inverse.pt", "forward.pt", "readout.pt"):
        (models / name).write_text(name)
    for name in ("ranker", "ranker_g"):
        (models / name).mkdir()
        for i in range(5):
            (models / name / f"fold{i}.txt").write_text(f"{name} {i}")
    _boosters(models / "ranker_s2", ["a", "b"])
    for name in builder.FROZEN_W1_UPDATES:
        path = tmp_path / builder.FROZEN_W1_SOURCE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("updated " + name)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(serve: str) -> str:
        (tmp_path / "src/casmi/omni").mkdir(parents=True, exist_ok=True)
        for d in ("casmi", "casmi/omni"):
            (tmp_path / "src" / d / "__init__.py").write_text("")
        (tmp_path / "src/casmi/omni/serve.py").write_text(serve)
        git("add", "src/casmi/__init__.py", "src/casmi/omni")
        git("commit", "-qm", "omni")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    good = commit("READ = True\n")
    fitted = tmp_path / "runs/omni/ema.pt"
    fitted.parent.mkdir(parents=True)
    fitted.write_bytes(b"weights")
    contract = json.dumps({"receipt": {"config": {"omni_checkpoint": ["runs/omni/ema.pt"]}}})
    wrong = tmp_path / "wrong"
    _boosters(wrong, ["a", "b", "omni_total", "lm_llr"])
    (wrong / "contract.json").write_text(contract)

    def stage(slug: str, boosters: Path | None, omni: str | None) -> Path:
        builder.stage_overlay(slug, None, None, None, None, "ranker", [], base, frozen_w1=archive,
                              data_root=tmp_path / "shared", s2o=boosters, omni=omni)
        return tmp_path / "shared/kaggle" / slug

    with pytest.raises(ValueError, match="not omni's"):
        stage("bad-s2o", wrong, good)
    with pytest.raises(ValueError, match="go together"):
        stage("half-s2o", wrong, None)
    s2o = tmp_path / "s2o"
    _boosters(s2o, ["a", "b", *sorted(builder.S2O_FEATURES)])
    (s2o / "contract.json").write_text(json.dumps({"receipt": {"config": {"omni_checkpoint": ["runs/omni/gone.pt"]}}}))
    with pytest.raises(ValueError, match="names no one omni checkpoint"):
        stage("stale-s2o", s2o, good)
    (s2o / "contract.json").write_text(contract)
    broken = commit("import casmi.omni.missing\n")
    with pytest.raises(ValueError, match="does not import"):
        stage("broken-s2o", s2o, broken)
    (archive / "src/casmi/submit.py").write_text("another frozen submit")
    with pytest.raises(ValueError, match="not the one the S2o patch was cut from"):
        stage("other-s2o", s2o, good)
    (archive / "src/casmi/submit.py").write_text("frozen submit.py")

    out = stage("s2o-w1", s2o, good[:7])
    assert (out / "src/casmi/submit.py").read_text() == "patched submit"
    assert (out / "src/casmi/rank.py").read_text() == "patched rank"
    assert (out / "src/casmi/other.py").read_text() == "frozen other.py"
    for i in range(5):
        assert (out / f"data/models/ranker_s2/fold{i}.txt").read_bytes() == (s2o / f"fold{i}.txt").read_bytes()
    release = out / "data/models/omni"
    assert (release / "src/casmi/omni/serve.py").read_text() == "READ = True\n"
    assert (release / "ema.pt").read_bytes() == b"weights"
    assert (out / "data/models/ranker_s2/contract.json").read_text() == contract
    omni = {"commit": good, "src": "src", "ckpt": "ema.pt", "precision": "fp16"}
    assert json.loads((release / "omni.json").read_text()) == omni
    header = json.loads((out / "casmi-overlay.json").read_text())["stage2_omni"]
    assert header["features"] == 2 + len(builder.S2O_FEATURES) and header["omni"] == omni
    assert header["omni_ckpt_sha256"] == builder.file_digest(fitted)["sha256"]
    assert (archive / "src/casmi/submit.py").read_text() == "frozen submit.py"

    # A checkpoint probe serves another checkpoint of the same network; one of another network is refused.
    import torch

    torch.save({"model_config": {"d": 8}, "model": {}}, fitted)
    same, other = tmp_path / "runs/omni/same.pt", tmp_path / "runs/omni/other.pt"
    torch.save({"model_config": {"d": 8}, "model": {"w": torch.ones(1)}}, same)
    torch.save({"model_config": {"d": 16}, "model": {}}, other)

    def probe(slug: str, checkpoint: Path) -> Path:
        builder.stage_overlay(slug, None, None, None, None, "ranker", [], base, frozen_w1=archive,
                              data_root=tmp_path / "shared", s2o=s2o, omni=good, omni_checkpoint=checkpoint)
        return tmp_path / "shared/kaggle" / slug

    with pytest.raises(ValueError, match="not the network"):
        probe("other-ckpt", other)
    out = probe("same-ckpt", same)
    assert (out / "data/models/omni/same.pt").read_bytes() == same.read_bytes()
    assert not (out / "data/models/omni/ema.pt").exists()
    assert json.loads((out / "data/models/omni/omni.json").read_text())["ckpt"] == "same.pt"
    header = json.loads((out / "casmi-overlay.json").read_text())["stage2_omni"]
    assert header["omni_checkpoint_override"] == str(same)
    assert header["omni_ckpt_sha256"] == builder.file_digest(same)["sha256"]
    with pytest.raises(ValueError, match="needs S2o"):
        builder.stage_overlay("no-s2o", None, None, None, None, "ranker", [], base, frozen_w1=archive,
                              data_root=tmp_path / "shared", omni_checkpoint=same)


FAKE_RUNNER = '''
import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--spec", type=Path); p.add_argument("--bench-src", type=Path); p.add_argument("--preflight", action="store_true")
a = p.parse_args()
import precision_metrics, omni_labelled_precision  # the runner's neighbours
assert (a.bench_src / "scripts/bench/refit_inverse_scores.py").is_file()
cfg = json.loads(a.spec.read_text())
print(json.dumps({k: {f: str((a.spec.parent / v).resolve(strict=True)) for f, v in arm.items()} for k, arm in cfg.items()}))
'''


def test_the_qualification_dataset_carries_the_runner_and_every_input_relative_to_its_manifest(builder, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.strip()

    def write(rel: str, text: str) -> Path:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    git("init", "-q")
    write("scripts/serving_parity/t4_qualification.py", FAKE_RUNNER)
    write("scripts/serving_parity/precision_metrics.py", "")
    write("scripts/serving_parity/omni_labelled_precision.py", "")
    write("scripts/serving_parity/unrelated.py", "")
    write("scripts/bench/refit_inverse_scores.py", "PACK = 1\n")
    write("src/casmi/omni/evaluate.py", "READ = 1\n")
    git("add", "-A")
    git("commit", "-qm", "runner, bench and omni")
    commit = git("rev-parse", "HEAD")
    write("src/casmi/omni/evaluate.py", "READ = 2\n")  # the live tree moves on; the pin keeps the committed one
    git("commit", "-qam", "omni moves on")

    work = tmp_path / "work"
    omni = work / "omni-archive/src"
    write("work/omni-archive/src/casmi/omni/evaluate.py", "READ = 1\n")
    write("work/omni-archive/src/casmi/omni/__pycache__/evaluate.pyc", "bytecode")
    write("work/runtime/src/casmi/inverse/score.py", "SCORE = 1\n")
    (work / "runtime/data").symlink_to(tmp_path / "scripts", target_is_directory=True)  # a reader's tree's data/
    write("work/inverse-pack/blocks/000000.pt", "block")
    write("work/inverse-pack/manifest.json", "{}")
    write("work/spectra/meta.parquet", "meta")
    for name in ("best.pt", "ema_128.pt", "ema_512.pt", "ref.parquet", "ref128.parquet", "ref512.parquet"):
        write(f"work/{name}", name)
    write("work/graphs/packed/rows.bin", "shared graphs")
    for panel in ("p128", "p512"):
        (work / panel).mkdir()
        (work / panel / "packed").symlink_to(work / "graphs/packed", target_is_directory=True)  # a farm of links
        write(f"work/{panel}/spectra/mz.npy", panel)
    arms = {"inverse": {"src": "runtime/src", "pack": "inverse-pack", "checkpoint": "best.pt", "spectra": "spectra",
                        "reference": "ref.parquet"},
            "omni128": {"src": str(omni), "pack": "p128", "checkpoint": "ema_128.pt", "reference": "ref128.parquet"},
            "omni512": {"src": str(omni), "pack": "p512", "checkpoint": "ema_512.pt", "reference": "ref512.parquet"}}
    spec = work / "spec.json"

    def stage(slug: str, cfg: dict, pins: dict[str, str]) -> Path:
        spec.write_text(json.dumps(cfg))
        builder.stage_qualification(slug, spec, commit, commit[:8], pins, data_root=tmp_path / "shared")
        return tmp_path / "shared/kaggle" / slug

    pins = {"omni128": commit, "omni512": commit[:10]}
    with pytest.raises(ValueError, match="needs"):
        stage("missing", {**arms, "omni512": {k: v for k, v in arms["omni512"].items() if k != "reference"}}, pins)
    # An omni reference must be a read at T4 precision or finer, as its receipt beside it declares.
    with pytest.raises(ValueError, match="omni128's reference .* declares precision None"):
        stage("no_receipt", arms, pins)
    write("work/ref128.json", json.dumps({"precision": "bfloat16"}))
    write("work/ref512.json", json.dumps({"precision": "float32"}))
    with pytest.raises(ValueError, match="declares precision 'bfloat16'"):
        stage("bf16", arms, pins)
    write("work/ref128.json", json.dumps({"precision": "float32"}))
    with pytest.raises(ValueError, match="share one reference"):
        stage("shared_ref", {**arms, "omni512": {**arms["omni512"], "reference": "ref128.parquet"}}, pins)
    with pytest.raises(ValueError, match="pinned differently"):
        stage("split", arms, {"omni128": commit})
    write("work/omni-archive/src/casmi/omni/evaluate.py", "READ = 2\n")
    with pytest.raises(ValueError, match="is not src at"):
        stage("drifted", arms, pins)
    write("work/omni-archive/src/casmi/omni/evaluate.py", "READ = 1\n")

    out = stage("qual", arms, pins)
    manifest = json.loads((out / builder.QUALIFICATION).read_text())
    assert manifest["omni128"]["src"] == manifest["omni512"]["src"]  # one copy of a shared source
    assert len(list((out / "sources").iterdir())) == 2
    assert (out / manifest["omni128"]["src"] / "casmi/omni/evaluate.py").read_text() == "READ = 1\n"
    assert not list((out / "sources").rglob("__pycache__"))
    inverse_root = (out / manifest["inverse"]["src"]).parent
    assert sorted(p.name for p in inverse_root.iterdir()) == ["src"]  # not the reader tree's data/
    for arm, fields in manifest.items():
        for field, rel in fields.items():
            assert not Path(rel).is_absolute() and (out / rel).exists()
    assert (out / manifest["omni512"]["pack"] / "packed/rows.bin").read_text() == "shared graphs"
    assert (out / manifest["inverse"]["checkpoint"]).read_text() == "best.pt"
    assert sorted(p.name for p in out.glob("*.py")) == sorted(builder.QUALIFICATION_RUNNER)
    assert (out / "bench/scripts/bench/refit_inverse_scores.py").read_text() == "PACK = 1\n"
    provenance = json.loads((out / "casmi-t4-provenance.json").read_text())
    assert provenance["runner"] == provenance["bench"] == commit
    assert {v["commit"] for v in provenance["sources"].values()} == {commit, None}
    assert builder.RELEASE in {p.name for p in out.iterdir()}

    git("rm", "-q", "scripts/serving_parity/precision_metrics.py")
    write("scripts/serving_parity/precision_metrics.py", "raise SystemExit('the preflight fails')\n")
    git("add", "-A")
    git("commit", "-qm", "a runner that fails")
    with pytest.raises(ValueError, match="fails its preflight"):
        builder.stage_qualification("failing", spec, git("rev-parse", "HEAD"), commit, pins, data_root=tmp_path / "shared")


def test_the_frozen_w1_updates_are_checked_in_copies(builder):
    # the build snapshots these, not the live tree's files: the live molgraph.py moved on (device-built pairs)
    # while the frozen inverse/data.py did not, and an overlay staged from the live tree failed every inverse batch
    source = builder.ROOT / builder.FROZEN_W1_SOURCE
    shipped = {str(f.relative_to(source)) for f in source.rglob("*.py")}
    assert shipped == set(builder.FROZEN_W1_UPDATES)


def test_the_s2o_patch_and_the_frozen_w1_updates_ship_disjoint_files(builder):
    # stage_s2o refuses a patch file the frozen tree already has unless base.json says it was cut from it; a file
    # both ship (as structure/__init__.py once was) trips that guard on every S2o build
    patch = {str(f.relative_to(builder.S2O_PATCH / "casmi")) for f in builder.S2O_PATCH.rglob("*.py")}
    assert patch and not patch & set(builder.FROZEN_W1_UPDATES)


def lock_package(name, version, wheels=(), dependencies=(), optional=None):
    return {"name": name, "version": version, "dependencies": list(dependencies),
            "optional-dependencies": optional or {},
            "wheels": [{"url": f"https://example.org/{w}", "hash": "sha256:0"} for w in wheels]}


def test_the_runtime_closure_follows_the_images_markers_and_requested_extras(builder):
    locked = [
        lock_package("torch", "2.14.1", dependencies=[
            {"name": "triton", "marker": "sys_platform == 'linux'"},
            {"name": "windows-only", "marker": "sys_platform == 'win32'"},
            {"name": "cuda-toolkit", "extra": ["cublas"], "marker": "sys_platform == 'linux'"}]),
        lock_package("triton", "3.8.0"), lock_package("windows-only", "1"), lock_package("nvidia-cublas", "13"),
        lock_package("nvidia-cufft", "12"),
        lock_package("cuda-toolkit", "13.0.3", optional={"cublas": [{"name": "nvidia-cublas"}],
                                                         "cufft": [{"name": "nvidia-cufft"}]}),
    ]
    assert sorted(builder.runtime_closure(locked)) == ["cuda-toolkit", "nvidia-cublas", "torch", "triton"]


def test_the_runtime_takes_the_wheel_the_image_installs(builder):
    package = lock_package("torch", "2.14.1+cu130", wheels=[
        "torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl",
        "torch-2.14.1%2Bcu130-cp312-cp312-win_amd64.whl",
        "torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl",
        "torch-2.14.1%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl"])
    assert builder.runtime_wheel(package)["url"].endswith("cp312-cp312-manylinux_2_28_x86_64.whl")
    too_new = lock_package("x", "1", wheels=["x-1-py3-none-manylinux_2_39_x86_64.whl"])
    with pytest.raises(ValueError, match="no locked wheel of x 1"):
        builder.runtime_wheel(too_new)


def test_the_locked_torch_has_a_wheel_for_the_image_in_every_package_of_its_closure(builder):
    closure = builder.runtime_closure()
    assert {"torch", "triton", "nvidia-cudnn-cu13", "nvidia-cublas"} <= set(closure)
    for package in closure.values():
        assert builder.runtime_wheel(package)["hash"].startswith("sha256:")


def tiny_wheel(path: Path) -> str:
    """A pure-Python wheel `probe 1.0` at `path`, as uv installs it; its sha256."""
    import base64
    import hashlib
    import zipfile

    files = {"probe/__init__.py": b"WHERE = 'runtime'\n",
             "probe-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: probe\nVersion: 1.0\n",
             "probe-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "".join(f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(c).digest()).rstrip(b'=').decode()},{len(c)}\n"
                     for n, c in files.items()) + "probe-1.0.dist-info/RECORD,,\n"
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in {**files, "probe-1.0.dist-info/RECORD": record.encode()}.items():
            zf.writestr(name, content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_runtime_is_staged_as_one_tarred_site_directory_with_its_bytecode(builder, tmp_path, monkeypatch):
    import shutil
    import tarfile

    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    wheel = tmp_path / "src/probe-1.0-py3-none-any.whl"
    wheel.parent.mkdir()
    digest = tiny_wheel(wheel)
    monkeypatch.setattr(builder, "runtime_closure", lambda: {"probe": {"version": "1.0"}})
    monkeypatch.setattr(builder, "runtime_wheel", lambda package: {"url": wheel.as_uri(), "hash": f"sha256:{digest}"})
    builder.stage_runtime("casmi-torch-site", data_root=tmp_path / "data")
    out = tmp_path / "data/kaggle/casmi-torch-site"
    manifest = json.loads((out / builder.RUNTIME).read_text())
    assert manifest["packages"] == {"probe": "1.0"} and manifest["site"] == builder.RUNTIME_SITE
    assert manifest["site_codec"] == "gzip"
    assert "wheels" not in manifest and not (out / "wheels").exists()
    with tarfile.open(out / builder.RUNTIME_SITE) as tar:
        names = tar.getnames()
    assert "./probe/__init__.py" in names and "./probe-1.0.dist-info/METADATA" in names
    assert any(n.startswith("./probe/__pycache__/__init__.cpython-312") for n in names)  # compiled for the image's 3.12
    assert (tmp_path / "data/cache/kaggle-wheels" / wheel.name).is_file()  # kept for the next staging
    assert [p.name for p in (tmp_path / "data/kaggle").glob(".*")] == [".casmi-torch-site.lock"]  # no scratch left


def test_a_plain_runtime_is_repacked_byte_for_byte_without_reinstalling(builder, tmp_path, monkeypatch):
    import gzip
    import tarfile

    original = tmp_path / "original"
    original.mkdir()
    site = original / builder.RUNTIME_SITE
    with tarfile.open(site, "w") as tar:
        tar.addfile(tarfile.TarInfo("ptxas"))
    marker = original / builder.RUNTIME
    header = {"site": builder.RUNTIME_SITE, "packages": {"torch": "pinned"}}
    marker.write_text(json.dumps(header))
    (original / builder.RELEASE).write_text(json.dumps(
        {"files": {file.name: builder.file_digest(file) for file in (marker, site)}}))

    def unexpected_wheel_lookup():
        pytest.fail("repacking a staged site must not install wheels")

    monkeypatch.setattr(builder, "runtime_closure", unexpected_wheel_lookup)
    builder.stage_runtime("repacked", data_root=tmp_path, site_from=original)
    release = tmp_path / "kaggle/repacked"
    assert json.loads((release / builder.RUNTIME).read_text()) == header | {"site_codec": "gzip"}
    assert gzip.decompress((release / site.name).read_bytes()) == site.read_bytes()
    site.write_bytes(b"wrong content")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        builder.stage_runtime("bad", data_root=tmp_path, site_from=original)
    assert not (tmp_path / "kaggle/bad").exists()


def test_a_cached_wheel_that_does_not_match_the_lock_is_fetched_again(builder, tmp_path):
    wheel = tmp_path / "src/probe-1.0-py3-none-any.whl"
    wheel.parent.mkdir()
    digest = tiny_wheel(wheel)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / wheel.name).write_bytes(b"damaged")
    got = builder.fetch_wheel({"url": wheel.as_uri(), "hash": f"sha256:{digest}"}, cache)
    assert got.read_bytes() == wheel.read_bytes()
    with pytest.raises(ValueError, match="does not match uv.lock"):
        builder.fetch_wheel({"url": wheel.as_uri(), "hash": "sha256:" + "0" * 64}, tmp_path / "other")


def _isomers_source(root: Path, db_sha: str, assets_sha: str) -> None:
    (root / "e2s/isomers").mkdir(parents=True)
    (root / "e2s/isomers/fp.npy").write_bytes(b"bits" * 1000)
    (root / "e2s/isomers/db_to_row.npy").write_bytes(b"rows")
    (root / "e2s/isomers/meta.json").write_text(json.dumps({"fingerprint": "morgan2-2048 bits",
                                                           "database": {"sha256": db_sha}}))
    (root / "kaggle/assets").mkdir(parents=True)
    (root / "kaggle/assets/casmi-release.json").write_text(json.dumps(
        {"files": {"data/db/structures.parquet": {"sha256": assets_sha, "bytes": 1}}}))


def test_an_isomers_dataset_is_the_catalogue_bound_to_the_assets_database(builder, tmp_path):
    _isomers_source(tmp_path, "a5" * 32, "a5" * 32)
    builder.stage_isomers("isomers", data_root=tmp_path)
    release = tmp_path / "kaggle/isomers"
    header = json.loads((release / builder.ISOMERS).read_text())
    assert header["root"] == "data/e2s/isomers" and header["database_sha256"] == "a5" * 32
    assert set(header["files"]) == {"fp.npy", "db_to_row.npy", "meta.json"}
    assert set(json.loads((release / builder.RELEASE).read_text())["files"]) == {*header["files"], builder.ISOMERS}
    assert (release / "fp.npy").read_bytes() == (tmp_path / "e2s/isomers/fp.npy").read_bytes()


def test_an_isomers_catalogue_of_another_database_is_refused(builder, tmp_path):
    _isomers_source(tmp_path, "a5" * 32, "b6" * 32)
    with pytest.raises(ValueError, match="built from database a5a5a5a5, the assets hold b6b6b6b6"):
        builder.stage_isomers("isomers", data_root=tmp_path)
    assert not (tmp_path / "kaggle/isomers").exists()


def _harvest(tmp_path: Path, extra: bool = False, wrong: bool = False) -> Path:
    harvest = tmp_path / "work/compile-cache"
    harvest.mkdir(parents=True)
    (harvest / "0.bin").write_bytes(b"inductor entries")
    digest = hashlib.sha256(b"other bytes" if wrong else b"inductor entries").hexdigest()
    (harvest / "casmi-compile-cache.json").write_text(json.dumps(
        {"binding": {"torch": "2.15.0"}, "roots": {"inductor": {"archive": "0.bin", "sha256": digest}}}))
    if extra:
        (harvest / "1.bin").write_bytes(b"unnamed")
    return harvest


def test_a_compile_cache_dataset_preserves_the_native_harvest_streams(builder, tmp_path):
    import gzip

    builder.stage_compile_cache("compile-cache", _harvest(tmp_path), data_root=tmp_path)
    release = tmp_path / "kaggle/compile-cache"
    assert set(json.loads((release / builder.RELEASE).read_text())["files"]) == {"0.bin", builder.COMPILE_CACHE}
    packed = (release / "0.bin").read_bytes()
    assert gzip.decompress(packed) == b"inductor entries"
    manifest = json.loads((release / builder.COMPILE_CACHE).read_text())
    assert manifest["roots"]["inductor"] == {"archive": "0.bin", "codec": "gzip", "bytes": len(packed),
                                                "expanded_bytes": len(b"inductor entries"),
                                                "sha256": hashlib.sha256(packed).hexdigest()}


@pytest.mark.parametrize(("extra", "wrong", "error"), [(True, False, "unexpected \\['1.bin'\\]"),
                                                       (False, True, "SHA256 mismatch")])
def test_a_harvest_that_is_not_its_manifests_is_refused(builder, tmp_path, extra, wrong, error):
    with pytest.raises(ValueError, match=error):
        builder.stage_compile_cache("compile-cache", _harvest(tmp_path, extra, wrong), data_root=tmp_path)
    assert not (tmp_path / "kaggle/compile-cache").exists()


def test_live_release_drawing_variants_follow_selected_primary(builder, tmp_path):
    import polars as pl

    from casmi import receipt
    from casmi.data.catalogue_variants import FORMAT, publish

    base, overlay = tmp_path / "base", tmp_path / "overlay"
    database = "data/db/structures.parquet"
    primary = base / database
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"original database")
    variants = base / builder.VARIANT_DATA
    frame = pl.DataFrame({
        "source_ik14": ["PRIMARYKEYONLY"], "primary_smiles": ["CCO"], "smiles": ["CCCCCO"],
        "formula": ["C5H12O"], "mono": [90.0],
        "provenance": [[{"source": "coconut", "accession": "CNP1", "structure_id": "CNP1"}]],
    })
    publish(variants, frame, {
        "inputs": {"database": receipt.file_digest(primary)},
        "config": {"format": FORMAT, "scope": "complete"},
    })
    assert builder.require_variant_data([base]) == [builder.VARIANT_DATA]
    replacement = overlay / database
    replacement.parent.mkdir(parents=True)
    replacement.write_bytes(b"replacement database")
    with pytest.raises(ValueError, match="another catalogue"):
        builder.require_variant_data([base, overlay])
