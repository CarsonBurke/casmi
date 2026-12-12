import pytest

from scripts.kaggle.discovery_parity import check_metadata, read_predictions


def test_allow_only_pull_renaming_and_permutation():
    meta = dict(
        code_file="local.py",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        docker_image="image@sha256:abc",
        dataset_sources=["a", "b"],
    )
    hosted = dict(meta, code_file="remote.py", dataset_sources=["b", "a"])
    check_metadata(meta, hosted)
    for changes in [
        dict(docker_image="other"),
        dict(enable_internet=True),
        dict(is_private=False),
        dict(dataset_sources=["b", "a", "a"]),
    ]:
        with pytest.raises(ValueError):
            check_metadata(meta, hosted | changes)


def test_forbid_padding_and_missing_rows(tmp_path):
    path = tmp_path / "submission.csv"

    def write(keys):
        path.write_text("molecule_id,smiles\nx," + ";".join(keys) + "\n")

    keys = ["C" * i for i in range(1, 26)]
    write(keys)
    assert read_predictions(path, ["x"]) == 25
    for owners in (["x", "y"], ["y"], []):
        with pytest.raises(ValueError):
            read_predictions(path, owners)
    for bad in [keys[:-1], keys[:-1] + ["C"], keys[:-1] + [""]]:
        write(bad)
        with pytest.raises(ValueError):
            read_predictions(path, ["x"])


def test_model_mount_preserves_identity_and_version():
    source = "org/name/pytorch/variant/1"
    local = dict(
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        docker_image="image@sha256:abc",
        model_sources=[source],
    )
    check_metadata(local, local | dict(model_sources=["org/name/PyTorch/variant/1"]))
    for changed in [
        "Org/name/pytorch/variant/1",
        "org/name/other/variant/1",
        "org/name/pytorch/Variant/1",
        "org/name/pytorch/variant/2",
        "org/name/pytorch/variant",
    ]:
        with pytest.raises(ValueError):
            check_metadata(local, local | dict(model_sources=[changed]))
