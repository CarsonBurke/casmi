"""Kaggle can expose a tar member directly or beneath a directory named for its archive."""

import hashlib
import json
from types import ModuleType

import pytest

from scripts.discovery import observed_writer_stage as stage


@pytest.mark.parametrize("nested", [False, True])
def test_authenticated_writer_mount(tmp_path, nested):
    def put(directory, leaf):
        path = tmp_path / directory / leaf
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(directory + leaf)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def asset(directory, folder):
        return "datasets/team/" + directory + ("/" + folder if nested else "")

    reader = asset("model", "reader")
    parent = asset("donors", "parent")
    fragments = asset("fragments", "completion")
    inventory = asset("keys", "drawn")
    pins = dict(
        parent=put(parent, "identity.json"),
        completion=put(fragments, "identity.json"),
        drawn=put(inventory, "inventory.json"),
        presence=put("notebooks/team/index", "presence/receipt.json"),
        identity=put("notebooks/team/raw", "identity/identity.json"),
        graph=put("notebooks/team/raw", "graph/identity.json"),
    )
    marker = put(asset("basis", "inverse"), "inverse.json")
    residual = put(asset("frozen", "residual"), "mount.json")
    manifest = json.dumps(dict(pins=pins)).encode()
    (tmp_path / reader).mkdir(parents=True)
    (tmp_path / reader / "manifest.json").write_bytes(manifest)
    placeholder = "0" * 64
    source = stage.product.split(placeholder, marker)
    source = stage.kernel(source, placeholder, hashlib.sha256(manifest).hexdigest())
    module = ModuleType("writer_mount")
    exec(compile(source, "writer_mount.py", "exec"), vars(module))
    module.RESIDUAL = residual
    for leaf in ("test.parquet", "sample_submission.csv"):
        put("competitions/" + module.COMPETITION, leaf)
    *_, extras, doc, test = module.paths(tmp_path)
    assert extras == dict(
        ancestors=tmp_path / parent, completion=tmp_path / fragments, drawn=tmp_path / inventory
    )
    assert doc["pins"] == pins and test.is_file()
    (tmp_path / parent / "identity.json").write_bytes(b"changed parent")
    with pytest.raises(ValueError, match="Expected exactly one identity.json"):
        module.paths(tmp_path)
