import json

import pytest

from casmi.receipt import file_digest
from scripts.hardneg.binding import validate_producers


def bootstrap_files(root):
    paths = {}
    for role in ("bags", "own", "retrieval", "keys", "scans"):
        path = root / role
        path.write_bytes(role.encode())
        paths[role] = path
    common = {"bags": file_digest(paths["bags"]), "excluded_keys": file_digest(paths["keys"])}
    for source in ("own", "retrieval"):
        outputs = common | {"observations": file_digest(paths[source])}
        if source == "own":
            outputs["excluded_spectra"] = file_digest(paths["scans"])
        (root / f"{source}.json").write_text(json.dumps({"source": source, "outputs": outputs}))
    return (
        paths["bags"],
        [paths["own"], paths["retrieval"]],
        [root / "retrieval.json", root / "own.json"],
        paths["keys"],
        paths["scans"],
    )


def test_reordered_receipts_cover_every_bootstrap_file(tmp_path):
    files = bootstrap_files(tmp_path)
    assert [r["source"] for r in validate_producers(*files)] == ["own", "retrieval"]
    bags, obs, receipts, keys, scans = files
    with pytest.raises(ValueError, match="one producer receipt"):
        validate_producers(bags, obs, receipts[:1], keys, scans)
    with pytest.raises(ValueError, match="duplicate bootstrap observation"):
        validate_producers(bags, [obs[0], obs[0]], receipts, keys, scans)
    with pytest.raises(ValueError, match="distinct supplied observation"):
        validate_producers(bags, obs, [receipts[1], receipts[1]], keys, scans)
    with pytest.raises(ValueError, match="excluded_spectra is missing"):
        validate_producers(bags, obs[1:], receipts[:1], keys, scans)


@pytest.mark.parametrize("role", ["bags", "own", "retrieval", "keys", "scans"])
def test_substituting_each_input_fails(tmp_path, role):
    files = bootstrap_files(tmp_path)
    path = tmp_path / role
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError):
        validate_producers(*files)


def test_one_conflicting_source_invalidates_shared_binding(tmp_path):
    files = bootstrap_files(tmp_path)
    receipt = tmp_path / "retrieval.json"
    claim = json.loads(receipt.read_text())
    claim["outputs"]["excluded_keys"] = file_digest(tmp_path / "scans")
    receipt.write_text(json.dumps(claim))
    with pytest.raises(ValueError, match="bootstrap excluded_keys differs"):
        validate_producers(*files)
