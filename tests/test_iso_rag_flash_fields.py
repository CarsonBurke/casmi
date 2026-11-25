import json

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag.flash_fields import flash_fields


def signed_fixture(tmp_path, *, w1=None, masked=False, legacy=False):
    width = 4 if legacy else 6
    names = {"bags": "bags.parquet", "candidates": "lists_s3.parquet", "donors": "donors.parquet"}
    keys = {x: x * 14 for x in "ABCDE"}
    tables = {
        "bags": pl.DataFrame({"bag_id": [10], "spectra": [[7, 8]]}),
        "candidates": pl.DataFrame({"bag_id": [10, 10, 10], "qid": [50, 50, 50], "row": [12, 10, 11],
                                   "key": [keys["E"], keys["A"], keys["D"]]}),
        "donors": pl.DataFrame({"bag_id": [10] * 5, "lib_row": [21, 22, 23, 24, 25], "query_row": [7] * 5,
                               "key": list(keys.values()), "rank": list(range(5)),
                               "exact_eligible": [False, False, False, True, False],
                               "sim": [np.nextafter(np.float32(1), np.float32(2)).item(), .95, .8, .2, .3]}),
    }
    bindings, inputs = {}, {}
    for role, name in names.items():
        path = tmp_path / name
        tables[role].write_parquet(path)
        inputs[name] = receipt.file_digest(path)
        bindings[role] = {"digest": inputs[name], "path": name}
    spec = {"format": "iso-rag-input-v1", "tables": bindings}
    if not legacy:
        spec.update(donor_width=width, peak_width=4)
    coverage = None
    if w1 is not None:
        archive = tmp_path / "archive"
        archive.mkdir()
        donors = archive / "donors.parquet"
        pl.DataFrame({"qid": [50] * 3, "lib_row": [21, 23, 25],
                      "metric_key": [keys[x] for x in "ACE"],
                      "query_row": [9 if w1 == "foreign" else 8, 8, 7],
                      "sim": [.62, .42, .31 if w1 == "tail mismatch" else .3]}).write_parquet(donors)
        coverage = archive / "eval-pack.json"
        receipt.write(coverage, {"panel": "w1", "donors": receipt.file_digest(donors)})
        spec.update(exact_library={"copy_replay": {}}, donor_source=receipt.file_digest(coverage))
    else:
        spec["lane"] = "fit"
    spec_path = tmp_path / "input.json"
    receipt.write(spec_path, spec)
    root = tmp_path / "sidecar"
    root.mkdir()
    auth_match = np.zeros((3, width), bool)
    auth_match[1, 3] = True
    presence = np.ones((1, width), bool)
    if not legacy:
        presence[0, 5] = False
        presence[0, 4] = not masked
    arrays = {"bag_ids": np.array([10]), "candidate_keys": np.array([[10, 10], [10, 11], [10, 12]]),
              "same_key": auth_match,
              **({"donor_present": presence} if not legacy else {"donor": presence[..., None].astype(np.float32)})}
    outputs = {}
    for name, value in arrays.items():
        path = root / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        outputs[path.name] = receipt.file_digest(path)
    manifest = {"format": f"iso-rag-sidecar-v{1 if legacy else 2}", "width": width,
                "inputs": inputs | {"origin": receipt.file_digest(spec_path)}, "outputs": outputs}
    if not legacy:
        manifest["peak_width"] = 4
    if masked:
        manifest["v4_guard"] = {"original": {"sha256": "derived view"}}
    receipt.write(root / "manifest.json", manifest)
    return spec_path, root, coverage


def test_flash_and_literal_keys_stay_bound_to_the_signed_physical_slots(tmp_path):
    spec_path, sidecar, _ = signed_fixture(tmp_path, masked=True)
    flash, literal, proof = flash_fields(spec_path, sidecar)
    assert flash.dtype == np.float32 and literal.dtype == bool
    np.testing.assert_allclose(flash, [[1., .95, .8, .2, 0., 0.]])
    assert np.argwhere(literal).tolist() == [[0, 0], [1, 3], [2, 4]]
    assert proof["measured_flash_slots"] == 4
    assert proof["flash"]["kind"] == "strict-fit-flash"
    assert proof["input"] == receipt.file_digest(spec_path)


def test_w1_recovers_flash_from_exact_acquisitions_and_leaves_unknown_prefix_zero(tmp_path):
    spec_path, sidecar, coverage = signed_fixture(tmp_path, w1="valid")
    flash, literal, proof = flash_fields(spec_path, sidecar, w1_coverage=coverage)
    np.testing.assert_allclose(flash, [[.62, 0., .42, 0., .3, 0.]])
    assert np.argwhere(literal).tolist() == [[0, 0], [1, 3], [2, 4]]
    assert (proof["flash"]["matched_prefix"], proof["flash"]["matched_tail"]) == (2, 1)
    with pytest.raises(ValueError, match="requires its signed"):
        flash_fields(spec_path, sidecar)


@pytest.mark.parametrize(("invalid", "error"), [
    ("foreign", "outside the signed bag"), ("tail mismatch", "tail disagrees"),
])
def test_w1_refuses_another_acquisition_or_tail_score(tmp_path, invalid, error):
    spec_path, sidecar, coverage = signed_fixture(tmp_path, w1=invalid)
    with pytest.raises(ValueError, match=error):
        flash_fields(spec_path, sidecar, w1_coverage=coverage)


def test_legacy_origin_and_identity_authorization_are_verified(tmp_path):
    spec_path, sidecar, _ = signed_fixture(tmp_path, legacy=True)
    flash, literal, _ = flash_fields(spec_path, sidecar)
    np.testing.assert_allclose(flash, [[1., .95, .8, .2]])
    assert np.argwhere(literal).tolist() == [[0, 0], [1, 3]]
    path = sidecar / "same_key.npy"
    np.save(path, literal, allow_pickle=False)
    manifest = sidecar / "manifest.json"
    content = json.loads(manifest.read_text())
    content["outputs"][path.name] = receipt.file_digest(path)
    receipt.write(manifest, content)
    with pytest.raises(ValueError, match="authorized identity"):
        flash_fields(spec_path, sidecar)
    spec_path.write_text(spec_path.read_text() + "\n")
    with pytest.raises(ValueError, match="does not bind"):
        flash_fields(spec_path, sidecar)
