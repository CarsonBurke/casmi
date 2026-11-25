"""Fold separation follows normalized identity and acquisition-copy transitivity."""

import hashlib
from string import ascii_uppercase

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.omni_np.engine_a_folds import CORPUS_KEYS, FORMAT, SCAN_META, V4_SCOPE, build, route


def owner_key_for_fold(fold: int) -> str:
    return next(key for c in ascii_uppercase[3:] if hashlib.sha256((key := c * 14).encode()).digest()[0] % 4 == fold)


@pytest.fixture
def rows():
    metric = ["A" * 14, "B" * 14, "C" * 14, "A" * 14] + [owner_key_for_fold(i) for i in range(4)]
    members = pl.DataFrame({
        "mol_id": list(range(9)), "formula": ["C6H12O6"] * 9,
        "spectra": [[0], [1, 2], [3], [4], [5], [6], [7], [8], []],
    })
    keys = members.head(8).select("mol_id", "formula").with_columns(metric_key=pl.Series(metric))
    spectra = pl.DataFrame({"mol_id": [0, 1, 1, 2, 3, 4, 5, 6, 7, 8], "lib_id": [1] * 3 + [2] * 7})
    report = {"fit_owners": 8, "fit_scans": 9,
              "physical_source": {"e180_lib_id": 1, "e180_scans": 3, "public_scans": 6}}
    return dict(members=members, keys=keys, spectra=spectra, copy_scan=np.arange(9),
                copy_root=np.array([0, 0, 2, 2, 4, 5, 6, 7, 8]),
                blocked_keys=pl.Series("metric_key", ["AB" * 7]),
                blocked_owners=np.array([8]), blocked_scans=np.array([9]), expected=report)


def test_transitive_copy_roots_keep_equivalent_owners_and_order_independent_routes(rows):
    routes, keys, report = route(**rows)
    aliases = keys.filter(pl.col("metric_key").str.contains(r"^[ABC]"))
    assert aliases["component_key"].to_list() == ["A" * 14] * 3
    assert aliases["fold"].n_unique() == routes.head(5)["fold"].n_unique() == 1
    assert report["largest_component_metric_keys"] == 3
    assert report["largest_component_scans"] == 5
    assert sum(fold["query"]["scans"] for fold in report["folds"]) == routes.height == 9
    assert all(fold["query"]["scans"] + fold["fit"]["scans"] == 9 for fold in report["folds"])
    assert all(value == 0 for value in report["overlap"].values())
    reversed_members = rows["members"].reverse()
    reversed_scans = reversed_members["spectra"].explode(empty_as_null=False).to_numpy()
    second = route(**(rows | {"members": reversed_members, "copy_scan": reversed_scans,
                              "copy_root": rows["copy_root"][reversed_scans]}))
    assert second[0].equals(routes)
    assert second[1].equals(keys)
    assert second[2] == report


@pytest.mark.parametrize(("override", "reason"), [
    ({"blocked_keys": pl.Series("metric_key", ["C" * 14])}, "held identity"),
    ({"blocked_owners": np.array([0])}, "held identity"),
    ({"blocked_scans": np.array([1])}, "held acquisition"),
    ({"copy_scan": np.arange(9)[::-1]}, "acquisition-copy map"),
])
def test_rejects_held_and_misaligned_physical_roles(rows, override, reason):
    with pytest.raises(ValueError, match=reason):
        route(**(rows | override))


def test_build_binds_the_published_route_and_v4_corrected_key_table(tmp_path, rows):
    data = tmp_path / "data"
    corpus, rivals, stage = (tmp_path / name for name in ("corpus", "rivals", "stage"))
    for path in (corpus, rivals, stage, (data / CORPUS_KEYS).parent, (data / SCAN_META).parent):
        path.mkdir(parents=True)
    rows["members"].write_parquet(corpus / "members.parquet")
    rows["keys"].write_parquet(data / CORPUS_KEYS)
    rows["spectra"].write_parquet(data / SCAN_META)
    rows["blocked_keys"].to_frame().write_parquet(corpus / "blocked-keys.parquet")
    np.save(corpus / "blocked-owners.npy", rows["blocked_owners"])
    np.save(corpus / "blocked-copy-scans.npy", rows["blocked_scans"])
    np.savez(corpus / "copy-components.npz", scan=rows["copy_scan"], root=rows["copy_root"])
    fit_path = corpus / "manifest.json"
    fit = {"scope": V4_SCOPE, "format": 3,
           "report": rows["expected"] | {"overlap": {"held": 0}, "final_owner_mirror_closure": True},
           "outputs": {path.name: receipt.file_digest(path) for path in corpus.iterdir()}}
    receipt.write(fit_path, fit)
    receipt.write(rivals / "manifest.json", {
        "scope": "omni-np-v4-rivals", "fitrows": receipt.file_digest(fit_path), "overlap": {"held": 0},
        "inputs": {f"data/{name}": receipt.file_digest(data / name) for name in (CORPUS_KEYS, SCAN_META)},
    })
    report = build(data, corpus, rivals, stage)
    assert report["format"] == FORMAT and report["counts"]["scans"] == rows["expected"]["fit_scans"]
    assert report["outputs"]["routes.parquet"] == receipt.file_digest(stage / "routes.parquet")
    assert report["outputs"]["keys.parquet"] == receipt.file_digest(stage / "keys.parquet")
    (data / CORPUS_KEYS).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="frozen forward input changed"):
        build(data, corpus, rivals, stage)
