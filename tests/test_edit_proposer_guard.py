import numpy as np
import polars as pl
import pytest

from casmi.receipt import file_digest
from scripts.editproposer import guard
from scripts.editproposer.guard import checked, endpoint_ids, endpoints_with_scans


def test_pair_endpoint_roster_includes_both_roles_and_rejects_foreign_ids(tmp_path):
    path = tmp_path / "pairs.parquet"
    pl.DataFrame({"parent_id": [7, 6, 7], "child_id": [0, 2, 6]}).write_parquet(path)
    np.testing.assert_array_equal(endpoint_ids(path, count=8), [0, 2, 6, 7])
    with pytest.raises(ValueError, match="outside the bound corpus"):
        endpoint_ids(path, count=7)


def test_eligible_owner_scans_are_signed_fit_rows_after_the_extra_copy_embargo():
    owner = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.uint32)
    corpus = pl.DataFrame({"mol_id": np.arange(3, dtype=np.uint32),
                           "metric_key": ["A" * 14, "B" * 14, "C" * 14]})
    fit = np.array([0, 2, 3, 5, 6], dtype=np.int64)
    candidates = np.array([0, 2])
    extra_copy = np.zeros(len(owner), dtype=bool)
    extra_copy[[2, 5, 6]] = True
    eligible = endpoints_with_scans(corpus, candidates, fit, owner, extra_copy)
    assert eligible.to_dicts() == [{"mol_id": 0, "metric_key": "A" * 14, "scans": [0]}]
    assert eligible.schema["scans"] == pl.List(pl.Int64)


def test_registered_artifact_digest_rejects_equal_size_replacement(tmp_path):
    sealed = tmp_path / "source"
    sealed.write_bytes(b"fit")
    digest = file_digest(sealed)
    assert checked(sealed, {"path": str(sealed), **digest}) == sealed
    sealed.write_bytes(b"bad")
    with pytest.raises(ValueError, match="registered input changed"):
        checked(sealed, digest)


def test_held_fingerprint_recovers_known_but_unadmitted_anchor(monkeypatch):
    class DrawingCache:
        def rows(self, smiles, workers):
            assert smiles.to_list() == ["[NH4+]", "O"]
            return np.array([0, 1])

        def arrays(self):
            return np.array([5, 6]), None, np.array([0, 1, 2])

    monkeypatch.setattr(guard, "morgan_cache", DrawingCache)
    drawings = pl.DataFrame({"smiles": ["CC", "[NH4+]", "O"]})
    corpus = pl.DataFrame({"mol_id": [0, 1], "smiles": ["CC", "[NH4+]"]})
    anchors = np.zeros((2, 32), dtype=np.uint64)
    anchors[0, 0] = 1
    fps = guard.held_fingerprints(drawings, corpus, anchors, workers=1)
    np.testing.assert_array_equal(fps[0], anchors[0])
    assert fps[1:].any(axis=1).all()
    assert not np.array_equal(fps[1], fps[2])
