import hashlib

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_pure, system_pure_worker


class Proposal:
    """A duplicate spelling, a menu without a route and a menu beyond the budget."""

    def propose(self, scans):
        assert tuple(scans.columns) == system_pure.FIELDS[1:]
        size = int(scans["precursor_mz"].sum())
        ids = np.arange(size, dtype=np.int32)
        return ids, -ids.astype(float), ids

    @staticmethod
    def write(route):
        return str(route // 2)


def physical():
    return pl.DataFrame(
        {
            "molecule_id": ["c", "a", "c", "b"],
            "precursor_mz": [1.0, 0.0, 2.0, 28.0],
            "adduct": ["[M+H]+"] * 4,
            "ms2_mzs": [[1.0]] * 4,
            "ms2_normalized_intensities": [[1.0]] * 4,
        }
    )


def test_hidden_identifiers_and_preserved_support_even_for_empty_or_truncated_lists():
    offers, routes, legal = system_pure_worker.ballots(physical(), Proposal())
    ids = pl.Series("molecule_id", ["c", "a", "b"])
    system_pure.validate(offers, routes, ids)
    expected = hashlib.sha256()
    for n in (3, 0, 28):
        expected.update(n.to_bytes(8, "little"))
        expected.update(np.arange(n, dtype=np.int32).tobytes())
    assert legal == expected.hexdigest()
    assert offers["smiles"].to_list() == [
        ["0", "0", "1"] + [None] * 22,
        [None] * 25,
        [str(i // 2) for i in range(25)],
    ]
    np.testing.assert_array_equal(routes["count"], [3, 0, 28])
    np.testing.assert_array_equal(routes["ids"][0], [0, 1, 2] + [-1] * 22)
    np.testing.assert_array_equal(routes["score"][2], -np.arange(25))


def test_foreign_file_or_field_fails_before_policy(tmp_path):
    with pytest.raises(ValueError, match="physical field"):
        system_pure_worker.ballots(physical().with_columns(library=pl.lit("hidden")), Proposal())
    (tmp_path / "metadata").touch()
    with pytest.raises(ValueError, match="foreign input"):
        system_pure_worker.issue(tmp_path)


def test_controller_rejects_owner_or_route_axis_drift():
    offers, routes, _ = system_pure_worker.ballots(physical(), Proposal())
    with pytest.raises(ValueError, match="owner"):
        system_pure.validate(offers, routes, offers["molecule_id"].reverse())
    routes["ids"][1, 0] = 14
    with pytest.raises(ValueError, match="shifted"):
        system_pure.validate(offers, routes, offers["molecule_id"])


def test_proposal_fails_closed_on_score_reversal():
    class Reversed(Proposal):
        def propose(self, scans):
            ids, values, support = super().propose(scans)
            return ids, values[::-1], support

    with pytest.raises(ValueError, match="unordered"):
        system_pure_worker.ballots(physical(), Reversed())


def test_donor_seal_checks_opaque_order_and_ballot_files(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from casmi import receipt
    from scripts import discovery
    from scripts.discovery import system_queries

    monkeypatch.setattr(system_pure, "ROOT", tmp_path)
    monkeypatch.setattr(system_queries, "ROOT", tmp_path)
    owners = [str(i) for i in range(845)]
    allowed = np.ones((1, 4492), dtype=bool)
    groups = np.zeros(845, dtype=np.int64)
    masks = dict(
        queries=owners, group=groups, deployment=allowed, matched=np.broadcast_to(allowed, (845, 4492))
    )
    custody = SimpleNamespace(ROOT=tmp_path, load=lambda: masks)
    monkeypatch.setattr(discovery, "system_donors", custody, raising=False)
    receipt_path = tmp_path / "release.json"
    receipt_path.write_text("{}")
    digest = system_pure.sha(receipt_path)
    for name in system_pure.OUTPUTS:
        (tmp_path / name).write_text("synthetic")
    ballot = dict(
        runner=system_pure.sha(Path(system_pure.__file__)),
        worker=system_pure.sha(system_pure.WORKER),
        outputs={name: receipt.file_digest(tmp_path / name) for name in system_pure.OUTPUTS},
        admitted_fit=0,
        order_sha256=system_queries.order_digest(owners),
        query=digest,
    )
    path = tmp_path / "ballot.json"
    path.write_text(json.dumps(ballot))
    pinned = system_pure.sha(path)
    assert system_pure.seal(pinned, digest)["deployments"] == 1
    masks["queries"] = owners[::-1]
    with pytest.raises(ValueError, match="bad donor projection"):
        system_pure.seal(pinned, digest)
    masks["queries"] = owners
    (tmp_path / "pure.parquet").write_text("different")
    with pytest.raises(ValueError, match="ballot changed"):
        system_pure.seal(pinned, digest)
