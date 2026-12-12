"""Disconnected checks on what a system predictor may see and how its scores are issued."""

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.discovery import system_assembly, system_donors, system_grade, system_queries
from scripts.discovery.far_proposer_grammar import sha


def donor_fixture(tmp_path, monkeypatch, cases, refs, old):
    """Use only tiny, internally signed files. Keep every digest check in the actual loader."""
    for key in ("SOURCE", "QUERY", "ROOT"):
        folder = tmp_path / key
        folder.mkdir()
        monkeypatch.setattr(system_donors, key, folder)
    query = system_donors.QUERY / system_queries.DOMAINS
    query.parent.mkdir()
    cases.write_parquet(query)
    query_proof = system_donors.QUERY / "release.json"
    receipt.write(query_proof, {"outputs": {system_queries.DOMAINS: receipt.file_digest(query)}})
    monkeypatch.setattr(system_donors, "QUERY_SHA", sha(query_proof))
    source = system_donors.SOURCE
    refs.write_parquet(source / "domains.parquet")
    np.savez(source / "roles.npz", roles=old)
    receipt.write(
        source / "roles.json",
        {"labels": sha(source / "domains.parquet"), "masks": sha(source / "roles.npz")},
    )
    monkeypatch.setattr(system_donors, "DOMAINS", sha(source / "roles.json"))

    def load(arrays):
        path = system_donors.ROOT / "masks.npz"
        np.savez(path, **arrays)
        manifest = system_donors.ROOT / "release.json"
        receipt.write(
            manifest,
            dict(
                inputs=system_donors.inputs(),
                allow_promotion=False,
                audit={"withdrawn": 0},
                outputs={path.name: receipt.file_digest(path)},
            ),
        )
        monkeypatch.setattr(system_donors, "RELEASE_SHA", sha(manifest))
        return system_donors.load()

    return load


def test_donor_custody_rejects_per_target_eligibility(tmp_path, monkeypatch):
    """The frozen masks helper broadcasts a square array. Verify the release boundary independently."""
    cases = pl.DataFrame({"molecule_id": ["q0", "q1"], "source": [["x"], ["y"]]})
    refs = pl.DataFrame({"molecule_id": ["r0", "r1"], "source": [["a"], ["b"]]})
    old = np.array([[True, False], [False, True]])
    load = donor_fixture(tmp_path, monkeypatch, cases, refs, old)
    axes = dict(queries=np.array(["q0", "q1"]), owners=np.array(["r0", "r1"]))
    # Both source sets are disjoint from both references. A global mask
    # therefore permits both donors for both queries in this release.
    original = system_donors.masks
    valid = original(cases["source"], refs["source"], old, np.ones(2, bool))
    np.testing.assert_array_equal(valid["matched"], np.ones((2, 2), bool))

    def observed_masks(targets, references, prior, allowed):
        assert allowed.shape == (len(references),) and allowed.dtype == bool
        return original(targets, references, prior, allowed)

    monkeypatch.setattr(system_donors, "masks", observed_masks)
    admitted = load({**axes, **valid})
    assert all(not a.flags.writeable for a in admitted.values())
    np.testing.assert_array_equal(admitted["matched"], valid["matched"])
    # A broadcast identity matrix instead implies two internally consistent
    # deployments with apparent historical matches. Never expose either.
    forged = dict(
        **axes,
        matched=np.eye(2, dtype=bool),
        deployment=old[::-1],
        group=np.array([1, 0]),
        historical=np.array([1, 0]),
    )
    np.testing.assert_array_equal(forged["deployment"][forged["group"]], forged["matched"])
    with pytest.raises(ValueError, match="wrong matched"):
        load(forged)


def test_donor_projection_intersects_global_mask_with_every_acquisition_source():
    old = np.array([[False, True, False], [True, False, False]])
    projection = system_donors.masks(
        [["x", "y"], ["z"], ["y", "x"]],
        [["x"], ["z"], ["w"]],
        old,
        np.array([True, True, False]),
    )
    np.testing.assert_array_equal(projection["matched"], old[[0, 1, 0]])
    np.testing.assert_array_equal(projection["historical"][projection["group"]], [0, 1, 0])


@pytest.mark.parametrize("bad", ["A" * 15, "A" * 13 + "1", "a" * 14, "A" * 14 + "\n", ""])
def test_invalid_key_below_cutoff_cannot_be_hidden_by_truncation(bad):
    keys = np.array([letter * 14 for letter in "ABCDEFGHIJKLMNOPQRSTUVWXY"] + [bad])
    with pytest.raises(ValueError, match="Direct support"):
        system_grade.order(np.array([0]), keys, -np.arange(26, dtype=float))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64, np.bool_, np.complex64])
def test_nonfloating_scores_are_rejected_before_negation(dtype):
    keys = np.array(["A" * 14, "B" * 14])
    with pytest.raises(ValueError, match="invalid incumbent slots"):
        system_grade.order(np.array([0]), keys, np.array([0, 1], dtype=dtype))


@pytest.mark.parametrize("start", [np.array([0.0]), np.array([0], np.uint64), np.array([[0]])])
def test_invalid_start_axis_rejected_before_indexing(start):
    with pytest.raises(ValueError, match="invalid incumbent slots"):
        system_grade.order(start, np.array(["A" * 14]), np.array([1.0]))


def test_negative_logits_are_descending_per_owner_and_never_broadcast():
    keys = np.array([c * 14 for c in "ACBBA"])
    scores = np.array([-4.0, -1.0, -3.0, -2.0, -5.0])
    starts = np.array([0, 3])
    ranked = system_grade.order(starts, keys, scores)
    assert ranked.tolist() == [
        [keys[1], keys[2], keys[0]] + [""] * 22,
        [keys[3], keys[4]] + [""] * 23,
    ]
    for malformed in (scores[:, None], scores[None, :], scores[:1]):
        with pytest.raises(ValueError, match="incumbent slots"):
            system_grade.order(starts, keys, malformed)


def test_assembly_physical_logit_overcomes_vote_only_when_half_gap_exceeds_log_two(monkeypatch):
    original = system_assembly.original
    monkeypatch.setattr(original, "features", original.features.py_func)
    mz = np.array([32.0])
    spectrum = mz, np.ones(1), np.zeros(1, int), np.searchsorted(mz, np.arange(650) / 20)
    graphs = {
        name: (name.encode(), np.array([mass * 1_000_000 << 8], np.int64).tobytes())
        for name, mass in (("CCO", 40), ("COC", 32))
    }
    weights = np.zeros(original.N_FEATURES)
    for gap, first in ((1.0, "CCO"), (2.0, "COC")):
        weights[0] = gap / np.arcsinh(1)
        result = system_assembly.predict([["CCO", "COC"], [], [], []], spectrum, weights, graphs)
        assert result["graph"][0] == "CCO"
        assert result["physical"][0] == "COC"
        assert result["joint"][0] == first


def test_assembly_rejects_eligibility_before_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(system_assembly, "predict", lambda *args: pytest.fail("reached predictor"))
    offers = {"molecule_id": ["opaque"], **{k: [[None] * 25] for k in system_assembly.ROLES}}
    pl.DataFrame(offers).write_ipc(tmp_path / "offers.arrow")
    scans = pl.DataFrame({k: ["opaque"] for k in system_assembly.FIELDS})
    scans.with_columns(eligible=True).write_ipc(tmp_path / "test.arrow")
    pl.DataFrame({"smiles": [], "code": [], "paths": []}).write_ipc(tmp_path / "graphs.arrow")
    np.save(tmp_path / "weights.npy", np.zeros(system_assembly.original.N_FEATURES))
    with pytest.raises(ValueError, match="wrong fields"):
        system_assembly.issue(tmp_path)
