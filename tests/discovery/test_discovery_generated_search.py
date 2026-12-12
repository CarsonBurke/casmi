"""Compact role, evidence and real search equivalence on tiny synthetic graphs."""

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import PROTON
from casmi.structure.graph import drawn_graph
from scripts.discovery.cross_source_grammar import Unit, catalog
from scripts.discovery.cross_source_index import values
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_mixed_index import expand
from scripts.discovery.cross_source_search import FIELDS, Policy
from scripts.discovery.far_proposer import owner_index, spectra
from scripts.discovery.far_proposer_contacts import contacts
from scripts.discovery.far_proposer_grammar import index
from scripts.discovery.generated_search import anonymous, bank, digest, prepare, projections
from scripts.discovery.generated_search_issue import issue
from scripts.discovery.parent_rank import N_FEATURES, Parts, predict


def graph(name):
    return tuple(x.astype(np.int64) for x in drawn_graph(Chem.MolFromSmiles(name)))


def test_exact_family_source_and_training_membership_veto():
    source = np.array([0, 0, 1, 2, 3, 3])
    sets = [{"a"}, {"a", "b"}, {"b"}, {"c"}]
    legal = np.asarray([[left.isdisjoint(sets[i]) for i in source] for left in sets])
    family = np.array([0, 1, 2, 0, 4, 5])
    keep = np.array([True, True, True, True, False, True])
    ids = np.array([4, 0, 2, 1])
    masks, assign = projections(ids, keep, source, legal, family)
    assert [np.flatnonzero(masks[i]).tolist() for i in assign] == [[0, 1, 2, 3], [5], [5], [3, 5]]
    with pytest.raises(ValueError, match="query ids"):
        projections(np.array([1, 1]), keep, source, legal, family)
    with pytest.raises(ValueError, match="self-source"):
        projections(ids, keep, source, np.ones_like(legal), family)
    assert digest(keep) != digest(keep.astype(np.int8))


def test_nested_pruning_is_direct_physical_rebuild():
    graphs = [graph(s) for s in ("CCO", "CCN", "NCCOc1ccccc1", "OCCNc1ccccc1", "CCC(O)CN")]
    table = index(graphs)[0]
    bits = contacts(table, graphs)[0]
    extra, observed, _ = expand(table)
    active = np.array([True, False, True, True, False])
    which = np.array([False, True, True])
    new = [graphs[2], graphs[3]]
    reduced = index(new)[0]
    clean, labels = bank(*bank(table, bits, active), which)
    assert clean.equals(reduced)
    np.testing.assert_array_equal(contacts(reduced, new)[0], labels)
    expanded, flags = bank(*bank(extra, observed, active), which)
    ground, expected, _ = expand(reduced)
    assert expanded.equals(ground)
    np.testing.assert_array_equal(flags, expected)


def test_empty_projection_and_actual_search_match_legacy_prefix(tmp_path):
    units = [Unit("acid", "chain", "O=C(O)C", 0.0), Unit("base", "amine", "NC", 0.0)]
    catalogues = catalog(units, {v.parent: graph(v.parent) for v in units})
    sites = {}
    for name in ("acid", "base"):
        off, mass, weight = values(catalogues[name]["drawing"])
        sites.update({name + "_offset": off, name + "_masses": mass, name + "_weight": weight})
    tables = list(catalogues.values())
    spec = Policy(tables, sites)
    frames = [graph(v) for v in ("NCCO", "OCCO", "CCO")]
    table = index(frames)[0]
    groups = contacts(table, frames)[0]
    mixed, bits, _ = expand(table)
    target = "CC(=O)NCCO"
    raw = pl.DataFrame(
        {
            "molecule_id": ["a", "b", "c"],
            "precursor_mz": [ExactMolWt(Chem.MolFromSmiles(target)) + PROTON] * 3,
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [[43.0, 63.0]] * 3,
            "ms2_normalized_intensities": [[1.0, 0.1]] * 3,
        }
    ).select(*FIELDS)
    _, owner = owner_index(raw)
    query, names = anonymous(raw, owner, np.array([2]))
    assert names.to_list() == ["0"]
    banks = ((table.drop("skeleton"), groups), (mixed.drop("skeleton"), bits))
    for mask in ([False] * 3, [True, True, False]):
        keep = np.array(mask)
        root = tmp_path / str(mask[0])
        root.mkdir()
        prepare(root, banks, (spectra(raw), owner), keep, np.ones(3, bool), query)
        issue(root, tables, sites, spec)
        result = pl.read_ipc(root / "answer.arrow")
        assert result["molecule_id"].to_list() == ["0"]
        for k in ("parent", "mixed", "pure"):
            assert len(result[k][0]) == 25
        if not keep.any():
            assert result["parent"][0].null_count() == result["mixed"][0].null_count() == 25
            continue
        direct = index(frames[:2])[0]
        base = Parts(direct)
        extra = Mixed(tables, sites, expand(direct)[0])
        from scripts.discovery.far_proposer import donor_cosines

        sim = donor_cosines(query, root / "signal.npz")[0]
        parent = predict(base, base.query(query, sim), np.zeros(N_FEATURES))["old_joint"]
        assert result["parent"][0].drop_nulls().to_list() == parent
        expected = extra.propose(query, sim)[0]
        assert expected and result["mixed"][0].drop_nulls().to_list() == expected
        assert result["pure"][0].drop_nulls().to_list() == [
            spec.write(code) for code in spec.propose(query)[0][:25]
        ]


def test_unexpected_inclusion_rejected(tmp_path):
    (tmp_path / "owners.parquet").touch()
    with pytest.raises(ValueError, match="unauthorized"):
        issue(tmp_path, None, None, None)


def test_signed_consumer_rejects_foreign_release(tmp_path):
    from scripts.discovery.generated_search_lock import lock

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unregistered compact"):
        lock(tmp_path)


def test_controller_rejects_modified_contributor_set():
    from scripts.discovery.generated_custody import roles
    from scripts.discovery.generated_search import FILES, PINS, hashes
    from scripts.discovery.generated_search_run import validate

    registry = roles(
        np.asarray(["a", "b", "c"]), np.array([0, 1, 2]), np.array([1, 1, 3]), [["x"], ["y"], ["z"]]
    )
    plan = {"ordinals": np.array([1]), "train_keep": np.array([True, True, False])}
    rows = pl.DataFrame({"owner_idx": [1], **{k: [["C"] + [None] * 24] for k in ("parent", "mixed", "pure")}})
    view = {
        "input": dict.fromkeys(FILES, "hash"),
        "ordinals": [1],
        "mask": digest(np.array([True, False, False])),
        "donors": 1,
    }
    proof = {"code": hashes(), "pins": PINS, "depth": 25, "groups": [view]}
    validate(rows, proof, plan, registry)
    view["mask"] = digest(plan["train_keep"])
    with pytest.raises(ValueError, match="different donor set"):
        validate(rows, proof, plan, registry)
