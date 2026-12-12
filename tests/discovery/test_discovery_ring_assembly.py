"""Small graph closure checks for single- and double-link assembly."""

from itertools import combinations_with_replacement

import numpy as np
import pytest
from rdkit import Chem

from casmi.chem import metric_key
from casmi.structure.graph import drawn_graph
from scripts.discovery.far_proposer import decode
from scripts.discovery.far_proposer_grammar import index
from scripts.discovery.ring_assembly import ring_product, sites
from scripts.discovery.ring_assembly_bound import RingBound


def graph(smiles):
    return tuple(values.astype(np.int64) for values in drawn_graph(Chem.MolFromSmiles(smiles)))


def test_ring_only_answer_has_no_bridge_and_held_owner_is_excluded():
    table, _ = index([graph("CCC")])
    bound = RingBound(table)
    target = graph("C1CCCCC1")
    assert not bound.bridge(target)
    matches = bound.ring(target)
    assert matches and not bound.ring(target, omit=0)
    for (i, x), (j, y) in matches:
        proposal = ring_product(bound.parts[i], x, bound.parts[j], y)
        assert metric_key(proposal) == metric_key("C1CCCCC1")
        assert proposal == ring_product(bound.parts[j], y, bound.parts[i], x)


def test_invalid_parallel_edges_and_missing_hydrogens():
    table, _ = index([graph("C"), graph("COC")])
    methane = table["drawing"][0]
    assert len(decode(methane)[1]) == 1
    with pytest.raises(ValueError, match="parallel"):
        ring_product(methane, 0, methane, 0)
    ether = table["drawing"][-1]
    oxygen = next(i for i in range(len(decode(ether)[1])) if i not in sites(ether))
    with pytest.raises(ValueError, match="missing hydrogen"):
        ring_product(ether, oxygen, methane, 0)


def test_factorized_witnesses_cover_every_small_drawn_product():
    table, _ = index([graph("CC"), graph("CO"), graph("C1CO1")])
    bound = RingBound(table)
    parts = [(i, x) for i, raw in enumerate(bound.parts) for x in sites(raw)]
    for (i, x), (j, y) in combinations_with_replacement(parts, 2):
        a, b = bound.parts[i], bound.parts[j]
        if x == decode(a)[0] and y == decode(b)[0]:
            continue
        target = graph(ring_product(a, x, b, y))
        assert ((i, x), (j, y)) in bound.ring(target)


def test_best_first_matches_all_routes_and_ties():
    from scripts.discovery.far_proposer import spelling
    from scripts.discovery.ring_assembly import ring_identity
    from scripts.discovery.ring_assembly_search import _by_bound, ordered_rings, secondary

    table, _ = index([graph("CCCO"), graph("C1CCOC1")])
    parts = table["drawing"].to_list()
    n = len(parts)
    pairs = np.array([a * n + b for a, b in combinations_with_replacement(range(n), 2)])[::-1]
    scores = (pairs % 4).astype(np.float64)
    assert list(_by_bound(scores, pairs, batch=3)) == sorted(zip(-scores, pairs, strict=True))
    complete = []
    for pair, score in zip(pairs, scores, strict=True):
        a, b = divmod(pair, n)
        for x, y, penalty in secondary(parts[a], parts[b]):
            complete.append((penalty - score, pair, x, y))
    keys = {}
    for _, pair, x, y in sorted(complete):
        a, b = divmod(pair, n)
        keys.setdefault(ring_identity(parts[a], x, parts[b], y), None)
    for limit in [1, 25, len(complete)]:
        rows, _ = ordered_rings(scores, pairs, parts, limit)
        assert rows == [spelling(key) for key in list(keys)[:limit]]


def test_issuer_rejects_unapproved_files_and_bad_signal(tmp_path):
    from scripts.discovery.far_proposer import SIGNAL
    from scripts.discovery.far_proposer_grammar import PAIR
    from scripts.discovery.ring_assembly_search import check_fit

    (tmp_path / "fit").mkdir()
    (tmp_path / "test.parquet").touch()
    for name in [*PAIR, *SIGNAL, "scans.parquet", "owners.parquet"]:
        (tmp_path / "fit" / name).touch()
    with pytest.raises(ValueError, match="signal"):
        check_fit(tmp_path)
    (tmp_path / "targets.parquet").touch()
    with pytest.raises(ValueError, match="unapproved"):
        check_fit(tmp_path)


def test_source_veto_preserves_shared_sides_and_same_owner():
    from scripts.discovery.ring_assembly_source import roles

    owners = [[0, 1], [1], [2]]
    masks = {"matched": np.array([[False, True, False]]), "strict": np.array([[False, False, False]])}
    assert roles(masks, owners, 0, 0, 1) == [True, True, False]
    assert roles(masks, owners, 0, 0, 2) == [True, False, False]


def test_postlock_judge_refuses_unsigned_response(tmp_path):
    from scripts.discovery.ring_assembly_judge import lock

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unsigned"):
        lock(tmp_path)


def test_attribution_omits_parents_without_a_legal_second_join():
    from scripts.discovery.ring_assembly_attribution import parent_ranks

    table, _ = index([graph("CC")])
    parts = table["drawing"].to_list()
    assert len(parts) == 2
    scores = np.array([4, 3, 2])
    pairs = np.array([0, 1, 3])
    assert parent_ranks(parts, scores, pairs) == {1: 1, 3: 2}


def test_measured_mass_and_abstention_without_adduct():
    import polars as pl

    from casmi.chem import MONOISOTOPIC, parse_adduct
    from scripts.discovery.ring_assembly_search import RingSearch

    table, _ = index([graph("CCC")])
    search = RingSearch(table)
    target = 6 * MONOISOTOPIC["C"] + 12 * MONOISOTOPIC["H"]
    scans = pl.DataFrame(
        {
            "adduct": ["[M+H]+"],
            "precursor_mz": [parse_adduct("[M+H]+").ion_mz(target)],
            "ms2_mzs": [[57.1]],
            "ms2_normalized_intensities": [[1.0]],
        }
    )
    proposals, count, visits = search.propose(scans, np.array([1.0]))
    assert count >= visits > 0
    assert metric_key("C1CCCCC1") in {metric_key(s) for s in proposals}
    invalid = scans.with_columns(pl.lit("unknown").alias("adduct"))
    assert search.propose(invalid, np.array([1.0])) == ([], 0, 0)
