"""Constitutional grammar and masked replay tests on tiny examples."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import formula_mass, parse_formula
from casmi.structure.graph import drawn_graph
from scripts.discovery.cross_source_grammar import Unit, catalog, open_unit, ring_units
from scripts.discovery.far_proposer import spelling


def graph(parent):
    return tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(parent)))


@pytest.mark.parametrize(
    "head,base,link,expected",
    [
        ("O=C(O)C", "NCC(=O)O", None, "CC(=O)NCC(=O)O"),
        ("O=C(O)C", "NCC(=O)O", "NC(C)C(=O)O", "CC(=O)NC(C)C(=O)NCC(=O)O"),
        ("O=C(O)C", "OCCO", "N1CCCC1C(=O)O", "CC(=O)N1CCCC1C(=O)OCCO"),
        ("O=C(O)c1ccccc1", "N", None, "NC(=O)c1ccccc1"),
        ("OC1OC(CO)C(O)C(O)C1O", "OC", None, "COC1OC(CO)C(O)C(O)C1O"),
    ],
)
def test_realized_graph_and_neutral_mass(head, base, link, expected):
    left = Unit("acid" if head.startswith("O=") else "sugar", "head", head, 0.0)
    right = Unit("base", "tail", base, 0.0)
    names = [left, right] + ([Unit("link", "residue", link, 1.0)] if link else [])
    parts = catalog(names, {u.parent: graph(u.parent) for u in names})
    side = [spelling(parts[k]["drawing"][0]) for k in ("acid", "base")]
    if link:
        side.insert(1, parts["link"]["text"][0])
    product = Chem.MolFromSmiles("-".join(side))
    assert Chem.MolToSmiles(product) == Chem.MolToSmiles(Chem.MolFromSmiles(expected))
    assert abs(sum(g["mass"].sum() for g in parts.values()) - ExactMolWt(product)) < 1e-5


def test_fused_ring_template_valence():
    candidate = next(
        u
        for u in ring_units()
        if u.kind == "sterol"
        and u.parent.count("(O)") == 4
        and u.parent.startswith("O=C(O)CCC(")
        and "(=O)" not in u.parent
    )
    _, _, mass, _ = open_unit(candidate, graph(candidate.parent))
    assert np.isclose(mass, formula_mass(parse_formula("C24H39O4")))


def test_fail_closed_wrong_site_and_duplicate_derivation():
    bad = Unit("base", "tail", "CN", 0.0)
    with pytest.raises(ValueError, match="wrong nucleophile"):
        open_unit(bad, graph(bad.parent))
    specs = [Unit("base", "tail", "NC", c) for c in (1.0, 0.1)]
    table = catalog(specs, {"NC": graph("NC")})["base"]
    assert table.height == 1 and table["cost"][0] == 0.1


def test_internal_cleavage_cannot_cut_ring_or_open_partner():
    from scripts.discovery.cross_source_index import values

    names = ["NC1CCCCC1", "NCCCO"]
    parts = [open_unit(Unit("base", "example", x, 0.0), graph(x))[0] for x in names]
    offsets, masses, weights = values(parts)
    assert offsets.tolist() == [0, 2, 8]
    assert np.isclose(masses[1], formula_mass(parse_formula("C6H12")))
    assert (weights > 0).all()


def tiny_policy():
    from scripts.discovery.cross_source_index import values
    from scripts.discovery.cross_source_search import Policy

    specs = (
        [Unit("acid", "acyl", s, 0.0) for s in ("O=C(O)C", "O=C(O)CC", "O=C(O)C(O)C")]
        + [Unit("base", "amine", s, 0.0) for s in ("NCC(=O)O", "NC(C)C(=O)O")]
        + [Unit("link", "link", "NCC(=O)O", 0.5)]
    )
    tables = catalog(specs, {v.parent: graph(v.parent) for v in specs})
    sites = {}
    for k in ("acid", "base"):
        off, masses, weight = values(tables[k]["drawing"])
        sites.update({k + "_offset": off, k + "_masses": masses, k + "_weight": weight})
    return Policy(list(tables.values()), sites)


def test_factored_search_matches_every_neutral_mass_and_multiple_centres():
    policy = tiny_policy()
    masses = np.array([ExactMolWt(Chem.MolFromSmiles(policy.write(i))) for i in range(policy.capacity)])
    for centres in (masses[:1], masses[1:4], masses[7:], np.empty(0)):
        expected = np.flatnonzero((abs(masses[:, None] - centres) <= 0.005).any(axis=1))
        np.testing.assert_array_equal(policy.legal(centres), expected)


def test_only_internal_spectral_signal_breaks_mass_degeneracy():
    import polars as pl

    from casmi.chem import PROTON

    policy = tiny_policy()
    scans = pl.DataFrame(
        {
            "adduct": ["[M+H]+"],
            "precursor_mz": [ExactMolWt(Chem.MolFromSmiles("CCC(=O)NCC(=O)O")) + PROTON],
            "ms2_mzs": [[ExactMolWt(Chem.MolFromSmiles("NCC(=O)O")) + PROTON, 37.015]],
            "ms2_normalized_intensities": [[1.0, 0.1]],
        }
    )
    ids, scores, all_ids = policy.propose(scans)
    assert len(ids) == len(all_ids) == 2
    assert scores[0] > scores[1]
    assert Chem.MolToSmiles(Chem.MolFromSmiles(policy.write(ids[0]))) == "CCC(=O)NCC(=O)O"
    empty = scans.with_columns(
        ms2_mzs=pl.lit([], dtype=pl.List(pl.Float64)),
        ms2_normalized_intensities=pl.lit([], dtype=pl.List(pl.Float64)),
    )
    _, energies, bare = policy.propose(empty)
    assert np.allclose(energies, 0.0)
    np.testing.assert_array_equal(all_ids, bare)


def test_unknown_fields_are_rejected(tmp_path):
    from scripts.discovery.cross_source_search import issue

    (tmp_path / "label.txt").write_text("test")
    with pytest.raises(ValueError, match="foreign input"):
        issue(tmp_path)


def test_controls_preserve_precursors_and_direct_join_scores():
    import polars as pl

    from casmi.chem import PROTON
    from scripts.discovery.cross_source_run import physical

    policy = tiny_policy()
    frame = pl.DataFrame(
        {
            "molecule_id": ["a"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [ExactMolWt(Chem.MolFromSmiles("CCC(=O)NCC(=O)O")) + PROTON],
            "ms2_mzs": [[76.039, 37.015]],
            "ms2_normalized_intensities": [[1.0, 0.1]],
        }
    )
    for name in ("query", "visible", "precursor"):
        raw = physical(frame, name)
        assert raw["precursor_mz"].equals(frame["precursor_mz"])
        direct = np.full(25, -1)
        ids, _, _ = policy.propose(raw, direct=direct)
        assert direct[direct >= 0].tolist() == [k for k in ids if not policy.parts(k)[2]]
        assert len(raw["ms2_mzs"][0]) == (0 if name == "precursor" else 2)


def test_postlock_screen_contains_tiny_exhaustive_closure():
    from casmi.structure.certify import certificate, csr_of
    from scripts.discovery.cross_source_judge import compatible
    from scripts.discovery.far_proposer import decode
    from scripts.discovery.far_proposer_grammar import SITE, cuts

    policy = tiny_policy()

    def root_lookup(items):
        result = {}
        for i, key in enumerate(items):
            root, labels, edges, kinds = decode(key)
            el = labels & 15
            el[root] |= SITE
            cert = certificate(el, *csr_of(len(el), edges, np.ones_like(kinds)))
            result.setdefault(cert.astype(np.uint32).tobytes(), []).append(i)
        return result

    index = [root_lookup(policy.left), root_lookup(policy.right)]
    for code in range(policy.capacity):
        graph_data = graph(policy.write(code))
        assert list(cuts(graph_data, judge=True))
        assert code in compatible(policy, index, graph_data, np.arange(policy.capacity))


def test_canonical_slots_are_consumed():
    from scripts.discovery.cross_source_judge import first, reciprocal

    ranks = first(np.array([[3, 2, 1], [0, 1, 5], [6, 2, 1]]), [{1, 2}, {3}, {1}])
    assert ranks.tolist() == [2, 0, 3]
    np.testing.assert_array_equal(reciprocal(np.array([1, 25, 26, 0])), [1, 0.04, 0, 0])
