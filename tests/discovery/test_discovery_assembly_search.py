"""Exactness checks on projected isotope-free mass hypotheses and graph ranking."""

import numpy as np

from scripts.discovery.assembly_search_index import invert, restrict, sparse
from scripts.discovery.cross_source_search import internal_evidence


def test_inverse_preserves_mass_boundaries_and_projection():
    offsets = np.array([0, 4, 7, 7, 9])
    masses = np.array([14.0, 21.0, 46.0, 201.0, 21.0, 600.0, 601.0, 600.0, 1100.0])
    strength = np.array([1.0, 0.4, 1.0, 1.0, 1.0, 0.4, 1.0, 1.0, 1.0])
    grid, loc = np.unique(masses, return_inverse=True)
    index = invert(offsets, masses, strength)
    selected = np.array([True, False, True, True])
    projection = restrict(index, selected)
    for side in (-1, 1):
        x = masses + side * np.maximum(0.005, masses * 20e-6)
        x = np.sort(np.r_[x, 21.0, 21.0, 50.0, 51.0, 1600.0])
        y = np.linspace(0.02, 1, len(x))
        reference = internal_evidence(grid, x, y, strength, loc, offsets)
        np.testing.assert_array_equal(sparse(*index, 4, x, y), reference)
        np.testing.assert_array_equal(sparse(*projection, 3, x, y), reference[selected])
    assert not np.isin([601.0], projection[0]).any()


def _graph(smi):
    from rdkit import Chem

    from casmi.structure.graph import drawn_graph

    return tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(smi)))


def _index():
    from scripts.discovery.far_proposer_grammar import index

    return index([_graph(s) for s in ("CCN", "C1CCO1", "CCO", "CCN(C)C")])[0]


def test_direct_join_matches_reference_and_all_tie_order():
    from scripts.discovery.assembly_search import beam, identity
    from scripts.discovery.far_proposer import identity as old
    from scripts.discovery.far_proposer import ordered, product

    table = _index()
    drawings = table["drawing"].to_list()
    n = len(drawings)
    codes = np.arange(n * n)[::-1].copy()
    scores = (codes % 3).astype(float)
    for a in drawings:
        for b in drawings:
            reference = np.frombuffer(old(a, b), np.int64).astype(np.uint32).tobytes()
            assert identity(a, b) == reference
    winners = beam(scores, codes, drawings, drawings, {}, depth=50)
    expected = ordered(scores, codes, drawings, limit=50)
    assert [v.smiles for v in winners] == [product(drawings[i], drawings[j]) for i, j in expected]


def test_linker_and_ring_match_complete_graph_certificates():
    from scripts.discovery.assembly_search import linked, rings
    from scripts.discovery.cross_source_grammar import Unit, open_unit
    from scripts.discovery.far_proposer import decode, spelling
    from scripts.discovery.far_proposer_grammar import SITE, _part
    from scripts.discovery.ring_assembly_search import ordered_rings

    def complete(smi):
        atoms, ends, feats = _graph(smi)
        code, *_ = _part(atoms, ends, feats[:, 0].copy(), np.arange(len(atoms)), False, False)
        name = spelling(code.tobytes())
        assert name
        code[1 + decode(code.tobytes())[0]] ^= SITE
        # Rooted sorting differs, so canonicalize the unrooted graph independently.
        from casmi.structure.certify import certificate, csr_of

        labels = atoms[:, 0] | (atoms[:, 2] << 4) | ((atoms[:, 3] + 16) << 8) | (atoms[:, 4] << 14)
        return certificate(labels, *csr_of(len(labels), ends, feats[:, 0].copy())).astype(np.uint32).tobytes()

    units = []
    for role, smi in [("acid", "O=C(O)C"), ("base", "NC"), ("link", "NCC(=O)O")]:
        units.append(open_unit(Unit(role, "", smi, 0.0), _graph(smi))[0])
    assert linked(*units) == complete("CC(=O)NCC(=O)NC")
    drawings = _index()["drawing"].to_list()
    pairs = np.arange(len(drawings) ** 2)
    scores = (pairs % 5).astype(float)
    output, _ = rings(scores, pairs, drawings, depth=20)
    assert [v.smiles for v in output] == ordered_rings(scores, pairs, drawings, 20)[0]
    for entry in output:
        assert entry.key == complete(entry.smiles)


def test_extended_weave_preserves_all_original_slots():
    from scripts.discovery.assembly_search import Drawing, fuse, weave

    one = Drawing(b"m", 1, "M")
    other = Drawing(b"m", 2, "M2")
    ring = [Drawing(bytes([i]), i, f"R{i}") for i in range(7)]
    block = weave([one], ring)
    assert block[:6] == [one, *ring[:5]]
    assert all(v is None for v in block[6:25])
    assert block[25:] == ring[5:]
    assert fuse([[one, other], [other], []], 25) == ["M"] + [None] * 24


def test_inverse_keeps_only_admitted_rows_and_breaks_ties_by_code():
    import pytest

    from scripts.discovery.assembly_search_audit import local, rank

    assert local([False, True, False, True]).tolist() == [-1, 0, -1, 1]
    values = np.array([4.0, 3.0, 4.0, 4.0, 1.0])
    pairs = np.array([9, 3, 7, 5, 4])
    assert rank(values, pairs, {7, 3}) == 2
    with pytest.raises(ValueError, match="missing route"):
        rank(values, pairs, {7, 6})


def test_ring_inverse_matches_exhaustive_exact_tie_order():
    from scripts.discovery.assembly_search_audit import rank_ring
    from scripts.discovery.ring_assembly_search import secondary

    parts = _index()["drawing"].to_list()
    pairs = np.arange(len(parts) ** 2)
    scores = (pairs % 4).astype(float)
    all_routes = []
    for pair, score in zip(pairs, scores, strict=True):
        a, b = divmod(int(pair), len(parts))
        for x, y, cost in secondary(parts[a], parts[b]):
            all_routes.append((cost - score, (int(pair) << 24) | (x << 12) | y))
    ordered = sorted(all_routes)
    for idx in (0, len(ordered) // 2, len(ordered) - 1):
        assert rank_ring(scores, pairs, parts, {ordered[idx][1], ordered[-1][1]}) == idx + 1


def test_unfrozen_replay_fails_before_loading_prior_or_targets(tmp_path):
    import pytest

    from scripts.discovery.assembly_search_judge import locked

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unfrozen"):
        locked(tmp_path)


def test_decoder_preserves_action_order_charges_blanks_and_rejects_prefix_changes():
    import polars as pl
    import pytest

    from scripts.discovery.assembly_search_decode import render
    from scripts.discovery.far_proposer import product

    parts = _index()["drawing"].to_list()

    class Stub:
        left = parts[:2]
        right = parts[2:3]

        def write(self, code):
            return f"P{code}"

    actions = np.full((1, 128), -1)
    actions[0, :2] = [10, 5]
    frame = pl.DataFrame(
        {
            "molecule_id": ["owner"],
            "codes_new_bridge": [[1]],
            "codes_ring": [[]],
            "codes_new_mixed": [[2]],
            "new_parent": [[product(parts[0], parts[1])] + [None] * 24],
            "new_mixed": [[product(parts[0], parts[2])] + [None] * 24],
            "pure": [["P10", "P5"] + [None] * 23],
        }
    )
    out = render(parts, parts, Stub(), frame, actions)
    for k in ("new_parent", "new_mixed", "pure"):
        assert out[k].to_list()[0] == frame[k].to_list()[0] + [None] * 103
    actions[0, 0] = 5
    with pytest.raises(ValueError, match="prefix mismatch"):
        render(parts, parts, Stub(), frame, actions)


def test_deep_export_requires_signed_receipt(tmp_path):
    import pytest

    from scripts.discovery.assembly_search_deep import lock

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unsigned deep"):
        lock(tmp_path)
