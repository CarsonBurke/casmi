import json

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors
from structure_cases import SMILES

from casmi.chem import ELEMENT_INDEX
from casmi.e2s.graphs import tensors
from casmi.generate.products import digests, skeleton_of
from casmi.structure.digests import (
    ATOMIC_NUMBER,
    DUPLICATE,
    IDENTITY_REFUSED,
    ISOTOPE,
    RADICAL,
    SKELETON_REFUSED,
    UNFOLDABLE,
    batch_digests,
    graph_digests,
    rdkit_digests,
    row_digests,
    structure_digests,
)
from casmi.structure.graph import _graph_chunk
from casmi.structure.skeleton import SKELETON

EXPLICIT_H = ["[H]/N=C/C", "[H]/N=C(/C)C", "C/N=N/[H]", "[H]/N=C/c1ccccc1", "[H]C([H])([H])O", "[H]/C(C)=C(/[H])C", "[H]N1C=CC=C1", "C[C@H](N)C(=O)O", "[H]OC(=O)C"]
# store rows whose certificate searches pass `certify.LEAVES`: the skeleton's only, and both
REFUSED = {"C1CCC(CC1)C(C2CCCCC2)(C3=CC=CC=C3)C(C4CCCCC4)(C5CCCCC5)C6=CC=CC=C6": SKELETON_REFUSED,
           "CCP(CC)(CC)(CC)OP(=O)(OP(CC)(CC)(CC)CC)OP(CC)(CC)(CC)CC": SKELETON_REFUSED | IDENTITY_REFUSED}


def _pack_form(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """The drawn graph as the pack holds it (`casmi.e2s.pack`): atoms (element, H, charge), bonds (i, j, type)."""
    t = tensors(smiles)
    i, j = np.nonzero(np.triu(t.bonds))
    return np.stack([t.element, t.hs, t.charge], 1).astype(np.int8), np.stack([i, j, t.bonds[i, j]], 1).astype(np.uint8)


def _kernel(atom: np.ndarray, bond: np.ndarray) -> tuple:
    return row_digests(atom[:, 0], atom[:, 1], atom[:, 2], bond[:, :2], bond[:, 2], ATOMIC_NUMBER)


def _rdkit(smiles: str) -> tuple[int, int]:
    """(skeleton, drawn identity) as `casmi.generate.products` gives them (`database_identities`' reading)."""
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    return skeleton_of(mol), digests(mol)[0]


def _graph_columns(smiles: list[str]) -> dict[str, np.ndarray]:
    """Drawn graph store columns (`casmi.structure.graph`) of `smiles`, as `CSRCache.columns` gives them."""
    cols, lengths = _graph_chunk(smiles)
    return {**cols, **{k: np.r_[0, np.cumsum(v)] for k, v in lengths.items()}}


@pytest.mark.parametrize("smiles", [*SMILES, *EXPLICIT_H])
def test_digests_match_products(smiles):
    skeleton, ident, flags = _kernel(*_pack_form(smiles))
    assert flags == 0
    assert (int(skeleton), int(ident)) == _rdkit(smiles)


# One metric key, drawn with the metal bonded and as a salt: the InChI main layer disconnects metal bonds.
METAL_DRAWINGS = [("CC(=O)O[Na]", "CC(=O)[O-].[Na+]"), ("CC(=O)O[K]", "CC(=O)[O-].[K+]")]


@pytest.mark.parametrize("bonded,salt", METAL_DRAWINGS)
def test_skeleton_cuts_metal_bonds(bonded, salt):
    from casmi.chem import metric_key
    from casmi.structure.skeleton import skeleton_digest

    assert metric_key(bonded) == metric_key(salt) is not None
    kernel = [int(_kernel(*_pack_form(s))[0]) for s in (bonded, salt)]
    assert kernel[0] == kernel[1] == _rdkit(bonded)[0] == _rdkit(salt)[0] == skeleton_digest(bonded) == skeleton_digest(salt)
    assert skeleton_digest(bonded) != skeleton_digest("CC(=O)O[Na].C")  # the cut keeps the metal atom


def test_skeleton_of_metal_free_graph_is_certificate_v1():
    """certificate-v2 differs from v1 only by cutting metal bonds: on a graph without one it is v1's digest, which is
    why stores of v1 read as v2's (`casmi.structure.skeleton.SAME_AS`)."""
    from casmi.structure.certify import SKELETON_BOND, SKELETON_RADIX, certificate, csr_of, digest
    from casmi.structure.skeleton import skeleton_digest

    for smiles in SMILES[:20]:
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
        element = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.int64)
        ends = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int64).reshape(-1, 2)
        off, nbr, lab = csr_of(len(element), ends, np.full(len(ends), SKELETON_BOND, np.int64))
        v1 = certificate(element, off, nbr, lab, SKELETON_RADIX)
        if len(v1):
            assert int(digest(v1)) == skeleton_digest(smiles), smiles


def test_a_digest_store_of_v1_is_refused_though_v1_stores_read_as_v2(tmp_path):
    """The digest store holds a row with a bond to a metal (an undrawn organotin), so its v1 copy is not v2's."""
    from casmi.structure.digests import DigestStore
    from casmi.structure.skeleton import SAME_AS

    assert "certificate-v1" in SAME_AS
    for tag, ok in (("certificate-v1", False), (SKELETON, True)):
        (tmp_path / "meta.json").write_text(json.dumps({"rows": 0, "appends": [], "skeleton": tag}))
        if ok:
            DigestStore(tmp_path).check()
        else:
            with pytest.raises(ValueError, match="skeleton_v2"):
                DigestStore(tmp_path).check()
    rdkit_v2 = rdkit_digests("CCCC[Sn](CCCC)(CCCC)c1ccccc1")[0]
    assert rdkit_v2 == rdkit_digests("CCCC.CCCC.CCCC.c1ccccc1[Sn]")[0]  # the Sn-C bonds are cut


def test_kept_hydrogen_is_flagged():
    for smiles in ("[H][H]", "[H+].[Cl-]", "[H-].[Na+]"):
        assert _kernel(*_pack_form(smiles))[2] & UNFOLDABLE, smiles


def test_batch_matches_rows():
    graphs = [_pack_form(s) for s in [*SMILES[:8], *EXPLICIT_H]]
    atom = np.concatenate([a for a, _ in graphs])
    bond = np.concatenate([b for _, b in graphs])
    atom_off = np.r_[0, np.cumsum([len(a) for a, _ in graphs])]
    bond_off = np.r_[0, np.cumsum([len(b) for _, b in graphs])]
    rows = np.array([9, 0, 3, 12], np.int64)
    skeleton, ident, flags = batch_digests(atom[:, 0], atom[:, 1], atom[:, 2], atom_off, bond[:, :2], bond[:, 2],
                                           bond_off, rows)
    for t, r in enumerate(rows.tolist()):
        assert (skeleton[t], ident[t], flags[t]) == _kernel(*graphs[r])


def test_hydrogen_atoms_are_folded():
    """The imine hydrogens above stay atoms of their own in the drawn graph, so their digests exercise the fold."""
    assert sum(int((_pack_form(s)[0][:, 0] == ELEMENT_INDEX["H"]).sum()) for s in EXPLICIT_H) == 4


def test_graph_store_digests_match_products():
    smiles = [*SMILES, *EXPLICIT_H]
    skeleton, ident, flags = graph_digests(_graph_columns(smiles), np.arange(len(smiles)))
    assert not flags.any()
    assert [(int(s), int(i)) for s, i in zip(skeleton, ident, strict=True)] == [_rdkit(s) for s in smiles]


@pytest.mark.parametrize("smiles", [*SMILES[:10], *EXPLICIT_H, "[CH2]CC", "C[N+](C)(C)[O-]"])
def test_rdkit_digests_match_products(smiles):
    assert rdkit_digests(smiles) == _rdkit(smiles)


def test_refused_rows_are_flagged_and_not_searched_again():
    cols = _graph_columns(list(REFUSED))
    _, _, flags = graph_digests(cols, np.arange(len(REFUSED)))
    assert flags.tolist() == list(REFUSED.values())
    for smiles, refused in REFUSED.items():
        assert rdkit_digests(smiles, refused) == rdkit_digests(smiles) == _rdkit(smiles)


def test_structure_digests_route_copy_and_match_products():
    smiles = ["CC(=O)C", "CC(O)=C", "Oc1ccccn1", "O=c1cccc[nH]1", "[CH2]C(C)C", *REFUSED, "CCO"]
    rep = np.array([0, 0, 2, 2, 4, 5, 6, 7])  # two tautomer pairs, each one representative and one duplicate
    heap = np.frombuffer("".join(smiles).encode(), np.uint8)
    off = np.r_[0, np.cumsum([len(s.encode()) for s in smiles])]
    radical = np.array([Descriptors.NumRadicalElectrons(Chem.MolFromSmiles(s)) > 0 for s in smiles])
    skeleton, identity, route, report = structure_digests(_graph_columns(smiles), 0, rep, radical, heap, off, chunk=3)
    want = [_rdkit(s) for s in smiles]
    assert identity.tolist() == [i for _, i in want]  # a duplicate's identity is its own drawing's
    assert skeleton.tolist() == [want[r][0] for r in rep]  # its skeleton its representative's
    assert skeleton.tolist() == [s for s, _ in want]  # which is its own
    assert (route[[1, 3]] & DUPLICATE).all() and route[4] & RADICAL
    assert route[5] & SKELETON_REFUSED and route[6] & IDENTITY_REFUSED
    assert report["duplicate_skeleton_disagreements"] == 0 and report["duplicate_skeletons_checked"] == 2
    assert report["rdkit_rows"] == 3


def test_store_appends_and_gives_new_structures_ids(tmp_path, monkeypatch):
    """Database ids first, then `sids` draws and digests structures the stores lack, and reads the rest."""
    from casmi.cache import CSRCache
    from casmi.structure import graph
    from casmi.structure.digests import DigestStore, sids, skeletons

    graphs = CSRCache(tmp_path / "graphs", graph._graph_chunk, graph.GROUPS)
    monkeypatch.setattr(graph, "graph_cache", lambda: graphs)
    database = ["CC(=O)C", "CC(O)=C", "c1ccccc1O"]
    assert graphs.rows(pl.Series(database), workers=1).tolist() == [0, 1, 2]
    store = DigestStore()
    assert str(store.root).startswith(str(graphs.root)) and len(store) == 0
    heap = np.frombuffer("".join(database).encode(), np.uint8)
    off = np.r_[0, np.cumsum([len(s) for s in database])]
    arrays = structure_digests(graphs.columns(), 0, np.array([0, 0, 2]), np.zeros(3, bool), heap, off)
    store._append(dict(zip(("skeleton", "identity", "route"), arrays[:3], strict=True)), arrays[3], database_rows=3,
                  skeleton=SKELETON)
    with open(store.root / "route.bin", "ab") as f:  # an append that died before its commit
        f.write(b"junk")
    new = ["CC1(C)CC1", "[CH2]CC"]  # the graph store appends what it lacks in sorted order
    assert sids([database[2], new[1], new[0], database[0]], workers=1).tolist() == [2, 4, 3, 0]
    assert len(store) == 5 and store.meta["database_rows"] == 3 and len(store.meta["appends"]) == 2
    want = [_rdkit(s) for s in [*database, *new]]
    assert store.identity.tolist() == [i for _, i in want]
    assert store.skeleton.tolist() == [want[0][0], want[0][0], *[s for s, _ in want[2:]]]
    assert store.route[4] & RADICAL and store.route[1] & DUPLICATE
    assert sids(new, workers=1).tolist() == [3, 4] and len(store) == 5
    # Rows of another skeleton definition are not extended under this one, nor read as its skeletons.
    meta = json.loads((store.root / "meta.json").read_text())
    (store.root / "meta.json").write_text(json.dumps(meta | {"skeleton": "elementgraph"}))
    with pytest.raises(ValueError, match="rebuild it"):
        sids(["CCCCO"], workers=1)
    with pytest.raises(ValueError, match="rebuild it"):
        skeletons(database, workers=1)


def test_extend_streams_in_chunks_and_sids_digests_only_through_its_largest_id(tmp_path, monkeypatch):
    """`extend` commits chunk by chunk, in this process or a pool, with the digests a single pass gives; `sids`
    digests up to the largest id it was asked for, leaving rows other paths appended past it to the first caller
    that needs them."""
    from casmi.cache import CSRCache
    from casmi.structure import graph
    from casmi.structure.digests import DigestStore, sids

    graphs = CSRCache(tmp_path / "graphs", graph._graph_chunk, graph.GROUPS)
    monkeypatch.setattr(graph, "graph_cache", lambda: graphs)
    database = ["CC(=O)C", "CC(O)=C", "c1ccccc1O"]
    graphs.rows(pl.Series(database), workers=1)
    store = DigestStore()
    heap = np.frombuffer("".join(database).encode(), np.uint8)
    off = np.r_[0, np.cumsum([len(s) for s in database])]
    arrays = structure_digests(graphs.columns(), 0, np.array([0, 0, 2]), np.zeros(3, bool), heap, off)
    store._append(dict(zip(("skeleton", "identity", "route"), arrays[:3], strict=True)), arrays[3], database_rows=3,
                  skeleton=SKELETON)
    # another path draws structures without digesting them: the backlog
    backlog = sorted(["CC1(C)CC1", "[CH2]CC", "OCC=O", "C1COC1", "CC[N+](C)(C)C", "[2H]C(Cl)Cl", "CC=CO"])
    rows = graphs.rows(pl.Series(backlog), workers=1)
    assert rows.tolist() == list(range(3, 10))
    assert sids([backlog[1]], workers=1).tolist() == [4] and len(store) == 5  # through id 4, not the rest
    assert store.extend(upto=7, chunk=2, workers=1) == 2 and len(store) == 7  # an extend that stopped at 7
    from casmi.structure import digests

    monkeypatch.setattr(digests, "PART", 1)  # radicals parsed in a pool of 2, one SMILES a task, parts concatenated
    assert store.extend(chunk=2, workers=2) == 3 and len(store) == 10  # resumes there: chunks 7-8 and 9
    assert [a["first"] for a in store.meta["appends"][1:]] == [3, 5, 7, 9]
    want = [_rdkit(s) for s in [*database, *backlog]]
    assert store.identity.tolist() == [i for _, i in want]
    assert store.skeleton[3:].tolist() == [s for s, _ in want[3:]]
    assert store.route[3 + backlog.index("[CH2]CC")] & RADICAL
    assert store.route[3 + backlog.index("[2H]C(Cl)Cl")] & ISOTOPE
    assert store.extend(workers=1) == 0


def test_skeletons_read_only_compute_what_the_stores_lack_and_add_nothing(tmp_path, monkeypatch):
    """`skeletons(extend=False)`: stored skeletons by id where a structure has one, `skeleton_digest` for the rest,
    the stores untouched (evaluation candidates seen once are not worth a structure id)."""
    from casmi.cache import CSRCache
    from casmi.structure import graph
    from casmi.structure.digests import DigestStore, skeletons
    from casmi.structure.skeleton import skeleton_digest

    graphs = CSRCache(tmp_path / "graphs", graph._graph_chunk, graph.GROUPS)
    monkeypatch.setattr(graph, "graph_cache", lambda: graphs)
    database = ["CC(=O)C", "CC(O)=C", "c1ccccc1O"]
    graphs.rows(pl.Series(database), workers=1)
    store = DigestStore()
    heap = np.frombuffer("".join(database).encode(), np.uint8)
    off = np.r_[0, np.cumsum([len(s) for s in database])]
    arrays = structure_digests(graphs.columns(), 0, np.array([0, 0, 2]), np.zeros(3, bool), heap, off)
    # A stored skeleton that is not the SMILES' own computed one shows which path gave each value.
    planted = arrays[0].copy()
    planted[2] = 12345
    store._append({"skeleton": planted, "identity": arrays[1], "route": arrays[2]}, arrays[3], database_rows=3,
                  skeleton=SKELETON)
    graphs.rows(pl.Series(["CCCC"]), workers=1)  # drawn but not digested: it has no stored skeleton
    asked = ["c1ccccc1O", "CC1(C)CC1", "CCCC", "not a smiles", "CC(=O)C"]
    got = skeletons(asked, workers=1, extend=False)
    assert got.tolist() == [12345, skeleton_digest("CC1(C)CC1"), skeleton_digest("CCCC"), 0, int(planted[0])]
    assert len(graphs) == 4 and len(DigestStore()) == 3
