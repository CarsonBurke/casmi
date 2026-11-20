import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from structure_cases import SMILES

from casmi.molstore import atom_features, bond_features
from casmi.structure.graph import CHARGE, HS, clipped, drawn_graph


@pytest.mark.parametrize("smiles", [*SMILES, "[NH4+].[Cl-]", "C" * 70 + "O", "[O-][N+](=O)C", "[SiH4]"])
def test_drawn_graph_is_the_store_featurisation(smiles):
    """Clipped, a drawn graph's atoms are `atom_features`; its bonds are `bond_features`, in RDKit's order."""
    mol = Chem.MolFromSmiles(smiles)
    atoms, bonds, feats = drawn_graph(mol)
    np.testing.assert_array_equal(clipped(atoms), atom_features(mol))
    ends, want = bond_features(mol)
    np.testing.assert_array_equal(bonds, ends)
    np.testing.assert_array_equal(feats, want)


def test_hydrogens_and_charge_are_exact():
    atoms, _, _ = drawn_graph(Chem.MolFromSmiles("[CH3-]"))
    assert atoms[0, HS] == 3 and atoms[0, CHARGE] == -1
    atoms, _, _ = drawn_graph(Chem.MolFromSmiles("[P+3]"))
    assert atoms[0, CHARGE] == 3 and clipped(atoms)[0, CHARGE] == 4


@pytest.mark.parametrize("smiles", ["C[Xe]C", "C" * 129, ""])
def test_unusable_structures_have_no_atoms(smiles):
    atoms, bonds, feats = drawn_graph(Chem.MolFromSmiles(smiles))
    assert atoms.shape == (0, 9) and bonds.shape == (0, 2) and feats.shape == (0, 3)


def test_unparsable_has_no_atoms():
    assert len(drawn_graph(None)[0]) == 0


GRAPH_SMILES = ["CCO", "c1ccccc1O", "C[N+](=O)[O-]", "[NH4+]", "[O-][S+2]([O-])C", "C[Xe]C", "not a smiles", "OCC(N)=O"]


def _encoded(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """molgraph records of `smiles` back to back, and their offsets (`casmi.molgraph`'s byte layout)."""
    from casmi.molgraph import encode
    parts = [encode(s) for s in smiles]
    return np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])]


def test_molgraph_record_is_drawn_graph_or_defers():
    """A molgraph record read back is `drawn_graph`; where a clip may hide the exact value (4 H, charge +-2) it
    defers to RDKit (None)."""
    from casmi.structure.graph import _molgraph_record
    data, off = _encoded(GRAPH_SMILES)
    deferred = []
    for row, smiles in enumerate(GRAPH_SMILES):
        got = _molgraph_record(data, off, row)
        if got is None:
            deferred.append(smiles)
            continue
        for a, b in zip(got, drawn_graph(Chem.MolFromSmiles(smiles)), strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b, err_msg=smiles)
    assert deferred == ["[NH4+]", "[O-][S+2]([O-])C"]


def test_heap_strings_read_as_strings_and_series():
    from casmi.structure.graph import HeapStrings
    heap = np.frombuffer("".join(GRAPH_SMILES).encode(), np.uint8)
    off = np.r_[0, np.cumsum([len(s) for s in GRAPH_SMILES])].astype(np.int64)
    strings = HeapStrings(heap, off)
    assert len(strings) == len(GRAPH_SMILES) and strings[2] == GRAPH_SMILES[2] and strings[1:4] == GRAPH_SMILES[1:4]
    series = strings.series(1, 5)
    assert series.to_list() == GRAPH_SMILES[1:5]
    assert (series.hash(seed=0) == pl.Series(GRAPH_SMILES[1:5]).hash(seed=0)).all()  # what the molgraph join keys on


def _graph_task(task: tuple[int, list[str]]) -> tuple[dict, dict]:
    from casmi.structure.graph import _graph_chunk
    return _graph_chunk(task[1])


def test_extend_appends_in_order_and_matches_compute_chunk(tmp_path):
    """Rows appended in a given order through tasks are the rows `rows()` computes for the same SMILES."""
    from casmi.cache import CSRCache
    from casmi.structure.graph import GROUPS, _graph_chunk
    ordered = CSRCache(tmp_path / "ordered", _graph_chunk, GROUPS)
    smiles = GRAPH_SMILES[::-1]
    rows = ordered.extend(smiles, _graph_task, [(0, smiles[:3]), (3, smiles[3:6]), (6, smiles[6:])], chunk=3, workers=2)
    assert rows.tolist() == list(range(len(smiles)))
    assert ordered.index().collect().sort("row")["smiles"].to_list() == smiles
    plain = CSRCache(tmp_path / "plain", _graph_chunk, GROUPS)
    mine = plain.rows(pl.Series(smiles), workers=2)
    a, b = ordered.columns(), plain.columns()
    for i, j in zip(rows.tolist(), mine.tolist(), strict=True):
        assert a["status"][i] == b["status"][j]
        for group, cols in GROUPS.items():
            if group is not None:
                for c in cols:
                    np.testing.assert_array_equal(a[c][a[group][i]:a[group][i + 1]], b[c][b[group][j]:b[group][j + 1]])
    with pytest.raises(AssertionError, match="cached already"):
        ordered.extend(["CCO"], _graph_task, [(0, ["CCO"])], chunk=1, workers=1)


def test_inverse_cache_reuses_drawn_records_in_legacy_order(tmp_path):
    from casmi.cache import CSRCache
    from casmi.molgraph import GraphCache, encode
    from casmi.structure.graph import GROUPS, _graph_chunk

    drawn = CSRCache(tmp_path / "drawn", _graph_chunk, GROUPS)
    current = GraphCache(tmp_path / "current", drawn)
    first = "c1ccccc1O"
    assert current.rows(pl.Series([first]), workers=1).tolist() == [0]
    assert len(drawn) == 0

    # Exercise signed charges, clipped H, unusable graphs, large atom counts,
    # and an append to both stores after the canonical database build.
    requested = [first, "[NH4+]", "C[Xe]C", "C" * 128, "[P+3]", "CCO", "[NH4+]"]
    drawn.rows(pl.Series(requested[1:5]), workers=1)
    (drawn.root / "database.json").write_text("{}")
    current.compute_chunk = None
    rows = current.rows(pl.Series(requested), workers=1, chunk=2)
    assert len(drawn) == 5
    names = [first, *sorted(set(requested) - {first})]
    assert rows.tolist() == [names.index(smiles) for smiles in requested]
    data, _, off = current.arrays()
    for smiles, row in zip(requested, rows, strict=True):
        np.testing.assert_array_equal(data[off[row] : off[row + 1]], encode(smiles), err_msg=smiles)


def test_inverse_cache_can_read_a_mounted_drawn_snapshot(tmp_path):
    from casmi.cache import CSRCache
    from casmi.molgraph import GraphCache, encode
    from casmi.molstore import GROUPS as FORWARD_GROUPS
    from casmi.molstore import GraphRecordCache, MolStore, process_smiles
    from casmi.structure.graph import GROUPS, _graph_chunk

    asset = CSRCache(tmp_path / "asset", _graph_chunk, GROUPS)
    asset.rows(pl.Series(["CCO"]), workers=1)
    (asset.root / "database.json").write_text("{}")
    mount = tmp_path / "mounted"
    for src in asset.root.rglob("*"):
        if src.is_file() and src.name != "lock":
            target = mount / src.relative_to(asset.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(src)
    drawn = CSRCache(mount, None, GROUPS)
    legacy = GraphCache(tmp_path / "writable", drawn)
    _, tasks = legacy.plan(["CCN", "CCO"], chunk=2, workers=1)
    _, positions, missing = tasks[0]
    assert positions.tolist() == [-1, 0]
    assert missing == ["CCN"]
    rows = legacy.rows(pl.Series(["CCO", "CCN"]), workers=1)
    data, _, off = legacy.arrays()
    for smiles, row in zip(["CCO", "CCN"], rows, strict=True):
        np.testing.assert_array_equal(data[off[row] : off[row + 1]], encode(smiles))
    forward = GraphRecordCache(tmp_path / "writable-forward", drawn)
    rows = forward.rows(pl.Series(["CCO", "CCN"]), workers=1)
    store = MolStore(forward)
    for smiles, row in zip(["CCO", "CCN"], rows, strict=True):
        expected = process_smiles(smiles)
        assert store.status[row] == expected.status
        for group, columns in FORWARD_GROUPS.items():
            if group is not None:
                off = getattr(store, group)
                for name in columns:
                    np.testing.assert_array_equal(getattr(store, name)[off[row] : off[row + 1]], getattr(expected, name))
    assert len(asset) == 1
    assert not (mount / "lock").exists()
