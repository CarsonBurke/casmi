import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import metric_key
from casmi.data.held_panels import Exclusion
from casmi.molgraph import encode
from casmi.rank import fold_table
from casmi.structure.graph import drawn_graph
from casmi.structure.skeleton import skeleton_digest
from scripts.bench.refit_rank import (
    DRAWINGS,
    READOUT,
    donor_binding,
    identity_prefilter,
    load_scores,
    remove_library_only,
    select_evidence,
    signature,
    write_incremental_pool,
)
from scripts.bench.refit_rank_data import CandidateGuard, WholeSourceGuard, donor_queries, heavy_formula
from scripts.bench.refit_rank_graph import (
    core_hash,
    heavy_topology,
    legacy_signatures,
    legacy_topology_mismatches,
    merge_hashes,
)
from scripts.bench.refit_reference import refine


def test_donor_keeps_physical_qids_and_drops_entire_vetoed_bags():
    queries = pl.DataFrame({
        "qid": [4, 10, 13, 20, 26, 50], "mol_id": [0, 1, 2, 3, 4, 5], "pool": ["np", "pub", "pub", "pub", "np", "e180"],
        "cls": ["C1", "C2", "C2", "C3", "C3", "C3"], "key": ["a", "b", "c", "d", "e", "f"],
        "spectra": [[1, 2], [3], [4, 5], [6], [8], [7]], "formula": ["C2H4O", "C2H4O", "C2H4O", "C2OH6", "C3H8", "C2H4O"],
    })
    meta = pl.DataFrame({"mol_id": [0, 0, 0, 1, 2, 2, 3, 5, 4]})
    held = Exclusion(np.array([False] * 5 + [True, False, False, False]), np.array([1]), pl.Series(["b"]))
    external = pl.DataFrame({"key": ["z"], "hill": ["C2H6O"]})
    found, report = donor_queries(queries, meta, held, external)
    assert found.select("qid", "spectra").rows() == [(4, [1, 2]), (26, [8])]
    assert report["scans"] == 3
    broken = meta.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(0).otherwise(pl.col("mol_id")).alias("mol_id"))
    with pytest.raises(ValueError, match="uniquely by owner"):
        donor_queries(queries, broken, held, external)


def test_candidate_veto_normalized_identity_and_stereo_free_scaffold(tmp_path: Path):
    key = metric_key("CC=O")
    assert key == metric_key("C=CO")
    scaffold = "c1ccc(-c2ccccc2)cc1"
    held = CandidateGuard(pl.DataFrame({"smiles": ["CC=O", "CC"], "key": [key, metric_key("CC")], "scaffold": ["", ""]}),
                          pl.Series([key]), pl.Series(["C2O", "C2N"]), pl.Series([scaffold]),
                          pl.DataFrame({"key": ["z"], "hill": ["C2H7N"]}), tmp_path)
    inputs = pl.DataFrame({"smiles": ["C=CO", "C1CO1", "Cc1ccc(-c2ccccc2)cc1", "CC", "CCN", "C[NH3+]"],
                          "formula": ["C2H4O", "C2H4O", "C13H12", "C2H6", "C2NH7", None]})
    assessed = held.assess(inputs, 1).sort("smiles")
    assert assessed.filter(pl.col("series_identity"))["smiles"].to_list() == ["C=CO"]
    assert assessed.filter(pl.col("series_scaffold"))["smiles"].to_list() == ["Cc1ccc(-c2ccccc2)cc1"]
    assert assessed.filter(pl.col("external"))["smiles"].to_list() == ["CCN"]
    assert assessed.filter(pl.col("measured"))["smiles"].to_list() == ["C=CO", "CC"]
    assert pl.DataFrame({"hill": ["C2H4O", "He", "H2O", "H", "CHBrClF"]}).select(heavy_formula()).to_series().to_list() == [
        "C2O", "He", "O", "", "CBrClF",
    ]


def test_whole_source_holds_keys_but_keeps_distinct_isomers(tmp_path: Path):
    identity, neighbour = metric_key("CC=O"), metric_key("CCN")
    source = WholeSourceGuard(pl.Series([identity, neighbour]), pl.DataFrame({
        "key": [identity, neighbour], "smiles": ["CC=O", "CCN"], "heavy": ["C2O", "C2N"],
    }))
    external = pl.DataFrame({"key": ["unrelated"], "hill": ["C2H6O"]})
    guard = CandidateGuard(pl.DataFrame({"smiles": ["CCN"], "key": [neighbour], "scaffold": [""]}),
                           pl.Series([], dtype=pl.String), source.drawings["heavy"], pl.Series([], dtype=pl.String),
                           external, tmp_path, whole_source=source)
    inputs = pl.DataFrame({"smiles": ["CC=O", "C=CO", "C1CO1", "CCN", "CCO", "CC"],
                          "formula": ["C2H4O", "C2H4O", "C2H4O", "C2H7N", "C2H6O", "C2H6"]})
    annotations = identity_prefilter(inputs.lazy(), source).collect()
    assert annotations.filter(pl.col("whole_literal"))["smiles"].to_list() == ["CC=O", "CCN"]
    assert annotations.filter(pl.col("identity_probe"))["smiles"].to_list() == ["C=CO", "C1CO1", "CCO"]
    found = guard.assess(inputs, 1)
    assert set(found.filter(pl.col("whole_source"))["smiles"]) == {"CC=O", "C=CO", "CCN"}
    assert found.filter(pl.col("external"))["smiles"].to_list() == ["CCO"]
    incremental = guard.whole_source_only().assess(inputs, 1)
    assert incremental.sort("smiles")["whole_source"].equals(found.sort("smiles")["whole_source"])
    assert not incremental["external"].any()

    queries = pl.DataFrame({"qid": [5, 7, 14, 31], "mol_id": [10, 11, 12, 13], "pool": ["pub"] * 4,
                             "cls": ["C3"] * 4, "key": [identity, "different", "copy", "zenodo"],
                             "formula": ["C2H4O", "C2H4O", "C2H4O", "C2H6O"], "spectra": [[0], [1], [2, 3], [4]]})
    meta = pl.DataFrame({"mol_id": [10, 11, 12, 12, 13]})
    held = Exclusion(np.array([False, False, False, True, False]), np.array([]), pl.Series([], dtype=pl.String))
    included, report = donor_queries(queries, meta, held, external, source)
    assert included.select("qid", "spectra").rows() == [(7, [1])]
    assert report["donor_cells"][0]["whole_source_veto"] == 1


def test_reference_refinement_only_removes_physical_scan_rows():
    previous = np.array([False, True, True, True])
    protection = np.array([False, False, True, False])
    assert refine(previous, protection).tolist() == [False, True, False, True]
    assert previous.tolist() == [False, True, True, True]
    with pytest.raises(ValueError, match="same physical scan space"):
        refine(previous, protection[:-1])


@pytest.mark.parametrize("drawing", [
    "Cc1ccc(-c2ccccc2)cc1", "O=C1CCC(CCCC2CC(C)CCO2)CC1", "Cc1ccc2ncc(Br)c(C)c2c1",
    "CC1CC2CCC1C2=O", "CC1CC2(C1)CCC(C)CC2", "[2H]C1CC2(CCC2)CC(=O)C1", "C1CC(=C=C)CCC1",
])
def test_two_core_prescreen_keeps_murcko_matches(drawing):
    mol = Chem.MolFromSmiles(drawing)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    atoms, bonds, _ = drawn_graph(mol)
    core_atoms, core_bonds, _ = drawn_graph(core)
    assert core_hash(atoms, bonds) != 0
    assert core_hash(atoms, bonds) == core_hash(core_atoms, core_bonds)


def test_legacy_inverse_bytes_preserve_core_and_heavy_skeleton():
    drawings = ["Cc1ccc(-c2ccccc2)cc1", "[2H]C1CC2(CCC2)CC(=O)C1", "O=C(O)C", "CC(=O)[O-]"]
    packed = [encode(s) for s in drawings]
    requested = np.ones(len(packed), dtype=bool)
    cores, digests = legacy_signatures(np.arange(len(packed)), requested, requested, np.concatenate(packed),
                                       np.r_[0, np.cumsum([len(x) for x in packed])])
    assert cores.tolist() == [core_hash(*drawn_graph(Chem.MolFromSmiles(s))[:2]) for s in drawings]
    assert digests.tolist() == [skeleton_digest(s) for s in drawings]


def test_legacy_identity_screen_ignores_stereo_protons_and_bond_order():
    # Deuterating an H leaves the heavy graph. The legacy pack may omit the explicit atom.
    drawings = ["CC(=O)C", "C=C(C)O", "[2H]CC(=O)C", "CCCO", "C1COC1"]
    packed = [encode(s) for s in drawings]
    targets = np.array([heavy_topology(*drawn_graph(Chem.MolFromSmiles(drawings[0]))[:2])], dtype=np.uint64)
    rows = np.arange(len(drawings))
    enabled = np.array([True, True, True, True, False])
    excluded = legacy_topology_mismatches(rows, enabled, np.concatenate(packed),
                                          np.r_[0, np.cumsum([len(x) for x in packed])], targets)
    assert excluded.tolist() == [False, False, False, True, False]


def test_bulk_hash_merge_checks_secondary_and_handles_absence():
    queries = np.array([[7, 17], [9, 20], [1, 1], [8, 14], [9, 11]], dtype=np.uint64)
    ids = np.argsort(queries[:, 0], kind="stable")
    assert merge_hashes(ids, queries, np.array([2, 7, 9, 9], dtype=np.uint64),
                        np.array([4, 17, 11, 20], dtype=np.uint64), np.array([13, 2, 5, 1])).tolist() == [2, 1, -1, -1, 5]


def test_library_only_candidate_without_usable_owner_disappears():
    rows = pl.DataFrame({"ik14": ["a", "b", "c"], "lib_mol_id": [1, 2, 1], "in_library": [True] * 3,
                        "in_pubchem": [False, False, True], "in_coconut": [False] * 3,
                        "in_lotus": [False] * 3, "generated": [False] * 3})
    retained = remove_library_only(rows.lazy(), pl.Series([2])).collect()
    assert retained.select("ik14", "in_library", "lib_mol_id").rows() == [("b", True, 2), ("c", False, None)]


def test_incremental_archive_writer_keeps_physical_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from scripts.bench import refit_rank

    monkeypatch.setattr(refit_rank, "ARCHIVE_BATCH", 2)
    archive, target = tmp_path / "archive.parquet", tmp_path / "pool.parquet"
    rows = pl.DataFrame({"qid": [7, 3, 7, 7, 6], "ik14": ["c", "a", "d", "e", "b"],
                         "smiles": ["C", "N", "O", "S", "P"], "lib_mol_id": [9, 1, 2, 8, 3],
                         "in_library": [True] * 5, "generated": [False] * 5, "in_lotus": [False] * 5,
                         "in_coconut": [False] * 5, "in_pubchem": [True, True, False, False, False]})
    rows.write_parquet(archive)
    write_incremental_pool(archive, target, pl.Series([6, 7]), pl.Series(["O"]), pl.Series([3]))
    actual = pl.read_parquet(target)
    assert actual.schema == rows.schema
    assert actual.select("qid", "ik14", "in_library", "lib_mol_id").rows() == [(7, "c", False, None), (6, "b", True, 3)]


def test_score_stream_checks_physical_order_and_held_out_heads(tmp_path: Path):
    donors = tmp_path / "freeze"
    scores = tmp_path / "scores"
    donors.mkdir()
    scores.mkdir()
    folds = fold_table(np.array([3, 7, 8, 11, 20]), 5)
    fold_path = donors / "fold-map.parquet"
    folds.write_parquet(fold_path)
    (donors / "manifest.json").write_text(json.dumps({"format": 1, "outputs": {fold_path.name: signature(fold_path)}}))
    rows = pl.DataFrame({"qid": pl.Series([3, 3, 11], dtype=pl.UInt32), "ik14": ["a", "b", "e"], "smiles": ["N", "C", "O"]})
    roster = tmp_path / "pool.parquet"
    rows.write_parquet(roster)
    readout = rows.with_columns(fwd_readout=pl.Series([None, 0.2, 0.3], dtype=pl.Float32)).join(folds, on="qid", maintain_order="left")
    inv = rows.with_columns(inv_mean=pl.Series([0.1, 0.2, 0.3], dtype=pl.Float32))

    def seal(predict, bare):
        for name, table in (("readout.parquet", predict), ("inverse.parquet", bare)):
            table.write_parquet(scores / name)
        (scores / "manifest.json").write_text(json.dumps({
            "format": 1, **donor_binding(donors), "roster": signature(roster), "provenance": {"readout_oof": True},
            "outputs": {name: signature(scores / name) for name in ("readout.parquet", "inverse.parquet")},
        }))

    seal(readout, inv)
    found = load_scores(scores, roster, rows, donors, {"readout.parquet": READOUT}, fold_map=folds)
    assert found["fwd_readout"].null_count() == 1
    partial = select_evidence(scores, roster, donors, {"inverse.parquet": ("inv_mean",)}, rows[[1, 2]].select(DRAWINGS))
    assert partial["ik14"].to_list() == ["b", "e"]
    seal(readout.with_columns(fold=(pl.col("fold") + 1) % 5), inv)
    with pytest.raises(ValueError, match="held-out heads"):
        load_scores(scores, roster, rows, donors, {"readout.parquet": READOUT}, fold_map=folds)
    seal(readout.with_columns(pl.col("smiles").reverse()), inv)
    with pytest.raises(ValueError, match="physical"):
        load_scores(scores, roster, rows, donors, {"readout.parquet": READOUT}, fold_map=folds)
