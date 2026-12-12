"""Reference deletions must also remove the partner priors from shared parts."""

import numpy as np
import pytest
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery.far_proposer_contacts import contacts, subset
from scripts.discovery.far_proposer_grammar import index
from scripts.discovery.far_proposer_source import family


def test_different_attachment_contexts_are_physically_removed():
    smiles = ["CO", "CN", "CC", "COC", "CCO", "CCl", "CC(C)O", "C[N+](=O)[O-]", "NCO"]
    graphs = [tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(name))) for name in smiles]
    full, _ = index(graphs)
    partner, _ = contacts(full, graphs)
    for remain in ([0], [1], [2, 4, 6], [2, 3, 4, 8], [1, 2, 5, 7, 8]):
        keep = np.isin(np.arange(len(graphs)), remain)
        exact, _ = index([graphs[i] for i in remain])
        assert subset(full, partner, keep).equals(exact)
    with pytest.raises(ValueError, match="empty fit"):
        subset(full, partner, np.zeros(len(graphs), bool))


def test_merged_extension_labels():
    assert family("gnps-multiplex_ext") == family("GNPS")
    assert family("enveda-180_ext") == family("enveda-180")
    assert family("massbank_ext") == family("MassBank")
    assert family("monA") != family("GNPS")


def test_isolation_and_dense_remap(tmp_path):
    import polars as pl

    from scripts.discovery.far_proposer import HYDROGEN, parse_adduct, spectra
    from scripts.discovery.far_proposer_fold import run
    from scripts.discovery.far_proposer_stress import project_signal

    parts, _ = index([tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles("CO")))])
    raw = pl.DataFrame(
        {
            "molecule_id": ["q"],
            "precursor_mz": [parse_adduct("[M+H]+").ion_mz(24 + 6 * HYDROGEN)],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [[15.023, 17.04]],
            "ms2_normalized_intensities": [[1.0, 0.5]],
        }
    )
    raw.write_ipc(tmp_path / "test.arrow")
    parts.drop("skeleton").write_ipc(tmp_path / "parts.arrow")
    bank = spectra(pl.concat([raw] * 4))
    project_signal(bank, np.array([0, 0, 1, 1]), np.array([False, True]), tmp_path / "measured.npz")
    with np.load(tmp_path / "measured.npz") as projected:
        assert projected["owner"].tolist() == [0, 0]
        assert len(projected["indptr"]) == 3
    (tmp_path / "labels").write_text("forbidden")
    with pytest.raises(ValueError, match="unexpected role input"):
        run(tmp_path)
    (tmp_path / "labels").unlink()
    run(tmp_path)
    offers = pl.read_ipc(tmp_path / "response.arrow")
    assert offers["routes"][0] == 1
    assert Chem.MolToSmiles(Chem.MolFromSmiles(offers["smiles"][0][0])) == "CC"


def test_uniform_owner_size_control_exactly_accounts_shared_support():
    from itertools import combinations

    from scripts.discovery.far_proposer_source_judge import survive

    left, right = {0, 1, 2}, {1, 3}
    for d in range(7):
        actual = [bool(set(items) & left and set(items) & right) for items in combinations(range(6), d)]
        assert np.isclose(survive(6, d, left, right), np.mean(actual))
