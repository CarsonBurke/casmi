import polars as pl

from casmi.data.corpus import identities


def test_representative_does_not_follow_row_order():
    """Equally measured spellings of one key: the smallest represents it, whatever the rows' order."""
    rows = pl.DataFrame({
        "normalized_smiles": ["CC(=O)[O-]", "CC(=O)O", "CCO"], "key": ["K", "K", "E"], "inchikey14": ["A", "B", "C"],
        "formula": ["C2H3O2", "C2H4O2", "C2H6O"], "mass": [59.01, 60.02, 46.04], "charge": [-1, 0, 0],
        "n_heavy": [4, 4, 3], "smiles": ["CC(=O)[O-]", "CC(=O)O", "CCO"], "n": [2, 2, 1]})
    seen = {identities(rows[order]).sort("key").select("smiles", "mass", "train_ik14s").rows().__repr__()
            for order in ([0, 1, 2], [1, 0, 2], [2, 1, 0])}
    assert len(seen) == 1
    k = identities(rows).filter(pl.col("key") == "K")
    assert k["smiles"].item() == "CC(=O)O" and k["n_spectra_raw"].item() == 4  # "CC(=O)O" < "CC(=O)[O-]"
