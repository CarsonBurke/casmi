import numpy as np
import polars as pl

from casmi.chem import formula_mass, parse_formula
from scripts.foundations import msg_audit


def test_catalogue_uses_measured_windows_and_deduplicates_exact_keys(monkeypatch):
    mass = formula_mass(parse_formula("C6H12O6"))
    source = pl.DataFrame({
        "smiles": ["a", "b", "c", "outside", "salt.draw", "charged"],
        "formula": ["C6H12O6"] * 3 + ["C12H22O11", "C6H12O6", "C6H12O6+"],
    })
    q = pl.DataFrame({"qid": [7, 8, 9], "query_mass": [mass, mass * 1.000015, None]})

    def keys(drawings, workers):
        assert workers == 1
        assert drawings.to_list() == ["a", "b", "c"]
        return np.array([b"A" * 14, b"A" * 14, b"B" * 14])

    monkeypatch.setattr(msg_audit, "metric_keys", keys)
    got = msg_audit.catalogue_nominees(source, q, 1)
    assert got.select("qid", "smiles", "metric_key", "abs_ppm").rows() == [
        (7, "a", "A" * 14, 0.0),
        (7, "c", "B" * 14, 0.0),
    ]
