"""Synthetic W1 acquisition checks, without archive or cache access."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_queries as sq
from scripts.v33.masked_policy import opaque


@pytest.fixture
def example():
    names = pl.DataFrame({"uid": ["w1:2", "w1:5:c3", "w1:9"]})
    ids = sorted([opaque("w1:2"), opaque("w1:5:c3")])
    first = 2 if ids[0] == opaque("w1:2") else 5
    queries = pl.DataFrame({"mol_id": [first, 7 - first], "spectra": [[2, 0], [1]]})
    raw = pl.DataFrame(
        {
            "molecule_id": [ids[0], *ids],
            "spectrum_id": ["r0", "r1", "r2"],
            "instrument_type": ["a", "b", "a"],
            "adduct": ["X", "X", "Y"],
            "precursor_mz": [5.0, 7.0, 9.0],
            "collision_energy_ev": [[25.0], None, [0.0, 17.0]],
            "ms2_mzs": [[3.0, 4.0], [1.0], [2.0]],
            "ms2_normalized_intensities": [[1.0, 0.25], [0.75], [0.5]],
            "lib": ["untrusted"] * 3,
            "truth_key": ["untrusted"] * 3,
            "masked_c3": [False, False, True],
        }
    )
    metadata = pl.DataFrame(
        {
            "scan": [2, 0, 1],
            "mol_id": [first, first, 7 - first],
            "n_peaks": [2, 1, 1],
            "lib": ["gnps-multiplex_ext", "Enveda", "MassBank_extra"],
            "domain": ["a", "b", "a"],
            "adduct": ["X", "X", "Y"],
            "precursor_mz": [5.0, 7.0, 9.0],
        }
    )
    arrays = {
        "peak_off": np.array([0, 1, 2, 4]),
        "mz": np.arange(1.0, 5.0),
        "intensity": np.array([0.75, 0.5, 1.0, 0.25], np.float32),
        "ce": np.array([[np.nan, -1], [0.0, 17.0], [25.0, np.nan]]),
    }
    return raw, names, queries, metadata, arrays


def test_owner_order_and_acquisition_identity(example):
    raw, names, queries, metadata, arrays = example
    scans = sq.roster(raw, names, queries)
    assert scans["scan"].to_list() == [2, 0, 1]
    assert sq.verify(raw, scans, metadata, arrays.__getitem__) == 4
    with pytest.raises(ValueError, match="metadata"):
        sq.verify(raw, scans, metadata.reverse(), arrays.__getitem__)


def test_query_whitelist_is_distinct_from_vetoes(example):
    raw, _, _, metadata, _ = example
    physical = [
        "spectrum_id",
        "molecule_id",
        "precursor_mz",
        "adduct",
        "collision_energy_ev",
        "instrument_type",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    wanted = raw.select(physical)
    query = sq.measured(raw, wanted.schema)
    assert query.drop("spectrum_id").equals(wanted.drop("spectrum_id"))
    assert query["spectrum_id"].n_unique() == 3
    assert set(query["spectrum_id"]).isdisjoint(raw["spectrum_id"])
    with pytest.raises(ValueError, match="schema"):
        sq.measured(raw, raw.schema)
    labels = sq.domains(raw, metadata["lib"])
    assert labels.columns == ["molecule_id", "lib", "instrument_type", "source"]
    assert labels["source"].to_list() == [["enveda", "gnps"], ["massbank"]]
    assert labels["molecule_id"].equals(query["molecule_id"].unique(maintain_order=True))
    with pytest.raises(ValueError, match="source"):
        sq.domains(raw, pl.Series(["lib", None, "lib"]))


def test_no_lost_reordered_or_duplicate_scans(example):
    raw, names, queries, *_ = example
    for changed in (raw.head(1), raw[[1, 0, 2]], raw[[0, 1, 1, 2]]):
        with pytest.raises(ValueError, match="scan order"):
            sq.roster(changed, names, queries)
    repeated = queries.with_columns(pl.Series("spectra", [[2, 0], [0]]))
    with pytest.raises(ValueError, match="multiplicity"):
        sq.roster(raw, names, repeated)


@pytest.mark.parametrize("name", ["mz", "intensity", "ce", "peak_off"])
def test_exact_original_arrays_required(example, name):
    raw, names, queries, metadata, arrays = example
    scans = sq.roster(raw, names, queries)
    arrays[name].flat[-2] += 1
    with pytest.raises(ValueError, match="mismatch|peak counts"):
        sq.verify(raw, scans, metadata, arrays.__getitem__)
