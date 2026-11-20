import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/toys"))
from peptide_read import reference_contests


def test_reference_read_excludes_query_mirrors_and_counts_only_catalogued_rivals(tmp_path):
    store = tmp_path / "library/spectra_store"
    store.mkdir(parents=True)
    # The second truth row duplicates the query in a different library. Only row 2 can serve as truth ref.
    pl.DataFrame(
        {"mol_id": [0, 0, 0, 1], "lib_id": [1, 2, 1, 2], "adduct": ["[M+H]+"] * 4, "high_res": [True] * 4}
    ).write_parquet(store / "meta.parquet")
    np.save(store / "peak_off.npy", [0, 2, 4, 6, 8])
    np.save(store / "mz.npy", [20.0, 25.0, 20.0, 25.0, 20.0, 35.0, 20.0, 25.0])
    np.save(store / "intensity.npy", np.ones(8, dtype=np.float32))
    anchors = tmp_path / "e2s/isomers/anchors"
    anchors.mkdir(parents=True)
    np.save(anchors / "own.npy", [100, -1])
    np.save(anchors / "group.npy", [3, 3])
    labels = pl.DataFrame({"mol_id": [0, 1], "key": ["one", "two"]})
    bags = pl.DataFrame({"mol_id": [0], "key": ["one"], "spec_ids": [[0]]})
    scores = pl.DataFrame({"mol_id": [0, 0], "candidate_key": ["one", "two"], "score": [1.0, 1.0]})
    table, n_pairs, availability = reference_contests(tmp_path, bags, labels, scores)
    assert n_pairs == 3
    assert table.select("ref_set", "compared", "compared_db").rows() == [("separate", 1, 0)]
    assert table.select("ref_top1", "ladder_top1", "ladder_rr").rows() == [(0.0, 0.5, 0.75)]
    assert table.select("ref_tied_rivals", "ladder_tied_rivals").rows() == [(0, 1)]
    assert availability["other_source"] == {"truth_reference": 0, "rival_reference": 1, "both": 0}
