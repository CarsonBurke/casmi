import numpy as np
import polars as pl

from scripts.bench.series_copies import Reference
from scripts.iso_rag.source_refcheck import classify, physical_links, provenance_links, reference_window_rows


def reference(peaks, mode, precursor):
    mz = np.concatenate(peaks).astype(np.float64)
    meta = pl.DataFrame({"mode": mode, "precursor_mz": precursor})
    intensity = np.where(mz == 29, .01, 1).astype(np.float32)
    return Reference(meta, meta["precursor_mz"].to_numpy(), mz, intensity,
                     np.r_[0, np.cumsum([len(p) for p in peaks], dtype=np.int64)])


def test_physical_links_use_polarity_windows_and_find_processed_copies():
    shared = np.arange(10, 18)
    served = reference([shared, shared, shared, shared],
                       ["positive", "negative", "positive", "positive"], [100., 100., 108., 200.])
    external = reference([shared, np.r_[shared, 29], shared + 1, shared[:4]],
                         ["positive"] * 4, [100., 100., 108., 201.])
    np.testing.assert_array_equal(reference_window_rows(served, external), [0, 2, 3])
    links, counts = physical_links(served, external)
    assert set(links.select("left", "right", "method").iter_rows()) == {
        (0, 4, "equal_count"), (0, 5, "contained"), (4, 5, "contained"),
    }
    assert counts["audited_query_scans"] == 3
    assert counts["packed_served_rows"] == 3


def test_aliases_and_transitive_components_collapse_acquisition_and_held_copies():
    candidates = pl.DataFrame({
        "qid": [5, 7, 8, 8, 9], "n_peaks": [20, 10, 4, 8, 6],
        "provenance": ["MassBank:LU1", "MoNA:LU1", "MoNA:LU2", "MoNA:LU2", "MoNA:LU1"],
        "mode": ["positive"] * 5, "adduct": ["[M+H]+"] * 5,
        "source": ["hmdb_experimental"] * 5, "metric_key": ["A", "A", "B", "B", "C"],
        "record_id": ["H1", "H2", "H3", "H4", "H5"],
    })
    served = 20
    physical = pl.DataFrame({"left": [3], "right": [20], "cosine": [.999], "method": ["contained"]})
    aliases = provenance_links(candidates, served)
    assert aliases.select("left", "right").rows() == [(20, 21), (22, 23)]
    held = pl.DataFrame({"qid": [5], "held_row": [3]})
    parts, _ = classify(candidates, pl.concat([physical, aliases]), served, held)
    assert parts["acquisition_group"].to_list() == [3, 3, 22, 22, 24]
    assert parts["held_copy"].to_list() == [True, True, False, False, False]
    assert parts["own_held_copy"].to_list() == [True, False, False, False, False]
    assert parts["status"].to_list() == [
        "served_copy", "served_copy", "no_copy_at_registered_thresholds",
        "no_copy_at_registered_thresholds", "containment_inconclusive",
    ]
