"""Tests of native acquisition binding and contained-copy owner embargo."""

import numpy as np
import polars as pl
import pytest

from scripts.bench.series_copies import Reference
from scripts.editproposer import copy_screen
from scripts.editproposer.copy_screen import Selection, filter_owners, rows_for_bags


def acquisition(rows: list[tuple[int, str, float, list[float], list[float]]]) -> Reference:
    owners, modes, precursor, mz, intensities = zip(*rows, strict=True)
    offset = np.r_[0, np.cumsum([len(row) for row in mz])]
    meta = pl.DataFrame({"mol_id": np.asarray(owners, np.uint32), "mode": modes, "precursor_mz": precursor})
    return Reference(meta, np.array(precursor), np.concatenate(mz), np.concatenate(intensities).astype(np.float32), offset)


def test_screen_removes_entire_owner_of_unequal_peak_copy():
    peaks = list(range(100, 180, 10))
    common = [1.0] * len(peaks)
    corpus = acquisition([
        (3, "positive", 250., peaks + [181.], common + [0.05]),
        (3, "positive", 250., [i + 2 for i in peaks], common),
        (5, "negative", 250., peaks, common),
        (6, "positive", 256., peaks, common),
    ])
    external = acquisition([
        (2, "positive", 410., peaks, common),
        (4, "positive", 250., peaks, common),
    ])
    external = Reference(external.meta, external.precursor_mz, external.mz, external.intensity,
                         external.peak_off.astype(np.uint64))
    owners = pl.DataFrame({"mol_id": np.array([3, 5, 6], np.uint32), "scans": [[0, 1], [2], [3]]})
    fit = Selection("fit", corpus, np.arange(4))
    kept, witness, stats = filter_owners(
        owners, fit, [Selection("np500", external, np.array([0])), Selection("h1", external, np.array([1]))],
    )
    assert kept["mol_id"].to_list() == [5, 6]
    assert witness.select("panel", "held_row", "fit_row", "fit_owner", "held_peaks", "fit_peaks").rows() == [
        ("h1", 1, 0, 3, 8, 9),
    ]
    assert stats["unequal_peak_witness_pairs"] == 1
    assert stats["fit_input_scans"] == 4
    assert stats["window_pairs"] == 2


def test_native_roster_checks_owners_before_copy_filtering():
    reference = acquisition([(4, "positive", 250., [100.], [1.])])
    assert rows_for_bags(pl.DataFrame({"owner": [4], "spectra": [[0]]}), "owner", reference, "held").tolist() == [0]
    with pytest.raises(ValueError, match="do not bind to the declared owners"):
        rows_for_bags(pl.DataFrame({"owner": [3], "spectra": [[0]]}), "owner", reference, "held")
    with pytest.raises(ValueError, match="do not address the signed store"):
        rows_for_bags(pl.DataFrame({"owner": [4], "spectra": [[-1]]}), "owner", reference, "held")


def test_registered_mirrors_of_contained_copy_also_remove_owner(tmp_path, monkeypatch):
    corpus = acquisition([
        (3, "positive", 250., [100.], [1.]),
        (5, "positive", 250., [100.], [1.]),
        (6, "positive", 250., [104.], [1.]),
    ])
    meta = corpus.meta.with_columns(pl.int_range(pl.len()).alias("spec_id"))
    corpus = Reference(meta, corpus.precursor_mz, corpus.mz, corpus.intensity, corpus.peak_off)
    selected = Selection("fit", corpus, np.arange(3))
    clean = pl.DataFrame({"mol_id": np.array([5, 6], np.uint32), "scans": [[1], [2]]})
    binding = {"arrays": {}, "serving_meta": {}}

    def close(data, corpus_meta, roots):
        assert data == tmp_path
        assert corpus_meta.columns == ["spec_id", "mol_id"]
        assert roots.tolist() == [0]
        return np.array([True, True, False]), binding

    monkeypatch.setattr(copy_screen, "selection_copy_mask", close)
    witnesses = pl.DataFrame({"fit_row": [0]})
    kept, manifest = copy_screen.close_registered_mirrors(tmp_path, clean, selected, witnesses,
                                                          {"stats": {"mirror": binding}})
    assert kept["mol_id"].to_list() == [6]
    assert manifest["additional_removed_owners"] == 1


def test_zero_copy_screen_returns_typed_empty_witnesses():
    peaks = list(range(100, 180, 10))
    common = [1.0] * len(peaks)
    corpus = acquisition([(3, "positive", 250., peaks, common)])
    external = acquisition([(4, "positive", 450., peaks, common)])
    owners = pl.DataFrame({"mol_id": [3], "scans": [[0]]})
    kept, witness, stats = filter_owners(
        owners, Selection("fit", corpus, np.array([0])), [Selection("h1", external, np.array([0]))],
    )
    assert kept.equals(owners)
    assert witness.is_empty()
    assert witness.schema["panel"] == pl.String
    assert stats["window_pairs"] == 0
