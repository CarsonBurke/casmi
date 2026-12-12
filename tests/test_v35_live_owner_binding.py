"""Measure raw observation and Direct row binding without loading a model or any store."""

import numpy as np
import polars as pl
import pytest

from scripts.v34.raw_reader import RawReader
from scripts.v35.live_reader import LiveReader


class Store:
    status = np.zeros(48, dtype=np.int8)

    def __len__(self):
        return len(self.status)


def scans(ids, *, peaks=False):
    n = len(ids)
    return pl.DataFrame(
        {
            "molecule_id": ids,
            "precursor_mz": [120.0] * n,
            "adduct": ["[M+H]+"] * n,
            "ms2_mzs": [[20.0 + i] if peaks else [] for i in range(n)],
            "ms2_normalized_intensities": [[1.0] if peaks else [] for _ in range(n)],
        }
    )


@pytest.fixture
def reader():
    reader = LiveReader.__new__(LiveReader)
    reader.raw = RawReader.__new__(RawReader)
    reader.raw.adducts = ["[M+H]+", "[M-H]-"]
    reader._score_block = lambda *args: pytest.fail("unexpected model request")
    return reader


@pytest.mark.parametrize("axis", ["acquisition", "candidate"])
@pytest.mark.parametrize("bad", [None, "", " \t", "\x1f", "\x1fa", " a "])
def test_blank_or_ambiguous_owners_cannot_disappear_or_pool(reader, axis, bad):
    ids = ["a", bad]
    if axis == "acquisition":
        with pytest.raises(ValueError, match="acquisition owner"):
            reader.score(scans(ids), Store(), ["a"], [0])
    else:
        with pytest.raises(ValueError, match="candidate owner"):
            reader.score(scans(["a"]), Store(), ids, [0, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_numeric_id_cannot_bind_literal_text(reader, bad):
    with pytest.raises(ValueError, match="candidate owner"):
        reader.score(scans([str(bad)]), Store(), [bad], [0])
    token = pl.Series([bad]).cast(pl.String)[0]
    with pytest.raises(ValueError, match="acquisition owner"):
        reader.score(scans([bad]), Store(), [token], [0])


@pytest.mark.parametrize(
    "bad", ["ab", b"ab", {"a": 1, "b": 2}, {"a", "b"}, [["a"], ["b"]], np.array([["a"], ["b"]])]
)
def test_slot_ids_are_an_ordered_vector(reader, bad):
    with pytest.raises(ValueError, match="candidate owner"):
        reader.score(scans(["a", "b"]), Store(), bad, [0, 1])


@pytest.mark.parametrize("owners", [pl.Series([True, False]), pl.Series([1e-7, 3e-7]), pl.Series([0, 1])])
def test_typed_owner_spelling_matches_raw_reader_on_both_axes(reader, owners):
    raw = scans(owners)
    out, rank = reader.score(raw, Store(), owners.reverse(), [0, 1], keys=["A", "B"], direct=np.zeros(2))
    np.testing.assert_array_equal(out["n_scans"], [0, 0])
    np.testing.assert_array_equal(rank.order, [1, 0])


def test_interleaved_empty_owners_keep_separate_quotas_and_ties(reader):
    raw = scans([" B ", "A", " B ", "C"])
    ids = np.array(["A", " C\t", "B", "A", " C\t", "B", "B"], dtype=object)
    rows = np.array([1, 0, 1, 0, 1, 0, 2])
    keys = np.array(["A" * 14, "B" * 14, "C" * 14])[rows]
    direct = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    out, rank = reader.score(raw, Store(), ids, rows, keys=keys, direct=direct, limit=2)
    assert not out["n_scans"].any() and np.isnan(out["full"]).all()
    np.testing.assert_array_equal(rank.scores, direct)
    np.testing.assert_array_equal(rank.start, [0, 2, 4, 6])
    np.testing.assert_array_equal(rank.order, [5, 2, 3, 0, 4, 1])
    with pytest.raises(ValueError, match="Missing candidate"):
        reader.score(raw, Store(), ["B", "C"], [0, 1])


def test_no_scan_cap_or_cross_owner_assignment_for_interleaved_raw_scans(reader):
    raw = scans(["b", "a", "b", "c", "b", "b", "c", "b", "b"], peaks=True)
    raw = pl.concat([raw, raw.head(1)])  # exact repeat removed
    blocks = []
    reader._score_block = lambda out, block, store, spectra: blocks.append(block)
    reader.score(raw, Store(), ["c", "b", "a", "b"], [2, 1, 3, 0])
    (block,) = blocks
    np.testing.assert_array_equal(block.slots, [1, 3, 2, 0])
    np.testing.assert_array_equal(block.off, [0, 6, 12, 13, 15])
    np.testing.assert_array_equal(block.ids, [*range(6), *range(6), 6, 7, 8])
    np.testing.assert_array_equal(block.rows, [1] * 6 + [0] * 6 + [3, 2, 2])


def test_reject_changed_packer_owner_map_before_binding_slots(reader):
    raw = scans(["a", "b", "a"])
    spectra, groups, _ = reader.raw.pack(raw)
    reader.raw.pack = lambda observations: (spectra, groups, {"b": 0, "a": 1})
    with pytest.raises(ValueError, match="Packed acquisition owner order"):
        reader.score(raw, Store(), ["b", "a"], [0, 1])


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("ids", [["a", "a"], ["a", "b"]])
def test_drawing_has_one_key_even_across_owners_or_unsupported_slots(reader, ids, supported):
    with pytest.raises(ValueError, match="Conflicting canonical keys"):
        reader.score(
            scans(ids, peaks=supported), Store(), ids, [0, 0], keys=["A" * 14, "B" * 14], direct=np.ones(2)
        )


def test_score_only_repeats_and_cross_owner_drawing_aliases_remain_valid(reader):
    raw = scans(["a", "b"])
    out, rank = reader.score(raw, Store(), ["a", "b", "a"], [0, 0, 0])
    assert rank is None and not out["n_scans"].any()
    for rows in ([0, 0], [0, 1]):
        _, rank = reader.score(raw, Store(), ["a", "b"], rows, keys=["A" * 14] * 2, direct=np.ones(2))
        np.testing.assert_array_equal(rank.order, [0, 1])


def test_ambiguous_keys_cannot_bypass_42_distinct_supported_drawings(reader):
    slots = ["a"] * 43
    rows = [*range(42), 41]
    with pytest.raises(ValueError, match="Conflicting canonical keys"):
        reader.score(
            scans(["a"], peaks=True),
            Store(),
            slots,
            rows,
            keys=[f"K{i}" for i in range(43)],
            direct=np.ones(43),
        )
