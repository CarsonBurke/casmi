"""Exactness of the batched and sparse stage-one window operations."""

import numpy as np
import pytest
from test_v33_masked_catalogue import REMOVED, N, _catalogue

from casmi.retrieval.precursor_hypotheses import (
    CuratedPriors,
    PrecursorHypothesis,
    curated_window,
    retrieve_alt_hypothesis_rows,
    window_key_hints,
)
from casmi.v32.retrieval import CuratedCatalogue


def _scalar_lookup(priors, iks, flags, rows):
    out = {}
    for row, ik, flag in zip(rows, iks, flags, strict=True):
        hit = priors.get(bytes(ik))
        in_np = bool(flag & 6)
        if in_np or hit is not None:
            out[int(row)] = ((hit[0] if hit else False) or in_np, max(hit[1] if hit else 0.0, float(in_np)))
    return out


@pytest.mark.parametrize("dtype", ["S14", "S16", object])
def test_curated_window_verifies_full_key_and_flag_union(dtype):
    source = {"ABCDEFGHAAAAAA": (True, 2.5), "short": (False, 0.5), "AA": (False, 8.0)}
    priors = CuratedPriors(source)
    iks = np.array(
        [b"ABCDEFGHAAAAAA", b"ABCDEFGHBBBBBB", b"short", b"short", b"AA", b"", b"Z", b"\xff"], dtype=dtype
    )
    if dtype == "S14":
        # Identical prefix produces a deliberate false positive in the bitmap.
        assert priors.possible(iks)[:2].all()
    flags = np.array([0, 0, 2, 0, 0, 4, 1, 6], np.uint8)
    rows = np.arange(len(flags)) * 5 + 4
    for mapping in [priors, {k.encode(): v for k, v in source.items()}, CuratedPriors({})]:
        assert curated_window(mapping, iks, flags, rows) == _scalar_lookup(mapping, iks, flags, rows)


def test_prefilter_preserves_every_match_across_unaligned_windows():
    rng = np.random.default_rng(19)
    keys = rng.integers(65, 91, (16384, 14), dtype=np.uint8).view("S14").ravel()
    source = {k.decode(): (bool(i % 2), float(i % 5)) for i, k in enumerate(keys[1::11])}
    priors = CuratedPriors(source)
    rows = np.arange(1, len(keys), 2)
    flags = rng.integers(0, 16, len(rows), dtype=np.uint8)
    # Non-contiguous S14, ordinary contiguous mapped slices, and empty windows.
    for s in [slice(1, None, 2), slice(1, len(rows) + 1), slice(1, 1)]:
        iks = keys[s]
        f, r = flags[: len(iks)], rows[: len(iks)]
        assert curated_window(priors, iks, f, r) == _scalar_lookup(priors, iks, f, r)


@pytest.mark.parametrize("deleted", [[], REMOVED])
def test_sparse_key_lookups_in_compact_coordinates(deleted):
    db = _catalogue().without_rows(deleted)
    rows = np.r_[np.arange(N)[::-1], 3, 1, N + 2]
    expected = {}
    for r in rows:
        i = int(np.searchsorted(db.key_rows, r))
        if i < db.key_rows.size and int(db.key_rows[i]) == r:
            expected[int(r)] = bytes(db.key_vals[i]).decode("ascii")
    assert window_key_hints(rows, db.key_rows, db.key_vals) == expected
    assert window_key_hints(rows[:0], db.key_rows, db.key_vals) == {}
    assert window_key_hints(rows, db.key_rows, None) == {}


def test_quantized_prior_lookup_is_bit_exact():
    db = _catalogue()
    u = np.arange(256, dtype=np.uint8)
    db.a1_u8 = np.column_stack([u, u[::-1], u, np.roll(u, 37)])
    lit = np.log1p(np.minimum(db._u8_to_count[u], 10000.0))
    syn = np.log1p(np.minimum(db._u8_to_count[u[::-1]], 50.0))
    cid = np.log1p(np.minimum(db._u8_to_count[np.roll(u, 37)], 50.0))
    expected = 0.06 * lit + 0.65 * syn + 0.51 * cid
    np.testing.assert_array_equal(db.compute_a1_prior_slice(0, 256), expected)


def test_alternative_eligibility_with_element_holes_and_both_exclusions():
    db = _catalogue()
    # Window covers rows 4..9. Leave rows 4,9 in the element filter.
    db.group_formula[[2, 4], 7] = 1
    hyp = PrecursorHypothesis("iso_m2_hal", True, 300.0, "[M+H]+", -2.0, "hal", -6.0, 5)
    curated = CuratedCatalogue({}, {"raw4": (False, 7.0)}, np.empty(0), [])
    # A previously seen row inside the excluded interval must not suppress row 9.
    seen = {1, 7, 11}
    calls = []

    def exclude(row, ik):
        calls.append((row, ik))
        return row == 4

    got = retrieve_alt_hypothesis_rows(db, hyp, curated=curated, exclude_row_fn=exclude, seen_rows=seen)
    assert calls == [(4, b"raw4"), (9, b"raw9")]
    assert [x["_isomer_row"] for x in got] == [9]
    assert seen == {1, 7, 9, 11}
    got = retrieve_alt_hypothesis_rows(db, hyp, curated=curated, seen_rows=seen)
    assert [(x["_isomer_row"], x["n_curated_dbs"]) for x in got] == [(4, 7.0)]
