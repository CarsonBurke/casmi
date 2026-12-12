"""Synthetic formula tables, representative prefixes and package bytes only."""

import hashlib
import itertools
import json

import numpy as np
import pytest

from scripts.discovery import isomer_support as public
from scripts.discovery import isomer_support_issue as issue


@pytest.fixture
def arrays():
    formula = np.zeros((4, 16), np.int16)
    formula[:, 0] = [1, 2, 3, 4]
    owners = np.arange(5, dtype=np.uint32) + 11
    group = np.array([3, 1, 0, 2, 3], np.int32)
    # Composition order differs from native DB addresses. Cases include an
    # empty group and two adjacent eligible-rank holes at the beginning.
    native = np.array([0, 1, 5, 55])
    starts = np.array([0, 70, 60, 2])
    excluded = np.array([0, 3, 6, 7])
    selected = issue.sample(formula, starts, native, excluded)
    return dict(owners=owners, group=group, formula=formula, **selected)


def test_empty_small_and_subsampled_groups(arrays):
    public._validate(**arrays)
    assert arrays["population"].tolist() == [0, 0, 4, 53]
    assert arrays["off"].tolist() == [0, 0, 0, 4, 36]
    assert arrays["address"][:4].tolist() == [60, 61, 63, 64]
    assert arrays["address"][4:].min() >= 4
    assert arrays["log_weight"][:3].tolist() == [0.0] * 3
    assert np.exp(arrays["log_weight"][-1]) * 32 == pytest.approx(53)


def test_exhaustive_rank_mapping_over_adjacent_and_boundary_holes():
    formula = np.ones(16, np.int16)
    for n in range(8):
        for subset in itertools.product([False, True], repeat=n):
            mask = np.asarray(subset, dtype=bool)
            indices = issue._draw(formula, n, np.flatnonzero(mask))
            assert np.array_equal(indices, np.flatnonzero(~mask))


def test_uniform_subsample_matches_direct_draw_from_explicit_free_list():
    vector = np.arange(16, dtype=np.int16)
    excluded = np.array([0, 1, 3, 5, 22, 23, 24, 26, 99])
    available = np.delete(np.arange(100), excluded)
    digest = hashlib.sha256(issue.PROTOCOL + vector.astype("<i2").tobytes()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
    explicit = np.sort(rng.choice(available, size=32, replace=False))
    assert np.array_equal(issue._draw(vector, 100, excluded), explicit)
    assert np.array_equal(issue._draw(vector, 100, excluded), explicit)


@pytest.mark.parametrize("holes", [[-1], [100], [3, 3], [9, 8]])
def test_exclusion_positions_must_be_ordered_and_in_bounds(holes):
    with pytest.raises(ValueError):
        issue._draw(np.ones(16, np.int16), 100, np.array(holes))


def test_exact_keys_disambiguate_shared_skeleton_and_preserve_true_miss():
    cat = issue.catalogue
    layout = dict(group=np.array([0, 0, 0]), off=np.array([0, 4]), rep_start=np.array([0]))
    truth = np.array([2, 3, 4])
    skeleton = np.array([1, 2, 2, 3])
    labels = np.asarray([b"a", b"b", b"c"])
    possible = cat._possible(layout, truth, skeleton)
    assert possible.tolist() == [1, 2, 3]
    ix, maybe = cat._lookup(layout, possible, [b"other", b"a", b"b"], truth, skeleton, labels)
    assert ix.tolist() == [2, 3, -1]
    assert not maybe.any()
    with pytest.raises(ValueError, match="two metric-key representatives"):
        cat._lookup(layout, possible, [b"a", b"a", b"b"], truth, skeleton, labels)


@pytest.mark.parametrize(
    "column,index,value",
    [
        ("group", 1, 7),
        ("owners", 0, 99),
        ("population", 2, 5),
        ("population", 3, -1),
        ("native", 3, 62),
        ("off", 2, 1),
        ("address", 1, 60),
        ("address", 1, 9),
        ("log_weight", 3, 0),
    ],
)
def test_support_alignment_and_probability_are_binding(arrays, column, index, value):
    arrays[column][index] = value
    with pytest.raises(ValueError):
        public._validate(**arrays)


def _build(root, arrays):
    np.savez(root / "layout.npz", **arrays)
    bits = np.full((len(arrays["address"]), public.WIDTH), 77, np.uint8)
    (root / "bits.u8").write_bytes(bits.tobytes())
    doc = dict(
        schema="casmi.train.isomer-support.v1",
        teacher=[0],
        packed_width=public.WIDTH,
        alternatives=public.K,
        allow_evaluation=False,
        allow_promotion=False,
        layout=issue.catalogue.sha(root / "layout.npz"),
        bits=public._sha(bits),
        sample=public._sha(arrays["address"]),
        binding=dict(
            owners=public._sha(arrays["owners"]), groups=public._sha(arrays["group"].astype(np.int64))
        ),
    )
    (root / "receipt.json").write_text(json.dumps(doc))
    return issue.catalogue.sha(root / "receipt.json")


def test_consumer_preserves_physical_alignment_and_read_only_mapping(tmp_path, arrays):
    pin = _build(tmp_path, arrays)
    support = public._open(tmp_path, pin)
    assert support.sha256 == pin and isinstance(support.bits, np.memmap)
    assert support.bits.shape == (36, 1152)
    assert len(support.bits[support.off[1] : support.off[2]]) == 0
    with pytest.raises(ValueError):
        support.bits[0, 3] = 9
    with pytest.raises(ValueError):
        support.group.flags.writeable = True


@pytest.mark.parametrize("name", ["bits.u8", "layout.npz", "receipt.json", "extra"])
def test_changed_files_are_rejected(tmp_path, arrays, name):
    pin = _build(tmp_path, arrays)
    with (tmp_path / name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        public._open(tmp_path, pin)


def test_substituted_equal_length_bit_payload_rejected(tmp_path, arrays):
    pin = _build(tmp_path, arrays)
    with (tmp_path / "bits.u8").open("r+b") as f:
        f.write(b"X")
    with pytest.raises(ValueError, match="catalogue bits"):
        public._open(tmp_path, pin)
