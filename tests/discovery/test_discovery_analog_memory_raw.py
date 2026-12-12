from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import analog_memory_exact
from scripts.discovery import analog_memory_raw as raw
from scripts.discovery.analog_memory_inputs import Raw


def test_mask_does_not_stop_at_first_mirror():
    order = np.array([[10, 11, 12, -1], [30, 31, 32, 33]], np.int32)
    scores = np.where(order < 0, 0, order * 0.01).astype(np.float32)
    mask = np.array([[1, 0, 0, 0], [0, 3, 8, 1]], np.uint8)
    kept, values = raw.screened(order, scores, mask)
    assert kept.tolist() == [[11, 12, -1, -1], [30, -1, -1, -1]]
    assert np.allclose(values, [[0.11, 0.12, 0, 0], [0.30, 0, 0, 0]])


def test_unsupported_acquisition_can_veto_clean_siblings_by_any_adduct():
    first = np.arange(50, 80, 2, dtype=np.float64)
    second = first + 36
    sample = (np.array([0, 15, 30]), np.r_[first, second], np.ones(30))
    precursor = np.array([450.0, 400.0])
    bank = Raw(
        np.array([0, 2, 3]),
        np.array([500.0, 520.0, 560.0]),
        np.zeros(3, bool),
        np.arange(3),
        np.arange(0, 46, 15),
        np.r_[first + 20.0, second, first + 100.0],
        np.ones(45, np.float32),
    )
    query = raw.acquisitions._prepare(np.arange(2), sample, precursor)
    reference = analog_memory_exact.prepare(bank, np.ones(3, bool))
    tags = raw._veto(
        np.array([[0, 1]], np.int32),
        np.array([0]),
        np.array([0, 2]),
        precursor,
        sample,
        sample,
        raw.retrieval._tuple(bank),
        query,
        query,
        reference,
    )
    assert tags[0, 0] & 4 and tags[0, 1] == 0


def test_older_or_unknown_role_not_permitted():
    with pytest.raises(ValueError, match="unsupported raw evidence"):
        raw.binding("reserve")


def test_disallowed_drawings_fail_before_descriptor_read():
    with pytest.raises(ValueError, match="drawing outside bank"):
        raw.gather(SimpleNamespace(sid=np.array([4, 5, 6])), np.array([[2]]))
