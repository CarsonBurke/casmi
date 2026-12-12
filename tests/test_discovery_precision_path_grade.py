"""Label-free control, censoring and leave-one-out drift fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import precision_path_grade as audit


def test_signed_bfloat_shift_with_padding_and_unsupported_peaks():
    names = ("scan_peaks", "corrected_support", "predicted_shift", "reliability")
    x = np.array(
        [[[3, 1, 3, 0.5], [3, 2, -4, 0.25], [3, 0, 0, 0]], [[1, 0, 0, 0], [0] * 4, [0] * 4]], np.float32
    )
    bits = (x.view(np.uint32) >> 16).astype(np.uint16)
    error, reliability, valid = audit.drift(bits, names)
    assert error.tolist() == [np.sqrt(12.5), 0]
    assert reliability.tolist() == [0.375, 0]
    assert valid.sum() == 4
    bits[0, 0, 1] = 0
    with pytest.raises(ValueError, match="support"):
        audit.drift(bits, names)


def test_empty_csr_positions_and_double_censoring():
    hits = np.zeros((5, 8), np.uint8)
    hits[:, 4:].view("<i2")[:] = [
        [32767, 0],
        [-32768, 32767],
        [0, -32768],
        [3, 32767],
        [32766, -32767],
    ]
    slots, counts = audit.clipped(np.array([0, 0, 1, 2, 4, 4, 5]), hits)
    assert slots.tolist() == [False, True, False, True, False, False]
    assert counts == [1, 1, 2, 1]


def test_control_finds_changed_first_and_rejects_new_support():
    def issued(score):
        return SimpleNamespace(
            menu="signed",
            arms=("a", "a_joint"),
            logits=np.broadcast_to(np.array(score, np.float32), (2, 1, 3)),
            miss=np.zeros((2, 1)),
        )

    a = issued([1, 0, -np.inf])
    b = issued([1, 2, -np.inf])
    result = audit.controls.compare(a, b, ("a",), None)
    assert result["a"]["first_changes"] == 1
    assert result["a_joint"]["top25_sets"] == 0
    with pytest.raises(ValueError, match="ranking"):
        audit.controls.compare(a, issued([1, 0, 2]), ("a",), None)
