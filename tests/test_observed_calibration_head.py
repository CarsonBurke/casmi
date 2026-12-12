import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.inverse import observed_calibration_head as head
from scripts.discovery import observed_search_calibration_complete as issuer
from scripts.discovery import observed_search_calibration_fit as fit


def test_signed_channel_receipt_and_reversal():
    values = torch.arange(3 * 2 * 17, dtype=torch.float64).reshape(3, 2, 17).div(100)
    heads = {k: torch.ones(len(c)) for k, c in head.HEADS.items()}
    actual = head.prices(values, heads)
    assert actual.shape == (3, len(head.ARMS))
    for i, arm in enumerate(head.ARMS):
        matrix = head.matrix(values[:, int(arm == "reverse")])
        torch.testing.assert_close(matrix[:, head.columns(arm)].sum(1), actual[:, i])
    assert torch.all(actual[:, -1] > actual[:, -2])
    assert all(len(set(k)) == len(k) for k in head.HEADS.values())
    assert max(head.HEADS["closure"]) + 1 == len(head.CHANNELS)
    assert 13 not in head.columns("bounded") and 13 in head.columns("closure")


def test_legacy_header_and_shape(tmp_path: Path):
    path = tmp_path / "observed.npy"
    table = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(np.int64(5), 2, 17))
    table[:] = 0.3
    table.flush()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    observed = issuer.legacy(path, sha, (5, 2, 17), np.float32)
    np.testing.assert_array_equal(observed, table)
    with pytest.raises(ValueError):
        issuer.legacy(path, sha, (2, 5, 17), np.float32)


def test_all_columns_explicit_and_held():
    assert tuple(fit.head.HEADS) == head.ARMS[:-1]
    assert set().union(*(set(x) for x in head.HEADS.values())) == set(range(len(head.CHANNELS)))
