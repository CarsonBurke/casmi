"""Verify proper identity through split payload chunks and virtual owner aliases."""

import numpy as np
import pytest
import torch

from scripts.discovery import fit_routes_table as virtual
from scripts.discovery import trajectory_site_transfer_store as geometry


@pytest.mark.parametrize("name,width", [("words", 16), ("span", 2)])
def test_streamed_projection(name, width):
    entries = np.array([[0, 0], [0, 2], [4, 3], [7, 1], [9, 1], [13, 6], [23, 0]], np.int32)
    spans = np.column_stack((entries, entries))
    source = np.arange(width * 23, dtype=np.uint8)
    wanted = np.concatenate([source[width * a : width * (a + n)] for a, n in entries])
    out = torch.empty(len(wanted), dtype=torch.uint8)
    sink = geometry.Slice(out, spans, name)
    pieces = 3 * width
    for start in range(0, len(source), pieces):
        sink.write(start, source[start : start + pieces])
    assert sink.written == len(wanted) and sink.consumed == len(source)
    assert np.array_equal(wanted, out.numpy())
    with pytest.raises(ValueError, match="contiguous"):
        sink.write(0, source)


def test_multiple_carrier_aliases():
    index = torch.tensor([[1, 0, 0], [0, 2, 0], [3, 0, 4], [0, 0, 0]], dtype=torch.int32)
    back = np.array([[0, 4, -1], [0, -1, 2]], np.int32)
    route = virtual.Router(np.array([0, 2], np.int32), np.array([2, 1], np.int32), back, 3, "cpu")
    draws = geometry.virtual_draws(route, index)
    assert draws.tolist() == [[1, 2, 0], [3, 0, 4]]
    for ids in (torch.tensor([1, 0], dtype=torch.int32), torch.tensor([1, 1], dtype=torch.int32)):
        rows = route(ids)
        assert torch.equal(draws[ids], rows.restore(index[rows.ids]))
