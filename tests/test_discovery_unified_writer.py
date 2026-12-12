import numpy as np
import pytest
import torch

from scripts.discovery import unified_menus, unified_writer


def test_exact_shared_score_with_partial_tile_and_empty_owner():
    raw = np.array([[1], [3], [9], [5], [128], [64], [32]], np.uint8)
    queries = np.arange(32, dtype=np.float32).reshape(4, 8)
    menu = dict(
        ptr=np.array([0, 3, 3, 6, 8]),
        slots=np.array([0, 1, 4, 1, 2, 3, 5, 6]),
        off=np.array([0, 5, 7]),
        group=np.array([0, 0, 0, 1]),
        old=np.full(7, -1),
    )
    unified_menus.validate(menu, 4)

    class Dummy:
        def candidate(self, bits):
            return bits

    expect = queries @ np.unpackbits(raw, axis=1).T
    owners = np.repeat(np.arange(4), np.diff(menu["ptr"]))
    for tile in (2, 3, 12):
        result = unified_writer.costs(
            Dummy(), torch.from_numpy(queries), torch.from_numpy(raw), menu["ptr"], menu["slots"], tile=tile
        )
        np.testing.assert_array_equal(result.numpy(), expect[owners, menu["slots"]])
    menu["slots"][3] = 5
    with pytest.raises(ValueError, match="foreign"):
        unified_menus.validate(menu, 4)
    menu["slots"][3] = 2
    with pytest.raises(ValueError, match="duplicate"):
        unified_menus.validate(menu, 4)
