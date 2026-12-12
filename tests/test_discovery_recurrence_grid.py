import numpy as np
import torch

from scripts.discovery import recurrence_grid as grid


def test_fractional_probe_and_control():
    mz = np.full(3 * 21, 50.0)
    phase = np.tile(np.arange(3), 21)
    ticks = np.repeat(np.arange(-10, 11), 3)
    code = np.rint((ticks + grid.STEP[phase]) * 254 / mz).astype(np.int32)
    decoded = grid.probe(mz, grid.LEVEL[127 + code])
    np.testing.assert_array_equal(decoded, phase)
    snap, error = grid.snap(mz, code, grid.STEP[phase])
    assert not error.any()
    np.testing.assert_array_equal(snap, np.rint(ticks * 254 / mz))


def test_activation_bound():
    head = grid.trial.model.Observation("centered")
    with torch.no_grad():
        head.attributes.weight.fill_(0.25)
        head.intensity[1].weight.fill_(0.25)
        head.scale.fill_(1.0)
    np.testing.assert_allclose(grid.sensitivity(head), [2.2, 2.2])
