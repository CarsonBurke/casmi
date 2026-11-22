import numpy as np
import torch

from casmi.training import take


def test_a_step_log_zeroed_after_reading_still_logs_its_sums_on_cpu():
    # On CPU `.cpu()` is the tensor itself and `.numpy()` shares its memory: a view read before `zero_()` reads zeros.
    totals = torch.tensor([[3.5, 2.0], [0.0, 0.0], [1.25, 4.0]], dtype=torch.float64)
    sums = take(totals)
    np.testing.assert_array_equal(sums, [[3.5, 2.0], [0.0, 0.0], [1.25, 4.0]])
    assert not totals.any(), "the window's totals are zeroed for the next one"
    totals.add_(7.0)  # the next window's steps accumulate into the same tensor
    np.testing.assert_array_equal(sums[:, 0], [3.5, 0.0, 1.25])
