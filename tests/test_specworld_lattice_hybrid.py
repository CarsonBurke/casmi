import math

import torch

from casmi.specworld.lattice_hybrid import uncovered_log_ratio


def test_unmatched_tic_pays_absence_probability():
    score = uncovered_log_ratio(
        torch.tensor([-torch.inf]), torch.tensor([.2]), torch.tensor([0]),
        torch.tensor([.3]), torch.tensor([0.]), torch.tensor([20.]),
    )
    torch.testing.assert_close(score, torch.tensor([.3 * math.log(.5)]))


def test_masked_tic_passes_through_and_frozen_score_keeps_unit_weight():
    existing = torch.tensor([-2.], requires_grad=True)
    out = uncovered_log_ratio(
        torch.tensor([10.]), torch.tensor([0.]), torch.tensor([0]),
        torch.tensor([0.]), torch.tensor([0.]), torch.tensor([20.]),
    )
    combined = existing + out
    torch.testing.assert_close(combined, existing)
    combined.sum().backward()
    torch.testing.assert_close(existing.grad, torch.ones_like(existing))


def test_normalized_ratio_on_observed_mass():
    signal = torch.tensor([math.log(.1)], requires_grad=True)
    observed = uncovered_log_ratio(signal, torch.tensor([.25]), torch.tensor([0]),
                                   torch.tensor([.5]), torch.tensor([0.]), torch.tensor([20.]))
    expected = .25 * (math.log(.5) + math.log(1.5))
    torch.testing.assert_close(observed, torch.tensor([expected]))
    observed.sum().backward()
    assert signal.grad.item() > 0


def test_native_coverage_is_instance_local_and_preserves_unmatched_tic():
    import numpy as np

    from scripts.specworld.lattice_hybrid_native import residual_observations

    values = {
        "i_spec": np.array([0, 0, 1]),
        "s_peaks": np.array([2, 1]),
        "p_w": np.array([.2, .8, 1.], dtype=np.float32),
        "obs_inst": np.array([0, 1, 2]),
        "obs_peak": np.array([0, 0, 2]),
    }
    frozen = np.array([-3., -2., -1.], dtype=np.float32)
    main, residual, tic = residual_observations(values, frozen, np.array([True, False, False, True, False]))
    np.testing.assert_array_equal(main, frozen)
    np.testing.assert_array_equal(residual, [False, True, True])
    np.testing.assert_allclose(tic, [.8, .2, 1.])
