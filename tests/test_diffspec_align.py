import math

import numpy as np
import pytest
import torch

from casmi import receipt
from casmi.analog_ctx.differential import DifferentialAligner, contrast
from scripts.diffspec_align.fit import Pack


def test_gated_head_is_neutral_without_spectral_interactions():
    model = DifferentialAligner(6, 8)
    blank = torch.zeros(2, 3, 4, 6)
    assert torch.equal(model(blank), torch.zeros(2, 3))

    x = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6) / 24
    padded = torch.cat((x, torch.zeros(1, 3, 6)), dim=-2)
    torch.testing.assert_close(model(x), model(padded))
    torch.testing.assert_close(model(x), model(x[:, [1, 3, 2, 0]]))


def test_dually_centered_swap_terms_cancel_candidate_and_spectrum_marginals():
    right = torch.tensor([[3., 1., 5.], [2., 1., 2.]])
    wrong = torch.tensor([[1., 2., 5.], [3., 4., 2.]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    candidate_prior = torch.tensor([[7., -2., 9.], [8., 2., -4.]])
    query_prior = torch.tensor([[4.], [-3.]])

    loss, metrics = contrast(right, wrong, valid)
    shifted_loss, shifted = contrast(right + candidate_prior + query_prior, wrong + candidate_prior, valid)
    torch.testing.assert_close(loss, shifted_loss)
    # The right-only diagnostic can change under an additive candidate score.
    torch.testing.assert_close(metrics[[2, 3, 5]], shifted[[2, 3, 5]])
    assert not torch.equal(metrics[1], shifted[1])


def test_swap_positive_and_exact_invalid_mask():
    right = torch.tensor([[2., -1., 9999.]], requires_grad=True)
    wrong = torch.tensor([[-1., 1., -9999.]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    loss, metrics = contrast(right, wrong, valid)
    counterfactual, _ = contrast(wrong, right, valid)
    assert loss < counterfactual
    assert metrics[-1] == 1.
    assert math.isclose(metrics[5].item(), 2.5)
    loss.backward()
    assert torch.isfinite(right.grad).all() and torch.isfinite(wrong.grad).all()
    assert right.grad[0, 2] == wrong.grad[0, 2] == 0.


def test_pack_rejects_a_same_size_modified_interaction_tape(tmp_path):
    x = np.zeros((2, 3, 4, 6), dtype=np.float16)
    valid = np.ones((2, 3), dtype=bool)
    outputs = {}
    for name, array in (("x.npy", x), ("swap.npy", x.copy()), ("valid.npy", valid)):
        path = tmp_path / name
        np.save(path, array, allow_pickle=False)
        outputs[name] = receipt.file_digest(path)
    receipt.write(tmp_path / "pack.json", {"outputs": outputs, "feature_names": ["f" + str(i) for i in range(6)]})
    pack = Pack(tmp_path, fit=True)
    assert pack.arrays["x"].shape == x.shape
    x[0, 0, 0, 0] = 1.
    np.save(tmp_path / "x.npy", x, allow_pickle=False)
    with pytest.raises(ValueError, match="outside the signed"):
        Pack(tmp_path, fit=True)
