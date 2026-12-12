import pytest
import torch

from casmi.inverse import tower
from scripts.discovery import challenge_fit as fit


def test_joint_learns_all_three_contrasts_in_one_gradient():
    model = tower.Tower(width=11, spectral=24, hidden=8, channels=(4, 4, 4, 4)).eval()
    index = torch.tensor([[1, 2], [2, 6], [1, 3], [3, 1]])
    weight = torch.tensor([[0.5, 0.7], [0.7, 0.25], [0.1, 0.9], [0.2, 0.7]])
    views = ((index, weight * torch.tensor([1, 0])), (index, weight * torch.tensor([0, 1])))
    args = (
        index,
        weight,
        torch.eye(16)[:4],
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([True, True, True, False]),
        torch.eye(16)[6:10],
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([4.1, 0.2, 4.1, 0.2]),
    )
    objectives = {
        a: fit.loss(a, model, args, views if a in ("acquisition", "joint") else None) for a in fit.ARMS
    }
    expected = (
        objectives["risk"] + objectives["exchange"] + objectives["acquisition"] - 2 * objectives["tower"]
    )
    torch.testing.assert_close(objectives["joint"], expected, atol=1e-4, rtol=2e-5)
    ref = torch.autograd.grad(expected[0], tuple(model.parameters()))
    actual = torch.autograd.grad(objectives["joint"][0], tuple(model.parameters()))
    for a, b in zip(ref, actual, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)
    with pytest.raises(ValueError):
        fit.loss("joint", model, args, None)
    with pytest.raises(ValueError):
        fit.loss("tower", model, args, views)


def test_training_and_grade_model_registry_reject_unregistered_recipes():
    with torch.device("meta"):
        for arm in fit.ARMS:
            net = fit.make(arm)
            assert net.mass.shape[1] == (1024 if arm in ("joint", "tower") else 256)
            assert net.log_odds.out_features == 9216 and net.query.out_features == 256
        with pytest.raises(ValueError):
            fit.make("other")
