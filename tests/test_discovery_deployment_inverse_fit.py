import pytest
import torch

from casmi.inverse import isomer, pair_objective
from scripts.discovery import deployment_inverse_fit as fit
from scripts.discovery import deployment_inverse_train as train


def case():
    model = isomer.Isomer("catalogue", width=16, hidden=8, channels=(4, 4), heads=2).eval()
    x = torch.tensor([[1, 3], [5, 12], [4, 2], [7, 11], [1, 3]])
    feature = torch.ones_like(x, dtype=torch.float32)
    pos = torch.eye(8)[:5]
    group = torch.tensor([0, 0, 1, 2, 0])
    live = torch.tensor([True, True, True, True, False])
    neg = torch.eye(8).flip(0)[:4]
    family = torch.tensor([0, 0, 1, -1])
    scale = torch.tensor([0.6, 0.6, 1.4, 0.0])
    packed = torch.tensor([[0, 1], [0, 1], [2, 0], [0, 0], [0, 1]])
    valid = torch.tensor([[1, 1], [1, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.bool)
    weights = torch.tensor([0.6, 0.6, 1.4, 0.0, 0.6])
    return (model, x, feature, pos, group, live, neg), (family, scale), (packed, valid, weights)


def test_compact_likelihood_and_gradients_with_unequal_live_widths():
    inputs, reference, actual = case()
    control = pair_objective.objective(*inputs, *reference)
    proposed = train.objective(*inputs, *actual, torch.ones(5), kernel="dense")
    torch.testing.assert_close(control, proposed)
    params = tuple(inputs[0].parameters())
    old = torch.autograd.grad(control[0], params)
    new = torch.autograd.grad(proposed[0], params)
    for a, b in zip(old, new, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)


def test_balancing_is_applied_to_endpoint_cost_including_catalogue_misses():
    inputs, _, actual = case()
    w = torch.tensor([0.6, 0.6, 2.0, 4.0, 10.0])

    def price(weight):
        return train.objective(*inputs, *actual, weight, kernel="dense")

    both = price(w)
    singles = torch.stack([price(e) for e in torch.eye(5)])
    torch.testing.assert_close(w @ singles, both)
    assert singles[3, 0] > 0
    assert singles[3, 4] == 0
    assert torch.all(singles[4] == 0)


def test_shifted_or_partial_trajectory_rejected():
    code = {"key": "signature"}
    key = fit.isomer_fit.contract_digest(code)
    model = {
        "steps": 3336,
        "parameters": 99_640_320,
        "loss": [1] * 24,
        "seconds": [1] * 24,
        "weights": "0" * 64,
        "bytes": 4,
    }
    meta = dict(slots=30, stats=dict(source_tiles=4, draws=100), files=dict(weight="a" * 64))
    schedule = dict(
        bank=fit.stream.BANK,
        slots=30,
        blocks=4,
        real_owners=fit.bank.N * 24,
        without_sharing=100,
        weight="a" * 64,
        **{k: "f" * 64 for k in ("rows", "live", "negatives", "local", "prior", "bucket_sha", "scale")},
    )
    receipt = dict(
        contract=code, sources=key, schedule=schedule, models={arm: model.copy() for arm in fit.ARMS}
    )
    fit.validate(receipt, code, meta)
    receipt["models"]["balanced"]["steps"] -= 1
    with pytest.raises(ValueError, match="partial"):
        fit.validate(receipt, code, meta)
