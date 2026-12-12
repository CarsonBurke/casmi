import pytest
import torch

from casmi.v34.response import Response, ResponseReader, paired_loss


def test_response_is_graph_antisymmetric_and_ion_permutation_invariant():
    model = ResponseReader(5, 16)
    x = torch.randn(4, 6, 2, 5)
    q = torch.randn(4, 6, 8)
    valid = torch.arange(6)[None] < torch.tensor([6, 4, 0, 2])[:, None]
    orig = model(x, q, valid)
    swapped = model(x.flip(2), q, valid)
    for a, b in zip(orig, swapped, strict=True):
        torch.testing.assert_close(a, -b)
        assert not a[2].any()
    p = torch.tensor([2, 4, 3, 1, 0, 5])
    perm = model(x[:, p], q[:, p], valid[:, p])
    torch.testing.assert_close(orig.margin, perm.margin)
    torch.testing.assert_close(orig.contributions[:, p], perm.contributions)
    assert not model(x[:, :, :1].expand_as(x), q, valid).margin.any()
    x[~valid] = float("nan")
    q[~valid] = float("nan")
    torch.testing.assert_close(orig.margin, model(x, q, valid).margin)
    torch.testing.assert_close(orig.margin[1:2], model(x[1:2], q[1:2], valid[1:2]).margin)


def test_ratio_regression_is_signed_by_query_and_excludes_unmeasured():
    valid = torch.ones(2, 2, dtype=torch.bool)
    response = Response(
        torch.zeros(2), torch.zeros(2, 2), torch.zeros(2, 2, requires_grad=True), torch.zeros(2, 2)
    )
    ratio = torch.tensor([[0.9, 0.0], [-0.9, 0.0]])
    shared = torch.tensor([[True, False], [True, False]])
    labels = (valid, torch.tensor([[2, 0], [2, 1]]), ratio, shared, torch.ones(1))
    err = paired_loss(response, *labels)
    assert err > paired_loss(response, *labels, intensity=False)
    err.sum().backward()
    g = response.intensity.grad
    assert g[0, 0] == g[1, 0] < 0
    assert not g[:, 1].any()
    with pytest.raises(ValueError):
        paired_loss(response, *labels[:-1], torch.ones(2))


def test_entire_network_learns_from_matched_queries_including_empty_scans():
    model = ResponseReader(3, 16)
    valid = torch.tensor([[True, True], [True, False], [True, True], [False, False]])
    x = torch.randn(4, 2, 2, 3)
    q = torch.randn(4, 2, 8)
    score = model(x, q, valid)
    loss = paired_loss(
        score, valid, torch.tensor([[2, 0], [2, 0], [1, 1], [2, 2]]), torch.randn(4, 2), valid, torch.ones(2)
    ).mean()
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    assert all(t.grad.abs().sum() > 0 for t in model.parameters())


def test_training_moments_and_peak_groups_are_role_separated():
    import numpy as np

    from scripts.v34.fit_response import active_rows, fit_scale, positions

    off = np.array([0, 2, 2, 3, 4])
    eligible = active_rows(off, np.array([True, False]))
    np.testing.assert_equal(eligible, [True, True, False, False])
    valid = torch.tensor(eligible)
    channels = torch.randn(4, 2, 9)
    moments = fit_scale(channels, valid)
    channels[~valid] = float("nan")
    torch.testing.assert_close(moments, fit_scale(channels.flip(1), valid))
    ix, mask = positions(torch.tensor(off), torch.tensor([3, 1, 2, 0]))
    assert ix[mask].tolist() == [3, 2, 0, 1]
    assert not mask[1].any()
