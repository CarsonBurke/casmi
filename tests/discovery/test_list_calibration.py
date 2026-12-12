from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import list_calibration as model
from scripts.discovery import list_calibration_data as data


def test_prior_routes_do_not_cross_families():
    f = np.arange(1, 5)
    roles = [dict(receiver=i, donor=j, teacher=[0, i, j], n=1, held=1) for i, j in enumerate((2, 1, 4, 3), 1)]
    labels = SimpleNamespace(folds=f, menu=data.MENU, family=np.arange(4))
    data.validate_roles(labels, f, roles)
    labels.family[0] = 1
    with pytest.raises(ValueError, match="family"):
        data.validate_roles(labels, f, roles)
    labels.family[0] = 0
    roles[0]["teacher"] = [0, 2]
    with pytest.raises(ValueError, match="ancestry"):
        data.validate_roles(labels, f, roles)


def test_only_positive_curated_cases_receive_the_tilt():
    packed = torch.tensor(
        [[[0, 1, 2, 3, 4, 5, j], [0, 1, 2, 3, 4, 5, 32]] for j in (3, 4, 8, 16, 32)], dtype=torch.uint8
    )
    np.testing.assert_allclose(model.decode(packed).numpy(), data.public.decode(packed.numpy()), atol=1e-7)
    w = model.weight(packed, torch.tensor([0, 0, 1, 0, 2]))
    torch.testing.assert_close(w / w.min(), torch.tensor([8.0, 1.0, 8.0, 1.0, 1.0]))
    assert w.mean().item() == pytest.approx(1.0)


def test_initial_calibration_is_scalar_and_masks_padding():
    r = model.Reader("full")
    groups = torch.tensor([[2, 1, 1, -1], [-1, -1, -1, -1]])
    prior = torch.tensor([[1.0, -0.1, -0.8, -torch.inf], [-torch.inf] * 4])
    native = torch.arange(8).reshape(2, 4).float()
    evidence = torch.randn(3, 2, 4, requires_grad=True)
    public = torch.randint(0, 64, (2, 4, 7), dtype=torch.uint8)
    env = torch.randn(2, 4, 24)
    score = r.rank(prior, native, evidence, groups, public, env, native * 0.2)
    expected = r.price(prior, native, evidence[0] + evidence[1], groups)
    torch.testing.assert_close(score, expected)
    assert torch.isneginf(score[groups < 0]).all()
    score[0, 1].backward()
    assert torch.isfinite(evidence.grad).all()
    assert torch.isfinite(r.head[-1].weight.grad).all() and r.head[-1].weight.grad.norm() > 0


def test_competitor_features_ignore_order_and_formula_offsets():
    groups = torch.tensor([[3, 1, 3, 1, 3, -1]])
    z = torch.randn(1, 6)
    channels = torch.randn(1, 6, 8)
    counts = torch.randn(1, 6, 12)
    env = torch.randn(1, 6, 24)
    ref = model.relative(groups, z, channels, counts, env)
    order = torch.tensor([2, 3, 4, 1, 5, 0])
    shifts = (groups == 3).float() * 5
    changed = model.relative(
        groups[:, order],
        (z + shifts)[:, order],
        (channels + shifts[..., None])[:, order],
        counts[:, order],
        env[:, order],
    )
    torch.testing.assert_close(changed, ref[:, order], atol=3e-6, rtol=2e-5)
    assert ref.shape[-1] == 104


def test_shared_source_repricing_keeps_formula_mass_and_writer():
    from scripts.discovery.list_calibration_grade import costs
    from scripts.discovery.list_calibration_issue import submit

    db = np.full((3, 384), -np.inf)
    db[:2, :3] = [0, 2, 3]
    external = db.copy()
    external[:2, 128] = 2
    external[0, :2] += 1
    group = np.full_like(db, -1, dtype=np.int32)
    group[:2, :3] = [0, 1, 0]
    group[:2, 128] = 0
    target = np.zeros_like(group, dtype=bool)
    target[:, 0] = True
    p = SimpleNamespace(db=db, external=external, group=group)
    z = db[:, :128].copy()
    z[:2, :3] = [4, -2, 2]
    out = submit(p, z, "a")
    merged = out["a_external"]
    np.testing.assert_array_equal(merged[:, 128:], external[:, 128:])
    assert (merged[:2, 0] > merged[:2, 2]).all()
    np.testing.assert_array_equal(merged[:2, 1], external[:2, 1])
    original = costs(external, target, group)
    hit, loss = costs(merged, target, group)
    np.testing.assert_array_equal(hit, [True, True, False])
    np.testing.assert_allclose(original[1][1], loss[1], rtol=1e-8)
    assert loss[0, 0] < original[1][0, 0]
    z[2, 0] = 0
    with pytest.raises(ValueError, match="membership"):
        submit(p, z, "a")
