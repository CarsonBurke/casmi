"""Check ownership, objective and cold checkpoint controls on small CPU fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts.discovery import deployment_repeat as train


def inventory():
    f = np.zeros((6, 16), np.uint16)
    f[:, 0] = 8
    f[:, 2] = [0, 1, 1, 0, 1, 0]
    f[:, 3] = [4, 4, 1, 1, 1, 6]
    return f


def test_selected_weight_is_normalized_and_never_changes_examples():
    f = inventory()
    mask = train.populations(f)["oxygen_rich"]
    np.testing.assert_array_equal(mask, [True, False, False, False, False, True])
    w = train.balance(f)
    assert w.dtype == np.float32 and w.sum() == pytest.approx(len(f))
    assert w[mask].min() == pytest.approx(np.sqrt(2) * w[~mask].max())
    with pytest.raises(ValueError, match="missing exposure"):
        train.balance(f[~mask])


@pytest.mark.parametrize("arm", train.ARMS)
def test_objective_and_gradient_exclude_padding_misses_and_masked_rows(arm):
    prior = torch.tensor(
        [[0.1, 1.0, -torch.inf], [-0.5, 0.3, -torch.inf], [1.0, 10.0, 0.0], [-1.0, 9.0, 2.0]]
    )
    delta = torch.tensor(
        [[0.1, -0.2, 18.0], [0.5, 0.6, 10.0], [1.0, 2.0, 1.0], [1.0, -2.0, 2.0]], requires_grad=True
    )
    target = torch.tensor([0, 1, 0, 3])
    active = torch.tensor([True, True, False, True])
    weights = torch.tensor([1.2, 0.8, 0.5, 1.5])
    sums = train.objective(arm, prior, delta, target, active, weights)
    direct = F.cross_entropy((prior + delta)[:2, :2], target[:2], reduction="none")
    if arm == "balanced":
        direct = direct * weights[:2]
    if arm == "dual":
        direct = (direct + F.cross_entropy(delta[:2, :2], target[:2], reduction="none")) / 2
    torch.testing.assert_close(
        sums, torch.stack([direct.sum(), delta.new_tensor(1.0), delta.new_tensor(2.0)])
    )
    (grad,) = torch.autograd.grad(sums[0], delta)
    (want,) = torch.autograd.grad(direct.sum(), delta)
    torch.testing.assert_close(grad, want)
    assert torch.count_nonzero(grad[:, 2]) == 0 and torch.count_nonzero(grad[2:]) == 0


def test_exposure_accounts_for_missing_answers_and_uninformative_offers():
    ix = np.array([[1, 2], [3, 0], [0, 0], [8, 9], [3, 2], [4, 7]])
    scores = np.zeros((6, 2))
    scores[0, 1] = 1
    source = SimpleNamespace(
        bridge=SimpleNamespace(index=ix), offsets=SimpleNamespace(joint=scores, transfer=scores)
    )
    report = train.selection(source, inventory(), np.array([0, 3, 4]), np.array([0, 0, 1]))
    assert report["oxygen_rich"]["raw"] == 2
    assert report["oxygen_rich"]["selected"] == 1
    assert report["oxygen_rich"]["selected_midrank_rr"]["joint"] == 0.5
    assert report["nitrogen_free"]["multiple_miss"] == 1
    assert report["all"]["no_offer"] == report["all"]["one_offer"] == 1


def test_reuse_one_device_table_without_fitting_a_forbidden_row(monkeypatch):
    table = train.mix.Table.__new__(train.mix.Table)
    table.n_fit, table.size = 302, 610
    table.ordinals = np.r_[np.arange(302), np.arange(308)]
    table.targets = torch.zeros(table.size, dtype=torch.int64)
    table.store = SimpleNamespace(width=128)
    table._costs = np.ones((table.size, 4), np.int64)
    table.proof = {"all": [302, 308]}
    monkeypatch.setattr(train.rel_reader_data, "upload", torch.from_numpy)
    supplement, device, _, proof = train.schedule(table, "supplement", False)
    assert proof["counts"] == [0, 308]
    assert min(device[0].flatten()) == 302 and torch.all(supplement[:302] == 128)
    mixed, device, _, proof = train.schedule(table, "mixed", False)
    assert proof["counts"] == [302, 308]
    assert torch.count_nonzero(mixed) == 0
    assert min(device[0].flatten()) == 0 and torch.all(supplement[:302] == 128)


def test_profile_cannot_be_overwritten_or_advertised_as_fit(tmp_path):
    path = tmp_path / "profile"
    with pytest.raises(ValueError, match="geometry receipt"):
        train.binding("a" * 64)
    doc = {"profile": True, "binding": train.binding(train.PATH)}
    train.save(path, {}, doc)
    assert train.read(path, train.data.digest(path / "receipt.json")) == doc
    assert not (path / "weights.pt").exists()
    assert doc["binding"]["allow_evaluation"] is False
    assert doc["binding"]["deployment_only"] is True
    assert "teacher" not in doc["binding"]
    with pytest.raises(ValueError, match="occupied"):
        train.save(path, {}, doc)
    with pytest.raises(ValueError, match="changed menu bytes"):
        train.read(path, "b" * 64)
