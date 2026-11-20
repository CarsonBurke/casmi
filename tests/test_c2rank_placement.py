import json

import numpy as np
import polars as pl
import pytest
import torch

from scripts.c2rank import placement_train as fit


def test_anchor_and_swap_utility_use_absolute_slots():
    anchor, rr = fit.slot_values(np.array([1, 3, 26, 28]))
    assert (np.diff(anchor) < 0).all()
    np.testing.assert_allclose(rr, [1.0, 1.0 / 3, 0.0, 0.0])
    np.testing.assert_allclose(fit.swap_weights(rr, 2), [0.75, 0.25, 0.0, 0.0])


def test_batched_loss_targets_the_current_lists(monkeypatch):
    monkeypatch.setattr(fit, "BATCH", 2)
    lists = [np.arange(0, 2), np.arange(2, 4), np.arange(4, 7)]
    order = np.array([2, 1, 0])
    result = list(fit.batches(order, lists))
    selected, rows, offsets, groups, shape = result[0]
    assert selected.tolist() == [2, 1]
    assert rows.tolist() == [4, 5, 6, 2, 3]
    assert offsets.tolist() == [0, 3] and groups.tolist() == [0, 0, 0, 1, 1]
    assert shape == (2, 3)
    np.testing.assert_array_equal(result[1][0], [0])

    residual = torch.zeros(len(rows), requires_grad=True)
    anchor = torch.from_numpy(fit.slot_values(np.array([1, 3, 26, 2, 4]))[0])
    truth = torch.tensor([1, 3])
    weights = torch.tensor([0.5, 0.0, 0.5, 0.0, 1.0])
    fit.loss(residual, anchor, torch.from_numpy(groups), truth, weights).backward()
    assert residual.grad[truth].lt(0).all()
    assert residual.grad[[0, 2, 4]].gt(0).all()


def test_threshold_loss_prices_current_rival_at_first_more_than_deep_rival():
    anchor, value = map(torch.from_numpy, fit.slot_values(np.array([1, 4, 26, 90])))
    residual = torch.zeros(4, requires_grad=True)
    group, truth, offsets = torch.zeros(4, dtype=torch.long), torch.tensor([1]), torch.tensor([0])
    score = fit.threshold_loss(residual, anchor, group, truth, offsets, value, (1, 4))
    score.backward()
    assert residual.grad[1] < 0
    assert residual.grad[0] > residual.grad[2] > residual.grad[3] == 0


def test_full_contact_features_bind_in_pair_order_and_keep_unread_rows(tmp_path):
    keys = pl.DataFrame({"qid": [3, 3], "drawing_id": [40, 41]})
    path = tmp_path / "features.parquet"
    keys.reverse().with_columns(pl.Series(name, [None, 0.25]) for name in fit.CONTACT_COLUMNS).write_parquet(path)
    receipt = {"method": "full-stored-rank-coverage-v1", "profile_per_pool": 0,
               "features": fit.file_digest(path), "rows": 2}
    side = tmp_path / "usage.json"
    side.write_text(json.dumps(receipt))
    arms = fit.contact_evidence(keys, tmp_path, "cpu")
    ids, hidden = torch.arange(2), torch.zeros(2, 128)
    expected = torch.tensor([[0.25] * 8 + [1.0], [0.0] * 9])
    torch.testing.assert_close(arms["slot-contacts-full"][0](ids, hidden), expected)
    torch.testing.assert_close(arms["slot-contacts-control"][0](ids, hidden), torch.zeros_like(expected))
    side.write_text(json.dumps(receipt | {"profile_per_pool": 1}))
    with pytest.raises(ValueError, match="full placement roster"):
        fit.contact_evidence(keys, tmp_path, "cpu")
