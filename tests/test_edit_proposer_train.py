import json

import numpy as np
import pytest
import torch

from casmi.receipt import file_digest
from scripts.editproposer.train import TrainingPack, batch_loss, batches, zero_query_atom_features_


def _toy_pack(path, **replace):
    fields = {
        "atom_features": np.ones((3, 4, 3), np.float32),
        "bonds": np.zeros((3, 4, 4), np.uint8),
        "atom_valid": np.ones((3, 4), bool),
        "peaks": np.ones((3, 2, 4), np.float16),
        "peak_valid": np.ones((3, 2), bool),
        "delta": np.zeros((3, 2), np.float32),
        "actions": np.tile(np.array([[0, 0, 1, 2, 3], [0, 0, -1, 2, 1], [127, 127, 127, 127, 127]], np.int16),
                           (3, 1, 1)),
        "action_valid": np.tile([True, True, False], (3, 1)),
        "positive": np.tile([True, False, False], (3, 1)),
    }
    archive = path / "train.npz"
    np.savez(archive, **(fields | replace))
    (path / "pack.json").write_text(json.dumps({"outputs": {archive.name: file_digest(archive)}}))
    return archive


def test_training_pack_signature_shape_and_only_live_operations(tmp_path):
    archive = _toy_pack(tmp_path)
    loaded = TrainingPack.load(tmp_path)
    assert loaded.rows == 3
    assert loaded.model_dimensions == {"atom_features": 3, "peak_features": 4, "delta_features": 2, "operations": 1}
    with archive.open("ab") as stream:
        stream.write(b"unsigned modification")
    with pytest.raises(ValueError, match="signed"):
        TrainingPack.load(tmp_path)


def test_training_pack_rejects_missing_positives_and_active_action_to_atom_padding(tmp_path):
    _toy_pack(tmp_path, positive=np.zeros((3, 3), bool))
    with pytest.raises(ValueError, match="positive action"):
        TrainingPack.load(tmp_path)
    _toy_pack(tmp_path, atom_valid=np.tile([True, True, True, False], (3, 1)))
    with pytest.raises(ValueError, match="atom padding"):
        TrainingPack.load(tmp_path)


def test_batches_repeat_the_same_whole_epoch_plan_and_zero_weight_tail():
    order, count = batches(7, 3, 6)
    np.testing.assert_array_equal(count, [3, 3, 1, 3, 3, 1])
    for offset in (0, 3):
        epoch = [i for row, width in zip(order[offset:offset + 3], count[offset:offset + 3], strict=True)
                 for i in row[:width]]
        np.testing.assert_array_equal(sorted(epoch), np.arange(7))
    prefix, prefix_count = batches(7, 3, 5)
    np.testing.assert_array_equal(prefix, order[:5])
    np.testing.assert_array_equal(prefix_count, count[:5])


def test_structure_view_zeros_only_query_tail_of_owned_batch():
    full = torch.arange(24).reshape(3, 2, 4)
    batch = full[torch.tensor([1, 2])]
    masked = zero_query_atom_features_(batch)
    torch.testing.assert_close(masked[..., :-2], full[1:, :, :-2])
    assert torch.count_nonzero(masked[..., -2:]) == 0
    assert torch.count_nonzero(full[..., -2:]) == 12


def test_tail_padded_rows_contribute_zero_gradient_and_exact_loss():
    logits = torch.tensor([[0., 2., -torch.inf], [1., 0., -torch.inf]], requires_grad=True)
    positive = torch.tensor([[True, False, False], [True, False, False]])
    loss = batch_loss(logits, positive, torch.tensor([True, False]))
    torch.testing.assert_close(loss, -logits[0].log_softmax(0)[0])
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[1]) == 0
