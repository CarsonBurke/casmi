import pytest
import torch

from casmi import receipt
from scripts.specworld.pack_union_ranker import FORMAT
from scripts.specworld.train_union_ranker import _warm_parent


def test_warmstart_reuses_only_the_same_prior_folds_and_selection(tmp_path):
    checkpoint = tmp_path / "best.pt"
    transforms = {"raw_features": ["x"], "rank_features": [], "membership_ranks": []}
    model = {"weight": torch.tensor([1.])}
    stock = {"recipe": "matched-formula", "feature_names": ["x"], "selection_binding": {"sha256": "reserve"}}
    torch.save({**stock, "format": FORMAT, "transforms": transforms, "fit_fold_bindings": {"0": "fold0"},
                "held_fold": None, "pack": "p", "model": model}, checkpoint)
    digest = receipt.file_digest(checkpoint)
    receipt.write(tmp_path / "plateau.json", {"pack": "p", "checkpoint": digest})
    manifest = {**stock, **transforms, "fit_fold_bindings": {"0": "fold0", "1": "fold1"}}
    weights, parent = _warm_parent(checkpoint, manifest)
    torch.testing.assert_close(weights["weight"], model["weight"])
    assert parent == digest
    with pytest.raises(ValueError, match="identical prior fold evidence"):
        _warm_parent(checkpoint, {**manifest, "fit_fold_bindings": {"0": "replaced", "1": "fold1"}})
    with pytest.raises(ValueError, match="identical prior fold evidence"):
        _warm_parent(checkpoint, {**manifest, "fit_fold_bindings": {"0": "fold0"}})
