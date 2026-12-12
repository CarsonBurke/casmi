import pytest
import torch

from casmi.core import receipt
from casmi.models.isoformer import backbone
from casmi.models.isoformer.checkpoints import load_checkpoint, row_context_metadata
from casmi.models.isoformer.eval import load_isoformer
from casmi.models.isoformer.train import TrainConfig, run_train
from casmi.models.isoformer.train_s3 import Stage3TrainConfig, _build_stage3_model, run_train_s3


def test_archived_alias_is_rejected_by_scoring_warm_start_and_resume(tmp_path):
    renamed = tmp_path / "apparently-clean.pt"
    torch.save({"model_config": {"row_context": True}, "model": {}}, renamed)
    device = torch.device("cpu")
    for read in (
        lambda: load_isoformer(renamed, device),
        lambda: _build_stage3_model(Stage3TrainConfig(init_stage2=str(renamed)), device),
        lambda: run_train(TrainConfig(row_context=True, resume=str(renamed))),
        lambda: run_train_s3(Stage3TrainConfig(resume=str(renamed))),
    ):
        with pytest.raises(ValueError, match="predates the padding fix"):
            read()


def test_frozen_only_entrypoints_reject_trained_overlays(tmp_path):
    path = tmp_path / "overlay.pt"
    torch.save({"model_config": {}, "backbone_state": {"weight": torch.zeros(1)}}, path)
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="frozen Omni backbone"):
        load_isoformer(path, device, frozen_only=True)
    with pytest.raises(ValueError, match="frozen Omni backbone"):
        _build_stage3_model(Stage3TrainConfig(init_stage2=str(path)), device)


def test_unversioned_state_with_row_context_parameters_is_rejected(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": {"row_context.out.weight": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="predates the padding fix"):
        load_checkpoint(path)


def test_corrected_checkpoint_and_stage1_remain_readable(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    version = row_context_metadata(True)
    assert version == {"row_context_format": 1}
    torch.save({"model_config": {"row_context": True}, "model": {}, **version}, path)
    assert load_checkpoint(path)["row_context_format"] == 1
    monkeypatch.delattr(backbone, "ROW_CONTEXT_FORMAT")
    with pytest.raises(RuntimeError, match="padding-safe backbone"):
        load_checkpoint(path)
    assert row_context_metadata(False) == {}
    torch.save({"model": {}}, path)
    assert load_checkpoint(path)["model"] == {}


def test_stage3_checks_sidecar_fit_exclusions_before_training(tmp_path):
    sidecar = tmp_path / "sidecar"
    sidecar.mkdir()
    receipt.write(sidecar / "manifest.json", {"inputs": {"blocked-fit-bags.parquet": {"sha256": "expected"}}})
    with pytest.raises(ValueError, match="must match.*signed blocked bags"):
        run_train_s3(Stage3TrainConfig(library_sidecar=str(sidecar), use_cand_ev=False))
