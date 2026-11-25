"""Existing physical layouts and checkpoint imports support the width-only precursor."""

from dataclasses import asdict

import pytest
import torch

from casmi import receipt
from casmi.omni.evaluate import kinetics_config
from casmi.omni.model import OmniModel
from scripts.omni_np.evaluate import score_path
from scripts.omni_np.v4_likelihood import precursor_model


def test_wide_precursor_preserves_head_and_physical_dimensions(tmp_path):
    adducts = ("[M+H]+", "[M-H]-")
    native, wide = (precursor_model(adducts, capacity) for capacity in ("native", "wide"))
    assert native.d_row == wide.d_row
    assert native.model.d_model // native.model.n_heads == wide.model.d_model // wide.model.n_heads == 32
    assert native.model.d_model // native.model.attn_pool_heads == wide.model.d_model // wide.model.attn_pool_heads == 64
    assert asdict(native.model) | dict(d_model=512, n_heads=16, attn_pool_heads=8) == asdict(wide.model)
    with torch.device("meta"):
        net = OmniModel(wide)
    assert sum(p.numel() for p in net.parameters()) > 25_000_000
    assert not net.cfg.query and net.cfg.neutral_domain
    saved = tmp_path / "wide.pt"
    torch.save({"config": {"neutral_domain": True}, "model_config": asdict(wide.model)}, saved)
    opening = kinetics_config(saved)
    assert opening.neutral_domain
    assert opening.model(native.model) == wide.model


def test_precursor_score_binding_requires_checkpoint_and_precision(tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    checkpoint = tmp_path / "wide.pt"
    meta = scores / "wide.json"
    receipt.write(meta, {"network": {"read_as": "omni-control", "path": str(checkpoint)}, "precision": "float16"})
    assert score_path(tmp_path, "wide", checkpoint) == (scores / "wide_channels.parquet", meta)
    with pytest.raises(ValueError, match="named checkpoint"):
        score_path(tmp_path, "wide", tmp_path / "other.pt")
