from __future__ import annotations

import torch

from casmi.aligned.writer import Writer, WriterConfig
from casmi.denovo.tokens import Vocab
from scripts.aligned.export_kaggle_bf16 import export_bf16_checkpoint


def test_export_bf16_checkpoint_strips_and_loads_dropin(tmp_path):
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "O", "N"))
    cfg = WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        adducts=4,
        sources=2,
        d=32,
        heads=4,
        enc_layers=1,
        dec_layers=1,
        ffn_mult=2,
        max_len=16,
        lossless=True,
        context=2,
        context_v2=True,
        formula_head=True,
    )
    model = Writer(cfg, vocab).eval()
    src = tmp_path / "best.pt"
    dst = tmp_path / "best_bf16.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.__dict__,
            "vocab": list(vocab.tokens),
            "step": 24000,
            "holdout": "abc123",
            "optimizer": {"state": {0: torch.zeros(1024)}},
        },
        src,
    )

    info = export_bf16_checkpoint(src, dst)
    assert info["exported_bytes"] < info["source_bytes"]
    assert info["max_weight_abs_err"] < 0.05
    assert info["bf16_params"] > 0

    ck = torch.load(dst, map_location="cpu", weights_only=False)
    assert "optimizer" not in ck
    assert ck["export_dtype"] == "bfloat16"
    assert ck["step"] == 24000
    assert ck["holdout"] == "abc123"
    for k, v in ck["model"].items():
        orig = model.state_dict()[k]
        if orig.dtype == torch.float32:
            assert v.dtype == torch.bfloat16
        else:
            # Exact-mass float64 physics buffers (e.g. adduct_line) and integer buffers stay bit-exact!
            assert v.dtype == orig.dtype
            assert torch.equal(v, orig)

    reloaded = Writer(cfg, vocab).eval()
    reloaded.load_state_dict(ck["model"], strict=True)
    for k, orig in model.state_dict().items():
        if orig.dtype == torch.float32:
            assert torch.allclose(reloaded.state_dict()[k], orig.to(torch.bfloat16).float(), atol=0.0, rtol=0.0)
        else:
            assert torch.equal(reloaded.state_dict()[k], orig)
