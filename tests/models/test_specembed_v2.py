"""Unit tests for SpecEmbed-ANN v2 (Mass-Invariant Dual-Channel Spectral-Analog Encoder)."""

from __future__ import annotations

from pathlib import Path

import torch

from casmi.analogs_embed import (
    SpecEmbedEncoderV2,
    SpecEmbedV2Config,
    load_specembed_checkpoint,
)


def _sample_inputs(batch: int = 4, peaks: int = 16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    p_mz = torch.rand((batch, peaks), generator=g) * 400.0 + 50.0
    p_nl = torch.rand((batch, peaks), generator=g) * 300.0 + 10.0
    p_int = torch.rand((batch, peaks), generator=g) + 0.05
    p_int = p_int / p_int.sum(dim=-1, keepdim=True)
    p_mask = torch.ones((batch, peaks), dtype=torch.bool)
    p_mask[:, -3:] = False
    pmz = torch.tensor([350.1, 420.2, 510.3, 600.4], dtype=torch.float32)[:batch]
    neu = pmz - 1.007276
    aid = torch.tensor([1, 2, 3, 4], dtype=torch.long)[:batch]
    pol = torch.tensor([1, 1, 2, 1], dtype=torch.long)[:batch]
    return {
        "p_mz": p_mz,
        "p_nl": p_nl,
        "p_int": p_int,
        "p_mask": p_mask,
        "pmz": pmz,
        "neutral_mass": neu,
        "adduct_id": aid,
        "polarity_id": pol,
    }


def test_specembed_v2_strict_pmz_invariance() -> None:
    """Changing global pmz and neutral_mass must produce bit-identical embeddings."""
    cfg = SpecEmbedV2Config(d_model=64, n_layers=2, n_heads=4, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV2(cfg).eval()
    inp = _sample_inputs()
    with torch.no_grad():
        z1, g1 = model(**inp)
        inp2 = dict(inp)
        inp2["pmz"] = inp["pmz"] + 250.0
        inp2["neutral_mass"] = inp["neutral_mass"] * 0.25
        z2, g2 = model(**inp2)
    assert torch.allclose(z1, z2, atol=0.0, rtol=0.0)
    assert torch.allclose(g1, g2, atol=0.0, rtol=0.0)
    assert torch.allclose(z1.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_specembed_v2_precursor_peak_masking_invariance() -> None:
    """Unfragmented precursor peak (p_nl <= prec_mask_da) must be ignored when >=2 fragments exist."""
    cfg = SpecEmbedV2Config(d_model=64, n_layers=2, n_heads=4, max_peaks=16, n_freq=8, prec_mask_da=1.5)
    model = SpecEmbedEncoderV2(cfg).eval()
    inp = _sample_inputs()
    # Slot 0 is an unfragmented precursor peak (p_nl = 0.0)
    inp["p_nl"][:, 0] = 0.0
    inp["p_mz"][:, 0] = 500.0
    inp["p_int"][:, 0] = 0.80

    inp_shifted = {k: v.clone() for k, v in inp.items()}
    inp_shifted["p_mz"][:, 0] = 999.99
    inp_shifted["p_nl"][:, 0] = 0.5
    inp_shifted["p_int"][:, 0] = 0.01

    with torch.no_grad():
        z1, _ = model(**inp)
        z2, _ = model(**inp_shifted)
    assert torch.allclose(z1, z2, atol=1e-6), f"max diff={(z1 - z2).abs().max().item()}"


def test_specembed_v2_fallback_on_sparse_and_empty_spectra() -> None:
    """0-peak, 1-peak, and precursor-only spectra must produce finite unit-norm outputs."""
    cfg = SpecEmbedV2Config(d_model=64, n_layers=2, n_heads=4, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV2(cfg).eval()
    inp = _sample_inputs(batch=3, peaks=16)
    # Row 0: empty spectrum
    inp["p_mask"][0] = False
    # Row 1: single peak (precursor only)
    inp["p_mask"][1] = False
    inp["p_mask"][1, 0] = True
    inp["p_nl"][1, 0] = 0.0
    # Row 2: 2 precursor-only peaks (triggers fallback to p_mask)
    inp["p_mask"][2] = False
    inp["p_mask"][2, :2] = True
    inp["p_nl"][2, :2] = 0.2

    with torch.no_grad():
        z, g = model(**inp)
    assert torch.isfinite(z).all()
    assert torch.isfinite(g).all()
    assert torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_specembed_v2_checkpoint_roundtrip(tmp_path: Path) -> None:
    """load_specembed_checkpoint must dispatch on arch='specembed_ann_v2' cleanly."""
    cfg = SpecEmbedV2Config(d_model=64, n_layers=2, n_heads=4, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV2(cfg).eval()
    ckpt = tmp_path / "best.pt"
    torch.save({"arch": "specembed_ann_v2", "cfg": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt)

    loaded, meta = load_specembed_checkpoint(ckpt, torch.device("cpu"))
    assert meta["arch"] == "specembed_ann_v2"
    assert isinstance(loaded, SpecEmbedEncoderV2)
    inp = _sample_inputs()
    with torch.no_grad():
        z1, g1 = model(**inp)
        z2, g2 = loaded(**inp)
    assert torch.allclose(z1, z2, atol=1e-6)
    assert torch.allclose(g1, g2, atol=1e-6)
