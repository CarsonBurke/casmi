"""Unit tests for SpecEmbed-ANN v1 (src/casmi/models/analogs_embed.py)."""

from __future__ import annotations

import numpy as np
import torch

from casmi.analogs_embed import (
    SpecEmbedConfig,
    SpecEmbedEncoder,
    adduct_neutral_offset_lut,
    merge_union_rankings,
    pack_scans_batch,
    pool_bag_embeddings,
    search_specembed_ann,
    tokenize_single_scan,
)


def test_specembed_param_count_and_forward() -> None:
    cfg = SpecEmbedConfig()
    model = SpecEmbedEncoder(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 3_500_000 <= n_params <= 5_000_000, f"Unexpected param count: {n_params:,}"

    b, p = 8, cfg.max_peaks
    p_mz = torch.rand(b, p) * 500.0 + 50.0
    pmz = torch.rand(b) * 400.0 + 150.0
    p_nl = (pmz.unsqueeze(1) - p_mz).clamp(-1.0, 2000.0)
    p_int = torch.softmax(torch.randn(b, p), dim=-1)
    p_mask = torch.arange(p).unsqueeze(0) < torch.randint(4, p, (b, 1))
    neutral_mass = pmz - 1.007276
    adduct_id = torch.randint(0, cfg.n_adducts, (b,))
    polarity_id = torch.randint(0, cfg.n_polarities, (b,))

    z, gate = model(p_mz, p_nl, p_int, p_mask, pmz, neutral_mass, adduct_id, polarity_id)
    assert z.shape == (b, cfg.d_model)
    assert gate.shape == (b,)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert torch.isfinite(z).all()
    assert torch.isfinite(gate).all()


def test_tokenize_denoise_abc_keeps_water_loss_and_drops_ringing() -> None:
    pmz = 301.1434
    # Include precursor, ringing sidelobe (pmz - 0.20), above-pmz isotope (pmz + 1.003), and [M+H-H2O]+ (pmz - 18.0106)
    mz = np.array([105.0335, pmz - 18.0106, pmz - 0.20, pmz, pmz + 1.0034], dtype=np.float64)
    inten = np.array([0.30, 0.25, 0.15, 0.20, 0.10], dtype=np.float32)

    p_mz, p_nl, p_int, p_mask, n_valid = tokenize_single_scan(mz, inten, pmz, 0, 1, pmz - 1.007276, max_peaks=16)
    assert n_valid == 3  # keeps 105.0335, [M+H-H2O]+, and precursor; drops ringing & C13 isotope
    kept = {round(float(x), 2) for x in p_mz[:n_valid]}
    assert round(pmz - 18.0106, 2) in kept
    assert round(pmz, 2) in kept
    assert round(pmz - 0.20, 2) not in kept
    assert round(pmz + 1.0034, 2) not in kept
    assert np.isclose(p_int[:n_valid].sum(), 1.0, atol=1e-5)
    assert p_mask[:n_valid].all() and not p_mask[n_valid:].any()


def test_pack_pool_search_and_union() -> None:
    offsets, pols = adduct_neutral_offset_lut(["[M+H]+", "[M+Na]+", "[M-H]-"])
    assert pols.tolist() == [1, 1, 2]
    assert abs(offsets[0] + 1.007276) < 0.01
    assert abs(offsets[1] + 22.9892) < 0.01
    assert abs(offsets[2] - 1.007276) < 0.01

    batch = pack_scans_batch(
        [np.array([100.05, 150.08, 200.10]), np.array([120.06, 180.09])],
        [np.array([0.5, 0.3, 0.2]), np.array([0.7, 0.3])],
        np.array([201.10, 223.08], dtype=np.float32),
        np.array([0, 1], dtype=np.int64),
        np.array([1, 1], dtype=np.int64),
        np.array([200.09, 200.09], dtype=np.float32),
        max_peaks=16,
    )
    assert batch["p_mz"].shape == (2, 16)
    assert batch["n_valid"].tolist() == [3, 2]

    z_scans = torch.nn.functional.normalize(torch.randn(5, 16), dim=-1)
    gates = torch.randn(5)
    bag_ids = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    z_bags = pool_bag_embeddings(z_scans, gates, bag_ids, n_bags=2)
    assert z_bags.shape == (2, 16)
    assert torch.allclose(torch.linalg.norm(z_bags, dim=-1), torch.ones(2), atol=1e-5)

    z_lib = torch.nn.functional.normalize(torch.randn(50, 16), dim=-1)
    idx, sims = search_specembed_ann(z_bags, z_lib, top_k=10)
    assert idx.shape == (2, 10)
    assert sims.shape == (2, 10)
    assert np.all(sims[:, :-1] >= sims[:, 1:] - 1e-6)

    merged = merge_union_rankings(
        [["K1", "K2", "K3"]],
        [[0.9, 0.8, 0.7]],
        [["K2", "K4", "K1"]],
        [[0.95, 0.85, 0.75]],
        se_top=3,
        fl_top=3,
        out_top=3,
    )
    assert len(merged[0]) == 3
    assert set(merged[0]) == {"K1", "K2", "K3"} or set(merged[0]) == {"K1", "K2", "K4"}
    assert merged[0][0] in {"K1", "K2"}
