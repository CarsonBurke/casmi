"""Unit tests for SpecEmbed-ANN v3 (CE-Aware Mass-Invariant Dual-Channel Spectral-Analog Encoder)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.analogs_embed import (
    SpecEmbedEncoderV2,
    SpecEmbedEncoderV3,
    SpecEmbedV2Config,
    SpecEmbedV3Config,
    extract_mean_ce_ev,
    load_specembed_checkpoint,
    pool_bag_embeddings,
    validate_specembed_index_compatibility,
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
    aid = torch.tensor([6, 6, 19, 9], dtype=torch.long)[:batch]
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


def test_extract_mean_ce_ev() -> None:
    arr = np.array(
        [
            [20.0, 40.0, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
            [0.0, -5.0, np.nan, np.nan],
            [250.0, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    out = extract_mean_ce_ev(arr)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [30.0, 0.0, 0.0, 200.0], atol=1e-5)
    np.testing.assert_allclose(extract_mean_ce_ev(np.array([0.0, np.nan, 45.0], dtype=np.float32)), [0.0, 0.0, 45.0])


def test_specembed_v3_strict_pmz_invariance() -> None:
    """Changing global pmz and neutral_mass must produce bit-identical embeddings."""
    cfg = SpecEmbedV3Config(d_model=64, n_layers=2, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV3(cfg).eval()
    inp = _sample_inputs()
    ce = torch.tensor([0.0, 20.0, 40.0, 60.0], dtype=torch.float32)
    with torch.no_grad():
        z1, g1 = model(**inp, ce=ce)
        inp2 = dict(inp)
        inp2["pmz"] = inp["pmz"] + 250.0
        inp2["neutral_mass"] = inp["neutral_mass"] * 0.25
        z2, g2 = model(**inp2, ce=ce)
    assert torch.equal(z1, z2)
    assert torch.equal(g1, g2)
    assert torch.allclose(z1.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_specembed_v3_bit_exact_zero_ce_parity() -> None:
    """ce=None, ce=0.0, ce=-10.0, and ce=NaN must map bit-identically; positive CE must modulate output."""
    cfg = SpecEmbedV3Config(d_model=64, n_layers=2, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV3(cfg).eval()
    inp = _sample_inputs()
    with torch.no_grad():
        z_none, g_none = model(**inp, ce=None)
        z_zero, g_zero = model(**inp, ce=torch.zeros(4))
        z_neg, g_neg = model(**inp, ce=torch.full((4,), -10.0))
        z_nan, g_nan = model(**inp, ce=torch.full((4,), float("nan")))
        z_pos, _ = model(**inp, ce=torch.tensor([20.0, 40.0, 60.0, 80.0]))
    assert torch.equal(z_none, z_zero)
    assert torch.equal(z_none, z_neg)
    assert torch.equal(z_none, z_nan)
    assert torch.equal(g_none, g_zero)
    assert torch.equal(g_none, g_nan)
    assert not torch.allclose(z_none, z_pos)


def test_specembed_v3_precursor_peak_masking_invariance() -> None:
    """Unfragmented precursor peak (p_nl <= prec_mask_da) must be ignored when >=2 fragments exist."""
    cfg = SpecEmbedV3Config(d_model=64, n_layers=2, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8, prec_mask_da=1.5)
    model = SpecEmbedEncoderV3(cfg).eval()
    inp = _sample_inputs()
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
    assert torch.allclose(z1, z2, atol=1e-6)


def test_specembed_v3_fallback_on_sparse_and_empty_spectra() -> None:
    """0-peak, 1-peak, and precursor-only spectra must produce finite unit-norm outputs."""
    cfg = SpecEmbedV3Config(d_model=64, n_layers=2, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV3(cfg).eval()
    inp = _sample_inputs(batch=3, peaks=16)
    inp["p_mask"][0] = False
    inp["p_mask"][1] = False
    inp["p_mask"][1, 0] = True
    inp["p_nl"][1, 0] = 0.0
    inp["p_mask"][2] = False
    inp["p_mask"][2, :2] = True
    inp["p_nl"][2, :2] = 0.2

    with torch.no_grad():
        z, g = model(**inp, ce=torch.tensor([0.0, float("nan"), 40.0]))
    assert torch.isfinite(z).all()
    assert torch.isfinite(g).all()
    assert torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_specembed_v3_scan_gate_receives_gradients() -> None:
    """Multi-scan bag pooling via pool_bag_embeddings must backprop non-zero gradients into scan_gate."""
    cfg = SpecEmbedV3Config(d_model=32, n_layers=1, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=4)
    model = SpecEmbedEncoderV3(cfg).train()
    inp = _sample_inputs(batch=4, peaks=16)
    z_scans, g_scans = model(**inp, ce=torch.tensor([20.0, 60.0, 0.0, 40.0]))
    bag_ids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    z_bags = pool_bag_embeddings(z_scans, g_scans, bag_ids, n_bags=2)
    loss = (z_bags[0] - z_bags[1]).pow(2).sum()
    loss.backward()
    gate_grad = sum(float(p.grad.abs().sum().item()) for p in model.scan_gate.parameters() if p.grad is not None)
    assert gate_grad > 0.0


def test_specembed_v3_checkpoint_index_and_resolve_pair(tmp_path: Path) -> None:
    """load_specembed_checkpoint, validate_specembed_index_compatibility, and resolve_specembed_pair work end-to-end."""
    cfg = SpecEmbedV3Config(d_model=64, n_layers=2, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8)
    model = SpecEmbedEncoderV3(cfg).eval()
    ckpt_v3 = tmp_path / "se_v3.pt"
    torch.save({"arch": "specembed_ann_v3", "cfg": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_v3)
    with ckpt_v3.open("rb") as fh:
        sha_v3 = hashlib.file_digest(fh, "sha256").hexdigest()

    loaded, meta = load_specembed_checkpoint(ckpt_v3, torch.device("cpu"))
    assert meta["arch"] == "specembed_ann_v3"
    assert isinstance(loaded, SpecEmbedEncoderV3)
    inp = _sample_inputs()
    with torch.no_grad():
        z1, g1 = model(**inp, ce=torch.tensor([20.0, 0.0, 40.0, 60.0]))
        z2, g2 = loaded(**inp, ce=torch.tensor([20.0, 0.0, 40.0, 60.0]))
    assert torch.allclose(z1, z2, atol=1e-6)
    assert torch.allclose(g1, g2, atol=1e-6)

    # Index SHA-256 + arch verification must pass for matching v3 and fail closed for v2
    idx_dir = tmp_path / "idx_v3"
    idx_dir.mkdir()
    (idx_dir / "meta.json").write_text(
        json.dumps(
            {
                "model": {"arch": "specembed_ann_v3", "d_model": 64, "params": meta["params"]},
                "dim": 64,
                "ckpt_digest": {"sha256": sha_v3},
            }
        )
    )
    ver = validate_specembed_index_compatibility(idx_dir, se_ckpt_path=ckpt_v3, se_model_meta=meta)
    assert ver["arch"] == "specembed_ann_v3"
    assert ver["ckpt_sha256"] == sha_v3

    ckpt_v2 = tmp_path / "se_v2.pt"
    cfg2 = SpecEmbedV2Config(d_model=64, n_layers=2, n_heads=4, max_peaks=16, n_freq=8)
    torch.save({"arch": "specembed_ann_v2", "cfg": cfg2.to_dict(), "state_dict": SpecEmbedEncoderV2(cfg2).state_dict()}, ckpt_v2)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_specembed_index_compatibility(idx_dir, se_ckpt_path=ckpt_v2)

    # resolve_specembed_pair must infer v3 default index from v3 checkpoint metadata
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.v10_release.build_kaggle_v10 import resolve_specembed_pair

    c_out, i_out = resolve_specembed_pair(
        tmp_path, use_specembed=True, specembed_v2=False, specembed_ckpt=ckpt_v3, specembed_index=None
    )
    assert c_out == ckpt_v3
    assert i_out == tmp_path / "data/cache/specembed_ann_v3_library_open_v2"

    c_v3_flag, i_v3_flag = resolve_specembed_pair(
        tmp_path, use_specembed=False, specembed_v2=False, specembed_v3=True, specembed_ckpt=None, specembed_index=None
    )
    assert c_v3_flag == tmp_path / "runs/analogs/specembed_ann_v3/best.pt"
    assert i_v3_flag == tmp_path / "data/cache/specembed_ann_v3_library_open_v2"


@pytest.mark.slow(reason="stages full src/casmi tree and runs release_gate SHA-256 + AST audit")
def test_specembed_v3_staging_release_gate_and_specgen_coexistence(tmp_path: Path) -> None:
    """Staging SpecEmbed-ANN v3 (solo and alongside SpecGen v4 v2) passes release_gate and fails closed on tampering."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from casmi.v10_native.release_gate import check_staged_dataset
    from casmi.writer.specgen_v4 import SPECGEN_DONOR_STORE_INFER_FILES
    from scripts.v10_release.build_kaggle_v10 import LIBRARY_STORE_FILES, stage_v10_dataset

    # Minimal synthetic SpecEmbed v3 (for Union RAG) + v2 (for SpecGen v4 donor store)
    cfg3 = SpecEmbedV3Config(d_model=32, n_layers=1, n_heads=4, n_pma_slots=2, max_peaks=16, n_freq=8)
    m3 = SpecEmbedEncoderV3(cfg3).eval()
    se_v3_dir = tmp_path / "specembed_ann_v3"
    se_v3_dir.mkdir()
    se_v3 = se_v3_dir / "best.pt"
    torch.save({"arch": "specembed_ann_v3", "cfg": cfg3.to_dict(), "state_dict": m3.state_dict()}, se_v3)
    sha_v3 = hashlib.file_digest(se_v3.open("rb"), "sha256").hexdigest()

    import polars as pl

    se_v3_idx = tmp_path / "specembed_ann_v3_library_open_v2"
    se_v3_idx.mkdir()
    np.save(se_v3_idx / "embeddings.npy", np.zeros((2, 32), dtype=np.float16))
    pl.DataFrame({"key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]}).write_parquet(se_v3_idx / "keys.parquet")
    (se_v3_idx / "meta.json").write_text(
        json.dumps(
            {
                "model": {"arch": "specembed_ann_v3", "d_model": 32, "params": sum(p.numel() for p in m3.parameters())},
                "dim": 32,
                "ckpt_digest": {"sha256": sha_v3},
            }
        )
    )

    cfg2 = SpecEmbedV2Config(d_model=32, n_layers=1, n_heads=4, max_peaks=16, n_freq=8)
    m2 = SpecEmbedEncoderV2(cfg2).eval()
    se_v2_dir = tmp_path / "specembed_ann_v2"
    se_v2_dir.mkdir()
    se_v2 = se_v2_dir / "best.pt"
    torch.save({"arch": "specembed_ann_v2", "cfg": cfg2.to_dict(), "state_dict": m2.state_dict()}, se_v2)
    sha_v2 = hashlib.file_digest(se_v2.open("rb"), "sha256").hexdigest()

    su_ckpts: list[tuple[str, Path]] = []
    for i in range(2):
        p = tmp_path / f"su_m{i}.pt"
        p.write_bytes(f"su-{i}".encode())
        su_ckpts.append((f"m{i}", p))
    c1_dir = tmp_path / "peakformer_v3"
    c1_dir.mkdir()
    c1_ckpt = c1_dir / "best.pt"
    c1_ckpt.write_bytes(b"c1")
    fake_lib = tmp_path / "library_open_v2"
    (fake_lib / "spectra_store").mkdir(parents=True)
    pl.DataFrame({"mol_id": [0], "key": ["AAAAAAAAAAAAAA"], "smiles": ["C"], "formula": ["CH4"], "mass": [16.0313]}).write_parquet(
        fake_lib / "structures.parquet"
    )
    for fn in LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            pl.DataFrame({"mol_id": [0]}).write_parquet(fake_lib / "spectra_store" / fn)
        else:
            (fake_lib / "spectra_store" / fn).write_bytes(b"store")

    sg_dir = tmp_path / "sg_v4"
    sg_dir.mkdir()
    sg_ckpt = sg_dir / "best.pt"
    sg_ckpt.write_bytes(b"sg")
    sg_donor = tmp_path / "donor_store_v2"
    sg_donor.mkdir()
    for fn in SPECGEN_DONOR_STORE_INFER_FILES:
        if fn == "meta.json":
            (sg_donor / fn).write_text(
                json.dumps({"se_arch": "specembed_ann_v2", "se_ckpt_sha256": sha_v2, "d_emb": 32})
            )
        elif fn.endswith(".parquet"):
            pl.DataFrame({"key": ["AAAAAAAAAAAAAA"]}).write_parquet(sg_donor / fn)
        else:
            (sg_donor / fn).write_bytes(b"donor")

    # 1. Fail closed if SpecGen v4 tries to reuse SpecEmbed v3 without an explicit v2 checkpoint
    with pytest.raises(ValueError, match="architecture mismatch|SHA-256 mismatch"):
        stage_v10_dataset(
            repo_root=repo_root,
            arm_name="v13-sev3-bad-sg",
            specuni_ckpts=su_ckpts,
            c1_ckpt=c1_ckpt,
            library_gnps_dir=fake_lib,
            out_dir=tmp_path / "out_bad",
            specembed_ckpt=se_v3,
            specembed_index_dir=se_v3_idx,
            formula_head={"enabled": True},
            specgen_v4_ckpt=sg_ckpt,
            specgen_v4_donor_store=sg_donor,
        )

    # 2. Clean coexistence: top-level SpecEmbed v3 + explicit SpecGen v4 SpecEmbed v2 -> release_gate PASS
    out_ok = tmp_path / "out_v3_coexist"
    summary = stage_v10_dataset(
        repo_root=repo_root,
        arm_name="v13-sev3-coexist",
        specuni_ckpts=su_ckpts,
        c1_ckpt=c1_ckpt,
        library_gnps_dir=fake_lib,
        out_dir=out_ok,
        specembed_ckpt=se_v3,
        specembed_index_dir=se_v3_idx,
        formula_head={"enabled": True},
        specgen_v4_ckpt=sg_ckpt,
        specgen_v4_donor_store=sg_donor,
        specgen_v4_specembed_ckpt=se_v2,
    )
    assert summary["missing_imports"] == []
    hdr = json.loads((out_ok / "casmi-v10-release.json").read_text())
    assert hdr["specembed_arch"] == "specembed_ann_v3"
    assert hdr["specembed_ckpt_sha256"] == sha_v3
    assert hdr["specgen_v4"]["specembed_arch"] == "specembed_ann_v2"
    assert hdr["specgen_v4"]["specembed_ckpt_sha256"] == sha_v2
    assert hdr["specembed_relpath"] != hdr["specgen_v4"]["specembed_relpath"]

    rep = check_staged_dataset(out_ok)
    assert rep.passed, f"Expected release_gate PASS, got hard_fails: {rep.hard_fails}"

    # 3. Fail closed when embeddings.npy is removed from staged SpecEmbed v3 index
    (out_ok / hdr["specembed_index_relpath"] / "embeddings.npy").unlink()
    rep_missing = check_staged_dataset(out_ok)
    assert not rep_missing.passed
    assert any("MISSING" in f.code or "HASH" in f.code for f in rep_missing.hard_fails)
