"""Compiled sites meet only their shape classes: data of many distinct lengths reaches a compiled region as the few
shapes its site declares (`casmi.cuda_graph.compiled`), with casmi's fail-past-the-limit on, so one more
specialisation would raise here rather than run eager (kaggle v7's writer died at Dynamo's limit of 8)."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import polars as pl
import pytest
import torch

pytestmark = pytest.mark.gpu


def _spectra(path, peak_counts):
    from casmi.spectra import MAX_CE_VALUES, SpectrumStore

    path.mkdir()
    rng = np.random.default_rng(0)
    n = len(peak_counts)
    off = np.r_[0, np.cumsum(peak_counts)]
    np.save(path / "mz.npy", np.sort(rng.uniform(14.0, 200.0, off[-1])))
    np.save(path / "intensity.npy", rng.uniform(1.0, 10.0, off[-1]).astype(np.float32))
    np.save(path / "peak_off.npy", off)
    ce = np.full((n, MAX_CE_VALUES), np.nan, np.float32)
    ce[:, 0] = 20.0
    np.save(path / "ce.npy", ce)
    (path / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame({"mol_id": np.arange(n), "precursor_mz": np.full(n, 250.0), "adduct_id": np.zeros(n, int),
                  "lib_id": np.zeros(n, int), "domain_id": np.zeros(n, int),
                  "high_res": np.ones(n, bool)}).write_parquet(path / "meta.parquet")
    return SpectrumStore(path)


def test_forward_scores_meet_one_shape_whatever_the_molecule_and_spectrum_lengths(tmp_path):
    """The forward scorer (`forward_scores`: collation into one fitted StaticBatch, `compile_static`, a CUDA graph)
    over 12 molecules of 12 distinct sizes against 10 spectra of 10 distinct peak counts, twice (two calls, a
    region each): every call runs within its declaration, so nothing raises, and its scores are finite."""
    from casmi import cuda_graph
    from casmi.forward.local import LocalConfig
    from casmi.forward.model import ForwardConfig
    from casmi.forward.score import forward_scores
    from casmi.forward.train import TrainConfig, build_model

    assert torch._dynamo.config.fail_on_recompile_limit_hit and cuda_graph.FAIL_PAST_LIMIT
    spectra = _spectra(tmp_path / "spectra", list(range(1, 11)))
    cfg = TrainConfig(model=ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=32, n_adducts=1),
                      local=LocalConfig(d_atom=16, d_frag=16, d_cond=16, n_adducts=1), max_peaks=8,
                      spectra_per_mol=2, pair_budget=4096, row_len=32, chunk_len=16)
    checkpoint = tmp_path / "model.pt"
    with torch.device("cuda"):
        model = build_model(cfg)
    torch.save({"config": asdict(cfg), "model": model.state_dict()}, checkpoint)
    del model
    smiles = ["C" * k + "O" for k in range(1, 13)]  # 12 distinct atom counts
    cands = pl.DataFrame({"qid": [k % 4 for k in range(12)], "ik14": [f"m{k}" for k in range(12)], "smiles": smiles})
    queries = {0: [0, 1, 2], 1: [3, 4], 2: [5, 6, 7], 3: [8, 9]}  # 10 distinct peak counts
    for _ in range(2):
        out = forward_scores(checkpoint, cands, queries, spectra, workers=1)
        assert out.height == 12 and np.isfinite(out["fwd_ll"].to_numpy()).all()
