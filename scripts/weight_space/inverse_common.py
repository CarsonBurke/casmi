"""Shared loading for the inverse weight-space study (2026-11-08).

Builds an inverse checkpoint strictly from the live source, reproduces its exact seed-0 initialization
(so training updates W - W0 are available for every tensor), and builds the validation population used
by training (`casmi.inverse.train.IsomerEval`: <= 4 held-out spectra per structure; candidate sets val =
owner + same-formula decoys, val_hard = + hard same-formula decoys, val_mixed = + near-mass foreign).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/inverse"
CKPTS = {"mined8x": ROOT / "runs/inverse/v3_mined8x", "frag": ROOT / "runs/inverse/v3_frag"}
# Logged EMA metrics of the saved best.pt (TensorBoard val/ema_* or mrr_*/inv_* at the saved step).
LOGGED = {
    "frag": {"step": 5130, "val_isomer_mrr": 0.69597, "val_cross_mrr": 0.76756, "val_sum_mrr": 0.76054,
             "val_mixed_isomer_mrr": 0.69257, "val_mixed_cross_mrr": 0.76564, "val_mixed_sum_mrr": 0.75969},
    "mined8x": {"step": 6156, "val_isomer_mrr": 0.67747, "val_cross_mrr": 0.76249, "val_sum_mrr": 0.75567,
                "val_hard_isomer_mrr": 0.58636, "val_hard_cross_mrr": 0.69986, "val_hard_sum_mrr": 0.6919,
                "val_mixed_isomer_mrr": 0.67375, "val_mixed_cross_mrr": 0.76232, "val_mixed_sum_mrr": 0.75551},
}


def run_config(name: str) -> dict:
    return json.loads((CKPTS[name] / "config.json").read_text())


def load_model(name: str, device="cpu", init: bool = False):
    """(model with best.pt EMA weights loaded strictly, run config); with `init`, also the exact seed-0
    initialization (same construction order as training: torch.manual_seed(seed) then InverseModel)."""
    from casmi.inverse.model import InverseConfig, InverseModel
    cfg = run_config(name)
    ck = torch.load(CKPTS[name] / "best.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(cfg["seed"])
    model = InverseModel(InverseConfig(**cfg["model"]))
    init_sd = {k: v.clone() for k, v in model.state_dict().items()} if init else None
    missing = model.load_state_dict(ck["model"], strict=True)
    assert not missing.missing_keys and not missing.unexpected_keys
    model = model.to(device).eval()
    return (model, cfg, init_sd) if init else (model, cfg)


def build_population(cfg: dict, workers: int = 12, population: str = "val"):
    """(spectra, mols, IsomerEval, shape) exactly as `casmi.inverse.train.main` builds validation.

    population "val": the training validation split (<= 4 spectra per held-out structure). "npx": the
    test-proxy library (enveda-np-examples: timstof natural products, a library with no training spectra,
    so conditioned as the unseen slot like the test) restricted to held-out structures, <= 8 spectra each,
    with the same candidate protocol."""
    from casmi.inverse.collate import HostCollator
    from casmi.inverse.data import InverseShape
    from casmi.inverse.train import (DECOY, FOREIGN, HARD, OWNER, InverseTrainConfig, IsomerEval, MoleculeData,
                                     validation_spectra)
    from casmi.spectra import SpectrumStore
    tc = InverseTrainConfig()
    for k in ("splits", "max_abs_ppm", "min_peaks", "high_res_only", "max_peaks", "val_spectra_per_mol"):
        setattr(tc, k, cfg[k])
    spectra = SpectrumStore()
    held_out = np.load(ROOT / cfg["splits"] / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=True, enabled_sources=(OWNER, DECOY, FOREIGN, HARD))
    shape = InverseShape(**cfg["shape"])
    collator = HostCollator(shape, spectra, mols)
    if population == "val":
        val = validation_spectra(spectra, mols, tc)
        ev = IsomerEval(val, spectra.mol_id, mols, collator, tc.val_spectra_per_mol, workers=workers)
    else:
        from casmi.inverse.train import usable_spectra
        from casmi.spectra import LIB_INDEX
        assert population == "npx"
        ok = usable_spectra(spectra, mols, tc) & (np.asarray(spectra.lib_id) == LIB_INDEX["enveda-np-examples"])
        ok &= np.isin(spectra.mol_id, held_out)
        ev = IsomerEval(np.flatnonzero(ok), spectra.mol_id, mols, collator, 8, workers=workers)
    return spectra, mols, ev, shape


def log(*a):
    print(*a, flush=True, file=sys.stderr)
