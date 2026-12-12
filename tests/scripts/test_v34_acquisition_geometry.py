"""Small measured-spectrum controls for the acquisition-only audit."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.forward.physics_v5 import InstrumentObservationHead
from casmi.forward.serve_scorer import ServeScanRecord
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v34.acquisition_geometry import (
    energy_summary,
    fingerprints,
    mixtures,
    precursor_summary,
    quota_summary,
)


def _record(ce, *, adduct="[M+H]+", pmz=300.0):
    return ServeScanRecord(
        mz=np.array([60, 75, 90, 100, 110, 120, 135, 150, 300.01]),
        intensity=np.arange(1, 10),
        precursor_mz=pmz,
        adduct=adduct,
        ce=ce,
    )


def test_match_requires_same_source_and_complete_energy_cover():
    step = _record((60, 20, 40))
    low, medium, high = [_record((v,)) for v in (20, 40, 60)]
    bags = [
        [step, medium, high, low],
        [step, low, high, _record((40,), adduct="[M+Na]+")],
        [low, step, high, _record((40,), pmz=300.05)],
        [_record(())],
    ]
    sp, ids, _, _ = ServeSpectraPacker().pack_chunk(bags)
    model = SimpleNamespace(
        obs=InstrumentObservationHead(n_energies=4, no_ce_quadrature=True),
        apply_stepped_weights=lambda _e, _live, log_pi, *_: log_pi,
    )
    with torch.inference_mode():
        result = energy_summary(model, sp, ids)
    assert result["stepped"] == 3
    assert result["ce_missing"] == 1
    assert result["within_bag_ambiguous"] == 2
    assert result["within_bag_owners"] == result["covered_steps"] == result["usable_steps"] == 1
    assert result["metrics"]["uniform"][1] == pytest.approx(1)
    assert result["metrics"]["vs_single40"][1] == pytest.approx(0)
    assert result["metrics"]["vs_orbitrap"][1] == pytest.approx(0)
    assert "vs_proton" not in result["metrics"]
    assert fingerprints(sp, ids) == fingerprints(sp, ids[::-1])
    assert fingerprints(sp, ids) != fingerprints(sp, [b[::-1] for b in ids])


def test_known_weights_reconstruct_squared_normalized_mixture_and_win_over_reversed():
    parents = np.array([[8, 8, 1, 1], [1, 1, 8, 8]], dtype=float) / 18
    weights = np.array([0.8, 0.2])
    # The components have identical L1 square-root norms.
    step = np.square(weights @ np.sqrt(parents))
    result = mixtures(parents, step / step.sum(), weights)
    assert result["learned"] == pytest.approx(1.0)
    assert result["vs_uniform"] > 0
    assert result["vs_reversed"] > result["vs_uniform"]
    assert result["sqrt_fit"] == pytest.approx(1.0)
    assert mixtures(parents, np.array([1, 0, 0, 0]), weights) == {}


def test_separation_frees_fragment_capacity_and_preserves_precursor_only_rows():
    dense = ServeScanRecord(np.arange(235, 301, dtype=float), np.arange(1, 67), 300.0, "[M+H]+", ce=(40.0,))
    alone = ServeScanRecord(np.array([300.03]), np.array([1.0]), 300.0, "[M+H]+")
    sp, ids, _, _ = ServeSpectraPacker().pack_chunk([[dense], [alone]])
    precursor = precursor_summary(sp, ids)
    assert precursor["precursor_only"] == 1
    assert precursor["precursor"] == 2 and precursor["reference"] == 1
    quota = quota_summary(sp, ids)
    assert quota["supported"] == 1
    assert quota["joint_fragments"] == quota["keep_precursor_fragments"] + 1
    assert quota["mean_owner_fragment_tic"][0] > quota["mean_owner_fragment_tic"][1]
