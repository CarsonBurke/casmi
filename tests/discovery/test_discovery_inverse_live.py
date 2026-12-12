"""Exercise only tiny synthetic owners, including a repeated drawing and source-neutral roles."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer
from scripts.discovery import inverse_live as live


def scan(owner, idx):
    return dict(
        molecule_id=owner,
        spectrum_id=idx,
        adduct="[M+H]+",
        precursor_mz=260.0,
        collision_energy_ev=[20.0, 30.0],
        ms2_mzs=[20.0, 15.0, 17.0],
        ms2_normalized_intensities=[0.25, 0.75, 0.0],
    )


def test_anonymous_raw_acquisitions():
    p = live.acquisitions([[scan("a", 2), scan("a", 3)], [scan("b", 4)]], ["[M+H]+"])
    np.testing.assert_array_equal(p.owners, [0, 1])
    np.testing.assert_array_equal(p.owner_offsets, [0, 2, 3])
    np.testing.assert_array_equal(p.mz, [15, 20] * 3)
    np.testing.assert_allclose(p.intensity, [0.75, 0.25] * 3)
    assert p.ce.shape == (3, 6)


def test_reject_metadata_and_wrong_owners():
    for bad in (
        [[scan("a", 1), scan("b", 2)]],
        [[scan("a", 1)], [scan("a", 2)]],
        [[dict(scan("a", 1), truth="no")]],
        [[scan("a", 1), scan("a", 1)]],
    ):
        with pytest.raises(ValueError):
            live.acquisitions(bad, ["[M+H]+"])


def fixture():
    random = np.random.default_rng(38197)
    return live.Projection(
        np.array([0, 1, 2]),
        np.array([7, 4], np.int32),
        np.ones(2, np.float32),
        random.integers(0, 256, (3, 1152), np.uint8),
        np.array([2, 0, 2, 1, 0]),
        np.array([0, 0, 1, 1, 1]),
    )


def test_ragged_scores_match_batched_full_matrix():
    p = fixture()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38197)
        model = isomer.Isomer("catalogue", hidden=8).requires_grad_(False).eval()
    expected = model(
        torch.tensor([[7], [4]]), torch.ones((2, 1)), torch.from_numpy(np.unpackbits(p.bits, axis=1)).float()
    ).numpy()[p.owner, p.drawing]
    for width in (1, 2, 3, 4):
        np.testing.assert_allclose(live.score(model, p, chunk=width), expected, atol=2e-5)


def test_incomplete_or_aliased_drawing_rejected():
    p = fixture()
    for bad in (
        replace(p, drawing=np.zeros(5, int)),
        replace(p, owner=p.owner[::-1]),
        replace(p, values=np.array([np.nan, 1], np.float32)),
        replace(p, bits=np.zeros_like(p.bits)),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    short = np.ones((3, 256), np.uint8)
    short[-1] *= 2
    with pytest.raises(ValueError, match="inconsistent"):
        live.structures(["x", "y", "x"], short, base=None, overlay=None)
