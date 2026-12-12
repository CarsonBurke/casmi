"""Exact catalogue joins, shared scoring, and label separation on miniature banks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import refit
from scripts.discovery import refit_model_catalogue as issuer
from scripts.discovery import refit_model_data as data


def bank():
    return SimpleNamespace(
        group=np.array([2, 1, 0, 2, 1, 1, 3]),
        off=np.array([0, 2, 3, 12, 16]),
        rep_start=np.array([11, 28, 72, 102]),
        bits=np.arange(1, 33, dtype=np.uint8).reshape(16, 2),
    )


@pytest.mark.parametrize("window", [(0, 16), (1, 15), (1, 3), (4, 5), (3, 12)])
def test_tiles_conserve_every_pair(window):
    x = bank()
    layout = issuer.Layout(x.group, x.off)
    out = torch.full((2, layout.scores[-1]), -1)
    visits = np.zeros(len(x.bits), int)
    lo, hi = window
    for a, b, span in layout.tiles(lo, hi, block=4, queries=2):
        assert lo <= a < b <= hi and b - a <= 4
        visits[a:b] += 1
        owner = torch.as_tensor(layout.order[span])[:, None]
        raw = 100 * owner + torch.arange(a, b)
        layout.store(out, torch.stack((raw, raw + 1000), dim=1), a, b, span)
    np.testing.assert_array_equal(visits, (np.arange(16) >= lo) & (np.arange(16) < hi))
    for i, g in enumerate(x.group):
        slots = torch.arange(x.off[g], x.off[g + 1])
        expected = 100 * i + slots[None] + torch.tensor([[0], [1000]])
        expected[:, (slots < lo) | (slots >= hi)] = -1
        torch.testing.assert_close(out[:, layout.scores[i] : layout.scores[i + 1]], expected)


@torch.inference_mode()
def test_shared_candidate_projection_matches_independent_towers():
    x = bank()
    n = len(x.group)
    layout = issuer.Layout(x.group, x.off)
    models = {a: refit.Inverse(a, width=9, bits=16, hidden=8).eval() for a in refit.ARMS}
    spectra = SimpleNamespace(
        owners=np.arange(n), indptr=np.arange(n + 1), indices=np.arange(n), values=np.ones(n, "f4"), width=9
    )
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, int), {}), "cpu")
    q = issuer.queries(models, table, layout.order)
    result = torch.full((2, layout.scores[-1]), torch.nan)
    for lo, hi, span in layout.tiles(0, len(x.bits), block=4):
        block = issuer.compare(q[span], models["joint"], torch.from_numpy(x.bits[lo:hi]), table.shifts)
        layout.store(result, block, lo, hi, span)
    ids, w = table.observations(slice(None))
    for arm, model in enumerate(models.values()):
        expected = model(ids, w, torch.tensor(np.unpackbits(x.bits, axis=1)).float())
        for i, g in enumerate(x.group):
            torch.testing.assert_close(
                result[arm, layout.scores[i] : layout.scores[i + 1]],
                expected[i, x.off[g] : x.off[g + 1]],
            )


def test_group_axis_rejects_dangling_or_empty_catalogue():
    with pytest.raises(ValueError, match="grouping"):
        issuer.Layout(np.array([0, 1]), np.array([0, 3, 3]))
    with pytest.raises(ValueError, match="grouping"):
        issuer.Layout(np.array([0, 2]), np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="window"):
        list(issuer.Layout(bank().group, bank().off).tiles(1, 100))
