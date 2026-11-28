import numpy as np
import polars as pl
import pytest
import torch

from casmi.training import EMA
from scripts.specworld.train_discrete import (
    ARMS,
    DRAWS,
    RESUME_FORMAT,
    _paired,
    _restore_fit,
    _resume_recipe,
    _tape_len,
    _write_draws,
)


def test_logit_tape_packs_variable_atom_widths_without_changing_draw_order():
    counts = (2, 4)
    charges = np.arange(len(counts) * DRAWS * 4 * 5, dtype=np.float32).reshape(-1, DRAWS, 4, 5)
    bonds = -np.arange(len(counts) * DRAWS * 4 * 4 * 4, dtype=np.float32).reshape(-1, DRAWS, 4, 4, 4)
    tape = np.full(3 + DRAWS * sum(map(_tape_len, counts)), 99999., dtype=np.float32)
    _write_draws(tape, 3, charges, bonds, counts)
    assert (tape[:3] == 99999.).all()
    offset = 3
    for row, width in enumerate(counts):
        stop = offset + DRAWS * _tape_len(width)
        actual = tape[offset:stop].reshape(DRAWS, _tape_len(width))
        np.testing.assert_array_equal(actual[:, :width * 5].reshape(DRAWS, width, 5), charges[row, :, :width])
        np.testing.assert_array_equal(actual[:, width * 5:].reshape(DRAWS, width, width, 4),
                                      bonds[row, :, :width, :width])
        offset = stop


def test_paired_read_preserves_raw_and_projected_changes_separately():
    first, second = ARMS[-2:]
    table = pl.DataFrame({
        "arm": [first, first, second, second],
        "owner": [8, 9, 8, 9],
        "raw_hit": [False, False, True, False],
        "projected_hit": [False, True, True, False],
    })
    assert _paired(table, first, second) == {"owners": 2, "raw": {"rescued": 1, "lost": 0},
                                          "projected": {"rescued": 1, "lost": 1}}
    with pytest.raises(ValueError, match="unpaired"):
        _paired(table.head(3), first, second)


def test_optimizer_ema_and_rng_resume_the_next_update(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda **_: None)

    def init():
        model = torch.nn.Linear(3, 2)
        params = list(model.parameters())
        return model, torch.optim.AdamW(params, lr=.0003), EMA(params, .995)

    def update(model, opt, ema):
        opt.zero_grad(set_to_none=True)
        model(torch.randn(3)).sum().backward()
        opt.step()
        ema.update()

    baseline = init()
    update(*baseline)
    model, opt, ema = baseline
    previous = {"fit_budget": {"maximum_updates": 1, "learning_rate": .0003}, "source": "signed"}
    current = previous | {"fit_budget": previous["fit_budget"] | {"maximum_updates": 2}}
    path = tmp_path / "last.pt"
    rng_cuda = torch.ByteTensor([11])
    torch.save({"format": RESUME_FORMAT, "recipe": _resume_recipe(previous), "step": 1,
                "model": model.state_dict(), "optimizer": opt.state_dict(), "ema": ema.state_dict(),
                "cpu_rng": torch.random.get_rng_state(), "cuda_rng": rng_cuda}, path)
    update(*baseline)

    received = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", received.append)
    resumed = init()
    _restore_fit(path, current, *resumed)
    update(*resumed)
    assert len(received) == 1
    torch.testing.assert_close(received[0], rng_cuda)
    for expected, actual in zip(model.parameters(), resumed[0].parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    for expected, actual in zip(ema.avg, resumed[2].avg, strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
