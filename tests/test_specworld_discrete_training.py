import numpy as np
import polars as pl
import pytest
import torch

from casmi import batchbuf
from casmi.training import EMA
from scripts.specworld.train_discrete import (
    ARMS,
    DRAWS,
    RESUME_FORMAT,
    SPECTRUM_FIELDS,
    GraphInputs,
    ReplayShape,
    _paired,
    _restore_fit,
    _resume_recipe,
    _summarize,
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


def test_locked_summary_reports_both_chemistry_lanes_and_incremental_cost():
    table = pl.DataFrame({
        "raw_hit": [True, False], "projected_hit": [True, True],
        "raw_valid": [DRAWS, 0], "projected_valid": [DRAWS, DRAWS // 2],
        "raw_unique": [2, 0], "projected_unique": [2, 4], "raw_connected": [DRAWS, 0],
        "neural_ms": [2., 4.], "collation_ms": [1., 1.],
        "raw_certification_ms": [2., 0.], "incremental_projection_ms": [0., 4.],
        "raw_full_ms": [5., 5.], "projected_full_ms": [5., 9.],
    })
    report = _summarize(table)
    assert (report["raw_exact"], report["projected_exact"]) == (1, 2)
    assert (report["raw_valid_fraction"], report["projected_valid_fraction"]) == (.5, .75)
    assert (report["neural_ms"], report["raw_certification_ms"], report["incremental_projection_ms"]) == (3., 1., 2.)
    assert (report["raw_ms"], report["projected_ms"]) == (5., 7.)


def test_packed_replay_views_preserve_graph_and_analog_metadata():
    arrays = {name: np.array([[i, i + 1]], dtype=np.uint16) for i, name in enumerate(GraphInputs._fields)}
    arrays |= {f"spec_{name}": np.zeros((1, 2), dtype=np.int64) for name in SPECTRUM_FIELDS[:8]}
    arrays["spec_analog_adduct"] = np.array([[3, 1, -1, -1]], dtype=np.int64)
    arrays["spec_peak_mz"] = np.array([[1., 120.]], dtype=np.float64)
    shape = ReplayShape(arrays)
    packed = np.zeros(shape.nbytes, dtype=np.uint8)
    for name, values in batchbuf.views(packed, shape.geometry).items():
        np.copyto(values, arrays[name])
    graph, spec = shape.views(torch.from_numpy(packed))
    for name, tensor in zip(GraphInputs._fields, graph, strict=True):
        np.testing.assert_array_equal(tensor.numpy(), arrays[name])
    np.testing.assert_array_equal(spec.analog_adduct.numpy(), arrays["spec_analog_adduct"])
    np.testing.assert_array_equal(spec.peak_mz.numpy(), arrays["spec_peak_mz"])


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


def test_locked_panel_binding_accepts_only_additional_native_bond_receipts():
    from scripts.specworld.evaluate_latent_flow import _same_gate_graph_binding

    original = {"corpus": "v4", "packed_physics": {"code.npy": [1, 2, 3]}}
    expanded = original | {"packed_physics": original["packed_physics"] | {"bonds.npy": [4, 5, 6]}}
    assert _same_gate_graph_binding(original, expanded)
    assert not _same_gate_graph_binding(original, expanded | {"corpus": "other"})
    assert not _same_gate_graph_binding(original, expanded | {"packed_physics": {"code.npy": [4, 5, 6]}})
    assert not _same_gate_graph_binding(original, expanded | {"packed_physics": expanded["packed_physics"] | {
        "new-labels.npy": [1, 2, 3],
    }})
