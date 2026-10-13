"""Trainer control-flow contracts, without running a model on CPU."""

import json
import random

import numpy as np
import pytest
import torch

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.forward.train import make_loader, preserve_rng, publish_run_state, terminal_checkpoint_status


def _draws():
    return torch.rand(5), np.random.random(5), random.random()


def test_evaluation_randomness_cannot_perturb_training_even_when_it_fails():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    before = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    with pytest.raises(RuntimeError), preserve_rng():
        _draws()
        raise RuntimeError("evaluation failed")
    actual = _draws()
    torch.set_rng_state(before[0])
    np.random.set_state(before[1])
    random.setstate(before[2])
    expected = _draws()
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2]


class EmptySampler:
    seed = 7

    def __iter__(self):
        return iter(())


def test_recreated_session_loader_does_not_consume_training_rng():
    torch.manual_seed(7)
    before = torch.get_rng_state().clone()
    for _ in range(2):
        loader = make_loader(EmptySampler(), None, None, workers=0)
        assert list(loader) == []
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("state,expected", [
    ({"step": 4}, None),
    ({"step": 10}, "completed"),
    ({"step": 4, "status": "completed"}, "completed"),
    ({"step": 4, "status": "culled"}, "culled"),
    ({"step": 4, "hook": {"culled": True}}, "culled"),
])
def test_terminal_session_cannot_restart(state, expected):
    assert terminal_checkpoint_status(state, 10) == expected


def test_ranking_plateau_resume_preserves_raw_and_ema_patience():
    specs = {k: MetricSpec("max", .003) for k in ("ranking_macro_mrr25", "ema_ranking_macro_mrr25")}
    uninterrupted = AutoCullHook(specs, warmup_evaluations=2, patience_evaluations=3)
    prefix = [(.3, .31), (.32, .33), (.321, .331)]
    for raw, ema in prefix:
        uninterrupted(ranking_macro_mrr25=raw, ema_ranking_macro_mrr25=ema)
    resumed = AutoCullHook(specs, warmup_evaluations=2, patience_evaluations=3)
    resumed.load_state_dict(uninterrupted.state_dict())
    # EMA improvement resets patience even when raw weights plateau.
    for raw, ema in [(.322, .34), (.322, .341), (.322, .342), (.322, .342)]:
        args = dict(ranking_macro_mrr25=raw, ema_ranking_macro_mrr25=ema)
        assert resumed(**args) == uninterrupted(**args)
    assert resumed.state_dict()["culled"]


@pytest.mark.parametrize("terminal", ["completed", "culled"])
def test_terminal_resume_repairs_stale_metadata_after_checkpoint_rename(tmp_path, terminal):
    # Simulate termination after terminal last.pt succeeds but before publishing metadata.
    metadata = tmp_path / "run_state.json"
    metadata.write_text(json.dumps({"status": "paused", "step": 4}))
    checkpoint = {"status": terminal, "step": 10, "epoch": 2, "in_epoch": 3, "in_part": 1,
                  "best": .4, "selection_metric": "ranking_macro_mrr25", "evaluations": [{"step": 5}]}
    recovered = terminal_checkpoint_status(checkpoint, 10)
    publish_run_state(tmp_path, checkpoint, 10, "val_ll", status=recovered)
    state = json.loads(metadata.read_text())
    assert state["status"] == terminal
    assert state["step"] == 10
    assert state["selection_metric"] == "ranking_macro_mrr25"
    assert state["in_part"] == 1
    assert state["evaluations"] == 1
    assert not metadata.with_suffix(".json.tmp").exists()
