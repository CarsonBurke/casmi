"""Trainer control-flow contracts, without running a model on CPU."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.autocull import AutoCullHook, MetricSpec
from casmi.forward.train import (
    Progress,
    after_update,
    evaluates,
    make_loader,
    physical_updates,
    preserve_rng,
    publish_run_state,
    resume_record,
    terminal_checkpoint_status,
)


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
    skip = 0

    def batches(self):
        return []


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
    ({"step": 11, "batches": 9}, None),  # overflow parts are physical updates, not schedule
    ({"step": 12, "batches": 10}, "completed"),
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


class Epochs:
    """A loader over fixed epochs of planned batches, each a list of its parts; it reads the sampler's epoch and
    skip when iterated, as `make_loader`'s workers do."""

    def __init__(self, sampler, epochs):
        self.sampler, self.epochs = sampler, epochs

    def __iter__(self):
        batches = self.epochs[self.sampler.epoch]
        return iter([{"index": i, "parts": parts} for i, parts in enumerate(batches)][self.sampler.skip:])


def schedule(epochs, total, progress=None, epoch=0, stop=None):
    """(part, position, completes) of each update, and the final progress."""
    sampler = SimpleNamespace(epoch=epoch, skip=0)
    progress = progress or Progress()
    out = []
    for update in physical_updates(Epochs(sampler, epochs), sampler, progress, total):
        out.append(update)
        if len(out) == stop:
            break
    return out, progress, sampler


def test_overflowing_batches_train_whole_within_the_planned_schedule():
    # The audit's example: two planned batches, the first overflowing into two parts. Counting physical updates
    # against the planned total trained only the first batch.
    updates, progress, _ = schedule([[["a1", "a2"], ["b"]]], total=2)
    assert updates == [("a1", 0.0, False), ("a2", 0.5, True), ("b", 1.0, True)]
    assert (progress.step, progress.batches) == (3, 2)


def test_schedule_crosses_epochs_and_stops_at_its_planned_batches():
    epochs = [[["a"], ["b1", "b2", "b3"]], [["c"], ["d"]], [["e"]]]
    updates, progress, sampler = schedule(epochs, total=3)
    assert [(p, round(x, 3)) for p, x, _ in updates] == [("a", 0), ("b1", 1), ("b2", 1.333), ("b3", 1.667), ("c", 2)]
    assert (progress.step, progress.batches, progress.in_epoch, progress.in_part, sampler.epoch) == (5, 3, 1, 0, 1)


@pytest.mark.parametrize("stop", range(1, 6))
def test_resuming_anywhere_continues_the_same_updates(stop):
    epochs = [[["a"], ["b1", "b2", "b3"]], [["c"], ["d1", "d2"]]]
    whole, final, _ = schedule(epochs, total=4)
    head, progress, sampler = schedule(epochs, total=4, stop=stop)
    resumed = Progress(**vars(progress))  # what the checkpoint after update `stop` holds
    tail, end, _ = schedule(epochs, total=4, progress=resumed, epoch=sampler.epoch)
    assert head + tail == whole
    assert end == final


def test_evaluations_follow_whole_planned_batches():
    # Every second planned batch of five, and the last; never after a part that leaves its batch unfinished (c1),
    # though the batch count is then still that of the last evaluation.
    epochs = [[["a"], ["b"], ["c1", "c2"], ["d1", "d2", "d3"], ["e"]]]
    sampler, progress = SimpleNamespace(epoch=0, skip=0), Progress()
    evaluated = [(part, progress.batches) for part, _, completes in physical_updates(Epochs(sampler, epochs), sampler, progress, 5)
                 if evaluates(progress, completes, 2, 5)]
    assert evaluated == [("b", 2), ("d3", 4), ("e", 5)]


@pytest.mark.parametrize("batches,evaluated,culled,session_due,expected", [
    (3, False, False, False, ("running", False)),  # the checkpointer saves when it is due
    (3, True, False, False, ("running", True)),  # every evaluation saves
    (3, True, True, False, ("culled", True)),
    (10, True, True, False, ("culled", True)),  # an evaluation's cull outranks the end of the schedule
    (10, True, False, False, ("completed", True)),
    (10, False, False, True, ("completed", True)),  # a finished run is not paused
    (3, False, False, True, ("paused", True)),
    (3, True, True, True, ("culled", True)),
])
def test_status_after_an_update(batches, evaluated, culled, session_due, expected):
    progress = Progress(step=batches + 2, batches=batches)
    assert after_update("running", progress, 10, evaluated=evaluated, culled=culled, session_due=session_due) == expected


def test_last_checkpoint_holds_everything_a_session_resumes_from(monkeypatch):
    from casmi.forward.data import BatchShape
    from casmi.forward.train import TrainConfig

    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)  # CPU-only test
    model = torch.nn.Linear(2, 2)
    progress = Progress(step=7, batches=5, in_epoch=2, in_part=1)
    hook = SimpleNamespace(state_dict=lambda: {"culled": False})
    record = resume_record(model, [torch.optim.SGD(model.parameters(), lr=0.1)], hook, None, progress,
                           SimpleNamespace(epoch=3), 0.5, "running", "val_ll", [{"step": 6}], TrainConfig(),
                           BatchShape(*range(1, 13)), {"held_out": "h"})
    before = {"model", "opt", "hook", "ema", "step", "best", "epoch", "in_epoch", "in_part", "rng_cpu", "rng_cuda",
              "rng_numpy", "rng_python", "status", "selection_metric", "evaluations", "config", "shape"}  # 1b6e2a1
    assert set(record) == before | {"batches", "split_binding"}
    # What `main` resumes from it.
    assert Progress(record["step"], record["batches"], record["in_epoch"], record["in_part"]) == progress
    assert (record["epoch"], record["best"], record["split_binding"]) == (3, 0.5, {"held_out": "h"})
