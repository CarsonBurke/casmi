import json

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler

from casmi.action_evidence.data import sha256, write_json
from casmi.action_evidence.export_state import ExportJournal
from casmi.action_evidence.runtime import publish_training_completion
from casmi.checkpoint import save_atomic


def journal(tmp_path):
    plan = {"molecules": 3, "fragments": 2, "dimension": 4, "code": {"export": "original"}}
    state = ExportJournal(tmp_path / "frozen", plan)
    state.arrays["frozen"][0] = 1
    state.arrays["counts"][0] = 2
    state.arrays["status"][:] = 0
    state.commit([0])
    return state, plan


def test_completed_rows_resume_only_from_verified_immutable_receipts(tmp_path):
    state, plan = journal(tmp_path)
    # Recover the publication gap after payload+receipt but before flag flush.
    state.arrays["completed"][0] = False
    state.arrays["completed"].flush()
    recovered = ExportJournal(tmp_path / "frozen", plan)
    np.testing.assert_array_equal(recovered.arrays["completed"], [True, False, False])
    np.testing.assert_array_equal(recovered.arrays["frozen"][0], 1)


def test_resume_rejects_missing_previously_completed_payload(tmp_path):
    _, plan = journal(tmp_path)
    (tmp_path / "frozen/frozen.npy").unlink()
    with pytest.raises(ValueError, match="completed export payload is missing"):
        ExportJournal(tmp_path / "frozen", plan)


def test_resume_rejects_changed_rows_and_changed_producer_code(tmp_path):
    state, plan = journal(tmp_path)
    with pytest.raises(ValueError, match="immutable source plan"):
        ExportJournal(tmp_path / "frozen", {**plan, "code": {"export": "changed"}})
    state.arrays["frozen"][0, 0, 0] = 9
    state.arrays["frozen"].flush()
    with pytest.raises(ValueError, match="completed export rows changed"):
        ExportJournal(tmp_path / "frozen", plan)


def test_sampler_epoch_resume_is_independent_of_worker_rng(tmp_path):
    samples = list(range(23))
    sampler_generator = torch.Generator().manual_seed(0)
    sampler = RandomSampler(samples, generator=sampler_generator)
    first = list(sampler)
    save_atomic({"completed_epochs": 1, "sampler_rng": sampler_generator.get_state()}, tmp_path / "last.pt")
    expected = list(sampler)
    # A new DataLoader's worker seed consumption must not perturb the sampler.
    worker_generator = torch.Generator().manual_seed(1)
    torch.rand(100, generator=worker_generator)
    restored = torch.Generator()
    state = torch.load(tmp_path / "last.pt", weights_only=False)
    restored.set_state(state["sampler_rng"])
    assert state["completed_epochs"] == 1
    assert list(RandomSampler(samples, generator=restored)) == expected
    assert expected != first


def test_final_checkpoint_publication_gap_recovers_without_training(tmp_path):
    model = {"hidden": 128}
    plan = {"recipe": {"epochs": 2}, "model": model, "resume_contract": "epoch"}
    write_json(tmp_path / "plan.json", plan)
    # No model execution: test only immutable receipt and publication accounting.
    completed = {"config": model, "receipt": {"recipe": {"epochs": 2}, "model": model,
                                               "epochs": [{"epoch": 1}, {"epoch": 2}]},
                 "plan_sha256": sha256(tmp_path / "plan.json")}
    save_atomic(completed, tmp_path / "final.pt")
    publish_training_completion(tmp_path, plan, completed)
    receipt = json.loads((tmp_path / "checkpoint.json").read_text())
    assert receipt["checkpoint_sha256"] == sha256(tmp_path / "final.pt")
    assert json.loads((tmp_path / "session.json").read_text())["status"] == "complete"
    # Repeating metadata recovery is safe; it never overwrites final.pt.
    publish_training_completion(tmp_path, plan, completed)
    assert receipt == json.loads((tmp_path / "checkpoint.json").read_text())
