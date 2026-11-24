"""Exercise submission labels without executing models or contacting mlq."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from casmi.inverse.job_names import experiment_name

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "inverse_execute", ROOT / "scripts/inverse_architecture/execute.py"
)
execute = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(execute)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    snapshot = tmp_path / "code_snapshot"
    snapshot.mkdir()
    source = snapshot / "worker.py"
    source.write_text("# frozen source\n")
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}\n")
    common = tmp_path / "common_init.pt"
    common.write_bytes(b"frozen initialization")
    arms = []
    for name in ("control", "alternatives"):
        run = tmp_path / name
        run.mkdir()
        execute.write_json(run / "run_state.json", {"status": "completed", "step": 100})
        arms.append({"name": name, "run_dir": str(run), "config": str(snapshot / f"{name}.json")})
    value = {
        "id": "inverse-alternatives-5fd675342d6098f5",
        "name": "inverse-packed",
        "snapshot_root": str(snapshot),
        "python": "/frozen/python",
        "arms": arms,
        "source_hashes": {"worker.py": execute.file_digest(source)},
        "protocol_sha256": execute.file_digest(protocol),
        "common_init_sha256": execute.file_digest(common),
        "data_inputs": {},
        "memory": "6G",
    }
    path = tmp_path / "experiment.json"
    monkeypatch.setattr(sys, "argv", ["execute.py", str(path)])
    monkeypatch.setattr(execute, "checkpoint_storage_gate", lambda *_: {"passes": True})
    monkeypatch.setattr(
        execute.subprocess, "check_output", lambda *_args, **_kwargs: '{"state": "succeeded"}'
    )
    return path, value, [source, protocol, common]


@pytest.mark.parametrize("arm_index", [0, 1])
@pytest.mark.parametrize("prior_sessions", [0, 2])
@pytest.mark.parametrize("identity", ["5fd675342d6098f5", "1111111111111111"])
@pytest.mark.parametrize("label", ["inverse-packed", "inverse-alternatives"])
def test_training_submission_identifies_experiment_arm_and_next_session(
    experiment, monkeypatch, arm_index, prior_sessions, identity, label
):
    path, value, frozen = experiment
    value["id"] = f"inverse-alternatives-{identity}"
    value["name"] = label
    execute.write_json(path, value)
    frozen.append(path)
    before = {p: p.read_bytes() for p in frozen}
    arm = value["arms"][arm_index]
    state = Path(arm["run_dir"]) / "run_state.json"
    execute.write_json(state, {"status": "paused", "step": 50})
    previous = [
        {"arm": arm["name"], "session": i + 1, "job_id": 900 + i, "exit_code": 0}
        for i in range(prior_sessions)
    ]
    execute.write_json(path.parent / "training_jobs.json", {"jobs": previous})
    submitted = []

    def submit(command, **kwargs):
        assert command[:3] == ["mlq", "submit", "--json"]
        assert kwargs == {"check": True, "text": True, "capture_output": True}
        submitted.append(command)
        return SimpleNamespace(stdout='{"id": 1000}')

    def finish(job):
        assert job == 1000
        execute.write_json(state, {"status": "completed", "step": 100})
        return 0

    monkeypatch.setattr(execute.subprocess, "run", submit)
    monkeypatch.setattr(execute, "follow", finish)
    execute.main()

    [command] = submitted
    session = prior_sessions + 1
    assert command[command.index("--name") + 1] == (
        f"casmi-{label}-{arm['name']}-s{session}"
    )
    assert command[command.index("--idempotency-key") + 1] == f"{value['id']}:{arm['name']}:{session}"
    assert command[command.index("--cwd") + 1] == value["snapshot_root"]
    assert command[command.index("--time-limit") + 1] == "29m"
    assert command[command.index("--memory") + 1] == "6G"
    assert "--max-parallel-runs" not in command
    assert "--priority" not in command
    assert command[command.index("--") + 1:] == [
        value["python"], str(Path(value["snapshot_root"]) / "scripts/inverse_architecture/execute.py"),
        str(path), "--worker-config", arm["config"],
    ]
    journal = execute.read_json(path.parent / "training_jobs.json")
    assert journal["jobs"][:-1] == previous
    assert journal["jobs"][-1]["job_id"] == 1000
    assert {p: p.read_bytes() for p in frozen} == before


def test_experiment_without_memory_refuses_before_following_or_submitting(experiment, monkeypatch):
    # mlq caps and charges a job queued without --memory at its 24G default, which holds every start on the host.
    path, value, _ = experiment
    del value["memory"]
    execute.write_json(path, value)
    execute.write_json(path.parent / "training_jobs.json", {"jobs": [{"arm": "control", "session": 1, "job_id": 7}]})
    monkeypatch.setattr(execute, "follow", lambda job: pytest.fail("followed a session"))
    monkeypatch.setattr(execute.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("submitted a job"))
    with pytest.raises(SystemExit, match="declare 'memory'"):
        execute.main()


def test_resume_follows_existing_generic_named_job_without_resubmission(experiment, monkeypatch):
    path, value, _ = experiment
    execute.write_json(path, value)
    entry = {"arm": "control", "session": 1, "job_id": 13588}
    journal_path = path.parent / "training_jobs.json"
    execute.write_json(journal_path, {"jobs": [entry]})
    followed = []
    monkeypatch.setattr(execute, "follow", lambda job: followed.append(job) or 0)
    monkeypatch.setattr(
        execute.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("resubmitted existing job")
    )

    execute.main()

    assert followed == [13588]
    [resumed] = execute.read_json(journal_path)["jobs"]
    assert resumed == entry | {"exit_code": 0, "terminal": {"state": "succeeded"}}


@pytest.mark.parametrize("invalid", ["", " ", "Inverse-packed", "inverse_packed", "a/b", "a--b", "a-", "-a"])
def test_invalid_readable_name_is_rejected_without_sanitizing(invalid):
    with pytest.raises(ValueError, match="experiment name"):
        experiment_name(invalid)


def test_unnamed_manifest_is_preserved_without_creating_submission_journal(experiment):
    path, value, _ = experiment
    del value['name']
    execute.write_json(path, value)
    original = path.read_bytes()
    with pytest.raises(SystemExit, match="new named freeze"):
        execute.main()
    assert path.read_bytes() == original
    assert not (path.parent / 'training_jobs.json').exists()
