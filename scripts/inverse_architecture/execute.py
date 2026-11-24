"""Run matched inverse-alternative training as serialized, resumable mlq sessions.

The experiment JSON must point to immutable source/config snapshots. This process
only orchestrates jobs; all model execution happens inside mlq leases.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path

from casmi.inverse.job_names import experiment_name
from casmi.inverse.provenance import checkpoint_storage_gate, file_digest, verify_data_inputs


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def job_id(response: dict) -> int:
    if "id" in response:
        return int(response["id"])
    if "jobId" in response:
        return int(response["jobId"])
    if "job" in response:
        return job_id(response["job"])
    raise ValueError(f"unrecognized mlq submit result: {response}")


def record_terminal(entry: dict) -> None:
    entry['terminal'] = json.loads(subprocess.check_output(
        ['mlq', 'show', str(entry['job_id']), '--json'], text=True))


def follow(job: int) -> int:
    while True:
        outcome = subprocess.run([
            "mlq", "follow", str(job), "--timeout", "45s", "--no-hooks", "--no-checks",
        ], check=False)
        if outcome.returncode != 124:
            return outcome.returncode
        record = json.loads(subprocess.check_output(["mlq", "show", str(job), "--json"], text=True))
        if record["state"] in {"succeeded", "failed", "cancelled", "canceled", "skipped"}:
            attempts = record.get("attempts", [])
            code = attempts[-1].get("exitCode") if attempts else None
            return int(code) if code is not None else (0 if record["state"] == "succeeded" else 124)




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--worker-config", type=Path, help="queued worker: check disk immediately before full training")
    args = parser.parse_args()
    experiment = read_json(args.experiment.resolve())
    if args.worker_config is not None:
        if args.worker_config.resolve() not in {Path(arm['config']).resolve() for arm in experiment['arms']}:
            raise SystemExit('worker configuration is not a frozen experiment arm')
        repository = (Path(experiment['snapshot_root']) / 'runs').resolve().parent
        storage = checkpoint_storage_gate(repository, [Path(arm['run_dir']) for arm in experiment['arms']])
        if not storage['passes']:
            print(json.dumps({'status': 'awaiting_checkpoint_storage', 'storage_gate': storage}), flush=True)
            raise SystemExit(4)
        raise SystemExit(subprocess.run([experiment['python'], '-m', 'casmi.inverse.train',
                                        '--config', str(args.worker_config)], check=False).returncode)
    if 'name' not in experiment:
        raise SystemExit('experiment has no readable name; create a new named freeze, preserving existing snapshots')
    label = experiment_name(experiment['name'])
    journal_path = args.experiment.resolve().parent / "training_jobs.json"
    lock = journal_path.with_suffix(".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This experiment already has an active orchestrator") from None
    journal = read_json(journal_path) if journal_path.exists() else {"jobs": []}
    snapshot = Path(experiment["snapshot_root"])
    python = experiment["python"]
    arms = experiment["arms"]

    def verify_snapshot() -> None:
        if file_digest(args.experiment.resolve().parent / "common_init.pt") != experiment["common_init_sha256"]:
            raise SystemExit("Frozen common initialization changed")
        verify_data_inputs(snapshot, experiment["data_inputs"])
        for relative, expected in experiment["source_hashes"].items():
            if hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Frozen execution file changed: {relative}")
        protocol = args.experiment.resolve().parent / "protocol.json"
        if hashlib.sha256(protocol.read_bytes()).hexdigest() != experiment["protocol_sha256"]:
            raise SystemExit("Frozen candidate protocol changed")

    if file_digest(args.experiment.resolve().parent / "common_init.pt") != experiment["common_init_sha256"]:
        raise SystemExit("Frozen common initialization changed")
    verify_snapshot()
    memory = declared(experiment, "the experiment")  # refused before following a session, not at the next submit

    # An interrupted orchestrator resumes its already-submitted session rather
    # than submitting a second process against the same checkpoint.
    pending = [entry for entry in journal["jobs"] if "exit_code" not in entry]
    for entry in pending:
        entry["exit_code"] = follow(entry["job_id"])
        record_terminal(entry)
        write_json(journal_path, journal)
        if entry['exit_code'] == 4:
            journal['status'] = 'awaiting_checkpoint_storage'
            write_json(journal_path, journal)
            return
        if entry["exit_code"] not in (0, 3):
            raise SystemExit(f"session {entry['job_id']} failed: {entry['exit_code']}")

    while True:
        unfinished = []
        for arm in arms:
            state_path = Path(arm["run_dir"]) / "run_state.json"
            state = read_json(state_path) if state_path.exists() else {"status": "new"}
            if state["status"] not in {"completed", "culled"}:
                unfinished.append(arm)
        if not unfinished:
            print("Matched inverse training finished; inspect selected checkpoints and development gate.", flush=True)
            return

        for arm in unfinished:
            before_state_path = Path(arm["run_dir"]) / "run_state.json"
            before_step = read_json(before_state_path).get("step", 0) if before_state_path.exists() else 0
            verify_snapshot()
            storage = checkpoint_storage_gate((snapshot / 'runs').resolve().parent,
                                              [Path(item['run_dir']) for item in arms])
            journal['storage_gate'] = storage
            journal['status'] = 'running' if storage['passes'] else 'awaiting_checkpoint_storage'
            write_json(journal_path, journal)
            if not storage['passes']:
                print(json.dumps({'status': journal['status'], 'storage_gate': storage}), flush=True)
                return
            sessions = sum(entry["arm"] == arm["name"] for entry in journal["jobs"])
            command = [
                "mlq", "submit", "--json", "--memory", memory,
                "--name", f"casmi-{label}-{arm['name']}-s{sessions + 1}",
                "--idempotency-key", f"{experiment['id']}:{arm['name']}:{sessions + 1}",
                "--cpus", "4", "--time-limit", "29m", "--cwd", str(snapshot),
                "--env", f"PYTHONPATH={snapshot / 'src'}",
                "--env", "POLARS_MAX_THREADS=4", "--env", "OMP_NUM_THREADS=4",
                "--env", "PYTHONDONTWRITEBYTECODE=1",
                "--", python, str(snapshot / "scripts/inverse_architecture/execute.py"),
                str(args.experiment.resolve()), "--worker-config", arm["config"],
            ]
            response = subprocess.run(command, check=True, text=True, capture_output=True)
            submitted = job_id(json.loads(response.stdout))
            entry = {"arm": arm["name"], "session": sessions + 1, "job_id": submitted}
            journal["jobs"].append(entry)
            write_json(journal_path, journal)
            print(json.dumps(entry), flush=True)
            entry["exit_code"] = follow(submitted)
            record_terminal(entry)
            write_json(journal_path, journal)
            if entry['exit_code'] == 4:
                journal['status'] = 'awaiting_checkpoint_storage'
                write_json(journal_path, journal)
                return
            if entry["exit_code"] not in (0, 3):
                raise SystemExit(f"session {submitted} failed: {entry['exit_code']}")
            state = read_json(Path(arm["run_dir"]) / "run_state.json")
            print(json.dumps({"arm": arm["name"], **state}), flush=True)
            if state["status"] == "paused" and state["step"] <= before_step:
                raise SystemExit("Training session made no progress; inspect startup/evaluation budget before retry")
            if state["status"] not in {"paused", "completed", "culled"}:
                raise SystemExit(f"session {submitted} ended without a safe checkpoint boundary")


if __name__ == "__main__":
    main()
