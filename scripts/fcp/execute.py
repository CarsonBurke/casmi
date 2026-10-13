"""Advance the matched experiment after successful full-model feasibility jobs.

Run outside mlq: this coordinator owns no compute lease. Every scoring, training
and summary job is submitted through mlq. No submission or deployment is performed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COSTS = ("resident_copy_and_replay_ms_median", "resident_copy_and_replay_ms_p95",
         "resident_wall_ms_per_step", "ranking_steady_raw_seconds", "ranking_steady_ema_seconds")
FINITE = ("finite_parameters", "finite_gradients", "resident_finite_parameters",
          "resident_finite_gradients", "resident_finite_validation_ll")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def runner_api():
    spec = importlib.util.spec_from_file_location("fcp_session_runner", ROOT / "scripts/run_fragment_pooling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def feasibility(control: dict, query: dict) -> dict:
    """Fail closed on missing/nonfinite diagnostics; preserve each independent cost contrast."""
    for arm, profile in (("control", control), ("query", query)):
        if profile["arm"] != arm or profile["mode"] != "train":
            raise ValueError(f"wrong full-model profile for {arm}")
        for name in FINITE:
            if profile.get(name) is not True:
                raise ValueError(f"{arm} did not pass {name}")
    for key in ("shape", "source_hashes", "benchmark_sha256", "ranking_manifest_sha256", "gpu_name",
                "held_parts", "held_spectra", "held_molecules", "data_inputs", "runtime_versions"):
        if control[key] != query[key]:
            raise ValueError(f"unmatched profile inputs: {key}")
    configurations = []
    for arm, profile in (("control", control), ("query", query)):
        cfg = json.loads(json.dumps(profile["config"]))
        if cfg["model"].pop("fragment_query_pooling") != (arm == "query"):
            raise ValueError(f"wrong pooling treatment in {arm}")
        configurations.append(cfg)
    if configurations[0] != configurations[1]:
        raise ValueError("full-model profile recipes differ beyond treatment")
    costs = {}
    for name in COSTS:
        before, after = control[name], query[name]
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (before, after)):
            raise ValueError(f"invalid profile cost: {name}")
        costs[name] = {"control": before, "query": after, "ratio": after / before, "passes": after / before <= 1.5}
    return {"passes": all(value["passes"] for value in costs.values()), "costs": costs,
            "finite_checks": list(FINITE), "cost_limit": 1.5,
            "scope": "full-model compute feasibility; no quality evidence"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-job", type=int, required=True)
    parser.add_argument("--query-job", type=int, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/fcp")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "execute.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This experiment already has an execution coordinator") from None
    state_path = out / "execute_state.json"
    state = read(state_path) if state_path.exists() else {"jobs": {}}
    api = runner_api()

    def phase(status: str, **values):
        if status != "failed":
            state.pop("error", None)
        state.update(status=status, **values)
        write(state_path, state)

    def wait_success(job: int):
        code = api.follow(job)
        if code != 0:
            raise RuntimeError(f"job {job} failed with exit code {code}")

    try:
        phase("waiting_for_feasibility", control_job=args.control_job, query_job=args.query_job)
        for job in (args.control_job, args.query_job):
            wait_success(job)
        control_path, query_path = out / "profile_model_control.json", out / "profile_model_query.json"
        control, query = read(control_path), read(query_path)
        gate = feasibility(control, query)
        protocol = out / "protocol.json"
        if control["ranking_manifest_sha256"] != digest(protocol):
            raise ValueError("profile used a different frozen candidate protocol")
        tested = out / "feasibility_snapshot"
        for relative, expected in control["source_hashes"].items():
            if digest(tested / relative) != expected:
                raise ValueError(f"tested execution source changed: {relative}")
        if digest(tested / "benchmark_forward_model.py") != control["benchmark_sha256"]:
            raise ValueError("tested benchmark changed")
        api.verify_data_inputs(tested, control["data_inputs"])
        gate.update({"data_inputs": control["data_inputs"], "runtime_versions": control["runtime_versions"],
                     "profile_jobs": {"control": args.control_job, "query": args.query_job},
                     "inputs": {"control": {"path": str(control_path), "sha256": digest(control_path)},
                                "query": {"path": str(query_path), "sha256": digest(query_path)}},
                     "source_hashes": control["source_hashes"],
                     "benchmark_sha256": control["benchmark_sha256"],
                     "protocol_sha256": digest(protocol)})
        write(out / "feasibility.json", gate)
        if not gate["passes"]:
            phase("feasibility_does_not_pass", feasibility_gate=gate)
            return
        phase("freezing", feasibility_gate=gate)
        experiment_path = out / "experiment.json"
        if not experiment_path.exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/fcp/freeze.py"), "--out", str(out)], check=True)
        experiment = read(experiment_path)
        if experiment["feasibility_sha256"] != digest(out / "feasibility.json"):
            raise ValueError("existing experiment was frozen against different feasibility evidence")
        snapshot = Path(experiment["snapshot_root"])
        for relative, expected in experiment["source_hashes"].items():
            if digest(snapshot / relative) != expected:
                raise ValueError(f"frozen execution source changed: {relative}")
        if experiment["protocol_sha256"] != digest(protocol):
            raise ValueError("frozen execution protocol changed")
        phase("training", experiment_id=experiment["id"])
        subprocess.run([experiment["python"], str(snapshot / "scripts/run_fragment_pooling.py"),
                        str(experiment_path)], check=True)

        def queued(stage: str, arguments: list[str]):
            if stage not in state["jobs"]:
                command = ["mlq", "submit", "--json", "--name", f"fcp-{stage}",
                           "--idempotency-key", f"{experiment['id']}:{stage}",
                           "--max-parallel-runs", "1", "--time-limit", "29m", "--cwd", str(snapshot),
                           "--env", f"PYTHONPATH={snapshot / 'src'}", "--env", "POLARS_MAX_THREADS=8",
                           "--env", "OMP_NUM_THREADS=4", "--env", "PYTHONDONTWRITEBYTECODE=1",
                           "--", experiment["python"], *arguments]
                response = subprocess.run(command, check=True, text=True, capture_output=True)
                state["jobs"][stage] = {"job_id": api.job_id(json.loads(response.stdout))}
                write(state_path, state)
            entry = state["jobs"][stage]
            if "exit_code" not in entry:
                entry["exit_code"] = api.follow(entry["job_id"])
                write(state_path, state)
            if entry["exit_code"] != 0:
                raise RuntimeError(f"{stage} job {entry['job_id']} failed: {entry['exit_code']}")

        phase("scoring_selected_checkpoints")
        exports = {}
        for arm in experiment["arms"]:
            name = "control" if arm["name"] == "fcp_ctl" else "query"
            folder = out / f"{name}_best"
            exports[name] = folder
            checkpoint = Path(arm["run_dir"]) / "best.pt"
            if not checkpoint.exists():
                raise ValueError(f"selected checkpoint missing: {checkpoint}")
            queued(f"{name}-selected", ["-m", "casmi.forward.ranking", "--manifest", str(protocol),
                                       "--ckpt", str(checkpoint), "--out", str(folder)])
        phase("summarizing_development")
        comparison_dir = out / "development_comparison"
        queued("development-summary", [str(snapshot / "scripts/fcp/summarize.py"),
                                       "--control", str(exports["control"]), "--query", str(exports["query"]),
                                       "--out", str(comparison_dir)])
        comparison = read(comparison_dir / "comparison.json")
        continuation = comparison["continuation_gate"]
        phase("outer_evaluation_required" if continuation["passes"] else "development_done",
              continuation_gate=continuation, comparison=str(comparison_dir / "comparison.json"),
              limitations="Checkpoint-selected development evidence; no outer/W1/deployment conclusion")
    except Exception as error:
        phase("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
