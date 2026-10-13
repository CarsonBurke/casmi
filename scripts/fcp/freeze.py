"""Freeze executing source and accepted configs for the matched pooling experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/fcp")
    args = parser.parse_args()
    out = args.out.resolve()
    snapshot = out / "code_snapshot"
    if snapshot.exists():
        raise SystemExit(f"Snapshot already exists: {snapshot}; preserve the existing experiment")
    protocol = out / "protocol.json"
    prepared = json.loads(protocol.read_text())
    if prepared["status"] != "ready" or not prepared.get("freeze_validation", {}).get("exact_filtered_w1_order_verified"):
        raise SystemExit("Preparation audit and candidate-order validation must be complete before freezing")
    from execute import feasibility, runner_api

    gate = json.loads((out / "feasibility.json").read_text())
    if gate.get("passes") is not True or gate["protocol_sha256"] != digest(protocol):
        raise SystemExit("Successful feasibility on this exact protocol is required")
    profiles = {}
    for arm in ("control", "query"):
        entry = gate["inputs"][arm]
        path = out / f"profile_model_{arm}.json"
        if Path(entry["path"]).resolve() != path.resolve() or digest(path) != entry["sha256"]:
            raise SystemExit(f"Feasibility profile changed: {arm}")
        profiles[arm] = json.loads(path.read_text())
    if not feasibility(profiles["control"], profiles["query"])["passes"]:
        raise SystemExit("Recomputed full-model feasibility gate does not pass")
    tested = out / "feasibility_snapshot"
    if gate["source_hashes"] != profiles["control"]["source_hashes"]:
        raise SystemExit("Feasibility source provenance differs")
    for relative, expected in gate["source_hashes"].items():
        if digest(tested / relative) != expected:
            raise SystemExit(f"Tested source changed: {relative}")
    if digest(tested / "benchmark_forward_model.py") != gate["benchmark_sha256"]:
        raise SystemExit("Tested benchmark changed")
    if gate["data_inputs"] != profiles["control"]["data_inputs"] or gate["runtime_versions"] != profiles["control"]["runtime_versions"]:
        raise SystemExit("Feasibility training-input or runtime provenance differs")
    runner_api().verify_data_inputs(tested, gate["data_inputs"])
    snapshot.mkdir()
    tested = out / "feasibility_snapshot"
    shutil.copytree(tested / "src", snapshot / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(tested / "scripts", snapshot / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for directory in ("data", "runs"):
        (snapshot / directory).symlink_to(ROOT / directory, target_is_directory=True)
    configs = snapshot / "configs"
    configs.mkdir()
    arms = []
    matched = []
    for name in ("fcp_ctl", "fcp_query"):
        config = configs / f"{name}.json"
        source = out / f"{name}.json"
        values = json.loads(source.read_text())
        if "shape" in values or values["epochs"] != 30:
            raise ValueError("Require the complete accepted training recipe")
        if values["model"]["fragment_query_pooling"] != (name == "fcp_query"):
            raise ValueError(f"Wrong mechanism in {name}")
        profiled = profiles["control" if name == "fcp_ctl" else "query"]["config"]
        operational = {"run_dir", "session_minutes", "checkpoint_minutes", "workers", "ranking_manifest",
                       "retain_eval_snapshots", "cull_warmup", "cull_patience", "cull_min_delta", "ranking_cull_min_delta"}
        for key, value in values.items():
            if key in operational:
                continue
            if key == "model":
                if any(profiled[key].get(k) != v for k, v in value.items()):
                    raise ValueError(f"Unprofiled model configuration in {name}")
            elif profiled.get(key) != value:
                raise ValueError(f"Unprofiled training configuration in {name}: {key}")
        normalized = json.loads(json.dumps(values))
        normalized.pop("run_dir")
        normalized["model"].pop("fragment_query_pooling")
        matched.append(normalized)
        config.write_bytes(source.read_bytes())
        arms.append({"name": name, "config": str(config), "run_dir": str(ROOT / values["run_dir"])})
    if matched[0] != matched[1]:
        raise ValueError("Arms must differ only in pooling mechanism and output directory")
    manifest = {str(path.relative_to(snapshot)): digest(path)
                for directory in (snapshot / "src", snapshot / "scripts", configs)
                for path in sorted(directory.rglob("*")) if path.is_file()}
    experiment = {
        "id": "fragment-query-pooling-20261009-" + hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode() + protocol.read_bytes() + str(out).encode()
        ).hexdigest()[:16],
        "snapshot_root": str(snapshot), "python": str(ROOT / ".venv/bin/python"),
        "checkout_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": manifest, "protocol_sha256": digest(protocol), "arms": arms,
        "feasibility_sha256": digest(out / "feasibility.json"),
        "data_inputs": gate["data_inputs"], "runtime_versions": gate["runtime_versions"],
    }
    (out / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    print(json.dumps({"snapshot": str(snapshot), "files": len(manifest), "arms": arms}), flush=True)


if __name__ == "__main__":
    main()
