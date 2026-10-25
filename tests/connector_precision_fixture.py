"""Synthetic source-bound packets for CPU verifier tests, never scientific evidence.

Only the historical hash registries are replaced inside the test subprocess.
The production CLI, source checks, parent lineage/audit, array replay and installed
Inductor policy API all run unchanged. No model or historical output is copied.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np


def build_packet(tmp_path, trial, parent, diagnostics):
    packet = tmp_path / "synthetic-packet-NOT-SCIENTIFIC-EVIDENCE"
    packet.mkdir()
    out = packet / "parent-output"
    out.mkdir()

    def ref(path):
        return {"path": str(path), "sha256": trial.sha(path)}

    def write(name, value):
        path = packet / name
        path.write_text(json.dumps(value, sort_keys=True))
        return ref(path)

    def artifact(name, arrays):
        values, metadata = {}, {}
        for key, array in arrays.items():
            array = np.ascontiguousarray(array)
            raw = array.view(np.uint8)
            values[key], values["native_bytes__" + key] = array, raw
            metadata[key] = {
                "native_dtype": "torch." + str(array.dtype), "shape": list(array.shape),
                "native_bytes_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "values_sha256": hashlib.sha256(array.tobytes()).hexdigest(), "values_dtype": str(array.dtype),
                "source_strides": [s // array.itemsize for s in array.strides],
                "source_storage_offset": 0, "source_contiguous": True,
            }
        path = out / (name + ".npz")
        np.savez_compressed(path, **values)
        return {"path": path.name, "sha256": trial.sha(path), "tensors": metadata}

    # Exact declared input geometry, generated zeros rather than model exports.
    dtypes = {"torch.float32": np.float32, "torch.int64": np.int64, "torch.bool": np.bool_}
    condition = {name: np.zeros(shape, dtypes[dtype]) for name, (dtype, shape) in trial.INPUTS.items()}
    features = {key: condition[key] for key in ("u", "raw_condition", "peak_states", "peak_mask")}
    packed = {"tok_mz": np.array([[3, 7]], np.float64), "tok_spec": np.array([[0, 1]], np.int16)}
    artifacts = {"features": artifact("features", features), "packed": artifact("packed", packed),
                 "condition_inputs": artifact("condition_inputs", condition)}
    for route in parent.ROUTES:
        artifacts["unmodified_" + route] = artifact("unmodified_" + route,
            {"memory": np.ones((2, 2), np.float32), "mask": np.ones((2, 2), bool)})
        stages = {name: np.zeros((2, 2), np.float32) if name == "offsets" else np.ones((2, 2), np.float32)
                  for name in parent.STAGES}
        stages["mask"] = np.ones((2, 2), bool)
        artifacts["probe_" + route] = artifact("probe_" + route, stages)
    params = {arm: {"parameter_hashes": {"synthetic_weight": "not-a-model"}, "training": True,
                   "generator_training": False, "zero_head": {"weight": parent.array_stats(np.zeros(2))}}
              for arm in ("direct", "pooled")}
    parameter_path = out / "parameter_audit.json"
    parameter_path.write_text(json.dumps(params))
    feature_hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in features.items()}
    payload = {"artifacts": artifacts, "original_feature_hashes": feature_hashes,
               "packed_input_hashes": {name: hashlib.sha256(value.tobytes()).hexdigest()
                                       for name, value in packed.items()},
               "parameter_audit_sha256": trial.sha(parameter_path)}
    unmodified = {"artifacts": {name: value for name, value in artifacts.items() if not name.startswith("probe_")}}
    unmodified["readout"] = parent.replay_unmodified(out, artifacts, feature_hashes, diagnostics)
    unmodified_path = out / "unmodified-audit.json"
    unmodified_path.write_text(json.dumps(unmodified))

    parent_source, diagnostics_source = ref(Path(parent.__file__)), ref(Path(diagnostics.__file__))
    # These bound files are deliberately inert; qualification never loads models,
    # planners, checkpoints or generated kernels.
    inert = {}
    for name in ("original_runtime", "model", "planner", "generator_checkpoint", "inverse_checkpoint",
                 "inductor_config", "inductor_triton"):
        path = packet / (name + ".synthetic.txt")
        path.write_text("Synthetic unit fixture; no executable model or historical evidence: " + name)
        inert[name] = ref(path)
    plan = write("plan.json", {"sources": {"consumer": inert["planner"],
                 "generator_checkpoint": inert["generator_checkpoint"], "inverse_checkpoint": inert["inverse_checkpoint"]},
                 "roles": {"train": list(range(64))}, "queries": [{"qid": i} for i in range(64)]})
    environment = {"python": platform.python_version(), "packages": {}}
    lineage = write("lineage.json", {"environment": environment,
                    "sources": {"model": {"runtime_sources": {}, "runtime_root": "unused"}}})
    original_request = write("original-request.json", {"plan": plan, "parent_request": lineage,
                             "sources": {"runtime": inert["original_runtime"], "model": inert["model"],
                                         "planner": inert["planner"]}})
    original_authority = write("original-authority.json", {"queued_job_id": 14095,
        "execution_request_file_sha256": original_request["sha256"], "consumer_sha256": inert["original_runtime"]["sha256"],
        "plan_file_sha256": plan["sha256"], "total_wall_cap_seconds": 1500,
        "external_group_guard_seconds": 1490, "max_attempts": 1})
    terminal = write("original-terminal.json", {"id": 14095, "state": "failed", "attemptCount": 1,
                                              "attempts": [{"id": 11264, "exitCode": 1}]})
    feature_audit = write("feature-audit.json", [{"start_qid": i, "queries": 64, "feature_bytes_sha256": feature_hashes}
                                               for i in range(0, 1408, 64)])
    parent_sources = {"consumer": parent_source, "original_runtime": inert["original_runtime"], "model": inert["model"],
        "diagnostics": diagnostics_source, "planner": inert["planner"], "plan": plan,
        "original_request": original_request, "parent_request": lineage, "original_authority": original_authority,
        "terminal": terminal, "feature_audit": feature_audit}
    parent_request = write("parent-request.json", {"schema": parent.SCHEMA, "protocol": parent.protocol(),
                           "sources": parent_sources, "environment": environment})
    parent_authority = write("parent-authority.json", {"execution_request_file_sha256": parent_request["sha256"],
        "plan_file_sha256": plan["sha256"], "consumer_sha256": parent_source["sha256"], "queued_job_id": 14112,
        **{key: value for key, value in parent.protocol()["budget"].items()
           if key not in ("startup_failures_count", "retry_or_budget_reset")},
        "execution_authorized": True, "group_guard_admitted": True})
    payload["receipt"] = {"status": "complete_numerical_diagnostic", "queued_job_id": 14112,
        "calls": ["inverse"] + ["unmodified_" + route for route in parent.ROUTES] + ["probe_" + route for route in parent.ROUTES],
        "request_file_sha256": parent_request["sha256"], "source_bindings": parent_sources, "protocol": parent.protocol(),
        "qids": list(range(64)), "environment": environment, "runtime_inventory_sha256": parent.digest({}),
        "checkpoint_bindings": {key: inert[key] for key in ("inverse_checkpoint", "generator_checkpoint")},
        "packed_input_hashes": payload["packed_input_hashes"], "parameter_audit_sha256": payload["parameter_audit_sha256"],
        "unmodified_audit_sha256": trial.sha(unmodified_path), "elapsed_seconds": 1,
        "fallback": "forbidden", "no_model_training": True, "byteorder": sys.byteorder, "authority_source": parent_authority}
    payload["readout"] = parent.replay(out, payload, diagnostics)
    bundle_path = out / "diagnostic_bundle.json"
    bundle_path.write_text(json.dumps(payload))
    completed = write("parent-terminal.json", {"id": 14112, "state": "succeeded", "attemptCount": 1,
                                              "attempts": [{"exitCode": 0}]})
    consumer = packet / "consumer.py"
    consumer.write_bytes(Path(trial.__file__).read_bytes())
    sources = {"consumer": ref(consumer), "parent_consumer": parent_source, "parent_request": parent_request,
        "parent_bundle": ref(bundle_path), "parent_terminal": completed, "parent_authority": parent_authority,
        "parent_parameter_audit": ref(parameter_path), "model": inert["model"], "diagnostics": diagnostics_source,
        "generator_checkpoint": inert["generator_checkpoint"], "inductor_config": inert["inductor_config"],
        "inductor_triton": inert["inductor_triton"]}
    request = write("request.json", {"schema": trial.SCHEMA, "protocol": trial.protocol(), "sources": sources,
                                    "synthetic_unit_fixture_NOT_scientific_evidence": True})
    authority = write("synthetic-authority-NOT-A-JOB.json", {"execution_request_file_sha256": request["sha256"],
        "plan_file_sha256": trial.PLAN_SHA, "consumer_sha256": sources["consumer"]["sha256"], "queued_job_id": 15099,
        **{key: value for key, value in trial.protocol()["budget"].items()
           if key not in ("startup_failures_count", "retry_or_budget_reset")},
        "execution_authorized": True, "group_guard_admitted": True})
    pins = write("synthetic-pins.json", {"precision": {key: sources[key]["sha256"] for key in trial.PINS},
                 "parent": {key: parent_sources[key]["sha256"] for key in parent.PINS}})
    bootstrap = packet / "qualify-synthetic-packet.py"
    bootstrap.write_text('''import importlib.util, json, sys
from pathlib import Path
consumer, pins_path = sys.argv[1:3]
pins = json.loads(Path(pins_path).read_text())
spec = importlib.util.spec_from_file_location("synthetic_precision_cli", consumer)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.PINS = pins["precision"]
original_load = module.load
def load(root, ref, name):
    loaded = original_load(root, ref, name)
    if name == "_precision_parent":
        loaded.PINS = pins["parent"]
    return loaded
module.load = load
sys.argv = [consumer, *sys.argv[3:]]
module.main()
''')
    output = tmp_path / "unused-output"
    command = [sys.executable, "-B", str(bootstrap), str(consumer), pins["path"], "--source-root", str(tmp_path),
        "--request", request["path"], "--request-sha256", request["sha256"], "--authorization-file", authority["path"],
        "--queued-job-id", "15099", "--out", str(output), "--execution-authorized", "--qualify-only"]
    return {"command": command, "request": request, "output": output, "pins": pins, "sources": sources,
            "condition_path": out / artifacts["condition_inputs"]["path"], "bundle_path": bundle_path}
