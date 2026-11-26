"""Content bindings shared by the guarded feedback and preference runtimes."""

from __future__ import annotations

import json
from pathlib import Path

from casmi import receipt

WRITER_FORMAT = "c3-writer-release-v1"
PREFERENCE_FORMAT = "c3-preference-pack-v1"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def require_digest(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"Content differs from its receipt: {path}")
    return path


def bound_path(root: Path, manifest: dict, role: str) -> Path:
    return require_digest(root / manifest["paths"][role], manifest["inputs"][role])


def verify_writer_training(paths: dict, config: dict) -> None:
    train = read_json(paths["training_receipt"])
    objective = config.get("preference_objective")
    if objective is not None:
        if (objective not in ("rwr", "dpo") or train["objective"] != objective
                or train["steps"] != config["preference_steps"]
                or train["reader"]["inputs"]["writer_release"] != receipt.file_digest(paths["initializer"])
                or train["reader"]["inputs"]["fit_pack"] != receipt.file_digest(paths["preference_pack"])):
            raise ValueError("Preference release does not bind its fit and admitted writer initializer")
        return
    if train.get("format") != "c3-writer-training-receipt-v1":
        raise ValueError("Writer training receipt lacks the registered completed-fit format")
    recipe = train["recipe"]
    if recipe.get("init") or recipe.get("branch") or not train["ancestry"].get("from_scratch"):
        raise ValueError("Writer lineage must start from scratch")
    if recipe.get("synth"):
        raise ValueError("Synthetic teacher ancestry is outside the registered measured-only writer release")
    complete = train.get("completion", {})
    steps = recipe["steps"]
    if (complete.get("done") is not True or complete.get("culled") is not False
            or complete.get("final_step") != steps or complete.get("expected_steps") != steps
            or not complete.get("last_pt") or not 0 < train["selection"]["best_step"] <= steps):
        raise ValueError("Writer release must attest the full registered fit before selecting its checkpoint")
    status_path = paths["checkpoint"].with_name("status.json")
    status = read_json(require_digest(status_path, complete["status_json"]))
    if status.get("done") is not True or status.get("culled") is not False or status["step"] != steps or status["steps"] != steps:
        raise ValueError("The released writer fit is incomplete")


def verify_writer_release(path: Path) -> dict:
    """Verify a producer's admitted writer release and all named safety bindings.

    The release producer owns the fit admission, including processed copies,
    series, prior and synthetic inputs, no unsafe initializer, and selection.
    Consumers also verify the live fit/guard content before creating a model.
    """
    data = read_json(path)
    if data.get("format") != WRITER_FORMAT or data["config"].get("scope") != "joint-key-series-copy":
        raise ValueError("Writer release lacks the joint fit admission")
    core = {"checkpoint", "training_receipt", "fit_guard", "c3", "guard_keys", "guard_rows"}
    kind = data["config"].get("context")
    if kind not in (0, 4):
        raise ValueError("Writer must use the admitted lossless or four-slot context architecture")
    if kind:
        core.add("analog_guard")
    if data["config"].get("preference_objective") is not None:
        core.update(("initializer", "preference_pack"))
    paths = {role: bound_path(path.parent, data, role) for role in sorted(core)}
    guard = read_json(paths["fit_guard"])
    if guard["cohort_sha256"] != data["config"]["cohort_sha256"]:
        raise ValueError("Writer fit cohort differs from its release")
    c3 = read_json(paths["c3"])
    panels = paths["c3"].with_name("panels.json")
    panel_refs = [digest for name, digest in c3["inputs"].items() if Path(name).name == panels.name]
    if panel_refs != [receipt.file_digest(panels)]:
        raise ValueError("Writer release does not bind the signed C3 panel receipt")
    panel = read_json(panels)
    for role in ("guard_keys", "guard_rows"):
        binding = guard["inputs"][role]
        sealed = panel["outputs"][paths[role].name]
        digest = data["inputs"][role]
        if any({key: record[key] for key in ("bytes", "sha256")} != digest for record in (binding, sealed)):
            raise ValueError(f"Writer fit does not bind the current {role}")
    for name in ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet"):
        require_digest(paths["fit_guard"].parent / name, guard["overlays"][name])
    if kind:
        analog = read_json(paths["analog_guard"])
        audit = analog["audit"]
        if (analog["pack_cohort_sha256"] != guard["cohort_sha256"]
                or any(analog[f"{role}_sha256"] != data["inputs"][role]["sha256"] for role in ("guard_rows", "guard_keys"))
                or audit["legacy_v1_v2_used"] is not False
                or any(audit[name] != 0 for name in ("guarded_train_scans_in_cc", "forbidden_keys_in_clean_lib",
                                                     "train_nb_embargo_hits", "eval_analogs_embargo_hits"))):
            raise ValueError("Analog store does not satisfy the writer's joint fit embargo")
    verify_writer_training(paths, data["config"])
    if "initializer" in paths:
        base = verify_writer_release(paths["initializer"])
        shared = core - {"initializer", "preference_pack", "checkpoint", "training_receipt"}
        if (base["manifest"]["config"].get("preference_objective") is not None
                or base["manifest"]["config"]["context"] != kind
                or any(data["inputs"][role] != base["manifest"]["inputs"][role] for role in shared)):
            raise ValueError("Preference release changed the guarded writer initializer evidence")
    return {**paths, "manifest": data}


def verify_preference_pack(root: Path, release: Path) -> dict:
    """Admit a fit-only preference bundle using the same embargo as its writer."""
    live = verify_writer_release(release)
    data = read_json(root / "pack.json")
    if data.get("format") != PREFERENCE_FORMAT or data["config"].get("scope") != "fit":
        raise ValueError("Preference training requires a fit-only resident pack")
    require_digest(release, data["inputs"]["writer_release"])
    cohort = bound_path(root, data, "fit_cohort")
    verifier = bound_path(root, data, "verifier_receipt")
    cohort_meta = read_json(cohort)
    reward_meta = read_json(verifier)
    if (cohort_meta["config"].get("scope") != "fit" or reward_meta["config"].get("scope") != "fit"
            or reward_meta["config"].get("independent") is not True):
        raise ValueError("Preference cohort and verifier rewards must be fit-only")
    if (cohort_meta["inputs"].get("writer_release") != data["inputs"]["writer_release"]
            or reward_meta["inputs"].get("fit_cohort") != data["inputs"]["fit_cohort"]):
        raise ValueError("Preference rewards and queries do not share the released fit cohort")
    for role in ("guard_keys", "guard_rows"):
        if cohort_meta["inputs"].get(role) != live["manifest"]["inputs"][role]:
            raise ValueError(f"Preference cohort has a different {role}")
    pack = require_digest(root / "packed.npz", data["outputs"]["packed.npz"])
    return {**live, "manifest": data, "pack": pack}
