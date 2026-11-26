"""Opt-in admission for the guarded synthetic writer in the blind C3 comparison."""

from pathlib import Path

import numpy as np

from casmi import receipt
from casmi.aligned.feedback_contract import bound_path, read_json, require_digest, verify_writer_release

RELEASE = "c3-writer-synth-release-v1"
ADMISSION = "c3-blind-writer-synth-admission-v1"
TRAINING_DATA = "measured+guarded-synth"
GUARDS = ("fit_guard", "c3", "guard_keys", "guard_rows", "analog_guard")
RUNTIME = ("checkpoint", "fit_guard", "c3", "analog_guard")
ROLES = {*GUARDS, "checkpoint", "final_checkpoint", "status", "training_receipt", "synth_build",
         "synth_manifest", "synth_teacher_ancestry", "synth_teacher_checkpoint"}
ARRAYS = ("eligible", "rows", "adduct_line", "cond_adduct", "cond_ce", "cond_energies", "cond_pmz", "present",
          "c_at", "c_ion_mz", "c_ion_logp")
SYNTH_ZERO = ("condition_guard_rows_overlap", "condition_v3_copy_guard_overlap", "eligible_prior_held_overlap",
              "target_guard_keys_overlap", "target_prior_held_overlap")
TEACHER_ZERO = ("final_owner_mirror_scans", "held_actual_packed_drawings", "held_owner_acquisitions", "non_fit_scans",
                "registry_scans", "s2_members", "wrong_positive_key")


def _digest(record: dict) -> dict:
    return {name: record[name] for name in ("bytes", "sha256")}


def _zero(audit: dict, fields: tuple[str, ...]) -> bool:
    return all(type(audit.get(field)) is int and audit[field] == 0 for field in fields)


def _teacher(paths: dict, inputs: dict, cfg: dict, build: dict) -> dict:
    proof = read_json(paths["synth_teacher_ancestry"])
    named = build["teacher"]
    binding = proof["fit_binding"]
    closure = proof["copy_closure"]
    loaded = named["load_info"]
    if (proof.get("format") != "omni-v4-mle-v1" or binding["format"] != proof["format"]
            or proof.get("stage_complete") is not True or proof["initializer"] is not None
            or binding["initializer"] is not None or proof["step"] != proof["schedule"]
            or proof["step"] != binding["steps"] or proof["step"] != loaded["step"]
            or loaded["weights"] != "ema" or loaded["dropped"] or loaded["fresh"]
            or proof["checkpoint_name"] != paths["synth_teacher_checkpoint"].name
            or Path(named["ckpt"]).name != proof["checkpoint_name"]
            or proof["checkpoint"] != inputs["synth_teacher_checkpoint"]
            or named["ckpt_digest"] != proof["checkpoint"] or named["ancestry_digest"] != inputs["synth_teacher_ancestry"]
            or named["fit_binding"] != binding or named["neutral_domain"] is not True
            or closure != binding["copy_closure"] or closure["sha256"] != cfg["teacher_copy_closure_sha256"]
            or not _zero(proof["audit"]["overlap"], TEACHER_ZERO)):
        raise ValueError("Synthetic spectra require the exact completed guarded V4 teacher")
    return proof


def _store(paths: dict, inputs: dict, cfg: dict, writer_proof: dict) -> tuple[dict, dict]:
    build, manifest = (read_json(paths[role]) for role in ("synth_build", "synth_manifest"))
    location = paths["synth_build"].parent.resolve()
    root = paths["synth_manifest"].parent
    if (build.get("format") != "writer-synth-v4-clean-v1" or manifest.get("format") != "c3-synth-store-manifest-v1"
            or any(meta["pack_cohort_sha256"] != cfg["cohort_sha256"] for meta in (build, manifest))
            or build["v3_copy_closure_sha256"] != writer_proof["sha256"]
            or manifest["writer_v3_copy_proof"] != writer_proof or manifest["audit"] != build["audit"]
            or not _zero(build["audit"], SYNTH_ZERO) or build["audit"]["condition_pool_size"] <= 0
            or _digest(manifest["build_json"]) != inputs["synth_build"]
            or (root / manifest["build_json"]["relpath"]).resolve() != paths["synth_build"].resolve()
            or Path(manifest["store_dir"]).resolve() != location
            or manifest["input_identity_provenance"] != cfg["input_identity_provenance"]
            or set(manifest["arrays"]) != {f"{name}.npy" for name in ARRAYS}):
        raise ValueError("Synthetic store does not bind the guarded writer fit")
    for name, record in manifest["arrays"].items():
        path = (root / record["relpath"]).resolve()
        if path != location / name:
            raise ValueError(f"Unexpected compact synthetic array path for {name}")
        array = np.load(require_digest(path, _digest(record)), mmap_mode="r", allow_pickle=False)
        if list(array.shape) != record["shape"] or str(array.dtype) != record["dtype"]:
            raise ValueError(f"Unexpected compact synthetic array geometry for {name}")
    return build, manifest


def _writer(paths: dict, inputs: dict, cfg: dict, build: dict, manifest: dict, teacher: dict, root: Path) -> None:
    fit, status = (read_json(paths[role]) for role in ("training_receipt", "status"))
    recipe, ancestry, complete = (fit[key] for key in ("recipe", "ancestry", "completion"))
    mix, source = fit["synthetic_training_mix"], fit["synthetic_teacher"]
    final, selected = cfg["final_step"], cfg["selected_step"]
    if (fit.get("format") != "c3-writer-synth-training-receipt-v1" or fit["training_data"] != TRAINING_DATA
            or ancestry["from_scratch"] is not True or ancestry["init"] is not None or ancestry["branch"] is not None
            or any(recipe.get(field) for field in ("init", "branch", "holdout", "parent_initializer", "parent_store",
                                                    "parent_store_sha256", "parent_arm"))
            or fit["config"].get("parent_context") or fit["config"]["sources"] != cfg["sources"]
            or fit["config"]["context"] != cfg["context"] or recipe["steps"] != final
            or not recipe["synth"] or (root / recipe["synth"]).resolve() != paths["synth_build"].parent.resolve()
            or (root / recipe["analog_store"]).resolve() != paths["analog_guard"].parent.resolve()
            or Path(ancestry["pack_dir"]).resolve() != paths["fit_guard"].parent.resolve()
            or any(meta["done"] is not True or meta["culled"] is not False for meta in (complete, status))
            or any(steps != final for steps in (status["step"], status["steps"], complete["expected_steps"],
                                                complete["final_step"]))
            or fit["selection"]["best_step"] != selected or not 0 < selected <= final
            or any(complete[field] != inputs[role] for field, role in (("best_pt", "checkpoint"),
                   ("last_pt", "final_checkpoint"), ("status_json", "status")))
            or mix["synth_store_manifest"] != inputs["synth_manifest"] or mix["synth_build"] != inputs["synth_build"]
            or mix["synth_audit"] != build["audit"] or mix["synth_counts"] != manifest["counts"]
            or mix["sources"] != cfg["sources"] or mix["np_share"] != recipe["np_share"]
            or source["ancestry_digest"] != inputs["synth_teacher_ancestry"]
            or source["checkpoint_digest"] != inputs["synth_teacher_checkpoint"]
            or source["fit_binding"] != teacher["fit_binding"] or source["teacher_copy_closure"] != teacher["copy_closure"]
            or source["overlap_audit"] != teacher["audit"]["overlap"]):
        raise ValueError("Synthetic writer completion or input ancestry differs from the release")


def admit(path: Path, expected: str, baseline: Path, root: Path, out: Path) -> None:
    digest = receipt.file_digest(path)
    if digest["sha256"] != expected:
        raise ValueError("Expected the producer's pinned synthetic writer release")
    release = read_json(path)
    cfg, inputs = release["config"], release["inputs"]
    measured = verify_writer_release(baseline)["manifest"]
    if (release.get("format") != RELEASE or cfg["training_data"] != TRAINING_DATA
            or cfg["scope"] != "joint-key-series-copy" or cfg["context"] != 4 or cfg["sources"] != 2
            or cfg["cohort_sha256"] != measured["config"]["cohort_sha256"]
            or set(inputs) != ROLES or set(release["paths"]) != ROLES
            or any(inputs[role] != measured["inputs"][role] for role in GUARDS)):
        raise ValueError("Synthetic comparison requires the frozen measured writer guard")
    paths = {name: bound_path(path.parent, release, name) for name in sorted(ROLES)}
    guard = read_json(paths["fit_guard"])["inputs"]["v3_copy_closure"]["v3_proof"]
    analog = read_json(paths["analog_guard"])
    if (guard["sha256"] != cfg["writer_v3_copy_proof_sha256"] or analog["v3_copy_closure_sha256"] != guard["sha256"]
            or not _zero(analog["audit"], ("v3_copy_closed_scans_in_cc", "v3_copy_closed_owners_in_clean_lib"))):
        raise ValueError("Synthetic and measured data must use the same writer copy exclusion")
    build, manifest = _store(paths, inputs, cfg, guard)
    teacher = _teacher(paths, inputs, cfg, build)
    _writer(paths, inputs, cfg, build, manifest, teacher, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, {"format": ADMISSION, "inputs": {"release": digest, "baseline": receipt.file_digest(baseline)},
                        "runtime": {name: inputs[name] for name in RUNTIME},
                        "input_identity_provenance": cfg["input_identity_provenance"]})


def open_admitted_writer(path: Path, admission: Path) -> dict:
    """Use the CPU-certified ancestry and recheck the files read by the GPU."""
    seal = read_json(admission)
    release = read_json(require_digest(path, seal["inputs"]["release"]))
    if (seal.get("format") != ADMISSION or release.get("format") != RELEASE
            or release["config"]["training_data"] != TRAINING_DATA
            or seal["runtime"] != {name: release["inputs"][name] for name in RUNTIME}):
        raise ValueError("Expected CPU admission for the exact synthetic writer release")
    return {**{name: bound_path(path.parent, release, name) for name in RUNTIME}, "manifest": release}
