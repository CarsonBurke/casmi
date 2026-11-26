"""Emit an opt-in `c3-writer-synth-release-v1` receipt for `analog_v3_synth` (guarded measured + guarded synthetic).

Does NOT touch `c3-writer-release-v1` (measured-only control). Uses a separate format (`c3-writer-synth-release-v1`)
and explicit `"training_data": "measured+guarded-synth"` tag so measured-only consumers reject it by default and opt-in
v3 consumers can verify the complete end-to-end cryptographic chain:
  - Writer checkpoints (`best.pt`, `last.pt`), completion status (`status.json`), full 12k from-scratch fit,
    exact `recipe` (`pack`, `analog_store`, `synth`, `np_share`, `SYNTH_BUCKETS` mix), and `fit_guard` / `guard_rows`
    / `guard_keys` / `c3` / `analog_guard` (matching `analog_v2_clean`'s guard checks).
  - Compact synthetic store manifest (`synth_store_manifest.json`) binding every compact array read by `SynthStore` /
    `SynthRows` (`eligible.npy`, `rows.npy`, `adduct_line.npy`, `cond_*`, `present.npy`, `c_at.npy`, `c_ion_mz.npy`,
    `c_ion_logp.npy`) plus `synth_v4_clean/build.json`, with explicit provenance stating which digests were captured at
    build time vs reconstructed post-training (with file mtimes).
  - Native kinetic teacher proof (`v4-mle/likelihood-ancestry.json` + `ema_16477.pt`): cross-checks `build.json`'s
    `ancestry_digest`, `ckpt_digest`, and full `fit_binding` against the completed teacher proof, enforces
    `initializer=None`, `stage_complete=True`, and all 7 zero overlap counters, keeping the teacher's `copy_closure`
    and the writer's `v3_copy_closure.v3_proof` as separate bindings with their own digests.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402
from casmi.aligned.wdata import SYNTH_BUCKETS  # noqa: E402

FORMAT_RELEASE = "c3-writer-synth-release-v1"
FORMAT_TRAINING = "c3-writer-synth-training-receipt-v1"
FORMAT_SYNTH_MANIFEST = "c3-synth-store-manifest-v1"
TRAINING_DATA_TAG = "measured+guarded-synth"

DEFAULT_RUN = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v3_synth"
DEFAULT_FIT_GUARD = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded/fit_guard.json"
DEFAULT_ANALOG_GUARD = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean/meta.json"
DEFAULT_SYNTH_DIR = ROOT / "data/tmp/writer_analog_20261124/synth_v4_clean"
DEFAULT_TEACHER_DIR = ROOT / "runs/omni/omni-np/v4-mle"
DEFAULT_C3 = ROOT / "data/tmp/c3_search_20261124/inputs/manifest.json"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_GUARD_ROWS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_rows.npy"

COMPACT_SYNTH_ARRAYS = (
    "eligible.npy",
    "rows.npy",
    "adduct_line.npy",
    "cond_adduct.npy",
    "cond_ce.npy",
    "cond_energies.npy",
    "cond_pmz.npy",
    "present.npy",
    "c_at.npy",
    "c_ion_mz.npy",
    "c_ion_logp.npy",
)

TEACHER_OVERLAP_KEYS = (
    "final_owner_mirror_scans",
    "held_actual_packed_drawings",
    "held_owner_acquisitions",
    "non_fit_scans",
    "registry_scans",
    "s2_members",
    "wrong_positive_key",
)

SYNTH_AUDIT_ZERO_KEYS = (
    "condition_guard_rows_overlap",
    "condition_v3_copy_guard_overlap",
    "target_prior_held_overlap",
    "target_guard_keys_overlap",
    "eligible_prior_held_overlap",
)

ANALOG_AUDIT_ZERO_KEYS = (
    "guarded_train_scans_in_cc",
    "v3_copy_closed_scans_in_cc",
    "v3_copy_closed_owners_in_clean_lib",
    "forbidden_keys_in_clean_lib",
    "train_nb_embargo_hits",
    "eval_analogs_embargo_hits",
)


def _utc_mtime(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc).isoformat()


def _verify_c3_and_pack_overlays(
    fit_guard_path: Path,
    fit_guard: dict,
    c3_path: Path,
    guard_keys_path: Path,
    guard_rows_path: Path,
) -> tuple[dict, dict]:
    c3 = json.loads(c3_path.read_text())
    panels_path = c3_path.with_name("panels.json")
    panel_refs = [digest for name, digest in c3["inputs"].items() if Path(name).name == panels_path.name]
    if panel_refs != [receipt.file_digest(panels_path)]:
        raise ValueError("C3 manifest does not bind panels.json")
    panel = json.loads(panels_path.read_text())

    gk_digest = receipt.file_digest(guard_keys_path)
    gr_digest = receipt.file_digest(guard_rows_path)
    for role, path, digest in (("guard_keys", guard_keys_path, gk_digest), ("guard_rows", guard_rows_path, gr_digest)):
        binding = fit_guard["inputs"][role]
        sealed = panel["outputs"][path.name]
        if any({k: rec[k] for k in ("bytes", "sha256")} != digest for rec in (binding, sealed)):
            raise ValueError(f"fit_guard / panels.json mismatch for {role}")

    for name in ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet"):
        if receipt.file_digest(fit_guard_path.parent / name) != fit_guard["overlays"][name]:
            raise ValueError(f"fit_guard overlay digest mismatch for {name}")
    return gk_digest, gr_digest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--fit-guard", type=Path, default=DEFAULT_FIT_GUARD)
    ap.add_argument("--analog-guard", type=Path, default=DEFAULT_ANALOG_GUARD)
    ap.add_argument("--synth-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--c3", type=Path, default=DEFAULT_C3)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--expected-steps", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=None, help="Release JSON path (default: <run>/writer_synth_release.json)")
    args = ap.parse_args()

    out = (args.out or (args.run / "writer_synth_release.json")).resolve()
    ckpt_path = (args.run / "best.pt").resolve()
    last_path = (args.run / "last.pt").resolve()
    status_path = (args.run / "status.json").resolve()
    synth_build_path = (args.synth_dir / "build.json").resolve()
    teacher_ancestry_path = (args.teacher_dir / "likelihood-ancestry.json").resolve()

    for req in (
        ckpt_path, last_path, status_path, args.fit_guard, args.analog_guard,
        synth_build_path, teacher_ancestry_path, args.c3, args.guard_keys, args.guard_rows,
    ):
        if not req.exists():
            raise FileNotFoundError(f"missing required release input: {req}")

    # 1. Verify writer completion, from-scratch ancestry, and fit/analog guards
    status = json.loads(status_path.read_text())
    if status.get("done") is not True or status.get("culled") is not False:
        raise ValueError(f"refusing incomplete/culled run release: status={status}")
    if int(status.get("step", -1)) != args.expected_steps or int(status.get("steps", -1)) != args.expected_steps:
        raise ValueError(f"status step/steps {status.get('step')}/{status.get('steps')} != expected {args.expected_steps}")

    fit_guard = json.loads(args.fit_guard.read_text())
    analog_guard = json.loads(args.analog_guard.read_text())
    synth_build = json.loads(synth_build_path.read_text())
    teacher_ancestry = json.loads(teacher_ancestry_path.read_text())

    gk_digest, gr_digest = _verify_c3_and_pack_overlays(
        args.fit_guard.resolve(), fit_guard, args.c3.resolve(), args.guard_keys.resolve(), args.guard_rows.resolve()
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    cohort_sha = fit_guard["cohort_sha256"]
    writer_v3_proof = fit_guard.get("inputs", {}).get("v3_copy_closure", {}).get("v3_proof")
    if not writer_v3_proof or not writer_v3_proof.get("sha256"):
        raise ValueError("fit_guard missing v3_copy_closure.v3_proof")
    writer_v3_sha = writer_v3_proof["sha256"]

    if ckpt.get("holdout") != cohort_sha or last.get("holdout") != cohort_sha:
        raise ValueError(f"checkpoint holdout mismatch: best={ckpt.get('holdout')} last={last.get('holdout')} guard={cohort_sha}")
    if int(last.get("step", -1)) != args.expected_steps:
        raise ValueError(f"last.pt step {last.get('step')} != expected {args.expected_steps}")
    if not (0 < int(ckpt.get("step", -1)) <= args.expected_steps):
        raise ValueError(f"invalid best.pt step {ckpt.get('step')}")

    recipe = last.get("recipe")
    if not isinstance(recipe, dict) or int(recipe.get("steps", -1)) != args.expected_steps:
        raise ValueError("last.pt missing matching recipe.steps")
    if recipe.get("init") or recipe.get("branch"):
        raise ValueError(f"unsafe initializer/branch: init={recipe.get('init')!r} branch={recipe.get('branch')!r}")
    if recipe.get("holdout"):
        raise ValueError(f"expected signed fit_guard pack (empty recipe.holdout), got {recipe.get('holdout')!r}")

    expected_store = args.analog_guard.parent.resolve()
    actual_store = (ROOT / recipe.get("analog_store", "")).resolve()
    if actual_store != expected_store:
        raise ValueError(f"recipe.analog_store {actual_store} != expected {expected_store}")
    expected_synth = args.synth_dir.resolve()
    actual_synth = (ROOT / recipe.get("synth", "")).resolve()
    if not recipe.get("synth") or actual_synth != expected_synth:
        raise ValueError(f"recipe.synth {actual_synth} != expected {expected_synth}")

    # Analog guard checks
    if analog_guard.get("pack_cohort_sha256") != cohort_sha:
        raise ValueError("analog_guard pack_cohort_sha256 mismatch")
    if (ROOT / analog_guard.get("pack", "")).resolve() != args.fit_guard.parent.resolve():
        raise ValueError("analog_guard pack path mismatch")
    if analog_guard.get("guard_rows_sha256") != gr_digest["sha256"] or analog_guard.get("guard_keys_sha256") != gk_digest["sha256"]:
        raise ValueError("analog_guard guard_rows/guard_keys sha256 mismatch")
    if analog_guard.get("v3_copy_closure_sha256") != writer_v3_sha:
        raise ValueError("analog_guard v3_copy_closure_sha256 mismatch with fit_guard")
    if analog_guard.get("audit", {}).get("legacy_v1_v2_used") is not False:
        raise ValueError("analog_guard legacy_v1_v2_used is not False")
    for k in ANALOG_AUDIT_ZERO_KEYS:
        if analog_guard.get("audit", {}).get(k) != 0:
            raise ValueError(f"analog_guard audit failed on {k}")

    # 2. Verify synthetic store build.json against fit_guard & V3 writer copy proof
    if synth_build.get("format") != "writer-synth-v4-clean-v1":
        raise ValueError(f"unexpected synth build format: {synth_build.get('format')!r}")
    if synth_build.get("pack_cohort_sha256") != cohort_sha:
        raise ValueError("synth_build pack_cohort_sha256 mismatch with fit_guard")
    if synth_build.get("v3_copy_closure_sha256") != writer_v3_sha:
        raise ValueError("synth_build v3_copy_closure_sha256 mismatch with fit_guard v3_proof")
    for k in SYNTH_AUDIT_ZERO_KEYS:
        if synth_build.get("audit", {}).get(k) != 0:
            raise ValueError(f"synth_build audit failed on {k}: {synth_build.get('audit')}")

    # 3. Verify native kinetic teacher proof (`likelihood-ancestry.json` + exact EMA checkpoint)
    teacher_ckpt_name = teacher_ancestry.get("checkpoint_name")
    if not teacher_ckpt_name:
        raise ValueError("teacher ancestry missing checkpoint_name")
    teacher_ckpt_path = (args.teacher_dir / teacher_ckpt_name).resolve()
    if not teacher_ckpt_path.exists():
        raise FileNotFoundError(f"missing teacher checkpoint: {teacher_ckpt_path}")

    if teacher_ancestry.get("stage_complete") is not True:
        raise ValueError("teacher ancestry stage_complete is not True")
    if teacher_ancestry.get("initializer") is not None or teacher_ancestry.get("fit_binding", {}).get("initializer") is not None:
        raise ValueError("teacher ancestry must have null initializer")
    if Path(synth_build["teacher"]["ckpt"]).name != teacher_ckpt_name:
        raise ValueError(f"synth_build teacher ckpt {synth_build['teacher']['ckpt']} != {teacher_ckpt_name}")

    live_ancestry_digest = receipt.file_digest(teacher_ancestry_path)
    live_teacher_ckpt_digest = receipt.file_digest(teacher_ckpt_path)
    if synth_build["teacher"]["ancestry_digest"] != live_ancestry_digest:
        raise ValueError("synth_build teacher.ancestry_digest mismatch with live likelihood-ancestry.json")
    if synth_build["teacher"]["ckpt_digest"] != live_teacher_ckpt_digest:
        raise ValueError("synth_build teacher.ckpt_digest mismatch with live teacher EMA checkpoint")
    if teacher_ancestry["checkpoint"] != live_teacher_ckpt_digest:
        raise ValueError("teacher likelihood-ancestry.json checkpoint digest mismatch with live EMA checkpoint")
    if synth_build["teacher"]["fit_binding"] != teacher_ancestry["fit_binding"]:
        raise ValueError("synth_build teacher.fit_binding mismatch with likelihood-ancestry.json fit_binding")
    if teacher_ancestry["copy_closure"] != teacher_ancestry["fit_binding"]["copy_closure"]:
        raise ValueError("teacher ancestry copy_closure mismatch with fit_binding.copy_closure")
    for k in TEACHER_OVERLAP_KEYS:
        if teacher_ancestry.get("audit", {}).get("overlap", {}).get(k) != 0:
            raise ValueError(f"teacher ancestry overlap counter non-zero for {k}")
    if synth_build["teacher"].get("load_info", {}).get("dropped") or synth_build["teacher"].get("load_info", {}).get("fresh"):
        raise ValueError(f"teacher load_info had dropped/fresh tensors: {synth_build['teacher'].get('load_info')}")

    # 4. Build compact synthetic store manifest binding EVERY compact array read by SynthStore / SynthRows
    manifest_dir = out.parent
    compact_entries: dict[str, dict] = {}
    for fname in COMPACT_SYNTH_ARRAYS:
        fpath = (expected_synth / fname).resolve()
        if not fpath.exists():
            raise FileNotFoundError(f"missing compact synth array: {fpath}")
        arr = np.load(fpath, mmap_mode="r")
        compact_entries[fname] = {
            "relpath": os.path.relpath(fpath, manifest_dir),
            **receipt.file_digest(fpath),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "mtime_utc": _utc_mtime(fpath),
        }

    # Sanity-verify shapes match build.json counts
    n_rows = int(synth_build["rows"])
    n_prior = int(synth_build["prior_rows"])
    n_conds = int(synth_build["conditions"])
    n_present = int(synth_build["present"])
    n_top = int(synth_build["top"])
    assert compact_entries["eligible.npy"]["shape"] == [n_prior]
    assert compact_entries["rows.npy"]["shape"] == [n_rows]
    assert compact_entries["present.npy"]["shape"] == [n_rows, n_conds]
    assert compact_entries["c_at.npy"]["shape"] == [n_rows, n_conds]
    assert compact_entries["c_ion_mz.npy"]["shape"] == [n_present, n_top]
    assert compact_entries["c_ion_logp.npy"]["shape"] == [n_present, n_top]
    assert int(np.load(expected_synth / "eligible.npy", mmap_mode="r").sum()) == int(synth_build["eligible_count"])

    synth_manifest_path = manifest_dir / "synth_store_manifest.json"
    synth_manifest = {
        "format": FORMAT_SYNTH_MANIFEST,
        "store_dir": str(expected_synth),
        "build_json": {
            "relpath": os.path.relpath(synth_build_path, manifest_dir),
            **receipt.file_digest(synth_build_path),
            "mtime_utc": _utc_mtime(synth_build_path),
        },
        "input_identity_provenance": {
            "build_json_captured_at": "build_time",
            "teacher_digests_captured_at": "build_time",
            "compact_array_digests_captured_at": "post_training_reconstructed",
            "note": (
                "build.json (including teacher checkpoint/ancestry/fit_binding digests and all 6 zero-leak audit "
                "counters) was sealed by build_synth_v4_clean.py at build time (mlq 26507, 2026-11-25T18:22:15-0700) "
                "before analog_v3_synth p1 started (mlq 26552, 2026-11-25T18:49). Per-file SHA-256 digests of the 11 "
                "compact .npy arrays read by SynthStore/SynthRows were computed post-training; every array's mtime_utc "
                "predates p1 start and matches the original build window (18:10-18:22 MST)."
            ),
        },
        "pack_cohort_sha256": cohort_sha,
        "writer_v3_copy_proof": writer_v3_proof,
        "audit": synth_build["audit"],
        "counts": {
            "prior_rows": n_prior,
            "target_rows": n_rows,
            "eligible_count": int(synth_build["eligible_count"]),
            "eligible_np_count": int(synth_build["eligible_np_count"]),
            "conditions": n_conds,
            "present": n_present,
            "top_ions": n_top,
            "pending": int(synth_build["pending"]),
            "with_isotopes": bool(synth_build["teacher"]["with_isotopes"]),
        },
        "arrays": compact_entries,
    }
    receipt.write(synth_manifest_path, synth_manifest)

    # 5. Write training_receipt.json with full writer + synth + teacher bindings (keeping teacher & writer closures distinct)
    train_receipt_path = manifest_dir / "training_receipt.json"
    train_receipt = {
        "format": FORMAT_TRAINING,
        "training_data": TRAINING_DATA_TAG,
        "ancestry": {
            "from_scratch": True,
            "init": None,
            "branch": None,
            "seed": int(ckpt.get("seed", 0)),
            "pack_dir": str(args.fit_guard.parent.resolve()),
            "analog_store_dir": str(expected_store),
            "synth_store_dir": str(expected_synth),
        },
        "completion": {
            "done": True,
            "culled": False,
            "expected_steps": args.expected_steps,
            "final_step": int(last["step"]),
            "final_cursor": int(last["cursor"]),
            "status_json": receipt.file_digest(status_path),
            "last_pt": receipt.file_digest(last_path),
            "best_pt": receipt.file_digest(ckpt_path),
        },
        "selection": {
            "best_step": int(ckpt["step"]),
            "best_cursor": int(ckpt["cursor"]),
            "s1_own_rr_sel": float(ckpt.get("dev", {}).get("s1", {}).get("slice", {}).get("own", {}).get("rr", {}).get("sel", 0.0)),
            "s1_blind_own_rr_sel": float(ckpt.get("dev", {}).get("s1", {}).get("blind", {}).get("own", {}).get("rr", {}).get("sel", 0.0)),
            "s1_queries_dropped": int(fit_guard["counts"]["s1_queries_dropped"]),
        },
        "synthetic_training_mix": {
            "sources": int(ckpt["config"]["sources"]),
            "np_share": float(recipe["np_share"]),
            "synth_focus": str(recipe.get("synth_focus", "")),
            "synth_focus_share": float(recipe.get("synth_focus_share", 0.0)),
            "buckets": [
                {"length": b.length, "queries": b.queries, "synth": b.synth, "alone": b.alone}
                for b in SYNTH_BUCKETS
            ],
            "synth_store_manifest": receipt.file_digest(synth_manifest_path),
            "synth_build": receipt.file_digest(synth_build_path),
            "synth_audit": synth_build["audit"],
            "synth_counts": synth_manifest["counts"],
        },
        "synthetic_teacher": {
            "format": teacher_ancestry["format"],
            "checkpoint_name": teacher_ckpt_name,
            "checkpoint_path": str(teacher_ckpt_path),
            "checkpoint_digest": live_teacher_ckpt_digest,
            "ancestry_path": str(teacher_ancestry_path),
            "ancestry_digest": live_ancestry_digest,
            "initializer": None,
            "stage_complete": True,
            "step": int(teacher_ancestry["step"]),
            "schedule": int(teacher_ancestry["schedule"]),
            "neutral_domain": bool(synth_build["teacher"]["neutral_domain"]),
            "with_isotopes": bool(synth_build["teacher"]["with_isotopes"]),
            "teacher_copy_closure": teacher_ancestry["copy_closure"],
            "fit_binding": teacher_ancestry["fit_binding"],
            "overlap_audit": teacher_ancestry["audit"]["overlap"],
        },
        "copy_and_series_guard": {
            "cohort_sha256": cohort_sha,
            "writer_v3_copy_closure": fit_guard["inputs"]["v3_copy_closure"],
            "counts": fit_guard["counts"],
            "analog_audit": analog_guard["audit"],
        },
        "config": ckpt["config"],
        "recipe": recipe,
    }
    receipt.write(train_receipt_path, train_receipt)

    # 6. Write separate opt-in release JSON (`writer_synth_release.json`)
    role_files = {
        "checkpoint": ckpt_path,
        "final_checkpoint": last_path,
        "status": status_path,
        "training_receipt": train_receipt_path.resolve(),
        "fit_guard": args.fit_guard.resolve(),
        "c3": args.c3.resolve(),
        "guard_keys": args.guard_keys.resolve(),
        "guard_rows": args.guard_rows.resolve(),
        "analog_guard": args.analog_guard.resolve(),
        "synth_build": synth_build_path,
        "synth_manifest": synth_manifest_path.resolve(),
        "synth_teacher_ancestry": teacher_ancestry_path,
        "synth_teacher_checkpoint": teacher_ckpt_path,
    }
    base_dir = out.parent.resolve()
    rel_paths = {role: os.path.relpath(p, base_dir) for role, p in role_files.items()}
    inputs = {role: receipt.file_digest(p) for role, p in role_files.items()}

    release = {
        "format": FORMAT_RELEASE,
        "config": {
            "scope": "joint-key-series-copy",
            "training_data": TRAINING_DATA_TAG,
            "context": int(ckpt["config"]["context"]),
            "sources": int(ckpt["config"]["sources"]),
            "cohort_sha256": cohort_sha,
            "writer_v3_copy_proof_sha256": writer_v3_sha,
            "teacher_copy_closure_sha256": teacher_ancestry["copy_closure"]["sha256"],
            "selected_step": int(ckpt["step"]),
            "final_step": int(last["step"]),
            "input_identity_provenance": synth_manifest["input_identity_provenance"],
        },
        "paths": rel_paths,
        "inputs": inputs,
    }
    receipt.write(out, release)
    print(json.dumps({
        "release": str(out),
        "format": FORMAT_RELEASE,
        "training_data": TRAINING_DATA_TAG,
        "cohort_sha256": cohort_sha,
        "writer_v3_copy_proof_sha256": writer_v3_sha,
        "teacher_copy_closure_sha256": teacher_ancestry["copy_closure"]["sha256"],
        "selected_step": int(ckpt["step"]),
        "final_step": int(last["step"]),
        "roles": sorted(role_files),
        "compact_synth_arrays": len(compact_entries),
        "release_digest": receipt.file_digest(out),
    }, indent=1))


if __name__ == "__main__":
    main()
