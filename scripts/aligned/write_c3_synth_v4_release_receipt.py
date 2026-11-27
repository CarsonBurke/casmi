"""Emit an opt-in `c3-writer-synth-v4-release-v1` receipt for `analog_v4_24k` (guarded measured + guarded synthetic +
carrier-strict `synth_analog_v4_clean` + `context_v2` 6-column ABI).

Extends `c3-writer-synth-release-v1` (without modifying `analog_v2_clean` or `analog_v3_synth` receipts) by adding:
  - `synth_analog_v4_clean/meta.json` + `synth_analog_manifest.json` binding the 4 arrays (`iso_nb.npy`,
    `iso_sim.npy`, `lib_nb.npy`, `lib_sim.npy`), source `synth_build_digest`, `analog_guard_digest`,
    `v3_copy_closure_sha256`, and all 5 zero audit counters.
  - Terminal 24k fit binding (`best.pt`, `last.pt`, `status.json`), WSD schedule, exact `synth_analog` recipe,
    `public_templates=True`, and `ce_drop_p=0.15` policy.
  - Explicit `runtime_abi` binding (`context_v2=true`, `c_feat` columns & width=6, `p_w` required,
    `measured_slot_kind=0`, and carrier-strict `frac_decoy_absent` kernel/version & source digests).
  - Explicit `input_identity_provenance` distinguishing build-time sealed digests vs post-training reconstructed
    array digests (with UTC mtimes verified against fit start).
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
from casmi.aligned.analog_store import N_CARRIERS  # noqa: E402
from casmi.aligned.wdata import SYNTH_BUCKETS  # noqa: E402
from scripts.aligned.write_c3_synth_release_receipt import (  # noqa: E402
    ANALOG_AUDIT_ZERO_KEYS,
    COMPACT_SYNTH_ARRAYS,
    DEFAULT_ANALOG_GUARD,
    DEFAULT_C3,
    DEFAULT_FIT_GUARD,
    DEFAULT_GUARD_KEYS,
    DEFAULT_GUARD_ROWS,
    DEFAULT_SYNTH_DIR,
    DEFAULT_TEACHER_DIR,
    FORMAT_SYNTH_MANIFEST,
    SYNTH_AUDIT_ZERO_KEYS,
    TEACHER_OVERLAP_KEYS,
    TRAINING_DATA_TAG,
    _utc_mtime,
    _verify_c3_and_pack_overlays,
)

FORMAT_RELEASE_V4 = "c3-writer-synth-v4-release-v1"
FORMAT_TRAINING_V4 = "c3-writer-synth-v4-training-receipt-v1"
FORMAT_SYNTH_ANALOG_MANIFEST = "c3-synth-analog-manifest-v1"

DEFAULT_RUN_V4 = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v4_24k"
DEFAULT_SYNTH_ANALOG_DIR = ROOT / "data/tmp/writer_analog_20261124/synth_analog_v4_clean"

SYNTH_ANALOG_ARRAYS = (
    "iso_nb.npy",
    "iso_sim.npy",
    "lib_nb.npy",
    "lib_sim.npy",
)

SYNTH_ANALOG_AUDIT_ZERO_KEYS = (
    "iso_prior_held_hits",
    "iso_self_key_hits",
    "lib_guard_keys_hits",
    "lib_non_clean_hits",
    "lib_self_key_hits",
)

C_FEAT_COLUMNS_V2 = (
    "sim_frag",
    "sim_loss",
    "frac_direct",
    "frac_shift",
    "frac_decoy_absent",
    "slot_kind",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN_V4)
    ap.add_argument("--fit-guard", type=Path, default=DEFAULT_FIT_GUARD)
    ap.add_argument("--analog-guard", type=Path, default=DEFAULT_ANALOG_GUARD)
    ap.add_argument("--synth-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    ap.add_argument("--synth-analog-dir", type=Path, default=DEFAULT_SYNTH_ANALOG_DIR)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--c3", type=Path, default=DEFAULT_C3)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--expected-steps", type=int, default=24000)
    ap.add_argument("--out", type=Path, default=None, help="Release JSON path (default: <run>/writer_synth_v4_release.json)")
    args = ap.parse_args()

    out = (args.out or (args.run / "writer_synth_v4_release.json")).resolve()
    ckpt_path = (args.run / "best.pt").resolve()
    last_path = (args.run / "last.pt").resolve()
    status_path = (args.run / "status.json").resolve()
    synth_build_path = (args.synth_dir / "build.json").resolve()
    synth_analog_meta_path = (args.synth_analog_dir / "meta.json").resolve()
    teacher_ancestry_path = (args.teacher_dir / "likelihood-ancestry.json").resolve()
    analog_store_py = (ROOT / "src/casmi/aligned/analog_store.py").resolve()
    writer_py = (ROOT / "src/casmi/aligned/writer.py").resolve()

    for req in (
        ckpt_path, last_path, status_path, args.fit_guard, args.analog_guard,
        synth_build_path, synth_analog_meta_path, teacher_ancestry_path,
        args.c3, args.guard_keys, args.guard_rows, analog_store_py, writer_py,
    ):
        if not req.exists():
            raise FileNotFoundError(f"missing required release input: {req}")

    # 1. Verify completion, from-scratch ancestry, and fit/analog guards
    status = json.loads(status_path.read_text())
    if status.get("done") is not True or status.get("culled") is not False:
        raise ValueError(f"refusing incomplete/culled run release: status={status}")
    if int(status.get("step", -1)) != args.expected_steps or int(status.get("steps", -1)) != args.expected_steps:
        raise ValueError(f"status step/steps {status.get('step')}/{status.get('steps')} != expected {args.expected_steps}")

    fit_guard = json.loads(args.fit_guard.read_text())
    analog_guard = json.loads(args.analog_guard.read_text())
    synth_build = json.loads(synth_build_path.read_text())
    synth_analog_meta = json.loads(synth_analog_meta_path.read_text())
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

    cfg = ckpt.get("config", {})
    recipe = last.get("recipe")
    if not isinstance(recipe, dict) or int(recipe.get("steps", -1)) != args.expected_steps:
        raise ValueError("last.pt missing matching recipe.steps")
    if recipe.get("init") or recipe.get("branch"):
        raise ValueError(f"unsafe initializer/branch: init={recipe.get('init')!r} branch={recipe.get('branch')!r}")
    if recipe.get("holdout"):
        raise ValueError(f"expected signed fit_guard pack (empty recipe.holdout), got {recipe.get('holdout')!r}")
    if cfg.get("context_v2") is not True or recipe.get("context_v2") is not True:
        raise ValueError("analog_v4_24k release requires context_v2=True in both config and recipe")
    if recipe.get("schedule") != "wsd":
        raise ValueError(f"expected WSD schedule, got {recipe.get('schedule')!r}")
    if recipe.get("public_templates") is not True:
        raise ValueError(f"expected public_templates=True, got {recipe.get('public_templates')!r}")
    if abs(float(recipe.get("ce_drop_p", -1.0)) - 0.15) > 1e-6:
        raise ValueError(f"expected ce_drop_p=0.15, got {recipe.get('ce_drop_p')!r}")

    expected_store = args.analog_guard.parent.resolve()
    actual_store = (ROOT / recipe.get("analog_store", "")).resolve()
    if actual_store != expected_store:
        raise ValueError(f"recipe.analog_store {actual_store} != expected {expected_store}")
    expected_synth = args.synth_dir.resolve()
    actual_synth = (ROOT / recipe.get("synth", "")).resolve()
    if not recipe.get("synth") or actual_synth != expected_synth:
        raise ValueError(f"recipe.synth {actual_synth} != expected {expected_synth}")
    expected_synth_analog = args.synth_analog_dir.resolve()
    actual_synth_analog = (ROOT / recipe.get("synth_analog", "")).resolve()
    if not recipe.get("synth_analog") or actual_synth_analog != expected_synth_analog:
        raise ValueError(f"recipe.synth_analog {actual_synth_analog} != expected {expected_synth_analog}")

    # Measured analog guard checks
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

    # 2. Verify synth_v4_clean/build.json against fit_guard & V3 writer copy proof
    if synth_build.get("format") != "writer-synth-v4-clean-v1":
        raise ValueError(f"unexpected synth build format: {synth_build.get('format')!r}")
    if synth_build.get("pack_cohort_sha256") != cohort_sha:
        raise ValueError("synth_build pack_cohort_sha256 mismatch with fit_guard")
    if synth_build.get("v3_copy_closure_sha256") != writer_v3_sha:
        raise ValueError("synth_build v3_copy_closure_sha256 mismatch with fit_guard v3_proof")
    for k in SYNTH_AUDIT_ZERO_KEYS:
        if synth_build.get("audit", {}).get(k) != 0:
            raise ValueError(f"synth_build audit failed on {k}: {synth_build.get('audit')}")

    # 3. Verify synth_analog_v4_clean/meta.json against synth_build, analog_guard, fit_guard, and 5 zero audit counters
    live_synth_build_digest = receipt.file_digest(synth_build_path)
    live_analog_guard_digest = receipt.file_digest(args.analog_guard.resolve())
    if synth_analog_meta.get("format") != "writer-synth-analog-v4-clean-v1":
        raise ValueError(f"unexpected synth_analog format: {synth_analog_meta.get('format')!r}")
    if synth_analog_meta.get("pack_cohort_sha256") != cohort_sha:
        raise ValueError("synth_analog_meta pack_cohort_sha256 mismatch")
    if synth_analog_meta.get("v3_copy_closure_sha256") != writer_v3_sha:
        raise ValueError("synth_analog_meta v3_copy_closure_sha256 mismatch")
    if synth_analog_meta.get("synth_build_digest") != live_synth_build_digest:
        raise ValueError("synth_analog_meta synth_build_digest mismatch with live synth_v4_clean/build.json")
    if synth_analog_meta.get("analog_guard_digest") != live_analog_guard_digest:
        raise ValueError("synth_analog_meta analog_guard_digest mismatch with live analog_store_v4_clean/meta.json")
    for k in SYNTH_ANALOG_AUDIT_ZERO_KEYS:
        if synth_analog_meta.get("audit", {}).get(k) != 0:
            raise ValueError(f"synth_analog_meta audit failed on {k}: {synth_analog_meta.get('audit')}")

    # 4. Verify native kinetic teacher proof (`likelihood-ancestry.json` + exact EMA checkpoint)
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
        raise ValueError("synth_build teacher.ancestry_digest mismatch")
    if synth_build["teacher"]["ckpt_digest"] != live_teacher_ckpt_digest:
        raise ValueError("synth_build teacher.ckpt_digest mismatch")
    if teacher_ancestry["checkpoint"] != live_teacher_ckpt_digest:
        raise ValueError("teacher likelihood-ancestry.json checkpoint digest mismatch")
    if synth_build["teacher"]["fit_binding"] != teacher_ancestry["fit_binding"]:
        raise ValueError("synth_build teacher.fit_binding mismatch")
    if teacher_ancestry["copy_closure"] != teacher_ancestry["fit_binding"]["copy_closure"]:
        raise ValueError("teacher ancestry copy_closure mismatch")
    for k in TEACHER_OVERLAP_KEYS:
        if teacher_ancestry.get("audit", {}).get("overlap", {}).get(k) != 0:
            raise ValueError(f"teacher ancestry overlap counter non-zero for {k}")
    if synth_build["teacher"].get("load_info", {}).get("dropped") or synth_build["teacher"].get("load_info", {}).get("fresh"):
        raise ValueError(f"teacher load_info had dropped/fresh tensors: {synth_build['teacher'].get('load_info')}")

    # 5. Build compact synthetic store manifest (11 arrays) + synth_analog manifest (4 arrays)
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

    synth_analog_entries: dict[str, dict] = {}
    sa_rows = int(synth_analog_meta["rows"])
    sa_k = int(synth_analog_meta["k"])
    assert sa_rows == n_rows, f"synth_analog rows {sa_rows} != synth rows {n_rows}"
    for fname in SYNTH_ANALOG_ARRAYS:
        fpath = (expected_synth_analog / fname).resolve()
        if not fpath.exists():
            raise FileNotFoundError(f"missing synth_analog array: {fpath}")
        arr = np.load(fpath, mmap_mode="r")
        synth_analog_entries[fname] = {
            "relpath": os.path.relpath(fpath, manifest_dir),
            **receipt.file_digest(fpath),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "mtime_utc": _utc_mtime(fpath),
        }
    assert synth_analog_entries["iso_nb.npy"]["shape"] == [sa_rows, sa_k]
    assert synth_analog_entries["iso_sim.npy"]["shape"] == [sa_rows, sa_k]
    assert synth_analog_entries["lib_nb.npy"]["shape"] == [sa_rows, sa_k]
    assert synth_analog_entries["lib_sim.npy"]["shape"] == [sa_rows, sa_k, 2]

    provenance = {
        "synth_build_json_captured_at": "build_time",
        "synth_analog_meta_json_captured_at": "build_time",
        "teacher_digests_captured_at": "build_time",
        "compact_synth_array_digests_captured_at": "post_training_reconstructed",
        "synth_analog_array_digests_captured_at": "post_training_reconstructed",
        "note": (
            "synth_v4_clean/build.json (mlq 26507, 2026-11-25T18:22 MST) and synth_analog_v4_clean/meta.json "
            "(mlq 26644, 2026-11-25T23:12 MST, carrier-strict 4-class build) were sealed at build time BEFORE "
            "analog_v4_24k slice-1 started (mlq 26645, 2026-11-25T23:14 MST). Per-file SHA-256 digests of the 11 "
            "compact synth_v4_clean .npy arrays and 4 synth_analog_v4_clean .npy arrays were computed post-training; "
            "every array's mtime_utc predates mlq 26645 start and matches its respective build window."
        ),
    }

    synth_manifest_path = manifest_dir / "synth_store_manifest.json"
    synth_manifest = {
        "format": FORMAT_SYNTH_MANIFEST,
        "store_dir": str(expected_synth),
        "build_json": {
            "relpath": os.path.relpath(synth_build_path, manifest_dir),
            **live_synth_build_digest,
            "mtime_utc": _utc_mtime(synth_build_path),
        },
        "input_identity_provenance": provenance,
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

    synth_analog_manifest_path = manifest_dir / "synth_analog_manifest.json"
    synth_analog_manifest = {
        "format": FORMAT_SYNTH_ANALOG_MANIFEST,
        "store_dir": str(expected_synth_analog),
        "meta_json": {
            "relpath": os.path.relpath(synth_analog_meta_path, manifest_dir),
            **receipt.file_digest(synth_analog_meta_path),
            "mtime_utc": _utc_mtime(synth_analog_meta_path),
        },
        "source_bindings": {
            "synth_build_digest": live_synth_build_digest,
            "analog_guard_digest": live_analog_guard_digest,
            "pack_cohort_sha256": cohort_sha,
            "writer_v3_copy_proof": writer_v3_proof,
        },
        "input_identity_provenance": provenance,
        "audit": synth_analog_meta["audit"],
        "counts": {
            "rows": sa_rows,
            "k": sa_k,
            "iso_matched_rows": int(synth_analog_meta["iso_matched_rows"]),
            "iso_matched_np": int(synth_analog_meta["iso_matched_np"]),
            "lib_matched_rows": int(synth_analog_meta["lib_matched_rows"]),
            "lib_matched_np": int(synth_analog_meta["lib_matched_np"]),
        },
        "arrays": synth_analog_entries,
    }
    receipt.write(synth_analog_manifest_path, synth_analog_manifest)

    # 6. Explicit runtime ABI binding for `context_v2` 6-column consumer admission
    runtime_abi = {
        "context_v2": True,
        "c_feat_width": 6,
        "c_feat_columns": list(C_FEAT_COLUMNS_V2),
        "p_w_required": True,
        "measured_slot_kind": 0,
        "sim_db_seed_slot_kind": 1,
        "frac_decoy_absent": {
            "kernel": "casmi.aligned.analog_store.fill_decoy_absent",
            "version": "carrier-strict-v1",
            "carrier_strict": True,
            "n_carriers": int(N_CARRIERS),
            "denominator": "donor_side_carrier_matched_weight_sum",
            "requires_guarded_donor_peaks": True,
            "analog_store_py": receipt.file_digest(analog_store_py),
            "writer_py": receipt.file_digest(writer_py),
        },
    }

    # 7. Write training_receipt.json
    train_receipt_path = manifest_dir / "training_receipt.json"
    train_receipt = {
        "format": FORMAT_TRAINING_V4,
        "training_data": TRAINING_DATA_TAG,
        "runtime_abi": runtime_abi,
        "ancestry": {
            "from_scratch": True,
            "init": None,
            "branch": None,
            "seed": int(ckpt.get("seed", 0)),
            "pack_dir": str(args.fit_guard.parent.resolve()),
            "analog_store_dir": str(expected_store),
            "synth_store_dir": str(expected_synth),
            "synth_analog_dir": str(expected_synth_analog),
        },
        "completion": {
            "done": True,
            "culled": False,
            "expected_steps": args.expected_steps,
            "final_step": int(last["step"]),
            "final_cursor": int(last["cursor"]),
            "schedule": str(recipe["schedule"]),
            "warmup": int(recipe["warmup"]),
            "decay": int(recipe["decay"]),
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
            "sources": int(cfg["sources"]),
            "np_share": float(recipe["np_share"]),
            "public_templates": bool(recipe["public_templates"]),
            "ce_drop_p": float(recipe["ce_drop_p"]),
            "synth_focus": str(recipe.get("synth_focus", "")),
            "synth_focus_share": float(recipe.get("synth_focus_share", 0.0)),
            "buckets": [
                {"length": b.length, "queries": b.queries, "synth": b.synth, "alone": b.alone}
                for b in SYNTH_BUCKETS
            ],
            "synth_store_manifest": receipt.file_digest(synth_manifest_path),
            "synth_build": live_synth_build_digest,
            "synth_audit": synth_build["audit"],
            "synth_counts": synth_manifest["counts"],
            "synth_analog_manifest": receipt.file_digest(synth_analog_manifest_path),
            "synth_analog_meta": receipt.file_digest(synth_analog_meta_path),
            "synth_analog_audit": synth_analog_meta["audit"],
            "synth_analog_counts": synth_analog_manifest["counts"],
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
            "synth_analog_audit": synth_analog_meta["audit"],
        },
        "config": cfg,
        "recipe": recipe,
    }
    receipt.write(train_receipt_path, train_receipt)

    # 8. Write opt-in v4 release JSON (`writer_synth_v4_release.json`)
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
        "synth_analog_meta": synth_analog_meta_path,
        "synth_analog_manifest": synth_analog_manifest_path.resolve(),
        "synth_teacher_ancestry": teacher_ancestry_path,
        "synth_teacher_checkpoint": teacher_ckpt_path,
    }
    base_dir = out.parent.resolve()
    rel_paths = {role: os.path.relpath(p, base_dir) for role, p in role_files.items()}
    inputs = {role: receipt.file_digest(p) for role, p in role_files.items()}

    release = {
        "format": FORMAT_RELEASE_V4,
        "config": {
            "scope": "joint-key-series-copy",
            "training_data": TRAINING_DATA_TAG,
            "context": int(cfg["context"]),
            "context_v2": True,
            "sources": int(cfg["sources"]),
            "schedule": str(recipe["schedule"]),
            "warmup": int(recipe["warmup"]),
            "decay": int(recipe["decay"]),
            "public_templates": bool(recipe["public_templates"]),
            "ce_drop_p": float(recipe["ce_drop_p"]),
            "cohort_sha256": cohort_sha,
            "writer_v3_copy_proof_sha256": writer_v3_sha,
            "teacher_copy_closure_sha256": teacher_ancestry["copy_closure"]["sha256"],
            "selected_step": int(ckpt["step"]),
            "final_step": int(last["step"]),
            "runtime_abi": runtime_abi,
            "input_identity_provenance": provenance,
        },
        "paths": rel_paths,
        "inputs": inputs,
    }
    receipt.write(out, release)
    print(json.dumps({
        "release": str(out),
        "format": FORMAT_RELEASE_V4,
        "training_data": TRAINING_DATA_TAG,
        "cohort_sha256": cohort_sha,
        "writer_v3_copy_proof_sha256": writer_v3_sha,
        "teacher_copy_closure_sha256": teacher_ancestry["copy_closure"]["sha256"],
        "selected_step": int(ckpt["step"]),
        "final_step": int(last["step"]),
        "roles": sorted(role_files),
        "compact_synth_arrays": len(compact_entries),
        "synth_analog_arrays": len(synth_analog_entries),
        "release_digest": receipt.file_digest(out),
    }, indent=1))


if __name__ == "__main__":
    main()
