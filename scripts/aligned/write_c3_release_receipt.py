"""Emit a `c3-writer-release-v1` receipt matching `casmi.aligned.feedback_contract.verify_writer_release`.

Strict completion & ancestry guard:
  - Requires `best.pt`, `last.pt`, and `status.json` to ALL exist (rejects partial/in-progress slices).
  - Enforces `status["done"] is True`, `status["culled"] is False`, `status["step"] == status["steps"] == expected_steps`,
    `last["step"] == expected_steps`, and `last["recipe"]["steps"] == expected_steps`.
  - Enforces from-scratch ancestry (`not recipe["init"]`, `not recipe["branch"]`), `holdout == cohort_sha256` on both
    `best.pt` and `last.pt`, and exact guarded `analog_store` + `fit_guard` ancestry with 0 embargo hits.
  - Binds `status.json` and `last.pt` SHA-256 digests into `training_receipt.json` and emits `writer_release.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from casmi import receipt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v2_clean"
DEFAULT_FIT_GUARD = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded/fit_guard.json"
DEFAULT_ANALOG_GUARD = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean/meta.json"
DEFAULT_C3 = ROOT / "data/tmp/c3_search_20261124/inputs/manifest.json"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_GUARD_ROWS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_rows.npy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--fit-guard", type=Path, default=DEFAULT_FIT_GUARD)
    ap.add_argument("--analog-guard", type=Path, default=DEFAULT_ANALOG_GUARD)
    ap.add_argument("--c3", type=Path, default=DEFAULT_C3)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--expected-steps", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=None, help="Release JSON path (default: <run>/writer_release.json)")
    args = ap.parse_args()

    out = args.out or (args.run / "writer_release.json")
    ckpt_path = args.run / "best.pt"
    last_path = args.run / "last.pt"
    status_path = args.run / "status.json"
    for req in (ckpt_path, last_path, status_path, args.fit_guard, args.analog_guard, args.c3, args.guard_keys, args.guard_rows):
        if not req.exists():
            raise FileNotFoundError(f"missing required release input: {req}")

    status = json.loads(status_path.read_text())
    if status.get("done") is not True or status.get("culled") is not False:
        raise ValueError(f"refusing incomplete/culled run release: status={status}")
    if int(status.get("step", -1)) != args.expected_steps or int(status.get("steps", -1)) != args.expected_steps:
        raise ValueError(f"status step/steps {status.get('step')}/{status.get('steps')} != expected {args.expected_steps}")

    fit_guard = json.loads(args.fit_guard.read_text())
    analog_guard = json.loads(args.analog_guard.read_text())
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    last = torch.load(last_path, map_location="cpu", weights_only=False)

    cohort_sha = fit_guard["cohort_sha256"]
    if ckpt.get("holdout") != cohort_sha or last.get("holdout") != cohort_sha:
        raise ValueError(f"checkpoint holdout mismatch: best={ckpt.get('holdout')} last={last.get('holdout')} guard={cohort_sha}")
    if int(last.get("step", -1)) != args.expected_steps:
        raise ValueError(f"last.pt step {last.get('step')} != expected {args.expected_steps}")
    if int(ckpt.get("step", -1)) > args.expected_steps or int(ckpt.get("step", -1)) <= 0:
        raise ValueError(f"invalid best.pt step {ckpt.get('step')}")

    recipe = last.get("recipe")
    if not isinstance(recipe, dict):
        raise ValueError("last.pt missing recipe dict")
    if int(recipe.get("steps", -1)) != args.expected_steps:
        raise ValueError(f"recipe.steps {recipe.get('steps')} != expected {args.expected_steps}")
    if recipe.get("init") or recipe.get("branch"):
        raise ValueError(f"unsafe initializer/branch in clean release: init={recipe.get('init')!r} branch={recipe.get('branch')!r}")
    if recipe.get("synth"):
        raise ValueError(f"uncertified synthetic store in clean release: synth={recipe.get('synth')!r} (must be empty)")
    if recipe.get("holdout"):
        raise ValueError(f"expected signed fit_guard pack (empty recipe.holdout), got {recipe.get('holdout')!r}")
    expected_store = args.analog_guard.parent.resolve()
    actual_store = (ROOT / recipe.get("analog_store", "")).resolve()
    if actual_store != expected_store:
        raise ValueError(f"recipe.analog_store {actual_store} != expected {expected_store}")

    if analog_guard.get("pack_cohort_sha256") != cohort_sha:
        raise ValueError("analog_guard pack_cohort_sha256 mismatch")
    if (ROOT / analog_guard.get("pack", "")).resolve() != args.fit_guard.parent.resolve():
        raise ValueError(f"analog_guard pack {analog_guard.get('pack')} != fit_guard parent {args.fit_guard.parent}")
    for k in (
        "guarded_train_scans_in_cc",
        "v3_copy_closed_scans_in_cc",
        "v3_copy_closed_owners_in_clean_lib",
        "forbidden_keys_in_clean_lib",
        "train_nb_embargo_hits",
        "eval_analogs_embargo_hits",
    ):
        if analog_guard.get("audit", {}).get(k) != 0:
            raise ValueError(f"analog_guard audit failed on {k}: {analog_guard.get('audit')}")
    if analog_guard.get("audit", {}).get("legacy_v1_v2_used") is not False:
        raise ValueError("analog_guard audit failed: legacy_v1_v2_used is not False")
    if not fit_guard.get("inputs", {}).get("v3_copy_closure", {}).get("v3_proof"):
        raise ValueError("fit_guard missing v3_copy_closure proof!")
    if analog_guard.get("v3_copy_closure_sha256") != fit_guard["inputs"]["v3_copy_closure"]["v3_proof"]["sha256"]:
        raise ValueError("analog_guard v3_copy_closure_sha256 mismatch with fit_guard!")

    train_receipt_path = out.parent / "training_receipt.json"
    train_receipt = {
        "format": "c3-writer-training-receipt-v1",
        "ancestry": {
            "from_scratch": True,
            "init": None,
            "branch": None,
            "seed": int(ckpt.get("seed", 0)),
            "pack_dir": str(args.fit_guard.parent.resolve()),
            "analog_store_dir": str(expected_store),
        },
        "completion": {
            "done": True,
            "culled": False,
            "expected_steps": args.expected_steps,
            "final_step": int(last["step"]),
            "final_cursor": int(last["cursor"]),
            "status_json": receipt.file_digest(status_path),
            "last_pt": receipt.file_digest(last_path),
        },
        "selection": {
            "best_step": int(ckpt["step"]),
            "best_cursor": int(ckpt["cursor"]),
            "s1_own_rr_sel": float(ckpt.get("dev", {}).get("s1", {}).get("slice", {}).get("own", {}).get("rr", {}).get("sel", 0.0)),
            "s1_blind_own_rr_sel": float(ckpt.get("dev", {}).get("s1", {}).get("blind", {}).get("own", {}).get("rr", {}).get("sel", 0.0)),
            "s1_queries_dropped": int(fit_guard["counts"]["s1_queries_dropped"]),
        },
        "copy_and_series_guard": {
            "cohort_sha256": cohort_sha,
            "v3_copy_closure": fit_guard["inputs"]["v3_copy_closure"],
            "counts": fit_guard["counts"],
            "analog_audit": analog_guard["audit"],
        },
        "config": ckpt["config"],
        "recipe": recipe,
    }
    receipt.write(train_receipt_path, train_receipt)

    role_files = {
        "checkpoint": ckpt_path.resolve(),
        "training_receipt": train_receipt_path.resolve(),
        "fit_guard": args.fit_guard.resolve(),
        "c3": args.c3.resolve(),
        "guard_keys": args.guard_keys.resolve(),
        "guard_rows": args.guard_rows.resolve(),
        "analog_guard": args.analog_guard.resolve(),
    }
    base_dir = out.parent.resolve()
    rel_paths = {role: os.path.relpath(p, base_dir) for role, p in role_files.items()}
    inputs = {role: receipt.file_digest(p) for role, p in role_files.items()}

    release = {
        "format": "c3-writer-release-v1",
        "config": {
            "scope": "joint-key-series-copy",
            "context": int(ckpt["config"]["context"]),
            "cohort_sha256": cohort_sha,
        },
        "paths": rel_paths,
        "inputs": inputs,
    }
    receipt.write(out, release)
    from casmi.aligned.feedback_contract import verify_writer_release
    verify_writer_release(out)
    print(json.dumps({"release": str(out), "cohort_sha256": cohort_sha, "final_step": int(last["step"]), "best_step": int(ckpt["step"]), "verified": True}, indent=1))


if __name__ == "__main__":
    main()
