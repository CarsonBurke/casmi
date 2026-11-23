"""Carry a native or paused resident forward checkpoint into a newly admitted loader."""

import argparse
import json
import math
from pathlib import Path
import tempfile

import torch

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.forward.refit import PreparedFit, require_resident_admission, resident_binding


def migrate(fit_dir: Path, resident: Path, original: Path, out: Path, prior_admission: Path | None = None) -> None:
    admission = require_resident_admission(fit_dir, resident)
    checkpoint = original / "last.pt"
    checkpoint_id = receipt.file_digest(checkpoint)
    if checkpoint_id != admission["initial"]:
        raise ValueError("the preserved checkpoint differs from the resident admission")
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    original_binding = json.loads((original / "refit.json").read_text())
    progress = ("step", "batches", "epoch", "in_epoch", "in_part")
    run_state = json.loads((original / "run_state.json").read_text())
    best_value = state["best"] if math.isfinite(state["best"]) else None
    if (state["split_binding"] != original_binding or
            any(run_state[key] != state[key] for key in (*progress, "status", "selection_metric")) or
            run_state["best"] != best_value or run_state["evaluations"] != len(state["evaluations"])):
        raise ValueError("the checkpoint and claimed progress differ")
    before, after = dict(original_binding), dict(fit.binding)
    previous = {}
    restore_best = False
    if prior_admission is None:
        if any(state[key] for key in progress):
            raise ValueError("a native rebind requires the step-zero checkpoint")
    else:
        prior = json.loads(prior_admission.read_text())
        prior_id = receipt.file_digest(prior_admission)
        migration = original / "resume-migration.json"
        if not migration.is_file():
            migration = original / "initial-migration.json"
        if json.loads(migration.read_text())["resident_admission"] != prior_id:
            raise ValueError("the prior admission does not match the original resident run")
        if state["status"] != "paused" or any(prior[name] != admission[name] for name in ("fit", "resident", "content_seal")):
            raise ValueError("the paused state and both admissions must bind the same inputs")
        old_fields = {"resident_path": str(resident), "resident_inputs": prior["resident"],
                      "resident_seal": prior["content_seal"], "resident_code": prior["resident_code"]}
        if "window_capacity" in prior:
            old_fields["resident_window_capacity"] = prior["window_capacity"]
        if (not prior["passed"] or prior["trainer"] != before["trainer_source"] or
                any(before.pop(name, None) != value for name, value in old_fields.items())):
            raise ValueError("the prior admission did not qualify the paused loader")
        previous["prior_admission"] = prior_id
        restore_best = run_state["best"] is not None
    source, target = before.pop("trainer_source"), after.pop("trainer_source")
    loader_modules = {"casmi.forward.train", "casmi.cuda_graph"}
    if (before != after or source["runtime"] != target["runtime"] or
            {k: v for k, v in source["modules"].items() if k not in loader_modules}
            != {k: v for k, v in target["modules"].items() if k not in loader_modules}):
        raise ValueError("resident rebind cannot change the native recipe, input rows or core model code")
    fit.binding.update(resident_binding(fit_dir, resident))
    state["split_binding"] = fit.binding
    state["config"] = state["config"] | {"run_dir": str(out), "workers": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        staged = Path(tmp)
        save_atomic(state, staged / "last.pt")
        if restore_best:
            old_best = original / "best.pt"
            best = torch.load(old_best, map_location="cpu", mmap=True, weights_only=False)
            if (best["split_binding"] != original_binding or best["step"] > state["step"] or
                    best["shape"] != state["shape"] or best["selection_metric"] != state["selection_metric"] or
                    best["selection_value"] != state["best"]):
                raise ValueError("the prior selected weights belong to another run or batch shape")
            best["split_binding"] = fit.binding
            best["config"] = best["config"] | {"run_dir": str(out), "workers": 0}
            save_atomic(best, staged / "best.pt")
            previous.update(prior_best=receipt.file_digest(old_best), migrated_best=receipt.file_digest(staged / "best.pt"))
        receipt.write(staged / "refit.json", fit.binding)
        receipt.write(staged / "run_state.json", run_state)
        name = "resume-migration.json" if prior_admission is not None else "initial-migration.json"
        receipt.write(staged / name, {"native_checkpoint": checkpoint_id, **previous,
                      "native_binding": receipt.file_digest(original / "refit.json"),
                      "resident_admission": receipt.file_digest(resident / "admission.json"),
                      "migrated_checkpoint": receipt.file_digest(staged / "last.pt"), "step": state["step"]})
        staged.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "resident", "original", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--prior-admission", type=Path, help="the archived admission of an already paused resident fit")
    a = parser.parse_args()
    migrate(a.fit.resolve(), a.resident.resolve(), a.original.resolve(), a.out.resolve(), a.prior_admission)


if __name__ == "__main__":
    main()
