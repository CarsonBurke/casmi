"""Carry the native step-zero forward checkpoint into the admitted resident runtime."""

import argparse
import json
from pathlib import Path
import tempfile

import torch

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.forward.refit import PreparedFit, require_resident_admission, resident_binding


def migrate(fit_dir: Path, resident: Path, original: Path, out: Path) -> None:
    admission = require_resident_admission(fit_dir, resident)
    checkpoint = original / "last.pt"
    checkpoint_id = receipt.file_digest(checkpoint)
    if checkpoint_id != admission["initial"]:
        raise ValueError("the native initial state differs from the resident admission")
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    original_binding = json.loads((original / "refit.json").read_text())
    progress = ("step", "batches", "epoch", "in_epoch", "in_part")
    run_state = json.loads((original / "run_state.json").read_text())
    if (state["split_binding"] != original_binding or any(state[key] for key in progress) or
            any(run_state[key] != state[key] for key in progress)):
        raise ValueError("resident rebind requires the claimed native checkpoint before any update")
    before, after = dict(original_binding), dict(fit.binding)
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
        receipt.write(staged / "refit.json", fit.binding)
        receipt.write(staged / "run_state.json", run_state)
        receipt.write(staged / "initial-migration.json", {"native_checkpoint": checkpoint_id,
                      "native_binding": receipt.file_digest(original / "refit.json"),
                      "resident_admission": receipt.file_digest(resident / "admission.json"),
                      "migrated_checkpoint": receipt.file_digest(staged / "last.pt"), "step": 0})
        staged.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "resident", "original", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    a = parser.parse_args()
    migrate(a.fit.resolve(), a.resident.resolve(), a.original.resolve(), a.out.resolve())


if __name__ == "__main__":
    main()
