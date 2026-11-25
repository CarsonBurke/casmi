"""Train matched acquisition and rearrangement arms from the guarded resident inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import receipt, usage
from casmi.cache import locked
from casmi.config import apply_overrides
from casmi.forward import train as native
from casmi.forward.refit import PreparedFit, yield_signal
from casmi.forward.residual_resident import Geometry
from casmi.forward.resident_data import ResidentInputs


def run(fit_path: Path, resident_path: Path, run_path: Path, guard_path: Path, geometry_path: Path | None) -> None:
    fit = PreparedFit.open(fit_path)
    fit.require_whole_source()
    guard_sig = receipt.file_digest(guard_path)
    if (json.loads(guard_path.read_text())["format"] != 2 or
            fit.manifest.get("simdata_inputs", {}).get("guard") != guard_sig or
            fit.binding.get("simdata_guard") != guard_sig or not fit.binding.get("simdata_outer_keys")):
        raise ValueError("the fit lacks the verified simdata identity and mirror embargo")
    resident = ResidentInputs.open(resident_path, fit_path)
    admission_path = resident_path / "admission.json"
    admission = json.loads(admission_path.read_text())
    if (not admission.get("passed") or admission["fit"] != receipt.file_digest(fit_path / "manifest.json") or
            admission["resident"] != receipt.file_digest(resident_path / "manifest.json") or
            admission["content_seal"] != receipt.file_digest(resident_path / "content-seal.json")):
        raise ValueError("the compact input is missing its native geometry admission")
    for relative in ("resident.py", "resident_data.py"):
        current = Path(native.__file__).parent / relative
        if admission["resident_code"][f"forward/{relative}"] != receipt.file_digest(current):
            raise ValueError(f"the admitted base resident code changed: {relative}")
    geometry = Geometry.open(geometry_path, fit_path, resident_path, len(resident.scans)) if geometry_path else None
    cfg = native.TrainConfig(run_dir=str(run_path), molstore=str(fit.data / "molstore/corpus"),
                             splits=str(fit.data / "splits"), workers=0, checkpoint_minutes=4, session_minutes=14)
    apply_overrides(cfg, fit.manifest["recipe"])
    if cfg.init or cfg.fit_lib or cfg.ranking_manifest or cfg.architecture != "graph":
        raise ValueError("simdata arms require a fresh graph model and internal validation selection")
    cfg.acquisition_augmentation = True
    cfg.model.library = False
    cfg.model.rearrangement_terms = geometry.terms if geometry else 0

    source = Path(native.__file__).parent
    code = ("acquisition.py", "graph.py", "likelihood.py", "model.py", "rearrangement.py", "residual_resident.py", "train.py")
    fit.binding.update(simdata_variant={"mode": "rearrangement" if geometry else "acquisition",
                       "admission": receipt.file_digest(admission_path),
                       "residual_geometry": geometry.binding if geometry else None,
                       "launcher": receipt.file_digest(Path(__file__)),
                       "code": {f: receipt.file_digest(source / f) for f in code}})
    run_path.mkdir(parents=True, exist_ok=True)
    with yield_signal() as request, locked(run_path / ".fit.lock"), usage.Scope(whole=True) as scope:
        claim = run_path / "fit-binding.json"
        if not claim.exists() and any(p.name != ".fit.lock" for p in run_path.iterdir()):
            raise ValueError("existing run lacks the scientific input binding")
        receipt.require(claim, fit.binding)
        try:
            native.train(cfg, refit=fit, yield_requested=request, resident_inputs=resident,
                         resident_window_capacity=admission["window_capacity"], residual_geometry=geometry)
        except SystemExit as stop:
            if stop.code != native.AUTOCULL_EXIT:
                raise
        state = json.loads((run_path / "run_state.json").read_text())
        receipt.write(run_path / f"usage-{state['step']}.json", scope.report())
        if state["status"] not in {"completed", "culled"} or not (run_path / "best.pt").is_file():
            raise RuntimeError(f"forward run has no terminal selected checkpoint: {state['status']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "resident", "run"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--guard", type=Path, required=True)
    ap.add_argument("--geometry", type=Path)
    args = ap.parse_args()
    run(args.fit.resolve(), args.resident.resolve(), args.run.resolve(), args.guard, args.geometry)


if __name__ == "__main__":
    main()
