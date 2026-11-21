"""Bind a verified equivalent inverse implementation to the same prepared fit inputs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from casmi import receipt, usage
from scripts.bench.refit_inverse import check_prepared

MODULES = ("model", "train", "data")


def seal(base: Path, patch: Path, out: Path, *, modules: tuple[str, ...] = ("model",),
         loader_workers: int | None = None, staged_batches: Path | None = None,
         staged_selection: bool = False, ema_epochs: list[int] | None = None,
         eval_reserve_minutes: float | None = None) -> None:
    original = check_prepared(base)
    sources = {f"runtime/src/casmi/inverse/{module}.py" for module in modules}
    allowed = set(sources)
    config_overrides = {}
    if loader_workers is not None:
        config_overrides["workers"] = loader_workers
    if staged_batches is not None:
        config_overrides["staged_batches"] = str(staged_batches)
    if staged_selection:
        if staged_batches is None:
            raise ValueError("staged selection requires the matching training spool")
        selected = staged_batches / "selection/manifest.json"
        if json.loads(selected.read_text())["prepared"] != receipt.file_digest(base / "manifest.json"):
            raise ValueError("staged selection describes a different prepared inverse")
        config_overrides["staged_selection_sha256"] = receipt.file_digest(selected)["sha256"]
    if ema_epochs:
        if not staged_selection:
            raise ValueError("EMA-only selection requires the selected manifest")
        config_overrides["staged_ema_epochs"] = ema_epochs
    if eval_reserve_minutes is not None:
        if not staged_selection or eval_reserve_minutes <= 0:
            raise ValueError("a positive revised reserve requires staged selection")
        config_overrides["session_eval_reserve_minutes"] = eval_reserve_minutes
    if config_overrides:
        allowed.add("config.json")
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        with usage.Scope(whole=True) as scope:
            for path in base.iterdir():
                if path.name == "config.json" and config_overrides:
                    config = json.loads(path.read_text())
                    receipt.write(stage / path.name, config | config_overrides)
                    continue
                if path.name not in ("manifest.json", "runtime"):
                    (stage / path.name).symlink_to(path, target_is_directory=path.is_dir())
            runtime = stage / "runtime"
            shutil.copytree(base / "runtime/src", runtime / "src",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi"))
            (runtime / "data").symlink_to(Path(original["data"]), target_is_directory=True)
            subprocess.run(["patch", "--dry-run", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
                           cwd=runtime, check=True)
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
                           cwd=runtime, check=True)
            updated = dict(original["files"])
            for name, expected in updated.items():
                got = receipt.file_digest(stage / name)
                if got != expected and name not in allowed:
                    raise ValueError(f"the inverse implementation also changed {name}")
            if all(receipt.file_digest(stage / source) == updated[source] for source in sources):
                raise ValueError("the proposed inverse implementation made no source change")
            updated.update({name: receipt.file_digest(stage / name) for name in allowed})
            extra = [p for p in runtime.rglob("*") if p.is_file() and str(p.relative_to(stage)) not in updated]
            if extra:
                raise ValueError(f"the inverse implementation added unexpected files: {extra}")
        implementation = {"base": receipt.file_digest(base / "manifest.json"), "patch": receipt.file_digest(patch),
                          "modules": sorted(sources), "loader_workers": loader_workers}
        result = original | {"files": updated, "implementation": implementation, "implementation_scope": scope.report()}
        receipt.write(stage / "manifest.json", result)
        check_prepared(stage)
        stage.rename(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "patch", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--module", choices=MODULES, action="append")
    p.add_argument("--loader-workers", type=int, choices=range(1, 13))
    p.add_argument("--staged-batches", type=Path)
    p.add_argument("--staged-selection", action="store_true")
    p.add_argument("--ema-selection-epochs", type=int, nargs="+")
    p.add_argument("--eval-reserve-minutes", type=float)
    a = p.parse_args()
    base, patch, out = a.base.resolve(), a.patch.resolve(), a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    seal(base, patch, out, modules=tuple(a.module or ["model"]), loader_workers=a.loader_workers,
         staged_batches=a.staged_batches.resolve() if a.staged_batches is not None else None,
         staged_selection=a.staged_selection, ema_epochs=a.ema_selection_epochs,
         eval_reserve_minutes=a.eval_reserve_minutes)


if __name__ == "__main__":
    main()
