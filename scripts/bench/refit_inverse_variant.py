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

MODULES = ("model", "train", "data", "collate", "store")


def seal(base: Path, patch: Path, out: Path, *, modules: tuple[str, ...] = ("model",),
         loader_workers: int | None = None, ema_epochs: list[int] | None = None) -> None:
    original = check_prepared(base)
    sources = {f"runtime/src/casmi/inverse/{module}.py" for module in modules}
    allowed = set(sources)
    config_overrides = {}
    if loader_workers is not None:
        config_overrides["workers"] = loader_workers
    if ema_epochs:  # epoch selection: raw and EMA candidates at these epochs' ends (`InverseTrainConfig`)
        config_overrides["ema_selection_epochs"] = ema_epochs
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
    p.add_argument("--ema-selection-epochs", type=int, nargs="+")
    a = p.parse_args()
    base, patch, out = a.base.resolve(), a.patch.resolve(), a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    seal(base, patch, out, modules=tuple(a.module or ["model"]), loader_workers=a.loader_workers,
         ema_epochs=a.ema_selection_epochs)


if __name__ == "__main__":
    main()
