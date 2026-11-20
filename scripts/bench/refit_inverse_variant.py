"""Bind a verified equivalent inverse implementation to the same prepared fit inputs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from casmi import receipt, usage
from scripts.bench.refit_inverse import check_prepared

SOURCE = "runtime/src/casmi/inverse/model.py"


def seal(base: Path, patch: Path, out: Path) -> None:
    original = check_prepared(base)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        with usage.Scope(whole=True) as scope:
            for path in base.iterdir():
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
                if got != expected and name != SOURCE:
                    raise ValueError(f"the inverse implementation also changed {name}")
            fresh = receipt.file_digest(stage / SOURCE)
            if fresh == updated[SOURCE]:
                raise ValueError("the proposed inverse implementation made no source change")
            updated[SOURCE] = fresh
            extra = [p for p in runtime.rglob("*") if p.is_file() and str(p.relative_to(stage)) not in updated]
            if extra:
                raise ValueError(f"the inverse implementation added unexpected files: {extra}")
        result = original | {"files": updated, "implementation": {"base": receipt.file_digest(base / "manifest.json"),
                             "patch": receipt.file_digest(patch), "module": SOURCE}, "implementation_scope": scope.report()}
        receipt.write(stage / "manifest.json", result)
        check_prepared(stage)
        stage.rename(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "patch", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    base, patch, out = a.base.resolve(), a.patch.resolve(), a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    seal(base, patch, out)


if __name__ == "__main__":
    main()
