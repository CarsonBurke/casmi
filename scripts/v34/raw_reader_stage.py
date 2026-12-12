"""Build the V34 inference-only raw reader. Retain the printed identity separately."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from casmi.lab.layout import source_path
from scripts.kaggle.stage_v33_joint import _reflink_copy, collect_v33_import_closure
from scripts.v34 import raw_reader as runtime

FOLD = Path("runs/forward_v10_oof2fold/full/foldA/stage1")
ASSETS = {
    "assets/forward.pt": FOLD / "ema_best.pt",
    "assets/config.json": FOLD / "config.json",
    "assets/conditional.json": Path("data/tmp/v34_issue_physical_20261211/conditional.json"),
}
GRID = "casmi/v34/physical_grid.py"
RUNTIME = "casmi/v34/serving.py"


def stage(root, directory):
    repo = Path(__file__).resolve().parents[2]
    runtime.require(not directory.exists(), f"Output already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as work:
        snap, package = Path(work) / "source", Path(work) / "package"
        snap.mkdir()
        package.mkdir()
        cmd = ["git", "archive", runtime.BASE, "src/casmi"]
        with subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE) as process:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                archive.extractall(snap, filter="data")
            runtime.require(process.wait() == 0, "Missing projection source revision")
        # Keep the historical backbone frozen. The grid is pinned by PINS
        # and the active orchestration is sealed alongside raw_reader.py.
        for path in (GRID, RUNTIME):
            _reflink_copy(source_path(path, root), snap / "src" / path)
        _reflink_copy(Path(runtime.__file__), package / "raw_reader.py")
        for key in runtime.PINS:
            if key != GRID:
                _reflink_copy(root / ASSETS.get(key, key), package / key)
        for folder in ("scripts", "scripts/v33", "scripts/v34"):
            (package / folder / "__init__.py").touch()
        closure = collect_v33_import_closure(
            snap,
            entry_script=package / "raw_reader.py",
            extra_modules=(
                "casmi.v33.async_pack",
                "casmi.v33.joint_forward_pairformer",
                "casmi.v33.pass1_io",
                "casmi.v34.physical_grid",
            ),
        )
        for path in closure:
            _reflink_copy(path, package / path.relative_to(snap / "src"))
        files = runtime.inventory(package)
        runtime.require(files.get(RUNTIME) == runtime.digest(source_path(RUNTIME, root)), "Missing runtime")
        manifest = {"schema": runtime.SCHEMA, "projection_base": runtime.BASE, "files": files}
        (package / runtime.MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        sha = runtime.digest(package / runtime.MANIFEST)
        runtime.verify(package, sha)
        size = sum((package / name).stat().st_size for name in files)
        package.rename(directory)
    return {"manifest_sha256": sha, "files": len(files), "bytes": size, "casmi_py": len(closure)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps(stage(args.root, args.directory)))
