"""Run a local Kaggle phase with private, read-only views of its datasets."""

import os
import sys
from pathlib import Path


def mount_command(command: list[str]) -> list[str]:
    """Bind the input directory and its dataset targets read-only without changing their file modes."""
    inputs = Path(os.environ["CASMI_INPUT"])
    mounts = sorted({inputs, *(p.resolve(strict=True) for p in inputs.iterdir())})
    return ["bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev", "--ro-bind", "/proc", "/proc",
            "--ro-bind", "/sys", "/sys", "--bind", "/run", "/run",
            *(a for p in mounts for a in ("--ro-bind", str(p), str(p))), "--", *command]


if __name__ == "__main__":
    os.execvp("bwrap", mount_command(sys.argv[1:]))
