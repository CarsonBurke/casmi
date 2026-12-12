"""Discovery scripts, one directory per arm family: `<prefix>/<prefix>_<rest>.py`, the arm's first word
(`casmi.lab.layout`). A script's former name, `scripts.discovery.<prefix>_<rest>`, still imports: importing `casmi`
installs the hook that resolves it (`casmi._moved`)."""

from pathlib import Path

import casmi  # noqa: F401  (installs casmi._moved's import hook)

HERE = Path(__file__).resolve().parent


def sibling(name: str) -> Path:
    """The file of the discovery script `name` (a file name, `observed_bank.py`), in its group: where a script
    once found another beside it (`Path(__file__).with_name(name)`)."""
    stem = name.split(".", 1)[0]
    group = stem.split("_", 1)[0]
    if stem == group and name.endswith(".py"):
        return HERE / group / "__init__.py"
    return HERE / group / name
