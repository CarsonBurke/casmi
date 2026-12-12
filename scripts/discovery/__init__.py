from pathlib import Path

import casmi  # noqa: F401  (installs casmi._moved's import hook)

HERE = Path(__file__).resolve().parent


def sibling(name: str) -> Path:
    stem = name.split(".", 1)[0]
    group = stem.split("_", 1)[0]
    if stem == group and name.endswith(".py"):
        return HERE / group / "__init__.py"
    return HERE / group / name
