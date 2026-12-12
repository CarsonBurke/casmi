from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from scripts.inverse2.refit.paths import BENCH_PREPARED, DATA, TOOL_SRC

PREFIX = "runtime/src/"


def expected() -> dict[str, str]:
    files = json.loads((BENCH_PREPARED / "manifest.json").read_text())["files"]
    return {name.removeprefix(PREFIX): entry["sha256"] for name, entry in files.items() if name.startswith(PREFIX)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root: Path, wanted: dict[str, str]) -> None:
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if extra := sorted(present - wanted.keys()):
        raise ValueError(f"{root} holds files bench's manifest does not: {extra[:5]}")
    if missing := sorted(wanted.keys() - present):
        raise ValueError(f"{root} lacks {missing[:5]}")
    if changed := [name for name, digest in wanted.items() if sha256(root / name) != digest]:
        raise ValueError(f"{root} differs from bench's manifest in {changed[:5]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--copy", action="store_true", help=f"create {TOOL_SRC} first (it must not exist)")
    a = p.parse_args()
    wanted = expected()
    if a.copy:
        source = BENCH_PREPARED / "runtime/src"
        check(source, wanted)
        staging = TOOL_SRC.with_name(f".{TOOL_SRC.name}-copy")
        for name in wanted:
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, staging / name)
        check(staging, wanted)
        TOOL_SRC.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(TOOL_SRC)
    link = TOOL_SRC.parent / "data"
    if a.copy and not link.is_symlink():
        link.symlink_to(DATA, target_is_directory=True)
    if link.resolve() != DATA.resolve():
        raise ValueError(f"{link} must link to {DATA}")
    check(TOOL_SRC, wanted)
    print(f"{TOOL_SRC}: {len(wanted)} files equal to bench's sealed runtime/src")


if __name__ == "__main__":
    main()
