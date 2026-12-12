"""What a scientific output was computed from: a content-addressed receipt of its inputs, configuration and code.

A cache keyed on less than an output's full dependencies silently reuses it after one of the rest changes (a
path's size and mtime survive a rewrite; a judge keyed on its arm tables misses a changed calibration table,
query table or likelihood setting), and a resumed bag can mix fits of different definitions. A receipt binds
everything the output depends on:

  inputs   the sha256 and size of each input file, by role
  config   every setting that changes the result (the caller leaves out those that only select work, such as
           which fits of a bag run in this process)
  source   the sha256 of each `casmi` module the process has loaded and of the script it runs (`__main__`: a
           module run with `-m`, or a driver script), so the code that ran is bound and an edit to an unrelated
           module is not
  versions the libraries whose numerics the output depends on

`require` compares a stored receipt with the current one and names every difference; a cache is reused only on
equality. Hashing reads each input once (about a second per GB).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

VERSIONS = ("numpy", "polars", "lightgbm", "rdkit", "torch")
CHUNK = 1 << 24
IDENTITY_REBIND = "CASMI_FILE_IDENTITY_REBIND"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def raw_file_identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


@lru_cache(maxsize=1)
def _rebound_files(proof: str) -> dict:
    value = json.loads(Path(proof).read_bytes())
    if value["format"] != "casmi-file-identity-rebind-v1" or value["boot_id"] != BOOT_ID.read_text().strip():
        raise ValueError("artifact rebind is outside its verified system boot")
    return value["files"]


def _checked_identity(path: Path) -> tuple[list[int], list[int], list[list[int]]]:
    live = raw_file_identity(path)
    proof = os.environ.get(IDENTITY_REBIND)
    entry = _rebound_files(proof).get(str(path.resolve())) if proof else None
    if entry is None:
        return live, live, []
    recorded, rebound = entry["original"], entry["current"]
    content = entry.get("content")
    aliases = entry.get("aliases", [])
    strict = rebound[1:] == recorded[1:]
    if (live != rebound or rebound[1:4] != recorded[1:4]
            or (not strict or aliases) and (content is None or file_digest(path) != content)
            or any(alias[1:] != recorded[1:] for alias in aliases)):
        raise ValueError(f"rebound physical artifact changed: {path}")
    return live, recorded, aliases


def file_identity(path: Path) -> list[int]:
    """Use an archived identity for an individually audited, unchanged file."""
    return _checked_identity(path)[1]


def matches_file_identity(path: Path, expected: list[int]) -> bool:
    """Accept individually byte-verified aliases from an earlier device mapping."""
    live, recorded, aliases = _checked_identity(path)
    return expected in (live, recorded, *aliases)


def file_digest(path: Path) -> dict[str, Any]:
    """sha256 and size of `path`'s bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def frame_digest(frame: pl.DataFrame) -> str:
    """sha256 of a numeric table's columns and values (row order included), independent of how it was stored.
    Only numeric columns without nulls have a fixed byte form (an object array's bytes are pointers)."""
    h = hashlib.sha256(json.dumps(frame.schema.to_python(), default=str).encode())
    for name in frame.columns:
        col = frame[name]
        assert col.dtype.is_numeric() and not col.null_count(), f"frame_digest needs numeric non-null columns: {name}"
        h.update(name.encode())
        h.update(np.ascontiguousarray(col.to_numpy()).tobytes())
    return h.hexdigest()


def source_digests() -> dict[str, str]:
    """sha256 of the file of every loaded `casmi` module, by module name, and of the running script (`__main__`,
    keyed by its module name under `-m`, else its file name), which `sys.modules` lists only as `__main__`. A module
    is keyed by its current name: `sys.modules` lists a moved one under its former name too (`casmi._moved`)."""
    from casmi import _moved

    out = {}
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path is None:
            continue
        if name == "__main__":
            spec = getattr(module, "__spec__", None)
            name = _moved.canonical(spec.name) if spec is not None else Path(path).name
        elif getattr(module, "__name__", name) != name:
            continue  # a former name of a module listed under its own
        if name == "casmi" or name.startswith("casmi.") or module is sys.modules.get("__main__"):
            out[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return out


def versions(names: Iterable[str] = VERSIONS) -> dict[str, str]:
    """Installed versions of those of `names` this process has imported."""
    return {n: importlib.metadata.version(n) for n in names if n in sys.modules}


def receipt(inputs: Mapping[str, Path | Iterable[Path]], config: Mapping[str, Any],
            tables: Mapping[str, pl.DataFrame] | None = None) -> dict[str, Any]:
    """The receipt of an output computed from the files `inputs` (role -> path, or an ordered list of paths), the
    in-memory `tables` it derives and depends on (role -> table, e.g. a fold map) and `config` (JSON-serialisable;
    paths become strings). Call it once the computation's modules are imported, so `source` covers them."""
    files = {role: file_digest(Path(p)) if isinstance(p, str | Path) else [file_digest(Path(q)) for q in p]
             for role, p in inputs.items()}
    return {"inputs": files, "tables": {role: frame_digest(t) for role, t in (tables or {}).items()},
            "config": json.loads(json.dumps(dict(config), default=str)),
            "source": source_digests(), "versions": versions()}


def differences(stored: Mapping[str, Any], current: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted keys at which two receipts differ. A module is compared by its current name, so a receipt written
    before a module moved (`casmi._moved`) still matches its unchanged bytes."""
    from casmi import _moved

    stored = {_moved.canonical(k) if isinstance(k, str) else k: v for k, v in stored.items()}
    current = {_moved.canonical(k) if isinstance(k, str) else k: v for k, v in current.items()}
    out = []
    for key in sorted(set(stored) | set(current)):
        a, b = stored.get(key), current.get(key)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            out += differences(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def require(path: Path, current: Mapping[str, Any]) -> None:
    """Claim `path` for `current` if no receipt is there; otherwise raise unless the stored one is equal, naming
    what changed (a cache next to `path` must then be recomputed into a new location, not resumed). Processes
    starting together (a bag split across jobs) race safely: one claims, the others compare with its receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staged(path, current)
    try:
        os.link(tmp, path)  # atomic, and fails if another process claimed `path` first
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    changed = differences(json.loads(path.read_text()), current)
    if changed:
        raise ValueError(f"{path} was computed from other dependencies; changed: {', '.join(changed)}")


def write(path: Path, current: Mapping[str, Any]) -> None:
    """The receipt `current` to `path`, whole or not at all."""
    _staged(path, current).replace(path)


def _staged(path: Path, current: Mapping[str, Any]) -> Path:
    """`current` written to a file of its own beside `path`."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(current, indent=1, sort_keys=True))
    return Path(tmp)
