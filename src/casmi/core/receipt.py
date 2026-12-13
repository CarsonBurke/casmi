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
    return _checked_identity(path)[1]


def matches_file_identity(path: Path, expected: list[int]) -> bool:
    live, recorded, aliases = _checked_identity(path)
    return expected in (live, recorded, *aliases)


def file_digest(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def frame_digest(frame: pl.DataFrame) -> str:
    h = hashlib.sha256(json.dumps(frame.schema.to_python(), default=str).encode())
    for name in frame.columns:
        col = frame[name]
        assert col.dtype.is_numeric() and not col.null_count(), f"frame_digest needs numeric non-null columns: {name}"
        h.update(name.encode())
        h.update(np.ascontiguousarray(col.to_numpy()).tobytes())
    return h.hexdigest()


def source_digests() -> dict[str, str]:
    out = {}
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path is None:
            continue
        if name == "__main__":
            spec = getattr(module, "__spec__", None)
            name = spec.name if spec is not None else Path(path).name
        elif getattr(module, "__name__", name) != name:
            continue
        if name == "casmi" or name.startswith("casmi.") or module is sys.modules.get("__main__"):
            out[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return out


def versions(names: Iterable[str] = VERSIONS) -> dict[str, str]:
    return {n: importlib.metadata.version(n) for n in names if n in sys.modules}


def receipt(inputs: Mapping[str, Path | Iterable[Path]], config: Mapping[str, Any],
            tables: Mapping[str, pl.DataFrame] | None = None) -> dict[str, Any]:
    files = {role: file_digest(Path(p)) if isinstance(p, str | Path) else [file_digest(Path(q)) for q in p]
             for role, p in inputs.items()}
    return {"inputs": files, "tables": {role: frame_digest(t) for role, t in (tables or {}).items()},
            "config": json.loads(json.dumps(dict(config), default=str)),
            "source": source_digests(), "versions": versions()}


def differences(stored: Mapping[str, Any], current: Mapping[str, Any], prefix: str = "") -> list[str]:
    out = []
    for key in sorted(set(stored) | set(current)):
        a, b = stored.get(key), current.get(key)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            out += differences(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def _without_source(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _without_source(v) for k, v in value.items() if k != "source"}
    if isinstance(value, list):
        return [_without_source(v) for v in value]
    return value


def require(path: Path, current: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staged(path, current)
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    changed = differences(_without_source(json.loads(path.read_text())), _without_source(current))
    if changed:
        raise ValueError(f"{path} was computed from other dependencies; changed: {', '.join(changed)}")


def write(path: Path, current: Mapping[str, Any]) -> None:
    _staged(path, current).replace(path)


def _staged(path: Path, current: Mapping[str, Any]) -> Path:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(current, indent=1, sort_keys=True))
    return Path(tmp)
