"""Optional portable connectivity check, using the validated raw FIT inventory recovery verbatim."""

from __future__ import annotations

import ast
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

RAW = "23b88d728c33a7f93e659564ff37e27b1489c8058ab53baf47f3b9364cf1bf19"
INVENTORY = "391af4450989616d4a2292c3aed4a5c8a153d57d1f249e50695de24e0938ce17"
MODULE = "scripts/discovery/observed/observed_native_inventory.py"
PATHS = "scripts/discovery/observed/observed_geometry_paths.py"


def function(path, digest, name):
    file = Path(__file__).with_name(path)
    source = file.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("changed connectivity algorithm")
    lines = source.decode().splitlines(keepends=True)
    (target,) = (f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name)
    lo = min([target.lineno] + [x.lineno for x in target.decorator_list])
    return "".join(lines[lo - 1 : target.end_lineno])


def module():
    prelude = """import numpy as np
from numba import njit
from scripts.discovery import ion_bridge_graph as graph
from scripts.discovery.observed_bundle import require

"""
    flags = function("trajectory_ladder_raw.py", RAW, "_ring_flags").replace("op.bridge.", "graph.")
    inventory = function("fit_routes_bridge_graph.py", INVENTORY, "inventory")
    inventory = inventory.replace(
        "        from scripts.discovery.trajectory_ladder_raw import _ring_flags\n", ""
    )
    body = prelude + flags + "\n" + inventory
    if "trajectory_ladder_raw" in body or "op.bridge." in body:
        raise ValueError("nonportable connectivity reference")
    compile(body, MODULE, "exec")
    return body.encode()


def bind(source):
    """Only the native projection step may recover one-way, connectivity-certified ring flags."""
    with ZipFile(io.BytesIO(source)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    before = b"    first, _ = bridge.graph._part(rows, np.full(n, -1, np.int32), cols, None, False)"
    after = (
        b"    from scripts.discovery.observed_native_inventory import inventory\n"
        b"    first, cols, _, _ = inventory(cols, np.full(n, -1, np.int32), None)"
    )
    if MODULE in files or files[PATHS].count(before) != 1:
        raise ValueError("unexpected native reader")
    files[PATHS] = files[PATHS].replace(before, after)
    files[MODULE] = module()
    compile(files[PATHS], PATHS, "exec")
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, body in sorted(files.items()):
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return buf.getvalue()
