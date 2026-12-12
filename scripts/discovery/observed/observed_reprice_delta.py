"""Construct an in-memory source delta. Packaging and selecting an arm are separate operations."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi.lab.layout import source_path

ROOT = Path(__file__).resolve().parents[3]
NATIVE = "cd9aa497a114f045c27d10f15ac699d47b04e2e2f80ec9cbd26bbd1c8f5860e4"
INNOVATION = "3f1af38f7d224ec06b41c0e3d76c9b7df75a1cf95e5345a089f2afb81799955f"
SERVICE = "scripts/discovery/observed_product_runtime.py"


def checked(name, digest):
    path = source_path(name, ROOT)
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("different calibration kernel " + name)
    return body


def bind(source, adapter):
    """The only changed inference line consumes the complete output of the physical read."""
    with ZipFile(io.BytesIO(source)) as z:
        files = {k: z.read(k) for k in z.namelist()}
    additions = {
        "casmi/inverse/conditional_native.py": NATIVE,
        "casmi/inverse/conditional_innovation_price.py": INNOVATION,
        "scripts/discovery/observed_reprice.py": adapter,
    }
    if files.keys() & additions.keys():
        raise ValueError("already bound decision")
    files.update({key: checked(key, digest) for key, digest in additions.items()})
    body = files[SERVICE]
    for old, new in (
        (
            b"from scripts.discovery import observed_geometry as geometry",
            b"from scripts.discovery import observed_geometry as geometry, observed_reprice",
        ),
        (
            b"    return c\n",
            b'    return dict(c, decision=observed_reprice.checked(pins["decision"]))\n',
        ),
        (
            b"    price = energies(base, absolute)",
            b'    price = observed_reprice.price(chosen.groups, chosen.native, base, absolute, declared["decision"])',
        ),
    ):
        if body.count(old) != 1:
            raise ValueError("unmatched physical entry")
        body = body.replace(old, new)
    files[SERVICE] = body
    out = io.BytesIO()
    with ZipFile(out, "w") as z:
        for key, value in sorted(files.items()):
            compile(value, key, "exec")
            z.writestr(ZipInfo(key), value, compress_type=ZIP_DEFLATED)
    return out.getvalue()
