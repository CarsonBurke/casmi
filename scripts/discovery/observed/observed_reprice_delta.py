from __future__ import annotations

import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi.lab.layout import source_path

ROOT = Path(__file__).resolve().parents[3]
NATIVE = "1834ac3bc81c7e0ebc406f9ad86c2813a1c6a711fcfe984c87f6c739c6afe285"
INNOVATION = "a46c3128f5d5ebb6b00da6f4d47fe816aaaf0d2583b60796551219694d4c2b4a"
SERVICE = "scripts/discovery/observed_product_runtime.py"


def checked(name, digest):
    path = source_path(name, ROOT)
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("different calibration kernel " + name)
    return body


def bind(source, adapter):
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
