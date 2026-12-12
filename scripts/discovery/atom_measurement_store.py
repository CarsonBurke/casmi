"""One authenticated physical measurement per row, with complete ragged boundaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("data/tmp/discovery_atom_measurement_20261212")
ROLES = ("fit", "history", "prospective")
TYPES = dict(
    scan="<i4",
    owner_offsets="<i4",
    peak_off="<i4",
    mz="<f8",
    intensity="<f4",
    pmz="<f8",
    adduct="<i4",
    charge="<i4",
    ce="<f4",
)
SCHEMA = "casmi.discovery.atom.measurement.v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class Measurements:
    owners: np.ndarray
    scan: Any
    owner_offsets: Any
    peak_off: Any
    mz: Any
    intensity: Any
    pmz: Any
    adduct: Any
    charge: Any
    ce: Any
    sha256: str = ""

    def __len__(self):
        return len(self.owners)

    def device(self, device="cuda", *, mass_dtype=torch.float32):
        """Keep identity outside the model. Transfer numeric columns once, without padded peaks."""
        require(mass_dtype in (torch.float32, torch.float64), "mass precision below fp32")

        def tensor(name):
            x = getattr(self, name)
            require(isinstance(x, np.ndarray), "already materialized")
            if name in ("mz", "pmz") and mass_dtype == torch.float32:
                return torch.from_numpy(x.astype(np.float32)).to(device)
            return torch.tensor(x, device=device)

        return Measurements(self.owners, **{name: tensor(name) for name in TYPES}, sha256=self.sha256)


def shapes(n, s, p):
    return dict(
        scan=(s,),
        owner_offsets=(n + 1,),
        peak_off=(s + 1,),
        mz=(p,),
        intensity=(p,),
        pmz=(s,),
        adduct=(s,),
        charge=(s,),
        ce=(s, 6),
    )


def validate(x):
    s, p = len(x.scan), len(x.mz)
    wanted = shapes(len(x), s, p)
    require(
        all(
            getattr(x, k).dtype == np.dtype(dt) and getattr(x, k).shape == wanted[k]
            for k, dt in TYPES.items()
        ),
        "wrong layout",
    )
    require(
        x.owner_offsets[0] == x.peak_off[0] == 0
        and x.owner_offsets[-1] == s
        and x.peak_off[-1] == p
        and (np.diff(x.owner_offsets) >= 0).all()
        and (np.diff(x.peak_off) > 0).all(),
        "invalid boundaries",
    )
    require(
        (x.scan >= 0).all()
        and len(np.unique(x.scan)) == s
        and (x.pmz > 0).all()
        and np.isfinite(x.pmz).all()
        and (x.charge != 0).all()
        and (x.adduct >= 0).all()
        and (x.adduct < 22).all()
        and not np.isinf(x.ce).any(),
        "invalid scan",
    )
    return x


def load(role, pin):
    require(role in ROLES, "unknown population")
    root = ROOT / role
    require(
        root.resolve() == root.absolute()
        and {x.name for x in root.iterdir()} == {"receipt.json", "owners", *TYPES}
        and all(
            x.is_file() and not x.is_symlink() and x.stat().st_nlink == 1 and not x.stat().st_mode & 0o222
            for x in root.iterdir()
        ),
        "unexpected measurement package",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wrong measurement pin")
    d = json.loads(raw)
    require(
        d["schema"] == SCHEMA
        and d["role"] == role
        and d["loader"] == digest(Path(__file__))
        and d["allow_training"] == (role == "fit")
        and d["allow_promotion"] is False
        and set(d["files"]) == {"owners", *TYPES},
        "changed measurement role",
    )
    n, s, p = d["shape"]

    def mapped(name, dtype, shape):
        path = root / name
        before = path.stat()
        require(
            before.st_size == np.prod(shape) * np.dtype(dtype).itemsize and before.st_size > 0,
            "wrong measurement size",
        )
        value = np.memmap(path, dtype=dtype, mode="r", shape=shape)
        require(
            hashlib.sha256(value).hexdigest() == d["files"][name]
            and path.stat().st_ctime_ns == before.st_ctime_ns,
            "changed measurement column",
        )
        return value

    owners = mapped("owners", d["owner_dtype"], (n,))
    columns = {k: mapped(k, TYPES[k], shape) for k, shape in shapes(n, s, p).items()}
    return validate(Measurements(owners, **columns, sha256=pin))
