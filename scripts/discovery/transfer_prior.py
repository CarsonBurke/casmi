"""Read a signed public catalogue projection for exactly one observation role."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue_release, transfer_prior_lookup, transfer_prior_release
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_transfer_prior_20261212")
HISTORICAL = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
NAMES = transfer_prior_lookup.NAMES
SHAPES = {"fit": (70902, 128), "receiver": (18038, 128), "historical": (845, 41)}


@dataclass(frozen=True, slots=True, eq=False)
class Evidence:
    menu: str
    sha256: str
    names: tuple[str, ...]
    values: np.ndarray


def binding(role):
    require(role in SHAPES, "unknown public role")
    historical = role == "historical"
    source = "transfer_prior_history.py" if historical else "transfer_prior_issue.py"
    return dict(
        schema="casmi.public.menu.v1",
        role=role,
        menu=HISTORICAL if historical else getattr(rel_issue_release, role.upper()),
        shape=[*SHAPES[role], 7],
        public=transfer_prior_lookup.provenance(historical),
        producer=data.digest(Path(__file__).with_name(source)),
        allow_promotion=False,
    )


def _read(root, pin, proof):
    require(
        len(pin) == 64
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"values", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unexpected projected inputs",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed public receipt")
    doc = json.loads(raw)
    require(doc["binding"] == proof, "changed public role or observations")
    path = root / "values"
    require(path.stat().st_size == np.prod(proof["shape"]), "changed public column count")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == doc["packed"], "changed public evidence")
    packed = np.frombuffer(payload, np.uint8).reshape(proof["shape"])
    values = transfer_prior_lookup.decode(packed)
    values.flags.writeable = False
    return Evidence(proof["menu"], pin, NAMES, values)


def load(role):
    proof = binding(role)
    return _read(ROOT / role, getattr(transfer_prior_release, role.upper(), ""), proof)
