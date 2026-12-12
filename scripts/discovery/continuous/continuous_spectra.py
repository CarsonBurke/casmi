"""Role-isolated pooled spectra with linear interpolation on the fine mass grids."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.discovery import energy_moments as roles
from scripts.discovery import panel_spectra, refit_spectra
from scripts.discovery.refit_spectra import MAX_TOKENS, TYPES, WIDTH, Spectra, _require

ROOT = Path("data/tmp/discovery_continuous_spectra_20261211")
ISSUER = Path(__file__).with_name("continuous_spectra_issue.py")
FIT = "5792d88edbe180259f32b670e1d0d8cf0214a4959ae59387531dbb7bedf96516"
RECEIVER = "e15f29151c0ca007903969963e051e58d655550e9599d1bb5d102c7b1474e859"
EXPOSURE = {"fit": roles.FIT_PAIRS, "receiver": roles.RECEIVER_PAIRS}


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _header(role, pairs, issuer):
    return dict(
        schema="casmi.train.continuous-spectra.v1",
        role=role,
        plan=roles.PLAN,
        pairs=pairs,
        base=refit_spectra.RECEIPT_SHA,
        physical=panel_spectra.RECEIPT_SHA,
        encoder=_sha(refit_spectra.FEATURES.read_bytes()),
        issuer=issuer,
        width=WIDTH,
        max_tokens=MAX_TOKENS,
        allow_promotion=False,
        allow_evaluation=False,
    )


def _validate(x, expected):
    _require(
        len(x) > 0
        and len(x.owner_offsets) == len(x) + 1
        and x.owner_offsets[0] == 0
        and x.owner_offsets[-1] == len(x.scan)
        and np.all(np.diff(x.owner_offsets) > 0)
        and np.all(x.owners[1:] > x.owners[:-1]),
        "invalid owner boundaries",
    )
    inc = x.scan[1:] > x.scan[:-1]
    inc[x.owner_offsets[1:-1] - 1] = True
    _require(inc.all(), "unordered physical scans")
    rows = np.column_stack((x.scan, np.repeat(x.owners, np.diff(x.owner_offsets))))
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    _require(np.all(rows[1:, 0] > rows[:-1, 0]) and _sha(rows) == expected, "incorrect physical role")
    refit_spectra._validate_csr(x.indptr, x.indices, x.values, len(x))


def _open(root, pin, role, expected):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {*TYPES, "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "invalid spectral release",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(_sha(raw) == pin, "changed spectral receipt")
    spec = json.loads(raw)
    files = spec.pop("files")
    _require(
        spec == _header(role, expected, _sha(ISSUER.read_bytes())) and files.keys() == TYPES.keys(),
        "unexpected input or role",
    )
    blobs = []
    for key in TYPES:
        blob = (root / key).read_bytes()
        _require(files[key] == dict(bytes=len(blob), sha256=_sha(blob)), "changed spectral column")
        blobs.append(blob)
    x = Spectra(*blobs, pin)
    _validate(x, expected)
    return x


def load_fit() -> Spectra:
    """Load only the signed 70,902 fitting owners. No other observation file is opened."""
    return _open(ROOT / "fit", FIT, "fit", EXPOSURE["fit"])


def load_receiver() -> Spectra:
    """Load the signed 18,038 TRAIN receiver owners for a separately frozen scoring task."""
    return _open(ROOT / "receiver", RECEIVER, "receiver", EXPOSURE["receiver"])
