"""Immutable ion observations, physically partitioned by the allowed scan and owner roles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.discovery import energy_moments, energy_moments_issue, panel_spectra, rel_ions_encode, scan_rows
from scripts.discovery.continuous_spectra import EXPOSURE, _require, _sha
from scripts.discovery.rel_ions_encode import ADDUCTS as ADDUCTS
from scripts.discovery.rel_ions_encode import FEATURES, FIELDS, PEAKS, Ions
from scripts.discovery.rel_ions_encode import encode as encode

ROOT = Path("data/tmp/discovery_rel_ions_20261212")
ISSUER = Path(__file__).with_name("rel_ions_issue.py")
FIT = "5a7d4750301b86504bc65f098ce3e98c267b6b213cd996494278643ce03d943b"
RECEIVER = "9f8dd020a3045d4dd777dacfc6f1b8c9cd9008ba6449006eb7305d0990d96334"


def header(role):
    return dict(
        schema="casmi.train.rel-ions.v1",
        role=role,
        pairs=EXPOSURE[role],
        plan=energy_moments.PLAN,
        measurements=panel_spectra.RECEIPT_SHA,
        adducts=panel_spectra.ADDUCTS_SHA,
        issuer=_sha(ISSUER.read_bytes()),
        sources={
            m.__name__: _sha(Path(m.__file__).read_bytes())
            for m in (rel_ions_encode, panel_spectra, scan_rows, energy_moments_issue)
        },
        fields=list(FIELDS),
        peaks=PEAKS,
        dtype="<f4",
        allow_evaluation=False,
        allow_promotion=False,
    )


def _open(root, pin, role):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"receipt.json", "values", "pairs"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "invalid ion package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(_sha(raw) == pin, "changed ion receipt")
    meta = json.loads(raw)
    digest = meta.pop("values")
    _require(meta == header(role), "changed observation or role")
    pairs = (root / "pairs").read_bytes()
    _require(_sha(pairs) == EXPOSURE[role], "changed physical assignment")
    ordered = scan_rows.physical(np.frombuffer(pairs, dtype="<u4").reshape(-1, 2))
    owners, counts = np.unique(ordered[:, 1], return_counts=True)
    size = len(owners) * PEAKS * FEATURES * 4
    path = root / "values"
    _require(path.stat().st_size == size, "wrong observation size")
    blob = path.read_bytes()
    _require(_sha(blob) == digest, "changed ion payload")
    values = np.frombuffer(blob, "<f4").reshape(len(owners), PEAKS, FEATURES)
    valid = values[:, :, 0] > 0
    _require((valid.sum(1) >= np.minimum(counts, PEAKS)).all(), "lost scan support")
    owners = np.frombuffer(owners.tobytes(), "<u4")
    valid = np.frombuffer(valid.tobytes(), np.bool_).reshape(len(owners), PEAKS)
    return Ions(owners, values, valid, pin)


def load_fit() -> Ions:
    """Access only the signed FIT owner observations."""
    return _open(ROOT / "fit", FIT, "fit")


def load_receiver() -> Ions:
    """Access only the signed TRAIN receiver observations for frozen issuance."""
    return _open(ROOT / "receiver", RECEIVER, "receiver")
