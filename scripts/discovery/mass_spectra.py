"""Independently authenticated FIT and receiver observations on a FIT-only m/z grid."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.discovery import continuous_spectra, continuous_spectra_issue, energy_moments_issue, mass_grid
from scripts.discovery.continuous_spectra import EXPOSURE, _require, _sha
from scripts.discovery.refit_spectra import MAX_TOKENS as MAX_TOKENS
from scripts.discovery.refit_spectra import TYPES, Spectra
from scripts.discovery.refit_spectra import WIDTH as WIDTH

ROOT = Path("data/tmp/discovery_mass_spectra_20261212")
ISSUER = Path(__file__).with_name("mass_spectra_issue.py")
FIT = "a42ad6069b0f0033537a78a5d395df931039fbbdb6c3a4e20db458679216b1f7"
RECEIVER = "d756729889b02a929754e63f13e82b47c83988604aca058246931134dfcbc929"


def header(role):
    grid = mass_grid
    _require(
        isinstance(grid.PIN, str) and len(grid.PIN) == 64 and all(c in "0123456789abcdef" for c in grid.PIN),
        "unbound mass grid",
    )
    base = continuous_spectra._header(role, EXPOSURE[role], _sha(ISSUER.read_bytes()))
    return dict(
        base,
        schema="casmi.train.mass-spectra.v1",
        grid=grid.PIN,
        grid_encoder=_sha(Path(grid.__file__).read_bytes()),
        inherited=[
            _sha(Path(m.__file__).read_bytes())
            for m in (continuous_spectra, continuous_spectra_issue, energy_moments_issue)
        ],
    )


def _open(root, pin, role):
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
    _require(spec == header(role) and files.keys() == TYPES.keys(), "unexpected input or role")
    blobs = []
    for key in TYPES:
        blob = (root / key).read_bytes()
        _require(files[key] == dict(bytes=len(blob), sha256=_sha(blob)), "changed spectral column")
        blobs.append(blob)
    x = Spectra(*blobs, pin)
    continuous_spectra._validate(x, EXPOSURE[role])
    return x


def load_fit() -> Spectra:
    """Read the 70,902 FIT owners without opening the grid or any receiver data."""
    return _open(ROOT / "fit", FIT, "fit")


def load_receiver() -> Spectra:
    """Read just the 18,038 TRAIN receiver owners for a frozen scoring task."""
    return _open(ROOT / "receiver", RECEIVER, "receiver")
