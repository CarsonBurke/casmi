"""Signed TRAIN projections with reproducible-ion and acquisition contrasts."""

import json
from pathlib import Path

import numpy as np

from scripts.discovery import (
    continuous_spectra,
    continuous_spectra_issue,
    energy_moments_issue,
    refit_spectra,
)
from scripts.discovery.continuous_spectra import EXPOSURE, _require, _sha
from scripts.discovery.refit_spectra import TYPES

ROOT = Path("data/tmp/discovery_recurrence_spectra_20261212")
ISSUER = Path(__file__).with_name("recurrence_spectra_issue.py")
FIT = "79f688a090569423dbc153e548f851fb79cec569b5c6f98dbe37848ac444befa"
RECEIVER = "2397888971b76bc84ed897357e5f3f55ff1d43a418fd66ad215f1f79952e764e"
WIDTH = 69632
MAX_TOKENS = 880


class Spectra(refit_spectra.Spectra):
    __slots__ = ()
    width = WIDTH

    def for_fit(self, rows):
        _require(len(self.row_ids(rows)) == len(self), "role projection is already complete")
        return self


def header(role, code):
    return dict(
        **{
            k: v
            for k, v in continuous_spectra._header(role, EXPOSURE[role], code).items()
            if k not in ("schema", "width", "max_tokens")
        },
        schema="casmi.train.recurrence.v1",
        max_tokens=MAX_TOKENS,
        width=WIDTH,
        inherited=[
            _sha(Path(m.__file__).read_bytes())
            for m in (continuous_spectra, continuous_spectra_issue, energy_moments_issue)
        ],
    )


def validate(x, expected):
    owners = x.owners
    counts = np.diff(x.owner_offsets)
    ptr, idx, value = x.indptr, x.indices, x.values
    _require(
        len(owners) > 0
        and (owners[1:] > owners[:-1]).all()
        and len(counts) == len(owners)
        and x.owner_offsets[0] == 0
        and (counts > 0).all()
        and x.owner_offsets[-1] == len(x.scan)
        and len(ptr) == len(owners) + 1
        and ptr[0] == 0
        and ptr[-1] == len(idx) == len(value)
        and (np.diff(ptr) > 0).all()
        and np.diff(ptr).max() <= MAX_TOKENS,
        "invalid projection axes",
    )
    rows = np.column_stack((x.scan, np.repeat(owners, counts)))
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    _require(_sha(rows) == expected and len(x.row_ids(rows)) == len(owners), "changed physical scans")
    inc = x.scan[1:] > x.scan[:-1]
    inc[x.owner_offsets[1:-1] - 1] = True
    _require(inc.all(), "unordered scans")
    for j in range(0, len(owners), 2048):
        p = ptr[j : j + 2049]
        ids = idx[p[0] : p[-1]]
        val = value[p[0] : p[-1]]
        inc = ids[1:] > ids[:-1]
        inc[p[1:-1] - p[0] - 1] = True
        power = np.add.reduceat(val.astype(np.float64) ** 2, p[:-1] - p[0])
        _require(
            inc.all()
            and ids.min() >= 0
            and ids.max() < WIDTH
            and np.isfinite(val).all()
            and (val != 0).all()
            and (val[ids < refit_spectra.WIDTH] > 0).all()
            and (power >= 1 - 1e-5).all()
            and (power <= 3 + 1e-5).all(),
            "invalid recurrence features",
        )


def _open(root, pin, role):
    _require(
        not root.is_symlink()
        and {f.name for f in root.iterdir()} == {*TYPES, "receipt.json"}
        and all(f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1 for f in root.iterdir()),
        "wrong spectral package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(_sha(raw) == pin, "changed spectral receipt")
    receipt = json.loads(raw)
    files = receipt.pop("files")
    _require(
        receipt == header(role, _sha(ISSUER.read_bytes())) and files.keys() == TYPES.keys(),
        "changed role or encoder",
    )
    columns = []
    for name in TYPES:
        data = (root / name).read_bytes()
        _require(files[name] == dict(bytes=len(data), sha256=_sha(data)), "changed spectral data")
        columns.append(data)
    x = Spectra(*columns, pin)
    validate(x, EXPOSURE[role])
    return x


def load_fit():
    return _open(ROOT / "fit", FIT, "fit")


def load_receiver():
    return _open(ROOT / "receiver", RECEIVER, "receiver")
