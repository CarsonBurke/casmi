"""Read the fixed (0,) TRAIN complement without opening any whole-TRAIN data.

The trusted issuer is fit_projection_build. Only its checked release belongs
in the model worker. The parent still verifies the raw stream with Plan.fit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.inverse import refit
from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra as sparse

ROOT = Path("data/tmp/discovery_fit_projection_20261211")
RECEIPT_SHA = "3585d4de29107647d2dc345df1d0ca48aa7aad1f4dd8f5642c98bfc71b8f5a89"
BUILDER = Path(__file__).with_name("fit_projection_build.py")
ORIGINAL_SHA = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
PAIRS_SHA = "771bec5f7adcc778e8993927d83c292f179035d3591bcb8dd3830d540313690e"
OWNERS_SHA = "0bd1eb7dd519f3b0eeacea32faeb80523fd4bdb3b6e4d55576b09f1655f1185c"


def _binding():
    # Independent of package contents. These pins are from the 38057 fit.
    return dict(
        **data.contract(),
        pairs=PAIRS_SHA,
        owners=OWNERS_SHA,
        keys="0dd2901f81f32ed05d4494b7865090f3db5a78ee72cea7a8f08517d657f9338a",
        n=70902,
        scans=424020,
        nnz=38456637,
        formulas=18957,
    )


def _header():
    return dict(
        schema="casmi.discovery.fit-only.v1",
        role="fit",
        teacher=[0],
        original=ORIGINAL_SHA,
        builder=data.digest(BUILDER),
        binding=_binding(),
        allow_evaluation=False,
        allow_promotion=False,
    )


def _sizes(binding):
    n, scans, nnz = (binding[k] for k in ("n", "scans", "nnz"))
    return dict(
        pairs=8 * scans,
        owners=4 * n,
        owner_offsets=8 * (n + 1),
        scan=4 * scans,
        indptr=8 * (n + 1),
        indices=4 * nnz,
        values=4 * nnz,
        bits=n * (refit.BITS // 8),
        groups=8 * n,
    )


def _read(path, pin, size=None):
    before = ancestry._identity(path)
    data.require(before[2] <= 16384 if size is None else before[2] == size, "wrong projection size")
    with path.open("rb") as stream:
        raw = stream.read(before[2] + 1)
    data.require(
        len(raw) == before[2]
        and ancestry._identity(path) == before
        and hashlib.sha256(raw).hexdigest() == pin,
        f"changed fit projection {path.name}",
    )
    return raw


def _pairs(root, binding):
    rows = np.frombuffer(_read(root / "pairs", binding["pairs"], 8 * binding["scans"]), "<u4").reshape(-1, 2)
    data.require(np.all(rows[1:, 0] > rows[:-1, 0]), "wrong scan orientation")
    return rows


def fit_rows():
    """Exact signed physical pairs, in the order checked by Plan.fit."""
    return _pairs(ROOT, _binding())


def _open(root, pin):
    doc = json.loads(_read(root / "receipt.json", pin))
    hashes = doc.pop("files")
    binding = doc["binding"]
    data.require(doc == _header(), "changed projection scope")
    sizes = _sizes(binding)
    data.require(
        hashes.keys() == sizes.keys()
        and {p.name for p in root.iterdir()} == {*sizes, "receipt.json"}
        and hashes["pairs"] == binding["pairs"]
        and hashes["owners"] == binding["owners"],
        "unexpected fit payload or axes",
    )
    rows = _pairs(root, binding)

    def column(key):
        return _read(root / key, hashes[key], sizes[key])

    x = sparse.Spectra(*(column(k) for k in sparse.TYPES), sparse.RECEIPT_SHA)
    data.require(
        x.width == refit.WIDTH
        and x.owner_offsets[0] == 0
        and x.owner_offsets[-1] == binding["scans"]
        and np.all(np.diff(x.owner_offsets) > 0)
        and np.all(x.owners[1:] > x.owners[:-1])
        and len(x.row_ids(rows)) == len(x),
        "incomplete fit owner projection",
    )
    within = x.scan[1:] > x.scan[:-1]
    within[x.owner_offsets[1:-1] - 1] = True
    data.require(within.all(), "changed within-owner scan order")
    sparse._validate_csr(x.indptr, x.indices, x.values, len(x))
    bits = np.frombuffer(column("bits"), np.uint8).reshape(len(x), -1)
    groups = np.frombuffer(column("groups"), "<i8")
    data.require(np.array_equal(np.unique(groups), np.arange(binding["formulas"])), "wrong fit groups")
    return data.Inputs(x, bits, groups, binding)


def load() -> data.Inputs:
    """The exact 38057 Inputs for the model worker. No role choice or caller pin."""
    return _open(ROOT, RECEIPT_SHA)
