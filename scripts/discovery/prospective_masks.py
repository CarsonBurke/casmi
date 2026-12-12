"""Prespecified sensitivity masks. Use only after the full issuance is signed."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl

from scripts.discovery import prospective
from scripts.discovery.prospective_frame import ROOT, require

SCREEN = ROOT / "screen.json"
DIGEST = "faa66ffffbe0f464d452ab18216b4f6694508d8c9c497c7688cb0d6dd0677f86"


def _masks(ids, doc):
    require(np.array_equal(np.asarray(ids), np.asarray(doc["owners"])), "mismatched query order")
    flags = np.array([doc[name] for name in ("fit", "development", "historical_v13_family")])
    require(flags.dtype == bool and flags.shape == (3, len(ids)), "wrong contact axis")
    fit, development, history = flags
    train = fit | development
    return {"fit_clear": ~fit, "train_clear": ~train, "train_and_v13_clear": ~(train | history)}


def masks(ids, pin):
    """Negative controls only. Never use a sensitivity result to redefine the primary denominator."""
    raw = SCREEN.read_bytes()
    require(not SCREEN.is_symlink() and hashlib.sha256(raw).hexdigest() == DIGEST, "changed screen")
    doc = json.loads(raw)
    require(
        doc["schema"] == "casmi.raw.screen.v1" and doc["receipt"] == pin and doc["allow_promotion"] is False,
        "changed input receipt",
    )
    issued = pl.read_parquet(prospective.load(pin), columns=["molecule_id"])
    require(
        np.array_equal(issued["molecule_id"].unique(maintain_order=True).to_numpy(), ids), "changed roster"
    )
    result = _masks(ids, doc)
    require([int(x.sum()) for x in result.values()] == [1433, 1430, 1367], "changed contact counts")
    return result
