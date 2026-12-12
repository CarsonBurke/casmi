"""Post-issuance handoff only. The label-free decision path never imports this module."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.v34 import receipt


def _orient(margins, sign, strict, valid):
    """Positive retains the incumbent. Keep all out-of-scope challenges as abstentions."""
    require(
        sign.shape == strict.shape == margins.shape
        and margins.ndim == 1
        and np.isfinite(margins).all()
        and strict.dtype == bool
        and sign.dtype.kind == "i"
        and ((sign == 1) | (sign == -1)).all(),
        "Wrong Direct incumbent map",
    )
    require(
        isinstance(valid, list)
        and valid
        and all(type(i) is int and 0 <= i < len(sign) for i in valid)
        and len(set(valid)) == len(valid),
        "Invalid Forward exclusion set",
    )
    allow = np.zeros_like(strict)
    allow[valid] = strict[valid]
    return np.where(allow, margins * sign, 0.0), allow


def direct_margins(root: Path, output: Path, digest: str, arm: str):
    """Read only orientation and eligibility after reconstructing the frozen producer."""
    margins = receipt.verify(root, output, digest, arm)
    folder = root / "v34_transfer_20261211"
    audit = json.loads(receipt.authenticated(folder / "forward.json", receipt.AUDIT))
    closed = json.loads(receipt.authenticated(folder / "closure.json", receipt.CLOSURE))
    require(
        audit["source"] == closed["projection"] == receipt.TRANSFER
        and audit["forward"] == receipt.FORWARD
        and closed["audit"] == receipt.AUDIT
        and closed["resolved"] == closed["missing"],
        "Forward exposures do not match the issued projection",
    )
    blob = receipt.authenticated(folder / "judge.npz", receipt.JUDGE)
    with np.load(io.BytesIO(blob), allow_pickle=False) as signed:
        return _orient(margins, signed["sign"], signed["strict"], closed["valid"])
