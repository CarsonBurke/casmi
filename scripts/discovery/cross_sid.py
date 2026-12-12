"""Exact physical drawing joins in W1 and prospective native offer row order.

Only .allowed denotes an admissible native exact. .alias_sid is a separate
raw IK14 diagnostic, never an assertion of drawing or metric parity.
.owner indexes the full signed writer_balanced_inputs catalogue axis.
"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path("data/tmp/discovery_cross_sid_20261212")
PINS = {"w1": "797a298d2f4e7f9566a65106ae53831c697255b164d7e57f1810002572c6cd9a", "prospective": "pending"}


def load(role):
    data = (ROOT / f"{role}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[role]:
        raise ValueError("changed cross-SID release")
    d = json.loads(data)
    if d["role"] != role or d["allow_evaluation"] or d["allow_promotion"]:
        raise ValueError("inconsistent cross-SID policy")
    with (ROOT / f"{role}.npz").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != d["payload"]:
            raise ValueError("changed cross-SID map")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            return SimpleNamespace(**dict(z))
