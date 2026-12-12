"""Pinned 41400 scores in the exact prospective cross_sid tape order."""

from pathlib import Path

import numpy as np

from scripts.discovery import cross_sid, writer_balanced
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_cross_grounded_20261212")
ROLE = "prospective"
FIT = "dd16d50af9f316d1eb0085021dc74be4a0eafaa6df31569c4de14c85f8a98553"
REFERENCE = {
    "grounded": "fa6aef1f4b137aa8e0b35bfb4a8c8f94f1a32251452c903d51dbbb01c29db55f",
    "grounded_controls": "1ef77618f7adf485feb7c5da20155cacdebd1a3f6c9451fc445d4729d2a3e416",
}
ARMS = ("atom", "ion", "joint", "erased", "swapped", "count")


def axis(x):
    return dict(owners=x.owners, owner=x.owner, slot=x.slot, sid=x.sid, valid=x.member & x.allowed)


def verify(x, out):
    for key, a in axis(x).items():
        require(np.array_equal(getattr(out, key), a), "shifted " + key)
    for name in ARMS:
        a = getattr(out, name)
        require(
            a.shape == out.valid.shape
            and a.dtype == np.float32
            and np.isfinite(a).all()
            and not a[~out.valid].any(),
            "invalid " + name,
        )


def directory(role):
    require(role in (ROLE, "exclusion"), "unsupported arm")
    return ROOT if role == ROLE else ROOT / role


def load(pin, role=ROLE):
    root = directory(role)
    receipt = read_receipt(root / "issue.json", pin)
    require(
        not receipt["allow_promotion"]
        and not receipt["allow_evaluation"]
        and receipt["role"] == role
        and receipt["sid"] == cross_sid.PINS[role]
        and receipt["fit"] == FIT
        and receipt["reference"] == REFERENCE
        and receipt["adapter"] == digest(__file__),
        "wrong grounded release",
    )
    out = writer_balanced.load(root / "scores.npz", receipt["payload"])
    verify(cross_sid.load(role), out)
    return out
