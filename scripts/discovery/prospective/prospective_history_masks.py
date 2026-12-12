"""Public post-grade stratification for the 845. Never an inference or fitting input."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

PIN = "c8272e2dfda54f517812a6ebf40fa70dcc5ebac9fa366b4406d5ef5bad361968"
ROOT = Path("data/tmp/discovery_prospective_history_contact_20261212")
FIELDS = (
    "fit_mirror",
    "fit_processed",
    "fit_short",
    "fit_copy",
    "fit_alias",
    "fit_scaffold",
    "fit_skeleton",
    "fit_morgan",
    "fit_direct",
    "fit_family",
    "fit_unresolved",
    "fit_family_clear",
)


def _checked(path, pin):
    if path.resolve() != path.absolute() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("unexpected history artifact")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("different history bytes")
    return raw


def validate(ids, rows):
    if set(rows) != set(FIELDS) | {"ids"} or not np.array_equal(np.asarray(ids), rows["ids"]):
        raise ValueError("incompatible historical roster")
    x = {k: rows[k] for k in FIELDS}
    if not all(mask.dtype == bool and mask.shape == (len(ids),) for mask in x.values()):
        raise ValueError("invalid history mask")
    copy = x["fit_mirror"] | x["fit_processed"] | x["fit_short"]
    direct = copy | x["fit_alias"] | x["fit_scaffold"] | x["fit_skeleton"] | x["fit_morgan"]
    if (
        not np.array_equal(x["fit_copy"], copy)
        or not np.array_equal(x["fit_direct"], direct)
        or (direct & ~x["fit_family"]).any()
        or not np.array_equal(x["fit_family_clear"], ~(x["fit_family"] | x["fit_unresolved"]))
    ):
        raise ValueError("inconsistent history masks")
    return x


def masks(ids, pin):
    if pin != PIN or len(ids) != 845:
        raise ValueError("wrong historical release")
    doc = json.loads(_checked(ROOT / "receipt.json", PIN))
    if doc["schema"] != "casmi.history.contacts.v1" or any(
        doc["binding"][k] is not False for k in ("allow_training", "allow_inference", "allow_promotion")
    ):
        raise ValueError("different release role")
    with np.load(BytesIO(_checked(ROOT / "masks.npz", doc["axis"])), allow_pickle=False) as store:
        return validate(ids, dict(store))
