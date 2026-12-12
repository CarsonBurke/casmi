"""Read the competition-only aggregate under the original catalogue and alias policy."""

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.inverse import selection_density

RECEIPT = "07c4f1b87d7230947a6c9b58c1771675ac908f388038ef59e13a1bd7bd783f43"
TABLE = "2170819e070762e8f75ecf2fe386e1a5a63ba082425774d3752b2776ff96c35a"


def read(root, inventory, banned):
    """Read once from the directory containing receipt.json and density.npz.

    Supply the physical search inventory, and its ordered alias exclusion vector.
    The return value is a Density. Compute .dense() once per call to the serving driver.
    """
    directory = Path(root)
    raw = (directory / "receipt.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECEIPT:
        raise ValueError("wrong deployment receipt")
    doc = json.loads(raw)
    excluded = np.asarray(banned)
    if not (
        doc["schema"] == "casmi.selection.production.v1"
        and doc["serving_only"] is True
        and doc["allow_training"] is False
        and doc["allow_evaluation"] is False
        and doc["table"] == TABLE
        and excluded.ndim == 1
        and excluded.dtype.kind in "iu"
        and hashlib.sha256(excluded.astype("<i8", copy=False)).hexdigest() == doc["aliases"]
    ):
        raise ValueError("wrong deployment policy")
    values = selection_density.load(directory / "density.npz", TABLE, inventory)
    if values.axis != doc["axis"]:
        raise ValueError("wrong deployment inventory")
    return values
