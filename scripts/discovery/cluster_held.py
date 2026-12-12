"""Signed 42050 held FIT slates in the native CPU circuit input format."""

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.discovery import cluster_order

ROOT = Path("data/tmp/discovery_cluster_held_20261212")
PIN = "99155ae7c9ffcb85538d024f3570a7790fa224202d0a976f58384a0a7be3e0ad"


def load() -> cluster_order.Graphs:
    receipt = (ROOT / "receipt.json").read_bytes()
    if hashlib.sha256(receipt).hexdigest() != PIN:
        raise ValueError("wrong held receipt")
    doc = json.loads(receipt)
    path = ROOT / "held.bin"
    if (
        path.resolve() != path.absolute()
        or doc["schema"] != 1
        or doc["allow_evaluation"]
        or doc["allow_promotion"]
        or not doc["validation_only"]
        or doc["binding"]["orders"] != cluster_order.PIN
    ):
        raise ValueError("wrong held input policy")
    data = np.memmap(path, mode="r", dtype=np.uint8)
    if hashlib.sha256(data).hexdigest() != doc["file"]:
        raise ValueError("held payload drift")
    return cluster_order.decode(data)
