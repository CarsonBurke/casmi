"""Signed TRAIN-only competitor graph projection in ascending FIT slot order."""

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.discovery import cluster_held, cluster_order

ROOT = Path("data/tmp/discovery_cluster_train_order_20261212")
PIN = "ab6bf267f09bae25a320b2f7d449874b3be9ff009b717b630200287d6487a67a"


def load() -> cluster_order.Graphs:
    receipt = (ROOT / "receipt.json").read_bytes()
    if hashlib.sha256(receipt).hexdigest() != PIN:
        raise ValueError("wrong train receipt")
    doc = json.loads(receipt)
    path = ROOT / "train.bin"
    if (
        path.resolve() != path.absolute()
        or doc["schema"] != 1
        or doc["allow_evaluation"]
        or doc["allow_promotion"]
        or not doc["training_only"]
        or doc["binding"]["orders"] != cluster_order.PIN
        or doc["binding"]["held"] != cluster_held.PIN
    ):
        raise ValueError("wrong training input policy")
    data = np.memmap(path, mode="r", dtype=np.uint8)
    if hashlib.sha256(data).hexdigest() != doc["file"]:
        raise ValueError("training payload drift")
    return cluster_order.decode(data)
