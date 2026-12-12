"""Signed FIT-only extension of the native postorder schedule dictionary."""

from pathlib import Path

import numpy as np
import torch

from casmi.eval.transfer import checked
from scripts.discovery import poly_rivals_inputs as inputs
from scripts.discovery import poly_tree
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_poly_rivals_20261212")
PIN = "a97530cb30a406816791fc23505e30abda18ab45d1559ddb3abc9523d96f3825"
positions = inputs.positions


class _Writer:
    """Stream authenticated host chunks directly into the reserved word suffix."""

    def __init__(self, target):
        self.target = target.view(torch.uint8)
        self.cursor = 0

    def write(self, start, block):
        require(start == self.cursor, "noncontiguous tree payload")
        self.cursor += len(block)
        self.target[start : self.cursor].copy_(torch.from_numpy(block), non_blocking=False)


def load(device="cuda"):
    """Return the poly_tree.Trees API at original flat FIT positions, including −1."""
    from scripts.discovery import path_archive

    doc = read_receipt(ROOT / "receipt.json", PIN)
    require(
        doc["schema"] == 1
        and doc["binding"]["prior"] == poly_tree.PIN
        and doc["variants"] == poly_tree.VARIANTS
        and all(doc["binding"]["dependencies"][m.__name__] == digest(m.__file__) for m in (inputs, poly_tree))
        and doc["training_only"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "wrong schedule policy",
    )
    first = read_receipt(poly_tree.ROOT / "receipt.json", poly_tree.PIN)["roles"]["fit"]
    with np.load(checked(ROOT / "axis.npz", doc["axis"]), allow_pickle=False) as z:
        trees = poly_tree.Trees(**dict(z), words=np.empty(0, np.int32), device=device)
    n = first["words"]
    size = doc["new_words"]
    trees.words = torch.empty(n + size, device=device, dtype=torch.int32)
    with np.load(checked(poly_tree.ROOT / "fit.npz", first["pin"]), allow_pickle=False) as z:
        trees.words[:n].copy_(torch.from_numpy(z["words"]))
    payload = path_archive.Column("fit", ROOT / "words", doc["words"], "<i4", (size,))
    _, writer, _ = payload.read(lambda _: _Writer(trees.words[n:]))
    require(writer.cursor == payload.size, "truncated extension")
    return trees
