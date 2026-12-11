"""Pinned inputs, arm definitions and checked releases for the fixed-support comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.posterior.prepare import INPUTS, OBS, PRIOR, TRAIN_COUNTS, TRAIN_SHA, digest

BATCH = 64
EPOCHS = 32
# Attention, outside objective, monotone reference, separate source probability.
ARMS = {
    "local": (False, False, False, False),
    "rivals": (True, False, False, False),
    "open": (True, True, False, False),
    "reference": (True, False, True, False),
    "reference_open": (True, True, True, False),
    "source": (True, False, False, True),
    "source_open": (True, True, False, True),
    "both": (True, False, True, True),
    "both_open": (True, True, True, True),
}
TENSORS = {
    "train.npz": TRAIN_SHA,
    "test.npz": "1da4c2c3b2a3a149ed36d1cdf92b4dcba2826be5c93139eaa2d2ee64238ecd9e",
    "rows.parquet": "7f82ac8d353be821585105679ac77ea5e063a614406b7f9643dae6f17466e0b1",
}
ARTIFACTS = {"scores.npz", *(f"{name}.pt" for name in ARMS)}


def verify_inputs(root: Path) -> tuple[dict, str]:
    raw = (root / "prepare.json").read_bytes()
    meta = json.loads(raw)
    require(meta["outputs"] == TENSORS and meta["inputs"] == INPUTS, "unregistered data")
    require(
        meta["features"] == OBS + PRIOR and all(meta[k] == n for k, n in TRAIN_COUNTS.items()),
        "different features or exclusions",
    )
    return meta, hashlib.sha256(raw).hexdigest()


def recipe() -> dict:
    return {
        "arms_config": {k: list(v) for k, v in ARMS.items()},
        "epochs": EPOCHS,
        "n_train": TRAIN_COUNTS["train"],
        "steps": EPOCHS * ((TRAIN_COUNTS["train"] + BATCH - 1) // BATCH),
    }


def seal(run: Path, info: dict) -> None:
    info["artifacts"] = {k: digest(run / k) for k in sorted(ARTIFACTS)}
    with (run / "train.json").open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)


def verify_run(run: Path, receipt: str) -> dict:
    train = json.loads((run / "train.json").read_text())
    require(train["receipt"] == receipt, "stale preparation")
    require(all(train.get(k) == v for k, v in recipe().items()), "training protocol mismatch")
    require(set(train["artifacts"]) == ARTIFACTS, "incomplete release")
    for filename, expected in train["artifacts"].items():
        checked(run / filename, expected)
    return train


def bind_slots(slots: np.ndarray, questions: np.ndarray, rep: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Return compact prediction indices for every original slot, including aliases."""
    require(np.array_equal(questions, starts), "different outside-event question order")
    require(
        np.issubdtype(rep.dtype, np.integer) and np.array_equal(slots, np.unique(rep)),
        "different candidate slot order",
    )
    require(np.all((rep >= 0) & (rep < len(rep))) and np.array_equal(rep[rep], rep), "invalid representative")
    return np.searchsorted(slots, rep)
