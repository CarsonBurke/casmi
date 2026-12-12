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
# Source and missing-answer heads stay active. The last three interventions
# add a reference residual, remove ppm/isotope or remove retrieval.
SHIFT = {
    "source_open": (True, True, False, True, False, False, False),
    "residual": (True, True, False, True, True, False, False),
    "no_mass": (True, True, False, True, False, True, False),
    "residual_no_mass": (True, True, False, True, True, True, False),
    "no_ret": (True, True, False, True, False, False, True),
    "residual_no_ret": (True, True, False, True, True, False, True),
    "no_both": (True, True, False, True, False, True, True),
    "residual_no_both": (True, True, False, True, True, True, True),
}
# Extra contrast, outside, signed reference, separate source, reference update,
# omit mass, omit retrieval. All eight cells share train and inference inputs.
SIGNED = {
    "source_open": (False, True, False, True, False, False, False),
    "contrast": (True, True, False, True, False, False, False),
    "signed": (False, True, True, True, False, False, False),
    "update": (False, True, False, True, True, False, False),
    "contrast_signed": (True, True, True, True, False, False, False),
    "contrast_update": (True, True, False, True, True, False, False),
    "signed_update": (False, True, True, True, True, False, False),
    "full": (True, True, True, True, True, False, False),
}
# Formula, outside, generator support, separate source, catalogue loss balance,
# omit mass, omit retrieval. Inputs and evidence objective match across cells.
GROUPS = {
    "source_open": (False, True, False, True, False, False, False),
    "formula": (True, True, False, True, False, False, False),
    "support": (False, True, True, True, False, False, False),
    "balance": (False, True, False, True, True, False, False),
    "formula_support": (True, True, True, True, False, False, False),
    "formula_balance": (True, True, False, True, True, False, False),
    "support_balance": (False, True, True, True, True, False, False),
    "full": (True, True, True, True, True, False, False),
}
STUDIES = {"factorial": ARMS, "shift": SHIFT, "signed": SIGNED, "groups": GROUPS}

TENSORS = {
    "train.npz": TRAIN_SHA,
    "test.npz": "1da4c2c3b2a3a149ed36d1cdf92b4dcba2826be5c93139eaa2d2ee64238ecd9e",
    "rows.parquet": "7f82ac8d353be821585105679ac77ea5e063a614406b7f9643dae6f17466e0b1",
}
GROUP_INPUTS = {
    "train.npz": "1bd9e619d8148b31fafe11046372b9bf086476b23a93bcafc3b430ee17a4b482",
    "test.npz": "bd7105064c909c27390091faf35668aecdbca8d28a306b727d60b06a6bd65a87",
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


def verify_group_inputs(root: Path, receipt: str) -> None:
    meta = json.loads((root / "group_inputs/audit.json").read_bytes())
    require(
        meta["receipt"] == receipt
        and meta["source_sha256"] == digest(Path(__file__).with_name("prepare_groups.py"))
        and meta["outputs"] == GROUP_INPUTS
        and meta["train"]["n_unknown"] == meta["test"]["n_unknown"] == 0,
        "different formula or proposal data",
    )


def recipe(study: str = "factorial") -> dict:
    settings = {
        "arms_config": {k: list(v) for k, v in STUDIES[study].items()},
        "epochs": EPOCHS,
        "n_train": TRAIN_COUNTS["train"],
        "steps": EPOCHS * ((TRAIN_COUNTS["train"] + BATCH - 1) // BATCH),
    }
    if study == "signed":
        root = Path(__file__).resolve().parents[2]
        settings["source_sha256"] = {
            k: digest(root / k)
            for k in ("scripts/posterior/train.py", "src/casmi/models/rival.py", "src/casmi/models/rival_v2.py")
        }
    if study == "groups":
        root = Path(__file__).resolve().parents[2]
        settings["group_inputs"] = GROUP_INPUTS
        settings["source_sha256"] = {
            k: digest(root / k)
            for k in (
                "scripts/posterior/train.py",
                "scripts/posterior/prepare_groups.py",
                "src/casmi/models/rival.py",
                "src/casmi/models/rival_v3.py",
            )
        }
    return settings


def artifacts(study: str) -> set[str]:
    return {"scores.npz", *(f"{name}.pt" for name in STUDIES[study])}


def seal(run: Path, info: dict) -> None:
    files = artifacts(info.get("study", "factorial"))
    info["artifacts"] = {k: digest(run / k) for k in sorted(files)}
    with (run / "train.json").open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)


def verify_run(run: Path, receipt: str) -> dict:
    raw = (run / "train.json").read_bytes()
    train = json.loads(raw)
    require(train["receipt"] == receipt, "stale preparation")
    study = train.get("study", "factorial")
    settings = recipe(study)
    # Replay the exact 35989 receipt after extending the trainer. New fits
    # must still record the source actually used to produce them.
    if hashlib.sha256(raw).hexdigest() == "df68e561bd76db27d91449e6d4e4716cbe67e9e0955dcc039be4237bae2b878b":
        settings["source_sha256"]["scripts/posterior/train.py"] = (
            "fad8c055b2b37cf187bdc44aa42897dc05cd5bc1e77641882e17a93ed04d22cf"
        )
    require(all(train.get(k) == v for k, v in settings.items()), "training protocol mismatch")
    require(set(train["artifacts"]) == artifacts(study), "incomplete release")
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
