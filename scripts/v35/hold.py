"""Anonymous inputs and one-way score publication for held acquisition choices.

The caller restores outputs from the same ordering it scored. Only physical
measurements and scan boundaries are returned to the neural model.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v33.physical_correction_fit import digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold_grid as grid
from scripts.v34 import nomination_hold_issue as anonymous

ARMS = ("unary", "pooled", "full", "context")
FIT = Path("data/tmp/v35_choices_20261211/receipt.json")
ROOT = Path("data/tmp/v35_held_20261211")
TAPE = ROOT / "scores.npz"
RECEIPT = ROOT / "receipt.json"


def _verified():
    path = checked(anonymous.held.ROOT / "verified.json", anonymous.VERIFY_SHA)
    verified = json.loads(path.read_bytes())
    require(verified["sha"] == anonymous.GRID_SHA, "wrong reference grid")
    return verified["arrays"]


def _resolve(uniform, grid_sha):
    require(type(uniform) is bool, "expected boolean uniform mode")
    if uniform:
        from scripts.v35 import provenance

        sha = provenance.HELD if grid_sha is None else grid_sha
        require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha), "expected held physical digest")
        checked(provenance.ROOT / "held" / "receipt.json", sha)
        return sha
    require(grid_sha in (None, anonymous.GRID_SHA), "unexpected held physical digest")
    return anonymous.GRID_SHA


@lru_cache(maxsize=1)
def _source(uniform, sha):
    reference = _verified()
    if uniform:
        from scripts.v35 import provenance

        d = provenance.load("held", sha)
        names = ("start", "candidate", "ion_off")
    else:
        _, d = grid.load(sha)
        names = tuple(reference)
    require(all(grid.digest(d[k]) == reference[k] for k in names), "held candidate or scan layout changed")
    require(
        d["global"].shape == (29448, 4)
        and d["obs"].shape == (1333790, 16)
        and d["global"].dtype == d["obs"].dtype == np.float32,
        "wrong held physics",
    )
    out = {k: np.asarray(d[k]) for k in ("start", "ion_off", "obs", "global")}
    for v in out.values():
        v.flags.writeable = False
    return out


def held(second=False, *, uniform=False, grid_sha=None):
    """Fresh writable arrays in either anonymous order. Supply the held digest in uniform mode."""
    require(type(second) is bool, "expected a boolean permutation choice")
    _, _, arrays = anonymous.inputs(_source(uniform, _resolve(uniform, grid_sha)), second)
    out = dict(zip(("start", "ion_off", "obs", "global"), arrays, strict=True))
    for a in out.values():
        require(a.flags.owndata and a.flags.c_contiguous, "unexpected alias in anonymous view")
        a.flags.writeable = True
    return out


def _validate(scores):
    require(
        isinstance(scores, np.ndarray)
        and scores.shape == (29448,)
        and scores.dtype == np.float64
        and np.isfinite(scores).all(),
        "expected 29,448 finite float64 single-choice logits",
    )


@lru_cache(maxsize=1)
def _start():
    _, plan = grid.plan()
    require(grid.digest(plan["start"]) == _verified()["start"], "invalid common query boundaries")
    return plan["start"]


def restore(scores: np.ndarray, second=False):
    """Restore a flat anonymous score vector to canonical candidate order for either source."""
    require(type(second) is bool, "expected a boolean permutation choice")
    _validate(scores)
    _, positions, _ = anonymous.arrangement(_start(), second)
    result = np.empty_like(scores)
    result[positions] = scores
    return result


def check_fit(fit_sha, uniform):
    require(isinstance(fit_sha, str) and re.fullmatch("[0-9a-f]{64}", fit_sha), "expected SHA-256")
    fit = json.loads(checked(FIT, fit_sha).read_bytes())
    require(
        fit["schema"] == "casmi.v35.fit.v1"
        and fit["role"] == "fit"
        and fit["allow_promotion"] is False
        and tuple(fit["arms"]) == ARMS
        and fit.get("uniform", False) is uniform
        and digest(FIT.with_name("weights.pt")) == fit["weights"],
        "unexpected model receipt",
    )
    if uniform:
        from scripts.v35 import provenance

        checked(provenance.ROOT / "fit" / "receipt.json", fit["grid_sha"])


def issue(scores: dict[str, np.ndarray], fit_sha: str, *, uniform=False, grid_sha=None):
    """Seal all four restored score vectors atomically and return the receipt SHA-256."""
    require(not TAPE.exists() and not RECEIPT.exists(), "held scores already issued")
    source_sha = _resolve(uniform, grid_sha)
    check_fit(fit_sha, uniform)
    require(set(scores) == set(ARMS), "missing or unexpected arm")
    for a in ARMS:
        _validate(scores[a])
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "issue"
        stage.mkdir()
        tape = stage / TAPE.name
        with tape.open("xb") as out:
            np.savez(out, **{k: scores[k] for k in ARMS})
        receipt = publish(
            stage / RECEIPT.name,
            dict(
                schema="casmi.v35.held.v1",
                role="local_component_zero",
                allow_promotion=False,
                grid=source_sha,
                uniform=uniform,
                verification=anonymous.VERIFY_SHA,
                fit=fit_sha,
                reader=digest(Path(__file__)),
                permutation=digest(Path(anonymous.__file__)),
                arms=list(ARMS),
                order="canonical candidate slots",
                tape=digest(tape),
            ),
        )
        os.rename(stage, ROOT)
    return receipt
