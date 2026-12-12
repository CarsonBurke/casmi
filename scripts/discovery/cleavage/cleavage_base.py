"""Frozen unary and outside energies, with the signed menu and no target fields.

The FIT search and conditional memory are cross-fitted. The global linear and
null coefficients are supervised parameters of this model. Use each pair as
fixed logit offsets in its own condition, never as features or a score blend.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import (
    fit_projection,
    rel_issue,
    rel_issue_release,
    rel_reader_data,
    transfer_fit,
    transfer_issue,
    transfer_prior,
    transfer_prior_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_base_20261212")
FIT = "68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123"
RECEIVER = "de7170ede29012d0bb127a39234edab721129c8ecab38c204328cc8010c35aa4"
HISTORICAL = "be5eb03ec037fa9b399885122ad0ee282c9de2686595ab33bd763e8a96fb56f3"
ARMS = ("transfer", "joint")


@dataclass(frozen=True, slots=True, eq=False)
class Energies:
    menu: str
    sha256: str
    transfer: np.ndarray
    joint: np.ndarray
    transfer_miss: np.ndarray
    joint_miss: np.ndarray


def binding():
    return dict(
        schema="casmi.discovery.cleavage-base.v1",
        fit=FIT,
        role="fit",
        shape=list(transfer_prior.SHAPES["fit"]),
        arms=list(ARMS),
        inputs=rel_reader_data.binding("fit"),
        owners=fit_projection.OWNERS_SHA,
        retained=rel_issue.POPULATION["fit"][2],
        search=rel_issue_release.OOF,
        prices=rel_issue_release.TAPE,
        public=transfer_prior_release.FIT,
        pairs=list(transfer_fit.PAIR),
        donor_folds=data.digest(transfer_fit.FOLD),
        supervised_coefficients=True,
        loader=data.digest(__file__),
        issuer=data.digest(Path(__file__).with_name("cleavage_base_issue.py")),
        trainer=data.digest(transfer_fit.__file__),
        allow_promotion=False,
    )


def validate(logits, outside, live):
    require(
        live.ndim == 2
        and live.dtype == bool
        and live.any(1).all()
        and logits.shape == (len(ARMS), *live.shape)
        and outside.shape == logits.shape[:2]
        and logits.dtype == outside.dtype == np.float32
        and np.isfinite(outside).all(),
        "invalid energy dimensions or outside scores",
    )
    for values in logits:
        require(
            np.array_equal(np.isfinite(values), live) and np.isneginf(values[~live]).all(),
            "incorrect candidate energy support",
        )


def _open(root, pin, menu):
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"logits", "miss", "scores.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "changed FIT energy directory",
    )
    doc = json.loads(rel_issue._read(root / "scores.json", pin, 65536))
    proof = binding()
    require(
        doc["binding"] == proof
        and menu.role == "fit"
        and menu.sha256 == proof["inputs"]["menu"]
        and data.sha(menu.owners) == proof["owners"]
        and data.sha(menu.sid) == doc["positions"]
        and data.sha(menu.scores) == doc["energy"]
        and int(menu.valid.sum()) == proof["retained"],
        "different FIT inputs or menu order",
    )

    def array(name, shape):
        raw = rel_issue._read(root / name, doc[name], 4 * np.prod(shape))
        return np.frombuffer(raw, "<f4").reshape(shape)

    shape = (len(ARMS), *proof["shape"])
    logits = array("logits", shape)
    outside = array("miss", shape[:2])
    validate(logits, outside, menu.valid)
    return Energies(menu.sha256, pin, *logits, *outside)


def pin(role):
    if role == "fit":
        from scripts.discovery import cleavage_base_release

        return cleavage_base_release.FIT
    require(role in ("receiver", "historical"), "unknown energy role")
    return RECEIVER if role == "receiver" else HISTORICAL


def load(role):
    """Return immutable FP32 arrays on the original signed physical axes."""
    release = pin(role)
    if role == "fit":
        return _open(ROOT, release, rel_issue.load_fit())
    tape = transfer_issue.load(release, FIT, role)
    i, j = (tape.arms.index(name) for name in ARMS)
    return Energies(tape.menu, tape.sha256, tape.logits[i], tape.logits[j], tape.miss[i], tape.miss[j])
