"""Bind raw atom-reader logits to all three answer-free decision axes before grading."""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.eval.transfer import checked
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery.refit_model_data import digest, require

ARMS = ("atom", "ion", "joint")


def directory(run):
    require(re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", run), "invalid run name")
    path = inputs.ROOT / run
    require(path.absolute() == path.resolve(), "aliased run")
    return path


def binding():
    return dict(
        axes=digest(inputs.__file__),
        issuer=digest(__file__),
        menu=inputs.MENU,
        target=inputs.TARGET,
        prior=inputs.PRIOR,
        catalogue=inputs.CATALOGUE,
        pack=inputs.PACK,
        arms=list(ARMS),
        allow_promotion=False,
        allow_evaluation=False,
    )


def validate(menu, z, eligible):
    require(
        eligible.dtype == bool
        and eligible.shape == menu.valid.shape
        and eligible.any()
        and not (eligible & ~menu.valid).any()
        and set(z) == set(ARMS),
        "wrong prediction support or arms",
    )
    for score in z.values():
        require(
            score.dtype in (np.float32, np.float64)
            and score.shape == eligible.shape
            and np.isfinite(score).all()
            and not score[~eligible].any(),
            "bad raw logits or padding",
        )


def publish(run, menus, predictions, proof, *, eligible=None):
    """Publish once, with all ineligible predictions zero and no answer data."""
    if eligible is None:
        eligible = {k: m.valid for k, m in menus.items()}
    require(
        set(menus) == set(predictions) == set(eligible) == set(inputs.ROLES)
        and isinstance(proof, dict)
        and proof,
        "incomplete release",
    )
    path = directory(run)
    require(not path.exists(), "run occupied")
    path.parent.mkdir(parents=True, exist_ok=True)
    reports = {}
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)
        for role in inputs.ROLES:
            m, z, active = menus[role], predictions[role], eligible[role]
            require(m.role == role, "role mismatch")
            validate(m, z, active)
            payload = inputs.archive.save(stage / f"{role}.npz", eligible=active, **z)
            reports[role] = dict(identity=m.identity(), eligible=int(active.sum()), payload=payload)
        receipt = stage / "receipt.json"
        doc = dict(run=run, binding=binding(), reports=reports, proof=proof)
        receipt.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
        receipt.chmod(0o444)
        pin = digest(receipt)
        stage.rename(path)
    return pin


def load(run, pin):
    """Reconstruct every axis independently and verify all arms before exposing labels."""
    path = directory(run)
    doc = json.loads(checked(path / "receipt.json", pin).read_bytes())
    require(
        doc["run"] == run and doc["binding"] == binding() and set(doc["reports"]) == set(inputs.ROLES),
        "wrong decision release",
    )
    menus = dict(inputs.products(), w1=inputs.w1())
    out = {}
    for role, m in menus.items():
        ref = doc["reports"][role]
        with np.load(checked(path / f"{role}.npz", ref["payload"]), allow_pickle=False) as f:
            z = dict(f)
        eligible = z.pop("eligible")
        require(ref["identity"] == m.identity() and eligible.sum() == ref["eligible"], "wrong axes")
        validate(m, z, eligible)
        out[role] = m, z, eligible
    return out
