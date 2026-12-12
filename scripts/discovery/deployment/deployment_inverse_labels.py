"""Authorized supplemental assignments for inverse training after independent menu lock."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.inverse import fingerprint
from scripts.discovery import (
    deployment_menu_input,
    deployment_menu_labels,
    deployment_reach,
    deployment_targets,
    refit_structure,
    refit_structure_build,
    rel_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_inverse_20261212/labels")
SHAPE = (70_662, 1_152)


def contract():
    return dict(
        **deployment_menu_input.POLICY,
        schema="casmi.deployment.inverse-training-targets.v1",
        allow_inference=False,
        menu=deployment_targets.MENU,
        assignments=deployment_targets.SHA,
        measurements=deployment_targets.MEASUREMENTS,
        supervision=deployment_reach.LABELS,
        shape=list(SHAPE),
        channels=list(refit_structure.CHANNELS),
        bitorder="big",
        producer=data.digest(__file__),
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                deployment_targets,
                deployment_targets.deployment_answers,
                deployment_menu_labels,
                deployment_reach,
                refit_structure_build,
                refit_structure,
                chem,
                fingerprint,
            )
        },
    )


def check_assignment(truth, supervision):
    require(
        truth.sha256 == deployment_targets.SHA
        and truth.menu == deployment_targets.MENU == supervision.menu
        and truth.measurements == deployment_targets.MEASUREMENTS
        and supervision.sha256 == deployment_reach.LABELS
        and np.array_equal(truth.owners, supervision.owners)
        and np.array_equal(truth.sid >= 0, supervision.indexed)
        and np.max(np.diff(truth.alias_offsets)) <= 1,
        "wrong production assignment",
    )


def validate(bits, shape):
    require(
        bits.dtype == np.uint8
        and bits.shape == shape
        and bits[:, :256].any(1).all()
        and bits[:, 256:768].any(1).all(),
        "missing production fingerprints",
    )


def ensure_packed(smiles, cache, dest, counts):
    """Use the exact 38350 store projection, extending missing SMILES once under its cache lock."""
    try:
        return refit_structure_build._packed(smiles, cache, dest, counts)
    except ValueError as exc:
        if str(exc) != "incomplete fingerprint store":
            raise
    present = cache.found(smiles)["smiles"]
    missing = smiles.filter(~smiles.is_in(present.implode()))
    print(cache.root.name, len(missing), "cold literals", flush=True)
    cache.rows(missing, workers=grant())
    return refit_structure_build._packed(smiles, cache, dest, counts)


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "labels already published")
    proof = contract()
    order = deployment_menu_labels.load(deployment_reach.LABELS, deployment_targets.MENU)
    truth = deployment_targets.load()
    check_assignment(truth, order)
    names = pl.Series("smiles", truth.smiles.astype(str))
    require(len(names) == names.n_unique() == SHAPE[0], "non-unique assignment")
    bits = np.empty(SHAPE, np.uint8)
    morgan = ensure_packed(names, chem.morgan_cache(), bits[:, :256], False)
    print("Morgan", morgan, flush=True)
    wide = ensure_packed(names, fingerprint.fp_cache(), bits[:, 256:], True)
    validate(bits, SHAPE)
    require(proof == contract(), "changed fingerprint encoder")
    ROOT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "labels"
        stage.mkdir()
        path = stage / "bits"
        bits.tofile(path)
        path.chmod(0o400)
        signature = data.sha(bits)
        require(data.digest(path) == signature, "changed production targets")
        receipt = dict(
            binding=proof,
            owners=data.sha(truth.owners),
            literals=data.sha(truth.smiles),
            bits=signature,
            morgan=morgan,
            wide=wide,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), receipt["process"], receipt["scope"])


def load(pin, owners):
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 65536))
    require(
        doc["binding"] == contract() and data.sha(owners) == doc["owners"],
        "wrong production target order",
    )
    raw = rel_issue._read(ROOT / "bits", doc["bits"], int(np.prod(SHAPE)))
    bits = np.frombuffer(raw, np.uint8).reshape(SHAPE)
    validate(bits, SHAPE)
    return bits


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
