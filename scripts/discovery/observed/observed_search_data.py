"""Read authenticated composition response tapes without opening any answer joins."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_features as features
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_issue as issuer
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PINS = {
    "fit": "e64fc4a61b6942b39fa2a07dd3427da9528a790ecf0b1a7739812bdb7be6cd2e",
    "history": "e5b3bb50dcc5b240bc4506630bad213fd3b32d5f1fbe986ccc949d97ee51375e",
    "test": "a16707adbbc51c68f60168497bd7c850286ab6c117e1d2b3e3f03db286b00f2a",
    "prospective": "ac6aa5d8c18c1b49035b0d8cee98d7b0f06e12dd26e04313ce1a8441c6a00257",
}


@dataclass(frozen=True, slots=True)
class Matrix:
    features: features.Scores
    counts: np.ndarray
    group: np.ndarray
    visible: np.ndarray
    evidence: np.ndarray
    target: np.ndarray | None = None


def receipt(role):
    require(role in PINS, "unexpected role")
    root = issuer.ROOT / role
    check = root / "receipt.json"
    require(
        root.resolve() == root.absolute() and not check.is_symlink() and data.digest(check) == PINS[role],
        "wrong receipt",
    )
    doc = json.loads(check.read_bytes())
    require(doc["binding"] == issuer.binding(role), "changed projections")
    files = issuer.FIT_COLUMNS if role == "fit" else [a + ".npz" for a in arms.ARMS]
    require(
        {p.name for p in root.iterdir()} == {"receipt.json", *files}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted projection",
    )
    return root, doc["rows"]


def fit():
    root, rows = receipt("fit")
    n, total = rows["n"], rows["rows"]

    def array(name, dtype):
        file = root / name
        require(data.digest(file) == rows["files"][name], "different FIT column")
        return np.memmap(file, mode="c", dtype=dtype)

    values = array("values", "<f4").reshape(total, -1)
    context = array("context", "<f4").reshape(n, -1)
    scores = features.Scores(values, context).validate(total, n)
    x = Matrix(
        scores,
        array("counts", "<i4"),
        array("group", "<i4"),
        array("visible", "<i4"),
        array("evidence", "<f4"),
        array("target", "<i4"),
    )
    require(
        data.sha(array("owners", "<u4")) == issuer.training.fit_projection.OWNERS_SHA
        and len(x.counts) == n
        and (x.counts > 0).all()
        and x.counts.sum() == total
        and x.target.shape == x.counts.shape
        and ((x.target >= -1) & (x.target < x.counts)).all()
        and int((x.target >= 0).sum()) == rows["targets"]
        and x.visible.shape == x.evidence.shape == x.group.shape == (total,)
        and (x.visible > 0).all()
        and np.isfinite(x.evidence).all(),
        "changed FIT assignment",
    )
    return x


def raw(role):
    """Yield the monomer response and only distinct incremental scopes."""
    require(role in arms.PINS, "unknown raw source")
    root, reports = receipt(role)
    values = previous = None
    for arm in arms.ARMS:
        report = reports[arm]
        if not report["issued"] and previous is not None:
            continue
        file = root / (arm + ".npz")
        require(data.digest(file) == report["sha256"], "changed raw responses")
        panel = arms.load(role, arm, inventory.PIN)
        with np.load(file, allow_pickle=False) as f:
            delta = features.Scores(f["values"], f["context"])
        values = features.merge(values, panel, delta, previous)
        require(
            data.sha(panel.ids) == report["owner"]
            and data.sha(values.values) == report["values"]
            and data.sha(values.context) == report["context"]
            and np.array_equal(values.context[:, 0], panel.counts)
            and np.array_equal(values.context[:, 1], panel.precursors),
            "changed raw alignment",
        )
        r = panel.routes
        previous = panel
        yield arm, Matrix(values, np.diff(r.offsets), r.group, r.visible, r.evidence)
